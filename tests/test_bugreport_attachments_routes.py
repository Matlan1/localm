# SPDX-License-Identifier: AGPL-3.0-or-later
"""Attaching files to a bug report through the GUI routes and ``localm bug-report
--attach``: staging, the saved report, the send route and the CLI.
"""

from __future__ import annotations

import base64
import glob
import hashlib
import io
import json
import os
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from localm.config import home_dir
from localm import bugreport
from localm.bugreport import attachments as att
from localm.inference.http_server import create_app


@pytest.fixture(autouse=True)
def _clean_staging():
    bugreport.STAGED.clear()
    yield
    bugreport.STAGED.clear()


@pytest.fixture
def client(monkeypatch):
    monkeypatch.delenv("LOCALM_API_KEY", raising=False)
    monkeypatch.delenv("LOCALM_REQUIRE_AUTH", raising=False)
    engine = MagicMock()
    engine.display_name = "test-model"
    engine.loaded = True
    app = create_app(engine)
    with TestClient(app) as c:
        c.headers.update({"Authorization": f"Bearer {app.state.shell_token}"})
        yield c


def _b64(data: bytes) -> str:
    return base64.b64encode(data).decode()


def _stage(client, name, data: bytes):
    return client.post("/api/bug-report/attachments", json={"name": name, "data_b64": _b64(data)})


JSON_BODY = json.dumps({"note": "hello", "api_key": "abcdef12345", "pass": "hunter2"}).encode()


def _png_with_exif() -> bytes:
    exif = Image.Exif()
    gps = exif.get_ifd(0x8825)
    gps[1], gps[2] = "N", (52.0, 31.0, 12.0)
    exif[0x8825] = gps
    buf = io.BytesIO()
    Image.new("RGB", (4, 4), 0).save(buf, "JPEG", exif=exif)
    return buf.getvalue()


# ------------------------------- staging route -------------------------------

def test_routes_are_registered_and_gated(client):
    routes = {(getattr(r, "path", None), m): r for r in client.app.routes
              for m in getattr(r, "methods", ())}
    for key in (("/api/bug-report/attachments", "POST"),
                ("/api/bug-report/attachments/capability", "GET"),
                ("/api/bug-report/attachments/{attachment_id}", "DELETE")):
        assert key in routes and routes[key].dependencies, key


def test_staging_without_a_token_is_refused():
    engine = MagicMock()
    with TestClient(create_app(engine)) as c:
        assert c.post("/api/bug-report/attachments",
                      json={"name": "a.json", "data_b64": _b64(b"{}")}).status_code in (401, 403)


def test_staged_json_returns_the_cleaned_text_never_the_original(client):
    r = _stage(client, "flow.json", JSON_BODY)
    assert r.status_code == 200, r.text
    d = r.json()
    assert d["kind"] == "text" and d["sendable"] is True and d["reason"] == ""
    assert "abcdef12345" not in d["preview"] and "hunter2" not in d["preview"]
    assert json.loads(d["preview"])["note"] == "hello"
    assert d["sha256"] == hashlib.sha256(d["preview"].encode()).hexdigest()
    assert d["redactions"] == 2 and len(d["id"]) == 32


def test_staged_picture_is_cleaned_and_not_sendable_yet(client):
    d = _stage(client, "shot.jpg", _png_with_exif()).json()
    assert d["kind"] == "image" and d["sendable"] is False and d["reason"]
    raw = base64.b64decode(d["preview"].split(",", 1)[1])
    assert dict(Image.open(io.BytesIO(raw)).getexif()) == {}


@pytest.mark.parametrize("payload", [
    {"name": "a.json"}, {"data_b64": "e30="}, {"name": 5, "data_b64": "e30="},
    {"name": "a.json", "data_b64": "***not base64***"}, {"name": "a.json", "data_b64": ""},
])
def test_a_malformed_stage_request_is_a_400(client, payload):
    assert client.post("/api/bug-report/attachments", json=payload).status_code == 400


def test_a_file_that_cannot_be_attached_is_a_400_with_the_reason(client):
    r = _stage(client, "a.zip", b"PK\x03\x04" + b"\x00" * 30)
    assert r.status_code == 400 and r.json()["detail"]


def test_an_oversize_request_is_refused_before_it_is_decoded(client):
    big = "A" * ((att.MAX_IMAGE_BYTES * 4) // 3 + 100)
    assert client.post("/api/bug-report/attachments",
                       json={"name": "a.txt", "data_b64": big}).status_code == 400


def test_a_sixth_file_is_refused(client):
    for i in range(att.MAX_FILES):
        assert _stage(client, f"f{i}.txt", b"x").status_code == 200
    assert _stage(client, "more.txt", b"x").status_code == 400


def test_the_preview_is_the_text_the_report_will_carry_for_a_non_operator(client, monkeypatch):
    import localm.inference.http_server as hs
    monkeypatch.setattr(hs, "path_formatter", lambda request: (lambda t: t.replace("SECRETPATH", "<path>")))
    d = _stage(client, "a.log", b"opened SECRETPATH/models/x.gguf").json()
    assert "SECRETPATH" not in d["preview"]
    assert d["sha256"] == hashlib.sha256(d["preview"].encode()).hexdigest()


def test_delete_forgets_a_staged_file(client):
    d = _stage(client, "a.txt", b"hello").json()
    assert client.delete(f"/api/bug-report/attachments/{d['id']}").json() == {"dropped": True}
    r = client.post("/api/bug-report", json={"description": "x", "attachment_ids": [d["id"]]})
    assert r.status_code == 400


def test_capability_says_pictures_wait_for_the_server(client):
    d = client.get("/api/bug-report/attachments/capability").json()
    assert d["text"] is True and d["images"] is False and d["reason"]
    assert d["max_files"] == att.MAX_FILES


# ------------------------------- saving and sending -------------------------------

def _saved_text(path: str) -> str:
    return open(path, encoding="utf-8").read()


def test_saving_with_ids_lists_the_file_keeps_it_beside_the_report_and_releases_the_ids(client):
    d = _stage(client, "flow.json", JSON_BODY).json()
    r = client.post("/api/bug-report", json={"description": "chat froze", "attachment_ids": [d["id"]]})
    assert r.status_code == 200, r.text
    text = r.json()["report_markdown"]
    assert "## Attachments" in text and f"sha256 {d['sha256']}" in text
    assert "hunter2" not in text and '"note": "hello"' not in text
    kept = [p for p in att.sidecar_dir(__import__("pathlib").Path(r.json()["path"])).glob("01-*")]
    assert len(kept) == 1 and b"hunter2" not in kept[0].read_bytes() and b'"note": "hello"' in kept[0].read_bytes()
    assert r.json()["files_folder"]
    assert bugreport.STAGED.items() == []


def test_an_unstaged_or_malformed_id_list_is_a_400(client):
    assert client.post("/api/bug-report", json={"description": "x", "attachment_ids": ["0" * 32]}).status_code == 400
    assert client.post("/api/bug-report", json={"description": "x", "attachment_ids": "nope"}).status_code == 400
    assert client.post("/api/bug-report", json={"description": "x", "attachment_ids": [1]}).status_code == 400
    assert client.post("/api/bug-report", json={"description": "x", "attachment_ids": ["a"] * 6}).status_code == 400


def test_a_picture_id_cannot_be_saved_yet_and_nothing_is_written(client):
    d = _stage(client, "shot.jpg", _png_with_exif()).json()
    r = client.post("/api/bug-report", json={"description": "x", "attachment_ids": [d["id"]]})
    assert r.status_code == 400 and "shot" in r.json()["detail"]
    assert not glob.glob(os.path.join(str(home_dir()), "bug-reports", "bug-*.md"))
    assert [k for k, _ in bugreport.STAGED.items()] == [d["id"]]


def test_a_failed_save_leaves_the_files_staged(client, monkeypatch):
    monkeypatch.setattr("localm.bugreport.persistence.REPORT_MAX_CHARS", 10)
    d = _stage(client, "a.txt", b"hello").json()
    r = client.post("/api/bug-report", json={"description": "x", "attachment_ids": [d["id"]]})
    assert r.status_code == 400
    assert [k for k, _ in bugreport.STAGED.items()] == [d["id"]]


def test_a_report_without_attachment_ids_is_saved_as_before(client):
    r = client.post("/api/bug-report", json={"description": "chat froze"})
    assert r.status_code == 200 and "## Attachments" not in r.json()["report_markdown"]


def test_the_send_route_sends_the_attached_text_and_refuses_an_edited_report(client, monkeypatch):
    sent = {}

    def fake_upload(title, body, **kw):
        sent["body"] = body
        sent["files"] = kw.get("attachments")
        return {"url": "https://example.test/issues/1"}

    monkeypatch.setattr(bugreport, "upload_report", fake_upload)
    d = _stage(client, "flow.json", JSON_BODY).json()
    saved = client.post("/api/bug-report", json={"description": "chat froze",
                                                  "attachment_ids": [d["id"]]}).json()
    ok = client.post("/api/bug-report/send", json={"filename": saved["filename"],
                                                    "sha256": saved["report_sha256"]})
    assert ok.json()["uploaded"] is True
    assert '"note": "hello"' not in sent["body"]
    assert [f.name for f in sent["files"]] == ["flow.json"]
    assert b'"note": "hello"' in sent["files"][0].data and b"hunter2" not in sent["files"][0].data
    with open(saved["path"], "a", encoding="utf-8") as f:
        f.write("\nedited after review\n")
    again = client.post("/api/bug-report/send", json={"filename": saved["filename"],
                                                       "sha256": saved["report_sha256"]})
    assert again.status_code == 409


# ------------------------------- CLI -------------------------------

def _flat(output: str) -> str:
    return " ".join(output.split())


def _saved_cli_report():
    files = sorted(glob.glob(os.path.join(str(home_dir()), "bug-reports", "bug-*.md")))
    assert files, "no report file was written"
    return open(files[-1], encoding="utf-8").read()


def test_attach_puts_both_files_in_the_saved_report_and_says_what_was_replaced(cli_runner, tmp_path):
    from localm.cli import main
    j = tmp_path / "flow.json"
    j.write_bytes(JSON_BODY)
    y = tmp_path / "conf.yaml"
    y.write_text("name: demo\npassword: hunter2\n", encoding="utf-8")
    result = cli_runner.invoke(main, ["bug-report", "-m", "froze", "--no-log",
                                      "--attach", str(j), "--attach", str(y)])
    assert result.exit_code == 0, result.output
    out = _flat(result.output)
    assert "Attached flow.json" in out and "Attached conf.yaml" in out
    assert "read them there first" in out
    text = _saved_cli_report()
    assert "- flow.json (text/plain" in text and "- conf.yaml (text/plain" in text
    assert "hunter2" not in text and "name: demo" not in text
    files = sorted(att.sidecar_dir(__import__("pathlib").Path(glob.glob(os.path.join(str(home_dir()), "bug-reports", "bug-*.md"))[-1])).glob("0*"))
    data = b"".join(f.read_bytes() for f in files)
    assert b"hunter2" not in data and b"abcdef12345" not in data and b"name: demo" in data


def test_attach_with_send_uploads_the_report_with_its_files(cli_runner, tmp_path, monkeypatch):
    from localm.cli import main
    sent = {}
    monkeypatch.setattr(bugreport, "upload_config", lambda: ("https://proxy.example", "t"))

    def fake_upload(title, body, **kw):
        sent["body"] = body
        sent["files"] = kw.get("attachments")
        return {"url": "https://example.test/issues/2"}

    monkeypatch.setattr(bugreport, "upload_report", fake_upload)
    j = tmp_path / "flow.json"
    j.write_bytes(JSON_BODY)
    result = cli_runner.invoke(main, ["bug-report", "-m", "froze", "--no-log", "--send",
                                      "--attach", str(j)])
    assert result.exit_code == 0, result.output
    assert '"note": "hello"' not in sent["body"]
    assert b'"note": "hello"' in sent["files"][0].data and b"hunter2" not in sent["files"][0].data


def test_attach_of_a_picture_stops_before_anything_is_saved(cli_runner, tmp_path):
    from localm.cli import main
    p = tmp_path / "shot.jpg"
    p.write_bytes(_png_with_exif())
    result = cli_runner.invoke(main, ["bug-report", "-m", "froze", "--no-log", "--attach", str(p)])
    assert result.exit_code == 1 and "Not attached" in _flat(result.output)
    assert not glob.glob(os.path.join(str(home_dir()), "bug-reports", "bug-*.md"))


def test_attach_of_a_missing_file_and_a_sixth_file_stop_the_command(cli_runner, tmp_path):
    from localm.cli import main
    missing = cli_runner.invoke(main, ["bug-report", "-m", "x", "--attach", str(tmp_path / "nope.json")])
    assert missing.exit_code == 1 and "Could not read" in _flat(missing.output)
    files = []
    for i in range(att.MAX_FILES + 1):
        f = tmp_path / f"f{i}.txt"
        f.write_text("x", encoding="utf-8")
        files += ["--attach", str(f)]
    many = cli_runner.invoke(main, ["bug-report", "-m", "x", *files])
    assert many.exit_code == 1 and "at most" in _flat(many.output)
    assert not glob.glob(os.path.join(str(home_dir()), "bug-reports", "bug-*.md"))


@pytest.fixture(autouse=True)
def _picture_server_takes_text_but_not_pictures(monkeypatch):
    """No test asks a real bug-report server: by default it takes text files, not pictures."""
    from localm.bugreport import transport
    monkeypatch.setattr(
        transport, "attachments_supported",
        lambda *a, kind="image", **k: (True, "") if kind == "text"
        else (False, "The bug-report server cannot store pictures yet."))


def test_a_text_file_is_not_sendable_while_the_server_takes_no_text_files(client, monkeypatch):
    from localm.bugreport import transport
    monkeypatch.setattr(
        transport, "attachments_supported",
        lambda *a, kind="image", **k: (False, "The bug-report server cannot take text files yet."))
    d = _stage(client, "flow.json", JSON_BODY).json()
    assert d["kind"] == "text" and d["sendable"] is False and "text files" in d["reason"]
    cap = client.get("/api/bug-report/attachments/capability").json()
    assert cap["text"] is False and cap["images"] is False and cap["reason"]
    r = client.post("/api/bug-report", json={"description": "x", "attachment_ids": [d["id"]]})
    assert r.status_code == 400 and "flow" in r.json()["detail"]
    assert not glob.glob(os.path.join(str(home_dir()), "bug-reports", "bug-*.md"))
