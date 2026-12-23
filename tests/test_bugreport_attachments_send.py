# SPDX-License-Identifier: AGPL-3.0-or-later
"""Sending a bug report with pictures: asking the server whether it stores them, the
upload of each picture before the report, key reuse on a retry, the deadline, the
pictures saved beside a report, and the send route and CLI that carry them.
"""

from __future__ import annotations

import base64
import io
import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from localm import bugreport
from localm.bugreport import attachments as att
from localm.bugreport import persistence, transport
from localm.config import home_dir
from localm.inference.http_server import create_app

URL = "https://proxy.example"
KEY1 = "11" * 16
KEY2 = "22" * 16


def _png(color=0, size=(8, 8)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, "PNG")
    return buf.getvalue()


def _pic(name="shot.png", color=0) -> att.Attachment:
    return att.sanitize(name, _png(color))


@pytest.fixture(autouse=True)
def _state(monkeypatch):
    bugreport.STAGED.clear()
    transport._CAPABILITY.clear()
    transport._FILE_KEYS.clear()
    monkeypatch.setattr(transport, "refuse_when_network_off", lambda *a, **k: None)
    yield
    bugreport.STAGED.clear()
    transport._CAPABILITY.clear()
    transport._FILE_KEYS.clear()


class Server:
    """A fake bug-report server behind ``upload_report``'s opener."""

    def __init__(self, *, caps=(200, None), upload=None, report=None):
        self.calls = []
        self.caps = caps
        self.upload = upload
        self.report = report
        self.keys = [KEY1, KEY2]

    def __call__(self, u, data, headers, timeout):
        self.calls.append((u, data, dict(headers), timeout))
        if u.endswith("/attachments") and data is None:
            status, body = self.caps
            return status, json.dumps(body if body is not None else {
                "ok": True, "max_bytes": 4194304, "types": ["image/png", "image/jpeg", "text/plain"]})
        if u.endswith("/attachments"):
            if self.upload:
                return self.upload(len(self.calls))
            return 201, json.dumps({"ok": True, "key": self.keys.pop(0), "bytes": len(data)})
        if self.report:
            return self.report(json.loads(data))
        return 201, json.dumps({"ok": True, "url": "https://github.com/x/y/issues/9", "number": 9})

    def posts(self, suffix):
        return [c for c in self.calls if c[0].endswith(suffix) and c[1] is not None]


def _send(server, pictures, **kw):
    return bugreport.upload_report("title", "# localm bug report: x\n\nbody\n", url=URL, token="tok",
                                   opener=server, attachments=pictures, **kw)


# -------------------------------- capability --------------------------------

def test_capability_true_is_asked_with_the_token_and_cached_for_a_minute():
    s = Server()
    assert transport.attachments_supported(URL, "tok", opener=s) == (True, "")
    assert transport.attachments_supported(URL, "tok", opener=s) == (True, "")
    assert len(s.calls) == 1
    assert s.calls[0][0] == URL + "/attachments" and s.calls[0][1] is None
    assert s.calls[0][2]["X-Localm-Token"] == "tok"


@pytest.mark.parametrize("status", [404, 405, 503, 401])
def test_an_older_or_unconfigured_server_cannot_store_pictures(status):
    ok, reason = transport.attachments_supported(URL, "tok", opener=Server(caps=(status, {"error": "x"})))
    assert ok is False and "cannot store files" in reason


def test_a_server_that_lists_no_text_type_cannot_take_text_files_but_takes_pictures():
    caps = (200, {"ok": True, "accepting": True, "types": ["image/png", "image/jpeg"], "sweep_age_hours": 1,
                  "last_sweep": {"error": None}})
    s = Server(caps=caps)
    assert transport.attachments_supported(URL, "tok", opener=s, kind="image") == (True, "")
    ok, reason = transport.attachments_supported(URL, "tok", opener=s, kind="text")
    assert ok is False and "text files" in reason
    assert len(s.calls) == 1, "one question answers both kinds"
    only_text = Server(caps=(200, {"ok": True, "accepting": True, "types": ["text/plain"],
                                   "sweep_age_hours": 1, "last_sweep": {"error": None}}))
    transport._CAPABILITY.clear()
    assert transport.attachments_supported(URL, "tok", opener=only_text, kind="text") == (True, "")
    ok, reason = transport.attachments_supported(URL, "tok", opener=only_text, kind="image")
    assert ok is False and "pictures" in reason


def test_an_unreadable_or_unexpected_answer_is_not_support_and_is_not_cached():
    s = Server(caps=(200, {"nope": 1}))
    ok, reason = transport.attachments_supported(URL, "tok", opener=s)
    assert ok is False and "could not be read" in reason
    ok2, _ = transport.attachments_supported(URL, "tok", opener=Server())
    assert ok2 is True
    transport._CAPABILITY.clear()
    ok3, reason3 = transport.attachments_supported(URL, "tok", opener=Server(caps=(500, {})))
    assert ok3 is False and "HTTP 500" in reason3


def test_a_failed_connection_is_a_reason_and_not_remembered():
    def broken(u, data, headers, timeout):
        raise bugreport.LocalmError("could not reach", reason="down", stage="unreachable", hint="The server is down.")
    ok, reason = transport.attachments_supported(URL, "tok", opener=broken)
    assert ok is False and "down" in reason
    assert transport.attachments_supported(URL, "tok", opener=Server())[0] is True


def _network_off(monkeypatch):
    def refuse(what, *, exempt=False, **k):
        if not exempt:
            raise bugreport.LocalmError("off", reason="off", stage="network_off", hint="Network access is off.")
    monkeypatch.setattr(transport, "refuse_when_network_off", refuse)


def test_with_network_access_off_no_connection_is_made_and_a_picture_can_still_be_attached(monkeypatch):
    _network_off(monkeypatch)
    s = Server()
    assert transport.attachments_supported(URL, "tok", opener=s) == (True, "")
    assert s.calls == []


def test_a_report_with_pictures_saved_offline_is_refused_by_a_send_and_uploads_on_send_anyway(monkeypatch):
    _network_off(monkeypatch)
    s = Server()
    with pytest.raises(bugreport.LocalmError) as e:
        _send(s, [_pic()])
    assert e.value.stage == "network_off" and s.calls == [], "no connection, no picture sent"
    out = _send(s, [_pic()], send_anyway=True)
    assert out["number"] == 9
    assert len(s.posts("/attachments")) == 1 and json.loads(s.calls[-1][1])["attachments"][0]["key"] == KEY1


@pytest.mark.parametrize("kind", ["image", "text"])
def test_with_no_configured_server_files_can_still_be_saved_and_sent_by_hand(monkeypatch, kind):
    monkeypatch.setattr(bugreport, "upload_config", lambda: (None, None))
    s = Server()
    assert transport.attachments_supported(opener=s, kind=kind) == (True, "")
    assert s.calls == [], "no server, no question"
    doc = att.sanitize("flow.json", b'{"note": "hello"}')
    path = bugreport.save_user_report("it froze", summary="froze", attachments=[doc, _pic()])
    assert path is not None and len(list(att.sidecar_dir(path).glob("0*"))) == 2


def test_a_stale_retention_sweep_is_logged(caplog):
    import logging
    with caplog.at_level(logging.WARNING, logger="localm"):
        transport.attachments_supported(URL, "tok", opener=Server(caps=(200, {"ok": True, "sweep_age_hours": 100})))
    assert any("100 hours" in r.getMessage() for r in caplog.records)


# ------------------------------- sending pictures -------------------------------

def test_each_picture_is_uploaded_raw_before_the_report_names_the_keys():
    s = Server()
    a, b = _pic("a.png", 0), _pic("b.png", 255)
    out = _send(s, [a, b])
    assert out["number"] == 9
    uploads = s.posts("/attachments")
    assert [u[1] for u in uploads] == [a.data, b.data]
    h = uploads[0][2]
    assert h["Content-Type"] == "application/octet-stream" and h["X-Localm-Mime"] == "image/png"
    assert h["X-Localm-Sha256"] == a.sha256 and h["X-Localm-Name"] == "a.png" and h["X-Localm-Token"] == "tok"
    assert s.calls[-1][0] == URL and all(c[0].endswith("/attachments") for c in s.calls[:-1])
    report = json.loads(s.calls[-1][1])
    assert report["attachments"] == [
        {"key": KEY1, "name": "a.png", "mime": "image/png", "sha256": a.sha256},
        {"key": KEY2, "name": "b.png", "mime": "image/png", "sha256": b.sha256}]
    assert s.calls[-1][0] == URL


def test_a_text_file_is_uploaded_as_text_plain_and_the_report_names_it_like_a_picture():
    s = Server()
    doc = att.sanitize("flow.json", b'{"note": "hello"}')
    pic = _pic()
    out = _send(s, [doc, pic])
    assert out["number"] == 9
    uploads = s.posts("/attachments")
    assert [u[1] for u in uploads] == [doc.data, pic.data]
    assert uploads[0][2]["X-Localm-Mime"] == "text/plain" and uploads[0][2]["X-Localm-Name"] == "flow.json"
    entries = json.loads(s.calls[-1][1])["attachments"]
    assert entries[0] == {"key": KEY1, "name": "flow.json", "mime": "text/plain", "sha256": doc.sha256}
    assert entries[1]["mime"] == "image/png"


def test_the_file_lines_never_reach_the_filed_text():
    s = Server()
    doc = att.sanitize("flow.json", b'{"note": "hello"}')
    pic = _pic()
    body = ("# localm bug report: x\n\n## What happened\nit froze\n\n## Attachments\n"
            f"{att.file_line(doc)}\n{att.file_line(pic)}\n\n## App state\n- Model: tiny\n")
    bugreport.upload_report("title", body, url=URL, token="tok", opener=s, attachments=[doc, pic])
    sent = json.loads(s.calls[-1][1])["body"]
    assert "sha256" not in sent and "text/plain" not in sent and "uploaded when the report is sent" not in sent
    assert "## Attachments" not in sent and "note" not in sent
    assert "## What happened" in sent and "## App state" in sent


def test_a_report_without_pictures_is_one_post_with_no_attachments_field():
    s = Server()
    _send(s, [])
    assert len(s.calls) == 1
    assert "attachments" not in json.loads(s.calls[0][1])


@pytest.mark.parametrize("status", [404, 405, 503])
def test_an_older_server_fails_the_send_before_anything_is_filed(status):
    s = Server(upload=lambda n: (status, json.dumps({"error": "not found"})))
    with pytest.raises(bugreport.LocalmError) as e:
        _send(s, [_pic()])
    assert e.value.stage == "attachments_unsupported"
    assert all(c[0] != URL for c in s.calls), "the report was never posted"


def test_a_rejected_picture_names_the_reason_and_nothing_is_filed():
    s = Server(upload=lambda n: (422, json.dumps({"error": "not a complete PNG picture"})))
    with pytest.raises(bugreport.LocalmError) as e:
        _send(s, [_pic()])
    assert e.value.stage == "attachment_rejected" and "not a complete PNG" in e.value.hint
    assert all(c[0] != URL for c in s.calls)


def test_a_picture_the_server_cannot_use_at_filing_is_rejected_and_its_key_forgotten():
    s = Server(report=lambda body: (422, json.dumps(
        {"error": "a picture was not uploaded or does not match", "filed": False})))
    pic = _pic()
    with pytest.raises(bugreport.LocalmError) as e:
        _send(s, [pic])
    assert e.value.stage == "attachment_rejected"
    assert transport._FILE_KEYS == {}


def test_a_rate_limit_at_filing_keeps_the_keys_so_the_retry_uploads_nothing_again():
    state = {"n": 0}

    def report(body):
        state["n"] += 1
        if state["n"] == 1:
            return 429, json.dumps({"error": "rate limited", "retry_after": 1})
        return 201, json.dumps({"ok": True, "url": "https://github.com/x/y/issues/9", "number": 9})

    s = Server(report=report)
    pic = _pic()
    with pytest.raises(bugreport.RateLimitedError):
        _send(s, [pic])
    assert len(s.posts("/attachments")) == 1
    _send(s, [pic])
    assert len(s.posts("/attachments")) == 1, "the retry did not upload the picture again"
    assert json.loads(s.calls[-1][1])["attachments"][0]["key"] == KEY1
    assert transport._FILE_KEYS == {}


def test_a_rate_limit_on_a_picture_upload_is_a_rate_limit_error():
    s = Server(upload=lambda n: (429, json.dumps({"retry_after": 7})))
    with pytest.raises(bugreport.RateLimitedError) as e:
        _send(s, [_pic()])
    assert e.value.retry_after == 7


def test_a_reply_without_a_valid_key_is_rejected():
    s = Server(upload=lambda n: (201, json.dumps({"ok": True, "key": "../x"})))
    with pytest.raises(bugreport.LocalmError) as e:
        _send(s, [_pic()])
    assert e.value.stage == "attachment_rejected"


def test_the_whole_send_has_one_deadline_and_nothing_is_filed_after_it(monkeypatch):
    clock = {"t": 1000.0}
    monkeypatch.setattr(transport.time, "monotonic", lambda: clock["t"])
    s = Server()

    def slow_upload(n):
        clock["t"] += 10_000.0
        return 201, json.dumps({"ok": True, "key": KEY1, "bytes": 1})

    s.upload = slow_upload
    with pytest.raises(bugreport.LocalmError) as e:
        _send(s, [_pic()])
    assert e.value.stage == "timeout"
    assert all(c[0] != URL for c in s.calls), "phase 2 was never sent"


def test_each_request_of_a_send_with_files_gets_the_time_left_of_its_budget():
    s = Server()
    pic = _pic()
    _send(s, [pic])
    budget = transport.send_budget_s([pic])
    assert all(15.0 < c[3] <= budget + 0.001 for c in s.posts(""))


def test_the_send_budget_arithmetic():
    assert transport.send_budget_s() == 60.0
    big = att.Attachment("p.png", "image", "image/png", b"x" * 4_194_304, "0" * 64, 0, "")
    budget = transport.send_budget_s([big])
    assert budget == pytest.approx(60.0 + 4_194_304 / 102_400.0)
    assert budget > 15.0 * 2
    five = transport.send_budget_s([big] * 5)
    assert five == pytest.approx(60.0 + 5 * 4_194_304 / 102_400.0)
    assert five < transport.SEND_MAX_BUDGET_S
    assert transport.send_budget_s([big] * 20) == transport.SEND_MAX_BUDGET_S


# --------------------------- pictures saved beside a report ---------------------------

def _save_with(pictures, monkeypatch, **kw):
    monkeypatch.setattr(transport, "attachments_supported", lambda *a, **k: (True, ""))
    return bugreport.save_user_report("it froze", summary="froze", attachments=pictures, **kw)


def test_a_saved_report_lists_each_picture_and_keeps_the_pictures_beside_it(monkeypatch):
    pic = _pic()
    path = _save_with([pic], monkeypatch)
    text = path.read_text(encoding="utf-8")
    assert att.file_line(pic) in text.splitlines()
    assert "```" not in text.split("## Attachments")[1].split("## App state")[0]
    folder = att.sidecar_dir(path)
    assert sorted(p.name for p in folder.iterdir()) == ["01-shot.png", "manifest.json"]
    loaded = att.load_files(path, text)
    assert [p.data for p in loaded] == [pic.data] and loaded[0].sha256 == pic.sha256


def test_a_picture_whose_line_was_edited_out_is_not_sent(monkeypatch):
    pic = _pic()
    path = _save_with([pic], monkeypatch)
    text = path.read_text(encoding="utf-8").replace(att.file_line(pic), "")
    assert att.load_files(path, text) == []


def test_a_typed_attachments_heading_cannot_make_a_picture_appear(monkeypatch):
    path = bugreport.save_user_report("see below\n## Attachments\n- x.png (image/png, 9 bytes, sha256 "
                                      + "0" * 64 + ", uploaded when the report is sent)", summary="s")
    assert att.load_files(path, path.read_text(encoding="utf-8")) == []


def test_a_changed_or_missing_picture_is_refused_naming_the_file(monkeypatch):
    pic = _pic()
    path = _save_with([pic], monkeypatch)
    text = path.read_text(encoding="utf-8")
    folder = att.sidecar_dir(path)
    (folder / "01-shot.png").write_bytes(b"changed")
    with pytest.raises(att.AttachmentRefused) as e:
        att.load_files(path, text)
    assert "shot.png" in e.value.reason and "changed" in e.value.reason
    (folder / "01-shot.png").unlink()
    with pytest.raises(att.AttachmentRefused) as e:
        att.load_files(path, text)
    assert "shot.png" in e.value.reason and "missing" in e.value.reason


@pytest.mark.parametrize("manifest", ["not json", "{}", '[{"name": 1}]',
                                      '[{"name":"a.png","mime":"image/png","sha256":"x","bytes":1,"file":"../../x"}]'])
def test_a_damaged_manifest_is_refused(monkeypatch, manifest):
    pic = _pic()
    path = _save_with([pic], monkeypatch)
    (att.sidecar_dir(path) / "manifest.json").write_text(manifest, encoding="utf-8")
    with pytest.raises(att.AttachmentRefused):
        att.load_files(path, path.read_text(encoding="utf-8"))


def test_a_report_without_pictures_has_no_sidecar(monkeypatch):
    path = bugreport.save_user_report("plain", summary="s")
    assert not att.sidecar_dir(path).exists()
    assert att.load_files(path, path.read_text(encoding="utf-8")) == []


def test_when_the_pictures_cannot_be_saved_no_report_is_left_behind(monkeypatch):
    def boom(path, items):
        raise OSError("disk full")
    monkeypatch.setattr(persistence, "save_sidecar", boom)
    before = set((home_dir() / "bug-reports").glob("*")) if (home_dir() / "bug-reports").exists() else set()
    assert _save_with([_pic()], monkeypatch) is None
    after = set((home_dir() / "bug-reports").glob("*")) if (home_dir() / "bug-reports").exists() else set()
    assert after == before


def test_removing_a_report_removes_its_pictures(monkeypatch):
    path = _save_with([_pic()], monkeypatch)
    assert att.sidecar_dir(path).exists()
    assert att.remove_sidecar(path) is None
    assert not att.sidecar_dir(path).exists()
    assert att.remove_sidecar(path) is None


def test_the_saved_report_cap_counts_the_pictures_line_and_a_scrubbed_line_is_refused(monkeypatch):
    pic = _pic()
    monkeypatch.setattr(transport, "attachments_supported", lambda *a, **k: (True, ""))
    with pytest.raises(att.AttachmentRefused) as e:
        bugreport.save_user_report("x", summary="s", attachments=[pic], scrub=lambda t: t.replace("sha256", "SHA"))
    assert "shot.png" in e.value.reason


# ---------------------------------- the routes ----------------------------------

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


def _stage_picture(client, name="shot.png"):
    r = client.post("/api/bug-report/attachments",
                    json={"name": name, "data_b64": base64.b64encode(_png(7)).decode()})
    assert r.status_code == 200, r.text
    return r.json()


def test_with_a_server_that_stores_pictures_a_picture_stages_as_sendable_and_saves(client, monkeypatch):
    monkeypatch.setattr(transport, "attachments_supported", lambda *a, **k: (True, ""))
    d = _stage_picture(client)
    assert d["sendable"] is True and d["reason"] == ""
    cap = client.get("/api/bug-report/attachments/capability").json()
    assert cap["images"] is True and cap["reason"] == ""
    r = client.post("/api/bug-report", json={"description": "froze", "attachment_ids": [d["id"]]})
    assert r.status_code == 200, r.text
    text = r.json()["report_markdown"]
    assert f"sha256 {d['sha256']}, uploaded when the report is sent)" in text


def test_the_send_route_uploads_the_saved_pictures_with_the_report(client, monkeypatch):
    monkeypatch.setattr(transport, "attachments_supported", lambda *a, **k: (True, ""))
    d = _stage_picture(client)
    saved = client.post("/api/bug-report", json={"description": "froze", "attachment_ids": [d["id"]]}).json()
    seen = {}

    def fake_upload(title, text, **kw):
        seen.update(kw)
        return {"url": "https://github.com/x/y/issues/9"}

    monkeypatch.setattr(bugreport, "upload_report", fake_upload)
    r = client.post("/api/bug-report/send", json={"filename": saved["filename"], "sha256": saved["report_sha256"]})
    assert r.status_code == 200 and r.json()["uploaded"] is True
    assert [a.sha256 for a in seen["attachments"]] == [d["sha256"]]
    assert seen["attachments"][0].data


def test_the_send_route_refuses_a_missing_picture_with_its_name_and_sends_nothing(client, monkeypatch):
    monkeypatch.setattr(transport, "attachments_supported", lambda *a, **k: (True, ""))
    d = _stage_picture(client)
    saved = client.post("/api/bug-report", json={"description": "froze", "attachment_ids": [d["id"]]}).json()
    folder = home_dir() / "bug-reports" / saved["filename"].replace(".md", ".attachments")
    (folder / "01-shot.png").unlink()
    sent = []
    monkeypatch.setattr(bugreport, "upload_report", lambda *a, **k: sent.append(1))
    r = client.post("/api/bug-report/send", json={"filename": saved["filename"], "sha256": saved["report_sha256"]})
    assert r.status_code == 409 and "shot.png" in r.json()["detail"] and "missing" in r.json()["detail"]
    assert sent == []


def test_a_report_without_pictures_is_sent_with_an_empty_attachment_list(client, monkeypatch):
    saved = client.post("/api/bug-report", json={"description": "froze"}).json()
    seen = {}
    monkeypatch.setattr(bugreport, "upload_report", lambda title, text, **kw: seen.update(kw) or {})
    r = client.post("/api/bug-report/send", json={"filename": saved["filename"], "sha256": saved["report_sha256"]})
    assert r.status_code == 200 and seen["attachments"] == []


def test_the_send_route_budget_outlasts_the_send_deadline_by_a_margin(client, monkeypatch):
    monkeypatch.setattr(transport, "attachments_supported", lambda *a, **k: (True, ""))
    d = _stage_picture(client)
    saved = client.post("/api/bug-report", json={"description": "froze", "attachment_ids": [d["id"]]}).json()
    import localm.inference.routes.admin as admin
    seen = {}
    real = admin.run_in_threadpool_bounded

    async def spy(fn, *, timeout, **kw):
        seen["timeout"] = timeout
        return await real(fn, timeout=timeout, **kw)

    monkeypatch.setattr(admin, "run_in_threadpool_bounded", spy)
    monkeypatch.setattr(bugreport, "upload_report", lambda *a, **k: {})
    client.post("/api/bug-report/send", json={"filename": saved["filename"], "sha256": saved["report_sha256"]})
    pic = att.Attachment("shot.png", "image", "image/png", b"x" * len(_png(7)), "0" * 64, 0, "")
    assert seen["timeout"] == pytest.approx(transport.send_budget_s([pic]) + 10.0)
    assert seen["timeout"] > transport.send_budget_s([pic])


# ------------------------------------- the CLI -------------------------------------

def test_attach_of_a_picture_works_when_the_server_stores_pictures(cli_runner, tmp_path, monkeypatch):
    from localm.cli import main
    monkeypatch.setattr(transport, "attachments_supported", lambda *a, **k: (True, ""))
    p = tmp_path / "shot.png"
    p.write_bytes(_png(3))
    result = cli_runner.invoke(main, ["bug-report", "-m", "froze", "--no-log", "--attach", str(p)])
    assert result.exit_code == 0, result.output
    saved = sorted((home_dir() / "bug-reports").glob("bug-*.md"))[-1]
    assert att.sidecar_dir(saved).exists()
    assert len(att.load_files(saved, saved.read_text(encoding="utf-8"))) == 1


def test_attach_of_a_picture_stops_with_the_servers_reason_when_it_cannot_store_it(
        cli_runner, tmp_path, monkeypatch):
    from localm.cli import main
    # A server without file storage answers the question; the live server is not asked.
    server = Server(caps=(404, {"error": "not found"}))
    monkeypatch.setattr(transport, "_urllib_opener", server)
    p = tmp_path / "shot.png"
    p.write_bytes(_png(3))
    result = cli_runner.invoke(main, ["bug-report", "-m", "froze", "--no-log", "--attach", str(p)])
    assert result.exit_code == 1 and "cannot store files" in " ".join(result.output.split())
    assert [c[0].rsplit("/", 1)[-1] for c in server.calls] == ["attachments"]


# ------------------------------- the server's storage limit -------------------------------

def test_a_full_server_refuses_the_picture_with_a_message_that_says_text_reports_still_send():
    s = Server(upload=lambda n: (507, json.dumps({"error": "picture storage is full for now", "reason": "quota"})))
    with pytest.raises(bugreport.LocalmError) as e:
        _send(s, [_pic()])
    assert e.value.stage == "attachments_full"
    assert "a report without files still sends" in e.value.hint
    assert all(c[0] != URL for c in s.calls), "the report was never posted"


def test_a_server_that_fills_up_between_the_upload_and_the_filing_says_so_and_keeps_the_keys():
    s = Server(report=lambda body: (507, json.dumps(
        {"error": "picture storage is full for now", "reason": "quota", "filed": False})))
    with pytest.raises(bugreport.LocalmError) as e:
        _send(s, [_pic()])
    assert e.value.stage == "attachments_full"
    assert transport._FILE_KEYS, "the keys stay for a retry"


def test_a_text_report_is_unaffected_by_a_full_server():
    s = Server(upload=lambda n: (507, json.dumps({"reason": "quota"})))
    assert _send(s, [])["number"] == 9
    assert len(s.posts("/attachments")) == 0


def test_a_server_not_accepting_pictures_is_not_support_with_the_limit_in_the_reason():
    ok, reason = transport.attachments_supported(
        URL, "tok", opener=Server(caps=(200, {"ok": True, "accepting": False, "reason": "quota"})))
    assert ok is False and "storage limit" in reason and "Reports without files still send" in reason
    transport._CAPABILITY.clear()
    ok2, reason2 = transport.attachments_supported(
        URL, "tok", opener=Server(caps=(200, {"ok": True, "accepting": False, "reason": "unavailable"})))
    assert ok2 is False and "right now" in reason2
    transport._CAPABILITY.clear()
    assert transport.attachments_supported(
        URL, "tok", opener=Server(caps=(200, {"ok": True, "accepting": True,
                                              "types": ["image/png", "image/jpeg"]})))[0] is True


# ------------------------- every way a report with pictures leaves -------------------------

def test_the_save_reply_names_the_files_folder_only_when_there_are_pictures(client, monkeypatch):
    monkeypatch.setattr(transport, "attachments_supported", lambda *a, **k: (True, ""))
    plain = client.post("/api/bug-report", json={"description": "froze"}).json()
    assert "files_folder" not in plain
    d = _stage_picture(client)
    saved = client.post("/api/bug-report", json={"description": "froze", "attachment_ids": [d["id"]]}).json()
    assert saved["files_folder"].endswith(".attachments")
    assert bugreport.saved_files_folder(saved["filename"]) is not None
    assert bugreport.saved_files_folder(plain["filename"]) is None


def test_the_email_and_by_hand_choices_say_the_pictures_are_not_in_the_email(monkeypatch, capsys):
    from localm.bugreport import consent
    pic = _pic()
    path = _save_with([pic], monkeypatch)
    for choice in ("2", "3"):
        capsys.readouterr()
        consent.offer_to_send("froze", path, "", interactive=True, prompt=lambda _t, c=choice: c,
                              open_browser=lambda url: True)
        out = " ".join(capsys.readouterr().out.split())
        assert "not part of an email" in out and ".attachments" in out, choice
    plain = bugreport.save_user_report("plain", summary="s")
    capsys.readouterr()
    consent.offer_to_send("s", plain, "", interactive=True, prompt=lambda _t: "3", open_browser=lambda url: True)
    assert "not part of an email" not in capsys.readouterr().out


def test_the_cli_send_uploads_the_saved_pictures(monkeypatch):
    from localm.bugreport import consent
    pic = _pic()
    path = _save_with([pic], monkeypatch)
    seen = {}
    monkeypatch.setattr(bugreport, "upload_config", lambda: (URL, "tok"))
    monkeypatch.setattr(bugreport, "upload_report", lambda title, body, **kw: seen.update(kw) or {"url": "u"})
    assert consent.offer_to_send("froze", path, "", send_anyway=True) is True
    assert [a.data for a in seen["attachments"]] == [pic.data]
    seen.clear()
    consent.offer_to_send("froze", path, "", interactive=True, prompt=lambda _t: "1")
    assert [a.data for a in seen["attachments"]] == [pic.data]


def test_the_cli_refuses_to_send_when_a_saved_picture_is_missing(monkeypatch, capsys):
    from localm.bugreport import consent
    path = _save_with([_pic()], monkeypatch)
    (att.sidecar_dir(path) / "01-shot.png").unlink()
    sent = []
    monkeypatch.setattr(bugreport, "upload_config", lambda: (URL, "tok"))
    monkeypatch.setattr(bugreport, "upload_report", lambda *a, **k: sent.append(1))
    assert consent.offer_to_send("froze", path, "", send_anyway=True) is False
    assert sent == [] and "Nothing was sent" in " ".join(capsys.readouterr().out.split())


# ------------------------------ feedback and suggestion ------------------------------

def _json_file(name="flow.json"):
    return att.sanitize(name, b'{"note": "hello"}')


@pytest.fixture
def stores_pictures(monkeypatch):
    monkeypatch.setattr(transport, "attachments_supported", lambda *a, **k: (True, ""))


@pytest.mark.parametrize("kind", ["feedback", "suggestion"])
def test_feedback_and_suggestion_carry_a_text_file_and_a_picture_beside_them(kind, stores_pictures):
    pic, doc = _pic(), _json_file()
    path = bugreport.save_feedback("Please add dark mode", kind, attachments=[pic, doc])
    text = path.read_text(encoding="utf-8")
    assert path.name.startswith(kind + "-")
    assert "## Attachments" in text and att.file_line(pic) in text.splitlines()
    assert att.file_line(doc) in text.splitlines()
    assert '"note": "hello"' not in text
    assert text.index("Please add dark mode") < text.index("## Attachments") < text.index("localm ")
    loaded = att.load_files(path, text)
    assert [p.data for p in loaded] == [pic.data, doc.data]
    assert [p.kind for p in loaded] == ["image", "text"]


def test_a_feedback_without_files_is_what_it_was_before(stores_pictures):
    path = bugreport.save_feedback("Thanks", "feedback")
    assert "## Attachments" not in path.read_text(encoding="utf-8")
    assert not att.sidecar_dir(path).exists()
    assert bugreport.build_feedback("Thanks") == bugreport.build_feedback("Thanks", ())


def test_feedback_files_are_scrubbed_like_a_bug_reports(stores_pictures):
    doc = att.sanitize("c.yaml", b"name: demo\napi_key: sk-live-abcdef0123456789\n")
    text = bugreport.save_feedback("hello", "suggestion", attachments=[doc]).read_text(encoding="utf-8")
    assert "sk-live-abcdef0123456789" not in text


def test_feedback_longer_than_the_server_keeps_is_refused_with_files_and_nothing_is_written(stores_pictures, monkeypatch):
    monkeypatch.setattr("localm.bugreport.persistence.REPORT_MAX_CHARS", 100)
    before = sorted((home_dir() / "bug-reports").glob("*")) if (home_dir() / "bug-reports").exists() else []
    with pytest.raises(att.AttachmentRefused):
        bugreport.save_feedback("hello " * 40, "feedback", attachments=[_json_file()])
    after = sorted((home_dir() / "bug-reports").glob("*")) if (home_dir() / "bug-reports").exists() else []
    assert after == before


def test_files_are_not_counted_against_the_text_the_server_keeps(stores_pictures):
    big = [att.sanitize(f"{n}.txt", (c * 30000).encode()) for n, c in (("a", "x"), ("b", "y"), ("c", "z"))]
    path = bugreport.save_feedback("hello", "feedback", attachments=big)
    assert path is not None and len(path.read_text(encoding="utf-8")) < att.REPORT_MAX_CHARS


def test_an_edited_text_keeps_the_carried_picture_whose_line_it_still_lists(stores_pictures):
    pic = _pic()
    first = bugreport.save_feedback("Idea", "feedback", attachments=[pic])
    shown = first.read_text(encoding="utf-8")
    carried = att.load_files(first, shown)
    second = bugreport.save_feedback(shown + "\nMore words\n", "feedback", edited=True, carried=carried)
    text = second.read_text(encoding="utf-8")
    assert "More words" in text
    assert [p.data for p in att.load_files(second, text)] == [pic.data]


def test_an_edited_text_that_drops_the_picture_line_drops_the_picture(stores_pictures):
    pic = _pic()
    first = bugreport.save_feedback("Idea", "feedback", attachments=[pic])
    shown = first.read_text(encoding="utf-8")
    carried = att.load_files(first, shown)
    cut = "\n".join(l for l in shown.splitlines() if l != att.file_line(pic))
    second = bugreport.save_feedback(cut, "feedback", edited=True, carried=carried)
    assert not att.sidecar_dir(second).exists()
    assert att.load_files(second, second.read_text(encoding="utf-8")) == []


def test_an_edited_text_cannot_list_a_picture_it_does_not_hold(stores_pictures):
    fake = att.file_line(_pic())
    with pytest.raises(att.AttachmentRefused):
        bugreport.save_feedback("Idea\n" + fake, "feedback", edited=True)
    first = bugreport.save_feedback("Idea", "feedback", attachments=[_pic("a.png", 1)])
    shown = first.read_text(encoding="utf-8")
    changed = shown.replace("a.png", "renamed.png")
    with pytest.raises(att.AttachmentRefused):
        bugreport.save_feedback(changed, "feedback", edited=True,
                                carried=att.load_files(first, shown))


def test_an_edited_text_takes_no_new_files(stores_pictures):
    with pytest.raises(att.AttachmentRefused):
        bugreport.save_feedback("Idea", "feedback", edited=True, attachments=[_pic()])


@pytest.mark.parametrize("kind", ["feedback", "suggestion"])
def test_the_feedback_route_saves_staged_files_and_names_the_files_folder(kind, client, stores_pictures):
    pic = _stage_picture(client)
    doc = client.post("/api/bug-report/attachments",
                      json={"name": "flow.json", "data_b64": base64.b64encode(b'{"a": 1}').decode()}).json()
    r = client.post("/api/feedback", json={"kind": kind, "text": "Please add X",
                                           "attachment_ids": [pic["id"], doc["id"]]})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["files_folder"].endswith(".attachments")
    assert f"sha256 {pic['sha256']}, uploaded when the report is sent)" in body["report_markdown"]
    assert '"a": 1' not in body["report_markdown"]
    assert f"sha256 {doc['sha256']}, uploaded when the report is sent)" in body["report_markdown"]
    saved = next(home_dir().glob("bug-reports/*.attachments/*flow.json"))
    assert '"a": 1' in saved.read_text(encoding="utf-8")
    again = client.post("/api/feedback", json={"kind": kind, "text": "again", "attachment_ids": [pic["id"]]})
    assert again.status_code == 400, "a staged file is used once"


def test_the_feedback_route_without_files_has_no_folder_and_a_bad_id_is_a_400(client, stores_pictures):
    ok = client.post("/api/feedback", json={"kind": "feedback", "text": "hi"})
    assert ok.status_code == 200 and "files_folder" not in ok.json()
    bad = client.post("/api/feedback", json={"kind": "feedback", "text": "hi", "attachment_ids": ["nope"]})
    assert bad.status_code == 400
    worse = client.post("/api/feedback", json={"kind": "feedback", "text": "hi", "attachment_ids": "x"})
    assert worse.status_code == 400


def test_the_feedback_route_edit_carries_the_pictures_and_replaces_the_draft(client, stores_pictures):
    pic = _stage_picture(client)
    first = client.post("/api/feedback", json={"kind": "suggestion", "text": "Idea",
                                               "attachment_ids": [pic["id"]]}).json()
    old_folder = bugreport.saved_files_folder(first["filename"])
    assert old_folder
    edited = client.post("/api/feedback", json={
        "kind": "suggestion", "text": first["report_markdown"] + "\nMore\n", "edited": True,
        "replaces": {"filename": first["filename"], "sha256": first["report_sha256"]}})
    assert edited.status_code == 200, edited.text
    body = edited.json()
    assert body["replaced"] is True and body["files_folder"]
    assert bugreport.saved_files_folder(first["filename"]) is None, "the old pictures are gone"
    pics = bugreport.load_saved_files(body["filename"], body["report_markdown"])
    assert [p.sha256 for p in pics] == [pic["sha256"]]


def test_the_feedback_route_edit_of_a_draft_whose_saved_picture_changed_is_a_400(client, stores_pictures):
    pic = _stage_picture(client)
    first = client.post("/api/feedback", json={"kind": "suggestion", "text": "Idea",
                                               "attachment_ids": [pic["id"]]}).json()
    folder = Path(bugreport.saved_files_folder(first["filename"]))
    saved = next(p for p in folder.iterdir() if p.name != "manifest.json")
    saved.write_bytes(b"changed after it was saved")
    edited = client.post("/api/feedback", json={
        "kind": "suggestion", "text": first["report_markdown"] + "\nMore\n", "edited": True,
        "replaces": {"filename": first["filename"], "sha256": first["report_sha256"]}})
    assert edited.status_code == 400, edited.text
    assert "changed after it was saved" in edited.text
    assert bugreport.saved_files_folder(first["filename"]), "the old draft keeps its folder"


def test_the_feedback_route_edit_refuses_new_files_and_a_made_up_picture_line(client, stores_pictures):
    pic = _stage_picture(client)
    r = client.post("/api/feedback", json={"kind": "feedback", "text": "x", "edited": True,
                                           "attachment_ids": [pic["id"]]})
    assert r.status_code == 400
    made_up = client.post("/api/feedback", json={
        "kind": "feedback", "edited": True,
        "text": "Idea\n" + att.file_line(_pic())})
    assert made_up.status_code == 400
    assert "not attached" in made_up.json()["detail"]


def test_a_feedback_picture_is_uploaded_when_the_saved_text_is_sent(client, stores_pictures, monkeypatch):
    pic = _stage_picture(client)
    saved = client.post("/api/feedback", json={"kind": "suggestion", "text": "Idea",
                                               "attachment_ids": [pic["id"]]}).json()
    seen = {}
    monkeypatch.setattr(bugreport, "upload_report",
                        lambda title, text, **kw: seen.update(kw) or {"url": "https://github.com/x/y/issues/9"})
    r = client.post("/api/bug-report/send", json={"filename": saved["filename"], "sha256": saved["report_sha256"]})
    assert r.status_code == 200 and r.json()["uploaded"] is True, r.text
    assert [a.sha256 for a in seen["attachments"]] == [pic["sha256"]]
    assert seen["kind"] == "suggestion"


def test_the_cli_feedback_takes_attach_and_saves_the_files(cli_runner, tmp_path, stores_pictures):
    from localm.cli import main
    p = tmp_path / "shot.png"
    p.write_bytes(_png(3))
    d = tmp_path / "flow.json"
    d.write_text('{"x": 1}')
    result = cli_runner.invoke(main, ["feedback", "-m", "Please add X", "--suggestion",
                                      "--attach", str(p), "--attach", str(d)])
    assert result.exit_code == 0, result.output
    saved = sorted((home_dir() / "bug-reports").glob("suggestion-*.md"))[-1]
    text = saved.read_text(encoding="utf-8")
    assert '"x": 1' not in text
    loaded = att.load_files(saved, text)
    assert sorted(f.name for f in loaded) == ["flow.json", "shot.png"]
    assert any(b'"x": 1' in f.data for f in loaded)


def test_the_cli_feedback_refuses_a_file_that_cannot_be_attached_and_saves_nothing(cli_runner, tmp_path):
    from localm.cli import main
    bad = tmp_path / "tool.exe"
    bad.write_bytes(b"MZ\x00\x00binary")
    before = list((home_dir() / "bug-reports").glob("feedback-*.md")) if (home_dir() / "bug-reports").exists() else []
    result = cli_runner.invoke(main, ["feedback", "-m", "hello", "--attach", str(bad)])
    assert result.exit_code == 1 and "Not attached" in result.output
    after = list((home_dir() / "bug-reports").glob("feedback-*.md")) if (home_dir() / "bug-reports").exists() else []
    assert after == before


# ----------------- a cleaned JSON file survives the editable review unchanged -----------------

def test_the_text_scrub_leaves_an_already_redacted_json_value_exactly_as_it_is():
    text = '{"api_key": "<redacted>", "password": \'<redacted>\', "n": 1}\n  "token": "<redacted>"\n'
    assert bugreport._scrub_secrets(text) == text


@pytest.mark.parametrize("disguised", ['"<redacted>real-secret-value"', '"x<redacted>"'])
def test_the_text_scrub_still_redacts_a_value_that_only_starts_like_a_redaction(disguised):
    out = bugreport._scrub_secrets('{"api_key": ' + disguised + "}")
    assert "real-secret-value" not in out and "x<redacted>" not in out


def test_an_edit_of_a_suggestion_with_a_cleaned_json_file_is_not_reported_as_changed(client, stores_pictures):
    doc = client.post("/api/bug-report/attachments", json={
        "name": "flow.json",
        "data_b64": base64.b64encode(b'{"api_key": "sk-test-0123456789abcdef", "steps": 20}').decode()}).json()
    first = client.post("/api/feedback", json={
        "kind": "suggestion", "text": 'Idea\n\n{"api_key": "<redacted>"}',
        "attachment_ids": [doc["id"]]}).json()
    assert '"api_key": "<redacted>"' in first["report_markdown"]
    saved = next(home_dir().glob("bug-reports/*.attachments/*flow.json"))
    assert '"api_key": "<redacted>"' in saved.read_text(encoding="utf-8")
    edited = client.post("/api/feedback", json={
        "kind": "suggestion", "text": first["report_markdown"].replace("Idea", "Idea, with more", 1),
        "edited": True, "replaces": {"filename": first["filename"], "sha256": first["report_sha256"]}})
    assert edited.status_code == 200, edited.text
    body = edited.json()
    assert body["text_changed"] is False
    assert '"api_key": "<redacted>"' in body["report_markdown"]


# ----------- a report that lists a picture which is not saved with it is never sent -----------

def _listed_but_missing(monkeypatch):
    pic = _pic()
    path = _save_with([pic], monkeypatch)
    import shutil
    shutil.rmtree(att.sidecar_dir(path))
    return pic, path


def test_load_pictures_with_require_all_refuses_a_picture_line_with_no_saved_picture(monkeypatch):
    pic, path = _listed_but_missing(monkeypatch)
    text = path.read_text(encoding="utf-8")
    assert att.load_files(path, text) == []
    with pytest.raises(att.AttachmentRefused) as e:
        att.load_files(path, text, require_all=True)
    assert "not saved with it" in e.value.reason


def test_a_picture_line_edited_by_hand_is_refused_at_send_and_a_removed_line_is_not(monkeypatch):
    pic = _pic()
    path = _save_with([pic], monkeypatch)
    text = path.read_text(encoding="utf-8")
    edited = text.replace("shot.png", "renamed.png")
    with pytest.raises(att.AttachmentRefused):
        att.load_files(path, edited, require_all=True)
    removed = "\n".join(l for l in text.splitlines() if l != att.file_line(pic))
    assert att.load_files(path, removed, require_all=True) == []


def test_the_send_route_refuses_a_report_whose_picture_folder_is_gone_and_sends_nothing(client, monkeypatch):
    monkeypatch.setattr(transport, "attachments_supported", lambda *a, **k: (True, ""))
    d = _stage_picture(client)
    saved = client.post("/api/bug-report", json={"description": "froze", "attachment_ids": [d["id"]]}).json()
    import shutil
    shutil.rmtree(bugreport.saved_files_folder(saved["filename"]))
    sent = []
    monkeypatch.setattr(bugreport, "upload_report", lambda *a, **k: sent.append(1))
    r = client.post("/api/bug-report/send", json={"filename": saved["filename"], "sha256": saved["report_sha256"]})
    assert r.status_code == 409 and "not saved with it" in r.json()["detail"]
    assert sent == []


def test_the_cli_send_refuses_a_report_whose_picture_folder_is_gone(monkeypatch, capsys):
    from localm.bugreport import consent
    pic, path = _listed_but_missing(monkeypatch)
    sent = []
    monkeypatch.setattr(bugreport, "upload_config", lambda: (URL, "tok"))
    monkeypatch.setattr(bugreport, "upload_report", lambda *a, **k: sent.append(1))
    assert consent.offer_to_send("froze", path, "", send_anyway=True) is False
    assert sent == [] and "Nothing was sent" in " ".join(capsys.readouterr().out.split())


def test_text_with_picture_lines_and_no_saved_file_is_not_sent(monkeypatch, capsys):
    from localm.bugreport import consent
    text = "# t\n\n## Attachments\n" + att.file_line(_pic()) + "\n"
    sent = []
    monkeypatch.setattr(bugreport, "upload_config", lambda: (URL, "tok"))
    monkeypatch.setattr(bugreport, "upload_report", lambda *a, **k: sent.append(1))
    assert consent.offer_to_send("t", None, text, send_anyway=True) is False
    assert sent == []


def test_the_cli_feedback_with_a_picture_sends_nothing_when_it_cannot_be_saved(cli_runner, tmp_path, stores_pictures, monkeypatch):
    from localm.cli import main
    p = tmp_path / "shot.png"
    p.write_bytes(_png(3))
    sent = []
    monkeypatch.setattr(bugreport, "save_feedback", lambda *a, **k: None)
    monkeypatch.setattr(bugreport, "upload_config", lambda: (URL, "tok"))
    monkeypatch.setattr(bugreport, "upload_report", lambda *a, **k: sent.append(1))
    result = cli_runner.invoke(main, ["feedback", "-m", "Idea", "--send", "--attach", str(p)])
    assert result.exit_code == 1 and "Nothing was sent" in " ".join(result.output.split())
    assert sent == []


def test_the_cli_bug_report_with_a_picture_sends_nothing_when_it_cannot_be_saved(cli_runner, tmp_path, stores_pictures, monkeypatch):
    from localm.cli import main
    p = tmp_path / "shot.png"
    p.write_bytes(_png(3))
    sent = []
    monkeypatch.setattr(bugreport, "save_user_report", lambda *a, **k: None)
    monkeypatch.setattr(bugreport, "upload_config", lambda: (URL, "tok"))
    monkeypatch.setattr(bugreport, "upload_report", lambda *a, **k: sent.append(1))
    result = cli_runner.invoke(main, ["bug-report", "-m", "froze", "--no-log", "--send", "--attach", str(p)])
    assert result.exit_code == 1 and "Nothing was sent" in " ".join(result.output.split())
    assert sent == []


def test_replacing_a_draft_whose_file_is_already_gone_still_removes_its_pictures(stores_pictures):
    path = bugreport.save_feedback("Idea", "feedback", attachments=[_pic()])
    text = path.read_text(encoding="utf-8")
    digest = bugreport.report_digest(text)
    path.unlink()
    assert att.sidecar_dir(path).is_dir()
    assert bugreport.remove_feedback_draft(path.name, digest, "feedback") is None
    assert not att.sidecar_dir(path).exists()


def test_the_stage_route_counts_the_files_of_each_card_on_its_own(client, stores_pictures):
    def stage(group, i):
        return client.post("/api/bug-report/attachments", json={
            "name": f"f{i}.txt", "data_b64": base64.b64encode(b"hello").decode(), "group": group})
    assert all(stage("bug", i).status_code == 200 for i in range(5))
    assert stage("bug", 5).status_code == 400
    ok = stage("feedback", 0)
    assert ok.status_code == 200 and ok.json()["name"] == "f0.txt"
    assert stage("Not A Group!", 9).status_code == 400


# ---------------- the CLI names pictures and their folder, and bounds what it reads ----------------

def test_the_menu_names_the_pictures_the_send_choice_uploads(monkeypatch, capsys):
    from localm.bugreport import consent
    pic = _pic()
    path = _save_with([pic], monkeypatch)
    monkeypatch.setattr(bugreport, "upload_config", lambda: (URL, "tok"))
    sent = []
    monkeypatch.setattr(bugreport, "upload_report", lambda *a, **k: sent.append(k["attachments"]) or {"url": None})
    consent.offer_to_send("froze", path, "", prompt=lambda _t: "1")
    shown = " ".join(capsys.readouterr().out.split())
    assert "characters in the issue and your 1 file: shot.png" in shown
    assert "Uploading 1 file with the report" in shown and "shot.png" in shown
    assert len(sent) == 1 and len(sent[0]) == 1


def test_send_names_the_pictures_before_it_uploads_them(monkeypatch, capsys):
    from localm.bugreport import consent
    path = _save_with([_pic()], monkeypatch)
    monkeypatch.setattr(bugreport, "upload_config", lambda: (URL, "tok"))
    monkeypatch.setattr(bugreport, "upload_report", lambda *a, **k: {"url": None})
    assert consent.offer_to_send("froze", path, "", auto_send=True) is True
    assert "Uploading 1 file with the report" in " ".join(capsys.readouterr().out.split())


def test_the_cli_says_where_text_files_and_pictures_are_kept(cli_runner, tmp_path, stores_pictures):
    from localm.cli import main
    pic = tmp_path / "shot.png"
    pic.write_bytes(_png(3))
    note = tmp_path / "flow.json"
    note.write_text('{"a": 1}', encoding="utf-8")
    result = cli_runner.invoke(main, ["feedback", "-m", "Idea", "--attach", str(pic), "--attach", str(note)])
    out = " ".join(result.output.split())
    assert "Text files (flow.json) are kept in" in out
    assert "Pictures (shot.png) are kept in" in out and ".attachments" in out
    assert "uploaded with the text only when you send it" in out


def test_a_huge_file_is_refused_before_it_is_read_whole(cli_runner, tmp_path, stores_pictures, monkeypatch):
    from localm.cli import main, maintenance
    big = tmp_path / "huge.log"
    with big.open("wb") as f:
        f.truncate(maintenance._ATTACH_READ_LIMIT + 10)
    reads = []
    real_open = Path.open

    class _Spy:
        def __init__(self, handle):
            self._handle = handle

        def __enter__(self):
            self._handle.__enter__()
            return self

        def __exit__(self, *exc):
            return self._handle.__exit__(*exc)

        def read(self, size=-1):
            reads.append(size)
            return self._handle.read(size)

    def spy_open(self, *args, **kwargs):
        handle = real_open(self, *args, **kwargs)
        return _Spy(handle) if self == big else handle

    monkeypatch.setattr(Path, "open", spy_open)
    result = cli_runner.invoke(main, ["feedback", "-m", "Idea", "--attach", str(big)])
    assert result.exit_code == 1
    assert "larger than" in " ".join(result.output.split())
    assert reads == [maintenance._ATTACH_READ_LIMIT + 1]


def test_a_server_that_never_recorded_a_sweep_is_logged(caplog):
    import logging
    with caplog.at_level(logging.WARNING, logger="localm"):
        transport.attachments_supported(URL, "tok", opener=Server(caps=(200, {"ok": True, "last_sweep": None, "sweep_age_hours": None})))
    assert any("no sweep" in r.getMessage() for r in caplog.records)


def test_a_failed_sweep_is_logged_with_its_error(caplog):
    import logging
    caps = {"ok": True, "sweep_age_hours": 2, "last_sweep": {"error": "no issue token (status 502)"}}
    with caplog.at_level(logging.WARNING, logger="localm"):
        transport.attachments_supported(URL, "tok", opener=Server(caps=(200, caps)))
    assert any("no issue token" in r.getMessage() for r in caplog.records)


# ------------------- replace in one step, list the group, permissions -------------------

def _b64_png(seed=7):
    return base64.b64encode(_png(seed)).decode()


def _stage_in(client, group, name="shot.png", **extra):
    return client.post("/api/bug-report/attachments",
                       json={"name": name, "data_b64": _b64_png(), "group": group, **extra})


def test_a_staged_file_is_replaced_in_one_step_and_the_old_one_is_gone(client):
    first = _stage_in(client, "bug").json()
    second = _stage_in(client, "bug", replaces=first["id"])
    assert second.status_code == 200, second.text
    listed = client.get("/api/bug-report/attachments", params={"group": "bug"}).json()["files"]
    assert [f["id"] for f in listed] == [second.json()["id"]]
    assert second.json()["name"] == "shot.png", "the replaced file's name is free again"


def test_a_refused_replacement_leaves_the_old_file_staged(client):
    first = _stage_in(client, "bug").json()
    bad = client.post("/api/bug-report/attachments", json={
        "name": "x.png", "data_b64": base64.b64encode(b"not a picture at all").decode(),
        "group": "bug", "replaces": first["id"]})
    assert bad.status_code == 400
    listed = client.get("/api/bug-report/attachments", params={"group": "bug"}).json()["files"]
    assert [f["id"] for f in listed] == [first["id"]]


def test_a_file_can_replace_one_when_the_group_is_full_but_a_new_one_cannot(client):
    ids = [_stage_in(client, "bug", name=f"p{i}.png").json()["id"] for i in range(5)]
    assert _stage_in(client, "bug", name="extra.png").status_code == 400
    replaced = _stage_in(client, "bug", name="p0.png", replaces=ids[0])
    assert replaced.status_code == 200, replaced.text
    assert len(client.get("/api/bug-report/attachments", params={"group": "bug"}).json()["files"]) == 5


def test_a_file_cannot_replace_one_of_another_group_or_an_unknown_id(client):
    other = _stage_in(client, "feedback").json()
    assert _stage_in(client, "bug", replaces=other["id"]).status_code == 400
    assert _stage_in(client, "bug", replaces="0" * 32).status_code == 400
    assert client.post("/api/bug-report/attachments", json={
        "name": "a.png", "data_b64": _b64_png(), "group": "bug", "replaces": 5}).status_code == 400
    still = client.get("/api/bug-report/attachments", params={"group": "feedback"}).json()["files"]
    assert [f["id"] for f in still] == [other["id"]]


def test_the_page_can_list_the_staged_files_of_its_group_after_a_reload(client):
    a = _stage_in(client, "bug", name="a.png").json()
    _stage_in(client, "feedback", name="b.png")
    listed = client.get("/api/bug-report/attachments", params={"group": "bug"})
    assert listed.status_code == 200
    files = listed.json()["files"]
    assert [f["id"] for f in files] == [a["id"]]
    assert files[0]["preview"].startswith("data:image/png;base64,") and files[0]["sendable"] in (True, False)
    assert client.get("/api/bug-report/attachments", params={"group": "BAD GROUP"}).status_code == 400


def test_the_files_folder_and_its_files_are_made_readable_by_the_owner_only(tmp_path, monkeypatch):
    import sys
    monkeypatch.setattr(sys, "platform", "linux")
    modes = {}
    real = Path.chmod

    def spy(self, mode, *a, **k):
        modes[self.name] = mode
        return real(self, mode, *a, **k)
    monkeypatch.setattr(Path, "chmod", spy)
    report = tmp_path / "bug-1.md"
    report.write_text("# r\n", encoding="utf-8")
    att.save_sidecar(report, [_pic()])
    assert modes["bug-1.attachments"] == 0o700
    files = [n for n in modes if n != "bug-1.attachments"]
    assert len(files) == 2 and all(modes[n] == 0o600 for n in files)


def test_on_windows_no_rights_of_the_files_folder_are_changed(tmp_path, monkeypatch):
    import sys
    monkeypatch.setattr(sys, "platform", "win32")
    calls = []
    monkeypatch.setattr(Path, "chmod", lambda self, *a, **k: calls.append(self.name))
    report = tmp_path / "bug-2.md"
    report.write_text("# r\n", encoding="utf-8")
    att.save_sidecar(report, [_pic()])
    assert calls == []
    assert (tmp_path / "bug-2.attachments" / "manifest.json").exists()


def test_listing_the_staged_files_does_not_ask_the_bug_report_server(client, monkeypatch):
    asked = []
    monkeypatch.setattr(transport, "attachments_supported", lambda *a, **k: asked.append(1) or (True, ""))
    _stage_in(client, "bug", name="a.png")
    asked.clear()
    listed = client.get("/api/bug-report/attachments", params={"group": "bug"})
    assert listed.status_code == 200 and len(listed.json()["files"]) == 1
    assert listed.json()["files"][0]["checked"] is False, "a picture is listed as not checked"
    assert asked == [], "the list made no request to the bug-report server"


def test_a_staged_file_is_listed_attached_and_forgotten_only_by_the_caller_that_staged_it(client, monkeypatch):
    from localm.inference import http_server as hs
    monkeypatch.setattr(hs, "principal_id", lambda request: request.headers.get("x-test-who"))
    monkeypatch.setattr(hs, "job_owner_ok",
                        lambda request, owner: owner is None or owner == request.headers.get("x-test-who"))
    monkeypatch.setattr(transport, "attachments_supported", lambda *a, **k: (True, ""))
    alice, bob = {"x-test-who": "alice"}, {"x-test-who": "bob"}
    made = client.post("/api/bug-report/attachments", headers=alice,
                       json={"name": "a.png", "data_b64": _b64_png(), "group": "bug"}).json()
    seen = client.get("/api/bug-report/attachments", params={"group": "bug"}, headers=bob).json()["files"]
    assert seen == []
    assert [f["id"] for f in client.get("/api/bug-report/attachments", params={"group": "bug"},
                                        headers=alice).json()["files"]] == [made["id"]]
    taken = client.post("/api/bug-report", headers=bob, json={"description": "x", "attachment_ids": [made["id"]]})
    assert taken.status_code == 400
    client.delete(f"/api/bug-report/attachments/{made['id']}", headers=bob)
    assert len(client.get("/api/bug-report/attachments", params={"group": "bug"}, headers=alice).json()["files"]) == 1
    stolen = client.post("/api/bug-report/attachments", headers=bob, json={
        "name": "b.png", "data_b64": _b64_png(), "group": "bug", "replaces": made["id"]})
    assert stolen.status_code == 400


def test_what_is_uploaded_for_a_json_file_holds_no_secret_and_the_issue_text_holds_no_hash(monkeypatch):
    monkeypatch.setattr(transport, "attachments_supported", lambda *a, **k: (True, ""))
    doc = att.sanitize("flow.json", json.dumps(
        {"note": "hello", "api_key": "abcdef12345", "password": "hunter2"}).encode())
    path = bugreport.save_user_report("it froze", summary="froze", attachments=[doc])
    text = path.read_text(encoding="utf-8")
    loaded = att.load_files(path, text, require_all=True)
    s = Server()
    bugreport.upload_report("froze", text, url=URL, token="tok", opener=s, attachments=loaded)
    uploaded = s.posts("/attachments")[0][1]
    assert b"hunter2" not in uploaded and b"abcdef12345" not in uploaded and b'"note": "hello"' in uploaded
    filed = json.loads(s.calls[-1][1])["body"]
    assert "sha256" not in filed and "flow.json" not in filed and '"note"' not in filed
    assert "## Attachments" not in filed and "## What happened" in filed
