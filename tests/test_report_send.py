# SPDX-License-Identifier: AGPL-3.0-or-later
"""Sending a report built in sections: the parts that go as files, a server that
cannot take them, the edit route, and what the terminal says."""

from __future__ import annotations

import json
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

from localm import bugreport
from localm.bugreport import consent, persistence, transport
from localm.bugreport.assembly import build_sections, render_report
from localm.inference.http_server import create_app

URL = "https://proxy.example"
ERROR_LINE = "12:00 ERROR quorvat decoder stopped"


@pytest.fixture(autouse=True)
def _state(monkeypatch):
    transport._CAPABILITY.clear()
    transport._FILE_KEYS.clear()
    bugreport.STAGED.clear()
    monkeypatch.setattr(transport, "refuse_when_network_off", lambda *a, **k: None)
    monkeypatch.setattr(bugreport, "upload_config", lambda: (URL, "tok"))
    yield
    transport._CAPABILITY.clear()
    transport._FILE_KEYS.clear()


class Server:
    """A fake bug-report server behind the uploader."""

    def __init__(self, *, caps=200, max_files=11, file_status=201):
        self.caps, self.max_files, self.file_status = caps, max_files, file_status
        self.files: dict = {}
        self.reports: list = []

    def __call__(self, url, data, headers, timeout):
        if url.endswith("/attachments") and data is None:
            if self.caps is None:
                raise bugreport.LocalmError("down", reason="down", stage="unreachable", hint="down")
            return self.caps, json.dumps({"ok": True, "types": ["text/plain"], "sweep_age_hours": 1,
                                          "max_files": self.max_files})
        if url.endswith("/attachments"):
            if self.file_status != 201:
                return self.file_status, "{}"
            key = f"{len(self.files) + 1:032x}"
            self.files[key] = (headers["X-Localm-Name"], data)
            return 201, json.dumps({"ok": True, "key": key})
        self.reports.append(json.loads(data))
        return 201, json.dumps({"ok": True, "url": "https://github.com/x/y/issues/9"})


@pytest.fixture
def server(monkeypatch):
    def use(**kw):
        fake = Server(**kw)
        monkeypatch.setattr(transport, "_urllib_opener", fake)
        return fake
    return use


def _saved(log=ERROR_LINE):
    sections = build_sections("decoder stopped", context={"recent_log_tail": log})
    text = render_report(sections)
    return persistence.save_report(text, sections=sections), text


def _send(path, text):
    return bugreport.upload_saved_report("decoder stopped", path, text)


def _file_texts(fake):
    return {name: data.decode("utf-8") for name, data in fake.files.values()}


def test_the_log_goes_as_a_file_and_not_in_the_issue(server):
    fake = server()
    path, text = _saved()
    _send(path, text)
    assert ERROR_LINE not in fake.reports[0]["body"]
    assert ERROR_LINE in _file_texts(fake)["log.txt"]
    assert [a["name"] for a in fake.reports[0]["attachments"]] == ["log.txt"]


@pytest.mark.parametrize("kw", [{"caps": 404}, {"max_files": 0}, {"caps": None, "file_status": 404}])
def test_a_server_without_files_gets_a_report_that_fits_whole_in_the_issue(server, kw):
    fake = server(**kw)
    path, text = _saved()
    _send(path, text)
    assert ERROR_LINE in fake.reports[0]["body"]
    assert "attachments" not in fake.reports[0] and not fake.files


@pytest.mark.parametrize("kw", [{"caps": 404}, {"max_files": 0}, {"caps": None, "file_status": 404}])
def test_a_server_without_files_is_sent_nothing_when_the_report_does_not_fit(server, kw):
    fake = server(**kw)
    path, text = _saved("\n".join([ERROR_LINE] * 3000))
    with pytest.raises(bugreport.LocalmError) as caught:
        _send(path, text)
    assert not fake.reports
    assert caught.value.stage == "parts_unsupported"
    assert "Remove the log and freeze lists" in caught.value.hint


def test_a_server_that_could_not_be_asked_still_gets_the_files(server):
    fake = server(caps=None)
    path, text = _saved()
    _send(path, text)
    assert "log.txt" in _file_texts(fake)


def test_the_terminal_says_how_long_the_report_is_and_what_goes_as_files(server, capsys):
    server()
    path, text = _saved()
    consent.offer_to_send("decoder stopped", path, text, auto_send=True)
    out = " ".join(capsys.readouterr().out.split())
    assert "in the public issue, " in out
    assert "as files (log.txt)" in out


def test_a_nul_or_broken_character_does_not_stop_the_report_being_saved():
    path, text = _saved("12:00 ERROR a\x00b\udc80c")
    assert path is not None
    assert "12:00 ERROR ab?c" in path.read_text(encoding="utf-8")


# ------------------------------- the edit route ------------------------------

_SHELL = "shell"


def _client():
    engine = MagicMock()
    engine.display_name = "stub-model"
    engine.is_loaded = True
    app = create_app(engine)
    app.state.shell_token = _SHELL
    return TestClient(app, raise_server_exceptions=False)


def _draft(client):
    hdrs = {"Authorization": f"Bearer {_SHELL}"}
    saved = client.post("/api/bug-report", headers=hdrs,
                        json={"description": "loading a model"}).json()
    return hdrs, saved


def test_the_edit_route_saves_the_boxes_under_the_same_headings():
    with _client() as c:
        hdrs, saved = _draft(c)
        texts = [s["text"] for s in saved["sections"]]
        texts[1] = "I typed this instead"
        r = c.post("/api/bug-report/edit", headers=hdrs, json={
            "filename": saved["filename"], "sha256": saved["report_sha256"], "texts": texts})
        data = r.json()
        assert r.status_code == 200, data
        assert data["text_changed"] is False
        assert [s["heading"] for s in data["sections"]] == [s["heading"] for s in saved["sections"]]
        assert data["sections"][1]["text"] == "I typed this instead"


def test_the_edit_route_says_when_cleaning_changed_a_text():
    with _client() as c:
        hdrs, saved = _draft(c)
        texts = [s["text"] for s in saved["sections"]]
        texts[1] = "my key is api_key=" + "sk-" + "q" * 30
        data = c.post("/api/bug-report/edit", headers=hdrs, json={
            "filename": saved["filename"], "sha256": saved["report_sha256"], "texts": texts}).json()
        assert data["text_changed"] is True
        assert "q" * 30 not in data["report_markdown"]


@pytest.mark.parametrize("change,status", [({"sha256": "0" * 64}, 409), ({"texts": ["one"]}, 400),
                                           ({"filename": "../x.md"}, 400)])
def test_the_edit_route_refuses_what_is_not_the_shown_draft(change, status):
    with _client() as c:
        hdrs, saved = _draft(c)
        body = {"filename": saved["filename"], "sha256": saved["report_sha256"],
                "texts": [s["text"] for s in saved["sections"]], **change}
        assert c.post("/api/bug-report/edit", headers=hdrs, json=body).status_code == status
        assert persistence.read_saved_report(saved["filename"])


def test_an_emptied_box_is_not_reported_as_cleaned_and_its_file_is_not_sent(server):
    fake = server()
    with _client() as c:
        hdrs = {"Authorization": f"Bearer {_SHELL}"}
        saved = c.post("/api/bug-report", headers=hdrs, json={
            "description": "loading a model", "include_log": True}).json()
        texts = [s["text"] for s in saved["sections"]]
        texts[0] = "a new title"
        texts[1] = ""
        edited = c.post("/api/bug-report/edit", headers=hdrs, json={
            "filename": saved["filename"], "sha256": saved["report_sha256"], "texts": texts}).json()
        assert edited["text_changed"] is False, edited
        assert edited["sections"][0]["text"] == "a new title"
        assert "loading a model" not in edited["report_markdown"]
        sent = c.post("/api/bug-report/send", headers=hdrs, json={
            "filename": edited["filename"], "sha256": edited["report_sha256"]}).json()
    assert sent["uploaded"] is True, sent
    assert fake.reports[0]["title"] == "a new title"
    assert "loading a model" not in json.dumps(fake.reports[0])


def test_a_long_report_whose_parts_are_not_known_is_not_cut_and_called_sent(server):
    fake = server()
    path, text = _saved("\n".join([ERROR_LINE] * 3000))
    path.with_suffix(".layout.json").write_text("not json", encoding="utf-8")
    with pytest.raises(bugreport.LocalmError) as caught:
        _send(path, text)
    assert caught.value.stage == "too_long"
    assert not fake.reports


def test_the_log_notice_claims_every_error_only_when_every_error_is_there():
    from localm._log_digest import build_digest
    stamp = "2026-12-23 10:00:0"
    millis = ",000"
    info = "\n".join(f"{stamp}{i % 10}{millis} INFO localm: step {i} done" for i in range(200))
    errors = "\n".join(f"{stamp}{i % 10}{millis} ERROR localm: failure number {i}" for i in range(50))
    kept = build_digest(info + "\n" + errors, max_chars=4000, collapse=False)
    assert "Every error is kept." in kept
    cut = build_digest(info + "\n" + errors, max_chars=600, collapse=False)
    assert "not sent." in cut and "omitted for space" in cut
    assert "Every error is kept." not in cut


def test_a_log_over_the_limit_keeps_its_newest_lines_whole_and_in_order():
    from localm._log_digest import build_digest
    lines = [f"2026-12-23 10:00:00,000 DEBUG localm: routine step {i:05d} done" for i in range(400)]
    lines[300] = "2026-12-23 10:00:00,000 ERROR localm: quorvat stopped at step 00300"
    kept = build_digest("\n".join(lines), max_chars=10_000, collapse=False).split("\n")
    assert 9_000 < len("\n".join(kept)) <= 10_000
    left_out = 400 - len(kept[1:])
    assert kept[0] == (f"... ({left_out} older log lines are not shown and are not sent. "
                       "Every error is kept.) ...")
    assert kept[1:] == lines[left_out:]


_AT = "2026-12-23 10:00:00,000"


def test_a_last_record_too_long_for_the_log_keeps_its_end():
    from localm._log_digest import build_digest
    text = "\n".join([f"{_AT} INFO localm: startup"] + ["decode: no memory slot"] * 100
                     + ["decode: the very last line"])
    kept = build_digest(text, max_chars=600, collapse=False)
    assert kept.endswith("decode: the very last line")
    assert 400 < len(kept) <= 600


def test_repeated_errors_do_not_push_a_different_error_out_of_the_log():
    from localm._log_digest import build_digest
    text = "\n".join([f"{_AT} ERROR localm: device lost", f"{_AT} DEBUG localm: poll"]
                     + [f"ggml: error: queue submit failed {i}" for i in range(300)])
    kept = build_digest(text, max_chars=2000, collapse=False)
    assert "device lost" in kept and "(repeated 300x)" in kept
    assert len(kept) <= 2000


def test_the_count_of_left_out_lines_matches_when_the_errors_do_not_fit():
    import re
    from localm._log_digest import build_digest
    words = ["alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "hotel", "india", "juliet"]
    lines = [f"{_AT} ERROR localm: {a} {b} broke" for a in words for b in words]
    kept = build_digest("\n".join(lines), max_chars=2000, collapse=False).split("\n")
    shown = sum(1 for line in kept if " ERROR " in line)
    said = int(re.search(r"\((\d+) older log lines", kept[0]).group(1))
    assert said == len(lines) - shown


def test_a_report_that_went_whole_into_the_issue_says_so(server, capsys):
    server(caps=404)
    path, text = _saved()
    assert _send(path, text)["inline"] is True
    consent.offer_to_send("decoder stopped", path, text, auto_send=True)
    out = " ".join(capsys.readouterr().out.split())
    assert "the whole report is in the issue's text" in out


def test_a_report_sent_with_its_files_does_not_say_it_went_into_the_issue(server):
    server()
    path, text = _saved()
    assert "inline" not in _send(path, text)


@pytest.mark.parametrize("status", [500, 507])
def test_a_server_that_does_not_store_the_log_gets_the_report_whole_in_the_issue(server, status):
    fake = server(caps=None, file_status=status)
    path, text = _saved()
    _send(path, text)
    assert ERROR_LINE in fake.reports[0]["body"]
    assert "attachments" not in fake.reports[0]
