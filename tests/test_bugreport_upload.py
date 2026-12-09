# SPDX-License-Identifier: AGPL-3.0-or-later
"""The "Send to maintainer" upload channel: the app POSTs a user-reviewed report
to the configured proxy (a Cloudflare Worker holding the GitHub token), which
files it as a GitHub issue. No token ships in the app.

Pins: config gating, the POST shape + optional shared secret, and the honesty
rule - a failed upload raises (never a false success), and the saved file stays.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

from localm import bugreport
from localm.inference.http_server import create_app
from tests._fake_https import patch_https_transport


@pytest.fixture(autouse=True)
def _keep_diagnostics(monkeypatch):
    """These tests exercise the saved-report flow, which an automatic report
    reaches only when diagnostics are kept; privacy mode's own behaviour is in
    tests/test_bugreport_contract.py."""
    monkeypatch.setenv("LOCALM_KEEP_DIAGNOSTICS", "1")


# ------------------------------- config gating --------------------------- #

def test_upload_gate_off_when_url_absent(monkeypatch):
    # Opt-out path: a config with no bugreport_upload_url has no hosted upload
    # channel. A report still saves to a file.
    monkeypatch.setattr("localm.config.load_config", lambda: {})
    assert bugreport.upload_config() == (None, None)
    assert bugreport.upload_available() is False


def test_hosted_channel_on_by_default(monkeypatch):
    # A fresh install (pure DEFAULT_CONFIG, no user config.json) has the hosted
    # channel live out of the box. All three surfaces read the one shipped default;
    # update/issues fall back to bugreport_upload_url/token.
    import copy

    from localm import config, issue_tracker, updater
    default = copy.deepcopy(config.DEFAULT_CONFIG)
    assert default["bugreport_upload_url"].startswith("https://")   # a real URL, not None
    monkeypatch.setattr("localm.config.load_config",
                        lambda: copy.deepcopy(config.DEFAULT_CONFIG))
    assert bugreport.upload_available() is True
    assert updater.available() is True
    assert issue_tracker.available() is True


def test_upload_config_reads_url_and_token(monkeypatch):
    monkeypatch.setattr("localm.config.load_config", lambda: {
        "bugreport_upload_url": "https://proxy.example/",
        "bugreport_upload_token": "  s3cret  ",
    })
    url, token = bugreport.upload_config()
    assert url == "https://proxy.example/"
    assert token == "s3cret"
    assert bugreport.upload_available() is True


# ------------------------------- upload_report ---------------------------- #

def test_upload_report_posts_and_returns_issue_url():
    seen = {}

    def opener(url, data, headers, timeout):
        import json
        seen["url"] = url
        seen["headers"] = headers
        seen["payload"] = json.loads(data.decode("utf-8"))
        return 201, '{"ok": true, "url": "https://github.com/x/localm/issues/9"}'

    res = bugreport.upload_report(
        "image gen froze", "## report\nbody",
        url="https://proxy.example/file", token="tok", opener=opener)
    assert res["url"].endswith("/issues/9")
    assert seen["url"] == "https://proxy.example/file"
    assert seen["payload"]["title"] == "image gen froze"
    assert seen["payload"]["body"] == "## report\nbody"
    # The shared secret rides a header, never the GitHub token (which is not ours).
    assert seen["headers"]["X-Localm-Token"] == "tok"
    assert not any("github" in k.lower() for k in seen["headers"])


def test_upload_report_strips_edit_disclaimer_from_body():
    """build_report()'s "you can edit anything above before sending"
    disclaimer (and the maintainer's email it names) is TRUE for a human
    reading the saved file or a downloaded copy. It stops being true, and
    re-publishes the email, once the SAME text is what actually got uploaded
    into a PUBLIC GitHub issue, so it is stripped at the upload choke point
    every caller (report_failure, inference/routes/admin.py) flows through."""
    from localm import bugreport as br

    real_report = br.build_report("image gen froze", context={"operation": "run"})
    assert br.MAINTAINER_EMAIL in real_report          # it really is there
    assert "You can edit anything above" in real_report

    seen = {}

    def opener(url, data, headers, timeout):
        import json
        seen["payload"] = json.loads(data.decode("utf-8"))
        return 201, '{"url": "https://github.com/x/localm/issues/2"}'

    bugreport.upload_report(
        "image gen froze", real_report,
        url="https://proxy.example/file", token="tok", opener=opener)

    sent_body = seen["payload"]["body"]
    assert bugreport.MAINTAINER_EMAIL not in sent_body
    assert "You can edit anything above" not in sent_body
    # The real diagnostic content is untouched - only the trailing footer is gone.
    assert "image gen froze" in sent_body
    assert "## App state" in sent_body


def test_upload_report_body_without_footer_is_unaffected():
    """A body that never carried the disclaimer (e.g. a hand-typed test body,
    or a user who deleted the footer themselves) uploads byte-for-byte."""
    seen = {}

    def opener(url, data, headers, timeout):
        import json
        seen["payload"] = json.loads(data.decode("utf-8"))
        return 201, '{"url": "https://github.com/x/localm/issues/3"}'

    bugreport.upload_report(
        "t", "## report\nno footer in this body at all",
        url="https://proxy.example/file", token="tok", opener=opener)
    assert seen["payload"]["body"] == "## report\nno footer in this body at all"


def test_upload_report_scrubs_home_path_in_title():
    """The title becomes a PUBLIC GitHub issue title. Scrubbing at the upload
    choke point means a home path (username) in ANY caller's title is redacted in
    what is actually SENT on the wire, whichever caller passed it (report_failure
    passes the raw summary, the GUI route the raw first line)."""
    seen = {}

    def opener(url, data, headers, timeout):
        import json
        seen["payload"] = json.loads(data.decode("utf-8"))
        return 201, '{"url": "https://github.com/x/localm/issues/1"}'

    bugreport.upload_report(
        r"froze at Z:\Users\bob\localm\gui", "## body\nno secrets here",
        url="https://proxy.example/file", token="tok", opener=opener)
    assert "bob" not in seen["payload"]["title"]
    assert "<redacted>" in seen["payload"]["title"]


def test_upload_report_no_endpoint_raises(monkeypatch):
    monkeypatch.setattr("localm.config.load_config", lambda: {})
    with pytest.raises(bugreport.LocalmError):
        bugreport.upload_report("t", "b")


def test_upload_report_non_2xx_raises():
    def opener(url, data, headers, timeout):
        return 502, '{"error": "GitHub rejected the issue"}'

    with pytest.raises(bugreport.LocalmError) as ei:
        bugreport.upload_report("t", "b", url="https://proxy.example", opener=opener)
    assert "502" in (ei.value.reason or "")


@pytest.mark.parametrize("status", [422, 202])
def test_upload_report_not_filed_reply_raises(status):
    def opener(url, data, headers, timeout):
        return status, '{"error": "report not filed", "filed": false}'

    try:
        bugreport.upload_report("t", "b", url="https://proxy.example", opener=opener)
    except bugreport.LocalmError as e:
        caught = e
    else:
        caught = None
    assert caught is not None, "a report the server did not file was returned as sent"
    assert caught.stage == "not_filed"
    assert str(status) in (caught.reason or "")
    assert bugreport.MAINTAINER_EMAIL in caught.hint


@pytest.mark.parametrize("reply, stage", [
    (b'{"error": "report not filed", "filed": false}', "not_filed"),
    (b'{"error": "GitHub rejected the issue"}', "server_rejected"),
    (b"not json", "server_rejected"),
], ids=["filed-false", "other-json", "not-json"])
def test_upload_report_http_error_reply_keeps_its_stage(monkeypatch, reply, stage):
    import io
    import urllib.error

    def _reject(req, timeout=None):
        raise urllib.error.HTTPError("https://proxy.example", 422, "x", {}, io.BytesIO(reply))

    monkeypatch.setattr("localm.http_ssl.verified_urlopen", _reject)
    try:
        bugreport.upload_report("t", "b", url="https://proxy.example", token="x")
    except bugreport.LocalmError as e:
        caught = e
    else:
        caught = None
    assert caught is not None
    assert caught.stage == stage


@pytest.mark.parametrize("raw", ['{"ok": true, "url": "u", "number": 3}', '{"filed": true}', "{}", ""])
def test_upload_report_filed_or_plain_reply_is_returned(raw):
    def opener(url, data, headers, timeout):
        return 201, raw

    out = bugreport.upload_report("t", "b", url="https://proxy.example", opener=opener)
    assert isinstance(out, dict)


def test_cli_send_menu_does_not_offer_a_retry_for_a_report_that_was_not_filed(monkeypatch):
    from localm.bugreport import consent
    calls, asked = [], []

    def _held(*a, **kw):
        calls.append(a)
        raise bugreport.LocalmError("the bug-report server did not file the report",
                                    stage="not_filed", hint="not filed")

    monkeypatch.setattr(bugreport, "upload_report", _held)
    consent._upload_with_retries("t", None, "b", "https://proxy.example", None,
                                 lambda prompt: asked.append(prompt) or "y", "the file")
    assert len(calls) == 1
    assert asked == []


REPORT = "# localm bug report: Alice Private crashed\n\n## What happened\nAlice Private crashed\n"
EDITED = "# localm bug report: it crashed\n\n## What happened\nit crashed\n"


class _Reply:
    def __init__(self, status=201, body=b'{"ok": true, "url": "https://example.invalid/1", "number": 1}'):
        self.status, self._body = status, body

    def read(self, n=-1):
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _menu(monkeypatch, path, picks, on_prompt=None, replies=(), text="in memory text", summary="Alice Private crashed"):
    """Run the real send menu and the real upload_report with only the socket faked.
    Returns (posted payloads, mailto urls). *picks* answers the prompts in order;
    *on_prompt* runs at each prompt with its text."""
    import json as _json
    from localm.bugreport import consent
    posted, mails = [], []
    pending = list(replies)

    def _socket(req, timeout=None):
        posted.append(_json.loads(req.data))
        reply = pending.pop(0) if pending else _Reply()
        if isinstance(reply, Exception):
            raise reply
        return reply

    monkeypatch.setattr("localm.http_ssl.verified_urlopen", _socket)
    monkeypatch.setattr(bugreport, "upload_config", lambda: ("https://proxy.example", None))
    answers = list(picks)

    def _ask(prompt):
        if on_prompt:
            on_prompt(prompt)
        return answers.pop(0)

    consent.offer_to_send(summary, path, text, prompt=_ask, open_browser=mails.append)
    return posted, mails


def _saved(tmp_path):
    path = tmp_path / "bug.md"
    path.write_text(REPORT, encoding="utf-8")
    return path


def test_send_menu_uploads_the_edited_title_and_body(tmp_path, monkeypatch):
    path = _saved(tmp_path)
    posted, _ = _menu(monkeypatch, path, ["1"],
                      on_prompt=lambda _p: path.write_text(EDITED, encoding="utf-8"))
    assert len(posted) == 1
    assert posted[0]["body"] == EDITED
    assert posted[0]["title"] == "it crashed"
    assert "Alice" not in str(posted)


def test_send_menu_email_carries_the_edited_subject_and_body(tmp_path, monkeypatch):
    from urllib.parse import parse_qs, urlsplit
    path = _saved(tmp_path)
    _, mails = _menu(monkeypatch, path, ["2"],
                     on_prompt=lambda _p: path.write_text(EDITED, encoding="utf-8"))
    assert len(mails) == 1
    query = parse_qs(urlsplit(mails[0]).query)
    assert query["subject"] == ["localm bug: it crashed"]
    assert query["body"] == [EDITED]
    assert "Alice" not in mails[0]


def test_send_menu_retry_sends_an_edit_made_at_the_retry_prompt(tmp_path, monkeypatch):
    path = _saved(tmp_path)

    def _edit_at_retry(prompt):
        if "Retry" in prompt:
            path.write_text(EDITED, encoding="utf-8")

    posted, _ = _menu(monkeypatch, path, ["1", "y"], on_prompt=_edit_at_retry,
                      replies=[OSError("no route"), _Reply()])
    assert [p["title"] for p in posted] == ["Alice Private crashed", "it crashed"]
    assert posted[1]["body"] == EDITED


@pytest.mark.parametrize("pick", ["1", "2"], ids=["upload", "email"])
@pytest.mark.parametrize("spoil", ["deleted", "not-utf8"])
def test_send_menu_sends_nothing_when_the_saved_file_cannot_be_read(tmp_path, monkeypatch, capsys, pick, spoil):
    path = _saved(tmp_path)

    def _spoil(_prompt):
        if spoil == "deleted":
            path.unlink()
        else:
            path.write_bytes(b"# localm bug report: \xff\xfe\n")

    posted, mails = _menu(monkeypatch, path, [pick], on_prompt=_spoil)
    assert posted == []
    assert mails == []
    assert "nothing was sent" in " ".join(capsys.readouterr().out.split())


def test_send_menu_stops_retrying_when_the_file_went_away(tmp_path, monkeypatch, capsys):
    path = _saved(tmp_path)

    def _delete_at_retry(prompt):
        if "Retry" in prompt:
            path.unlink()

    posted, _ = _menu(monkeypatch, path, ["1", "y"], on_prompt=_delete_at_retry,
                      replies=[OSError("no route")])
    assert len(posted) == 1
    assert "nothing was sent" in " ".join(capsys.readouterr().out.split())


def test_send_menu_uses_the_summary_and_text_when_no_file_was_saved(monkeypatch):
    posted, _ = _menu(monkeypatch, None, ["1"], text="in memory text", summary="a summary")
    assert posted == [{"title": "a summary", "body": "in memory text"}]


def test_upload_report_429_raises_rate_limited():
    # A 429 raises the distinct RateLimitedError carrying retry_after (parsed from the
    # body), so callers can count down and retry instead of failing outright.
    def opener(url, data, headers, timeout):
        return 429, '{"error":"rate limited","retry_after":30}'

    with pytest.raises(bugreport.RateLimitedError) as ei:
        bugreport.upload_report("t", "b", url="https://proxy.example", token="x", opener=opener)
    assert ei.value.retry_after == 30
    assert isinstance(ei.value, bugreport.LocalmError)   # still a LocalmError subclass


def test_upload_report_omits_token_header_when_none(monkeypatch):
    # With no configured token and token=None, no X-Localm-Token header is sent.
    # The empty config is simulated explicitly, since a token ships in DEFAULT_CONFIG.
    monkeypatch.setattr("localm.config.load_config", lambda: {})
    seen = {}

    def opener(url, data, headers, timeout):
        seen["headers"] = headers
        return 201, "{}"

    bugreport.upload_report("t", "b", url="https://proxy.example", token=None, opener=opener)
    assert "X-Localm-Token" not in seen["headers"]


def test_upload_report_fills_url_from_config_when_only_token_passed(monkeypatch):
    """An explicit token must not suppress loading the url from config (each of
    url/token defaults from config independently)."""
    monkeypatch.setattr("localm.config.load_config", lambda: {
        "bugreport_upload_url": "https://cfg.example/file",
        "bugreport_upload_token": "cfg-tok"})
    seen = {}

    def opener(url, data, headers, timeout):
        seen["url"] = url
        seen["headers"] = dict(headers)
        return 201, "{}"

    bugreport.upload_report("t", "b", token="explicit-tok", opener=opener)
    assert seen["url"] == "https://cfg.example/file"          # url loaded from config
    assert seen["headers"]["X-Localm-Token"] == "explicit-tok"  # explicit token wins


@pytest.mark.parametrize("url", [
    "https://other.example/report", "https://cfg.example:8443/file",
    "http://cfg.example/file", "https://cfg.example.evil/file"])
def test_upload_report_sends_no_config_token_to_another_host(monkeypatch, url):
    monkeypatch.setattr("localm.config.load_config", lambda: {
        "bugreport_upload_url": "https://cfg.example/file",
        "bugreport_upload_token": "cfg-tok"})
    seen = {}

    def opener(u, data, headers, timeout):
        seen["url"] = u
        seen["headers"] = dict(headers)
        return 201, "{}"

    bugreport.upload_report("t", "b", url=url, opener=opener)
    assert seen["url"] == url
    assert "X-Localm-Token" not in seen["headers"]


def test_upload_report_sends_the_config_token_to_its_own_host(monkeypatch):
    monkeypatch.setattr("localm.config.load_config", lambda: {
        "bugreport_upload_url": "https://cfg.example/file",
        "bugreport_upload_token": "cfg-tok"})
    seen = {}

    def opener(u, data, headers, timeout):
        seen["headers"] = dict(headers)
        return 201, "{}"

    bugreport.upload_report("t", "b", url="https://cfg.example/other", opener=opener)
    assert seen["headers"]["X-Localm-Token"] == "cfg-tok"


# ------------------------------- CLI menu --------------------------------- #

def test_cli_menu_upload_branch_calls_upload(tmp_path, monkeypatch):
    """When an upload endpoint is configured, the CLI report menu offers "[1] Send
    now", and picking it uploads the (edited) report rather than opening a browser."""
    monkeypatch.setattr("localm.config.home_dir", lambda: tmp_path)
    monkeypatch.setattr(bugreport, "upload_config",
                        lambda: ("https://proxy.example", "tok"))
    sent = {}

    def fake_upload(title, body, *, url=None, token=None, **kw):
        sent.update(title=title, url=url, token=token, body=body)
        return {"url": "https://github.com/x/localm/issues/3"}

    monkeypatch.setattr(bugreport, "upload_report", fake_upload)
    opened = []
    bugreport.report_failure(
        summary="bug", interactive=True,
        open_browser=lambda u: opened.append(u), prompt=lambda _t: "1")
    assert sent.get("url") == "https://proxy.example"
    assert sent.get("token") == "tok"
    assert opened == []   # upload does not open a browser


def test_cli_menu_no_upload_option_when_unconfigured(tmp_path, monkeypatch, capsys):
    """Without an endpoint, the menu has no "Send now" option and "1" maps to nothing
    (email is [2], not [1]) - so picking "1" opens no browser."""
    monkeypatch.setattr("localm.config.home_dir", lambda: tmp_path)
    monkeypatch.setattr(bugreport, "upload_config", lambda: (None, None))
    opened = []
    bugreport.report_failure(
        summary="bug", interactive=True,
        open_browser=lambda u: opened.append(u), prompt=lambda _t: "1")
    out = capsys.readouterr().out
    assert "Send to the maintainer now" not in out
    assert opened == []


def test_cli_menu_channels_stable_when_upload_configured(tmp_path, monkeypatch, capsys):
    """With upload configured, the upload option is [1] but email stays [2] and
    the manual/self channel stays [3] - the always-present channels are not
    renumbered."""
    monkeypatch.setattr("localm.config.home_dir", lambda: tmp_path)
    monkeypatch.setattr(bugreport, "upload_config",
                        lambda: ("https://proxy.example", "tok"))
    opened = []
    bugreport.report_failure(
        summary="bug", interactive=True,
        open_browser=lambda u: opened.append(u), prompt=lambda _t: "2")
    assert opened and opened[0].startswith(f"mailto:{bugreport.MAINTAINER_EMAIL}")
    opened.clear()
    bugreport.report_failure(
        summary="bug", interactive=True,
        open_browser=lambda u: opened.append(u), prompt=lambda _t: "3")
    assert opened == []   # [3] is the manual/self channel, not a browser open
    assert bugreport.MAINTAINER_EMAIL in capsys.readouterr().out


def test_cli_menu_upload_failure_shows_hint_and_retries(tmp_path, monkeypatch, capsys):
    """A failed send tells the user WHERE it failed (the diagnosed hint) and offers
    to retry creating the issue; answering yes re-attempts and can succeed."""
    monkeypatch.setattr("localm.config.home_dir", lambda: tmp_path)
    monkeypatch.setattr(bugreport, "upload_config",
                        lambda: ("https://proxy.example", "tok"))
    calls = {"n": 0}

    def flaky(title, body, *, url=None, token=None, **kw):
        calls["n"] += 1
        if calls["n"] == 1:
            raise bugreport.LocalmError(
                "could not reach the bug-report server", reason="getaddrinfo failed",
                stage="offline_or_dns", hint="You may be offline.")
        return {"url": "https://github.com/x/localm/issues/9"}

    monkeypatch.setattr(bugreport, "upload_report", flaky)
    answers = iter(["1", "y"])   # pick [1] Send, then retry = yes
    bugreport.report_failure(summary="bug", interactive=True,
                             prompt=lambda _t: next(answers, ""))
    out = capsys.readouterr().out
    assert "You may be offline." in out          # the diagnosed hint is shown
    assert calls["n"] == 2                        # retried after the failure
    assert "Sent to the maintainer." in out       # the retry succeeded


def test_cli_menu_upload_failure_decline_retry_keeps_file(tmp_path, monkeypatch, capsys):
    """Declining the retry does not re-attempt; the saved report + email fallback
    are pointed at (a failed send is never a false success)."""
    monkeypatch.setattr("localm.config.home_dir", lambda: tmp_path)
    monkeypatch.setattr(bugreport, "upload_config",
                        lambda: ("https://proxy.example", "tok"))
    calls = {"n": 0}

    def always_fail(title, body, *, url=None, token=None, **kw):
        calls["n"] += 1
        raise bugreport.LocalmError("could not reach the bug-report server",
                                    reason="refused", stage="unreachable",
                                    hint="The server may be down.")

    monkeypatch.setattr(bugreport, "upload_report", always_fail)
    answers = iter(["1", "n"])   # pick [1] Send, then decline retry
    bugreport.report_failure(summary="bug", interactive=True,
                             prompt=lambda _t: next(answers, ""))
    out = capsys.readouterr().out
    assert "The server may be down." in out
    assert calls["n"] == 1                        # NOT retried
    assert bugreport.MAINTAINER_EMAIL in out       # email fallback pointed at


# ------------------------------- endpoint --------------------------------- #

def _engine():
    e = MagicMock()
    e.display_name = "test-model"
    e.loaded = True
    return e


def _post(app, body):
    with TestClient(app) as c:
        return c.post("/api/bug-report", json=body,
                      headers={"Authorization": f"Bearer {app.state.shell_token}"})


def _save_and_send(app, body):
    """Save through POST /api/bug-report, then send through POST
    /api/bug-report/send. Returns (save JSON, send response)."""
    hdrs = {"Authorization": f"Bearer {app.state.shell_token}"}
    with TestClient(app) as c:
        saved = c.post("/api/bug-report", json=body, headers=hdrs)
        assert saved.status_code == 200, saved.text
        data = saved.json()
        sent = c.post("/api/bug-report/send", headers=hdrs,
                      json={"filename": data["filename"], "sha256": data["report_sha256"]})
    return data, sent


def test_endpoint_uploads_on_request(monkeypatch):
    monkeypatch.delenv("LOCALM_API_KEY", raising=False)
    monkeypatch.delenv("LOCALM_REQUIRE_AUTH", raising=False)
    monkeypatch.setattr(bugreport, "upload_report",
                        lambda title, body, **kw: {"url": "https://github.com/x/localm/issues/12"})
    saved, r = _save_and_send(create_app(_engine()), {"description": "the thing broke"})
    assert r.status_code == 200
    data = r.json()
    assert saved["saved"] is True
    assert data["uploaded"] is True
    assert data["issue_url"].endswith("/issues/12")
    assert Path(saved["path"]).is_file()   # still saved to disk


def test_endpoint_upload_scrubs_home_path_end_to_end(tmp_path, monkeypatch):
    """Drive the REAL /api/bug-report upload route end to end - description ->
    save_user_report -> build_report -> upload_report -> the network POST - and
    assert the actual bytes on the wire carry NO username in the title OR the
    body. Only the socket is faked, so nothing between the user's field and the
    wire is mocked away."""
    monkeypatch.delenv("LOCALM_API_KEY", raising=False)
    monkeypatch.delenv("LOCALM_REQUIRE_AUTH", raising=False)
    monkeypatch.setattr("localm.config.home_dir", lambda: tmp_path)
    monkeypatch.setattr(bugreport, "upload_config",
                        lambda: ("https://proxy.example/file", "tok"))

    import json
    sent = {}

    class _Resp:
        status = 201

        def read(self, n=-1):
            return b'{"url": "https://github.com/x/localm/issues/7"}'

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def fake_urlopen(req, timeout=None, context=None):
        sent["data"] = req.data
        return _Resp()

    patch_https_transport(monkeypatch, fake_urlopen)

    # The home path is on the FIRST line so it also flows into the derived title.
    desc = (r"Upload broke when I ran Z:\Users\bob\localm\gui\index.html"
            "\nClicked send five times, nothing happened.")
    _, r = _save_and_send(create_app(_engine()), {"description": desc})
    assert r.status_code == 200, r.text
    data = r.json()
    assert data["uploaded"] is True
    payload = json.loads(sent["data"].decode("utf-8"))
    # The title is the saved report's own H1 and passes the upload choke point,
    # so the username never reaches the public issue title OR the body.
    assert "bob" not in payload["title"]
    assert "bob" not in payload["body"]
    assert "<redacted>" in payload["title"]


def test_endpoint_upload_failure_is_surfaced_not_hidden(monkeypatch):
    monkeypatch.delenv("LOCALM_API_KEY", raising=False)
    monkeypatch.delenv("LOCALM_REQUIRE_AUTH", raising=False)

    def boom(title, body, **kw):
        raise bugreport.LocalmError("could not reach the bug-report server",
                                    reason="timed out")

    monkeypatch.setattr(bugreport, "upload_report", boom)
    saved, r = _save_and_send(create_app(_engine()), {"description": "broke again"})
    # The save still succeeds (200), but the upload failure is reported honestly.
    assert r.status_code == 200
    data = r.json()
    assert saved["saved"] is True
    assert data["uploaded"] is False
    assert "could not reach" in data["upload_error"]
    assert "issue_url" not in data
    assert Path(saved["path"]).is_file()


def test_endpoint_does_not_upload_without_flag(monkeypatch):
    monkeypatch.delenv("LOCALM_API_KEY", raising=False)
    monkeypatch.delenv("LOCALM_REQUIRE_AUTH", raising=False)
    called = []
    monkeypatch.setattr(bugreport, "upload_report",
                        lambda *a, **k: called.append(1) or {"url": "x"})
    r = _post(create_app(_engine()), {"description": "just save it"})
    assert r.status_code == 200
    assert "uploaded" not in r.json()
    assert called == []   # never uploads unless explicitly asked
