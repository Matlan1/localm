# SPDX-License-Identifier: AGPL-3.0-or-later
"""The credential_redirects setting: whether a credential goes along when an
outbound request to a server the user named follows a redirect, for the urllib
client (music runtime) and the requests clients (--url, LOCALM_URL, rag --url),
the errors that name the redirect target and the setting, and that the update
and bug-report channels are not governed by it."""

from __future__ import annotations

import http.server
import io
import logging
import threading
import urllib.request

import pytest
import requests

from localm import credential_redirects as cr
from localm import http_ssl
from tests._net_config import set_config

MODES = ["same_origin", "same_host", "any"]


@pytest.fixture
def mode(monkeypatch):
    def use(value):
        set_config(monkeypatch, value if isinstance(value, dict)
                   else {"credential_redirects": value})
    return use


# --------------------------------------------------------------------------- #
#  The rule                                                                   #
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("old,new,allowed", [
    ("https://a.example/x", "https://a.example/y", {"same_origin", "same_host", "any"}),
    ("https://a.example/x", "https://A.example:443/y", {"same_origin", "same_host", "any"}),
    ("https://a.example/x", "https://b.example/y", {"any"}),
    ("https://a.example/x", "https://a.example:8443/y", {"any"}),
    ("http://a.example/x", "https://a.example/y", {"same_host", "any"}),
    ("http://a.example:80/x", "https://a.example:443/y", {"same_host", "any"}),
    ("http://a.example:8080/x", "https://a.example:8443/y", {"any"}),
    ("http://a.example/x", "https://b.example/y", {"any"}),
    ("https://a.example/x", "http://a.example/y", {"any"}),
    ("https://a.example/x", "not a url", {"any"}),
])
@pytest.mark.parametrize("value", MODES)
def test_may_carry_per_value(old, new, allowed, value):
    assert cr.may_carry(old, new, value) is (value in allowed)


def test_the_default_is_same_host(mode):
    mode({})
    assert http_ssl.credential_mode() == "same_host"
    assert cr.DEFAULT == "same_host"


def test_an_unknown_value_is_the_default_and_warns_once(monkeypatch, mode, caplog):
    mode("everywhere")
    monkeypatch.setattr(http_ssl, "_WARNED_INVALID_MODE", False)
    with caplog.at_level(logging.WARNING, logger="localm"):
        assert http_ssl.credential_mode() == "same_host"
        assert http_ssl.credential_mode() == "same_host"
    assert sum("everywhere" in r.getMessage() for r in caplog.records) == 1


def test_an_unreadable_config_is_the_default_and_warns_once(monkeypatch, caplog):
    def broken():
        raise OSError("disk gone")
    set_config(monkeypatch, broken)
    monkeypatch.setattr(http_ssl, "_WARNED_UNREADABLE", False)
    with caplog.at_level(logging.DEBUG, logger="localm"):
        assert http_ssl.credential_mode() == "same_host"
        assert http_ssl.credential_mode() == "same_host"
    said = [r.levelno for r in caplog.records if "disk gone" in r.getMessage()]
    assert said == [logging.WARNING, logging.DEBUG]


def test_a_slow_config_read_is_the_default_at_debug(monkeypatch, caplog):
    from localm.config import ConfigReadSlow

    def slow():
        raise ConfigReadSlow("config.json", 5.0)
    set_config(monkeypatch, slow)
    monkeypatch.setattr(http_ssl, "_WARNED_UNREADABLE", False)
    with caplog.at_level(logging.DEBUG, logger="localm"):
        assert http_ssl.credential_mode() == "same_host"
    said = [r.levelno for r in caplog.records if "config read is slow" in r.getMessage()]
    assert said == [logging.DEBUG]


class _Scripted:
    """A ``requests.request`` stand-in answering from a list of
    (status, Location) pairs and recording every call."""

    def __init__(self, answers):
        self.answers = list(answers)
        self.calls = []

    def __call__(self, method, url, **kw):
        self.calls.append((method, url, kw))
        status, location = self.answers.pop(0)
        resp = requests.Response()
        resp.status_code = status
        resp.raw = io.BytesIO(b"")
        resp.url = url
        if location:
            resp.headers["Location"] = location
        return resp


def test_send_follows_a_post_302_as_a_get_without_the_body(monkeypatch):
    set_config(monkeypatch, lambda: {})
    fake = _Scripted([(302, "/next"), (200, None)])
    monkeypatch.setattr(requests, "request", fake)
    resp = http_ssl.send("POST", "http://a.example/x", generic=True, timeout=5,
                         json={"k": 1}, headers={"Authorization": "Bearer t"})
    assert resp.status_code == 200
    assert [(m, u) for m, u, _ in fake.calls] == [
        ("POST", "http://a.example/x"), ("GET", "http://a.example/next")]
    second = fake.calls[1][2]
    assert "json" not in second
    assert second["headers"] == {"Authorization": "Bearer t"}
    assert all(kw["allow_redirects"] is False and kw["timeout"] == 5 for _, _, kw in fake.calls)


def test_send_keeps_method_and_body_on_a_307(monkeypatch):
    set_config(monkeypatch, lambda: {})
    fake = _Scripted([(307, "http://a.example/next"), (200, None)])
    monkeypatch.setattr(requests, "request", fake)
    http_ssl.send("POST", "http://a.example/x", generic=True, timeout=5, json={"k": 1})
    assert fake.calls[1][0] == "POST" and fake.calls[1][2]["json"] == {"k": 1}


def test_send_stops_after_the_hop_limit(monkeypatch):
    set_config(monkeypatch, lambda: {})
    fake = _Scripted([(302, "/loop")] * (http_ssl._MAX_REDIRECTS + 1))
    monkeypatch.setattr(requests, "request", fake)
    with pytest.raises(requests.TooManyRedirects):
        http_ssl.send("GET", "http://a.example/x", generic=True, timeout=5)
    assert len(fake.calls) == http_ssl._MAX_REDIRECTS + 1


@pytest.mark.parametrize("extra, gone", [
    ({"headers": {"X-Localm-Token": "t"}}, lambda kw: "X-Localm-Token" not in kw["headers"]),
    ({"headers": {"x-api-key": "t"}}, lambda kw: "x-api-key" not in kw["headers"]),
    ({"headers": {"Cookie": "s=1"}}, lambda kw: "Cookie" not in kw["headers"]),
    ({"headers": {"Proxy-Authorization": "Basic t"}},
     lambda kw: "Proxy-Authorization" not in kw["headers"]),
    ({"auth": ("u", "p")}, lambda kw: "auth" not in kw),
    ({"cookies": {"s": "1"}}, lambda kw: "cookies" not in kw),
], ids=["x-localm-token", "x-api-key", "cookie-header", "proxy-authorization",
        "auth-argument", "cookies-argument"])
def test_send_drops_every_credential_on_a_cross_host_redirect(monkeypatch, extra, gone):
    set_config(monkeypatch, lambda: {})
    fake = _Scripted([(302, "http://b.example/y"), (200, None)])
    monkeypatch.setattr(requests, "request", fake)
    kw = dict(extra)
    kw["headers"] = {"Accept": "application/json", **kw.get("headers", {})}
    http_ssl.send("GET", "http://a.example/x", generic=True, timeout=5, **kw)
    first, second = fake.calls[0][2], fake.calls[1][2]
    assert not gone(first)
    assert gone(second)
    assert second["headers"].get("Accept") == "application/json"


def test_send_keeps_the_auth_argument_on_a_same_origin_redirect(monkeypatch):
    set_config(monkeypatch, lambda: {})
    fake = _Scripted([(302, "/y"), (200, None)])
    monkeypatch.setattr(requests, "request", fake)
    http_ssl.send("GET", "http://a.example/x", generic=True, timeout=5,
                  auth=("u", "p"), cookies={"s": "1"})
    assert fake.calls[1][2]["auth"] == ("u", "p")
    assert fake.calls[1][2]["cookies"] == {"s": "1"}


@pytest.mark.parametrize("mode", list(cr.MODES))
def test_send_refuses_an_https_downgrade_under_every_value(monkeypatch, mode):
    set_config(monkeypatch, lambda: {cr.SETTING: mode})
    fake = _Scripted([(302, "http://a.example/y"), (200, None)])
    monkeypatch.setattr(requests, "request", fake)
    with pytest.raises(cr.RedirectRefused) as caught:
        http_ssl.send("GET", "https://a.example/x", generic=True, timeout=5,
                      headers={"Authorization": "Bearer t"})
    assert str(caught.value) == cr.downgrade_text(302, "http://a.example/y")
    assert len(fake.calls) == 1


@pytest.mark.parametrize("target", ["file:///etc/passwd", "ftp://a.example/f",
                                    "data:text/plain,hi"])
def test_send_refuses_a_redirect_to_an_unsupported_scheme(monkeypatch, target):
    set_config(monkeypatch, lambda: {cr.SETTING: "any"})
    fake = _Scripted([(302, target), (200, None)])
    monkeypatch.setattr(requests, "request", fake)
    with pytest.raises(cr.RedirectRefused) as caught:
        http_ssl.send("GET", "http://a.example/x", generic=True, timeout=5)
    assert "unsupported scheme" in str(caught.value) and target in str(caught.value)
    assert len(fake.calls) == 1


def test_a_redirect_refusal_reaches_the_cli_like_a_credential_refusal():
    assert issubclass(cr.RedirectRefused, cr.CredentialRedirectRefused)


def test_the_setting_is_an_owner_select_with_the_three_values():
    from localm import settings_schema as ss
    from localm.config import DEFAULT_CONFIG
    field = next(f for f in ss.CORE_FIELDS if f.key == "credential_redirects")
    assert field.options == MODES
    assert field.tier == ss.Tier.OWNER
    assert DEFAULT_CONFIG["credential_redirects"] == "same_host"


# --------------------------------------------------------------------------- #
#  urllib: CredentialRedirect                                                 #
# --------------------------------------------------------------------------- #

_CREDS = {"X-Localm-Token": "secret", "Authorization": "Bearer x", "User-Agent": "localm"}


def _redirect(url, newurl):
    req = urllib.request.Request(url, headers=_CREDS, method="GET")
    return http_ssl.CredentialRedirect().redirect_request(
        req, io.BytesIO(b""), 302, "Found", {}, newurl)


@pytest.mark.parametrize("value,carried", [
    ("same_origin", False), ("same_host", True), ("any", True)])
def test_the_http_to_https_upgrade_per_value(mode, value, carried):
    mode(value)
    new = _redirect("http://proxy.example/dl", "https://proxy.example/f")
    names = {k.lower() for k in new.headers}
    assert ("x-localm-token" in names) is carried
    assert ("authorization" in names) is carried
    assert new.localm_credential_dropped is (not carried)


def _pair(code, *, target_status=200):
    """A loopback server answering every request with *code* to a second
    loopback server on another port, which records each request's headers and
    answers *target_status*. Returns (redirector origin, target origin, seen,
    stop)."""
    seen = []

    class _Target(http.server.BaseHTTPRequestHandler):
        def _answer(self):
            self.rfile.read(int(self.headers.get("Content-Length") or 0))
            seen.append(dict(self.headers))
            body = b'{"data": [{"embedding": [0.5]}]}'
            self.send_response(target_status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        do_GET = do_POST = _answer

        def log_message(self, *a):
            pass

    target = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Target)
    target_origin = f"http://127.0.0.1:{target.server_address[1]}"

    class _Redirector(http.server.BaseHTTPRequestHandler):
        def _answer(self):
            self.rfile.read(int(self.headers.get("Content-Length") or 0))
            self.send_response(code)
            self.send_header("Location", target_origin + self.path)
            self.send_header("Content-Length", "0")
            self.end_headers()

        do_GET = do_POST = _answer

        def log_message(self, *a):
            pass

    redirector = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Redirector)
    for s in (target, redirector):
        threading.Thread(target=s.serve_forever, daemon=True).start()

    def stop():
        target.shutdown()
        redirector.shutdown()

    return f"http://127.0.0.1:{redirector.server_address[1]}", target_origin, seen, stop


def _urllib_get(url, headers):
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}),
                                         http_ssl.CredentialRedirect)
    with opener.open(urllib.request.Request(url, headers=headers), timeout=10) as r:
        return r.status


@pytest.mark.parametrize("value,carried", [
    ("same_origin", False), ("same_host", False), ("any", True)])
def test_urllib_cross_host_redirect_per_value(mode, caplog, value, carried):
    mode(value)
    origin, target, seen, stop = _pair(302)
    try:
        with caplog.at_level(logging.WARNING, logger="localm"):
            assert _urllib_get(origin + "/api/extra/generate", {"Authorization": "Bearer kcpp-secret"}) == 200
    finally:
        stop()
    assert len(seen) == 1
    assert (seen[0].get("Authorization") == "Bearer kcpp-secret") is carried
    warned = [r.getMessage() for r in caplog.records if "credential was sent" in r.getMessage()]
    if carried:
        assert len(warned) == 1 and origin in warned[0] and target in warned[0]
    else:
        assert warned == []


def test_urllib_401_after_a_dropped_credential_names_target_and_setting(mode):
    mode("same_host")
    origin, target, seen, stop = _pair(302, target_status=401)
    try:
        with pytest.raises(http_ssl.CredentialRedirectHTTPError) as caught:
            _urllib_get(origin + "/api/extra/generate", {"Authorization": "Bearer kcpp-secret"})
    finally:
        stop()
    note = http_ssl.credential_note(caught.value)
    assert target + "/api/extra/generate" in note
    assert "credential_redirects is same_host" in note
    assert "HTTP 401" in note


def test_urllib_401_without_a_dropped_credential_is_a_plain_http_error(mode):
    mode("any")
    origin, _target, _seen, stop = _pair(302, target_status=401)
    try:
        with pytest.raises(urllib.error.HTTPError) as caught:
            _urllib_get(origin + "/api/extra/generate", {"Authorization": "Bearer kcpp-secret"})
    finally:
        stop()
    assert not isinstance(caught.value, http_ssl.CredentialRedirectHTTPError)


@pytest.mark.parametrize("value", MODES)
def test_the_update_and_report_redirect_handler_ignores_the_setting(mode, value):
    mode(value)
    req = urllib.request.Request("https://proxy.example/dl", headers=_CREDS)
    new = http_ssl.HttpsOnlyRedirect().redirect_request(
        req, io.BytesIO(b""), 302, "Found", {}, "https://cdn.example/f")
    assert {k.lower() for k in new.headers} == {"user-agent"}
    req = urllib.request.Request("https://proxy.example/dl", headers=_CREDS)
    new = http_ssl.HttpsOnlyRedirect().redirect_request(
        req, io.BytesIO(b""), 302, "Found", {}, "https://proxy.example:8443/f")
    assert {k.lower() for k in new.headers} == {k.lower() for k in _CREDS}


# --------------------------------------------------------------------------- #
#  requests: the --url / LOCALM_URL / rag --url clients                       #
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("value,carried", [
    ("same_origin", False), ("same_host", False), ("any", True)])
def test_requests_cross_port_redirect_per_value(mode, caplog, value, carried):
    mode(value)
    origin, target, seen, stop = _pair(307)
    try:
        with caplog.at_level(logging.WARNING, logger="localm"):
            resp = http_ssl.send("POST", origin + "/v1/x", json={"a": 1},
                           headers={"Authorization": "Bearer owner-key"}, timeout=10)
    finally:
        stop()
    assert resp.status_code == 200
    assert len(seen) == 1
    assert (seen[0].get("Authorization") == "Bearer owner-key") is carried
    warned = [r.getMessage() for r in caplog.records if "credential was sent" in r.getMessage()]
    assert bool(warned) is carried


def test_requests_401_after_a_dropped_credential_names_target_and_setting(mode):
    mode("same_host")
    origin, target, _seen, stop = _pair(307, target_status=401)
    try:
        with pytest.raises(cr.CredentialRedirectRefused) as caught:
            http_ssl.send("POST", origin + "/v1/x", json={},
                    headers={"Authorization": "Bearer owner-key"}, timeout=10)
    finally:
        stop()
    assert target + "/v1/x" in str(caught.value)
    assert "credential_redirects is same_host" in str(caught.value)


def test_server_call_reports_the_refusal_text(mode):
    from localm.cli._core import server_call
    mode("same_host")
    origin, target, _seen, stop = _pair(307, target_status=403)
    try:
        state, payload = server_call(origin, {"Authorization": "Bearer k"}, "POST", "/v1/x",
                                     json_body={})
    finally:
        stop()
    assert state == "unauthorized"
    assert target in payload and "credential_redirects" in payload


# --------------------------------------------------------------------------- #
#  Clients that never follow a redirect                                       #
# --------------------------------------------------------------------------- #

def test_the_coder_url_backend_names_the_target_and_the_setting():
    import requests
    from localm.plugins.coder.backends.http import CoderServerError, _raise_on_redirect
    resp = requests.Response()
    resp.status_code = 302
    resp.raw = io.BytesIO(b"")
    resp.headers["Location"] = "https://final.example/v1/chat"
    with pytest.raises(CoderServerError) as caught:
        _raise_on_redirect(resp, "https://first.example/v1/chat")
    assert "https://final.example/v1/chat" in str(caught.value)
    assert "credential_redirects" in str(caught.value)


def test_peer_routing_names_the_target_and_the_setting():
    import requests
    from localm.peer_routing import PeerCredentialError, _refuse_peer_redirect
    resp = requests.Response()
    resp.status_code = 307
    resp.headers["Location"] = "http://127.0.0.1:9/x"
    with pytest.raises(PeerCredentialError) as caught:
        _refuse_peer_redirect(resp)
    assert "http://127.0.0.1:9/x" in str(caught.value)
    assert "credential_redirects" in str(caught.value)
