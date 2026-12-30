# SPDX-License-Identifier: AGPL-3.0-or-later
"""Without an API key only a browser on this computer gets the shell token: from the
second local port, never from the page."""

from __future__ import annotations

import http.client
import json
import re
import socket
import struct
import sys
import time
import types

import pytest
from fastapi.testclient import TestClient

from localm import auth, local_door
from localm.config import update_config
from localm.inference.http_server import create_app, mount_gui_surface
from localm.local_door import LocalDoor, door_ports, token_for

MAIN = 8642
PAGE = f"http://127.0.0.1:{MAIN}"


@pytest.fixture(autouse=True)
def _keyless(monkeypatch):
    for name in ("LOCALM_API_KEY", "LOCALM_REQUIRE_AUTH"):
        monkeypatch.delenv(name, raising=False)
    auth.clear_api_key()
    yield
    auth.clear_api_key()


@pytest.fixture
def app(monkeypatch):
    monkeypatch.setattr(local_door, "door_ports", lambda main: ())
    a = create_app(None)
    a.state.instance_mode, a.state.bind_host = "api", "127.0.0.1"
    a.state.instance_port, a.state.instance_scheme = MAIN, "http"
    assert mount_gui_surface(a) is True
    a.state.local_door = LocalDoor(MAIN, token_for(a))
    yield a
    a.state.local_door.close()


@pytest.fixture
def door(app):
    app.state.local_door.open()
    return app.state.local_door


def _page(app, **headers):
    r = TestClient(app).get("/", headers={"Host": f"127.0.0.1:{MAIN}", **headers})
    assert app.state.shell_token not in r.text and "SHELL_TOKEN__" not in r.text
    found = re.search(r"window\.__LOCALM_DOOR__=(\{[^<]*?\});", r.text)
    return (json.loads(found.group(1)) if found else None), r


def _ask(door, body=None, method="POST", **changed):
    """(status, body, the origin allowed to read it) of a request like the page's
    own, with headers *changed* (None leaves one out)."""
    headers = {"Host": f"127.0.0.1:{door.port}", "Origin": PAGE, **changed}
    conn = http.client.HTTPConnection("127.0.0.1", door.port, timeout=10)
    conn.putrequest(method, "/", skip_host=True)
    body = (door.value if body is None else body).encode()
    for name, value in {**headers, "Content-Length": str(len(body))}.items():
        if value is not None:
            conn.putheader(name.replace("_", "-"), value)
    conn.endheaders(body)
    r = conn.getresponse()
    return r.status, r.read().decode(), r.getheader("Access-Control-Allow-Origin")


def test_the_page_names_the_door_and_never_holds_the_token(app):
    seen, r = _page(app)
    door = app.state.local_door
    assert seen == {"port": door.port, "value": door.value}
    assert f"connect-src 'self' blob: https://huggingface.co https://*.hf.co " \
           f"http://127.0.0.1:{door.port};" in r.headers["content-security-policy"]


@pytest.mark.parametrize("headers", [
    {"Host": "llm.example.internal", "Origin": "https://llm.example.internal"},
    {"Host": "llm.example.internal"},
    {"Origin": "https://evil.example"},
    {"Origin": f"http://localhost:{MAIN}"},
])
def test_a_page_of_another_name_does_not_get_the_value(app, headers):
    assert _page(app, **headers)[0] == {}


def test_a_visitor_through_a_proxy_gets_no_token_from_the_page(app):
    seen, _ = _page(app, **{"X-Forwarded-For": "203.0.113.9"})
    assert set(seen) == {"port", "value"}
    r = TestClient(app).get("/v1/config", headers={"Authorization": f"Bearer {seen['value']}"})
    assert r.status_code == 403


@pytest.mark.parametrize("state", ["owner key", "named key", "required", "network"])
def test_no_door_with_a_key_or_on_the_network(app, door, state):
    if state == "owner key":
        auth.set_api_key("owner-key-1")
    elif state == "named key":
        auth.create_key("phone", ["chat"])
    elif state == "required":
        update_config(lambda cfg: cfg.update(require_auth=True))
    else:
        app.state.bind_host = "0.0.0.0"
    assert _page(app)[0] is None
    assert _ask(door) == (403, "", None)


def test_the_page_gets_the_token_at_the_door(app, door):
    for origin in (PAGE, f"http://localhost:{MAIN}", f"http://[::1]:{MAIN}"):
        assert _ask(door, Origin=origin) == (200, app.state.shell_token, origin)


def test_a_localhost_subdomain_opens_like_localhost(app):
    seen, _ = _page(app, Host=f"localm.localhost:{MAIN}")
    assert seen["value"] == app.state.local_door.value
    assert _ask(app.state.local_door, Origin=f"http://localm.localhost:{MAIN}")[0] == 200


def test_a_server_with_a_certificate_answers_its_https_page_only():
    door = LocalDoor(MAIN, lambda: "T", "https")
    door.open()
    try:
        page = f"https://localhost:{MAIN}"
        assert _ask(door, Origin=page) == (200, "T", page)
        assert _ask(door) == (403, "", None)
    finally:
        door.close()


@pytest.mark.parametrize("scheme, port", [("http", 80), ("https", 443)])
def test_an_origin_without_a_port_means_the_usual_one(scheme, port):
    ask = local_door._origin_is_the_page
    assert ask(f"{scheme}://localhost", port, scheme) and not ask(f"{scheme}://localhost", MAIN, scheme)


@pytest.mark.parametrize("wrong", [
    {"body": "x" * 43}, {"body": ""}, {"body": "x" * 5000}, {"Origin": None},
    {"Origin": "null"}, {"Origin": "http://127.0.0.1:3000"}, {"Origin": "http://127.0.0.1"},
    {"Origin": f"https://127.0.0.1:{MAIN}"}, {"Origin": f"http://evil.example:{MAIN}"},
    {"Origin": f"http://127.0.0.1.evil.example:{MAIN}"}, {"Origin": "http://127.0.0.1:x"},
    {"Host": None}, {"Host": "evil.example"}, {"Host": f"127.0.0.1:{MAIN}"},
])
def test_the_door_refuses_anything_else(door, wrong):
    assert _ask(door, **wrong) == (403, "", None)


def _head(door, length, method="POST", **changed):
    headers = {"Host": f"127.0.0.1:{door.port}", "Origin": PAGE, "Content-Length": length, **changed}
    return (f"{method} / HTTP/1.1\r\n" + "".join(f"{k}: {v}\r\n" for k, v in headers.items() if v is not None) + "\r\n").encode()


@pytest.mark.parametrize("wrong", [{"Host": None}, {"Origin": "null"}, {"length": 5000}, {"method": "OPTIONS"}])
def test_a_refusal_waits_for_the_rest_of_the_request(door, wrong):
    request = {"length": 43, **wrong}
    with socket.create_connection(("127.0.0.1", door.port), timeout=10) as s:
        s.sendall(_head(door, **request))
        s.settimeout(0.3)
        with pytest.raises(TimeoutError):
            s.recv(1)
        s.settimeout(10)
        s.sendall(b"x" * request["length"])
        assert s.recv(12) == (b"HTTP/1.0 501" if "method" in wrong else b"HTTP/1.0 403")


@pytest.mark.parametrize("length", [local_door._MAX_UNREAD + 1, "9" * 5000, "-1", "x"])
def test_a_very_long_request_is_refused_unread(door, length):
    with socket.create_connection(("127.0.0.1", door.port), timeout=10) as s:
        s.sendall(_head(door, length))
        s.settimeout(local_door.REQUEST_TIMEOUT / 2)
        assert s.recv(12) == b"HTTP/1.0 403"


def test_a_refused_visitor_that_never_sends_the_rest_is_answered_in_the_end(app, monkeypatch):
    monkeypatch.setattr(local_door, "REQUEST_TIMEOUT", 0.2)
    door = app.state.local_door
    door.open()
    with socket.create_connection(("127.0.0.1", door.port), timeout=10) as s:
        s.sendall(_head(door, 43, Origin="null"))
        assert s.recv(12) == b"HTTP/1.0 403"


def test_a_refused_request_in_pieces_is_read_to_its_end(door):
    with socket.create_connection(("127.0.0.1", door.port), timeout=10) as s:
        s.sendall(_head(door, 50, Origin="null") + b"x" * 20)
        s.settimeout(0.3)
        for rest in (b"x" * 20, b"x" * 10):
            with pytest.raises(TimeoutError):
                s.recv(1)
            s.sendall(rest)
        s.settimeout(10)
        assert s.recv(12) == b"HTTP/1.0 403"


def test_a_refused_visitor_that_sends_drop_by_drop_is_answered_after_the_limit(app, monkeypatch):
    monkeypatch.setattr(local_door, "REQUEST_TIMEOUT", 0.6)
    door = app.state.local_door
    door.open()
    with socket.create_connection(("127.0.0.1", door.port), timeout=10) as s:
        s.sendall(_head(door, 5000, Origin="null"))
        s.settimeout(0.1)
        for _ in range(60):
            s.sendall(b"x")
            try:
                assert s.recv(12) == b"HTTP/1.0 403"
                break
            except TimeoutError:
                continue
        else:
            pytest.fail("no answer")


def test_a_visitor_that_leaves_is_no_error(door, monkeypatch):
    said, errors = [], []
    monkeypatch.setattr(local_door._log, "debug", lambda text, *a: said.append(text % a))
    monkeypatch.setattr(door._server, "handle_error", lambda *a: errors.append(a))
    s = socket.create_connection(("127.0.0.1", door.port), timeout=10)
    s.sendall(_head(door, 43, Origin="null"))
    time.sleep(0.3)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("hh" if sys.platform == "win32" else "ii", 1, 0))
    s.close()
    until = time.monotonic() + 10
    while not errors and not any("the visitor left" in t for t in said) and time.monotonic() < until:
        time.sleep(0.02)
    assert not errors and any("the visitor left" in t for t in said)


def test_the_door_answers_only_a_post(door):
    assert _ask(door, method="GET")[0] == _ask(door, method="OPTIONS")[0] == 501


def test_a_message_over_the_limit_is_not_read(door, monkeypatch):
    monkeypatch.setattr(local_door, "_MAX_BODY", len(door.value) - 1)
    assert _ask(door) == (403, "", None)


def test_a_silent_visitor_does_not_hold_the_door(app, monkeypatch):
    monkeypatch.setattr(local_door, "REQUEST_TIMEOUT", 60)
    door = app.state.local_door
    door.open()
    with socket.create_connection(("127.0.0.1", door.port), timeout=10):
        assert _ask(door)[0] == 200


def test_a_silent_visitor_is_cut_off(app, monkeypatch):
    monkeypatch.setattr(local_door, "REQUEST_TIMEOUT", 0.2)
    door = app.state.local_door
    door.open()
    with socket.create_connection(("127.0.0.1", door.port), timeout=10) as s:
        assert s.recv(1) == b""


def test_the_door_keeps_its_port_over_a_restart():
    assert door_ports(8642) == (28642, 18642)
    assert door_ports(45536) == (25536, 55536) and door_ports(60000) == (40000, 50000)


def test_with_the_usual_port_taken_a_restart_finds_the_same_other_one():
    with socket.socket() as other:
        other.bind(("127.0.0.1", 0))
        other.listen()
        main = other.getsockname()[1] - 20000
        ports = []
        for _ in range(2):
            door = LocalDoor(main, lambda: "T")
            ports.append(door.open())
            door.close()
    assert ports == [main + 10000] * 2


def test_the_door_listens_on_this_computer_only(door):
    assert door._server.socket.getsockname() == ("127.0.0.1", door.port)


def test_a_taken_or_reserved_port_gives_another_one(monkeypatch):
    real = local_door.create_listen_socket
    for error in (OSError("in use"), PermissionError("reserved")):
        def listen(host, port, error=error):
            if port:
                raise error
            return real(host, port)
        monkeypatch.setattr(local_door, "create_listen_socket", listen)
        door = LocalDoor(MAIN, lambda: "T")
        try:
            assert door.open() not in (None, *door_ports(MAIN)) and door.open() == door.port
        finally:
            door.close()


def test_without_any_port_the_page_still_comes(app, monkeypatch):
    def refuse(host, port):
        raise OSError("no port")
    monkeypatch.setattr(local_door, "create_listen_socket", refuse)
    assert _page(app)[0] == {}


def test_a_closed_door_stays_closed(app, door):
    port = door.port
    door.close()
    assert door.open() is None
    with pytest.raises(OSError):
        socket.create_connection(("127.0.0.1", port), timeout=2).close()


@pytest.mark.parametrize("host, cert, scheme", [
    ("127.0.0.1", None, "http"), ("127.0.0.1", "cert.pem", "https"), ("0.0.0.0", None, None)])
def test_only_a_local_server_has_a_door_and_closes_it(monkeypatch, host, cert, scheme):
    from contextlib import nullcontext

    from localm import instances, portmux
    from localm.inference import http_server
    seen = []
    monkeypatch.setattr(instances, "advertise", lambda *a, **k: nullcontext({}))
    monkeypatch.setattr(http_server, "_announce_stopping", lambda: None)
    monkeypatch.setattr(http_server, "_shutdown_teardown", lambda **kw: None)
    monkeypatch.setattr(portmux, "run_server", lambda app, **k: seen.append(
        getattr(app.state, "local_door", None)))
    a = types.SimpleNamespace(state=types.SimpleNamespace())
    http_server.run_advertised(a, host, MAIN, mode="full", ssl_certfile=cert)
    assert getattr(seen[0], "scheme", None) == scheme
    if scheme:
        assert seen[0].main_port == MAIN and seen[0].open() is None
