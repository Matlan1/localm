# SPDX-License-Identifier: AGPL-3.0-or-later
"""Where a refused login came from: the relay remembers the visitor while the
connection lasts, and the management log says "this computer" only when it is known."""

from __future__ import annotations

import asyncio
from ipaddress import ip_address
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from localm import portmux


@pytest.fixture(autouse=True)
def _relayed(monkeypatch):
    monkeypatch.setattr(portmux, "_visitors", {})
    monkeypatch.setattr(portmux, "_direct", False)


class _From:
    """A writer whose other end has the address *address*."""

    def __init__(self, writer, address):
        self._writer, self._address = writer, address

    def __getattr__(self, name):
        return getattr(self._writer, name)

    def get_extra_info(self, name, default=None):
        return self._address if name == "peername" else self._writer.get_extra_info(name, default)


def _request(port, host="127.0.0.1", **headers):
    return SimpleNamespace(client=SimpleNamespace(host=host, port=port),
                           headers={k.replace("_", "-"): v for k, v in headers.items()})


@pytest.mark.parametrize("address, known", [
    (("127.0.0.1", 5), "127.0.0.1"), (("::1", 5, 0, 0), "::1"), (("192.0.2.7", 5), "192.0.2.7"),
    (("::ffff:192.0.2.7", 5, 0, 0), "192.0.2.7"), (("fe80::1%4", 5, 0, 4), "fe80::1"),
    (None, "")])
def test_the_relay_knows_its_visitor_only_while_it_is_there(address, known):
    seen = []

    async def scene():
        async def app(reader, writer):
            await reader.readexactly(2)
            port = writer.get_extra_info("peername")[1]
            seen.append(portmux.visitor_address(_request(port)))
            seen.append(portmux.visitor_address(_request(port, x_forwarded_for=f"127.0.0.1:{port}")))
            writer.write(b"ok")
            await writer.drain()
            writer.close()

        async def public(reader, writer):
            await portmux._relay(await reader.readexactly(1), reader, _From(writer, address), inner_port)
            writer.close()
            done.set()
        done = asyncio.Event()
        inner = await asyncio.start_server(app, "127.0.0.1", 0)
        inner_port = inner.sockets[0].getsockname()[1]
        outer = await asyncio.start_server(public, "127.0.0.1", 0)
        reader, writer = await asyncio.open_connection(*outer.sockets[0].getsockname()[:2])
        writer.write(b"hi")
        writer.write_eof()
        assert await reader.read() == b"ok"
        writer.close()
        await asyncio.wait_for(done.wait(), 10)
        inner.close()
        outer.close()
    asyncio.run(scene())
    assert seen == [known, ""]
    assert portmux._visitors == {}


@pytest.mark.parametrize("direct, request_, known", [
    (False, _request(4000), ""), (True, _request(4000), "127.0.0.1"),
    (True, _request(4000, "192.0.2.7"), "192.0.2.7"),
    (True, _request(4000, x_forwarded_for="192.0.2.7"), ""),
    (True, SimpleNamespace(client=None, headers={}), "")])
def test_without_the_relay_the_address_itself_counts(monkeypatch, direct, request_, known):
    monkeypatch.setattr(portmux, "_direct", direct)
    assert portmux.visitor_address(request_) == known


@pytest.fixture
def login(monkeypatch):
    """A function that signs in with a wrong key as *visitor*, who hangs up at once,
    and returns what is logged."""
    from fastapi.testclient import TestClient

    from localm import auth, bindhost, mgmt_events
    from localm.inference.http_server import create_app
    monkeypatch.setenv("LOCALM_API_KEY", "owner-key-for-this-test")
    monkeypatch.setattr(bindhost, "_interface_addresses", lambda: {ip_address("198.51.100.4")})
    engine = MagicMock()
    engine.display_name = "m"
    real = auth.key_grant

    def hang_up(key):
        portmux._visitors.clear()
        return real(key)
    monkeypatch.setattr(auth, "key_grant", hang_up)

    def run(visitor, **headers):
        logged = []
        monkeypatch.setattr(mgmt_events, "record", lambda kind, **k: logged.append((kind, k["loopback"])))
        portmux._visitors[50000] = visitor
        with TestClient(create_app(engine)) as client:
            assert client.post("/api/session", json={"key": "wrong"}, headers=headers).status_code == 401
        return logged
    return run


@pytest.mark.parametrize("visitor, here", [
    ("127.0.0.1", True), ("198.51.100.4", True), ("192.0.2.7", False), ("", False)])
def test_a_refused_login_is_logged_with_the_visitors_place(login, visitor, here):
    assert login(visitor) == [("login_failed", here)]


def test_a_forwarded_login_is_not_called_local(login):
    assert login("127.0.0.1", **{"X-Forwarded-For": "127.0.0.1:50000"}) == [("login_failed", False)]
