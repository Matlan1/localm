# SPDX-License-Identifier: AGPL-3.0-or-later
"""Where a refused login came from: the relay remembers the visitor while the
connection lasts, and the management log says "this computer" only when it is known."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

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


@pytest.mark.parametrize("address, local", [
    (("127.0.0.1", 5), True), (("127.0.0.2", 5), True), (("::1", 5, 0, 0), True),
    (("::ffff:127.0.0.1", 5, 0, 0), True), (("192.0.2.7", 5), False),
    (("::ffff:192.0.2.7", 5, 0, 0), False), (None, False)])
def test_the_relay_knows_its_visitor_only_while_it_is_there(address, local):
    seen = []

    async def scene():
        async def app(reader, writer):
            await reader.readexactly(2)
            host, port = writer.get_extra_info("peername")[:2]
            seen.append(portmux.visitor_is_local(SimpleNamespace(host=host, port=port)))
            seen.append(portmux.visitor_is_local(SimpleNamespace(host="127.0.0.1", port=0)))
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
    assert seen == [local, False]
    assert portmux._visitors == {}


@pytest.mark.parametrize("direct, client, local", [
    (False, None, False),
    (False, SimpleNamespace(host="127.0.0.1", port=4000), False),
    (True, SimpleNamespace(host="127.0.0.1", port=4000), True),
    (True, SimpleNamespace(host="192.0.2.7", port=4000), False),
    (True, SimpleNamespace(host="127.0.0.1", port=0), False)])
def test_without_the_relay_the_address_itself_counts(monkeypatch, direct, client, local):
    monkeypatch.setattr(portmux, "_direct", direct)
    assert portmux.visitor_is_local(client) is local


@pytest.mark.parametrize("visitor, local", [("127.0.0.1", True), ("192.0.2.7", False)])
def test_a_refused_login_is_logged_with_the_visitors_place(monkeypatch, visitor, local):
    from unittest.mock import MagicMock

    from fastapi.testclient import TestClient

    from localm import mgmt_events
    from localm.inference.http_server import create_app
    monkeypatch.setenv("LOCALM_API_KEY", "owner-key-for-this-test")
    logged = []
    monkeypatch.setattr(mgmt_events, "record", lambda kind, **k: logged.append((kind, k["loopback"])))
    engine = MagicMock()
    engine.display_name = "m"
    monkeypatch.setitem(portmux._visitors, 50000, visitor)
    with TestClient(create_app(engine)) as client:
        assert client.post("/api/session", json={"key": "wrong"}).status_code == 401
    assert logged == [("login_failed", local)]
