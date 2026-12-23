# SPDX-License-Identifier: AGPL-3.0-or-later
"""Stopping a served port ends, whatever connections are open or arriving, and a
stop files no crash report. Real sockets and the real serve functions."""

from __future__ import annotations

import asyncio
import contextlib
import gc
import socket
import ssl
import sys
import time

import pytest

pytest.importorskip("uvicorn")

from localm import portmux, tls

_MIB = 1024 * 1024


async def _app(scope, receive, send):
    if scope["type"] == "lifespan":
        while True:
            message = await receive()
            kind = message["type"].rsplit(".", 1)[1]
            await send({"type": "lifespan.%s.complete" % kind})
            if kind == "shutdown":
                return
    await send({"type": "http.response.start", "status": 200, "headers": []})
    await send({"type": "http.response.body", "body": b"ok"})


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _front_listeners(monkeypatch, wrap=None) -> list:
    """Every public listener portmux opens from here on; *wrap* replaces its
    accept callback."""
    real = asyncio.start_server
    listeners: list = []

    async def start_server(callback, *args, **kwargs):
        if wrap is not None:
            callback = wrap(callback, listeners)
        listeners.append(await real(callback, *args, **kwargs))
        return listeners[-1]

    monkeypatch.setattr(portmux.asyncio, "start_server", start_server)
    return listeners


async def _serve(use_tls, tmp_path, listeners, app=_app):
    """A served port as ``(task, port)``, returned once it is listening."""
    port = _free_port()
    if use_tls:
        cert, key = tls.ensure_cert(tmp_path, hostnames=["127.0.0.1"])
        serving = portmux._serve_async(app, "127.0.0.1", port, cert, key, "warning")
    else:
        serving = portmux._serve_async_plain(app, "127.0.0.1", port, "warning")
    task = asyncio.ensure_future(serving)
    async with asyncio.timeout(10):
        while not listeners:
            assert not task.done(), task.exception()
            await asyncio.sleep(0.01)
    return task, port


async def _stop(task) -> None:
    """Ask the server to stop, as Ctrl+C does, and require that it ends."""
    for server in list(portmux._servers):
        server.should_exit = True
    done, _ = await asyncio.wait({task}, timeout=10)
    assert done, "the stop did not end within 10 s"
    task.result()


async def _closed_by_the_server(client) -> bool:
    client.setblocking(False)
    try:
        async with asyncio.timeout(5):
            return await asyncio.get_running_loop().sock_recv(client, 1) == b""
    except ConnectionError:
        return True


_BOTH = pytest.mark.parametrize("use_tls", [False, True], ids=["plain", "tls"])


@_BOTH
def test_a_stop_closes_a_connection_whose_task_never_ran(use_tls, tmp_path, monkeypatch):
    listeners = _front_listeners(monkeypatch)
    real = portmux._track_conn_task

    def cancelled_at_once(inflight, coro):
        real(inflight, coro)
        for task in list(inflight):
            task.cancel()

    monkeypatch.setattr(portmux, "_track_conn_task", cancelled_at_once)

    async def go():
        task, port = await _serve(use_tls, tmp_path, listeners)
        with socket.create_connection(("127.0.0.1", port)) as client:
            await asyncio.sleep(0.2)
            await _stop(task)
            assert await _closed_by_the_server(client)

    asyncio.run(go())


@_BOTH
def test_a_stop_closes_a_connection_announced_after_it_began(use_tls, tmp_path, monkeypatch):
    held: list = []

    def announce_late(callback, listeners):
        def on_accept(reader, writer):
            async def later():
                while listeners[0].is_serving():
                    await asyncio.sleep(0.005)
                callback(reader, writer)
            held.append(asyncio.ensure_future(later()))
        return on_accept

    listeners = _front_listeners(monkeypatch, announce_late)

    async def go():
        task, port = await _serve(use_tls, tmp_path, listeners)
        with socket.create_connection(("127.0.0.1", port)) as client:
            await asyncio.sleep(0.2)
            assert held
            await _stop(task)
            assert await _closed_by_the_server(client)

    asyncio.run(go())


def _sends_then_waits(monkeypatch, size, writers=None):
    """Every connection gets *size* bytes queued and is then held open; its
    writer is kept in *writers*."""
    async def handle(reader, writer, internal_port, public_port, state):
        if writers is not None:
            writers.append(writer)
        try:
            writer.write(b"x" * size)
            await asyncio.Event().wait()
        finally:
            writer.close()

    monkeypatch.setattr(portmux, "_handle_conn_plain", handle)


def test_a_stop_delivers_the_bytes_already_queued_for_a_client(tmp_path, monkeypatch):
    listeners = _front_listeners(monkeypatch)
    _sends_then_waits(monkeypatch, 24 * _MIB)

    async def go():
        loop = asyncio.get_running_loop()
        task, port = await _serve(False, tmp_path, listeners)
        with socket.create_connection(("127.0.0.1", port)) as client:
            client.setblocking(False)
            await asyncio.sleep(0.2)

            async def read_all():
                """Reads nothing until the stop has closed the listener."""
                while listeners[0].is_serving():
                    await asyncio.sleep(0.005)
                await asyncio.sleep(0.2)
                got = 0
                with contextlib.suppress(ConnectionError):
                    while chunk := await loop.sock_recv(client, _MIB):
                        got += len(chunk)
                return got

            reading = asyncio.ensure_future(read_all())
            await _stop(task)
            async with asyncio.timeout(10):
                assert await reading == 24 * _MIB

    asyncio.run(go())


def test_a_stop_cuts_off_a_client_that_reads_nothing(tmp_path, monkeypatch):
    listeners = _front_listeners(monkeypatch)
    _sends_then_waits(monkeypatch, 64 * _MIB)
    monkeypatch.setattr(portmux, "GRACEFUL_SHUTDOWN_TIMEOUT", 0.3)

    async def go():
        task, port = await _serve(False, tmp_path, listeners)
        with socket.create_connection(("127.0.0.1", port)):
            await asyncio.sleep(0.2)
            await _stop(task)

    asyncio.run(go())


def test_a_stop_cuts_off_only_the_clients_still_owed_bytes(tmp_path, monkeypatch):
    listeners = _front_listeners(monkeypatch)
    writers: list = []
    _sends_then_waits(monkeypatch, 24 * _MIB, writers)
    monkeypatch.setattr(portmux, "GRACEFUL_SHUTDOWN_TIMEOUT", 1.5)

    async def go():
        loop = asyncio.get_running_loop()
        task, port = await _serve(False, tmp_path, listeners)
        with socket.create_connection(("127.0.0.1", port)) as late_reader, \
                socket.create_connection(("127.0.0.1", port)):
            late_reader.setblocking(False)
            await asyncio.sleep(0.2)

            async def read_all():
                while listeners[0].is_serving():
                    await asyncio.sleep(0.005)
                while await loop.sock_recv(late_reader, _MIB):
                    pass

            reading = asyncio.ensure_future(read_all())
            await _stop(task)
            reading.cancel()
        assert len(writers) == 2

    asyncio.run(go())


def test_a_stop_ends_when_a_closed_connection_stays_counted(tmp_path, monkeypatch):
    listeners = _front_listeners(monkeypatch)
    monkeypatch.setattr(portmux, "GRACEFUL_SHUTDOWN_TIMEOUT", 0.3)
    warned: list = []
    monkeypatch.setattr(portmux._log, "warning", lambda msg, *a: warned.append(msg % a))

    async def go():
        task, _port = await _serve(False, tmp_path, listeners)
        # What the Windows transport leaves when closing its socket raises.
        listeners[0]._attach()
        await _stop(task)
        assert any("still counted as open" in line for line in warned), warned

    asyncio.run(go())


def test_a_cancelled_connect_that_was_refused_reports_nothing(monkeypatch):
    async def refused(*args, **kwargs):
        raise ConnectionRefusedError("refused")

    monkeypatch.setattr(portmux.asyncio, "open_connection", refused)

    async def go():
        loop = asyncio.get_running_loop()
        reported: list = []
        loop.set_exception_handler(lambda _loop, context: reported.append(context["message"]))
        for passes in range(12):
            connecting = asyncio.ensure_future(portmux._connect_within(9, 1.0))
            for _ in range(passes):
                await asyncio.sleep(0)
            connecting.cancel()
            await asyncio.gather(connecting, return_exceptions=True)
            await asyncio.sleep(0.05)
            gc.collect()
            await asyncio.sleep(0)
        assert reported == []

    asyncio.run(go())


@pytest.mark.skipif(sys.platform != "win32",
                    reason="only the Windows event loop raises for this")
@_BOTH
def test_a_connection_accepted_as_the_listener_closes_reports_nothing(
        use_tls, tmp_path, monkeypatch):
    listeners = _front_listeners(monkeypatch)
    logged: list = []
    monkeypatch.setattr(portmux._log, "debug", lambda msg, *a: logged.append(msg % a))

    async def go():
        reported: list = []
        asyncio.get_running_loop().set_exception_handler(
            lambda _loop, context: reported.append(context))
        task, port = await _serve(use_tls, tmp_path, listeners)
        with socket.create_connection(("127.0.0.1", port)):
            await asyncio.sleep(0)
            listeners[0].close()
            await asyncio.sleep(0.1)
        await _stop(task)
        assert reported == []
        assert any("listener was closing" in line for line in logged), logged

    asyncio.run(go())


def test_every_other_loop_error_still_reaches_the_handler(tmp_path, monkeypatch):
    listeners = _front_listeners(monkeypatch)

    async def go():
        loop = asyncio.get_running_loop()
        reported: list = []
        loop.set_exception_handler(lambda _loop, context: reported.append(context["exception"]))
        task, _port = await _serve(False, tmp_path, listeners)

        def fail(error):
            raise error

        errors = [RuntimeError("boom"), AssertionError("somebody else's")]
        for error in errors:
            loop.call_soon(fail, error)
        await asyncio.sleep(0.05)
        await _stop(task)
        assert reported == errors

    asyncio.run(go())


def test_an_error_reaches_the_default_handler_when_there_was_none(monkeypatch):
    async def go():
        loop = asyncio.get_running_loop()
        seen: list = []
        monkeypatch.setattr(loop, "default_exception_handler",
                            lambda context: seen.append(context["message"]))
        portmux._quiet_accept_after_close(loop)
        with contextlib.suppress(Exception):
            loop.call_exception_handler({"message": "plain"})
        assert seen == ["plain"]

    asyncio.run(go())


_GET = b"GET / HTTP/1.1\r\nHost: x\r\n\r\n"


async def _client(use_tls, tmp_path, port):
    context = None
    if use_tls:
        context = ssl.create_default_context(cafile=str(tls.ca_cert_path(tmp_path)))
    return await asyncio.open_connection(
        "127.0.0.1", port, ssl=context,
        server_hostname="127.0.0.1" if context else None)


def _served_protocol():
    """uvicorn's protocol object for the one connection it is serving."""
    (server,) = list(portmux._servers)
    (protocol,) = list(server.server_state.connections)
    return protocol


@_BOTH
def test_bytes_handed_to_a_connection_uvicorn_closed_are_ignored(
        use_tls, tmp_path, monkeypatch):
    listeners = _front_listeners(monkeypatch)

    async def go():
        task, port = await _serve(use_tls, tmp_path, listeners)
        reader, writer = await _client(use_tls, tmp_path, port)
        writer.write(_GET)
        async with asyncio.timeout(5):
            await reader.readuntil(b"ok")
        protocol = _served_protocol()
        protocol.shutdown()
        # What the Windows event loop does with bytes it had already read.
        protocol.data_received(_GET)
        writer.close()
        await _stop(task)

    asyncio.run(go())


@pytest.mark.skipif(sys.platform != "win32",
                    reason="only the Windows event loop delivers after close()")
def test_a_request_read_as_the_stop_closes_its_connection_reports_nothing(
        tmp_path, monkeypatch):
    from uvicorn.protocols.http.h11_impl import H11Protocol

    listeners = _front_listeners(monkeypatch)
    upstream: list = []
    raced: list = []
    calls: list = []
    real_open = portmux._open_upstream
    real_shutdown = H11Protocol.shutdown

    async def open_upstream(internal_port):
        opened = await real_open(internal_port)
        upstream.append(opened[1])
        return opened

    def racing_shutdown(self):
        """Completes a read of one more request, then closes: the loop has the
        bytes and has not yet handed them over."""
        upstream[-1].write(_GET)
        deadline = time.monotonic() + 5
        while not self.transport._read_fut.done() and time.monotonic() < deadline:
            self.loop._proactor.select(0.05)
        raced.append(self.transport._read_fut.done())
        real_shutdown(self)

    async def app(scope, receive, send):
        if scope["type"] == "http":
            calls.append(scope["path"])
        await _app(scope, receive, send)

    monkeypatch.setattr(portmux, "_open_upstream", open_upstream)
    monkeypatch.setattr(H11Protocol, "shutdown", racing_shutdown)

    async def go():
        reported: list = []
        asyncio.get_running_loop().set_exception_handler(
            lambda _loop, context: reported.append(context.get("exception")))
        task, port = await _serve(False, tmp_path, listeners, app)
        reader, writer = await _client(False, tmp_path, port)
        writer.write(_GET)
        async with asyncio.timeout(5):
            await reader.readuntil(b"ok")
        await _stop(task)
        for _ in range(5):
            await asyncio.sleep(0.01)
        writer.close()
        assert raced == [True]
        assert reported == []
        assert calls == ["/"]

    asyncio.run(go())


@_BOTH
def test_an_upload_running_when_the_stop_begins_is_still_answered(
        use_tls, tmp_path, monkeypatch):
    listeners = _front_listeners(monkeypatch)

    async def go():
        running = asyncio.Event()

        async def count(scope, receive, send):
            if scope["type"] == "lifespan":
                return await _app(scope, receive, send)
            size, more = 0, True
            running.set()
            while more:
                message = await receive()
                size += len(message.get("body", b""))
                more = message.get("more_body", False)
            await send({"type": "http.response.start", "status": 200, "headers": []})
            await send({"type": "http.response.body", "body": b"got %d" % size})

        task, port = await _serve(use_tls, tmp_path, listeners, count)
        reader, writer = await _client(use_tls, tmp_path, port)
        writer.write(b"POST / HTTP/1.1\r\nHost: x\r\nContent-Length: 10\r\n\r\n12345")
        async with asyncio.timeout(5):
            await running.wait()
        for server in list(portmux._servers):
            server.should_exit = True
        await asyncio.sleep(0.4)
        writer.write(b"67890")
        async with asyncio.timeout(5):
            assert b"got 10" in await reader.read(-1)
        writer.close()
        done, _ = await asyncio.wait({task}, timeout=10)
        assert done

    asyncio.run(go())


@_BOTH
def test_a_websocket_upgrade_still_hands_the_connection_over(
        use_tls, tmp_path, monkeypatch):
    from uvicorn.protocols.websockets import auto

    class Echo(asyncio.Protocol):
        def __init__(self, **kwargs):
            self.upgraded = False

        def connection_made(self, transport):
            self.transport = transport

        def data_received(self, data):
            if not self.upgraded:
                self.upgraded = True
                self.transport.write(b"HTTP/1.1 101 Switching Protocols\r\n\r\n")
            else:
                self.transport.write(b"echo:" + data)

        def shutdown(self):
            self.transport.close()

        def connection_lost(self, exc):
            pass

    monkeypatch.setattr(auto, "AutoWebSocketsProtocol", Echo)
    listeners = _front_listeners(monkeypatch)

    async def go():
        task, port = await _serve(use_tls, tmp_path, listeners)
        reader, writer = await _client(use_tls, tmp_path, port)
        writer.write(b"GET / HTTP/1.1\r\nHost: x\r\nConnection: Upgrade\r\n"
                     b"Upgrade: websocket\r\n\r\n")
        async with asyncio.timeout(5):
            await reader.readuntil(b"101 Switching Protocols\r\n\r\n")
            writer.write(b"ping")
            assert await reader.readexactly(9) == b"echo:ping"
        writer.close()
        await _stop(task)

    asyncio.run(go())
