# SPDX-License-Identifier: AGPL-3.0-or-later
"""Waits with no time limit on the main thread run in short slices, so Ctrl+C
(which Windows delivers only between such waits) ends them: dispatch_parallel's
wait for a child, and the coder's HTTP calls and stream reads."""

from __future__ import annotations

import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeout

import pytest

from localm.plugins.coder.backends import http as http_mod
from localm.plugins.coder.tools import parallel


def test_the_dispatch_wait_returns_when_the_child_ends():
    with ThreadPoolExecutor(1) as pool:
        fut = pool.submit(time.sleep, 0.3)
        parallel._wait_in_slices(fut, None)
        assert fut.done()


def test_the_dispatch_wait_keeps_its_deadline(monkeypatch):
    monkeypatch.setattr(parallel, "_WAIT_SLICE_S", 0.05)
    release = threading.Event()
    with ThreadPoolExecutor(1) as pool:
        fut = pool.submit(release.wait, 10)
        started = time.monotonic()
        with pytest.raises(FuturesTimeout):
            parallel._wait_in_slices(fut, time.monotonic() + 0.3)
        assert 0.25 <= time.monotonic() - started < 2
        release.set()


def test_the_dispatch_wait_passes_on_the_child_error():
    def boom():
        raise ValueError("child failed")

    with ThreadPoolExecutor(1) as pool:
        with pytest.raises(ValueError, match="child failed"):
            parallel._wait_in_slices(pool.submit(boom), None)


def test_the_dispatch_wait_never_blocks_longer_than_a_slice(monkeypatch):
    waits: list = []

    class _Fut:
        def __init__(self):
            self.n = 0

        def result(self, timeout=None):
            waits.append(timeout)
            self.n += 1
            if self.n < 4:
                raise FuturesTimeout()

    parallel._wait_in_slices(_Fut(), None)
    assert waits == [parallel._WAIT_SLICE_S] * 4


def test_an_http_call_on_the_main_thread_runs_on_another_thread():
    ran_on: list = []
    assert http_mod._interruptible_call(
        lambda: ran_on.append(threading.current_thread()) or 7) == 7
    assert ran_on and ran_on[0] is not threading.main_thread()


def test_an_http_call_passes_on_its_error():
    def boom():
        raise ConnectionError("gone")

    with pytest.raises(ConnectionError, match="gone"):
        http_mod._interruptible_call(boom)


def test_an_http_call_off_the_main_thread_runs_inline():
    ran_on: list = []

    def call():
        ran_on.append(threading.current_thread())

    thread = threading.Thread(target=lambda: http_mod._interruptible_call(call))
    thread.start()
    thread.join(5)
    assert ran_on == [thread]


class _Resp:
    def __init__(self, lines):
        self._lines = lines
        self.closed = False

    def iter_lines(self):
        return iter(self._lines)

    def close(self):
        self.closed = True


def test_stream_lines_on_the_main_thread_are_read_on_another_thread():
    readers: list = []

    def lines():
        readers.append(threading.current_thread())
        yield b"data: a"
        yield b"data: b"

    resp = _Resp(None)
    resp.iter_lines = lines
    assert list(http_mod._guarded_lines(resp, "http://127.0.0.1:1/")) == [b"data: a", b"data: b"]
    assert readers and readers[0] is not threading.main_thread()
    assert not resp.closed


def test_a_stream_left_early_is_closed():
    resp = _Resp([b"data: a", b"data: b", b"data: c"])
    lines = http_mod._guarded_lines(resp, "http://127.0.0.1:1/")
    assert next(lines) == b"data: a"
    lines.close()
    assert resp.closed


def test_a_stream_that_breaks_still_maps_to_a_lost_server_error():
    import requests

    def broken():
        yield b"data: a"
        raise requests.exceptions.ChunkedEncodingError("connection broken")

    resp = _Resp(None)
    resp.iter_lines = broken
    lines = http_mod._guarded_lines(resp, "http://127.0.0.1:1/")
    assert next(lines) == b"data: a"
    with pytest.raises(http_mod.CoderServerLostError, match="stopped answering"):
        next(lines)


def test_ctrl_c_during_a_loopback_call_tells_the_server_the_client_left():
    import _thread
    import signal
    import socket

    import requests

    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    listener.listen(1)
    port = listener.getsockname()[1]
    left = threading.Event()

    def serve() -> None:
        conn, _ = listener.accept()
        conn.settimeout(30)
        try:
            while conn.recv(4096):
                pass
            left.set()
        except TimeoutError:
            pass
        except OSError:
            left.set()
        finally:
            conn.close()
            listener.close()

    threading.Thread(target=serve, daemon=True).start()
    previous = signal.signal(signal.SIGINT, signal.default_int_handler)
    timer = threading.Timer(0.5, _thread.interrupt_main)
    try:
        timer.start()
        with pytest.raises(KeyboardInterrupt):
            http_mod._interruptible_call(lambda: requests.post(
                f"http://127.0.0.1:{port}/v1/chat/completions", json={"x": 1},
                timeout=(5, None)))
    finally:
        timer.cancel()
        signal.signal(signal.SIGINT, previous)
    assert left.wait(10), "the server never saw the client leave"


_CHUNK = b'data: {"choices": [{"index": 0, "delta": {"content": "Hello, "}}]}\n\n'


@pytest.fixture(params=["http", "https"])
def silent_server(request, tmp_path_factory):
    """A server that sends the first part of a streamed reply and then nothing: its address, an
    event for that moment and one for the client that left."""
    import socket
    import ssl

    from localm import tls
    secure = None
    if request.param == "https":
        secure = ssl.create_default_context(ssl.Purpose.CLIENT_AUTH)
        secure.load_cert_chain(*map(str, tls.ensure_cert(tmp_path_factory.mktemp("tls"), ["localhost"], ["127.0.0.1"])))
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    listener.listen(5)
    silent, left, over = threading.Event(), threading.Event(), threading.Event()

    def serve() -> None:
        while True:
            try:
                conn, _ = listener.accept()
            except OSError:
                return
            threading.Thread(target=answer, args=(conn,), daemon=True).start()

    def answer(conn) -> None:
        with secure.wrap_socket(conn, server_side=True) if secure else conn as conn:
            head = conn.recv(65536)
            if not head.startswith(b"POST") or b"chat/completions" not in head.split(b"\r\n")[0]:
                conn.sendall(b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
                return
            conn.sendall(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\n\r\n"
                         + b"%x\r\n%s\r\n" % (len(_CHUNK), _CHUNK))
            silent.set()
            conn.settimeout(20)       # so that a client that waits for the server goes on, too late
            try:
                while conn.recv(65536):
                    pass
            except TimeoutError:
                return
            except OSError:
                pass
            left.set()
            over.wait(20)             # a server that hangs does not hang up either

    threading.Thread(target=serve, daemon=True).start()
    yield f"{request.param}://127.0.0.1:{listener.getsockname()[1]}/v1", silent, left
    over.set()
    listener.close()


def test_ctrl_c_ends_a_reply_of_a_server_that_fell_silent(silent_server):
    import _thread
    import signal

    url, silent, left = silent_server
    backend = http_mod.HTTPBackend(url, "m")
    backend._verify = False
    previous = signal.signal(signal.SIGINT, signal.default_int_handler)
    pieces: list = []

    def interrupt() -> None:
        silent.wait(30)
        time.sleep(0.5)
        _thread.interrupt_main()

    threading.Thread(target=interrupt, daemon=True).start()
    began = time.monotonic()
    try:
        with pytest.raises(KeyboardInterrupt):
            for piece in backend.chat_stream([{"role": "user", "content": "hi"}]):
                pieces.append(piece)
    finally:
        signal.signal(signal.SIGINT, previous)
    assert pieces == ["Hello, "] and time.monotonic() - began < 15
    assert left.wait(10), "the server never saw the client leave"


def test_a_reply_read_to_its_end_is_closed_at_once():
    class Reply:
        _content_consumed = True
        closed_on = None

        def close(self):
            self.closed_on = threading.current_thread()

    reply = Reply()
    http_mod._cut_when_closed(reply, [])
    reply.close()
    assert reply.closed_on is threading.current_thread()
    assert "close" not in vars(reply)


_CHILD = """
import sys, time
from pathlib import Path
from localm.audit import SessionMode
from localm.plugins.coder.agent import Agent
from localm.plugins.coder.backends.http import HTTPBackend
agent = Agent(cwd=Path(sys.argv[2]), backend=HTTPBackend(sys.argv[1], "m"), mode=SessionMode.PRIVACY, auto_approve=True)
agent.backend._verify = False
print("READY", flush=True)
try:
    agent.chat("Say hello.")
    print("ENDED returned", flush=True)
except KeyboardInterrupt:
    print("ENDED interrupted", flush=True)
"""


@pytest.mark.skipif(sys.platform == "win32", reason="needs a pseudo terminal of a Unix system")
def test_the_key_ctrl_c_ends_it_in_a_real_terminal(silent_server, tmp_path):
    import os
    import pty
    import select

    url, silent, left = silent_server
    pid, terminal = pty.fork()
    if pid == 0:
        os.execve(sys.executable, [sys.executable, "-c", _CHILD, url, str(tmp_path)], {**os.environ, "TERM": "dumb"})
    seen, typed, end = b"", False, time.monotonic() + 90
    try:
        while b"ENDED" not in seen and time.monotonic() < end:
            if silent.is_set() and not typed:
                typed = True
                time.sleep(0.5)
                os.write(terminal, b"\x03")
            if select.select([terminal], [], [], 0.2)[0]:
                try:
                    seen += os.read(terminal, 65536)
                except OSError:
                    break
        assert b"ENDED interrupted" in seen, seen.decode("utf-8", "replace")
        assert left.wait(10)
    finally:
        try:
            os.kill(pid, 9)
        except ProcessLookupError:
            pass
        os.waitpid(pid, 0)
        os.close(terminal)
