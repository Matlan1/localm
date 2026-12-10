# SPDX-License-Identifier: AGPL-3.0-or-later
"""Waits with no time limit on the main thread run in short slices, so Ctrl+C
(which Windows delivers only between such waits) ends them: dispatch_parallel's
wait for a child, and the coder's HTTP calls and stream reads."""

from __future__ import annotations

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
