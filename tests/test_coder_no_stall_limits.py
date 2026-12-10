# SPDX-License-Identifier: AGPL-3.0-or-later
"""A slow model never ends a coder request: inside ``no_stall_limits`` the GGUF
and HF backends wait for a reply's first token and each later token with no
limit, and only the worker's exit ends the wait. Other requests keep the
configured limits, where 0 means no limit."""

from __future__ import annotations

import logging
import math
import threading

import pytest

from localm.inference.backends import base
from localm.inference.backends.base import (
    WorkerDiedError, carry_stall_limits, no_stall_limits, stall_limits_apply)
from localm.inference.backends.gguf import GgufBackend
from localm.inference.backends.hf import HFBackend
from localm.inference.backends.llamacpp import _runner as runner_mod
from tests.test_runner_stream_timeouts import _make_runner


def _config(monkeypatch, **values):
    monkeypatch.setattr("localm.config.load_config", lambda *a, **k: dict(values))


def test_a_coder_request_has_no_stall_limits(monkeypatch):
    _config(monkeypatch, gguf_first_token_timeout_s=30, gguf_token_timeout_s=5,
            hf_first_token_timeout_s=30)
    with no_stall_limits():
        assert GgufBackend._first_token_timeout_seconds() == math.inf
        assert GgufBackend._token_timeout_seconds() == math.inf
        assert HFBackend._first_token_timeout_seconds() == math.inf
        assert HFBackend._token_timeout_seconds() == math.inf
    assert GgufBackend._first_token_timeout_seconds() == 30
    assert GgufBackend._token_timeout_seconds() == 5
    assert HFBackend._first_token_timeout_seconds() == 30


def test_zero_means_no_limit_and_unset_means_the_default(monkeypatch):
    _config(monkeypatch, gguf_first_token_timeout_s=0, gguf_token_timeout_s=0)
    assert GgufBackend._first_token_timeout_seconds() == math.inf
    assert GgufBackend._token_timeout_seconds() == math.inf
    _config(monkeypatch)
    assert GgufBackend._first_token_timeout_seconds() == runner_mod.FIRST_TOKEN_TIMEOUT_DEFAULT
    assert GgufBackend._token_timeout_seconds() == runner_mod._STREAM_CHUNK_TIMEOUT


@pytest.mark.parametrize("bad", ["soon", -5, True])
def test_a_bad_value_warns_and_uses_the_default(monkeypatch, caplog, bad):
    _config(monkeypatch, gguf_token_timeout_s=bad)
    with caplog.at_level(logging.WARNING):
        assert GgufBackend._token_timeout_seconds() == runner_mod._STREAM_CHUNK_TIMEOUT
    assert any("gguf_token_timeout_s" in r.getMessage() for r in caplog.records)


def test_the_flag_follows_work_into_another_thread():
    seen: list = []

    def work():
        seen.append(stall_limits_apply())

    with no_stall_limits():
        carried = carry_stall_limits(work)
    thread = threading.Thread(target=carried)
    thread.start()
    thread.join(5)
    assert seen == [False]
    assert carry_stall_limits(work) is work


def _silent_child(r, stop, silence):
    """A worker that is silent for *silence* seconds before its first token and
    again before its second."""
    r._req_q.get(timeout=5)
    if stop.wait(silence):
        return
    r._resp_q.put(("chunk", "a"))
    if stop.wait(silence):
        return
    r._resp_q.put(("chunk", "b"))
    r._resp_q.put(("done", {"finish_reason": "stop"}))


def test_a_request_with_no_limits_outlives_a_worker_silent_past_both(monkeypatch):
    monkeypatch.setattr(runner_mod, "_STREAM_CHUNK_TIMEOUT", 0.3)
    monkeypatch.setattr(runner_mod, "FIRST_TOKEN_TIMEOUT_DEFAULT", 0.3)
    r = _make_runner()
    stop = threading.Event()
    child = threading.Thread(target=_silent_child, args=(r, stop, 1.2), daemon=True)
    child.start()
    try:
        out = list(r.chat_stream(first_chunk_timeout=math.inf, chunk_timeout=math.inf,
                                 messages=[]))
    finally:
        stop.set()
        child.join(5)
    assert out == ["a", "b"]
    assert not r._proc.terminated


def test_the_same_silence_ends_a_request_that_has_the_limits(monkeypatch):
    monkeypatch.setattr(runner_mod, "_STREAM_CHUNK_TIMEOUT", 0.3)
    r = _make_runner()
    stop = threading.Event()
    child = threading.Thread(target=_silent_child, args=(r, stop, 1.2), daemon=True)
    child.start()
    try:
        with pytest.raises(RuntimeError, match="stalled"):
            list(r.chat_stream(first_chunk_timeout=0.3, messages=[]))
    finally:
        stop.set()
        child.join(5)


def test_a_worker_exit_still_ends_a_request_with_no_limits():
    r = _make_runner()

    def die():
        r._req_q.get(timeout=5)
        r._proc.terminated = True

    child = threading.Thread(target=die, daemon=True)
    child.start()
    with pytest.raises(WorkerDiedError) as raised:
        list(r.chat_stream(first_chunk_timeout=math.inf, chunk_timeout=math.inf,
                           messages=[]))
    child.join(5)
    assert "exited" in str(raised.value) or "fault" in str(raised.value)


def test_the_coder_backend_reads_the_engine_with_no_stall_limits():
    from unittest.mock import patch

    from localm.plugins.coder.backends.shared_engine import SharedEngineBackend
    seen: list = []

    class _Engine:
        model_id = "m"
        loaded = True

        def chat_stream(self, messages, **kwargs):
            seen.append(stall_limits_apply())
            yield "x"
            seen.append(stall_limits_apply())

    backend = SharedEngineBackend.__new__(SharedEngineBackend)
    backend._engine = _Engine()
    backend._cancel_reason = None
    backend._lock = threading.Lock()
    backend._local = threading.local()
    backend._still_resident = lambda: True
    backend._gen = lambda kwargs: {}
    backend._record_usage = lambda messages, text: None
    with patch("localm.plugins.coder.backends.shared_engine.try_pin_engine",
               return_value=True), \
            patch("localm.plugins.coder.backends.shared_engine.unpin_engine"):
        assert "".join(backend.chat_stream([{"role": "user", "content": "q"}])) == "x"
    assert seen == [False, False]
    assert base.stall_limits_apply() is True


@pytest.mark.parametrize("headers, owner, expected", [
    ({"X-Client-Id": "coder"}, True, False),
    ({"X-Client-Id": "coder"}, False, True),
    ({"X-Client-Id": "chat"}, True, True),
    ({}, True, True),
])
def test_only_an_owner_coder_request_drops_the_limits(monkeypatch, headers, owner, expected):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    import localm.inference.http_server as hs
    from localm.inference.app_assembly.transport import CoderRequestMiddleware

    monkeypatch.setattr(hs, "_owner_caller_headers",
                        lambda request: (request.headers.get("X-Client-Id"), None)
                        if owner else (None, None))
    app = FastAPI()

    @app.get("/probe")
    def probe():
        return {"limits": stall_limits_apply()}

    app.add_middleware(CoderRequestMiddleware)
    reply = TestClient(app).get("/probe", headers=headers)
    assert reply.json() == {"limits": expected}


@pytest.mark.parametrize("url,limited,expect", [
    ("http://127.0.0.1:9/v1", True, (None, 300)),
    ("http://127.0.0.1:9/v1", False, ("coder", (300, None))),
    ("http://192.0.2.10:9/v1", False, ("coder", 300)),
])
def test_a_peer_engine_call_with_no_stall_limits_is_a_coder_call(monkeypatch, url,
                                                                 limited, expect):
    import contextlib

    import requests

    from localm.inference.http_engine import HttpEngine

    class _Sent(Exception):
        pass

    sent: list = []

    def post(_url, **kw):
        sent.append((kw["headers"].get("X-Client-Id"), kw["timeout"]))
        raise _Sent()

    monkeypatch.setattr(requests, "post", post)
    engine = HttpEngine(url, token="t", model="m")
    with contextlib.nullcontext() if limited else no_stall_limits():
        with pytest.raises(_Sent):
            next(iter(engine.chat_stream([{"role": "user", "content": "hi"}])))
    assert sent == [expect]
