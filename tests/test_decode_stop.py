# SPDX-License-Identifier: AGPL-3.0-or-later
"""A cancelled reply stops its prompt decode: between prompt chunks, inside a
chunk through llama.cpp's abort callback, and in the slot scheduler once every
reply of a prompt-carrying decode is cancelled. The caller's cancel reaches the
worker through the published stream stop check."""

from __future__ import annotations

import threading
from unittest.mock import patch

import pytest

from localm.inference.backends.base import stream_stop_check, stream_stop_requested
from localm.inference.backends.llamacpp import llama as L
from localm.inference.backends.llamacpp._slots import SlotScheduler
from tests.test_cache_prompt import _api, _llm
from tests.test_slot_scheduler import PROMPTS, _drain, _reference, _Sampler, _SimContext


@pytest.fixture
def schedulers():
    made = []

    def make(ctx, n_slots):
        sched = SlotScheduler(ctx, n_slots, timer=ctx.timer)
        made.append(sched)
        return sched
    yield make
    for sched in made:
        sched.close(timeout=5)


def _abort_api(log: list, abort_in_chunk: int | None = None):
    """A mocked native api whose abort callback is recorded; with
    *abort_in_chunk*, that decode asks the installed callback and returns 2
    when it says stop."""
    api = _api(log)
    api.LLAMA_ABORT_CALLBACK = lambda fn: fn
    installed: list = []
    api.llama_set_abort_callback.side_effect = (
        lambda ctx, cb: installed.append(cb) or True)
    plain = api.llama_decode.side_effect

    def decode(ctx, batch):
        rc = plain(ctx, batch)
        if (abort_in_chunk is not None and len(log) == abort_in_chunk
                and installed and installed[-1] is not None and installed[-1](None)):
            return 2
        return rc
    api.llama_decode.side_effect = decode
    return api, installed


def test_a_prompt_decode_stops_before_its_next_chunk():
    llm = _llm()
    log: list = []
    api, _ = _abort_api(log)
    with patch.object(L, "api", api), llm.stopping_decodes(lambda: bool(log)):
        with pytest.raises(L.PrefillStopped):
            llm._decode_prompt(list(range(10)), 0, 4)
    assert len(log) == 1
    assert llm._cached_tokens == []


def test_a_prompt_decode_is_aborted_inside_a_chunk():
    llm = _llm()
    llm._cached_tokens = [7, 7]
    log: list = []
    api, installed = _abort_api(log, abort_in_chunk=1)
    with patch.object(L, "api", api), llm.stopping_decodes(lambda: bool(log)):
        with pytest.raises(L.PrefillStopped):
            llm._decode_prompt(list(range(10)), 0, 10)
    assert len(log) == 1
    assert installed[0] is not None and installed[-1] is None
    assert llm._cached_tokens == []


def test_a_decode_with_no_stop_check_installs_no_callback():
    llm = _llm()
    log: list = []
    api, installed = _abort_api(log)
    with patch.object(L, "api", api):
        assert llm._decode_prompt(list(range(10)), 0, 4) == 0
    assert installed == []
    assert len(log) == 3


def test_a_failed_decode_that_was_not_stopped_still_returns_its_code():
    llm = _llm()
    log: list = []
    api, _ = _abort_api(log)
    api.llama_decode.side_effect = lambda ctx, batch: 1
    with patch.object(L, "api", api), llm.stopping_decodes(lambda: False):
        assert llm._decode_prompt(list(range(10)), 0, 4) == 1


def test_generate_ends_with_no_tokens_when_its_prefill_is_stopped():
    llm = _llm()
    log: list = []
    api, _ = _abort_api(log)
    with patch.object(L, "api", api), patch.object(L, "_build_sampler", return_value=999), \
            stream_stop_check(lambda: True):
        out = list(llm._generate([1, 2, 3, 4, 5], 2, 0.0, 40, 0.9, 1.0))
    assert out == []
    assert log == []
    assert llm.last_finish_reason == "stop"


def test_a_prompt_decode_of_cancelled_replies_stops_and_ends_them(schedulers):
    ctx = _SimContext()
    sched = schedulers(ctx, 2)
    stream = sched.submit(PROMPTS[1], 40, _Sampler())

    def cancel_inside(entries):
        if len(entries) > 1:
            stream.close()

    ctx.during_decode = cancel_inside
    out, reason = _drain(stream)
    assert (out, reason) == ([], "stop")
    assert len(ctx.calls) == 1
    assert not any(ctx.cells.values())


def test_a_prompt_decode_with_a_live_reply_is_not_stopped(schedulers):
    ctx = _SimContext()
    sched = schedulers(ctx, 2)
    with ctx.lock():
        cancelled = sched.submit(PROMPTS[0], 40, _Sampler())
        live = sched.submit(PROMPTS[1], 40, _Sampler())

    def cancel_inside(entries):
        if len({e[2] for e in entries}) == 2 and len(entries) > 2:
            cancelled.close()

    ctx.during_decode = cancel_inside
    assert _drain(live) == _reference(PROMPTS[1], 40)
    _drain(cancelled)
    assert ctx.stops, "the prompt decode carried no stop check"


def test_token_steps_carry_no_stop_check(schedulers):
    ctx = _SimContext()
    sched = schedulers(ctx, 1)
    assert _drain(sched.submit(PROMPTS[2], 8, _Sampler())) == _reference(PROMPTS[2], 8)
    assert len(ctx.calls) > 1
    assert len(ctx.stops) == 1


def test_a_worker_stream_publishes_its_cancel_as_the_stop_check():
    from localm.inference.backends.llamacpp._runner import _serve_stream
    cancel = threading.Event()
    cancel.set()
    seen: list = []

    from unittest.mock import MagicMock
    worker = MagicMock()

    def chat_stream(**kwargs):
        seen.append(stream_stop_requested())
        return iter(())

    worker.chat_stream.side_effect = chat_stream
    envelopes: list = []
    _serve_stream(worker, {}, envelopes.append, cancel)
    assert seen == [True]
    assert envelopes and envelopes[-1][0] == "done"


def test_a_coder_cancel_reaches_the_engine_stream_while_it_waits():
    from localm.plugins.coder.backends.shared_engine import SharedEngineBackend
    waiting, stopped = threading.Event(), threading.Event()

    class _Engine:
        model_id = "m"
        loaded = True

        def chat_stream(self, messages, **kwargs):
            waiting.set()
            while not stream_stop_requested():
                if stopped.wait(0.01):
                    break
            stopped.set()
            return
            yield  # pragma: no cover

    backend = SharedEngineBackend.__new__(SharedEngineBackend)
    backend._engine = _Engine()
    backend._cancel_reason = None
    got: list = []
    with patch("localm.plugins.coder.backends.shared_engine.try_pin_engine",
               return_value=True), \
            patch("localm.plugins.coder.backends.shared_engine.unpin_engine"):
        backend._lock = threading.Lock()
        backend._local = threading.local()
        backend._still_resident = lambda: True
        backend._gen = lambda kwargs: {}
        backend._record_usage = lambda messages, text: None
        reader = threading.Thread(
            target=lambda: got.extend(backend.chat_stream([{"role": "user", "content": "x"}])),
            daemon=True)
        reader.start()
        assert waiting.wait(5)
        backend.cancel("stop")
        reader.join(5)
    assert not reader.is_alive()
    assert stopped.is_set() and got == []


def test_the_abort_callback_is_installed_and_removed_through_ctypes(monkeypatch):
    import ctypes
    from types import SimpleNamespace

    from localm.inference.backends.llamacpp import _api

    seen: list = []
    proto = ctypes.CFUNCTYPE(None, ctypes.c_void_p, _api.LLAMA_ABORT_CALLBACK,
                             ctypes.c_void_p)
    native = proto(lambda ctx, callback, data: seen.append(bool(callback)))
    monkeypatch.setattr(_api, "load_lib",
                        lambda: SimpleNamespace(llama_set_abort_callback=native))
    callback = _api.LLAMA_ABORT_CALLBACK(lambda data: False)
    assert _api.llama_set_abort_callback(ctypes.c_void_p(1), callback) is True
    assert _api.llama_set_abort_callback(ctypes.c_void_p(1), None) is True
    assert seen == [True, False]
