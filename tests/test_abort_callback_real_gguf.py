# SPDX-License-Identifier: AGPL-3.0-or-later
"""REAL abort callback: llama.cpp's abort callback installed and removed around
prompt decodes of the slot scheduler, the calls that tell what a sliding window
still holds, and a reply whose larger context is refused, on the native runtime
with a small GGUF on the CPU.

@integration: needs the native runtime (localm setup-llama) and the model on
disk or reachable; their absence is a skip, any later failure is real.
"""
from __future__ import annotations

import threading

import pytest

from tests._real_gguf import fetch_gguf, require_native_runtime

pytestmark = [pytest.mark.integration, pytest.mark.real_gguf]

_REPO = "bartowski/SmolLM2-135M-Instruct-GGUF"
_FILE = "SmolLM2-135M-Instruct-Q4_K_M.gguf"

_PROMPT = "Count from 1 to 30, separated by spaces."


@pytest.fixture(scope="module")
def model_path():
    require_native_runtime()
    return fetch_gguf(_REPO, _FILE)


def _logits_row(llm, row):
    import ctypes

    from localm.inference.backends.llamacpp import _api as api
    n_vocab = api.llama_vocab_n_tokens(llm._tokenizer._vocab)
    ptr = api.llama_get_logits_ith(llm._ctx_ptr, row)
    return list(ctypes.cast(ptr, ctypes.POINTER(ctypes.c_float * n_vocab)).contents)


def test_an_aborted_prompt_decode_leaves_the_context_usable(model_path):
    from localm.inference.backends.llamacpp._slots import LlamaSlotOps
    from localm.inference.backends.llamacpp.llama import LlamaCpp
    llm = LlamaCpp(model_path, n_ctx=2048, n_gpu_layers=0, n_parallel=2)
    try:
        ops = LlamaSlotOps(llm)
        tokens = llm._tokenizer.encode(" ".join(str(i) for i in range(400)))
        entries = [(t, i, 0, i == len(tokens) - 1) for i, t in enumerate(tokens)]
        with llm._gen_lock:
            ops.clear_memory()
            assert ops.decode(entries, lambda: False) == 0
            before = _logits_row(llm, len(entries) - 1)
            ops.clear_memory()
            assert ops.decode(entries, lambda: True) != 0
            ops.clear_memory()
            assert ops.decode(entries, lambda: False) == 0
            after = _logits_row(llm, len(entries) - 1)
            ops.clear_memory()
        assert max(abs(a - b) for a, b in zip(before, after, strict=True)) < 1e-3
    finally:
        llm.close()


def test_the_runtime_tells_from_where_on_a_conversation_is_held(model_path):
    from localm.inference.backends.llamacpp import _api as api
    from localm.inference.backends.llamacpp._slots import LlamaSlotOps
    from localm.inference.backends.llamacpp.llama import LlamaCpp
    llm = LlamaCpp(model_path, n_ctx=2048, n_gpu_layers=0, n_parallel=2)
    try:
        ops = LlamaSlotOps(llm)
        tokens = llm._tokenizer.encode(" ".join(str(i) for i in range(40)))
        with llm._gen_lock:
            ops.clear_memory()
            assert ops.decode([(t, i, 1, False) for i, t in enumerate(tokens)]) == 0
            mem = api.llama_get_memory(llm._ctx_ptr)
            assert api.has_window_api() is True
            assert api.llama_model_n_swa(llm._model_ptr) == 0
            assert api.llama_memory_seq_pos_min(mem, 1) == 0
            assert api.llama_memory_seq_pos_min(mem, 0) == -1
            assert ops.seq_rm(1, 4, -1) is True
            ops.clear_memory()
    finally:
        llm.close()


@pytest.fixture(scope="module")
def slots2(model_path):
    from localm.inference.backends.gguf import GgufBackend
    be = GgufBackend(model_path, n_ctx=2048, n_gpu_layers=0, parallel_slots=2)
    be.load()
    yield be
    be.unload()


def _reply(be, stop=None):
    from localm.inference.backends.base import stream_stop_check
    messages = [{"role": "user", "content": _PROMPT}]
    with stream_stop_check(stop or (lambda: False)):
        text = "".join(be.chat_stream(messages, max_tokens=24, temperature=0.0, seed=1))
    return text, be.last_finish_reason


def test_replies_through_the_slot_scheduler_survive_a_stopped_prompt(slots2):
    assert slots2._runner.multiplexed is True
    first, finish = _reply(slots2)
    assert first.strip() and finish == "length"
    assert _reply(slots2) == (first, "length")
    stop = threading.Event()
    threading.Timer(0.01, stop.set).start()
    stopped, _ = _reply(slots2, stop.is_set)
    assert len(stopped) < len(first)
    assert _reply(slots2) == (first, "length")


@pytest.mark.parametrize("n_parallel", [1, 2])
def test_a_reply_refused_a_larger_context_is_made_in_the_live_one(model_path, n_parallel):
    from localm.inference.backends.llamacpp.llama import LlamaCpp
    asked = []

    def ram(n_ctx, offload_kqv, carried, current, current_offload_kqv):
        asked.append(n_ctx)
        return "fits" if n_ctx <= 2048 else "no"
    llm = LlamaCpp(model_path, n_ctx=2048, n_ctx_max=8192, n_gpu_layers=0,
                   n_parallel=n_parallel, ram_check=ram)
    try:
        def reply(limit):
            return "".join(
                c["choices"][0]["delta"].get("content", "")
                for c in llm.create_chat_completion(
                    [{"role": "user", "content": _PROMPT}], max_tokens=limit,
                    temperature=0.0, seed=1, stream=True))
        short = reply(24)
        assert short.strip() and max(asked, default=0) <= 2048
        assert reply(8192).startswith(short)
        assert max(asked) == 8192 and llm._ctx_capacity == 2048
    finally:
        llm.close()
