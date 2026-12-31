# SPDX-License-Identifier: AGPL-3.0-or-later
"""Going back in a conversation of a model with a sliding attention window.

The native library is replaced by a cache with the rules of llama.cpp before
b13791: positions outside the window are missing from a copied state, and
another sequence can take their cells. A decode that would read a missing
position fails here, so a reply computed from an incomplete cache cannot pass.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from localm.inference.backends.llamacpp._api import BLOCK_WINDOW_ARCHITECTURES
from localm.inference.backends.llamacpp._slots import LlamaSlotOps
from localm.inference.backends.llamacpp.llama import LlamaCpp
from tests._bare_llama import make_bare_llama

_MEM = 333
_WINDOW = 10


class WindowCache:
    """One sequence holding the window's positions ``low`` to ``high - 1``. With *blocks*
    the window is the block of ``window`` positions the current one lies in (Llama 4)."""

    def __init__(self, low: int, high: int, window: int = _WINDOW, blocks: bool = False) -> None:
        self.low, self.high, self.window, self.blocks = low, high, window, blocks
        self.decoded = 0

    def api(self) -> MagicMock:
        api = MagicMock()
        api.llama_get_memory.return_value = _MEM
        api.has_window_api.return_value = True
        api.llama_model_n_swa.return_value = self.window
        api.BLOCK_WINDOW_ARCHITECTURES = BLOCK_WINDOW_ARCHITECTURES
        meta = {"general.architecture": "llama4" if self.blocks else "gemma3"}
        api.llama_model_meta_val_str.side_effect = lambda model, key: meta.get(key)
        api.llama_memory_seq_pos_min.side_effect = (
            lambda mem, seq: self.low if self.high else -1)
        api.llama_memory_seq_rm.side_effect = self.seq_rm
        api.llama_memory_clear.side_effect = lambda mem, data=True: self.clear()
        api.llama_decode.side_effect = self.decode
        return api

    def seq_rm(self, mem, seq, p0, p1) -> bool:
        assert p1 == -1
        self.high = min(self.high, max(0, p0))
        return True

    def clear(self) -> None:
        self.low = self.high = 0

    def decode(self, ctx, batch) -> int:
        tokens, pos = batch
        assert pos == self.high, "a position was skipped or read twice"
        if self.window:
            first = pos // self.window * self.window if self.blocks else max(0, pos - self.window + 1)
            assert self.low <= first, "a position in the window is missing"
        self.high = pos + len(tokens)
        self.decoded += len(tokens)
        return 0


def _llm(recurrent: bool = False) -> LlamaCpp:
    llm = make_bare_llama(_model_ptr=111, _ctx_ptr=222)
    llm._mtp_ctx_ptr = None
    llm._kv_supported = True
    llm._model_has_recurrent_layers = lambda: recurrent
    llm._create_batch = lambda chunk, pos, logits_at_last_only=True: (list(chunk), pos)
    return llm


def _next_prompt(cache: WindowCache, keep: int, recurrent: bool = False) -> LlamaCpp:
    """Read a prompt that shares the first *keep* tokens with the cached one."""
    llm = _llm(recurrent)
    llm._cached_tokens = list(range(cache.high))
    prompt = list(range(keep)) + [900, 901, 902]
    with patch("localm.inference.backends.llamacpp.llama.api", cache.api()):
        llm._prefill_with_reuse(prompt)
    assert cache.high == len(prompt) and llm._cached_tokens == prompt
    return llm


@pytest.mark.parametrize("keep", [5, 30, 98])
def test_a_prompt_going_back_past_what_the_window_holds_is_read_again(keep):
    cache = WindowCache(low=90, high=100)
    llm = _next_prompt(cache, keep)
    assert llm.prompt_reused == 0
    assert cache.decoded == keep + 3


def test_a_prompt_going_on_from_the_end_keeps_the_cache():
    cache = WindowCache(low=90, high=100)
    llm = _next_prompt(cache, 100)
    assert llm.prompt_reused == 100
    assert cache.decoded == 3


@pytest.mark.parametrize("low, keep", [(0, 5), (0, 99), (90, 99), (41, 50)])
def test_the_cache_is_kept_while_the_window_is_whole(low, keep):
    cache = WindowCache(low=low, high=100)
    llm = _next_prompt(cache, keep)
    assert llm.prompt_reused == keep
    assert cache.decoded == 3


def test_one_missing_position_in_the_window_is_enough():
    llm = _next_prompt(WindowCache(low=42, high=100), 50)
    assert llm.prompt_reused == 0


@pytest.mark.parametrize("keep", [90, 91, 99])
def test_a_window_of_blocks_needs_only_the_block_of_the_position(keep):
    cache = WindowCache(low=90, high=100, blocks=True)
    llm = _next_prompt(cache, keep)
    assert llm.prompt_reused == keep
    assert cache.decoded == 3


@pytest.mark.parametrize("low, keep", [(90, 89), (90, 30), (91, 95)])
def test_a_window_of_blocks_with_a_missing_position_is_read_again(low, keep):
    cache = WindowCache(low=low, high=100, blocks=True)
    llm = _next_prompt(cache, keep)
    assert llm.prompt_reused == 0
    assert cache.decoded == keep + 3


def test_a_model_without_a_window_keeps_its_cache():
    llm = _next_prompt(WindowCache(low=0, high=100, window=0), 30)
    assert llm.prompt_reused == 30


def test_a_recurrent_state_is_not_asked_for_its_first_position():
    llm = _llm(recurrent=True)
    with patch("localm.inference.backends.llamacpp.llama.api",
               WindowCache(low=99, high=100).api()):
        assert llm._window_reaches(_MEM, 0, 30) is True


def test_a_runtime_that_cannot_say_keeps_the_cache():
    llm = _llm()
    api = WindowCache(low=90, high=100).api()
    api.has_window_api.return_value = False
    with patch("localm.inference.backends.llamacpp.llama.api", api):
        assert llm._window_reaches(_MEM, 0, 30) is True
    api.has_window_api.return_value = True
    api.llama_memory_seq_pos_min.side_effect = OSError("no answer")
    with patch("localm.inference.backends.llamacpp.llama.api", api):
        assert llm._window_reaches(_MEM, 0, 30) is True


def test_conversations_side_by_side_ask_before_they_go_back():
    llm = _llm()
    ops = LlamaSlotOps(llm)
    cache = WindowCache(low=90, high=100)
    api = cache.api()
    with patch("localm.inference.backends.llamacpp.llama.api", api), \
            patch("localm.inference.backends.llamacpp._api.llama_get_memory", return_value=_MEM), \
            patch("localm.inference.backends.llamacpp._api.llama_memory_seq_rm",
                  side_effect=cache.seq_rm):
        assert ops.seq_rm(1, 30, -1) is False
        assert cache.high == 100
        api.llama_memory_seq_pos_min.assert_called_once_with(_MEM, 1)
        assert ops.seq_rm(1, 99, -1) is True
        assert cache.high == 99
        assert ops.seq_rm(1, 0, -1) is True
        assert cache.high == 0
