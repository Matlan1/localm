# SPDX-License-Identifier: AGPL-3.0-or-later
"""A slots context whose KV cache is meant for VRAM but landed in system memory
(this process's shared GPU memory grew by more than _KV_SPILL_BYTES over the
rebuild) is created again at the same size, up to _KV_SPILL_RETRIES more times.
A context with its KV cache in system RAM by choice, or a platform without the
reading, is created once."""

import logging
from unittest.mock import patch

import pytest

from localm.inference.backends.llamacpp import llama as llama_mod
from tests._bare_llama import make_bare_llama
from tests.test_kv_cache_type_setting import API, _recording_api

MIB = 1024 ** 2
SPILL = 2304 * MIB


def _rebuild(readings, offload_kqv=True):
    llm = make_bare_llama(_model_ptr=111, _ctx_ptr=None, n_parallel=2)
    api, seen = _recording_api()
    shared = iter(readings)
    with patch(API, api), \
            patch.object(llama_mod, "_shared_gpu_bytes", side_effect=lambda: next(shared)):
        llm._recreate_slots_context(24576, offload_kqv)
    return llm, len(seen), api


def test_a_kv_cache_placed_in_system_memory_is_created_again():
    llm, created, api = _rebuild([300 * MIB, 300 * MIB + SPILL, 320 * MIB])
    assert created == 2
    assert api.llama_free.call_count == 1
    assert llm._ctx_capacity == 24576 and llm._offload_kqv is True


def test_a_kv_cache_in_vram_is_created_once():
    _llm, created, _api = _rebuild([300 * MIB, 300 * MIB + 220 * MIB])
    assert created == 1


def test_the_rebuilds_stop_after_the_retries_and_warn(caplog):
    readings = [300 * MIB] + [300 * MIB + SPILL] * (1 + llama_mod.LlamaCpp._KV_SPILL_RETRIES)
    with caplog.at_level(logging.WARNING, logger="localm"):
        llm, created, _api = _rebuild(readings)
    assert created == 1 + llama_mod.LlamaCpp._KV_SPILL_RETRIES
    assert any("still in system memory" in r.getMessage() for r in caplog.records)
    assert llm._ctx_capacity == 24576


@pytest.mark.parametrize("offload_kqv,readings", [(False, []), (True, [None])])
def test_no_reading_or_a_kv_cache_in_ram_by_choice_is_created_once(offload_kqv, readings):
    _llm, created, _api = _rebuild(readings, offload_kqv)
    assert created == 1


def test_the_threshold_sits_between_a_compute_buffer_step_and_a_spilled_kv_cache():
    assert 220 * MIB < llama_mod.LlamaCpp._KV_SPILL_BYTES < 2200 * MIB
