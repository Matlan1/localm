# SPDX-License-Identifier: AGPL-3.0-or-later
"""A slots context with its KV cache meant for VRAM, after whose creation this
process's shared GPU memory grew by more than _KV_SPILL_BYTES, is logged at
WARNING once and kept. A context with its KV cache in system RAM by choice, or
a platform without the reading, is not checked."""

import logging
from unittest.mock import patch

import pytest

from localm.gpu_usage import PagedVram
from localm.inference.backends.llamacpp import llama as llama_mod
from tests._bare_llama import make_bare_llama
from tests._thread_sleep import own_thread_only
from tests.test_kv_cache_type_setting import API, _recording_api

MIB = 1024 ** 2


def _paged(value, why=""):
    return None if value is None and not why else PagedVram(value, 0, 0, 0, why)


def _rebuild(readings, offload_kqv=True, llm=None):
    llm = llm or make_bare_llama(_model_ptr=111, _ctx_ptr=None, n_parallel=2)
    api, seen = _recording_api()
    shared = iter(r if r is None or isinstance(r, PagedVram) else _paged(r) for r in readings)
    with patch(API, api), \
            patch.object(llama_mod, "_paged_gpu_bytes", side_effect=lambda: next(shared)):
        llm._recreate_slots_context(24576, offload_kqv)
    return llm, len(seen)


def test_memory_pushed_to_system_ram_makes_the_context_again_with_its_kv_in_ram(caplog):
    with caplog.at_level(logging.INFO, logger="localm"):
        llm, created = _rebuild([300 * MIB, 300 * MIB + 1600 * MIB])
    assert created == 2
    assert llm._ctx_capacity == 24576 and llm._offload_kqv is False
    assert llm.memory_pushed_out == 0
    said = [r for r in caplog.records if "made again with its KV cache in system RAM"
            in r.getMessage()]
    assert len(said) == 1 and "moved 1600 MiB" in said[0].getMessage()
    assert not [r for r in caplog.records
                if r.levelno >= logging.WARNING and "moved" in r.getMessage()]


def test_a_push_out_ram_cannot_hold_keeps_the_kv_in_vram_and_warns(caplog):
    llm = make_bare_llama(_model_ptr=111, _ctx_ptr=None, n_parallel=2)
    llm._ram_check = lambda target, kqv, carried, current, current_kqv: (
        "fits" if kqv else "no")
    with caplog.at_level(logging.INFO, logger="localm"):
        llm, created = _rebuild([300 * MIB, 300 * MIB + 1600 * MIB], llm=llm)
    assert created == 1
    assert llm._offload_kqv is True and llm.memory_pushed_out == 1600 * MIB
    warned = [r for r in caplog.records if "moved 1600 MiB" in r.getMessage()
              and r.levelno == logging.WARNING]
    assert len(warned) == 1


def test_a_context_within_vram_is_not_warned(caplog):
    with caplog.at_level(logging.WARNING, logger="localm"):
        _llm, created = _rebuild([300 * MIB, 300 * MIB + 220 * MIB])
    assert created == 1
    assert not [r for r in caplog.records if "system RAM" in r.getMessage()]


@pytest.mark.parametrize("delta_mib, made_again", [(1600, False), (1800, True)])
def test_bytes_the_guard_let_be_created_outside_are_not_counted_as_moved(
        monkeypatch, delta_mib, made_again):
    def create(create_params, params, ram_holds_kv=None):
        monkeypatch.setattr(llama_mod._alloc_guard, "born_outside", 1200 * MIB)
        return create_params(params), False
    monkeypatch.setattr(llama_mod._alloc_guard, "create_with_ram_retry", create)
    llm, created = _rebuild([300 * MIB, (300 + delta_mib) * MIB])
    assert created == (2 if made_again else 1)
    assert llm._offload_kqv is (not made_again)


@pytest.mark.parametrize("offload_kqv,readings", [(False, []), (True, [None])])
def test_no_reading_or_a_kv_cache_in_ram_by_choice_is_not_checked(offload_kqv, readings):
    _llm, created = _rebuild(readings, offload_kqv)
    assert created == 1


def test_the_threshold_sits_between_a_compute_buffer_step_and_a_spill():
    assert 220 * MIB < llama_mod.LlamaCpp._KV_SPILL_BYTES < 1500 * MIB


@pytest.mark.parametrize("platform, want", [("win32", True), ("linux", False)])
def test_the_reading_is_the_paged_vram_on_windows_only(platform, want):
    import sys
    reading = PagedVram(900 * MIB, 9000 * MIB, 9900 * MIB, 14000 * MIB, "")
    with patch("localm.gpu_usage.process_paged_vram", return_value=reading), \
            patch.object(sys, "platform", platform):
        assert llama_mod._paged_gpu_bytes() == (reading if want else None)


def test_an_unmeasurable_process_never_counts_a_spill_and_says_so_once(caplog):
    why = "the DXGI video memory query failed (OSError)"
    with caplog.at_level(logging.INFO, logger="localm"):
        llm, created = _rebuild([_paged(None, why), _paged(None, why)])
        _rebuild([_paged(None, why), _paged(None, why)], llm=llm)
    assert created == 1
    said = [r for r in caplog.records if "is not checked" in r.getMessage()]
    assert len(said) == 1 and said[0].levelno == logging.INFO
    assert said[0].getMessage().endswith(why)
    assert llm.memory_pushed_out == 0
    assert not [r for r in caplog.records if "to system RAM" in r.getMessage()]


@pytest.mark.parametrize("readings, says", [
    ([_paged(0), _paged(None, "the WDDM GPU Process Memory counters are unavailable")],
     "the reading before it was measured and the one after was not (the WDDM GPU"),
    ([_paged(None, "DXGI shows no adapter on which this process uses video memory"),
      _paged(1600 * MIB)],
     "the reading before it was not measured (DXGI shows no adapter"),
], ids=["measured-then-not", "not-then-measured"])
def test_a_switch_between_measured_and_unmeasured_is_said_and_not_compared(caplog, readings,
                                                                           says):
    with caplog.at_level(logging.INFO, logger="localm"):
        llm, _created = _rebuild(readings)
    said = [r for r in caplog.records if "24576-token context is not checked" in r.getMessage()]
    assert len(said) == 1 and says in said[0].getMessage()
    assert llm.memory_pushed_out == 0


def test_an_unmeasurable_reading_never_falls_back_to_the_shared_counter():
    import sys
    unmeasured = PagedVram(None, 0, 0, 0, "the DXGI video memory query failed (OSError)")
    with patch("localm.gpu_usage.process_paged_vram", return_value=unmeasured), \
            patch("localm.gpu_usage.process_gpu_memory",
                  return_value=(9000 * MIB, 1600 * MIB)) as shared, \
            patch.object(sys, "platform", "win32"):
        assert llama_mod._paged_gpu_bytes() == unmeasured
    shared.assert_not_called()


def _read_in_turn(values):
    left = list(values)

    def read():
        return PagedVram(left.pop(0), 0, 0, 0, "")
    return read


def test_a_reading_taken_while_the_counters_disagree_is_not_taken(monkeypatch):
    import sys
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr("time.sleep", lambda s: None)
    monkeypatch.setattr("localm.gpu_usage.process_paged_vram",
                        _read_in_turn([1285 * MIB, 0, 0, 0]))
    assert llama_mod._paged_gpu_bytes().paged == 0


@pytest.mark.parametrize("pick, want", [(min, 80 * MIB), (max, 2768 * MIB)])
def test_a_reading_that_never_settles_takes_the_side_asked_for(monkeypatch, pick, want):
    import sys
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr("time.sleep", lambda s: None)
    monkeypatch.setattr("localm.gpu_usage.process_paged_vram",
                        _read_in_turn([2768 * MIB, 80 * MIB] * 4))
    assert llama_mod._paged_gpu_bytes(pick).paged == want


def test_a_settled_reading_needs_three_in_a_row(monkeypatch):
    import sys
    slept = []
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr("time.sleep", own_thread_only(lambda s: slept.append(s)))
    monkeypatch.setattr("localm.gpu_usage.process_paged_vram",
                        _read_in_turn([500 * MIB, 500 * MIB, 2000 * MIB, 2010 * MIB, 2020 * MIB]))
    assert llama_mod._paged_gpu_bytes().paged == 2020 * MIB
    assert slept == [llama_mod._SETTLE_GAP_S] * 4
