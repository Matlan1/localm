# SPDX-License-Identifier: AGPL-3.0-or-later
"""A context grow keeps its KV cache in VRAM when the growth it charges (the net
KV growth, or the whole KV when the live one is in system RAM, plus the growth
of the compute buffer) fits the free VRAM read now, and keeps the full window
with the KV cache in system RAM when it does not. The process's Windows video
memory budget is not a limit.

GgufBackend._check_context_fit is the one check every grow path asks (the slot
scheduler's admission, extension and promised extension, the single-reply
context path, the step reservation and the promotion back to VRAM). It judges
the growth only: a recreate that adds nothing to the GPU set is never refused."""

import logging
import threading
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from localm.inference.backends.gguf import GgufBackend
from localm.inference.backends.llamacpp._sizing import grow_fits
from tests._bare_llama import make_bare_llama
from tests.test_context_rightsize import _capacity_api, _generate
from tests.test_slot_scheduler import (
    PROMPTS, _collect, _reference, _Sampler, _SimContext, _take_step)
from localm.inference.backends.llamacpp._slots import SlotScheduler

GB = 1024 ** 3
BUDGET = "localm.gpu_usage.process_vram_budget"


def _backend(tmp_path, n_ctx=4096, per_token=None):
    f = tmp_path / "model.gguf"
    f.write_bytes(b"\\0" * 4096)
    b = GgufBackend(str(f), n_gpu_layers=99, n_ctx=n_ctx)
    b._model_bytes = lambda: 9_000_000_000
    b._llm = SimpleNamespace(_offload_kqv=True)
    if per_token is not None:
        b._kv_bytes_per_token = lambda: per_token
        b._spec_kv_per_token = lambda: 0
    return b


def _with_compute(live, measured):
    """A stand-in llama with its live compute buffer *live* bytes and the sizes
    ``measure_compute_buffer`` returns by cells (None for an absent one)."""
    return SimpleNamespace(_offload_kqv=True, compute_buffer_bytes=lambda: live,
                           measure_compute_buffer=lambda n: measured.get(n))


def _free(monkeypatch, value):
    """Make the gate read *value* bytes (or ``value()``) as the free VRAM."""
    read = value if callable(value) else (lambda: value)
    monkeypatch.setattr(GgufBackend, "_free_vram_bytes", classmethod(lambda cls: read()))


@pytest.fixture(autouse=True)
def _free_vram_is_plenty(monkeypatch):
    from localm.inference.backends.llamacpp._sizing import VramSizingMixin
    monkeypatch.setattr(GgufBackend, "_VRAM_OVERHEAD_BYTES", 15_000_000)
    monkeypatch.setattr("localm.inference.backends.llamacpp._sizing.ENGINE_DECODE_BYTES", 0)
    monkeypatch.setattr(VramSizingMixin, "_torch_rocm_init_broken", False)
    monkeypatch.setattr(GgufBackend, "_split_free_total_bytes",
                        classmethod(lambda cls: (None, None, 0)))
    _free(monkeypatch, 64 * GB)


class TestTheRule:
    def test_a_charge_that_fits_is_in_vram(self):
        assert grow_fits(100, 100) and grow_fits(0, 0) and grow_fits(-5, 0)
        assert not grow_fits(101, 100)


class TestTheGate:
    def test_a_growth_past_the_free_vram_puts_the_kv_cache_in_ram(self, tmp_path, monkeypatch):
        b = _backend(tmp_path, per_token=1000)
        _free(monkeypatch, 4096 * 1000 - 1)
        assert b._check_context_fit(8192, current_ctx=4096) is False

    def test_a_growth_that_fits_the_free_vram_keeps_the_kv_cache_in_vram(self, tmp_path, monkeypatch):
        b = _backend(tmp_path, per_token=1000)
        _free(monkeypatch, 4096 * 1000)
        assert b._check_context_fit(8192, current_ctx=4096) is True

    def test_the_free_vram_read_now_is_used(self, tmp_path, monkeypatch):
        b = _backend(tmp_path, per_token=1000)
        free = [4096 * 1000 - 1]
        _free(monkeypatch, lambda: free[0])
        assert b._check_context_fit(8192, current_ctx=4096) is False
        free[0] = 4096 * 1000
        assert b._check_context_fit(8192, current_ctx=4096) is True

    def test_the_video_memory_budget_is_not_read(self, tmp_path):
        b = _backend(tmp_path, per_token=1000)
        with patch(BUDGET, return_value=(1 * GB, 10 * GB)) as read:
            assert b._check_context_fit(8192, current_ctx=4096) is True
        read.assert_not_called()

    def test_a_shrink_and_a_same_size_recreate_stay_in_vram(self, tmp_path, monkeypatch):
        b = _backend(tmp_path)
        _free(monkeypatch, 0)
        assert b._check_context_fit(4096, current_ctx=8192) is True
        assert b._check_context_fit(8192, current_ctx=8192) is True

    def test_a_cache_in_ram_returns_to_vram_only_when_all_of_it_fits(self, tmp_path, monkeypatch):
        b = _backend(tmp_path, per_token=1000)
        b._llm = SimpleNamespace(_offload_kqv=False)
        whole = 8192 * 1000
        _free(monkeypatch, whole - 1)
        assert b._check_context_fit(8192, 8192, hint=False) is False
        _free(monkeypatch, whole)
        assert b._check_context_fit(8192, 8192, hint=False) is True

    def test_no_free_vram_reading_keeps_the_default(self, tmp_path, monkeypatch):
        b = _backend(tmp_path)
        _free(monkeypatch, lambda: None)
        assert b._check_context_fit(8192, current_ctx=4096) is None

    def test_a_refusal_is_warned_once_and_names_the_free_vram(self, tmp_path, monkeypatch, caplog):
        b = _backend(tmp_path, per_token=1000)
        _free(monkeypatch, 1000)
        with caplog.at_level(logging.WARNING, logger="localm"):
            b._check_context_fit(8192, current_ctx=4096)
            b._check_context_fit(12288, current_ctx=8192)
        warned = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
        assert len(warned) == 1
        assert "does not fit free VRAM" in warned[0]
        assert "system RAM" in warned[0]

    def test_the_debug_line_states_the_prediction_and_the_verdict(self, tmp_path, monkeypatch, caplog):
        b = _backend(tmp_path, per_token=1000)
        b._llm = _with_compute(live=700, measured={8192: 1_000})
        _free(monkeypatch, 5000)
        with caplog.at_level(logging.DEBUG, logger="localm"):
            b._check_context_fit(8192, current_ctx=4096, hint=False)
        line = next(r.getMessage() for r in caplog.records
                    if r.getMessage().startswith("ctx-grow fit:"))
        assert "free=5000" in line and "charge=4096300" in line
        assert "kv=4096000 compute=300" in line
        assert line.endswith("-> KV in system RAM")

    def test_the_debug_line_states_the_budget_and_usage_read_with_it(self, tmp_path, monkeypatch,
                                                                     caplog):
        b = _backend(tmp_path, per_token=1000)
        b._llm = _with_compute(live=700, measured={8192: 1_000})
        _free(monkeypatch, 5000)
        monkeypatch.setattr("localm.gpu_usage.process_vram_budget",
                            lambda: (14_292_000_000, 14_955_000_000))
        with caplog.at_level(logging.DEBUG, logger="localm"):
            b._check_context_fit(8192, current_ctx=4096, hint=False)
        line = next(r.getMessage() for r in caplog.records
                    if r.getMessage().startswith("ctx-grow fit:"))
        assert "budget=14292000000 usage=14955000000" in line


class TestTheComputeBufferIsCharged:
    """The growth of the compute buffer is the one measured for the target
    context before it is created, less the live context's logged one."""

    def _with(self, tmp_path, live, measured):
        b = _backend(tmp_path, per_token=1000)
        b._llm = _with_compute(live, measured)
        return b

    def test_the_target_compute_buffer_over_the_live_one_is_added(self, tmp_path, monkeypatch):
        b = self._with(tmp_path, live=1_000_000, measured={8192: 1_600_000})
        _free(monkeypatch, 4096 * 1000 + 600_000 - 1)
        assert b._check_context_fit(8192, current_ctx=4096, hint=False) is False
        _free(monkeypatch, 4096 * 1000 + 600_000)
        assert b._check_context_fit(8192, current_ctx=4096, hint=False) is True

    def test_a_target_buffer_no_larger_than_the_live_one_adds_nothing(self, tmp_path):
        b = self._with(tmp_path, live=1_600_000, measured={8192: 1_600_000})
        assert b._compute_growth_bytes(8192) == 0

    @pytest.mark.parametrize("outside,added", [
        (0, 600_000),              # all of the live buffer is on the card
        (400_000, 1_000_000),      # part of it was created outside
        (1_000_000, 1_600_000),    # all of it was
        (2_000_000, 1_600_000),    # more was refused than the live buffer is
    ])
    def test_only_the_live_buffer_on_the_card_counts_as_held(self, tmp_path, outside, added):
        b = self._with(tmp_path, live=1_000_000, measured={8192: 1_600_000})
        b._llm._born_outside = outside
        assert b._compute_growth_bytes(8192) == added

    @pytest.mark.parametrize("at_load,added", [
        (0, 600_000),              # born outside after the load: free leaves it out
        (400_000, 1_000_000),      # part of it was already outside at the load
        (1_000_000, 1_600_000),    # all of it was
    ])
    def test_a_buffer_created_after_the_load_is_not_taken_off_twice(
            self, tmp_path, at_load, added):
        b = self._with(tmp_path, live=1_000_000, measured={8192: 1_600_000})
        b._llm._born_outside = 1_000_000
        b._llm._born_outside_at_baseline = at_load
        assert b._compute_growth_bytes(8192) == added

    def test_a_refused_expert_cache_leaves_the_compute_buffer_on_the_card(self, tmp_path):
        b = self._with(tmp_path, live=1_000_000_000, measured={8192: 1_600_000_000})
        b._llm.moe_cache_bytes = b._llm._born_outside = 2_000_000_000
        assert b._compute_growth_bytes(8192) == 600_000_000

    @pytest.mark.parametrize("live", [1_300_000, 1_940_000])
    def test_a_live_buffer_that_differs_from_its_measured_size_changes_nothing(
            self, tmp_path, live):
        """llama.cpp's real context can hold more or less than the measured one of the
        same size; the larger context then differs by as much."""
        b = self._with(tmp_path, live=live, measured={4096: 1_780_000, 8192: 1_796_000})
        b._llm._ctx_capacity = 4096
        assert b._compute_growth_bytes(8192) == 16_000

    def test_with_the_kv_in_system_ram_the_logged_live_buffer_counts(self, tmp_path):
        b = self._with(tmp_path, live=1_000_000, measured={4096: 1_500_000, 8192: 1_600_000})
        b._llm._ctx_capacity = 4096
        b._llm._offload_kqv = False
        assert b._compute_growth_bytes(8192) == 600_000

    def test_an_unlogged_live_buffer_charges_the_target_whole(self, tmp_path):
        b = self._with(tmp_path, live=None, measured={8192: 1_600_000})
        assert b._compute_growth_bytes(8192) == 1_600_000

    def test_the_kv_in_system_ram_charges_the_whole_kv_and_the_compute_growth(self, tmp_path):
        b = self._with(tmp_path, live=1_000_000, measured={8192: 1_600_000})
        b._llm._offload_kqv = False
        assert b._ctx_grow_charge(8192, 4096, 99)[0] == 8192 * 1000
        assert b._compute_growth_bytes(8192) == 600_000

    def test_a_shrink_measures_nothing(self, tmp_path):
        b = self._with(tmp_path, live=1_000_000, measured={})
        asked = []
        b._llm.measure_compute_buffer = lambda n: asked.append(n)
        assert b._check_context_fit(4096, current_ctx=8192, hint=False) is True
        assert asked == []

    def test_an_unmeasurable_target_charges_the_kv_alone_and_warns_once(
            self, tmp_path, monkeypatch, caplog):
        b = self._with(tmp_path, live=1_000_000, measured={})
        _free(monkeypatch, 4096 * 1000)
        with caplog.at_level(logging.WARNING, logger="localm"):
            assert b._check_context_fit(8192, current_ctx=4096, hint=False) is True
            assert b._check_context_fit(12288, current_ctx=8192, hint=False) is True
        warned = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
        assert len(warned) == 1 and "could not be measured" in warned[0]

    def test_a_backend_that_cannot_measure_charges_the_kv_alone(self, tmp_path):
        b = _backend(tmp_path, per_token=1000)
        assert b._compute_growth_bytes(8192) == 0

    def test_a_measurement_that_raises_charges_the_kv_alone(self, tmp_path):
        b = self._with(tmp_path, live=1_000_000, measured={})
        def boom(n):
            raise RuntimeError("probe failed")
        b._llm.measure_compute_buffer = boom
        assert b._compute_growth_bytes(8192) == 0


class TestAProcessOverItsVideoMemoryBudget:
    """A 30B coder session over its Windows video memory budget at a
    16384-token context (usage 15899099136 bytes against a budget of
    14608490482), 98304 KV bytes per token, with free VRAM for the growth."""

    READING = (14608490482, 15899099136)

    def test_the_next_step_up_keeps_the_kv_cache_in_vram(self, tmp_path, monkeypatch):
        b = _backend(tmp_path, per_token=98304)
        _free(monkeypatch, 4096 * 98304)
        with patch(BUDGET, return_value=self.READING) as read:
            assert b._check_context_fit(20480, 16384) is True
        read.assert_not_called()

    def test_a_reply_past_the_live_context_grows_in_vram(self, tmp_path, monkeypatch):
        b = _backend(tmp_path, per_token=98304)
        llm = make_bare_llama(_model_ptr=111, _ctx_ptr=222, _n_ctx=4096,
                              _n_ctx_max=65536, _n_ctx_grow=4096,
                              _ctx_capacity=16384, _offload_kqv=True, _kv_supported=True)
        llm._cached_tokens = []
        llm._tokenizer.is_eog.return_value = False
        llm._vram_check = b._check_context_fit
        llm._compute_bytes = 1_000_000
        llm.measure_compute_buffer = lambda n: 1_000_000
        b._llm = llm
        _free(monkeypatch, 4096 * 98304)
        api, _cp, created = _capacity_api(llm)
        out = _generate(llm, api, prompt=list(range(1, 14385)), max_new_tokens=4096)
        assert len(out) == 4096
        assert created == [(20480, True)]
        assert llm._ctx_capacity == 20480 and llm._offload_kqv is True


PER_TOKEN = 1_000_000
ROOM_TOKENS = 1000


class _GatedSim(_SimContext):
    """The slot simulator with the real gate as its VRAM check."""

    def __init__(self, backend, **kw):
        super().__init__(**kw)
        self.b = backend

    def vram_fit(self, target):
        return self.b._check_context_fit(target, self.cap)

    def recreate(self, target, offload_kqv):
        super().recreate(target, offload_kqv)
        self.b._llm._offload_kqv = offload_kqv


def _room_free(sim, backend):
    """Free VRAM with ROOM_TOKENS of KV cache fitting in all: the live KV cache
    in VRAM already holds ``sim.cap`` of them."""
    return (ROOM_TOKENS - (sim.cap if backend._llm._offload_kqv else 0)) * PER_TOKEN


@pytest.fixture
def gated(tmp_path):
    scheds = []

    def make(**kw):
        b = _backend(tmp_path, n_ctx=kw.get("capacity", 256), per_token=PER_TOKEN)
        sim = _GatedSim(b, **kw)
        p = patch.object(GgufBackend, "_free_vram_bytes",
                         classmethod(lambda cls: _room_free(sim, b)))
        p.start()
        sched = SlotScheduler(sim, 2, timer=sim.timer)
        scheds.append((sched, p))
        return sim, sched
    yield make
    for sched, p in scheds:
        sched.close(timeout=5)
        p.stop()


def _no_vram_kv_past_the_room(sim):
    assert any(t > ROOM_TOKENS for t, _o in sim.recreated), "the context never grew past the room"
    for target, offload in sim.recreated:
        assert offload is (target <= ROOM_TOKENS), (target, offload, sim.recreated)


class TestEverySlotsGrowPathAsksTheGate:
    def test_admission_reserving_the_whole_reply(self, gated):
        sim, sched = gated(capacity=256, n_ctx_max=4096, grow=256)
        rec = _collect(sched, PROMPTS[0], 1000)
        assert (rec["out"], rec["reason"]) == _reference(PROMPTS[0], 1000)
        assert sim.recreated == [(1280, False)]

    def test_admission_reserving_one_step_then_the_promise(self, gated):
        sim, sched = gated(capacity=256, n_ctx_max=4096, grow=256)
        sim.step_choice = _take_step
        rec = _collect(sched, PROMPTS[0], 1000)
        assert (rec["out"], rec["reason"]) == _reference(PROMPTS[0], 1000)
        assert sim.recreated == [(768, True), (1280, False)]
        _no_vram_kv_past_the_room(sim)

    def test_a_reply_with_no_limit_extending_its_reservation(self, gated):
        sim, sched = gated(capacity=256, n_ctx_max=2048, grow=256)
        rec = _collect(sched, PROMPTS[0], 0)
        assert rec["reason"] == "length"
        assert rec["out"] == _reference(PROMPTS[0], len(rec["out"]))[0]
        _no_vram_kv_past_the_room(sim)

    def test_a_promised_reply_beside_another_reply(self, gated):
        sim, sched = gated(capacity=256, n_ctx_max=2048, grow=256)
        sim.step_delay = 0.001
        sim.step_choice = _take_step
        first = sched.submit(PROMPTS[0], 900, _Sampler())
        got = [next(first)]
        done = {}
        t = threading.Thread(target=lambda: done.__setitem__(
            "b", _collect(sched, PROMPTS[1], 700)), daemon=True)
        t.start()
        rest = list(first)
        t.join(30)
        assert got + rest == _reference(PROMPTS[0], 900)[0]
        assert done["b"]["out"] == _reference(PROMPTS[1], 700)[0]
        _no_vram_kv_past_the_room(sim)


class TestTheSingleReplyPath:
    """The context path of a model without parallel slots, with the real gate
    wired as its ``vram_check``, as the worker wires it."""

    def _llm(self, tmp_path, room, monkeypatch):
        b = _backend(tmp_path, per_token=PER_TOKEN)
        llm = make_bare_llama(_model_ptr=111, _ctx_ptr=222, _n_ctx=4096,
                              _n_ctx_max=65536, _n_ctx_grow=4096,
                              _ctx_capacity=4096, _offload_kqv=True, _kv_supported=True)
        llm._cached_tokens = []
        llm._tokenizer.is_eog.return_value = False
        llm._vram_check = b._check_context_fit
        llm._compute_bytes = 1_000_000
        llm.measure_compute_buffer = lambda n: 1_000_000
        b._llm = llm
        _free(monkeypatch, lambda: (room - (llm._ctx_capacity if llm._offload_kqv else 0))
              * PER_TOKEN)
        return llm

    def test_a_reply_past_the_free_vram_grows_in_system_ram(self, tmp_path, monkeypatch):
        llm = self._llm(tmp_path, 1000, monkeypatch)
        api, _cp, created = _capacity_api(llm)
        out = _generate(llm, api, prompt=list(range(1, 301)), max_new_tokens=4096)
        assert len(out) == 4096
        assert created and all(offload is False for _n, offload in created), created

    def test_a_compute_buffer_that_tips_the_charge_over_still_reaches_the_full_window(
            self, tmp_path, monkeypatch):
        llm = self._llm(tmp_path, 8202, monkeypatch)
        llm.measure_compute_buffer = lambda n: 50_000_000 if n > 4096 else 1_000_000
        api, _cp, created = _capacity_api(llm)
        out = _generate(llm, api, prompt=list(range(1, 301)), max_new_tokens=4096)
        assert len(out) == 4096
        assert created == [(8192, False)]
        assert llm._ctx_capacity == 8192 and llm._offload_kqv is False

    def test_no_free_vram_at_all_still_reaches_the_full_window_in_system_ram(
            self, tmp_path, monkeypatch):
        llm = self._llm(tmp_path, 0, monkeypatch)
        api, _cp, created = _capacity_api(llm)
        out = _generate(llm, api, prompt=list(range(1, 301)), max_new_tokens=8000)
        assert len(out) == 8000
        assert llm._ctx_capacity >= 8300 and llm._offload_kqv is False
        assert created and all(offload is False for _n, offload in created)

    def test_a_reply_within_the_free_vram_grows_in_vram(self, tmp_path, monkeypatch):
        llm = self._llm(tmp_path, 8192, monkeypatch)
        api, _cp, created = _capacity_api(llm)
        out = _generate(llm, api, prompt=list(range(1, 301)), max_new_tokens=4096)
        assert len(out) == 4096
        assert created == [(8192, True)]


def _kv_statuses(statuses):
    return [s for s in statuses if getattr(s, "code", None) == "kv_in_ram"]


class TestTheUserIsTold:
    """A grow that puts the KV cache in system RAM sends the reply a
    ``kv_in_ram`` warning status, once per move."""

    def test_a_slots_grow_into_ram_warns_the_reply_once(self, gated):
        sim, sched = gated(capacity=256, n_ctx_max=4096, grow=256)
        rec = _collect(sched, PROMPTS[0], 1000)
        told = _kv_statuses(rec["statuses"])
        assert len(told) == 1
        assert told[0].args == {"tokens": "1,280"}
        assert "system RAM" in told[0] and "slower" in told[0]

    def test_a_slots_grow_within_the_free_vram_says_nothing(self, gated):
        sim, sched = gated(capacity=256, n_ctx_max=4096, grow=256)
        rec = _collect(sched, PROMPTS[0], 500)
        assert sim.recreated == [(768, True)]
        assert _kv_statuses(rec["statuses"]) == []

    def test_a_reply_extending_into_ram_is_warned(self, gated):
        sim, sched = gated(capacity=256, n_ctx_max=2048, grow=256)
        rec = _collect(sched, PROMPTS[0], 0)
        assert len(_kv_statuses(rec["statuses"])) == 1

    def test_the_single_reply_path_warns_when_it_grows_into_ram(self, tmp_path, monkeypatch):
        llm = TestTheSingleReplyPath()._llm(tmp_path, 1000, monkeypatch)
        api, _cp, _created = _capacity_api(llm)
        statuses = []
        with patch("localm.inference.backends.llamacpp.llama.api", api), \
             patch("localm.inference.backends.llamacpp.llama._build_sampler", return_value=999):
            list(llm._generate(prompt_tokens=list(range(1, 301)), max_new_tokens=4096,
                               temperature=0.0, top_k=1, top_p=1.0, repeat_penalty=1.0,
                               on_status=statuses.append))
        told = _kv_statuses(statuses)
        assert len(told) == 1
        assert told[0].args == {"tokens": "8,192"}

    def test_the_warning_is_a_warn_status_with_its_args(self):
        from localm.inference import protocol
        assert "kv_in_ram" in protocol.WARN_STATUS_CODES
        assert protocol.STATUS_ARGS_BY_CODE["kv_in_ram"] == ("tokens",)
        assert protocol.kv_in_ram_status(24576).args == {"tokens": "24,576"}
