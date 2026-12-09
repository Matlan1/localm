# SPDX-License-Identifier: AGPL-3.0-or-later
"""Once a margin was learned (_vram_margin above 0), a context grow that would
take the process within that margin of the Windows video memory budget read
now keeps the full window with the KV cache in system RAM. Without a learned
margin the budget is not checked.

GgufBackend._check_context_fit is the one check every grow path asks (the slot
scheduler's admission, extension and promised extension, the single-reply
context path, the step reservation and the promotion back to VRAM). It judges
the growth only: a recreate that adds nothing to the GPU set is never refused,
also for a process already over its budget."""

import logging
import threading
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from localm.inference.backends.gguf import GgufBackend
from tests._bare_llama import make_bare_llama
from tests.test_context_rightsize import _capacity_api, _generate
from tests.test_slot_scheduler import (
    PROMPTS, _collect, _reference, _Sampler, _SimContext, _take_step)
from localm.inference.backends.llamacpp._slots import SlotScheduler

GB = 1024 ** 3
MARGIN = 256 * 1024 ** 2
BUDGET = "localm.gpu_usage.process_vram_budget"


def _backend(tmp_path, n_ctx=4096, per_token=None):
    f = tmp_path / "model.gguf"
    f.write_bytes(b"\0" * 4096)
    b = GgufBackend(str(f), n_gpu_layers=99, n_ctx=n_ctx, vram_margin=MARGIN)
    b._model_bytes = lambda: 9_000_000_000
    b._llm = SimpleNamespace(_offload_kqv=True)
    if per_token is not None:
        b._kv_bytes_per_token = lambda: per_token
        b._spec_kv_per_token = lambda: 0
    return b


@pytest.fixture(autouse=True)
def _free_vram_is_plenty(monkeypatch):
    """Free VRAM always holds the growth, so the budget alone decides."""
    from localm.inference.backends.llamacpp._sizing import VramSizingMixin
    monkeypatch.setattr(GgufBackend, "_VRAM_OVERHEAD_BYTES", 15_000_000)
    monkeypatch.setattr(VramSizingMixin, "_torch_rocm_init_broken", False)
    monkeypatch.setattr(GgufBackend, "_split_free_total_bytes",
                        classmethod(lambda cls: (None, None, 0)))
    monkeypatch.setattr(GgufBackend, "_free_vram_bytes", classmethod(lambda cls: 64 * GB))


class TestTheGate:
    def test_a_growth_past_the_budget_puts_the_kv_cache_in_ram(self, tmp_path):
        b = _backend(tmp_path)
        with patch(BUDGET, return_value=(10 * GB, 10 * GB)):
            assert b._check_context_fit(8192, current_ctx=4096) is False

    def test_a_growth_within_the_budget_keeps_the_kv_cache_in_vram(self, tmp_path):
        b = _backend(tmp_path)
        with patch(BUDGET, return_value=(10 * GB, 7 * GB)):
            assert b._check_context_fit(8192, current_ctx=4096) is True

    def test_a_growth_just_past_the_room_is_refused(self, tmp_path):
        b = _backend(tmp_path, per_token=1000)
        room = 10 * GB - 4096 * 1000 - MARGIN
        with patch(BUDGET, return_value=(10 * GB, room + 1)):
            assert b._check_context_fit(8192, current_ctx=4096) is False
        with patch(BUDGET, return_value=(10 * GB, room)):
            assert b._check_context_fit(8192, current_ctx=4096) is True

    def test_the_budget_read_now_is_used_not_a_lower_one_read_before(self, tmp_path):
        b = _backend(tmp_path, per_token=1000)
        room = 10 * GB - 4096 * 1000 - MARGIN
        with patch(BUDGET, return_value=(10 * GB - 1, room)):
            assert b._check_context_fit(8192, current_ctx=4096) is False
        with patch(BUDGET, return_value=(10 * GB, room)):
            assert b._check_context_fit(8192, current_ctx=4096) is True

    @pytest.mark.parametrize("margin", [None, 0])
    def test_without_a_learned_margin_the_budget_is_not_checked(self, tmp_path, margin):
        b = _backend(tmp_path)
        b.vram_margin = margin
        with patch(BUDGET, return_value=(10 * GB, 10 * GB)):
            assert b._check_context_fit(8192, current_ctx=4096) is True

    def test_a_larger_margin_given_to_the_load_is_used(self, tmp_path):
        b = _backend(tmp_path, per_token=1000)
        b.vram_margin = MARGIN + GB
        room = 10 * GB - 4096 * 1000 - MARGIN
        with patch(BUDGET, return_value=(10 * GB, room - GB)):
            assert b._check_context_fit(8192, current_ctx=4096) is True
        with patch(BUDGET, return_value=(10 * GB, room - GB + 1)):
            assert b._check_context_fit(8192, current_ctx=4096) is False

    def test_a_process_over_its_budget_still_shrinks_in_vram_without_asking(self, tmp_path):
        b = _backend(tmp_path)
        with patch(BUDGET, return_value=(9 * GB, 10 * GB)) as read:
            assert b._check_context_fit(4096, current_ctx=8192) is True
        read.assert_not_called()

    def test_a_process_over_its_budget_still_recreates_at_the_same_size_in_vram(self, tmp_path):
        b = _backend(tmp_path)
        with patch(BUDGET, return_value=(9 * GB, 10 * GB)) as read:
            assert b._check_context_fit(8192, current_ctx=8192) is True
        read.assert_not_called()

    def test_a_process_over_its_budget_grows_with_the_kv_cache_in_ram(self, tmp_path):
        b = _backend(tmp_path)
        with patch(BUDGET, return_value=(9 * GB, 10 * GB)):
            assert b._check_context_fit(8192, current_ctx=4096) is False

    def test_no_budget_reading_leaves_the_free_vram_decision(self, tmp_path):
        b = _backend(tmp_path)
        with patch(BUDGET, return_value=None):
            assert b._check_context_fit(8192, current_ctx=4096) is True

    def test_a_cache_in_ram_returns_to_vram_only_when_all_of_it_fits_the_budget(self, tmp_path):
        b = _backend(tmp_path, per_token=1000)
        b._llm = SimpleNamespace(_offload_kqv=False)
        whole = 8192 * 1000
        with patch(BUDGET, return_value=(10 * GB, 10 * GB - whole - MARGIN + 1)):
            assert b._check_context_fit(8192, 8192, hint=False) is False
        with patch(BUDGET, return_value=(10 * GB, 10 * GB - whole - MARGIN)):
            assert b._check_context_fit(8192, 8192, hint=False) is True

    def test_free_vram_still_decides_first(self, tmp_path, monkeypatch):
        monkeypatch.setattr(GgufBackend, "_free_vram_bytes", classmethod(lambda cls: 1000))
        b = _backend(tmp_path)
        with patch(BUDGET, return_value=(64 * GB, 1 * GB)):
            assert b._check_context_fit(8192, current_ctx=4096) is False

    def test_a_refusal_for_the_budget_is_warned_once_and_names_it(self, tmp_path, caplog):
        b = _backend(tmp_path)
        with patch(BUDGET, return_value=(10 * GB, 10 * GB)), \
             caplog.at_level(logging.WARNING, logger="localm"):
            b._check_context_fit(8192, current_ctx=4096)
            b._check_context_fit(12288, current_ctx=8192)
        warned = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
        assert len(warned) == 1
        assert "video memory budget" in warned[0]
        assert "system RAM" in warned[0]

    def test_the_debug_line_states_the_budget_and_the_verdict(self, tmp_path, caplog):
        b = _backend(tmp_path)
        with patch(BUDGET, return_value=(10 * GB, 10 * GB)), \
             caplog.at_level(logging.DEBUG, logger="localm"):
            b._check_context_fit(8192, current_ctx=4096, hint=False)
        line = next(r.getMessage() for r in caplog.records
                    if r.getMessage().startswith("ctx-grow fit:"))
        assert f"budget={10 * GB} usage={10 * GB} margin={MARGIN}" in line
        assert line.endswith("-> KV in system RAM (past the video memory budget)")


class TestAProcessAlreadyOverItsBudget:
    """A 30B coder session over its budget at a 16384-token context: usage
    15899099136 bytes against a budget of 14608490482, 98304 KV bytes per
    token."""

    READING = (14608490482, 15899099136)

    def test_its_current_size_stays_in_vram_without_a_budget_read(self, tmp_path):
        b = _backend(tmp_path, per_token=98304)
        with patch(BUDGET, return_value=self.READING) as read:
            assert b._check_context_fit(16384, 16384) is True
        read.assert_not_called()

    def test_the_next_step_up_gets_the_full_window_in_system_ram(self, tmp_path):
        b = _backend(tmp_path, per_token=98304)
        with patch(BUDGET, return_value=self.READING):
            assert b._check_context_fit(20480, 16384) is False

    def test_a_reply_past_the_live_context_grows_in_system_ram(self, tmp_path):
        b = _backend(tmp_path, per_token=98304)
        llm = make_bare_llama(_model_ptr=111, _ctx_ptr=222, _n_ctx=4096,
                              _n_ctx_max=65536, _n_ctx_grow=4096,
                              _ctx_capacity=16384, _offload_kqv=True, _kv_supported=True)
        llm._cached_tokens = []
        llm._tokenizer.is_eog.return_value = False
        llm._vram_check = b._check_context_fit
        b._llm = llm
        api, _cp, created = _capacity_api(llm)
        with patch(BUDGET, return_value=self.READING):
            out = _generate(llm, api, prompt=list(range(1, 14385)), max_new_tokens=4096)
        assert len(out) == 4096
        assert created == [(20480, False)]
        assert llm._ctx_capacity == 20480 and llm._offload_kqv is False


class _Budget:
    """A process budget whose usage follows the live context: *base* bytes
    plus the KV cache when it is in VRAM."""

    def __init__(self, backend, sim, base, budget, per_token):
        self.b, self.sim, self.base, self.budget, self.per_token = (
            backend, sim, base, budget, per_token)

    def __call__(self):
        kv = self.sim.cap * self.per_token if self.b._llm._offload_kqv else 0
        return self.budget, self.base + kv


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


PER_TOKEN = 1_000_000
ROOM_TOKENS = 1000


@pytest.fixture
def gated(tmp_path):
    scheds = []

    def make(**kw):
        b = _backend(tmp_path, n_ctx=kw.get("capacity", 256), per_token=PER_TOKEN)
        sim = _GatedSim(b, **kw)
        usage = _Budget(b, sim, 10 * GB, 10 * GB + ROOM_TOKENS * PER_TOKEN + MARGIN, PER_TOKEN)
        p = patch(BUDGET, side_effect=usage)
        p.start()
        sched = SlotScheduler(sim, 2, timer=sim.timer)
        scheds.append((sched, p))
        return sim, sched
    yield make
    for sched, p in scheds:
        sched.close(timeout=5)
        p.stop()


def _no_vram_kv_past_the_budget(sim):
    assert any(t > ROOM_TOKENS for t, _o in sim.recreated), "the context never grew past the budget"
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
        _no_vram_kv_past_the_budget(sim)

    def test_a_reply_with_no_budget_extending_its_reservation(self, gated):
        sim, sched = gated(capacity=256, n_ctx_max=2048, grow=256)
        rec = _collect(sched, PROMPTS[0], 0)
        assert rec["reason"] == "length"
        assert rec["out"] == _reference(PROMPTS[0], len(rec["out"]))[0]
        _no_vram_kv_past_the_budget(sim)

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
        _no_vram_kv_past_the_budget(sim)


class TestTheSingleReplyPath:
    """The context path of a model without parallel slots, with the real gate
    wired as its ``vram_check``, as the worker wires it."""

    def _llm(self, tmp_path, room):
        b = _backend(tmp_path, per_token=PER_TOKEN)
        llm = make_bare_llama(_model_ptr=111, _ctx_ptr=222, _n_ctx=4096,
                              _n_ctx_max=65536, _n_ctx_grow=4096,
                              _ctx_capacity=4096, _offload_kqv=True, _kv_supported=True)
        llm._cached_tokens = []
        llm._tokenizer.is_eog.return_value = False
        llm._vram_check = b._check_context_fit
        b._llm = llm
        budget = lambda: (10 * GB, 10 * GB - room * PER_TOKEN)  # noqa: E731
        return llm, budget

    def test_a_reply_past_the_budget_grows_in_system_ram(self, tmp_path):
        llm, budget = self._llm(tmp_path, room=1000)
        api, _cp, created = _capacity_api(llm)
        with patch(BUDGET, side_effect=budget):
            out = _generate(llm, api, prompt=list(range(1, 301)), max_new_tokens=4096)
        assert len(out) == 4096
        assert created and all(offload is False for _n, offload in created), created

    def test_a_reply_within_the_budget_grows_in_vram(self, tmp_path):
        llm, budget = self._llm(tmp_path, room=8192)
        api, _cp, created = _capacity_api(llm)
        with patch(BUDGET, side_effect=budget):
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

    def test_a_slots_grow_within_the_budget_says_nothing(self, gated):
        sim, sched = gated(capacity=256, n_ctx_max=4096, grow=256)
        rec = _collect(sched, PROMPTS[0], 500)
        assert sim.recreated == [(768, True)]
        assert _kv_statuses(rec["statuses"]) == []

    def test_a_reply_extending_into_ram_is_warned(self, gated):
        sim, sched = gated(capacity=256, n_ctx_max=2048, grow=256)
        rec = _collect(sched, PROMPTS[0], 0)
        assert len(_kv_statuses(rec["statuses"])) == 1

    def test_the_single_reply_path_warns_when_it_grows_into_ram(self, tmp_path):
        llm, budget = TestTheSingleReplyPath()._llm(tmp_path, room=1000)
        api, _cp, _created = _capacity_api(llm)
        statuses = []
        with patch(BUDGET, side_effect=budget), \
             patch("localm.inference.backends.llamacpp.llama.api", api), \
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
