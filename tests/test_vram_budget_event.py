# SPDX-License-Identifier: AGPL-3.0-or-later
"""When another program's video memory use lowers this process's Windows
video memory budget and Windows moves part of a loaded model to system RAM:
the worker sees it (a budget change notification, or a check before a
request), no margin is learned from it, and the model keeps serving as it
is, with no reload and its placement kept, while Windows moves it back; the
caller is told once."""

import threading

import pytest

from localm import gpu_usage
from localm.inference.backends.llamacpp import _worker
from localm.inference.backends.llamacpp._budget_drop import BudgetDropTracker
from localm.inference.protocol import status_code_of
from tests.test_push_out_reload import (  # noqa: F401
    LEARNED, MIB, _clean_registries, _engine, _MoeBackend, _move)

GIB = 1024 ** 3
SPILL = 512 * MIB


class TestTheTracker:
    def test_shared_growth_counts_only_after_a_budget_drop(self):
        t = BudgetDropTracker(SPILL)
        t.rebase((14 * GIB, 12 * GIB), 1 * GIB)
        assert t.observe((14 * GIB, 12 * GIB), 3 * GIB) == 0
        assert t.evicted == 0 and t.dropped is False
        assert t.observe((10 * GIB, 10 * GIB), 3 * GIB) == 2 * GIB
        assert t.dropped is True and t.evicted == 2 * GIB

    def test_growth_under_the_spill_threshold_is_not_a_push_out(self):
        t = BudgetDropTracker(SPILL)
        t.rebase((14 * GIB, 12 * GIB), 1 * GIB)
        assert t.observe((10 * GIB, 12 * GIB), 1 * GIB + SPILL) == 0
        assert t.evicted == 0

    def test_a_fall_within_the_spill_threshold_is_no_drop(self):
        t = BudgetDropTracker(SPILL)
        t.rebase((14 * GIB, 12 * GIB), 1 * GIB)
        assert t.observe((14 * GIB - SPILL, 12 * GIB), 3 * GIB) == 0
        assert t.dropped is False and t.low is False

    def test_the_drop_ends_when_the_budget_is_back_and_the_model_moved_back(self):
        t = BudgetDropTracker(SPILL)
        t.rebase((14 * GIB, 12 * GIB), 1 * GIB)
        t.observe((10 * GIB, 10 * GIB), 3 * GIB)
        assert (t.low, t.dropped, t.evicted) == (True, True, 2 * GIB)
        t.observe((14 * GIB, 12 * GIB), 3 * GIB)
        assert (t.low, t.dropped, t.evicted) == (False, True, 2 * GIB)
        t.observe((14 * GIB, 12 * GIB), 1 * GIB + SPILL)
        assert (t.low, t.dropped, t.evicted) == (False, False, 0)

    def test_a_rebase_at_a_fallen_budget_is_a_drop_not_a_new_base(self):
        t = BudgetDropTracker(SPILL)
        t.rebase((14 * GIB, 12 * GIB), 1 * GIB)
        t.rebase((10 * GIB, 10 * GIB), 1 * GIB)
        assert (t.base_budget, t.low, t.dropped) == (14 * GIB, True, True)
        assert t.observe((10 * GIB, 10 * GIB), 3 * GIB) == 2 * GIB

    def test_a_rebase_during_a_drop_keeps_the_shared_base(self):
        t = BudgetDropTracker(SPILL)
        t.rebase((14 * GIB, 12 * GIB), 1 * GIB)
        t.observe((10 * GIB, 10 * GIB), 3 * GIB)
        t.rebase((10 * GIB, 10 * GIB), 3 * GIB)
        assert (t.base_shared, t.evicted, t.dropped) == (1 * GIB, 2 * GIB, True)

    def test_a_drop_is_another_programs_only_when_other_processes_grew(self):
        t = BudgetDropTracker(SPILL)
        t.rebase((14 * GIB, 12 * GIB), 1 * GIB, GIB)
        assert t.by_other is False
        t.observe((10 * GIB, 10 * GIB), 3 * GIB, GIB + SPILL)
        assert t.dropped and t.by_other is False
        t.observe((10 * GIB, 10 * GIB), 3 * GIB, 3 * GIB)
        assert t.by_other is True

    def test_unread_other_processes_leave_the_cause_open(self):
        t = BudgetDropTracker(SPILL)
        t.rebase((14 * GIB, 12 * GIB), 1 * GIB, None)
        t.observe((10 * GIB, 10 * GIB), 3 * GIB, 3 * GIB)
        assert t.dropped and t.by_other is None

    def test_a_rebase_follows_a_small_drift_and_a_rise(self):
        t = BudgetDropTracker(SPILL)
        t.rebase((14 * GIB, 12 * GIB), 1 * GIB)
        t.rebase((14 * GIB - SPILL, 12 * GIB), 2 * GIB)
        assert (t.base_budget, t.base_shared, t.dropped) == (14 * GIB - SPILL, 2 * GIB, False)
        t.observe((15 * GIB, 12 * GIB), 2 * GIB)
        assert t.base_budget == 15 * GIB


class _Llm:
    _ctx_ptr = 1
    _ctx_capacity = 4096
    _offload_kqv = True
    memory_pushed_out = 0
    pushed_out_events = 0
    kv_bytes_per_token = 0


def _worker_with(monkeypatch, readings):
    """A GgufWorker over a stub model whose budget and shared GPU memory
    readings come from *readings* (a dict with "budget", "usage", "shared")."""
    monkeypatch.setattr("sys.platform", "win32")
    monkeypatch.setattr(gpu_usage, "process_vram_budget",
                        lambda: (readings["budget"], readings["usage"]))
    monkeypatch.setattr("localm.inference.backends.llamacpp.llama._paged_gpu_bytes",
                        lambda *a: gpu_usage.PagedVram(readings["shared"], 0, 0, 0, ""))
    monkeypatch.setattr("localm.inference.backends.llamacpp.llama._other_processes_vram",
                        lambda *a: readings.get("others"))
    monkeypatch.setattr(gpu_usage.BudgetWatch, "start", lambda self: False)
    w = object.__new__(_worker.GgufWorker)
    w._READING_TTL_S = 0
    w._settle_in_background = lambda: w._observe_budget(settle=True)
    w._llm = _Llm()
    w.effective_gpu_layers = 0
    w.n_gpu_layers = 0
    w.vram_margin = None
    w.vram_margin_cap = None
    w._learned_events = 0
    w._last_vram_fit = None
    w.effective_gpu_layers = 99
    w._start_budget_watch()
    w.effective_gpu_layers = 0
    return w


class TestTheWorker:
    def test_a_push_out_after_a_budget_drop_is_reported_and_learns_no_margin(self, monkeypatch):
        r = {"budget": 14 * GIB, "usage": 12 * GIB, "shared": 1 * GIB}
        w = _worker_with(monkeypatch, r)
        r.update(budget=10 * GIB, usage=10 * GIB, shared=3 * GIB)
        w._observe_budget()
        live = w.live_context
        assert live["evicted"] == 2 * GIB and live["evicted_by"] == "budget_drop"
        assert live["budget_dropped"] is True and live["budget_short"] is True
        assert w._llm.pushed_out_events == 0 and w.vram_margin is None

    def test_an_unmeasurable_paged_reading_counts_nothing_as_pushed_out(self, monkeypatch):
        r = {"budget": 14 * GIB, "usage": 12 * GIB, "shared": 1 * GIB}
        w = _worker_with(monkeypatch, r)
        r.update(budget=10 * GIB, usage=10 * GIB, shared=None)
        w._observe_budget()
        assert w.live_context["evicted"] == 0 and w._budget_tracker.shared == 1 * GIB

    def test_the_drop_lasts_until_windows_moved_the_model_back(self, monkeypatch):
        r = {"budget": 14 * GIB, "usage": 12 * GIB, "shared": 1 * GIB}
        w = _worker_with(monkeypatch, r)
        r.update(budget=10 * GIB, usage=10 * GIB, shared=3 * GIB)
        w._observe_budget()
        r.update(budget=14 * GIB)
        live = w.live_context
        assert "budget_short" not in live and live["budget_dropped"] is True
        r.update(shared=1 * GIB)
        live = w.live_context
        assert "budget_dropped" not in live and live["evicted"] == 0

    def test_a_drop_seen_first_by_the_watch_thread_after_a_new_context_still_counts(
            self, monkeypatch):
        r = {"budget": 14 * GIB, "usage": 12 * GIB, "shared": 1 * GIB}
        w = _worker_with(monkeypatch, r)
        w._llm._ctx_ptr = 2
        r.update(budget=10 * GIB, usage=10 * GIB, shared=3 * GIB)
        w._observe_budget()
        assert w._budget_drop_pending() is True
        assert w.live_context["budget_short"] is True

    def test_a_drop_found_only_at_a_check_is_still_reported(self, monkeypatch):
        r = {"budget": 14 * GIB, "usage": 12 * GIB, "shared": 1 * GIB}
        w = _worker_with(monkeypatch, r)
        r.update(budget=10 * GIB)
        w._observe_budget()
        r.update(usage=10 * GIB, shared=3 * GIB)
        assert w.live_context["evicted"] == 2 * GIB

    def test_a_new_context_rebases_so_its_own_growth_is_no_drop(self, monkeypatch):
        r = {"budget": 14 * GIB, "usage": 12 * GIB, "shared": 1 * GIB}
        w = _worker_with(monkeypatch, r)
        w._llm._ctx_ptr = 2
        w._observe_budget()
        r.update(shared=3 * GIB)
        live = w.live_context
        assert live["evicted"] == 0 and "evicted_by" not in live

    def test_a_short_budget_is_reported_before_anything_moves(self, monkeypatch):
        r = {"budget": 14 * GIB, "usage": 12 * GIB, "shared": 1 * GIB}
        w = _worker_with(monkeypatch, r)
        r.update(budget=10 * GIB, usage=10 * GIB)
        live = w.live_context
        assert live["budget_short"] is True and live["evicted"] == 0

    def test_the_push_out_is_logged_once_however_far_it_grows(self, monkeypatch, caplog):
        import logging
        caplog.set_level(logging.INFO, logger="localm")
        r = {"budget": 14 * GIB, "usage": 12 * GIB, "shared": 1 * GIB}
        w = _worker_with(monkeypatch, r)
        r.update(budget=7 * GIB)
        for shared in (2, 3, 4):
            r.update(shared=shared * GIB)
            w._observe_budget()
        lines = [m for m in caplog.messages if "another program took video memory" in m]
        assert len(lines) == 1 and w._budget_tracker.evicted == 3 * GIB

    def test_a_push_out_while_a_budget_drop_is_pending_learns_nothing(self, monkeypatch,
                                                                      caplog):
        import logging
        r = {"budget": 14 * GIB, "usage": 12 * GIB, "shared": 1 * GIB}
        w = _worker_with(monkeypatch, r)
        r.update(budget=7 * GIB)
        w._observe_budget()
        w._llm.pushed_out_events, w._llm.pushed_out_last = 1, 2 * GIB
        w._llm._ctx_ptr = 2
        w._last_vram_fit = (14 * GIB, 12 * GIB, GIB)
        with caplog.at_level(logging.INFO, logger="localm"):
            w._vram_margin()
        assert w.vram_margin is None
        assert [m for m in caplog.messages if "no margin is learned from it" in m]

    def test_a_drop_seen_only_in_the_push_out_reading_learns_nothing(self, monkeypatch):
        r = {"budget": 14 * GIB, "usage": 12 * GIB, "shared": 1 * GIB}
        w = _worker_with(monkeypatch, r)
        w._llm.pushed_out_events, w._llm.pushed_out_last = 1, 2 * GIB
        w._llm.pushed_out_reading = (10 * GIB, 10 * GIB)
        w._llm._ctx_ptr = 2
        w._last_vram_fit = (14 * GIB, 12 * GIB, GIB)
        w._vram_margin()
        assert w.vram_margin is None

    def test_a_push_out_with_the_budget_held_still_learns(self, monkeypatch):
        r = {"budget": 14 * GIB, "usage": 12 * GIB, "shared": 1 * GIB}
        w = _worker_with(monkeypatch, r)
        w._llm.pushed_out_events, w._llm.pushed_out_last = 1, 2 * GIB
        w._llm.pushed_out_reading = (14 * GIB, 14 * GIB)
        w._llm._ctx_ptr = 2
        w._last_vram_fit = (14 * GIB, 12 * GIB, GIB)
        w._vram_margin()
        assert w.vram_margin and w.vram_margin > 0

    def test_a_drop_with_no_other_process_growing_is_not_another_programs(self, monkeypatch,
                                                                         caplog):
        import logging
        r = {"budget": 14 * GIB, "usage": 12 * GIB, "shared": 1 * GIB, "others": GIB // 2}
        w = _worker_with(monkeypatch, r)
        r.update(budget=10 * GIB, usage=10 * GIB, shared=3 * GIB)
        with caplog.at_level(logging.INFO, logger="localm"):
            w._observe_budget()
            live = w.live_context
        assert w._budget_tracker.by_other is False
        assert "evicted_by" not in live and "budget_dropped" not in live
        assert "budget_short" not in live
        assert not [m for m in caplog.messages if "another program" in m]
        assert [m for m in caplog.messages if "no other program's video memory use grew" in m]
        assert w._budget_drop_pending() is False

    def test_a_drop_with_another_process_growing_is_another_programs(self, monkeypatch,
                                                                     caplog):
        import logging
        r = {"budget": 14 * GIB, "usage": 12 * GIB, "shared": 1 * GIB, "others": GIB // 2}
        w = _worker_with(monkeypatch, r)
        r.update(budget=10 * GIB, usage=10 * GIB, shared=3 * GIB, others=3 * GIB)
        with caplog.at_level(logging.INFO, logger="localm"):
            w._observe_budget()
            live = w.live_context
        assert w._budget_tracker.by_other is True
        assert live["evicted_by"] == "budget_drop" and live["budget_dropped"] is True
        assert [m for m in caplog.messages if "another program took video memory" in m]
        assert w._budget_drop_pending() is True

    def test_a_push_out_by_its_own_context_with_the_budget_fallen_learns_a_margin(
            self, monkeypatch):
        r = {"budget": 14 * GIB, "usage": 12 * GIB, "shared": 1 * GIB, "others": GIB // 2}
        w = _worker_with(monkeypatch, r)
        r.update(budget=10 * GIB)
        w._observe_budget()
        w._llm.pushed_out_events, w._llm.pushed_out_last = 1, 2 * GIB
        w._llm._ctx_ptr = 2
        w._last_vram_fit = (14 * GIB, 12 * GIB, GIB)
        w._vram_margin()
        assert w.vram_margin and w.vram_margin > 0

    def test_close_stops_the_watch(self, monkeypatch):
        r = {"budget": 14 * GIB, "usage": 12 * GIB, "shared": 1 * GIB}
        w = _worker_with(monkeypatch, r)
        stopped = []
        w._budget_watch = type("W", (), {"stop": lambda self: stopped.append(1)})()
        w.close()
        assert stopped == [1] and w._budget_tracker is None


class _DropBackend(_MoeBackend):
    """A backend whose live context says another program lowered its video
    memory budget: *evicted* bytes moved out with ``evicted_by``
    ``"budget_drop"``, and ``budget_dropped`` / ``budget_short`` as given."""

    def __init__(self, dropped=True, short=False, by_drop=True):
        super().__init__(budget=20000 * MIB)
        self.dropped, self.short, self.by_drop = dropped, short, by_drop
        self.refreshed = 0

    def refresh_live_context(self):
        self.refreshed += 1

    @property
    def live_context(self):
        live = super().live_context
        if live["evicted"] and self.by_drop:
            live["evicted_by"] = "budget_drop"
        if self.dropped:
            live["budget_dropped"] = True
        if self.short:
            live["budget_short"] = True
        return live


class TestTheServer:
    def test_a_push_out_by_another_program_is_never_reloaded_and_said_once(self):
        backend = _DropBackend(short=True)
        backend.evicted = 2 * GIB
        engine = _engine(backend, busy=1)
        said = []
        assert _move(engine, 16000, said) is engine
        backend.short = False
        assert _move(engine, 16000, said) is engine
        assert backend.loads == 0 and backend.refreshed >= 2
        codes = [status_code_of(s) for s in said]
        assert codes == ["vram_taken"]
        assert said[0].args == {"mib": "2,048"}
        assert backend.vram_margin_reported == LEARNED

    def test_a_later_drop_is_said_again(self):
        backend = _DropBackend(short=True)
        backend.evicted = 2 * GIB
        engine = _engine(backend, busy=1)
        said = []
        _move(engine, 16000, said)
        backend.dropped, backend.short, backend.evicted = False, False, 0
        _move(engine, 16000, said)
        backend.dropped, backend.short, backend.evicted = True, True, 2 * GIB
        _move(engine, 16000, said)
        assert [status_code_of(s) for s in said] == ["vram_taken", "vram_taken"]

    def test_a_context_push_out_during_a_drop_is_not_reloaded(self):
        backend = _DropBackend(by_drop=False)
        backend.evicted = 2 * GIB
        engine = _engine(backend, busy=1)
        said = []
        _move(engine, 16000, said)
        assert backend.loads == 0 and said == []

    def test_a_drop_holds_the_placement(self):
        backend = _DropBackend(short=True)
        backend.budget = 8000 * MIB
        engine = _engine(backend, busy=1)
        said = []
        assert _move(engine, 16000, said) is engine
        assert backend.loads == 0 and backend.effective_n_cpu_moe == 29
        assert said == []

    def test_with_no_drop_a_context_push_out_reloads_as_before(self):
        backend = _DropBackend(dropped=False, by_drop=False)
        backend.evicted = 2 * GIB
        engine = _engine(backend, busy=1)
        said = []
        _move(engine, 16000, said)
        assert backend.loads == 1
        codes = {status_code_of(s) for s in said}
        assert codes & {"evicted_reload", "evicted_reload_timed"}


@pytest.mark.parametrize("live", [{"budget_dropped": True}, {"budget_short": True},
                                  {"evicted_by": "budget_drop"}],
                         ids=["dropped", "short", "evicted-by-drop"])
def test_a_video_memory_death_during_a_budget_drop_learns_nothing(tmp_path, monkeypatch,
                                                                   caplog, live):
    import logging
    from tests.test_load_budget_sizing import _died
    with caplog.at_level(logging.INFO, logger="localm"):
        b = _died(tmp_path, monkeypatch, True,
                  fault_text="ggml: hipErrorOutOfMemory: out of memory", **live)
    assert b.vram_margin is None
    assert [m for m in caplog.messages if "another program held video memory" in m]


class _FakeKernel32:
    """WaitForSingleObject that signals the event *signals* times, then times out."""

    def __init__(self, signals):
        self.signals = signals

    def WaitForSingleObject(self, handle, ms):  # noqa: N802
        if self.signals > 0:
            self.signals -= 1
            return 0
        threading.Event().wait(ms / 1000)
        return 258


def test_the_watch_calls_back_on_each_signal_and_stops(monkeypatch):
    hits = []
    done = threading.Event()

    def on_change():
        hits.append(1)
        if len(hits) == 2:
            done.set()

    watch = gpu_usage.BudgetWatch(on_change, poll_seconds=0.01)
    kernel = _FakeKernel32(2)
    monkeypatch.setattr("sys.platform", "win32")
    monkeypatch.setattr(watch, "_kernel32", lambda: kernel)
    monkeypatch.setattr(watch, "_open", lambda: watch._adapters.append(("a", 1)))
    closed = []
    monkeypatch.setattr(watch, "_close", lambda: closed.append(1))
    assert watch.start() is True
    assert done.wait(5)
    watch.stop()
    assert len(hits) == 2 and closed == [1] and watch._thread is None


def test_the_watch_does_not_start_off_windows(monkeypatch):
    monkeypatch.setattr("sys.platform", "linux")
    assert gpu_usage.BudgetWatch(lambda: None).start() is False


def test_the_new_status_is_a_warning():
    from localm.inference.protocol import WARN_STATUS_CODES
    assert "vram_taken" in WARN_STATUS_CODES
