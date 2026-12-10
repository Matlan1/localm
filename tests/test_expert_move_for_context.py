# SPDX-License-Identifier: AGPL-3.0-or-later
"""On a Mixture-of-Experts model whose placement is automatic, a request whose
context would not fit the free VRAM its worker reports
reloads the model with the routed experts of more layers in system RAM, so the
KV cache stays in VRAM. A configured n_cpu_moe is never changed. A reload that
still does not fit is not repeated.

Driven through the real chat route and switch_engine with a backend stand-in
that reports its worker's free VRAM the way GgufWorker.live_context does."""

import asyncio

import pytest
from fastapi.testclient import TestClient

from localm.inference import http_server as hs
from localm.inference.http_server import create_app
from tests.test_context_capacity_guard import _SKIP_ROLE_NUDGE_SYSTEM, _EngineWithBackend
from tests.test_context_window_growth import _GrowableBackend

MIB = 1024 ** 2
LEARNED = 256 * MIB
PER_TOKEN = 98304
LAYER = 474 * MIB
LAYERS = 48


class _MoeBackend(_GrowableBackend):
    """A MoE backend whose worker usage is its GPU weights (falling by one
    expert layer per n_cpu_moe step) plus its KV cache; a load applies the
    ``moe_cpu_floor`` the way the automatic placement does."""

    model_path = "moe.gguf"

    def __init__(self, *, capacity=65536, n_ctx=20480, loaded_moe=29, budget=14200 * MIB,
                 configured=0, base=12000 * MIB):
        super().__init__(capacity)
        self.n_cpu_moe = configured
        self.effective_n_cpu_moe = configured or loaded_moe
        self.moe_cpu_floor = 0
        self.live_n_ctx = n_ctx
        self.budget = budget
        self.base = base
        self.evicted = 0
        self.vram_margin_reported = LEARNED
        self.compute_live = 0
        self.compute_by_window = {}
        self.compute_asked = []

    ram_available = 64 * 1024 * MIB
    _DEFAULT_GPU_LAYERS = 99
    effective_gpu_layers = 99

    def _moe_expert_bytes_by_layer(self):
        return {i: LAYER for i in range(LAYERS)}

    def _mmap_byte_counts(self, gpu_layers, on_gpu, n_cpu_moe):
        host = 1024 * MIB + n_cpu_moe * LAYER
        return host, host, n_cpu_moe > 0

    def _ram_reading(self):
        return 64 * 1024 * MIB, self.ram_available

    def _trades_experts_for_context(self):
        return self.n_cpu_moe <= 0

    def compute_buffers(self, windows):
        self.compute_asked.append(list(windows))
        return {w: self.compute_by_window[w] for w in windows if w in self.compute_by_window}

    def load(self):
        super().load()
        if self._trades_experts_for_context():
            self.effective_n_cpu_moe = max(self.effective_n_cpu_moe, self.moe_cpu_floor)
        if self.ctx_reserve:
            self.live_n_ctx = max(self.live_n_ctx, self.ctx_reserve)
        self.evicted = 0

    @property
    def live_context(self):
        usage = (self.base - (self.effective_n_cpu_moe - 29) * LAYER
                 + self.live_n_ctx * PER_TOKEN)
        return {"n_ctx": self.live_n_ctx, "kv_in_vram": True, "kv_per_token": PER_TOKEN,
                "vram_free": self.budget - usage, "compute_live": self.compute_live,
                "evicted": self.evicted, "vram_margin": self.vram_margin_reported}


@pytest.fixture(autouse=True)
def _clean_registries():
    yield
    for d in (hs._engines, hs._engines_lru, hs._inference_sems, hs._requested_context,
              hs._load_seconds, hs._eviction_reloads):
        d.clear()


def _engine(backend, busy=0):
    engine = _EngineWithBackend(backend)
    engine.active_requests = busy
    return engine


def _free(backend):
    return backend.live_context["vram_free"]


AHEAD = 24576 + hs._CONTEXT_GROW_STEP


def _plan_floor(backend, window=AHEAD):
    """The n_cpu_moe whose freed expert layers cover the KV growth of *window*
    over the live 20480-token context, beyond the free VRAM."""
    grown = max(0, backend.compute_by_window.get(window, 0) - backend.compute_live)
    short = (window - 20480) * PER_TOKEN + grown - _free(backend)
    return 29 + -(-short // LAYER)


class TestThePlan:
    def test_a_window_within_the_free_vram_needs_no_move(self):
        backend = _MoeBackend(budget=20000 * MIB)
        assert hs.expert_move_plan(_engine(backend), 24000) is None

    def test_a_charge_equal_to_the_free_vram_needs_no_move_and_one_byte_more_does(self):
        backend = _MoeBackend()
        engine = _engine(backend)
        charge = (24576 - 20480) * PER_TOKEN
        backend.budget = (backend.base - (backend.effective_n_cpu_moe - 29) * LAYER
                          + backend.live_n_ctx * PER_TOKEN) + charge
        assert hs.expert_move_plan(engine, 24000) is None
        backend.budget -= 1
        plan = hs.expert_move_plan(engine, 24000)
        assert plan is not None and plan.floor is not None

    def test_the_measured_compute_buffer_of_the_target_is_part_of_the_charge(self):
        backend = _MoeBackend()
        engine = _engine(backend)
        charge = (24576 - 20480) * PER_TOKEN
        backend.budget = (backend.base - (backend.effective_n_cpu_moe - 29) * LAYER
                          + backend.live_n_ctx * PER_TOKEN) + charge
        assert hs.expert_move_plan(engine, 24000) is None
        backend.compute_live = 1400 * MIB
        backend.compute_by_window = {24576: 1400 * MIB + 300 * MIB,
                                     24576 + hs._CONTEXT_GROW_STEP: 1400 * MIB + 330 * MIB}
        plan = hs.expert_move_plan(engine, 24000)
        assert plan is not None
        assert backend.compute_asked[-1] == [24576, 24576 + hs._CONTEXT_GROW_STEP]
        assert plan.floor == _plan_floor(backend, window=24576 + hs._CONTEXT_GROW_STEP)

    def test_a_window_the_worker_cannot_measure_is_charged_its_kv_alone(self):
        backend = _MoeBackend()
        backend.compute_live = 1400 * MIB
        plan = hs.expert_move_plan(_engine(backend), 24000)
        assert plan.floor == _plan_floor(backend)

    def test_a_busy_worker_never_yields_a_kv_alone_plan(self):
        backend = _MoeBackend()
        assert hs.expert_move_plan(_engine(backend), 24000) is not None
        backend.compute_buffers = lambda windows: None
        assert hs.expert_move_plan(_engine(backend), 24000) is None

    def test_a_measurement_that_raises_plans_nothing(self):
        backend = _MoeBackend()

        def boom(windows):
            raise RuntimeError("worker gone")
        backend.compute_buffers = boom
        assert hs.expert_move_plan(_engine(backend), 24000) is None

    def test_a_backend_that_cannot_measure_is_charged_its_kv_alone(self):
        backend = _MoeBackend()
        backend.compute_buffers = None
        plan = hs.expert_move_plan(_engine(backend), 24000)
        assert plan.floor == _plan_floor(backend)

    def test_the_plan_names_the_window_its_floor_was_sized_for(self):
        plan = hs.expert_move_plan(_engine(_MoeBackend()), 24000)
        assert plan.target == 24576 and plan.window == 24576 + hs._CONTEXT_GROW_STEP

    def test_a_window_past_the_free_vram_moves_the_fewest_layers_that_cover_it(self):
        backend = _MoeBackend()
        engine = _engine(backend)
        plan = hs.expert_move_plan(engine, 24000)
        assert plan.target == 24576
        assert plan.floor == _plan_floor(backend)
        assert plan.configured == 0

    def test_a_configured_n_cpu_moe_gets_no_floor_and_is_named(self):
        plan = hs.expert_move_plan(_engine(_MoeBackend(configured=20)), 24000)
        assert plan.floor is None and plan.configured == 20

    def test_no_move_when_every_expert_layer_does_not_cover_it(self):
        backend = _MoeBackend(loaded_moe=47)
        assert hs.expert_move_plan(_engine(backend), 65536) is None

    def test_the_plan_reads_the_free_vram_now_not_a_lower_one_read_before(self):
        backend = _MoeBackend(budget=14200 * MIB)
        engine = _engine(backend)
        assert hs.expert_move_plan(engine, 24000) is not None
        backend.budget = 20000 * MIB
        assert hs.expert_move_plan(engine, 24000) is None

    def test_a_move_is_planned_whatever_ram_is_available(self):
        backend = _MoeBackend()
        engine = _engine(backend)
        backend.ram_available = 1 * MIB
        plan = hs.expert_move_plan(engine, 24000)
        assert plan is not None and plan.floor == _plan_floor(backend)

    def test_no_report_of_the_free_vram_plans_nothing(self):
        class _NoBudget(_MoeBackend):
            live_context = {"n_ctx": 20480, "kv_in_vram": True, "kv_per_token": PER_TOKEN}
        assert hs.expert_move_plan(_engine(_NoBudget()), 32768) is None


def _move(engine, tokens, said):
    hs._engines["m"] = engine
    hs._engines_lru.append("m")

    async def _go():
        return await hs.move_experts_for_context(engine, tokens, on_status=said.append)

    from unittest.mock import patch
    with patch("localm.config.load_registry", return_value={}), \
            patch("localm.model_manager.get_model_info", return_value=None):
        return asyncio.run(_go())


class TestTheMove:
    def test_the_model_reloads_with_more_experts_in_ram_and_the_kv_cache_fits(self):
        backend = _MoeBackend()
        engine = _engine(backend, busy=1)
        said = []
        answering = _move(engine, 24000, said)
        assert answering is engine and backend.loads == 1
        assert backend.effective_n_cpu_moe > 29
        assert backend.ctx_reserve == 24576
        assert hs.expert_move_plan(engine, 24000) is None
        moved = [s for s in said if getattr(s, "code", None) == "moving_experts"]
        assert len(moved) == 1
        assert moved[0].args == {"layers": str(backend.effective_n_cpu_moe - 29),
                                 "tokens": "24,576"}

    def test_the_move_says_how_long_the_last_load_took_and_nothing_replaces_it(self):
        backend = _MoeBackend()
        engine = _engine(backend, busy=1)
        hs._record_load_seconds(engine, 61.6)
        said = []
        _move(engine, 24000, said)
        codes = [getattr(s, "code", None) for s in said]
        assert codes.count("moving_experts_timed") == 1
        timed = said[codes.index("moving_experts_timed")]
        assert timed.args["seconds"] == "62" and timed.endswith("took 62 s")
        assert hs.GROWING_CONTEXT_STATUS not in said

    def test_the_check_after_the_reload_judges_the_window_the_floor_was_sized_for(self):
        from unittest.mock import patch
        backend = _MoeBackend()
        engine = _engine(backend, busy=1)
        asked = []
        real = hs.expert_move_plan

        def spy(eng, tokens):
            asked.append(tokens)
            return real(eng, tokens)
        with patch.object(hs, "expert_move_plan", spy):
            _move(engine, 24000, [])
        assert asked == [24000, 24576 + hs._CONTEXT_GROW_STEP]

    def test_the_reload_records_its_own_load_time(self):
        backend = _MoeBackend()
        engine = _engine(backend, busy=1)
        _move(engine, 24000, [])
        assert hs._last_load_seconds(engine) is not None

    def test_a_model_whose_memory_was_pushed_out_is_reloaded_and_says_so(self):
        backend = _MoeBackend(budget=20000 * MIB)
        backend.evicted = 1600 * MIB
        engine = _engine(backend, busy=1)
        hs._record_load_seconds(engine, 40.2)
        said = []
        answering = _move(engine, 16000, said)
        assert answering is engine and backend.loads == 1
        assert engine.live_context["evicted"] == 0
        reload = [s for s in said if getattr(s, "code", None) == "evicted_reload_timed"]
        assert len(reload) == 1
        assert reload[0].args == {"mib": "1,600", "seconds": "40"}
        assert hs.GROWING_CONTEXT_STATUS not in said

    def test_a_model_held_by_another_request_is_not_reloaded_for_a_push_out(self):
        backend = _MoeBackend(budget=20000 * MIB)
        backend.evicted = 1600 * MIB
        engine = _engine(backend, busy=2)
        said = []
        assert _move(engine, 16000, said) is engine
        assert backend.loads == 0 and said == []

    def test_a_push_out_reload_is_made_whatever_ram_is_available(self):
        backend = _MoeBackend(budget=20000 * MIB)
        backend.evicted = 1600 * MIB
        backend.ram_available = 1 * MIB
        engine = _engine(backend, busy=1)
        said = []
        _move(engine, 16000, said)
        assert backend.loads == 1 and not getattr(engine, "eviction_reload_failed", False)
        assert [s for s in said if "evicted" in str(getattr(s, "code", ""))]

    def test_push_out_reloads_stop_at_the_cap_and_say_so(self, caplog):
        import logging
        backend = _MoeBackend(budget=20000 * MIB)
        engine = _engine(backend, busy=1)
        for _ in range(hs._EVICTION_RELOADS_MAX):
            backend.evicted = 1600 * MIB
            _move(engine, 16000, [])
        assert backend.loads == hs._EVICTION_RELOADS_MAX
        backend.evicted = 1600 * MIB
        with caplog.at_level(logging.WARNING, logger="localm"):
            _move(engine, 16000, [])
        assert backend.loads == hs._EVICTION_RELOADS_MAX
        assert engine.eviction_reload_failed is True
        assert [r for r in caplog.records if "not reloading it again" in r.getMessage()]

    def test_a_push_out_reload_refused_as_busy_is_not_counted(self, monkeypatch):
        from localm.inference.load_lease import LoadBusyError
        backend = _MoeBackend(budget=20000 * MIB)
        engine = _engine(backend, busy=1)
        backend.evicted = 1600 * MIB

        async def _busy(*a, **k):
            raise LoadBusyError("another model is loading")
        monkeypatch.setattr(hs, "switch_engine", _busy)
        for _ in range(hs._EVICTION_RELOADS_MAX + 1):
            assert _move(engine, 16000, []) is engine
        assert hs._eviction_reloads_left(engine) is True
        assert getattr(engine, "eviction_reload_failed", False) is False

    @staticmethod
    def _busy_after_unload(monkeypatch, engine):
        """switch_engine that unloads and unregisters *engine*, then refuses
        the reload as busy, once; later calls run the real switch_engine."""
        from localm.inference.load_lease import LoadBusyError
        real, calls = hs.switch_engine, []

        async def _switch(*a, **k):
            calls.append(k)
            if len(calls) == 1:
                hs._engines.pop("m", None)
                engine.unload()
                raise LoadBusyError("another model is loading")
            return await real(*a, **k)
        monkeypatch.setattr(hs, "switch_engine", _switch)
        return calls

    def test_an_expert_move_refused_as_busy_after_the_unload_loads_the_model_again(
            self, monkeypatch):
        backend = _MoeBackend()
        engine = _engine(backend, busy=1)
        calls = self._busy_after_unload(monkeypatch, engine)
        answering = _move(engine, 24000, [])
        assert len(calls) == 2 and "reserve_ctx" not in calls[1]
        assert hs._engines.get("m") is answering and answering.loaded
        assert getattr(answering, "expert_move_failed", None) is None
        assert backend.moe_cpu_floor == 0

    def test_a_push_out_reload_refused_as_busy_after_the_unload_loads_the_model_again(
            self, monkeypatch):
        backend = _MoeBackend(budget=20000 * MIB)
        backend.evicted = 1600 * MIB
        engine = _engine(backend, busy=1)
        calls = self._busy_after_unload(monkeypatch, engine)
        answering = _move(engine, 16000, [])
        assert len(calls) == 2
        assert hs._engines.get("m") is answering and answering.loaded
        assert getattr(answering, "eviction_reload_failed", False) is False
        assert hs._eviction_reloads_left(answering) is True

    def test_a_clean_reply_after_a_push_out_reload_resets_the_cap(self):
        backend = _MoeBackend(budget=20000 * MIB)
        backend.replies_done = 0
        engine = _engine(backend, busy=1)
        for _ in range(hs._EVICTION_RELOADS_MAX):
            backend.evicted = 1600 * MIB
            _move(engine, 16000, [])
        assert hs._eviction_reloads_left(engine) is False
        backend.evicted = 1600 * MIB
        _move(engine, 16000, [])
        assert engine.eviction_reload_failed is True
        backend.evicted = 0
        backend.replies_done += 1
        _move(engine, 16000, [])
        assert hs._eviction_reloads_left(engine) is True
        assert engine.eviction_reload_failed is False
        backend.evicted = 1600 * MIB
        loads = backend.loads
        _move(engine, 16000, [])
        assert backend.loads == loads + 1

    def test_a_reply_that_was_pushed_out_again_does_not_reset_the_cap(self):
        backend = _MoeBackend(budget=20000 * MIB)
        backend.replies_done = 0
        engine = _engine(backend, busy=1)
        for _ in range(hs._EVICTION_RELOADS_MAX):
            backend.evicted = 1600 * MIB
            _move(engine, 16000, [])
        backend.replies_done += 1
        backend.evicted = 1600 * MIB
        _move(engine, 16000, [])
        assert hs._eviction_reloads_left(engine) is False

    def test_a_failed_reload_for_a_push_out_is_not_repeated(self):
        backend = _MoeBackend(budget=20000 * MIB)
        backend.evicted = 1600 * MIB
        original = _MoeBackend.load
        calls = []

        def _load_failing_once(self=backend):
            calls.append(1)
            if len(calls) == 1:
                raise RuntimeError("load failed")
            original(self)
        backend.load = _load_failing_once
        engine = _engine(backend, busy=1)
        _move(engine, 16000, [])
        assert engine.eviction_reload_failed is True
        assert hs._eviction_reload_due(engine) is False

    def test_after_failed_push_out_reloads_a_clean_reply_brings_recovery_back(self):
        backend = _MoeBackend(budget=20000 * MIB)
        backend.replies_done = 0
        original = _MoeBackend.load
        fails = []

        def _load_failing(self=backend):
            if fails:
                fails.pop()
                raise RuntimeError("load failed")
            original(self)
        backend.load = _load_failing
        engine = _engine(backend, busy=1)
        for _ in range(3):
            fails.append(1)
            backend.evicted = 1600 * MIB
            _move(engine, 16000, [])
            assert not fails and engine.eviction_reload_failed is True
            assert hs._eviction_reload_due(engine) is False
            backend.replies_done += 1
            _move(engine, 16000, [])
            assert engine.eviction_reload_failed is False
        backend.evicted = 1600 * MIB
        loads = backend.loads
        _move(engine, 16000, [])
        assert backend.loads == loads + 1, "recovery works again after the clean reply"
        assert backend.evicted == 0

    def test_a_request_needing_half_the_moved_for_window_sets_the_floor_back(self, caplog):
        import logging
        backend = _MoeBackend()
        engine = _engine(backend, busy=1)
        _move(engine, 24000, [])
        floor = backend.moe_cpu_floor
        assert floor > 29 and engine.moe_floor_window == 24576
        _move(engine, 12289, [])
        assert backend.moe_cpu_floor == floor
        with caplog.at_level(logging.INFO, logger="localm"):
            _move(engine, 12288, [])
        assert backend.moe_cpu_floor == 0 and engine.moe_floor_window is None
        assert backend.effective_n_cpu_moe == floor, "the loaded placement stays"
        assert [r for r in caplog.records if "places them as before" in r.getMessage()]

    def test_another_request_mid_stream_keeps_the_placement(self):
        backend = _MoeBackend()
        engine = _engine(backend, busy=2)
        said = []
        assert _move(engine, 24000, said) is engine
        assert backend.loads == 0 and backend.effective_n_cpu_moe == 29
        assert backend.moe_cpu_floor == 0
        assert said == []

    def test_a_reload_that_still_does_not_fit_is_not_repeated(self):
        backend = _MoeBackend()
        original = _MoeBackend.load

        def _load_ignoring_the_floor(self=backend):
            floor, self.moe_cpu_floor = self.moe_cpu_floor, 0
            original(self)
            self.moe_cpu_floor = floor
        backend.load = _load_ignoring_the_floor
        engine = _engine(backend, busy=1)
        _move(engine, 24000, [])
        assert backend.loads == 1
        assert engine.expert_move_failed == 24576
        assert backend.moe_cpu_floor == 0, "the floor of a move that did not help is set back"
        said = []
        _move(engine, 24000, said)
        assert backend.loads == 1, "no second reload for the same window"
        assert said == []

    def test_a_configured_n_cpu_moe_is_never_changed_and_is_named_once(self):
        backend = _MoeBackend(configured=20)
        engine = _engine(backend, busy=1)
        said = []
        _move(engine, 24000, said)
        _move(engine, 24000, said)
        assert backend.loads == 0
        assert backend.n_cpu_moe == 20 and backend.moe_cpu_floor == 0
        named = [s for s in said if getattr(s, "code", None) == "kv_in_ram_moe_set"]
        assert len(named) == 1
        assert named[0].args == {"n_cpu_moe": "20", "tokens": "24,576"}


class TestThroughTheChatRoute:
    def test_a_request_past_the_free_vram_is_answered_after_the_move(self):
        backend = _MoeBackend(n_ctx=100, capacity=65536, base=14000 * MIB,
                              budget=14000 * MIB + 150 * PER_TOKEN)
        client = TestClient(create_app(_EngineWithBackend(backend)))
        resp = client.post("/v1/chat/completions", json={
            "model": "test-cap-model", "stream": False,
            "messages": [_SKIP_ROLE_NUDGE_SYSTEM, {"role": "user", "content": "x" * 300}]})
        assert resp.status_code == 200, resp.text
        assert resp.json()["choices"][0]["message"]["content"] == "Hello world!"
        assert backend.loads == 1
        assert backend.effective_n_cpu_moe > 29


class TestDue:
    def test_a_floor_above_the_loaded_placement_is_due(self):
        backend = _MoeBackend(capacity=65536)
        engine = _engine(backend)
        assert hs._context_grow_due(engine, 1000) is False
        backend.moe_cpu_floor = 31
        assert hs._context_grow_due(engine, 1000) is True
        backend.effective_n_cpu_moe = 31
        assert hs._context_grow_due(engine, 1000) is False

    def test_reserve_experts_reaches_the_rebuilt_backend(self):
        from localm.inference.engine import Engine
        engine = Engine.__new__(Engine)
        engine._backend_args = {"moe_cpu_floor": None}
        engine._backend = _MoeBackend()
        engine.reserve_experts(33)
        assert engine._backend_args["moe_cpu_floor"] == 33
        assert engine._backend.moe_cpu_floor == 33
        assert engine._backend_fresh is False


class TestThePlacementFloor:
    """GgufBackend._apply_moe_cpu_floor raises an automatic placement's
    n_cpu_moe to the reserved floor and leaves every other placement alone."""

    def _backend(self, tmp_path, n_cpu_moe=0, floor=31):
        from localm.inference.backends.gguf import GgufBackend
        f = tmp_path / "model.gguf"
        f.write_bytes(b"\0" * 4096)
        b = GgufBackend(str(f), n_gpu_layers=99, n_cpu_moe=n_cpu_moe, moe_cpu_floor=floor)
        b.n_gpu_layers_auto = True
        b._moe_expert_bytes_by_layer = lambda: {i: LAYER for i in range(LAYERS)}
        b._gpu_split_configured = lambda: False
        return b

    def _budget(self, layers=99, moe=29):
        from localm.inference.backends.llamacpp._sizing import _AutoLayerBudget
        return _AutoLayerBudget(layers, 1, 2, 3, 4, 5, 1, moe_cpu_layers=moe)

    def test_an_automatic_placement_keeps_at_least_the_floor(self, tmp_path):
        assert self._backend(tmp_path)._apply_moe_cpu_floor(self._budget()).moe_cpu_layers == 31

    def test_a_placement_already_past_the_floor_is_kept(self, tmp_path):
        b = self._backend(tmp_path, floor=20)
        assert b._apply_moe_cpu_floor(self._budget()).moe_cpu_layers == 29

    def test_the_floor_stops_at_the_expert_layers(self, tmp_path):
        b = self._backend(tmp_path, floor=99)
        assert b._apply_moe_cpu_floor(self._budget()).moe_cpu_layers == LAYERS

    def test_a_configured_n_cpu_moe_is_not_raised(self, tmp_path):
        b = self._backend(tmp_path, n_cpu_moe=20)
        assert b._apply_moe_cpu_floor(self._budget(moe=20)).moe_cpu_layers == 20

    def test_a_placement_with_layers_off_the_gpu_is_not_raised(self, tmp_path):
        b = self._backend(tmp_path)
        assert b._apply_moe_cpu_floor(self._budget(layers=40, moe=48)).moe_cpu_layers == 48

    def test_the_floor_reaches_the_effective_n_cpu_moe(self, tmp_path):
        from unittest.mock import patch
        b = self._backend(tmp_path)
        with patch.object(type(b), "_plan_gpu_placement", return_value=None), \
             patch.object(type(b), "_auto_gpu_layers_budget", return_value=self._budget()), \
             patch.object(type(b), "_cached_layer_count", return_value=LAYERS):
            b._effective_gpu_layers()
        assert b.effective_n_cpu_moe == 31


class TestTheWorkerReport:
    def test_the_live_context_carries_the_free_vram_and_kv_bytes(self):
        from types import SimpleNamespace
        from unittest.mock import patch

        from localm.inference.backends.llamacpp._worker import GgufWorker
        w = GgufWorker.__new__(GgufWorker)
        w.effective_gpu_layers = 99
        w.n_gpu_layers = 99
        w.n_ctx_grow = 4096
        w._llm = SimpleNamespace(_ctx_ptr=1, _ctx_capacity=20480, _offload_kqv=True,
                                 compute_buffer_bytes=lambda: 1400 * MIB)
        with patch.object(GgufWorker, "_ctx_grow_charge", return_value=(0, PER_TOKEN, False)), \
             patch.object(GgufWorker, "_free_vram_bytes", classmethod(lambda cls: 700 * MIB)), \
             patch("localm.gpu_usage.process_vram_budget",
                   return_value=(14200 * MIB, 13900 * MIB)):
            live = w.live_context
        from localm.inference.backends.llamacpp._sizing import VRAM_MARGIN_BYTES
        assert live == {"n_ctx": 20480, "kv_in_vram": True, "kv_per_token": PER_TOKEN,
                        "vram_free": 700 * MIB, "compute_live": 1400 * MIB,
                        "vram_budget": 14200 * MIB, "vram_usage": 13900 * MIB,
                        "vram_margin": VRAM_MARGIN_BYTES, "evicted": 0, "ctx_grow": 4096,
                        "vram_ctx": 20480 + (300 * MIB - VRAM_MARGIN_BYTES) // PER_TOKEN}

    def test_no_budget_reading_leaves_the_budget_out(self):
        from types import SimpleNamespace
        from unittest.mock import patch

        from localm.inference.backends.llamacpp._worker import GgufWorker
        w = GgufWorker.__new__(GgufWorker)
        w.effective_gpu_layers = 99
        w.n_gpu_layers = 99
        w.n_ctx_grow = 4096
        w._llm = SimpleNamespace(_ctx_ptr=1, _ctx_capacity=20480, _offload_kqv=True)
        with patch.object(GgufWorker, "_ctx_grow_charge", return_value=(0, PER_TOKEN, False)), \
             patch.object(GgufWorker, "_free_vram_bytes", classmethod(lambda cls: None)), \
             patch("localm.gpu_usage.process_vram_budget", return_value=None):
            live = w.live_context
        assert "vram_budget" not in live and "vram_free" not in live
        assert live["kv_per_token"] == PER_TOKEN

    def test_a_context_that_logged_no_compute_buffer_leaves_it_out(self):
        from types import SimpleNamespace
        from unittest.mock import patch

        from localm.inference.backends.llamacpp._worker import GgufWorker
        w = GgufWorker.__new__(GgufWorker)
        w.effective_gpu_layers = 99
        w.n_gpu_layers = 99
        w.n_ctx_grow = 4096
        w._llm = SimpleNamespace(_ctx_ptr=1, _ctx_capacity=20480, _offload_kqv=True,
                                 compute_buffer_bytes=lambda: None)
        with patch.object(GgufWorker, "_ctx_grow_charge", return_value=(0, PER_TOKEN, False)), \
             patch.object(GgufWorker, "_free_vram_bytes", classmethod(lambda cls: 700 * MIB)), \
             patch("localm.gpu_usage.process_vram_budget", return_value=None):
            live = w.live_context
        assert "compute_live" not in live and live["vram_free"] == 700 * MIB

    def test_the_worker_measures_each_window_and_leaves_an_unmeasurable_one_out(self):
        from types import SimpleNamespace

        from localm.inference.backends.llamacpp._worker import GgufWorker
        w = GgufWorker.__new__(GgufWorker)
        sizes = {24576: 1500 * MIB, 28672: 1530 * MIB}
        w._llm = SimpleNamespace(measure_compute_buffer=lambda n: sizes.get(n))
        assert w.compute_buffers([24576, 28672, 32768]) == sizes

    def test_a_loaded_backend_asks_its_worker_and_a_busy_or_unloaded_one_answers_none(self):
        from unittest.mock import MagicMock

        from localm.inference.backends.gguf import GgufBackend
        from localm.inference.backends.llamacpp._runner import RunnerBusy
        b = GgufBackend.__new__(GgufBackend)
        b._loaded = True
        b._runner = MagicMock()
        b._runner.compute_buffers.return_value = {24576: 5}
        assert b.compute_buffers([24576]) == {24576: 5}
        b._runner.compute_buffers.side_effect = RunnerBusy()
        assert b.compute_buffers([24576]) is None
        b._runner = None
        assert b.compute_buffers([24576]) is None


@pytest.mark.parametrize("status", [
    lambda p: p.moving_experts_status(5, 24576, 61.6),
    lambda p: p.evicted_reload_status(1600),
    lambda p: p.evicted_reload_status(1600, 40.2)])
def test_the_reload_statuses_are_warnings_a_stream_keeps(status):
    from localm.inference import protocol
    assert protocol.is_warn_status(status(protocol))


class TestTheMoveLooksOneStepAhead:
    def _floor(self, backend, window):
        short = (window - 20480) * PER_TOKEN - _free(backend)
        return 29 + -(-short // LAYER)

    def test_a_move_covers_the_next_grow_step_too(self):
        backend = _MoeBackend()
        plan = hs.expert_move_plan(_engine(backend), 24000)
        assert plan.target == 24576
        assert plan.floor == self._floor(backend, 24576 + hs._CONTEXT_GROW_STEP)
        assert plan.floor > self._floor(backend, 24576)

    def test_the_step_ahead_stops_at_the_capacity(self):
        backend = _MoeBackend(capacity=24576)
        plan = hs.expert_move_plan(_engine(backend), 24000)
        assert plan.floor == self._floor(backend, 24576)

    def test_low_ram_still_plans_the_step_ahead(self):
        backend = _MoeBackend()
        ahead = self._floor(backend, 28672)
        backend.ram_available = 1 * MIB
        plan = hs.expert_move_plan(_engine(backend), 24000)
        assert plan is not None and plan.floor == ahead
