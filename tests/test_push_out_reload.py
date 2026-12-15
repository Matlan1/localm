# SPDX-License-Identifier: AGPL-3.0-or-later
"""A resident model of which a context creation pushed memory out of VRAM is
reloaded at the size of its live context, at most a few times without a clean
reply between, and never while another request holds it. The worker reports
what the parent needs for that judgement.

Driven through http_server.fit_context_window and switch_engine with a backend
stand-in that reports its worker's live context the way
GgufWorker.live_context does."""

import asyncio

import pytest

from localm.inference import http_server as hs
from tests.test_context_capacity_guard import _EngineWithBackend
from tests.test_context_window_growth import _GrowableBackend

MIB = 1024 ** 2
LEARNED = 256 * MIB
PER_TOKEN = 98304
LAYER = 474 * MIB
LAYERS = 48


class _MoeBackend(_GrowableBackend):
    """A MoE backend whose worker usage is its GPU weights (falling by one
    expert layer per n_cpu_moe step) plus its KV cache."""

    model_path = "moe.gguf"

    def __init__(self, *, capacity=65536, n_ctx=20480, loaded_moe=29, budget=14200 * MIB,
                 configured=0, base=12000 * MIB):
        super().__init__(capacity)
        self.n_cpu_moe = configured
        self.effective_n_cpu_moe = configured or loaded_moe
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


def _move(engine, tokens, said):
    hs._engines["m"] = engine
    hs._engines_lru.append("m")

    async def _go():
        answering, _capacity = await hs.fit_context_window(
            engine, tokens, None, [], on_status=said.append)
        return answering

    from unittest.mock import patch
    with patch("localm.config.load_registry", return_value={}), \
            patch("localm.model_manager.get_model_info", return_value=None):
        return asyncio.run(_go())


class TestThePushOutReload:


    def test_the_push_out_reload_records_its_own_load_time(self):
        backend = _MoeBackend(budget=20000 * MIB)
        backend.evicted = 1600 * MIB
        engine = _engine(backend, busy=1)
        assert hs._last_load_seconds(engine) is None
        _move(engine, 16000, [])
        assert backend.loads == 1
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

    def test_a_push_out_reload_keeps_the_live_context_size_not_the_ceiling(self, monkeypatch):
        backend = _MoeBackend(capacity=196608, n_ctx=20480, budget=20000 * MIB)
        backend.evicted = 1600 * MIB
        engine = _engine(backend, busy=1)
        real, calls = hs.switch_engine, []

        async def _switch(*a, **k):
            calls.append(k)
            return await real(*a, **k)
        monkeypatch.setattr(hs, "switch_engine", _switch)
        _move(engine, 16000, [])
        assert [k.get("reserve_ctx") for k in calls] == [20480]
        assert backend.ctx_reserve == 20480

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
    lambda p: p.evicted_reload_status(1600),
    lambda p: p.evicted_reload_status(1600, 40.2)])
def test_the_reload_statuses_are_warnings_a_stream_keeps(status):
    from localm.inference import protocol
    assert protocol.is_warn_status(status(protocol))


