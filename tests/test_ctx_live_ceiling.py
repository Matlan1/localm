# SPDX-License-Identifier: AGPL-3.0-or-later
"""A loaded model's automatic context ceiling follows the memory available now:
the worker recomputes it with every live_context report and grows up to it, the
parent backend and the engine report it, and fixed windows keep their own."""

from types import SimpleNamespace

import pytest

from localm.inference.backends.llamacpp import _sizing
from localm.inference.backends.llamacpp._sizing import HOST_RAM_HEADROOM_BYTES

GIB = 1024 ** 3
LAYERS = 30
PER_TOKEN = LAYERS * 4096


def _kib(tokens):
    return (tokens // 1024) * 1024


@pytest.fixture
def ram(monkeypatch):
    state = {"available": 40 * GIB}
    monkeypatch.setattr("localm.sysstats.system_ram", lambda: (64 * GIB, state["available"]))
    monkeypatch.setattr(_sizing, "embedder_ctx_reservation_bytes", lambda: 0)
    return state


def _worker(tmp_path, *, gpu_layers=99, ctx_auto=True, window=16384, n_ctx=8192,
            offload_kqv=True, **llm):
    from localm.inference.backends.llamacpp._worker import GgufWorker
    w = GgufWorker.__new__(GgufWorker)
    w.model_path = str(tmp_path / "absent.gguf")
    w.n_ctx = 4096
    w.n_gpu_layers = gpu_layers
    w.effective_gpu_layers = gpu_layers
    w._gguf_kv_bpt = PER_TOKEN
    w._header_layer_count = LAYERS
    w.ctx_auto = ctx_auto
    w.ctx_vram_window = window
    w._llm = SimpleNamespace(_ctx_ptr=1, _ctx_capacity=n_ctx, _offload_kqv=offload_kqv,
                             _n_ctx_max=window, **llm)
    return w


def _spill(available, live_host=0):
    return _kib((available + live_host - HOST_RAM_HEADROOM_BYTES) // PER_TOKEN)


class TestLiveCeiling:
    def test_live_context_reports_the_ceiling_and_the_worker_grows_to_it(self, tmp_path, ram):
        w = _worker(tmp_path)
        live = w.live_context
        assert live["ctx_ceiling"] == _spill(40 * GIB) > 16384
        assert w._llm._n_ctx_max == live["ctx_ceiling"]

    def test_the_ceiling_drops_when_ram_is_taken_after_load(self, tmp_path, ram):
        w = _worker(tmp_path)
        high = w.live_context["ctx_ceiling"]
        ram["available"] = 6 * GIB
        low = w.live_context["ctx_ceiling"]
        assert low == _spill(6 * GIB) < high
        assert w._llm._n_ctx_max == low

    def test_the_live_kv_in_ram_counts_as_room(self, tmp_path, ram):
        ram["available"] = 4 * GIB
        w = _worker(tmp_path, n_ctx=20480, offload_kqv=False)
        assert w.live_context["ctx_ceiling"] == _spill(4 * GIB, 20480 * PER_TOKEN)

    def test_never_below_the_live_context_or_the_vram_window(self, tmp_path, ram):
        ram["available"] = 0
        w = _worker(tmp_path, n_ctx=8192, window=16384)
        assert w.live_context["ctx_ceiling"] == 16384
        w = _worker(tmp_path, n_ctx=24576, window=16384)
        assert w.live_context["ctx_ceiling"] == 24576

    def test_the_trained_window_caps_it(self, tmp_path, ram):
        w = _worker(tmp_path)
        w._trained_ctx_cache = 32768
        assert w.live_context["ctx_ceiling"] == 32768

    def test_ctx_auto_off_never_recomputes(self, tmp_path, ram):
        w = _worker(tmp_path, ctx_auto=False)
        live = w.live_context
        assert "ctx_ceiling" not in live
        assert w._llm._n_ctx_max == 16384

    def test_ram_unreadable_keeps_the_load_ceiling(self, tmp_path, ram):
        ram["available"] = None
        w = _worker(tmp_path)
        assert "ctx_ceiling" not in w.live_context
        assert w._llm._n_ctx_max == 16384

    @pytest.mark.parametrize("kind", ["is_diffusion", "is_encoder_decoder"])
    def test_fixed_windows_are_not_recomputed(self, tmp_path, ram, kind):
        w = _worker(tmp_path, **{kind: True})
        assert "ctx_ceiling" not in w.live_context

    def test_cpu_only_load_recomputes(self, tmp_path, ram):
        w = _worker(tmp_path, gpu_layers=0)
        assert w.live_context["ctx_ceiling"] == _spill(40 * GIB, 8192 * PER_TOKEN)


def _backend(runner_context, **attrs):
    from localm.inference.backends.gguf import GgufBackend
    b = GgufBackend.__new__(GgufBackend)
    b.effective_ctx_max = 16384
    b.live_context = None
    b.n_gpu_layers = 0
    b._runner = SimpleNamespace(live_context=lambda: runner_context)
    b._keep_vram_margin = lambda context: None
    for k, v in attrs.items():
        setattr(b, k, v)
    return b


class TestParent:
    def test_refresh_works_off_windows_and_cpu_only(self, monkeypatch):
        monkeypatch.setattr("sys.platform", "linux")
        b = _backend({"n_ctx": 8192, "ctx_ceiling": 98304})
        assert b.refresh_ctx_ceiling() == 98304
        assert b.effective_ctx_max == 98304
        assert b.live_context["ctx_ceiling"] == 98304

    def test_a_busy_worker_has_its_ceiling_recomputed_by_the_parent(self, tmp_path, ram):
        from localm.inference.backends.llamacpp._runner import RunnerBusy

        def busy():
            raise RunnerBusy("busy")
        b = _backend(None, ctx_auto=True, ctx_vram_window=16384, _gguf_kv_bpt=PER_TOKEN,
                     _header_layer_count=LAYERS, n_gpu_layers=99, effective_gpu_layers=99,
                     model_path=str(tmp_path / "absent.gguf"))
        b.live_context = {"n_ctx": 8192, "kv_in_vram": True}
        b._runner = SimpleNamespace(live_context=busy)
        assert b.refresh_ctx_ceiling() == _spill(40 * GIB) > 16384
        ram["available"] = 10 * GIB
        assert b.refresh_ctx_ceiling() == 16384

    def test_a_busy_worker_keeps_the_last_ceiling(self):
        from localm.inference.backends.llamacpp._runner import RunnerBusy

        def busy():
            raise RunnerBusy("busy")
        b = _backend(None)
        b._runner = SimpleNamespace(live_context=busy)
        assert b.refresh_ctx_ceiling() == 16384

    @pytest.mark.parametrize("attrs", [{"_diffusion_loaded": True}, {"encoder_decoder": True}])
    def test_fixed_windows_are_not_overwritten(self, attrs):
        b = _backend({"n_ctx": 512, "ctx_ceiling": 98304}, **attrs)
        b.refresh_ctx_ceiling()
        assert b.effective_ctx_max == 16384

    def test_a_reply_report_moves_the_ceiling(self):
        from localm.inference.backends.gguf import GgufBackend

        class _Runner:
            last_done = None

            def __init__(self, context):
                self.context = context

            def chat_stream(self, **_kwargs):
                yield "hi"
                self.last_done = {"finish_reason": "stop", "context": self.context}

        b = GgufBackend("absent.gguf", n_ctx=512)
        b._loaded = True
        b.effective_ctx_max = 16384
        b._runner = _Runner({"n_ctx": 8192, "ctx_ceiling": 65536})
        assert list(b.chat_stream([{"role": "user", "content": "hi"}], max_tokens=8)) == ["hi"]
        assert b.effective_ctx_max == 65536
        b._runner = _Runner({"n_ctx": 8192})
        list(b.chat_stream([{"role": "user", "content": "hi"}], max_tokens=8))
        assert b.effective_ctx_max == 65536

    def test_engine_refresh_reports_the_live_ceiling(self, monkeypatch):
        from localm.inference.engine import Engine
        monkeypatch.setattr(Engine, "loaded", property(lambda self: True))
        eng = Engine.__new__(Engine)
        eng._backend = _backend({"n_ctx": 8192, "ctx_ceiling": 131072})
        assert eng.context_capacity() == 16384
        assert eng.refresh_context_capacity() == 131072


class TestWorkerRequestStart:
    def test_each_request_recomputes_the_ceiling_first(self, tmp_path, ram):
        w = _worker(tmp_path)
        ram["available"] = 10 * GIB
        w._refresh_ctx_ceiling()
        assert w._llm._n_ctx_max == 16384
        ram["available"] = 40 * GIB
        assert w._refresh_ctx_ceiling() == _spill(40 * GIB)
        assert w._llm._n_ctx_max == _spill(40 * GIB)

    def test_chat_stream_refreshes_before_it_generates(self, tmp_path, ram):
        from unittest.mock import patch
        w = _worker(tmp_path)
        order = []
        with patch.object(type(w), "_refresh_ctx_ceiling",
                          side_effect=lambda: order.append("refresh")):
            gen = w.chat_stream([{"role": "user", "content": "hi"}], max_tokens=2)
            try:
                next(gen)
            except Exception:
                pass
        assert order[:1] == ["refresh"]

    def test_the_no_gpu_runtime_flag_reaches_the_worker(self):
        from localm.inference.backends.llamacpp._worker import GgufWorker
        assert GgufWorker("m.gguf", None, 512, 99, None, 512,
                          runtime_has_no_gpu=True).runtime_has_no_gpu is True
        assert GgufWorker("m.gguf", None, 512, 99, None, 512).runtime_has_no_gpu is False


MIB = 1024 ** 2
_PLACEMENT = [{"backend": "CPU_Mapped", "mib": 292.0, "is_ram": True},
              {"backend": "ROCm0", "mib": 4168.0, "is_ram": False}]


def _working_set(monkeypatch, rss, uss):
    import psutil
    full = SimpleNamespace(rss=rss, uss=uss)
    monkeypatch.setattr(psutil.Process, "memory_full_info", lambda self: full)


class TestMappedGpuWeights:
    def test_resident_mapped_pages_of_gpu_weights_count_as_room(self, tmp_path, ram,
                                                                monkeypatch):
        w = _worker(tmp_path, mmap_mapped=True, weight_placement=_PLACEMENT)
        _working_set(monkeypatch, rss=4400 * MIB, uss=350 * MIB)
        droppable = 4400 * MIB - 350 * MIB - 292 * MIB
        assert w._droppable_ram_bytes() == droppable
        assert w.live_context["ctx_ceiling"] == _spill(40 * GIB + droppable)

    def test_the_share_is_at_most_the_gpu_placed_bytes(self, tmp_path, ram, monkeypatch):
        w = _worker(tmp_path, mmap_mapped=True, weight_placement=_PLACEMENT)
        _working_set(monkeypatch, rss=20000 * MIB, uss=100 * MIB)
        assert w._droppable_ram_bytes() == 4168 * MIB

    def test_mapped_weights_computed_on_the_cpu_are_not_counted(self, tmp_path, ram,
                                                                 monkeypatch):
        w = _worker(tmp_path, mmap_mapped=True, weight_placement=_PLACEMENT)
        _working_set(monkeypatch, rss=600 * MIB, uss=350 * MIB)
        assert w._droppable_ram_bytes() == 0

    @pytest.mark.parametrize("mapped", [False, None])
    def test_a_load_that_is_not_mapped_adds_nothing(self, tmp_path, ram, monkeypatch, mapped):
        w = _worker(tmp_path, mmap_mapped=mapped, weight_placement=_PLACEMENT)
        _working_set(monkeypatch, rss=4400 * MIB, uss=350 * MIB)
        assert w._droppable_ram_bytes() == 0
        assert w.live_context["ctx_ceiling"] == _spill(40 * GIB)

    def test_the_ram_gate_counts_the_same_room(self, tmp_path, monkeypatch):
        monkeypatch.setattr(_sizing, "embedder_ctx_reservation_bytes", lambda: 0)
        w = _worker(tmp_path, mmap_mapped=True, weight_placement=_PLACEMENT, gpu_layers=0)
        droppable = 4400 * MIB - 350 * MIB - 292 * MIB
        need = 16384 * PER_TOKEN - 8192 * PER_TOKEN
        monkeypatch.setattr("localm.sysstats.system_ram",
                            lambda: (64 * GIB, HOST_RAM_HEADROOM_BYTES + need - droppable))
        _working_set(monkeypatch, rss=4400 * MIB, uss=350 * MIB)
        assert w.ram_holds_context(16384, False, 0, 8192, False) == "fits"
        w._llm.mmap_mapped = False
        assert w.ram_holds_context(16384, False, 0, 8192, False) == "no"
