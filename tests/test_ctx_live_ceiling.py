# SPDX-License-Identifier: AGPL-3.0-or-later
"""A loaded model's automatic context ceiling follows the memory available now:
the worker recomputes it with every live_context report and grows up to it, the
parent backend and the engine report it, and fixed windows keep their own."""

from types import SimpleNamespace

import pytest

from localm.inference.backends.llamacpp import _sizing
from localm.inference.backends.llamacpp._sizing import CTX_RAM_MARGIN_BYTES

GIB = 1024 ** 3
LAYERS = 30
PER_TOKEN = LAYERS * 4096


def _kib(tokens):
    return (tokens // 1024) * 1024


@pytest.fixture
def ram(monkeypatch):
    state = {"available": 40 * GIB, "vram": None}
    monkeypatch.setattr("localm.sysstats.system_ram", lambda: (64 * GIB, state["available"]))
    monkeypatch.setattr(_sizing, "embedder_ctx_reservation_bytes", lambda: 0)
    monkeypatch.setattr(_sizing, "ENGINE_DECODE_BYTES", 0)
    monkeypatch.setattr(_sizing.VramSizingMixin, "_free_vram_bytes",
                        classmethod(lambda cls: state["vram"]))
    monkeypatch.setattr(_sizing.VramSizingMixin, "_split_free_total_bytes",
                        classmethod(lambda cls: (None, None, 0)))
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
    return _kib((available + live_host - CTX_RAM_MARGIN_BYTES) // PER_TOKEN)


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

    def test_the_ceiling_falls_when_vram_is_taken_after_load(self, tmp_path, ram):
        ram["available"] = 0
        ram["vram"] = GIB // 2
        w = _worker(tmp_path, n_ctx=8192, window=16384)
        assert w.live_context["ctx_ceiling"] == _kib(8192 + (GIB // 2) // PER_TOKEN) < 16384
        ram["vram"] = 0
        assert w.live_context["ctx_ceiling"] == 8192

    def test_the_ceiling_rises_when_vram_is_freed_after_load(self, tmp_path, ram):
        ram["available"] = 0
        ram["vram"] = 2 * GIB
        w = _worker(tmp_path, n_ctx=8192, window=16384)
        assert w.live_context["ctx_ceiling"] == _kib(8192 + 2 * GIB // PER_TOKEN) > 16384

    def test_a_live_kv_in_ram_is_charged_whole_in_vram(self, tmp_path, ram):
        ram["available"] = 0
        ram["vram"] = 3 * GIB
        w = _worker(tmp_path, n_ctx=8192, window=16384, offload_kqv=False)
        assert w.live_context["ctx_ceiling"] == _kib(3 * GIB // PER_TOKEN)

    def test_the_compute_buffer_growth_is_charged(self, tmp_path, ram):
        ram["available"] = 0
        ram["vram"] = GIB // 2
        w = _worker(tmp_path, n_ctx=8192, window=16384,
                    measure_compute_buffer=lambda n: n * 50_000,
                    compute_buffer_bytes=lambda: 0)
        window = _kib(8192 + (GIB // 2) // PER_TOKEN)
        over = (window - 8192) * (PER_TOKEN + 50_000) - GIB // 2
        assert over > 0
        got = w.live_context["ctx_ceiling"]
        assert got == _kib(window - (over + PER_TOKEN - 1) // PER_TOKEN) < window
        assert (got - 8192) * (PER_TOKEN + 50_000) <= GIB // 2

    def test_the_charge_for_the_window_comes_from_the_growth_charge(self, tmp_path, ram,
                                                                    monkeypatch):
        ram["available"] = 0
        ram["vram"] = GIB
        w = _worker(tmp_path, n_ctx=8192, window=16384)
        asked, created = [], []
        state = 200 * MIB

        def _charge(self, n_ctx, current_ctx, gpu_layers, measure=True):
            asked.append((n_ctx, current_ctx))
            created.append(measure)
            return (n_ctx - current_ctx) * PER_TOKEN + state, PER_TOKEN, False
        monkeypatch.setattr(_sizing.VramSizingMixin, "_ctx_grow_charge", _charge)
        got = w.live_context["ctx_ceiling"]
        assert (got - 8192) * PER_TOKEN + state <= GIB
        assert (got + 1024 - 8192) * PER_TOKEN + state > GIB
        assert (16384, 8192) in asked and (got, 8192) in asked
        assert created and not any(created)

    def test_vram_this_model_was_pushed_out_of_is_not_room(self, tmp_path, ram, monkeypatch):
        from localm.inference.backends.llamacpp._worker import GgufWorker
        ram["available"] = 0
        ram["vram"] = 3 * GIB
        w = _worker(tmp_path, n_ctx=8192, window=16384)
        w._shared_at_load = 100 * 1024 ** 2
        shared = {"now": 100 * 1024 ** 2}
        monkeypatch.setattr(GgufWorker, "_shared_gpu_bytes", staticmethod(lambda *a, **k: shared["now"]))
        assert w.live_context["ctx_ceiling"] == _kib(8192 + 3 * GIB // PER_TOKEN)
        shared["now"] += 2 * GIB
        assert w.live_context["ctx_ceiling"] == _kib(8192 + GIB // PER_TOKEN)
        shared["now"] += 2 * GIB
        assert w.live_context["ctx_ceiling"] == 8192

    def test_the_growth_gate_does_not_grow_into_vram_this_model_was_pushed_out_of(
            self, tmp_path, ram, monkeypatch):
        from localm.inference.backends.llamacpp._worker import GgufWorker
        ram["vram"] = 3 * GIB
        w = _worker(tmp_path, n_ctx=8192, window=65536)
        w._shared_at_load = 0
        shared = {"now": 0}
        monkeypatch.setattr(GgufWorker, "_shared_gpu_bytes", staticmethod(lambda *a, **k: shared["now"]))
        target = 8192 + (3 * GIB // 2) // PER_TOKEN
        assert w._check_context_fit(target, 8192, hint=False) is True
        shared["now"] = 2 * GIB
        assert w._check_context_fit(target, 8192, hint=False) is False

    @pytest.mark.parametrize("base, now, out", [
        (None, 5 * GIB, 0), (GIB, None, 0), (2 * GIB, GIB, 0), (GIB, 3 * GIB, 2 * GIB)])
    def test_pushed_out_is_shared_gpu_memory_above_its_reading_at_load(
            self, tmp_path, monkeypatch, base, now, out):
        from localm.inference.backends.llamacpp._worker import GgufWorker
        w = _worker(tmp_path)
        w._shared_at_load = base
        monkeypatch.setattr(GgufWorker, "_shared_gpu_bytes", staticmethod(lambda *a, **k: now))
        assert w._vram_pushed_out() == out

    def test_the_gate_takes_the_larger_side_of_an_unsettled_reading_and_a_request_reuses_it(
            self, tmp_path, monkeypatch):
        from localm.gpu_usage import PagedVram
        from localm.inference.backends.llamacpp import llama
        asked = []

        def _paged(unsettled=min):
            asked.append(unsettled)
            return PagedVram(3 * GIB, 0, 0, 0, "")
        monkeypatch.setattr(llama, "_paged_gpu_bytes", _paged)
        monkeypatch.setattr(llama, "_other_processes_vram", lambda unsettled=min: None)
        w = _worker(tmp_path)
        w._settle_in_background = lambda: None
        w._shared_at_load = GIB
        assert w._vram_pushed_out(settle=True) == 2 * GIB
        assert w._vram_pushed_out() == 2 * GIB
        assert asked == [max]

    def test_a_request_never_waits_for_a_settled_reading(self, tmp_path, monkeypatch):
        import time

        from localm.gpu_usage import PagedVram
        from localm.inference.backends.llamacpp import llama

        def _slow(unsettled=min):
            time.sleep(0.5)
            return PagedVram(3 * GIB, 0, 0, 0, "")
        monkeypatch.setattr(llama, "_paged_gpu_bytes", _slow)
        monkeypatch.setattr(llama, "_other_processes_vram", lambda unsettled=min: None)
        w = _worker(tmp_path)
        started = []
        w._settle_in_background = lambda: started.append(1)
        w._shared_at_load = GIB
        w._video_memory_kept = (w._llm._ctx_ptr, 0.0, (PagedVram(2 * GIB, 0, 0, 0, ""), None))
        t0 = time.monotonic()
        assert w._vram_pushed_out() == GIB
        assert time.monotonic() - t0 < 0.1
        assert started == [1]

    def test_with_nothing_kept_a_request_takes_one_plain_reading(self, tmp_path, monkeypatch):
        import sys

        from localm.gpu_usage import PagedVram
        from localm.inference.backends.llamacpp import llama
        monkeypatch.setattr(sys, "platform", "win32")
        settled = []
        monkeypatch.setattr(llama, "_paged_gpu_bytes", lambda u=min: settled.append(1))
        monkeypatch.setattr(llama, "_other_processes_vram", lambda u=min: settled.append(1))
        monkeypatch.setattr("localm.gpu_usage.process_paged_vram",
                            lambda: PagedVram(5 * GIB, 0, 0, 0, ""))
        monkeypatch.setattr("localm.gpu_usage.other_processes_vram", lambda: GIB)
        w = _worker(tmp_path)
        w._settle_in_background = lambda: None
        w._shared_at_load = GIB
        assert w._vram_pushed_out() == 4 * GIB
        assert settled == [] and getattr(w, "_video_memory_kept", None) is None

    def test_the_ceiling_window_creates_no_measuring_context_once_two_sizes_are_known(
            self, tmp_path, ram):
        ram["available"] = 0
        ram["vram"] = GIB
        made = []
        w = _worker(tmp_path, n_ctx=8192, window=16384,
                    measure_compute_buffer=lambda n: made.append(n) or n * 5000,
                    compute_buffer_bytes=lambda: 0)
        known = {8192: 8192 * 5000, 12288: 12288 * 5000}
        w._llm.compute_buffer_estimate = lambda n: known.get(n) or n * 5000
        assert w.live_context["ctx_ceiling"] > 8192
        assert made == []

    def test_the_shared_gpu_memory_at_load_is_read_when_the_budget_watch_starts(
            self, tmp_path, monkeypatch):
        import sys

        from localm.inference.backends.llamacpp._worker import GgufWorker
        monkeypatch.setattr(sys, "platform", "win32")
        monkeypatch.setattr("localm.gpu_usage.BudgetWatch",
                            lambda cb: SimpleNamespace(start=lambda: False))
        monkeypatch.setattr(GgufWorker, "_observe_budget", lambda self: None)
        monkeypatch.setattr(GgufWorker, "_shared_gpu_bytes", staticmethod(lambda *a, **k: 7 * GIB))
        w = _worker(tmp_path)
        w._llm._born_outside = 5
        w._start_budget_watch()
        assert w._shared_at_load == 7 * GIB
        assert w._llm._born_outside_at_baseline == 5

    def test_unreadable_vram_keeps_the_load_window(self, tmp_path, ram):
        ram["available"] = 0
        w = _worker(tmp_path, n_ctx=8192, window=16384)
        assert w.live_context["ctx_ceiling"] == 16384

    def test_the_trained_window_caps_it(self, tmp_path, ram):
        w = _worker(tmp_path)
        w._trained_ctx_cache = 32768
        assert w.live_context["ctx_ceiling"] == 32768

    def test_the_model_records_whether_memory_sets_the_ceiling(self, tmp_path, ram):
        w = _worker(tmp_path)
        w._trained_ctx_cache = 32768
        w._refresh_ctx_ceiling()
        assert w._llm._ctx_ceiling_by_memory is False
        w._trained_ctx_cache = 10 ** 7
        w._refresh_ctx_ceiling()
        assert w._llm._ctx_ceiling_by_memory is True
        off = _worker(tmp_path, ctx_auto=False)
        off._llm._ctx_ceiling_by_memory = True
        off._refresh_ctx_ceiling()
        assert off._llm._ctx_ceiling_by_memory is False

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

    def test_a_cpu_only_ceiling_follows_the_ram_below_the_load_time_window(self, tmp_path, ram):
        w = _worker(tmp_path, gpu_layers=0, window=131072, n_ctx=8192, offload_kqv=False)
        ram["available"] = 4 * GIB
        expected = _spill(4 * GIB, 8192 * PER_TOKEN)
        assert expected < 131072
        assert w.live_context["ctx_ceiling"] == max(8192, expected)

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
        ram["available"] = 3 * GIB // 2
        assert _spill(3 * GIB // 2) < 16384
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
        ram["available"] = 3 * GIB // 2
        assert _spill(3 * GIB // 2) < 16384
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
_MAPPED = [{"backend": "CPU_Mapped", "mib": 6144.0, "is_ram": True},
           {"backend": "ROCm0", "mib": 10240.0, "is_ram": False}]


def _resident(monkeypatch, value):
    from localm.inference.backends.llamacpp import _mapped_pages
    monkeypatch.setattr(_mapped_pages, "file_backed_resident_bytes", lambda: value)


class TestWeightsStillToLoad:
    def test_the_baseline_is_read_once_the_backend_is_initialised(self, tmp_path, ram,
                                                                   monkeypatch):
        w = _worker(tmp_path, mmap_mapped=True, weight_placement=_MAPPED,
                    resident_before_weights=300 * MIB)
        w._resident_before_load = 10 * MIB
        _resident(monkeypatch, 300 * MIB + 1024 * MIB)
        assert w._weights_to_bring_in() == 6144 * MIB - 1024 * MIB
        assert w.live_context["baseline"] == 300 * MIB

    def test_the_draft_and_projector_files_are_left_out(self, tmp_path, ram, monkeypatch):
        from localm.inference.backends.llamacpp import _mapped_pages
        w = _worker(tmp_path, mmap_mapped=True, weight_placement=_MAPPED,
                    resident_before_weights=0)
        w.spec_draft_model = str(tmp_path / "draft-1b.gguf")
        w.mmproj_path = str(tmp_path / "mmproj.gguf")
        asked = []

        def _of(names):
            asked.append(set(names))
            return 700 * MIB
        monkeypatch.setattr(_mapped_pages, "resident_bytes_of", _of)
        _resident(monkeypatch, 1024 * MIB + 700 * MIB)
        assert w._weights_to_bring_in() == 6144 * MIB - 1024 * MIB
        assert asked[-1] == {"draft-1b.gguf", "mmproj.gguf"}
        live = w.live_context
        assert live["other_files"] == 700 * MIB and live["resident"] == 1024 * MIB

    def test_a_draft_with_the_models_own_name_is_not_left_out(self, tmp_path, ram, monkeypatch):
        from localm.inference.backends.llamacpp import _mapped_pages
        w = _worker(tmp_path, mmap_mapped=True, weight_placement=_MAPPED,
                    resident_before_weights=0)
        w.spec_draft_model = w.model_path
        monkeypatch.setattr(_mapped_pages, "resident_bytes_of", lambda names: 1 / 0)
        _resident(monkeypatch, 1024 * MIB)
        assert w._weights_to_bring_in() == 6144 * MIB - 1024 * MIB

    def test_mapped_cpu_weights_not_yet_read_are_charged(self, tmp_path, ram, monkeypatch):
        w = _worker(tmp_path, mmap_mapped=True, weight_placement=_MAPPED)
        w._resident_before_load = 10 * MIB
        _resident(monkeypatch, 10 * MIB + 1024 * MIB)
        to_load = 6144 * MIB - 1024 * MIB
        assert w._weights_to_bring_in() == to_load
        live = w.live_context
        assert live["weights_to_load"] == to_load
        assert live["ctx_ceiling"] == _spill(40 * GIB - to_load)

    def test_once_read_they_are_not_charged_and_trimmed_ones_are_again(self, tmp_path, ram,
                                                                        monkeypatch):
        w = _worker(tmp_path, mmap_mapped=True, weight_placement=_MAPPED)
        w._resident_before_load = 0
        _resident(monkeypatch, 6144 * MIB)
        assert w._weights_to_bring_in() == 0
        _resident(monkeypatch, 2048 * MIB)
        assert w._weights_to_bring_in() == 4096 * MIB

    def test_an_unreadable_working_set_charges_them_all(self, tmp_path, ram, monkeypatch):
        w = _worker(tmp_path, mmap_mapped=True, weight_placement=_MAPPED)
        _resident(monkeypatch, None)
        assert w._weights_to_bring_in() == 6144 * MIB

    @pytest.mark.parametrize("mapped", [False, None])
    def test_a_read_load_charges_nothing(self, tmp_path, ram, monkeypatch, mapped):
        w = _worker(tmp_path, mmap_mapped=mapped, weight_placement=_MAPPED)
        _resident(monkeypatch, 0)
        assert w._weights_to_bring_in() == 0
        assert "weights_to_load" not in w.live_context

    def _lazy(self, monkeypatch, lazy, gates=True):
        calls = []

        def _count(path, _parsed=None):
            calls.append(path)
            return lazy
        monkeypatch.setattr("localm.model_manager.gguf.gguf_lazy_mapped_bytes", _count)
        monkeypatch.setattr(_sizing, "runtime_maps_lazy_tensors", lambda build=None: gates)
        monkeypatch.setattr(_sizing.VramSizingMixin, "_devices_read_lazily",
                            staticmethod(lambda: gates))
        return calls

    @pytest.mark.parametrize("gates, charged", [(True, 6144), (False, 6144 + 5120)])
    def test_the_weights_read_on_demand_are_not_charged(self, tmp_path, ram, monkeypatch,
                                                        gates, charged):
        self._lazy(monkeypatch, 5120 * MIB, gates)
        w = _worker(tmp_path, mmap_mapped=True, weight_placement=[
            {"backend": "CPU_Mapped", "mib": 6144.0 + 5120.0, "is_ram": True}])
        w._gguf_parsed_entries_cache = ([("token_embd.weight", 0)], 50 * GIB, 0)
        _resident(monkeypatch, 0)
        w._resident_before_load = 0
        assert w._weights_to_bring_in() == charged * MIB
        assert w.live_context["lazy"] == (5120 * MIB if gates else 0)

    def test_the_weights_read_on_demand_are_counted_once_per_load(self, tmp_path, ram,
                                                                  monkeypatch):
        calls = self._lazy(monkeypatch, 5120 * MIB)
        w = _worker(tmp_path, mmap_mapped=True, weight_placement=_MAPPED)
        w._gguf_parsed_entries_cache = ([("token_embd.weight", 0)], 50 * GIB, 0)
        _resident(monkeypatch, 0)
        for _ in range(3):
            assert w.live_context is not None
            w._weights_to_bring_in()
        assert len(calls) == 1

    def test_the_ram_gate_charges_them_too(self, tmp_path, monkeypatch):
        monkeypatch.setattr(_sizing, "embedder_ctx_reservation_bytes", lambda: 0)
        w = _worker(tmp_path, mmap_mapped=True, weight_placement=_MAPPED, gpu_layers=0)
        _resident(monkeypatch, 0)
        w._resident_before_load = 0
        need = (16384 - 8192) * PER_TOKEN
        available = CTX_RAM_MARGIN_BYTES + need + 1024 * MIB
        monkeypatch.setattr("localm.sysstats.system_ram", lambda: (64 * GIB, available))
        assert w.ram_holds_context(16384, False, 0, 8192, False) == "no"
        w._llm.mmap_mapped = False
        assert w.ram_holds_context(16384, False, 0, 8192, False) == "fits"

    def test_the_parent_charges_what_the_worker_last_reported(self):
        b = _backend(None)
        b.live_context = {"n_ctx": 8192, "weights_to_load": 3 * GIB}
        assert b._weights_to_bring_in() == 3 * GIB
        b.live_context = {"n_ctx": 8192}
        assert b._weights_to_bring_in() == 0


class TestDraftKvInRam:
    def _with_draft(self, w, on_gpu, per_token=PER_TOKEN // 4):
        w.spec_source = "draft"
        w._draft_gpu = on_gpu
        w._draft_model_charge_bytes_cached = 1
        w._draft_kv_per_token_cached = per_token
        return per_token

    def test_a_draft_model_off_the_gpu_charges_its_kv_to_system_ram(self, tmp_path, ram):
        w = _worker(tmp_path)
        draft = self._with_draft(w, on_gpu=False)
        assert w._host_kv_bytes(8192, True) == 8192 * draft
        assert w.live_context["ctx_ceiling"] == _kib(
            (40 * GIB + 8192 * draft - CTX_RAM_MARGIN_BYTES) // (PER_TOKEN + draft))

    def test_a_draft_model_on_the_gpu_charges_no_system_ram(self, tmp_path, ram):
        w = _worker(tmp_path)
        self._with_draft(w, on_gpu=True)
        assert w._host_kv_bytes(8192, True) == 0

    def test_an_unloaded_draft_model_charges_nothing(self, tmp_path, ram):
        w = _worker(tmp_path, _source=SimpleNamespace(loaded=False))
        self._with_draft(w, on_gpu=False)
        assert w._host_kv_bytes(8192, True) == 0

    def test_the_ram_gate_charges_the_draft_kv(self, tmp_path, monkeypatch):
        monkeypatch.setattr(_sizing, "embedder_ctx_reservation_bytes", lambda: 0)
        w = _worker(tmp_path)
        draft = self._with_draft(w, on_gpu=False)
        room = 1000 * draft
        monkeypatch.setattr("localm.sysstats.system_ram",
                            lambda: (64 * GIB, room + CTX_RAM_MARGIN_BYTES))
        assert w.ram_holds_context(8192 + 999, True, 0, 8192, True) == "fits"
        assert w.ram_holds_context(8192 + 1001, True, 0, 8192, True) == "no"


class TestComputeBufferEstimate:
    def _llm(self, measured):
        from localm.inference.backends.llamacpp.llama import LlamaCpp
        llm = LlamaCpp.__new__(LlamaCpp)
        llm._compute_measured = dict(measured)
        return llm

    def test_a_measured_size_is_answered_as_measured(self):
        assert self._llm({8192: 100, 16384: 200}).compute_buffer_estimate(8192) == 100

    def test_between_two_sizes_it_follows_the_line(self):
        assert self._llm({8192: 100, 16384: 200}).compute_buffer_estimate(12288) == 150

    def test_above_the_sizes_it_follows_the_line_and_never_falls(self):
        assert self._llm({8192: 100, 16384: 200}).compute_buffer_estimate(24576) == 300
        assert self._llm({8192: 300, 16384: 200}).compute_buffer_estimate(24576) == 200

    def test_with_fewer_than_two_sizes_there_is_no_estimate(self):
        assert self._llm({8192: 100}).compute_buffer_estimate(12288) is None
        assert self._llm({}).compute_buffer_estimate(12288) is None

    def test_the_measured_sizes_kept_are_bounded(self, monkeypatch):
        from localm.inference.backends.llamacpp import llama
        llm = self._llm({})
        llm._probe_model = lambda: 1
        llm._main_context_params = lambda n, kqv, rollback=False: None
        llm._verbose = True
        monkeypatch.setattr(llama.api, "llama_init_from_model", lambda probe, cp: 1)
        monkeypatch.setattr(llama.api, "llama_free", lambda ctx: None)
        monkeypatch.setattr(llama._logtap, "mark", lambda: 0)
        monkeypatch.setattr(llama._logtap, "compute_since", lambda pos: 1000)
        for n in range(1, 41):
            llm.measure_compute_buffer(n * 1024)
        assert len(llm._compute_measured) == llama.LlamaCpp._COMPUTE_MEASURED_KEPT
        assert min(llm._compute_measured) == 9 * 1024


class TestComputeSizesAtLoad:
    def test_a_gpu_load_with_an_automatic_window_measures_two_sizes(self, tmp_path):
        made = []
        w = _worker(tmp_path, n_ctx=8192, measure_compute_buffer=lambda n: made.append(n))
        w.n_ctx_grow = 4096
        w._measure_two_compute_sizes()
        assert made == [8192, 12288]

    @pytest.mark.parametrize("gpu_layers, ctx_auto", [(0, True), (99, False)])
    def test_a_cpu_load_or_a_fixed_window_measures_nothing(self, tmp_path, gpu_layers,
                                                           ctx_auto):
        made = []
        w = _worker(tmp_path, gpu_layers=gpu_layers, ctx_auto=ctx_auto, n_ctx=8192,
                    measure_compute_buffer=lambda n: made.append(n))
        w._measure_two_compute_sizes()
        assert made == []

    def test_the_estimate_reads_a_copy_of_the_measured_sizes(self):
        from localm.inference.backends.llamacpp.llama import LlamaCpp

        class _Growing(dict):
            def items(self):
                raise RuntimeError("dictionary changed size during iteration")
        llm = LlamaCpp.__new__(LlamaCpp)
        llm._compute_measured = _Growing({8192: 100, 16384: 200})
        assert llm.compute_buffer_estimate(12288) == 150



class TestReleasedComputeBuffer:
    """llama.cpp can reallocate the live compute buffer below the size its creation
    logged; the growth gate says so in a WARNING."""

    def test_the_released_part_is_the_logged_size_less_what_it_holds_now(self, monkeypatch):
        from localm.inference.backends.llamacpp import _breakdown
        from localm.inference.backends.llamacpp.llama import LlamaCpp
        llm = LlamaCpp.__new__(LlamaCpp)
        llm._ctx_ptr = 1
        llm._compute_bytes = 1710 * MIB
        monkeypatch.setattr(_breakdown, "read_live_compute", lambda ctx: 534 * MIB)
        assert llm.compute_buffer_released() == 1176 * MIB
        monkeypatch.setattr(_breakdown, "read_live_compute", lambda ctx: 1710 * MIB)
        assert llm.compute_buffer_released() == 0
        monkeypatch.setattr(_breakdown, "read_live_compute", lambda ctx: None)
        assert llm.compute_buffer_released() == 0

    def test_the_growth_gate_warns_when_the_compute_buffer_holds_less_than_reserved(
            self, tmp_path, ram, caplog):
        import logging
        ram["vram"] = 3 * GIB // 2
        released = {"bytes": 0}
        w = _worker(tmp_path, n_ctx=8192, window=65536,
                    compute_buffer_released=lambda: released["bytes"])
        target = 8192 + GIB // PER_TOKEN
        with caplog.at_level(logging.WARNING, logger="localm"):
            assert w._check_context_fit(target, 8192, hint=False) is True
            assert "compute buffer holds" not in caplog.text
            released["bytes"] = 1176 * MIB
            assert w._check_context_fit(target, 8192, hint=False) is True
        assert "compute buffer holds 1176 MiB less than llama.cpp reserved" in caplog.text

    @pytest.mark.parametrize("released, warns", [
        (4096, False), (_sizing.COMPUTE_RELEASED_WARN_BYTES - 1, False),
        (_sizing.COMPUTE_RELEASED_WARN_BYTES, True),
    ])
    def test_only_a_release_that_matters_is_warned_about(
            self, tmp_path, ram, caplog, released, warns):
        import logging
        w = _worker(tmp_path, n_ctx=8192, window=65536,
                    compute_buffer_released=lambda: released)
        with caplog.at_level(logging.WARNING, logger="localm"):
            assert w._check_compute_held() == released
        assert ("less than llama.cpp" in caplog.text) is warns
