# SPDX-License-Identifier: AGPL-3.0-or-later
"""A context window stops where a larger KV cache fits neither the video memory
the context gate allows nor system RAM: the engine's capacity is lowered to
that memory window, a request past it is not answered with a reload, the
caller is told with a window_short_memory status, a refusal names memory, and
the worker refuses a KV cache in system RAM that RAM cannot hold before it
frees the live context."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from localm.inference import http_server as hs
from localm.inference.backends.llamacpp._sizing import HOST_RAM_HEADROOM_BYTES
from localm.inference.http_server import create_app
from localm.inference.protocol import status_code_of
from tests._bare_llama import make_bare_llama
from tests.test_context_capacity_guard import _EngineWithBackend
from tests.test_context_window_growth import _GrowableBackend, _post_chat
from tests.test_kv_cache_type_setting import API, _recording_api

PER = 1000


@pytest.fixture(autouse=True)
def _clean_registries():
    yield
    for d in (hs._engines, hs._engines_lru, hs._inference_sems, hs._requested_context):
        d.clear()


def _ram(tokens):
    """A psutil reading with room for a KV cache of *tokens* tokens."""
    return patch("psutil.virtual_memory", return_value=SimpleNamespace(
        available=HOST_RAM_HEADROOM_BYTES + tokens * PER))


def _backend(capacity=4096, n_ctx=50, kv_in_vram=False, vram_ctx=None):
    backend = _GrowableBackend(capacity=capacity)
    backend.live_context = {"n_ctx": n_ctx, "kv_in_vram": kv_in_vram,
                            "kv_ram_per_token": PER, "ctx_grow": 10}
    if vram_ctx is not None:
        backend.live_context["vram_ctx"] = vram_ctx
    return backend


class TestMemoryWindow:
    def test_the_window_is_what_ram_holds_counting_the_live_kv_cache_there(self):
        engine = _EngineWithBackend(_backend(n_ctx=50))
        with _ram(70):
            assert engine.memory_window() == 120
            assert engine.context_capacity() == 120
            assert engine.memory_capped() == 120

    def test_a_kv_cache_in_vram_frees_no_ram_when_it_moves(self):
        engine = _EngineWithBackend(_backend(n_ctx=50, kv_in_vram=True, vram_ctx=60))
        with _ram(70):
            assert engine.memory_window() == 70

    def test_a_kv_cache_in_vram_without_a_vram_figure_is_not_capped(self):
        engine = _EngineWithBackend(_backend(n_ctx=50, kv_in_vram=True))
        with _ram(0):
            assert engine.memory_window() is None
            assert engine.context_capacity() == 4096

    def test_the_larger_of_vram_and_ram_sets_it_in_whole_steps(self):
        engine = _EngineWithBackend(_backend(n_ctx=50, vram_ctx=207))
        with _ram(70):
            assert engine.memory_window() == 200

    def test_it_never_falls_below_the_live_context(self):
        engine = _EngineWithBackend(_backend(n_ctx=50, kv_in_vram=True, vram_ctx=0))
        with _ram(0):
            assert engine.memory_window() == 50

    def test_memory_above_the_ceiling_leaves_the_ceiling(self):
        engine = _EngineWithBackend(_backend(capacity=100))
        with _ram(10_000):
            assert engine.context_capacity() == 100
            assert engine.memory_capped() is None

    def test_a_backend_without_the_figures_is_not_capped(self):
        backend = _GrowableBackend(capacity=100)
        backend.live_context = {"n_ctx": 50, "kv_in_vram": True}
        engine = _EngineWithBackend(backend)
        assert engine.memory_window() is None
        assert engine.context_capacity() == 100


class TestTheCapInTheServer:
    def test_a_request_past_the_memory_window_is_not_reloaded_and_the_refusal_names_memory(self):
        backend = _backend(capacity=4096, n_ctx=50)
        client = TestClient(create_app(_EngineWithBackend(backend)))
        with _ram(70):
            resp = _post_chat(client, "x" * 150)
        assert resp.status_code == 413
        assert "fits the free video memory or system RAM" in resp.json()["detail"]
        assert backend.loads == 0

    def test_a_completions_request_past_the_memory_window_names_memory(self):
        backend = _backend(capacity=4096, n_ctx=50)
        client = TestClient(create_app(_EngineWithBackend(backend)))
        with _ram(70):
            resp = client.post("/v1/completions", json={
                "model": "test-cap-model", "prompt": "x" * 150, "stream": False})
        assert resp.status_code == 413
        assert "fits the free video memory or system RAM" in resp.json()["detail"]

    def test_the_overflow_limit_is_memory_only_when_memory_holds_the_window(self):
        engine = _EngineWithBackend(_backend(capacity=4096, n_ctx=50))
        with _ram(70):
            assert hs.overflow_limit(engine, 120) == "memory"
            assert hs.overflow_limit(engine, 4096) is None

    def test_the_caller_is_told_with_a_window_short_memory_status(self):
        engine = _EngineWithBackend(_backend(n_ctx=50))
        hs._engines["m"] = engine
        said = []
        with _ram(70):
            assert hs.announce_memory_cap(engine, 300, said.append) is True
        assert [status_code_of(s) for s in said] == ["window_short_memory"]
        assert said[0].args == {"have": "120", "wanted": "300"}

    def test_a_request_within_the_window_is_not_told(self):
        engine = _EngineWithBackend(_backend(n_ctx=50))
        said = []
        with _ram(70):
            assert hs.announce_memory_cap(engine, 100, said.append) is False
        assert said == []


class TestTheWorkerRefusesBeforeFreeing:
    def _llm(self):
        llm = make_bare_llama(_model_ptr=111, _ctx_ptr=222, n_parallel=2)
        llm.kv_bytes_per_token = PER
        llm._ctx_capacity = 50
        llm._offload_kqv = False
        return llm

    def test_a_kv_cache_in_ram_that_ram_cannot_hold_is_refused_and_the_live_context_kept(self):
        llm = self._llm()
        api, seen = _recording_api()
        with patch(API, api), _ram(70):
            with pytest.raises(RuntimeError, match="Not enough memory to grow the context"):
                llm._recreate_slots_context(130, False)
        assert seen == [] and llm._ctx_ptr == 222

    def test_one_ram_can_hold_is_created(self):
        llm = self._llm()
        api, seen = _recording_api()
        with patch(API, api), _ram(70):
            llm._recreate_slots_context(120, False)
        assert len(seen) == 1


class TestTheRamFallbackChecksRam:
    def _fresh(self, ram_tokens):
        from tests.test_context_rightsize import _llm
        llm = _llm(4096, vram_check=lambda t, c: True)
        llm.kv_bytes_per_token = PER
        api, seen = _recording_api(init_results=[None, None])
        with patch(API, api), _ram(ram_tokens):
            try:
                llm._prefill_fresh_context(list(range(100)), needed=5000, ram_fallback=True)
            except RuntimeError:
                pass
        return len(seen)

    def test_a_fallback_ram_cannot_hold_is_not_tried(self):
        assert self._fresh(4000) == 1

    def test_a_fallback_ram_holds_is_tried(self):
        assert self._fresh(100_000) == 2
