# SPDX-License-Identifier: AGPL-3.0-or-later
"""Low available system RAM never holds a context window back: the engine's
capacity is the load's ceiling, a request past the live window is grown
instead of refused, and the worker creates a context with its KV cache in
system RAM, or falls back to one, whatever RAM reads."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from localm.inference import http_server as hs
from localm.inference.http_server import create_app
from tests._bare_llama import make_bare_llama
from tests.test_context_capacity_guard import _EngineWithBackend
from tests.test_context_window_growth import _GrowableBackend, _post_chat
from localm.inference.backends.base import ContextCapacityExceededError
from tests.test_kv_cache_type_setting import API, _recording_api

PER = 1000


@pytest.fixture(autouse=True)
def _clean_registries():
    yield
    for d in (hs._engines, hs._engines_lru, hs._inference_sems, hs._requested_context):
        d.clear()


def _no_ram():
    """A psutil reading with 1 MiB of RAM available."""
    return patch("psutil.virtual_memory", return_value=SimpleNamespace(
        available=1024 ** 2, total=16 * 1024 ** 3, percent=99.9))


def _backend(capacity=4096, n_ctx=50, kv_in_vram=False):
    backend = _GrowableBackend(capacity=capacity)
    backend.live_context = {"n_ctx": n_ctx, "kv_in_vram": kv_in_vram,
                            "kv_ram_per_token": PER, "ctx_grow": 10, "vram_ctx": n_ctx}
    return backend


def test_the_capacity_is_the_loads_ceiling_whatever_ram_reads():
    engine = _EngineWithBackend(_backend(capacity=4096))
    with _no_ram():
        assert engine.context_capacity() == 4096


def test_a_request_past_the_live_window_is_answered_with_low_ram():
    backend = _backend(capacity=4096, n_ctx=50)
    client = TestClient(create_app(_EngineWithBackend(backend)))
    with _no_ram():
        resp = _post_chat(client, "x" * 150)
    assert resp.status_code == 200, resp.text


class TestTheWorkerGrowsIntoRam:
    def test_a_kv_cache_in_ram_is_created_with_low_ram(self):
        llm = make_bare_llama(_model_ptr=111, _ctx_ptr=222, n_parallel=2)
        llm.kv_bytes_per_token = PER
        llm._ctx_capacity = 50
        llm._offload_kqv = False
        api, seen = _recording_api()
        with patch(API, api), _no_ram():
            llm._recreate_slots_context(100_000, False)
        assert len(seen) == 1

    def test_the_ram_fallback_is_tried_with_low_ram(self):
        from tests.test_context_rightsize import _llm
        llm = _llm(4096, vram_check=lambda t, c: True)
        llm.kv_bytes_per_token = PER
        api, seen = _recording_api(init_results=[None, None])
        with patch(API, api), _no_ram(), pytest.raises(ContextCapacityExceededError):
            llm._prefill_fresh_context(list(range(100)), needed=5000, ram_fallback=True)
        # VRAM, then system RAM, then the previous context again.
        assert len(seen) == 3
