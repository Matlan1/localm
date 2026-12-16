# SPDX-License-Identifier: AGPL-3.0-or-later
"""A load that went ahead partly on the CPU or reading from disk, and a context
window that could not grow, reach the caller that waits, as the coded statuses
``load_degraded`` and ``window_short``, not only the server log.

Driven through the real switch_engine and grow_context_window with a backend
stand-in that reports its placement, and through the real chat route and the
coder's HTTPBackend into the progress lines."""

import asyncio
import json
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from localm.inference import http_server as hs
from localm.inference.http_server import create_app
from localm.inference.protocol import status_code_of
from tests.test_context_capacity_guard import _EngineWithBackend
from tests.test_context_window_growth import _GrowableBackend, _post_messages


class _PlacedBackend(_GrowableBackend):
    """A backend whose load reports *offloaded* of *total* layers on the GPU
    and, optionally, a CPU-from-disk mmap load."""

    def __init__(self, offloaded=20, total=40, mmap=None, capacity=100):
        super().__init__(capacity)
        self.gpu_layers_offloaded = offloaded
        self.gpu_layers_total = total
        self.last_gpu_sizing = {"mode": "auto", "layers": offloaded, "n_ctx": capacity}
        if mmap is not None:
            self.effective_use_mmap = True
            self.use_mmap = "auto"
            self.mmap_forced_by_ram = True
            self.mmap_cpu_from_disk = True
            self.mmap_disk_note = "reads weights from disk"
            self.last_mmap_decision = MagicMock(
                cpu_read_bytes=mmap[0], ram_available=mmap[1])


@pytest.fixture(autouse=True)
def _clean_registries():
    yield
    for d in (hs._engines, hs._engines_lru, hs._inference_sems, hs._requested_context):
        d.clear()


def _reload(backend, **kw):
    """switch_engine reloading the resident engine over *backend*; the statuses
    its caller received."""
    engine = _EngineWithBackend(backend)
    hs._engines["m"] = engine
    hs._engines_lru.append("m")
    said = []

    async def _go():
        return await hs.switch_engine("m", None, preempt=False, activate=False,
                                      reserve_ctx=4096, on_status=said.append, **kw)

    with patch("localm.config.load_registry", return_value={}), \
            patch("localm.model_manager.get_model_info", return_value=None):
        result = asyncio.run(_go())
    return result, said


class TestLoadDegraded:
    def test_a_load_with_layers_on_the_cpu_says_so(self):
        result, said = _reload(_PlacedBackend(offloaded=20, total=40))

        assert result["status"] == "loaded"
        degraded = [s for s in said if status_code_of(s) == "load_degraded"]
        assert len(degraded) == 1
        assert degraded[0].args == {"model": "m", "offloaded": "20", "total": "40"}
        assert "20 of 40 layers fully on the GPU" in degraded[0]
        assert "expect slow generation" in degraded[0]

    def test_a_load_reading_its_weights_from_disk_says_how_much(self):
        gb = 1024 ** 3
        backend = _PlacedBackend(offloaded=40, total=40, mmap=(30 * gb, 6 * gb))
        _result, said = _reload(backend)

        degraded = [s for s in said if status_code_of(s) == "load_degraded"]
        assert len(degraded) == 1
        assert ("the CPU reads 30.0 GB of weights with 6.0 GB of memory free, so they are read "
                "from disk until they are in memory") in degraded[0]

    def test_experts_chosen_in_ram_say_so_with_the_layers_wholly_on_the_gpu(self):
        backend = _PlacedBackend(offloaded=40, total=40)
        backend.moe_cpu_layers = 24
        _result, said = _reload(backend)

        degraded = [s for s in said if status_code_of(s) == "load_degraded"]
        assert len(degraded) == 1
        assert degraded[0].args["offloaded"] == "16"

    def test_experts_an_expert_move_asked_for_are_not_called_degraded(self):
        backend = _PlacedBackend(offloaded=40, total=40)
        backend.moe_cpu_layers = 24
        backend.moe_cpu_floor = 24
        _result, said = _reload(backend)
        assert not [s for s in said if status_code_of(s) == "load_degraded"]

    def test_experts_past_the_floor_are_still_called_degraded(self):
        backend = _PlacedBackend(offloaded=40, total=40)
        backend.moe_cpu_layers = 24
        backend.moe_cpu_floor = 20
        _result, said = _reload(backend)
        assert len([s for s in said if status_code_of(s) == "load_degraded"]) == 1

    def test_the_text_carries_no_path_or_username(self):
        _result, said = _reload(_PlacedBackend())
        text = next(s for s in said if status_code_of(s) == "load_degraded")
        assert "\\" not in text and "/" not in text and ".gguf" not in text

    def test_a_full_gpu_load_says_nothing(self):
        _result, said = _reload(_PlacedBackend(offloaded=40, total=40))
        assert [s for s in said if status_code_of(s) == "load_degraded"] == []

    def test_a_model_already_resident_gets_no_repeat(self):
        backend = _PlacedBackend()
        engine = _EngineWithBackend(backend)
        hs._engines["m"] = engine
        hs._engines_lru.append("m")
        said = []

        async def _go():
            return await hs.switch_engine("m", None, preempt=False, on_status=said.append)

        with patch("localm.config.load_registry", return_value={}), \
                patch("localm.model_manager.get_model_info", return_value=None):
            result = asyncio.run(_go())

        assert result["status"] == "already_active"
        assert said == []

    def test_a_sink_that_raises_never_fails_the_load(self):
        engine = _EngineWithBackend(_PlacedBackend())
        hs._engines["m"] = engine
        hs._engines_lru.append("m")

        def _broken(text):
            if status_code_of(text) == "load_degraded":
                raise RuntimeError("sink gone")

        async def _go():
            return await hs.switch_engine("m", None, preempt=False, activate=False,
                                          reserve_ctx=4096, on_status=_broken)

        with patch("localm.config.load_registry", return_value={}), \
                patch("localm.model_manager.get_model_info", return_value=None):
            result = asyncio.run(_go())
        assert result["status"] == "loaded"


    def test_a_read_beyond_the_free_ram_is_not_called_degraded(self):
        backend = _PlacedBackend(offloaded=40, total=40)
        backend.use_mmap = "auto"
        backend.effective_use_mmap = False
        backend.mmap_ram_short_note = "this load reads 17.0 GB of weights into memory"
        _result, said = _reload(backend)
        assert not [s for s in said if status_code_of(s) == "load_degraded"]

    def test_a_read_that_failed_and_was_memory_mapped_is_called_degraded(self):
        backend = _PlacedBackend(offloaded=40, total=40)
        backend.use_mmap = "auto"
        backend.effective_use_mmap = True
        backend.mmap_read_failed = True
        backend.mmap_ram_short_note = "reading 17.0 GB of weights into memory failed"
        _result, said = _reload(backend)
        assert len([s for s in said if status_code_of(s) == "load_degraded"]) == 1

class _StuckBackend(_GrowableBackend):
    """A backend whose reload does not grow the window."""

    def load(self):
        self._loaded = True
        self.unloaded = False
        self.loads += 1


class _SlowStuckBackend(_StuckBackend):
    """A stuck reload slow enough that the stream opens before it ends."""

    def load(self):
        import time
        time.sleep(0.7)
        super().load()


class TestWindowShort:
    def _grow(self, backend, wanted):
        engine = _EngineWithBackend(backend)
        hs._engines["m"] = engine
        hs._engines_lru.append("m")
        said = []

        async def _go():
            return await hs.grow_context_window(engine, wanted, on_status=said.append)

        with patch("localm.config.load_registry", return_value={}), \
                patch("localm.model_manager.get_model_info", return_value=None):
            asyncio.run(_go())
        return said

    def test_a_reload_that_did_not_grow_the_window_says_so(self):
        said = self._grow(_StuckBackend(capacity=100), 150)

        short = [s for s in said if status_code_of(s) == "window_short"]
        assert len(short) == 1
        assert short[0].args == {"have": "100", "wanted": str(hs._CONTEXT_GROW_STEP)}
        assert "could not grow" in short[0]

    def test_a_window_that_grew_says_nothing(self):
        said = self._grow(_GrowableBackend(capacity=100), 150)
        assert [s for s in said if status_code_of(s) == "window_short"] == []

    def test_a_request_after_a_failed_growth_hears_it_again(self):
        backend = _StuckBackend(capacity=100)
        engine = _EngineWithBackend(backend)
        engine.context_grow_failed = hs._CONTEXT_GROW_STEP
        hs._engines["m"] = engine
        said = []

        async def _go():
            return await hs.grow_context_window(engine, 150, on_status=said.append)

        asyncio.run(_go())
        assert [status_code_of(s) for s in said] == ["window_short"]
        assert backend.loads == 0


def _sse_lines(resp):
    return [ln.encode() for ln in resp.text.splitlines() if ln]


class TestReachesTheCoder:
    def test_the_real_stream_reaches_the_coder_progress_lines(self):
        from localm.plugins.coder.agent.context import _ProgressLines
        from localm.plugins.coder.backends.http import HTTPBackend

        backend = _SlowStuckBackend(capacity=8192)
        client = TestClient(create_app(_EngineWithBackend(backend)))
        resp = _post_messages(client, [
            {"role": "system", "content": "Never refer to yourself in the third person."},
            {"role": "user", "content": "x" * 7000}], stream=True)
        assert resp.status_code == 200, resp.text

        reply = MagicMock()
        reply.status_code = 200
        reply.headers = {}
        reply.__enter__ = lambda self: self
        reply.__exit__ = MagicMock(return_value=False)
        reply.raise_for_status = MagicMock()
        reply.iter_lines.return_value = _sse_lines(resp)
        lines = []
        progress = _ProgressLines(lines.append)
        with patch("requests.post", return_value=reply):
            list(HTTPBackend("http://127.0.0.1:8080/v1", "m").chat_stream(
                [{"role": "user", "content": "hi"}], on_status=progress.status))

        assert any("The context window could not grow" in ln for ln in lines), lines
        assert not any("\\" in ln for ln in lines)

    def test_the_stream_carries_the_code_and_args_for_the_chat_page(self):
        backend = _SlowStuckBackend(capacity=8192)
        client = TestClient(create_app(_EngineWithBackend(backend)))
        resp = _post_messages(client, [
            {"role": "system", "content": "Never refer to yourself in the third person."},
            {"role": "user", "content": "x" * 7000}], stream=True)

        deltas = [json.loads(ln[6:])["choices"][0]["delta"] for ln in resp.text.splitlines()
                  if ln.startswith("data: {") and json.loads(ln[6:]).get("choices")]
        short = [d for d in deltas if d.get("status_code") == "window_short"]
        assert len(short) == 1
        assert short[0]["status_args"] == {"have": "8192", "wanted": "16384"}
