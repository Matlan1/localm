# SPDX-License-Identifier: AGPL-3.0-or-later
"""Available RAM during a model load: a load that memory-maps the model file
trims its own working set on Windows (after the weights load, and whenever
available RAM runs low during it); a load during which available RAM falls
under the floor localm keeps is cancelled, a growth reload then loads the
model again with its earlier window and says memory stopped it, and a first
load fails with a message naming RAM. A dead worker's native lines that name a
GPU fault reach the parent."""

import asyncio
import logging
import threading
from unittest.mock import patch

import pytest

from localm import debuglog, working_set
from localm.inference import http_server as hs
from localm.inference.backends.base import ModelLoadCancelled
from tests._bare_llama import make_bare_llama
from tests.test_context_window_growth import _GrowableBackend
from tests.test_context_capacity_guard import _EngineWithBackend

GIB = 1024 ** 3


@pytest.fixture(autouse=True)
def _clean_registries():
    yield
    for d in (hs._engines, hs._engines_lru, hs._inference_sems, hs._requested_context):
        d.clear()


def test_the_floors_keep_their_order():
    assert 2 * GIB < working_set.LOW_RAM_CANCEL_BYTES < working_set.LOW_RAM_TRIM_BYTES


def test_off_windows_nothing_is_trimmed(monkeypatch):
    monkeypatch.setattr(working_set.sys, "platform", "linux")
    assert working_set.trim_own_working_set() is None
    with working_set.LowRamTrimmer() as t:
        assert t._thread is None


def test_the_trimmer_trims_only_while_ram_is_low(monkeypatch):
    monkeypatch.setattr(working_set.sys, "platform", "win32")
    readings = iter([8 * GIB, 1 * GIB] + [8 * GIB] * 1000)
    monkeypatch.setattr(working_set, "available_ram", lambda: next(readings))
    trimmed = threading.Event()

    def _trim():
        trimmed.set()
        return 512 * 1024 ** 2
    monkeypatch.setattr(working_set, "trim_own_working_set", _trim)
    with working_set.LowRamTrimmer(interval=0.01, spacing=0.0) as t:
        assert trimmed.wait(5)
    assert t.trims == 1 and t.freed == 512 * 1024 ** 2


@pytest.mark.parametrize("mapped,platform,trims", [
    (True, "win32", 1), (False, "win32", 0), (None, "win32", 0), (True, "linux", 0)])
def test_a_mapped_load_on_windows_is_trimmed_once_after_it(monkeypatch, caplog, mapped,
                                                           platform, trims):
    import sys
    monkeypatch.setattr(sys, "platform", platform)
    calls = []
    monkeypatch.setattr(working_set, "trim_own_working_set",
                        lambda: calls.append(1) or 3 * GIB)
    llm = make_bare_llama()
    llm.mmap_mapped = mapped
    with caplog.at_level(logging.INFO, logger="localm"):
        llm._trim_mapped_load(None)
    assert len(calls) == trims
    assert bool([r for r in caplog.records if "trimmed 3.00 GB" in r.getMessage()]) == bool(trims)


class _RamDrainBackend(_GrowableBackend):
    """A growth reload (``ctx_reserve`` set) during which available RAM falls
    under the floor: the load waits for its cancel event and raises
    ``ModelLoadCancelled``; the reading recovers afterwards. Any other load
    succeeds."""

    def __init__(self, capacity, ram):
        super().__init__(capacity)
        self.cancel = None
        self.ram = ram
        self.calls = []
        self.drained = False
        self.cancelled = None
        self._loaded = False

    def set_load_cancel(self, event):
        self.cancel = event

    def load(self):
        self.calls.append(self.ctx_reserve)
        if self.ctx_reserve and not self.drained:
            self.drained = True
            self.ram[0] = 1 * GIB
            try:
                self.cancelled = self.cancel is not None and self.cancel.wait(10)
            finally:
                self.ram[0] = 16 * GIB
            raise ModelLoadCancelled("cancelled")
        super().load()


def _engine_with(backend, monkeypatch, ram):
    monkeypatch.setattr(working_set, "available_ram", lambda: ram[0])
    engine = _EngineWithBackend(backend)
    engine.active_requests = 1
    hs._engines["m"] = engine
    hs._engines_lru.append("m")
    return engine


def test_a_growth_reload_that_drains_ram_is_stopped_and_the_window_stays(monkeypatch, caplog):
    ram = [16 * GIB]
    backend = _RamDrainBackend(100, ram)
    engine = _engine_with(backend, monkeypatch, ram)
    engine.load()
    said = []

    async def _go():
        return await hs.grow_context_window(engine, 200, on_status=said.append)

    with patch("localm.config.load_registry", return_value={}), \
            patch("localm.model_manager.get_model_info", return_value=None), \
            caplog.at_level(logging.WARNING, logger="localm"):
        answering = asyncio.run(_go())
    assert backend.cancelled is True
    assert answering.loaded and answering.context_capacity() == 100
    assert backend.calls[1:] == [hs._CONTEXT_GROW_STEP, 0]
    codes = [getattr(s, "code", None) for s in said]
    assert "window_short_memory" in codes and "window_short" not in codes
    assert [r for r in caplog.records if r.levelno == logging.WARNING
            and "available system RAM fell to 1.00 GB" in r.getMessage()]
    assert answering.context_grow_failed == hs._CONTEXT_GROW_STEP


def test_a_first_load_that_drains_ram_fails_with_a_message_naming_ram(monkeypatch):
    ram = [16 * GIB]
    backend = _RamDrainBackend(100, ram)
    backend.ctx_reserve = 4096
    engine = _EngineWithBackend(backend)
    monkeypatch.setattr(working_set, "available_ram", lambda: ram[0])
    hs._engines["m"] = engine
    hs._engines_lru.append("m")

    async def _go():
        return await hs._switch_load(asyncio.get_running_loop(), "m", engine, preempt=False)

    with pytest.raises(hs.LoadOutOfRam) as ei:
        asyncio.run(_go())
    assert backend.cancelled is True
    assert ei.value.status_code == 503
    assert "available system RAM fell to 1.0 GB" in ei.value.detail
    assert "Close other programs" in ei.value.detail


def test_a_load_with_enough_ram_is_not_cancelled(monkeypatch):
    ram = [16 * GIB]
    backend = _GrowableBackend(100)
    engine = _EngineWithBackend(backend)
    monkeypatch.setattr(working_set, "available_ram", lambda: ram[0])

    async def _go():
        return await hs._switch_load(asyncio.get_running_loop(), "m", engine, preempt=False)

    assert asyncio.run(_go()) is None and engine.loaded


def test_native_lines_naming_a_gpu_fault_reach_the_sink(tmp_path, monkeypatch):
    sink = tmp_path / "trace.gpu-faults"
    monkeypatch.setattr(debuglog, "_native_fault_sink", None)
    debuglog.set_native_fault_sink(str(sink))
    try:
        debuglog.record_native_line("llama_context: n_ctx = 8192")
        debuglog.record_native_line("ggml_cuda: hipErrorOutOfMemory: out of memory")
        debuglog.record_native_line("VK_ERROR_DEVICE_LOST while submitting")
    finally:
        debuglog.set_native_fault_sink(None)
    assert sink.read_text(encoding="utf-8").splitlines() == [
        "ggml_cuda: hipErrorOutOfMemory: out of memory", "VK_ERROR_DEVICE_LOST while submitting"]


def test_the_parent_reads_the_fault_lines_and_removes_them(tmp_path):
    from localm.inference.backends.llamacpp._runner import ModelRunner
    trace = tmp_path / "gguf-worker.trace"
    (tmp_path / "gguf-worker.trace.gpu-faults").write_text("device lost\n", encoding="utf-8")
    r = ModelRunner()
    r._crash_trace_path = trace
    assert r._native_fault_lines() == "device lost"
    r._discard_native_crash_trace()
    assert not (tmp_path / "gguf-worker.trace.gpu-faults").exists()


def test_a_load_outside_a_switch_stops_with_a_message_naming_ram(monkeypatch, caplog):
    ram = [16 * GIB]
    backend = _RamDrainBackend(100, ram)
    backend.ctx_reserve = 4096
    engine = _EngineWithBackend(backend)
    monkeypatch.setattr(working_set, "available_ram", lambda: ram[0])
    with caplog.at_level(logging.WARNING, logger="localm"), \
            pytest.raises(working_set.LoadOutOfRamError) as ei:
        engine.load()
    assert backend.cancelled is True
    assert "available system RAM fell to 1.0 GB" in str(ei.value)
    assert backend.cancel is None, "the engine's own cancel event is removed after the load"
    assert [r for r in caplog.records if "stopped loading" in r.getMessage()]
