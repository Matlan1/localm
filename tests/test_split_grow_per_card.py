# SPDX-License-Identifier: AGPL-3.0-or-later
"""A context grow on a model split over several GPUs keeps its KV cache in VRAM
only when the growth each card takes fits that card's free VRAM.

The GGUF worker answers the grow check (``_check_context_fit``) with the native
runtime loaded, where no combined split reading is taken and the single-device
readings decline for a load on 2+ GPUs. Each card's growth comes from the
runtime's memory breakdown of the target and the live context, and each card's
free VRAM from the probe daemon's device inventory."""

import logging
from types import SimpleNamespace

import pytest

from localm.inference.backends.llamacpp import _loader
from localm.inference.backends.llamacpp._worker import GgufWorker

MIB = 1024 ** 2


class _Llm:
    """A loaded model split over ROCm0 and ROCm1: per 1024 cells, *per_kib*
    MiB of KV cache on each card, and *compute* MiB of compute buffer each."""

    def __init__(self, per_kib=(64, 64), compute=(100, 100), kv_in_ram=False):
        self._offload_kqv = not kv_in_ram
        self.per_kib, self.compute = per_kib, compute
        self.asked = []

    def measure_breakdown(self, n):
        self.asked.append(n)
        kib = n // 1024
        figures = {"CPU": [500 * MIB, 0, 10 * MIB]}
        for i, (kv, comp) in enumerate(zip(self.per_kib, self.compute, strict=True)):
            figures[f"ROCm{i}"] = [4000 * MIB, kv * kib * MIB, comp * MIB]
        return SimpleNamespace(figures=figures, why="")


def _worker(llm):
    w = GgufWorker(model_path="model.gguf", mmproj_path=None, n_ctx=4096,
                   n_gpu_layers=99, n_ctx_max=None, n_ctx_grow=4096)
    w._llm = llm
    w._spec_kv_per_token = lambda: 0
    return w


def _cards(monkeypatch, free_mib):
    """The probe daemon's inventory: ROCm<i> with *free_mib[i]* MiB free."""
    inventory = [{"index": i, "name": f"ROCm{i}", "free": f * MIB, "total": 16384 * MIB,
                  "device_id": f"0000:{0x2d + i:02x}:00.0"}
                 for i, f in enumerate(free_mib)]
    monkeypatch.setattr(_loader, "gpu_devices_isolated", lambda: inventory)


@pytest.fixture(autouse=True)
def _inside_the_worker(monkeypatch):
    monkeypatch.setattr(_loader, "native_lib_loaded", lambda: True)
    monkeypatch.setattr(_loader, "gpu_memory_isolated", lambda: None)
    monkeypatch.setattr("localm.discover.load_device_memory_isolated", lambda *a, **k: None)
    monkeypatch.setattr("localm.gpu_usage.raw_reading_is_process_scoped", lambda: False)


def test_a_grow_that_one_card_cannot_hold_keeps_the_kv_cache_in_system_ram(
        monkeypatch, caplog):
    # 4096 -> 16384 cells adds 768 MiB of KV cache on each card; ROCm1 has 500 MiB.
    _cards(monkeypatch, [8000, 500])
    w = _worker(_Llm())
    with caplog.at_level(logging.WARNING, logger="localm"):
        assert w._check_context_fit(16384, current_ctx=4096) is False
    assert "ROCm1" in caplog.text


def test_a_grow_every_card_holds_keeps_the_kv_cache_in_vram(monkeypatch):
    _cards(monkeypatch, [8000, 900])
    llm = _Llm()
    assert _worker(llm)._check_context_fit(16384, current_ctx=4096) is True
    assert llm.asked == [16384, 4096]


def test_each_card_is_charged_its_own_share_not_half_the_total(monkeypatch):
    # The KV cache is uneven: 96 MiB per 1024 cells on ROCm0, 32 on ROCm1. The
    # whole growth (1536 MiB) fits the 1700 MiB free summed, but ROCm0 takes
    # 1152 MiB and has 1000.
    _cards(monkeypatch, [1000, 700])
    w = _worker(_Llm(per_kib=(96, 32)))
    assert w._split_grow_by_card(16384, 4096) == {"ROCm0": 1152 * MIB, "ROCm1": 384 * MIB}
    assert w._check_context_fit(16384, current_ctx=4096) is False


def test_a_cache_in_system_ram_is_charged_whole_on_each_card(monkeypatch):
    _cards(monkeypatch, [8000, 900])
    llm = _Llm(kv_in_ram=True)
    w = _worker(llm)
    assert w._split_grow_by_card(16384, 4096) == {"ROCm0": 1124 * MIB, "ROCm1": 1124 * MIB}
    assert w._check_context_fit(16384, current_ctx=4096) is False
    assert llm.asked == [16384, 16384]


def test_an_unreadable_card_is_reported_not_passed_silently(monkeypatch, caplog):
    monkeypatch.setattr(_loader, "gpu_devices_isolated", lambda: None)
    w = _worker(_Llm())
    with caplog.at_level(logging.WARNING, logger="localm"):
        assert w._check_context_fit(16384, current_ctx=4096) is None
        assert w._check_context_fit(20480, current_ctx=4096) is None
    assert caplog.text.count("could not be read") == 1


def test_a_process_scoped_reading_is_corrected_per_card(monkeypatch):
    _cards(monkeypatch, [16000, 16000])
    monkeypatch.setattr("localm.gpu_usage.raw_reading_is_process_scoped", lambda: True)
    asked = []

    def used(entries):
        asked.extend(entries)
        return {0: 8000 * MIB, 1: 15884 * MIB}
    monkeypatch.setattr("localm.gpu_usage.device_global_used_bytes", used)
    assert GgufWorker._split_card_free(["ROCm0", "ROCm1"]) == {
        "ROCm0": 8384 * MIB, "ROCm1": 500 * MIB}
    assert [e["pci_bus_id"] for e in asked] == [0x2d, 0x2e]
    assert _worker(_Llm())._check_context_fit(16384, current_ctx=4096) is False


def test_a_load_on_one_card_keeps_the_single_device_check(monkeypatch):
    llm = _Llm(per_kib=(64,), compute=(100,))
    w = _worker(llm)
    assert w._split_grow_by_card(16384, 4096) is None
