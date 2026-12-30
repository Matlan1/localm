# SPDX-License-Identifier: AGPL-3.0-or-later
"""A context grow on a model split over several GPUs keeps its KV cache in VRAM
only when the growth each card takes fits that card's free VRAM.

The GGUF worker answers the grow check (``_check_context_fit``) with the native
runtime loaded, where no combined split reading is taken and the single-device
readings decline for a load on 2+ GPUs. Each card's growth comes from the
runtime's memory breakdown of the target, live and draft contexts, and each
card's free VRAM from the probe daemon's device inventory."""

import ctypes
import logging
from types import SimpleNamespace

import pytest

from localm.inference.backends.llamacpp import _loader, _sizing
from localm.inference.backends.llamacpp import llama as llama_mod
from localm.inference.backends.llamacpp._breakdown import BreakdownRead, BufferFigures
from localm.inference.backends.llamacpp._draftmodel import DraftModelSource
from localm.inference.backends.llamacpp._worker import GgufWorker
from localm.inference.backends.llamacpp.llama import LlamaCpp

MIB = 1024 ** 2


class _Llm:
    """A loaded model split over ROCm0 and ROCm1: per 1024 cells, *per_kib*
    MiB of KV cache on each card, and *compute* MiB of compute buffer each."""

    _ctx_ptr = 1

    def __init__(self, per_kib=(64, 64), compute=(100, 100), kv_in_ram=False,
                 draft_per_kib=(0, 0), live_compute=(0, 0), readable=True):
        self._offload_kqv = not kv_in_ram
        self.per_kib, self.compute = per_kib, compute
        self.draft_per_kib, self.live_compute = draft_per_kib, live_compute
        self.readable = readable
        self.draft_readable = True
        self.weight_placement = [{"backend": f"ROCm{i}", "mib": 4000.0, "is_ram": False}
                                 for i in range(len(per_kib))]
        self.asked = []

    def measure_breakdown(self, n):
        self.asked.append(n)
        if not self.readable:
            return SimpleNamespace(figures=None, why="a check of the read failed")
        kib = n // 1024
        figures = {"CPU": [500 * MIB, 0, 10 * MIB]}
        for i, (kv, comp) in enumerate(zip(self.per_kib, self.compute, strict=True)):
            figures[f"ROCm{i}"] = [4000 * MIB, kv * kib * MIB, comp * MIB]
        return SimpleNamespace(figures=figures, why="")

    def draft_breakdown(self, n):
        if not self.draft_readable:
            return None
        return {f"ROCm{i}": (kv * (n // 1024) * MIB, 0)
                for i, kv in enumerate(self.draft_per_kib) if kv}

    def live_compute_by_buffer(self):
        return {f"ROCm{i}": c * MIB for i, c in enumerate(self.live_compute)}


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
    monkeypatch.setattr(_sizing, "ENGINE_DECODE_BYTES", 0)
    monkeypatch.setattr(_loader, "native_lib_loaded", lambda: True)
    monkeypatch.setattr(_loader, "gpu_memory_isolated", lambda: None)
    monkeypatch.setattr("localm.discover.load_device_memory_isolated", lambda *a, **k: None)
    monkeypatch.setattr("localm.gpu_usage.raw_reading_is_process_scoped", lambda: False)
    monkeypatch.setattr("localm.gpu_usage.adapter_idle_budget", lambda total, remote=None: None)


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


def test_a_cache_in_system_ram_still_frees_each_cards_live_compute_buffer(monkeypatch):
    # 1024 MiB of KV cache and 100 MiB of compute buffer per card, of which the
    # live context already holds 90 and 60 MiB.
    _cards(monkeypatch, [1040, 1070])
    w = _worker(_Llm(kv_in_ram=True, live_compute=(90, 60)))
    assert w._split_grow_by_card(16384, 4096) == {"ROCm0": 1034 * MIB, "ROCm1": 1064 * MIB}
    assert w._check_context_fit(16384, current_ctx=4096) is True


def test_a_draft_context_is_charged_to_the_card_it_is_on(monkeypatch):
    # The draft KV cache (32 MiB per 1024 cells) is on ROCm1 alone.
    _cards(monkeypatch, [800, 1200])
    w = _worker(_Llm(draft_per_kib=(0, 32)))
    w._spec_kv_per_token = lambda: 32 * 1024
    assert w._split_grow_by_card(16384, 4096) == {"ROCm0": 768 * MIB, "ROCm1": 1152 * MIB}
    assert w._check_context_fit(16384, current_ctx=4096) is True


def test_an_unreadable_draft_context_is_counted_on_every_card_and_said(monkeypatch, caplog):
    llm = _Llm(draft_per_kib=(0, 32))
    llm.draft_readable = False
    w = _worker(llm)
    w._spec_kv_per_token = lambda: 32 * 1024
    with caplog.at_level(logging.WARNING, logger="localm"):
        for _ in range(2):
            assert w._split_grow_by_card(16384, 4096) == {
                "ROCm0": 1152 * MIB, "ROCm1": 1152 * MIB}
    assert caplog.text.count("counted on every GPU") == 1


def _pushed_out(worker, monkeypatch, by_adapter, addresses):
    worker._vram_pushed_out = lambda settle=False: sum(by_adapter.values())
    worker._vram_pushed_out_by_adapter = lambda settle=False: by_adapter
    monkeypatch.setattr(type(worker), "_adapter_pci_addresses", staticmethod(lambda: addresses))


def test_memory_windows_moved_out_counts_on_its_own_card_only(monkeypatch):
    # Each card takes 768 MiB; ROCm1 (bus 0x2e) lost 600 MiB to system memory.
    _cards(monkeypatch, [800, 1400])
    w = _worker(_Llm())
    _pushed_out(w, monkeypatch, {"luid-b": 600 * MIB},
                {"luid-a": (0x2d, 0, 0), "luid-b": (0x2e, 0, 0)})
    assert w._split_pushed_out(["ROCm0", "ROCm1"], {"ROCm0": "0000:2d:00.0",
                                                    "ROCm1": "0000:2e:00.0"}) == {
        "ROCm0": 0, "ROCm1": 600 * MIB}
    assert w._check_context_fit(16384, current_ctx=4096) is True


@pytest.mark.parametrize("addresses, expected", [
    ({"other": (0x00, 2, 0)}, (0, 0)),
    ({}, (600, 600)),
], ids=["another-adapter", "address-unknown"])
def test_memory_moved_out_of_an_adapter_without_a_card(monkeypatch, addresses, expected):
    w = _worker(_Llm())
    _pushed_out(w, monkeypatch, {"other": 600 * MIB}, addresses)
    got = w._split_pushed_out(["ROCm0", "ROCm1"], {"ROCm0": "0000:2d:00.0",
                                                   "ROCm1": "0000:2e:00.0"})
    assert got == {"ROCm0": expected[0] * MIB, "ROCm1": expected[1] * MIB}


@pytest.mark.parametrize("by_adapter", [{"other": 600 * MIB}, {}],
                         ids=["adapter-address-unknown", "no-per-adapter-reading"])
def test_counting_moved_memory_on_every_card_is_said_once(monkeypatch, caplog, by_adapter):
    w = _worker(_Llm())
    _pushed_out(w, monkeypatch, by_adapter, {})
    w._vram_pushed_out = lambda settle=False: 600 * MIB
    pci = {"ROCm0": "0000:2d:00.0", "ROCm1": "0000:2e:00.0"}
    with caplog.at_level(logging.WARNING, logger="localm"):
        for _ in range(2):
            assert w._split_pushed_out(["ROCm0", "ROCm1"], pci) == {
                "ROCm0": 600 * MIB, "ROCm1": 600 * MIB}
    assert caplog.text.count("counted on each of ROCm0, ROCm1") == 1


def test_memory_placed_on_its_card_is_not_reported_as_unplaced(monkeypatch, caplog):
    w = _worker(_Llm())
    _pushed_out(w, monkeypatch, {"b": 600 * MIB}, {"b": (0x2e, 0, 0)})
    with caplog.at_level(logging.WARNING, logger="localm"):
        w._split_pushed_out(["ROCm0", "ROCm1"], {"ROCm0": "0000:2d:00.0",
                                                 "ROCm1": "0000:2e:00.0"})
    assert "counted on each of" not in caplog.text


def test_the_worker_reads_what_was_moved_out_of_each_adapter():
    w = _worker(_Llm())
    w._shared_by_adapter_at_load = {"a": 100 * MIB, "b": 100 * MIB}
    w._shared_gpu_by_adapter = lambda settle=False: {"a": 90 * MIB, "b": 700 * MIB}
    assert w._vram_pushed_out_by_adapter() == {"a": 0, "b": 600 * MIB}


def test_the_probe_answer_is_kept_while_the_live_context_stands(monkeypatch):
    calls = []
    inventory = [{"index": i, "name": f"ROCm{i}", "free": 8000 * MIB, "total": 16384 * MIB,
                  "device_id": f"0000:{0x2d + i:02x}:00.0"} for i in range(2)]
    monkeypatch.setattr(_loader, "gpu_devices_isolated",
                        lambda: calls.append(1) or inventory)
    clock = [100.0]
    monkeypatch.setattr(_sizing.time, "monotonic", lambda: clock[0])
    llm = _Llm()
    w = _worker(llm)
    for _ in range(3):
        assert w._check_context_fit(16384, current_ctx=4096) is True
    assert len(calls) == 1
    llm._ctx_ptr = 2
    w._check_context_fit(16384, current_ctx=4096)
    assert len(calls) == 2
    clock[0] += w._SPLIT_READING_TTL_S + 0.1
    w._check_context_fit(16384, current_ctx=4096)
    assert len(calls) == 3


def test_a_split_load_without_a_breakdown_says_the_growth_was_not_checked(
        monkeypatch, caplog):
    _cards(monkeypatch, [8000, 500])
    w = _worker(_Llm(readable=False))
    with caplog.at_level(logging.WARNING, logger="localm"):
        assert w._check_context_fit(16384, current_ctx=4096) is None
        assert w._check_context_fit(20480, current_ctx=4096) is None
    assert caplog.text.count("was not checked against the free VRAM") == 1
    assert "ROCm0, ROCm1" in caplog.text


def test_a_load_on_one_card_without_a_breakdown_is_not_called_unchecked(caplog):
    llm = _Llm(per_kib=(64,), compute=(100,), readable=False)
    w = _worker(llm)
    with caplog.at_level(logging.WARNING, logger="localm"):
        w._check_context_fit(16384, current_ctx=4096)
    assert "was not checked" not in caplog.text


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
    assert GgufWorker._split_card_reading(["ROCm0", "ROCm1"]) == (
        {"ROCm0": 8384 * MIB, "ROCm1": 500 * MIB},
        {"ROCm0": "0000:2d:00.0", "ROCm1": "0000:2e:00.0"}, [])
    assert [e["pci_bus_id"] for e in asked] == [0x2d, 0x2e]
    assert _worker(_Llm())._check_context_fit(16384, current_ctx=4096) is False


def test_a_load_on_one_card_keeps_the_single_device_check(monkeypatch):
    llm = _Llm(per_kib=(64,), compute=(100,))
    w = _worker(llm)
    assert w._split_grow_by_card(16384, 4096) is None


def test_one_card_with_layers_beside_one_with_the_projector_is_checked(monkeypatch):
    _cards(monkeypatch, [8000, 500])
    llm = _Llm(per_kib=(0, 64), compute=(0, 100))
    figures, llm.weight_placement = llm.measure_breakdown, llm.weight_placement[1:]
    llm.measure_breakdown = lambda n: SimpleNamespace(
        figures={k: v for k, v in figures(n).figures.items() if k != "ROCm0"}, why="")
    w = _worker(llm)
    w.gpu_devices = [{"slot": 0, "units": 0}, {"slot": 1, "units": 20}]
    assert w._check_context_fit(16384, current_ctx=4096) is False
    assert len(w._split_load_cards()) == 2
    _cards(monkeypatch, [500, 8000])
    assert w._check_context_fit(16384, current_ctx=4096) is True


def _read(**cards):
    return BreakdownRead({name: BufferFigures(7 * MIB, c * MIB, k * MIB)
                          for name, (c, k) in cards.items()}, "")


def _bare_llama(mtp=None, draft=None, on_gpu=True):
    llm = object.__new__(LlamaCpp)
    llm._verbose = True
    llm._mtp_ctx_ptr = 1 if mtp is not None else None
    llm._probe_model = lambda: "probe"
    llm._mtp_context_params = lambda n, kqv: ("mtp", n, kqv)
    llm._breakdown_of = lambda model, cp, what: mtp
    llm._source = (None if draft is None else
                   SimpleNamespace(loaded=True, on_gpu=on_gpu, breakdown=lambda n: draft))
    return llm


def test_the_draft_breakdown_adds_the_mtp_and_draft_model_contexts():
    llm = _bare_llama(mtp=_read(ROCm1=(10, 2)), draft=_read(ROCm0=(5, 1), ROCm1=(3, 1)))
    assert llm.draft_breakdown(8192) == {
        "ROCm1": (13 * MIB, 3 * MIB), "ROCm0": (5 * MIB, 1 * MIB)}


@pytest.mark.parametrize("kw, expected", [
    ({}, {}),
    ({"draft": _read(ROCm0=(5, 1)), "on_gpu": False}, {}),
    ({"mtp": BreakdownRead(None, "a check failed")}, None),
    ({"draft": _read(ROCm0=(5, 1)), "mtp": BreakdownRead(None, "x")}, None),
], ids=["no-draft", "draft-on-the-cpu", "mtp-unreadable", "one-of-two-unreadable"])
def test_the_draft_breakdown_of_a_load_without_a_readable_draft(kw, expected):
    assert _bare_llama(**kw).draft_breakdown(8192) == expected


def test_a_draft_model_is_read_on_its_own_metadata_only_handle(monkeypatch):
    loaded, freed = [], []
    monkeypatch.setattr(llama_mod.api, "llama_model_load_from_file",
                        lambda path, params: loaded.append((path, params)) or 99,
                        raising=False)
    monkeypatch.setattr(llama_mod.api, "llama_model_free", freed.append, raising=False)
    class _Target:
        def _breakdown_of(self, model, cp, what):
            return model, cp

    llm = _Target()
    source = DraftModelSource(llm, ctypes.c_void_p(5), 4)
    source._model = None
    source._context_params = lambda n, kqv: (n, kqv)
    source.set_probe("params", "draft.gguf", None)
    assert source.breakdown(4096) == (99, (4096, True))
    assert source.breakdown(8192) == (99, (8192, True))
    assert loaded == [("draft.gguf", "params")]
    source.close()
    assert freed == [99]


def test_the_live_compute_buffers_of_every_context_are_added_per_card(monkeypatch):
    from localm.inference.backends.llamacpp import _breakdown
    held = {1: {"ROCm0": 5, "ROCm1": 6}, 2: {"ROCm1": 1}, 3: {"ROCm0": 2}}
    monkeypatch.setattr(_breakdown, "read_live_compute_by_buffer", held.get)
    llm = object.__new__(LlamaCpp)
    llm._ctx_ptr, llm._mtp_ctx_ptr = 1, 2
    llm._source = SimpleNamespace(_ctx=3)
    assert llm.live_compute_by_buffer() == {"ROCm0": 7, "ROCm1": 7}
    held.pop(2)
    assert llm.live_compute_by_buffer() is None


def test_a_card_that_holds_no_kv_cache_is_still_checked(monkeypatch):
    # ROCm1 takes no layer's KV cache, only its compute buffer's growth.
    _cards(monkeypatch, [8000, 8000])
    llm = _Llm(per_kib=(64, 0), compute=(100, 100))
    w = _worker(llm)
    assert w._split_grow_by_card(16384, 4096) == {"ROCm0": 768 * MIB, "ROCm1": 0}


def test_a_context_recreated_at_the_same_address_is_read_again(monkeypatch):
    calls = []
    w = _worker(_Llm())
    w._split_card_reading = lambda names: calls.append(1)
    w._llm._ctx_capacity = 4096
    w._split_cards_now(["ROCm0"])
    w._split_cards_now(["ROCm0"])
    w._llm._ctx_capacity = 8192
    w._split_cards_now(["ROCm0"])
    assert len(calls) == 2


def test_the_draft_breakdown_is_read_again_once_a_draft_context_is_gone():
    llm = _bare_llama(mtp=_read(ROCm1=(10, 2)))
    assert llm.draft_breakdown(8192) == {"ROCm1": (10 * MIB, 2 * MIB)}
    llm._mtp_ctx_ptr = None
    assert llm.draft_breakdown(8192) == {}


def _vulkan(monkeypatch, used_mib):
    """Two Vulkan cards whose probe reports 16000 MiB free of 16384, with
    Windows' counters reading *used_mib* in use on each."""
    inventory = [{"index": i, "name": f"Vulkan{i}", "free": 16000 * MIB,
                  "total": 16384 * MIB, "device_id": f"0000:{0x2d + i:02x}:00.0"}
                 for i in range(2)]
    monkeypatch.setattr(_loader, "gpu_devices_isolated", lambda: inventory)
    monkeypatch.setattr(_sizing.sys, "platform", "win32")
    rows = [{"luid": f"l{i}", "dedicated": u * MIB, "shared": 0}
            for i, u in enumerate(used_mib)]
    monkeypatch.setattr("localm.gpu_usage.adapter_memory_usage", lambda *a: rows)
    monkeypatch.setattr(GgufWorker, "_adapter_pci_addresses", staticmethod(
        lambda: {"l0": (0x2d, 0, 0), "l1": (0x2e, 0, 0)}))


def test_a_vulkan_card_counts_what_other_processes_hold_on_windows(monkeypatch):
    _vulkan(monkeypatch, [8000, 15884])
    assert GgufWorker._split_card_reading(["Vulkan0", "Vulkan1"])[0] == {
        "Vulkan0": 8384 * MIB, "Vulkan1": 500 * MIB}


def test_a_vulkan_card_without_an_adapter_counter_keeps_the_probes_figure(monkeypatch):
    _vulkan(monkeypatch, [8000])
    free, _pci, uncounted = GgufWorker._split_card_reading(["Vulkan0", "Vulkan1"])
    assert free == {"Vulkan0": 8384 * MIB, "Vulkan1": 16000 * MIB}
    assert uncounted == ["Vulkan1"]


@pytest.mark.parametrize("free_mib, answer", [([8000, 8000], None), ([8000, 500], False)],
                         ids=["fits-the-upper-bound", "short-even-of-the-upper-bound"])
def test_a_card_whose_other_users_cannot_be_read_is_never_called_fitting(
        monkeypatch, caplog, free_mib, answer):
    w = _worker(_Llm())
    free = {f"ROCm{i}": f * MIB for i, f in enumerate(free_mib)}
    w._split_card_reading = lambda names: (free, {n: "" for n in names}, ["ROCm1"])
    with caplog.at_level(logging.WARNING, logger="localm"):
        assert w._check_context_fit(16384, current_ctx=4096) is answer
    assert ("what other programs hold on ROCm1" in caplog.text) is (answer is None)


def test_the_idle_video_memory_budget_is_kept_free_on_each_card(monkeypatch):
    _cards(monkeypatch, [8000, 900])
    monkeypatch.setattr("localm.gpu_usage.adapter_idle_budget", lambda total, remote=None:
                        SimpleNamespace(budget=total - 300 * MIB))
    assert GgufWorker._split_card_reading(["ROCm0", "ROCm1"])[0] == {
        "ROCm0": 7700 * MIB, "ROCm1": 600 * MIB}
