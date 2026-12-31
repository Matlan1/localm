# SPDX-License-Identifier: AGPL-3.0-or-later
"""Multi-GPU placement on a box whose integrated GPU llama.cpp may leave out:
the main GPU's messages and numbering on every path, a runtime that keeps the
integrated GPU, probes that did not finish, probe counts, HF loads on one
chosen GPU, the worker and native classes writing a parent-resolved main GPU,
and the peers asked to free VRAM.
"""

import asyncio
import contextlib
from types import SimpleNamespace
from unittest import mock

import pytest

from localm import discover
from localm.inference.backends.gguf import GgufBackend
from localm.inference.backends.llamacpp import _loader
from tests.test_implicit_split_fit import (
    _config, _registry, _tiny_model, _torch_readings)
from tests.test_multigpu_config_placement import (
    _backend, _box, _load, _worker_writes)

GiB = 1024 ** 3


def _registry_keeping_igpu(gpus):
    """A runtime registry that types every GPU, the integrated one included,
    as a plain GPU: llama.cpp then keeps the integrated GPU."""
    return [{"index": i, "name": f"CUDA{i}", "description": "",
             "type": _loader.GGML_DEV_TYPE_GPU, "free": g["free"], "total": g["total"]}
            for i, g in enumerate(gpus)]


def _mb_readings(*specs):
    """Torch readings from ``(free_bytes, integrated)`` pairs, total = free + 10."""
    return [{"index": i, "name": f"gpu{i}", "free": f, "total": f + 10,
             "free_scope": discover.FREE_SCOPE_DEVICE, "integrated": ig}
            for i, (f, ig) in enumerate(specs)]


def _fit_backend(tmp_path):
    b = GgufBackend(str(_tiny_model(tmp_path, vocab=5000)), n_ctx=4096,
                    n_gpu_layers=99)
    b._VRAM_OVERHEAD_BYTES = 1000
    b._gguf_kv_bpt = 10
    return b


def _warnings(caplog):
    return [r.getMessage() for r in caplog.records if r.levelname == "WARNING"]


class TestMainGpuMessagesNameTheConfiguredGpu:
    """A main GPU decided in the parent is named by its torch index, and the
    worker gets exactly the chosen GPUs as llama.cpp devices."""

    def _run(self, tmp_path, gpus, cfg, caplog):
        with caplog.at_level("WARNING", logger="localm"):
            params = _load(_backend(tmp_path), gpus, _registry(gpus), cfg)
        return params, [d["slot"] for d in params["gpu_devices"]], _warnings(caplog)

    def test_a_one_gpu_choice_other_than_the_main_gpu(self, tmp_path, caplog):
        gpus = _torch_readings((2.0, True), (20.0, False), (20.0, False))
        cfg = _config(gpu_split_indices=[2], gpu_split_ratios=None, main_gpu_index=1)
        params, devices, warned = self._run(tmp_path, gpus, cfg, caplog)
        assert devices == [1]
        assert params["main_gpu"] == 1
        assert warned == ["main_gpu_index=1 is not one of the GPUs this load uses "
                          "(2); GPU 2 is the primary instead"]

    def test_a_split_that_leaves_the_main_gpu_out(self, tmp_path, caplog):
        gpus = _torch_readings((2.0, True), (20.0, False), (20.0, False), (20.0, False))
        cfg = _config(gpu_split_indices=[2, 3], gpu_split_ratios=None, main_gpu_index=1)
        params, devices, warned = self._run(tmp_path, gpus, cfg, caplog)
        assert devices == [1, 2]
        assert params["main_gpu"] == 1
        assert warned == ["main_gpu_index=1 is not one of the GPUs this load uses "
                          "(2, 3); GPU 2 is the primary instead"]

    def test_a_stale_main_gpu_is_warned_once_by_its_own_number(self, tmp_path, caplog):
        gpus = _torch_readings((2.0, True), (20.0, False), (20.0, False))
        cfg = _config(gpu_split_indices=[1, 2], gpu_split_ratios=None, main_gpu_index=9)
        params, devices, warned = self._run(tmp_path, gpus, cfg, caplog)
        assert devices == [0, 1] and params["main_gpu"] == 0
        assert len(warned) == 1 and warned[0].startswith("main_gpu_index=9 ")
        assert not any("integrated" in w for w in warned)


class TestMainGpuOnEveryRenumberedPath:
    """With no gpu_split_indices on a box whose integrated GPU llama.cpp leaves
    out, main_gpu_index reaches the worker as a llama.cpp device, whether the
    implicit fit narrows the load or llama.cpp's default split stands."""

    def test_a_one_gpu_fit_on_the_configured_main_gpu_is_quiet(self, tmp_path, caplog):
        gpus = _mb_readings((2_000_000_000, True), (60_000_000, False),
                            (30_000_000, False))
        cfg = _config(gpu_split_indices=None, main_gpu_index=1)
        with caplog.at_level("WARNING", logger="localm"):
            params = _load(_fit_backend(tmp_path), gpus, _registry(gpus), cfg)
            writes = _worker_writes(params, cfg, gpus)
        assert writes == (discover._LLAMA_SPLIT_MODE_NONE, 0, None)
        assert _warnings(caplog) == []

    def test_a_model_larger_than_the_main_gpu_uses_no_other_one(self, tmp_path, caplog):
        gpus = _mb_readings((2_000_000_000, True), (50_000_000, False),
                            (50_000_000, False), (30_000_000, False))
        cfg = _config(gpu_split_indices=None, main_gpu_index=2)
        with caplog.at_level("WARNING", logger="localm"):
            params = _load(_fit_backend(tmp_path), gpus, _registry(gpus), cfg)
            writes = _worker_writes(params, cfg, gpus)
        assert writes == (discover._LLAMA_SPLIT_MODE_NONE, 1, None), "main_gpu_index=2 is llama.cpp device 1"
        assert _warnings(caplog) == []

    def test_a_full_main_gpu_sends_the_load_to_no_other_one(self, tmp_path, caplog):
        gpus = _mb_readings((2_000_000_000, True), (2_000, False),
                            (60_000_000, False))
        cfg = _config(gpu_split_indices=None, main_gpu_index=1)
        b = _fit_backend(tmp_path)
        with caplog.at_level("WARNING", logger="localm"):
            params = _load(b, gpus, _registry(gpus), cfg)
            writes = _worker_writes(params, cfg, gpus)
        assert writes == (discover._LLAMA_SPLIT_MODE_NONE, 0, None)
        assert b.load_gpu_index == 1
        assert _warnings(caplog) == []

    def test_the_main_gpu_is_renumbered(self, tmp_path):
        gpus = _torch_readings((0.45, True), (23.0, False), (23.0, False))
        cfg = _config(gpu_split_indices=None, main_gpu_index=2)
        params = _load(_backend(tmp_path), gpus, _registry(gpus), cfg)
        assert _worker_writes(params, cfg, gpus) == (
            discover._LLAMA_SPLIT_MODE_NONE, 1, None)

    def test_without_an_integrated_gpu_too(self, tmp_path):
        gpus = _torch_readings((23.0, False), (23.0, False))
        cfg = _config(gpu_split_indices=None, main_gpu_index=1)
        params = _load(_backend(tmp_path), gpus, _registry(gpus), cfg)
        assert _worker_writes(params, cfg, gpus) == (discover._LLAMA_SPLIT_MODE_NONE, 1, None)


class TestAChosenGpuThatCannotBeUsed:
    """No load moves to another GPU by itself: it is refused with one sentence."""

    @staticmethod
    def _refused(gpus, registry, cfg, **box):
        with _box(gpus, registry, **box), mock.patch("localm.config.load_config", return_value=_config(**cfg)), \
                mock.patch.object(discover, "left_out_note", lambda: ""):
            return discover.unusable_choice_refusal()

    @pytest.mark.parametrize("cfg", [dict(gpu_split_indices=None, main_gpu_index=0),
                                     dict(gpu_split_indices=[0], main_gpu_index=None)])
    def test_an_integrated_one(self, cfg):
        gpus = _torch_readings((2.0, True), (20.0, False), (20.0, False))
        assert self._refused(gpus, _registry(gpus), cfg) == (
            "GPU 0 (gpu0) is an integrated GPU. llama.cpp does not use it while a discrete GPU is present. "
            "Nothing was started on another card.")

    @pytest.mark.parametrize("cfg, said", [
        (dict(gpu_split_indices=None, main_gpu_index=1), "which graphics card is GPU 1"),
        (dict(gpu_split_indices=[0, 1], main_gpu_index=None), "which graphics cards are GPU 0 and GPU 1"),
        (dict(gpu_split_indices=[0, 1, 2], main_gpu_index=None), None),
        (dict(gpu_split_indices=None, main_gpu_index=None), None)])
    def test_one_that_cannot_be_told_from_the_others(self, cfg, said):
        gpus = _torch_readings((20.0, False), (10.0, False), (10.0, False))
        told = {"names": {str(n): "RTX A4000" for n in range(3)}, "news": []}
        refused = self._refused(gpus, None, dict(cfg, gpu_choice=told))
        assert refused == (said and f"LocaLM cannot tell right now {said}. Nothing was started on another card.")
        assert self._refused(gpus, None, cfg) is None, "never told: the saved number counts as before"

    def test_it_is_asked_once_more_and_the_page_offers_the_cards(self, monkeypatch):
        gpus = _torch_readings((20.0, False), (10.0, False), (10.0, False))
        told = {"names": {"1": "RTX A4000"}, "news": []}
        cfg = _config(gpu_split_indices=None, main_gpu_index=1, gpu_choice=told)
        answers, asked = [], []
        monkeypatch.setattr(discover, "_why_not_told", lambda chosen, cfg: answers.pop(0))
        monkeypatch.setattr(discover, "request_gpu_reenumeration", lambda: asked.append(1))
        with _box(gpus, _registry(gpus)), mock.patch("localm.config.load_config", return_value=cfg), \
                mock.patch.object(discover, "left_out_note", lambda: ""):
            answers[:] = ["no answer", ""]
            assert discover.unusable_choice_refusal() is None and asked == [1] and discover.unclear_cards() == []
            answers[:] = ["no answer", "no answer"]
            assert discover.unusable_choice_refusal() and asked == [1, 1]
            answers[:] = ["no answer", ""]
            assert discover.unclear_cards() == [{"number": 1, "card": "RTX A4000", "missing": 1, "unclear": True}]
            assert discover.unclear_cards() == [] and discover.unclear_cards() == [], "told again, and not asked any more"
            answers[:] = ["no answer", "no answer"]
            assert discover.unusable_choice_refusal()
            monkeypatch.setattr(discover, "_cards_by_number", lambda: None)
            assert [c["number"] for c in discover.cards_to_choose()] == [0, 1, 2]
            cfg["main_gpu_index"] = 0
            assert discover.unclear_cards() == [], "another choice was made"

    def test_a_card_chosen_then_is_kept_by_its_id(self, monkeypatch):
        from localm import card_code, gpu_choice
        kept = []
        monkeypatch.setattr(gpu_choice, "choose", lambda *a: kept.append(a))
        monkeypatch.setattr(discover, "_cards_by_number", lambda: None)
        monkeypatch.setattr(card_code, "nvidia_ids", lambda: {0x0b: "GPU-n"})
        monkeypatch.setattr(discover, "native_gpu_devices", lambda: [
            {"index": i, "name": "AMD Radeon RX 9070 XT", "device_id": f"0000:{b}:00.0"} for i, b in enumerate(("0a", "0b"))])
        monkeypatch.setattr(discover, "_unclear_choice", [1])
        for number in (0, 1, None):
            discover.choose_card(number)
        assert discover._unclear_choice is None
        listed = {"pci:0a": "RX 9070 XT", "GPU-n": "RX 9070 XT"}
        assert kept == [(0, "RX 9070 XT", "pci:0a", listed), (1, "RX 9070 XT", "GPU-n", listed), (None,)]

    @pytest.mark.parametrize("saved, planned, main", [
        (dict(main_gpu_index=1), dict(main_gpu_index=1, gpu_split_indices=[1]), 1),
        (dict(main_gpu_index=1), dict(main_gpu_index=0), 0), (dict(main_gpu_index=None), dict(main_gpu_index=None), 0),
        (dict(main_gpu_index=1, gpu_split_indices=[0, 1]), dict(main_gpu_index=1, gpu_split_indices=[1]), 0)])
    def test_a_saved_number_that_was_never_told_is_still_the_main_gpu(self, saved, planned, main):
        assert discover.main_gpu_of_its_own(saved, planned) == main

    @pytest.mark.parametrize("main", [1, 2])
    def test_a_known_one_is_used(self, main):
        gpus = _torch_readings((2.0, True), (20.0, False), (20.0, False))
        assert self._refused(gpus, _registry(gpus), dict(gpu_split_indices=None, main_gpu_index=main)) is None

    @pytest.mark.parametrize("chosen, refused", [(dict(gpu_split_indices=None, main_gpu_index=1), True),
                                                 (dict(gpu_split_indices=[1], main_gpu_index=0), True),
                                                 (dict(gpu_split_indices=[0, 1], main_gpu_index=None), False)])
    def test_one_llama_cpp_cannot_compute_on(self, monkeypatch, chosen, refused):
        from localm.card_code import Unfit
        gpus = _torch_readings((20.0, False), (20.0, False))
        monkeypatch.setattr(discover, "left_out_cards", lambda readings: {1: Unfit("GTX 980", "5.2", 2, "none", "chat")})
        monkeypatch.setattr(Unfit, "sentence", lambda self: f"{self.name} is not used for {self.use}.")
        with _box(gpus, _registry(gpus)), mock.patch("localm.config.load_config", return_value=_config(**chosen)), \
                mock.patch.object(discover, "left_out_note", lambda: "said"):
            said = discover.unusable_choice_refusal()
        assert said == ("GTX 980 is not used for chat. Nothing was started on another card." if refused else None)

    def test_a_load_asks_first(self, monkeypatch):
        from localm.inference import load_lease
        from localm.inference.backends.base import ChosenCardMissingError
        monkeypatch.setattr(discover, "missing_cards_refusal", lambda: None)
        monkeypatch.setattr(discover, "native_backend_has_gpu", lambda: True)
        monkeypatch.setattr(discover, "unusable_choice_refusal", lambda: "GPU 1 is not used.")
        with pytest.raises(ChosenCardMissingError, match="GPU 1 is not used"):
            load_lease.require_card()
        load_lease.require_card(llama=False)
        load_lease.require_card(on_cpu=True)

    def test_where_only_llama_cpp_lists_the_gpus_its_numbers_count(self):
        registry = _registry(_torch_readings((20.0, False), (20.0, False)))
        with _box([], registry, last=False), mock.patch(
                "localm.config.load_config", return_value=_config(gpu_split_indices=None, main_gpu_index=1)):
            assert [(c["index"], c["slot"]) for c in discover.chosen_cards()] == [(1, 1)]

    @pytest.mark.parametrize("numbering, ids, chosen, slots", [      # no slots: refused, without an id used as saved
        ("driver", {}, [1], None), ("driver", {"1": "pci:0a"}, [1], [0]), ("driver", {"1": "pci:33"}, [1], None),
        ("driver", {"0": "pci:33", "1": "pci:0b"}, [0, 1], [1]), ("driver", {"0": "pci:33", "1": "pci:34"}, [0, 1], None),
        ("driver", {"0": "pci:33", "1": "pci:34", "2": "pci:35"}, [0, 1, 2], None),
        ("nvidia-smi", {}, [1], None), ("nvidia-smi", {"1": "GPU-x"}, [1], None),
        ("nvidia-smi", {"1": "GPU-n"}, [1], [2])])
    def test_where_the_numbers_are_not_the_runtimes_the_kept_id_tells(self, monkeypatch, numbering, ids, chosen, slots):
        from localm import card_code
        gpus = [dict(g, numbering=numbering, source="linux-drm" if numbering == "driver" else numbering) for g in _torch_readings((20.0, False), (20.0, False), (20.0, False))]
        registry = [dict(d, device_id=f"0000:{b}:00.0") for d, b in zip(_registry(gpus), ("0a", "0b", "0c"), strict=True)]
        monkeypatch.setattr(card_code, "nvidia_ids", lambda: {0x0c: "GPU-n"})
        cfg = _config(gpu_split_indices=chosen, main_gpu_index=None, gpu_choice={
            "names": dict.fromkeys(ids, "RTX A4000"), "news": [], "ids": ids})
        with _box(gpus, registry), mock.patch("localm.config.load_config", return_value=cfg), \
                mock.patch.object(discover, "left_out_note", lambda: ""):
            cards, refused = discover.chosen_cards(), discover.unusable_choice_refusal()
        assert [c["slot"] for c in cards or []] == (slots or [])
        assert (refused is None) is (bool(slots) or not ids)

    @pytest.mark.parametrize("choice", [
        {"names": {"1": "B"}, "ids": {"1": "pci:0b"}}, {"names": {"1": "B"}, "ids": {"1": "pci:0b"}, "namer": "runtime"},
        {"names": {}, "ids": {}, "listed": {"1": ["pci:0b", "B"]}}])
    @pytest.mark.parametrize("names, slot, listed", [
        (("A", "B"), [1], [1]), (("B", "A"), None, []), (("A", "gfx1"), [1], []), (("B", "B"), [1], [1])])
    def test_a_slot_with_another_card_is_not_the_chosen_one(self, monkeypatch, names, slot, listed, choice):
        from localm import card_code
        monkeypatch.setattr(card_code, "nvidia_ids", lambda: {})
        monkeypatch.setattr(discover, "_runtime_device_registry", lambda: [
            {"index": i, "type": 1, "name": n, "description": n, "device_id": f"0000:0{b}:00.0"} for i, (n, b) in enumerate(zip(names, "ab", strict=True))])
        cfg = {"gpu_choice": dict(choice, news=[])}
        with mock.patch("localm.config.load_config", return_value=cfg):
            found = discover._on_the_runtimes_list([1])
        slots = None if found is None else [c["slot"] for c in found]
        assert slots == (listed if "namer" in choice or "listed" in choice else slot)

    def test_a_chosen_gpu_that_tells_no_free_memory_is_used(self):
        gpus = [dict(g, free=None) for g in _torch_readings((20.0, False), (20.0, False))]
        with _box(gpus, _registry(gpus)), mock.patch(
                "localm.config.load_config", return_value=_config(gpu_split_indices=[1, 0], main_gpu_index=None)):
            cards = discover.chosen_cards()
            assert [(c["index"], c["units"]) for c in cards] == [(1, 1), (0, 1)]
            assert {c["total"] for c in cards} == {21 * GiB}
            assert discover.gguf_split_devices(gpus=gpus)[0] is None, "no plan by free memory"
            assert discover.implicit_split_capacity(_config(gpu_split_indices=None, main_gpu_index=1)) == {}

    @pytest.mark.parametrize("runtime, registry, asked, numbers", [
        ("ggml-hip.so", ["0b", "0a"], False, {0x0b: 0, 0x0a: 1}), ("ggml-hip.so", ["0b", "0a"], True, {0x0a: 0, 0x0b: 1}),
        ("ggml-hip.so", None, False, {0x0a: 0, 0x0b: 1}), ("ggml-hip.so", ["0b"], False, {0x0b: 0}),
        ("ggml-cpu.so", ["0b", "0a"], False, {0x0a: 0, 0x0b: 1})])
    def test_the_drivers_list_takes_the_numbers_of_the_runtime(self, monkeypatch, runtime, registry, asked, numbers):
        monkeypatch.setattr(discover, "_cuda_numbers_kept", (None, 0.0, None))
        monkeypatch.setattr(discover, "_native_backend_ggml_names", lambda: [runtime])
        monkeypatch.setattr(discover, "_isolated_torch_unanswered", True)
        monkeypatch.setattr(discover, "_runtime_device_registry", lambda: registry and [
            {"type": 1, "device_id": f"0000:{b}:00.0"} for b in registry])
        found = discover._driver_numbering([{"index": i, "pci_bus_id": b, "numbering": "driver"}
                                            for i, b in enumerate((0x0a, 0x0b))], asked)
        assert {g["pci_bus_id"]: g["index"] for g in found} == numbers
        renumbered = runtime == "ggml-hip.so" and bool(registry) and not asked
        assert {g["numbering"] for g in found} == {"torch" if renumbered else "driver"}

    @pytest.mark.parametrize("own_numbers, split", [(True, [1]), (False, None)])
    def test_one_gpu_of_pytorch_is_not_all_of_vulkan(self, own_numbers, split):
        gpus, cfg = _torch_readings((20.0, False)), _config(gpu_split_indices=None, main_gpu_index=1)
        with _box(gpus, []), mock.patch.object(discover, "_native_gpu_index_space_is_opaque", return_value=own_numbers):
            assert discover.llama_settings(cfg)["gpu_split_indices"] == split


class TestARuntimeThatKeepsTheIntegratedGpu:
    """A runtime that types the integrated GPU as a plain GPU keeps it in
    llama.cpp's device list, so torch's numbering is llama.cpp's."""

    def test_a_configured_split_applies_unchanged(self, tmp_path):
        gpus = _torch_readings((2.0, True), (20.0, False), (20.0, False))
        cfg = _config(gpu_split_indices=[1, 2], gpu_split_ratios=[3.0, 1.0],
                      main_gpu_index=None)
        params = _load(_backend(tmp_path), gpus, _registry_keeping_igpu(gpus), cfg)
        assert params["gpu_split_ratios"] is None
        assert _worker_writes(params, cfg, gpus)[2] == pytest.approx(
            [0, 3.0, 1.0, 0, 0, 0, 0, 0])

    def test_a_one_gpu_choice_of_the_integrated_gpu_loads_there(self, tmp_path):
        gpus = _torch_readings((2.0, True), (20.0, False))
        cfg = _config(gpu_split_indices=[0], gpu_split_ratios=None)
        params = _load(_backend(tmp_path), gpus, _registry_keeping_igpu(gpus), cfg)
        assert params["gpu_split_ratios"] == {0: 1.0}

    def test_the_implicit_fit_plans_over_every_gpu(self, tmp_path):
        # Over the discrete GPUs alone the 30 MB one would take the output
        # layer and be left out; over all three the 30 MB GPU is left out and
        # the load splits over the integrated GPU and the 50 MB discrete GPU.
        gpus = _mb_readings((50_000_000, True), (50_000_000, False),
                            (30_000_000, False))
        b = _fit_backend(tmp_path)
        params = _load(b, gpus, _registry_keeping_igpu(gpus),
                       _config(gpu_split_indices=None, main_gpu_index=None))
        assert sorted(params["gpu_split_ratios"]) == [0, 1]
        assert b._fit_source_index == {0: 0, 1: 1, 2: 2}


class TestATrailingIntegratedGpu:
    """An integrated GPU torch numbers after the discrete ones is still left
    out of llama.cpp's device list; the numbering is not mistaken for one in
    which llama.cpp keeps every GPU."""

    def test_a_trailing_integrated_gpu_is_still_left_out(self, tmp_path):
        gpus = _mb_readings((2_000, False), (60_000_000, True))
        params = _load(_fit_backend(tmp_path), gpus, _registry(gpus),
                       _config(gpu_split_indices=None, main_gpu_index=None))
        assert params["gpu_split_ratios"] is None
        assert _worker_writes(params, _config(gpu_split_indices=None), gpus) == (
            discover._LLAMA_SPLIT_MODE_LAYER, 0, None)

    def test_a_split_naming_a_trailing_integrated_gpu_is_refused(self, tmp_path):
        gpus = _torch_readings((20.0, False), (20.0, False), (2.0, True))
        cfg = _config(gpu_split_indices=[1, 2], gpu_split_ratios=None)
        with pytest.raises(discover.GpuSplitConfigError, match="GPU 2"):
            _load(_backend(tmp_path), gpus, _registry(gpus), cfg)

    def test_a_main_gpu_naming_a_trailing_integrated_gpu_is_refused(self, tmp_path):
        gpus = _torch_readings((20.0, False), (20.0, False), (2.0, True))
        cfg = _config(gpu_split_indices=None, main_gpu_index=2)
        with pytest.raises(discover.GpuSplitConfigError, match="GPU 2"):
            _load(_backend(tmp_path), gpus, _registry(gpus), cfg)


class TestAProbeThatDidNotFinish:
    """A timed-out or busy probe never sends the configured split to the
    worker in torch's numbering."""

    def test_a_served_reading_is_still_renumbered(self, tmp_path):
        gpus = _torch_readings((2.0, True), (20.0, False), (20.0, False))
        cfg = _config(gpu_split_indices=[1, 2], gpu_split_ratios=[3.0, 1.0],
                      main_gpu_index=2)
        params = _load(_backend(tmp_path), gpus, _registry(gpus), cfg,
                       status=discover.GPU_PROBE_TIMEOUT, last=False)
        assert _worker_writes(params, cfg, gpus) == (
            discover._LLAMA_SPLIT_MODE_LAYER, 1,
            pytest.approx([3.0, 1.0, 0, 0, 0, 0, 0, 0]))

    def test_no_reading_keeps_llamacpps_default_split(self, tmp_path, caplog):
        cfg = _config(gpu_split_indices=[1, 2], gpu_split_ratios=[3.0, 1.0],
                      main_gpu_index=None)
        with caplog.at_level("WARNING", logger="localm"):
            params = _load(_backend(tmp_path), [], [], cfg,
                           status=discover.GPU_PROBE_BUSY, last=False)
        assert params["gpu_split_ratios"] == {}
        assert _worker_writes(params, cfg, []) == (
            discover._LLAMA_SPLIT_MODE_LAYER, 0, None)
        assert any("keeping llama.cpp's default split" in w for w in _warnings(caplog))


class TestNoExtraProbes:
    """The placement reuses a reading the caller already took, and the GPU
    registry heartbeat never probes."""

    @pytest.mark.parametrize("ratios", [[3.0, 1.0], None])
    def test_a_load_without_an_integrated_gpu_probes_no_more(self, tmp_path, ratios):
        gpus = _torch_readings((20.0, False), (20.0, False))
        cfg = _config(gpu_split_indices=[0, 1], gpu_split_ratios=ratios)
        with_placement, without = [], []
        _load(_backend(tmp_path), gpus, _registry(gpus), cfg, last=False,
              calls=with_placement)
        with mock.patch.object(discover, "configured_split_placement",
                               lambda *a, **k: None):
            _load(_backend(tmp_path), gpus, _registry(gpus), cfg, last=False,
                  calls=without)
        assert len(with_placement) == len(without)

    def test_an_embedder_load_probes_no_more(self, monkeypatch, tmp_path):
        class _Runner:
            def spawn_and_load(self, params, timeout=None):
                return {"dim": 768, "n_ctx": 512}

        model_file = tmp_path / "embed.gguf"
        model_file.write_bytes(b"\0" * (2 * 1024 * 1024))
        gpus = _torch_readings((20.0, False), (20.0, False))
        cfg = _config(gpu_split_indices=[0, 1], gpu_split_ratios=[1.0, 1.0])
        monkeypatch.setattr("localm.inference._embedder_runner.EmbedderRunner", _Runner)
        from localm.inference.embedder import IsolatedEmbedder
        counts = []
        for placement in (True, False):
            calls = []
            patch = (contextlib.nullcontext() if placement else
                     mock.patch.object(discover, "configured_split_placement",
                                       lambda *a, **k: None))
            with _box(gpus, _registry(gpus), calls=calls), patch, \
                    mock.patch("localm.config.load_config", return_value=cfg):
                IsolatedEmbedder(str(model_file))
            counts.append(len(calls))
        assert counts[0] == counts[1]

    def _sync(self, monkeypatch, cfg, gpus, *, engines=None, active=None, last=True):
        from localm.inference import http_server
        written, calls = {}, []
        monkeypatch.setattr(http_server, "_gpu_coord",
                            {"instance_id": "i", "port": 1})
        monkeypatch.setattr(http_server, "_engines", engines or {})
        monkeypatch.setattr(http_server, "_active_model_name", active)
        monkeypatch.setattr(http_server, "_loaded_model_identities", lambda: [])
        monkeypatch.setattr(http_server, "_model_file_size", lambda n: None)
        with _box(gpus, _registry(gpus), calls=calls, last=last), \
                mock.patch("localm.config.load_config", return_value=cfg):
            written.update(http_server._gpu_status() or {})
        return written["gpu_index"], len(calls)

    @pytest.mark.parametrize("split,main,last,expected", [
        ([1], None, True, 1), ([1], None, False, 1), ([5], 1, True, 1),
        ([0], 1, False, 0)])
    def test_the_registry_heartbeat_never_probes(self, monkeypatch, split, main,
                                                 last, expected):
        gpus = _torch_readings((8.0, False), (20.0, False))
        index, probes = self._sync(
            monkeypatch, _config(gpu_split_indices=split, main_gpu_index=main),
            gpus, last=last)
        assert probes == 0
        assert index == expected

    def test_a_loaded_model_on_one_gpu_needs_no_probe(self, monkeypatch):
        engine = SimpleNamespace(loaded=True,
                                 _backend=SimpleNamespace(load_gpu_index=1))
        index, probes = self._sync(
            monkeypatch, _config(gpu_split_indices=[1], main_gpu_index=None),
            _torch_readings((8.0, False), (20.0, False)), engines={"m": engine},
            active="m")
        assert (index, probes) == (1, 0)


class TestHfLoadsHonourOneChosenGpu:
    """A 1-entry gpu_split_indices confines an HF (transformers) load to that
    GPU, and the check before the load and the registry describe that GPU."""

    @staticmethod
    def _gpus():
        return [{"index": 0, "name": "small", "free": 8 * GiB, "total": 12 * GiB,
                 "free_scope": discover.FREE_SCOPE_DEVICE, "integrated": False},
                {"index": 1, "name": "big", "free": 20 * GiB, "total": 24 * GiB,
                 "free_scope": discover.FREE_SCOPE_DEVICE, "integrated": False}]

    @pytest.mark.parametrize("main", [0, None])
    def test_the_device_map_admission_and_registry_agree(self, monkeypatch, main):
        from localm.inference import http_server, switch_admission
        from localm.inference.backends._hf_worker import _cuda_device_map
        gpus = self._gpus()
        cfg = _config(gpu_split_indices=[1], gpu_split_ratios=None, main_gpu_index=main)
        torch = mock.MagicMock()
        torch.cuda.mem_get_info.side_effect = lambda i: (gpus[i]["free"],
                                                         gpus[i]["total"])
        budget = switch_admission.LoadBudget(
            name="hf", vram_required=10 * GiB, headroom=GiB, resident_cap=None,
            pinned=frozenset(), check_split_fit=False)

        async def _probe():
            return await http_server._switch_probe_vram(
                asyncio.get_running_loop(), budget)

        written = {}
        monkeypatch.setattr(http_server, "_gpu_coord",
                            {"instance_id": "i", "port": 1})
        monkeypatch.setattr(http_server, "_engines", {})
        monkeypatch.setattr(http_server, "_active_model_name", None)
        monkeypatch.setattr(http_server, "_loaded_model_identities", lambda: [])
        with _box(gpus, _registry(gpus)), \
                mock.patch("localm.config.load_config", return_value=cfg):
            device_map = _cuda_device_map(torch, cfg)
            probe = asyncio.run(_probe())
            written.update(http_server._gpu_status() or {})
        assert set(device_map["max_memory"]) == {1, "cpu"}
        assert probe.free == 20 * GiB
        assert written["gpu_index"] == 1


class TestAnExplicitMainGpuBesideTheOnlyDiscreteGpu:
    """main_gpu_index naming an integrated GPU beside one discrete GPU: every
    load is judged by the GPU that was chosen."""

    @staticmethod
    def _gpus():
        return [{"index": 0, "name": "igpu", "free": 6 * GiB, "total": 8 * GiB,
                 "free_scope": discover.FREE_SCOPE_DEVICE, "integrated": True},
                {"index": 1, "name": "dgpu", "free": 20 * GiB, "total": 24 * GiB,
                 "free_scope": discover.FREE_SCOPE_DEVICE, "integrated": False}]

    @pytest.mark.parametrize("gguf,free", [(False, 6 * GiB), (True, 6 * GiB)])
    def test_each_load_is_judged_by_the_gpu_it_uses(self, monkeypatch, gguf, free):
        from localm.inference import http_server, switch_admission
        gpus = self._gpus()
        budget = switch_admission.LoadBudget(
            name="m", vram_required=4 * GiB, headroom=GiB, resident_cap=None,
            pinned=frozenset(), check_split_fit=gguf)

        async def _probe():
            return await http_server._switch_probe_vram(
                asyncio.get_running_loop(), budget)

        with _box(gpus, _registry(gpus)), \
                mock.patch("localm.config.load_config", return_value=_config(
                    gpu_split_indices=None, main_gpu_index=0)):
            probe = asyncio.run(_probe())
            index = http_server._current_gpu_index()
        assert probe.free == free
        assert index == 0


class TestMainGpuReachesTheNativeParams:
    """A parent-resolved main_gpu reaches llama_model_params through the real
    worker and native-load classes."""

    def test_llamacpp_writes_it(self, monkeypatch):
        from localm.inference.backends.llamacpp.llama import LlamaCpp
        from tests.test_main_gpu_wiring import _mock_llama_api
        monkeypatch.setattr("localm.config.load_config",
                            lambda: {"main_gpu_index": None})
        mock_api = _mock_llama_api()
        with mock.patch("localm.inference.backends.llamacpp.llama.api", mock_api):
            llm = LlamaCpp("m.gguf", n_ctx=512, n_gpu_layers=99, verbose=True,
                           main_gpu=1)
            llm.close()
        assert mock_api.llama_model_default_params.return_value.main_gpu == 1
        assert llm._main_gpu_index == 1

    def test_the_worker_forwards_it(self):
        from localm.inference.backends.llamacpp._worker import GgufWorker
        seen = {}

        class _FakeLlama:
            supports_images = False

            def __init__(self, **kw):
                seen.update(kw)

        with mock.patch("localm.inference.backends.llamacpp._loader.load_lib"), \
                mock.patch("localm.inference.backends.llamacpp.LlamaCpp", _FakeLlama):
            GgufWorker("m.gguf", None, 512, 99, None, 512, main_gpu=1).load()
        assert seen["main_gpu"] == 1

    def test_the_embedder_writes_it(self, monkeypatch):
        from tests.test_main_gpu_wiring import TestGgufEmbedderMainGpuWiring
        monkeypatch.setattr("localm.config.load_config",
                            lambda: {"main_gpu_index": None})
        mock_api = TestGgufEmbedderMainGpuWiring()._mock_embed_api()
        with mock.patch("localm.inference.backends.llamacpp._api", mock_api):
            from localm.inference.embedder import GGUFEmbedder
            GGUFEmbedder("embed.gguf", main_gpu=1)
        assert mock_api.llama_model_default_params.return_value.main_gpu == 1


class TestCooperativeUnloadAsksDefaultSplitPeers:
    """With no configured split, the peers asked to free VRAM are those on the
    GPUs whose free VRAM the check before a load sums."""

    def _asked(self, monkeypatch, gpus, peer_gpu):
        from localm.inference import http_server
        asked = []
        peers = [{"instance_id": "p", "port": 2, "model": "x", "gpu_index": peer_gpu}]
        monkeypatch.setattr(http_server, "_gpu_coord",
                            {"instance_id": "i", "port": 1})
        monkeypatch.setattr("localm.gpu_registry.list_gpu_peers",
                            lambda exclude_self_id=None: peers)
        monkeypatch.setattr("localm.gpu_registry.request_cooperative_unload",
                            lambda peer: asked.append(peer["gpu_index"]) or False)
        with _box(gpus, _registry(gpus)), \
                mock.patch("localm.config.load_config", return_value=_config(
                    gpu_split_indices=None, main_gpu_index=None)):
            http_server._attempt_cooperative_unload(asked=set())
        return asked

    def test_a_peer_on_the_second_default_split_gpu_is_asked(self, monkeypatch):
        gpus = _torch_readings((20.0, False), (20.0, False))
        assert self._asked(monkeypatch, gpus, 1) == [1]

    def test_a_peer_on_an_integrated_gpu_left_out_is_not_asked(self, monkeypatch):
        gpus = _torch_readings((1.0, True), (20.0, False), (20.0, False))
        assert self._asked(monkeypatch, gpus, 0) == []
        assert self._asked(monkeypatch, gpus, 2) == [2]

    def test_one_gpu_is_unchanged(self, monkeypatch):
        gpus = _torch_readings((20.0, False))
        assert self._asked(monkeypatch, gpus, 0) == [0]
        assert self._asked(monkeypatch, gpus, 1) == []


class TestUnmatchedGpusKeepTheDefaultSplit:
    """When the GPUs cannot be matched to llama.cpp's device list, a configured
    split of 2+ GPUs is not written in torch's numbering: the worker keeps
    llama.cpp's default split, as the warning says."""

    def test_unmatched_gpus_keep_the_default_split(self, tmp_path, caplog):
        gpus = _torch_readings((20.0, False), (20.0, False))
        cfg = _config(gpu_split_indices=[0, 1], gpu_split_ratios=[3.0, 1.0],
                      main_gpu_index=None)
        with caplog.at_level("WARNING", logger="localm"), \
                mock.patch.object(discover, "gguf_split_devices",
                                  return_value=([], "the device names do not match")):
            params = _load(_backend(tmp_path), gpus, _registry(gpus), cfg, sized=False)
        assert params["gpu_split_ratios"] == {}
        assert _worker_writes(params, cfg, gpus) == (
            discover._LLAMA_SPLIT_MODE_LAYER, 0, None)
        assert any("could not be matched" in w for w in _warnings(caplog))

    def test_matched_gpus_still_apply_the_configured_split(self, tmp_path):
        gpus = _torch_readings((20.0, False), (20.0, False))
        cfg = _config(gpu_split_indices=[0, 1], gpu_split_ratios=[3.0, 1.0],
                      main_gpu_index=None)
        params = _load(_backend(tmp_path), gpus, _registry(gpus), cfg, sized=False)
        assert params["gpu_split_ratios"] != {}


class TestAChosenGpuThatWasNeverTold:
    """With no GPU reading to match and no card name kept, a load goes on as llama.cpp's default
    split and says so."""

    REGISTRY = _registry(_torch_readings((20.0, False), (20.0, False), (20.0, False)))

    def _load(self, tmp_path, gpus, status, registry=None, sized=True, **cfg):
        from localm.inference.backends import gguf
        b, said = _backend(tmp_path), []
        with mock.patch.object(gguf.console, "print", lambda *a, **k: said.append(" ".join(map(str, a)))):
            _load(b, gpus, registry or self.REGISTRY, _config(gpu_split_ratios=None, **cfg),
                  status=status, last=bool(gpus), sized=sized)
        return b, "\n".join(said)

    @pytest.mark.parametrize("cfg, status, cards", [
        (dict(gpu_split_indices=None, main_gpu_index=1), discover.GPU_PROBE_TIMEOUT, [1]),
        (dict(gpu_split_indices=None, main_gpu_index=1), discover.GPU_PROBE_INCONCLUSIVE, [1]),
        (dict(gpu_split_indices=[1, 2], main_gpu_index=None), discover.GPU_PROBE_TIMEOUT, [1, 2]),
    ], ids=["main GPU, timed out", "main GPU, inconclusive", "two ticked, timed out"])
    def test_the_load_and_the_page_say_it(self, tmp_path, cfg, status, cards):
        from localm.inference.engine import Engine
        b, said = self._load(tmp_path, [], status, **cfg)
        assert b.untold_cards == cards
        assert f"could not match {', '.join(f'GPU {n}' for n in cards)} to a graphics card" in said
        assert Engine.gpu_placement.fget(SimpleNamespace(_backend=b))["untold_cards"] == cards

    @pytest.mark.parametrize("gpus, status, cfg", [
        ([], discover.GPU_PROBE_TIMEOUT,
         dict(main_gpu_index=1, gpu_choice={"names": {"1": "RTX A4000"}, "news": []})),
        (_torch_readings((20.0, False), (20.0, False), (20.0, False)), discover.GPU_PROBE_OK,
         dict(main_gpu_index=1)),
        ([], discover.GPU_PROBE_INCONCLUSIVE, dict(gpu_split_indices=[1, 2], main_gpu_index=None)),
        ([], discover.GPU_PROBE_TIMEOUT, dict(main_gpu_index=None)),
    ], ids=["told before", "the cards are read", "two ticked, held by their numbers", "nothing chosen"])
    def test_nothing_is_said_otherwise(self, tmp_path, gpus, status, cfg):
        b, said = self._load(tmp_path, gpus, status, **{"gpu_split_indices": None, **cfg})
        assert b.untold_cards == [] and "could not match" not in said

    def test_two_ticked_in_another_order_are_said_too(self, tmp_path):
        b, said = self._load(tmp_path, [], discover.GPU_PROBE_TIMEOUT, sized=False,
                             gpu_split_indices=[2, 1], main_gpu_index=None)
        assert b.untold_cards == [2, 1] and "could not match GPU 2, GPU 1 to a graphics card" in said

    def test_nothing_is_said_on_a_computer_with_one_card(self, tmp_path):
        one = _registry(_torch_readings((20.0, False)))
        b, _said = self._load(tmp_path, [], discover.GPU_PROBE_TIMEOUT, registry=one,
                              gpu_split_indices=None, main_gpu_index=0)
        assert b.untold_cards == []
