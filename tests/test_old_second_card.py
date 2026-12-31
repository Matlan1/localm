# SPDX-License-Identifier: AGPL-3.0-or-later
"""A second graphics card the installed engine has no code for is left out: hidden from the
engine before it starts, out of the plan of a llama.cpp load, and named in one sentence.
With invented cards; that the engine really passes over a hidden card is not shown here."""

from __future__ import annotations

import ast
import asyncio
import importlib
import json
import os
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest
from click.testing import CliRunner
from fastapi.testclient import TestClient

from localm import card_code, discover, elf_deps, vram
from localm import setup_llama as sl
from localm.inference.backends.gguf import GgufBackend
from localm.inference.backends.llamacpp import _gpu_targets, _loader
from localm.media.sdcpp import _child, pins, runtime
from localm.setup_llama import _hip_probe, card_family
from tests import test_discover_route, test_gpu_placement
from tests.test_implicit_split_fit import _config
from tests.test_multigpu_config_placement import _backend, _box, _load, _worker_writes

GIB = 1024 ** 3
NEW, OLD, NEWER = ("NVIDIA GeForce RTX 4070", "8.9"), ("NVIDIA GeForce GTX 1080", "6.1"), (
    "NVIDIA GeForce RTX 4090", "8.9")
MAXWELL = ("NVIDIA GeForce GTX 980 Ti", "5.2")
NO_CODE = "GTX 1080 is not used for GGUF models: the installed engine does not support it."


def _cards(*cards):
    """NVML's cards for ``(name, chip)`` pairs: bus 0x10, 0x20, ... and GPU-a, GPU-b, ..."""
    return [card_code.Card(name, chip, 0x10 * (i + 1), f"GPU-{'abcd'[i]}{i}")
            for i, (name, chip) in enumerate(cards)]


def _readings(*cards, free=(20, 20, 20), **extra):
    """The GPU reading of the same PC."""
    return [{"index": i, "name": name, "free": free[i] * GIB, "total": 24 * GIB,
             "free_scope": discover.FREE_SCOPE_DEVICE, "pci_bus_id": 0x10 * (i + 1),
             "integrated": False, **extra} for i, (name, _chip) in enumerate(cards)]


def _registry(readings, order):
    """llama.cpp's own list: the cards at the places *order* of *readings*."""
    return [{"index": k, "name": f"CUDA{k}", "description": "", "type": _loader.GGML_DEV_TYPE_GPU,
             "free": readings[i]["free"], "total": readings[i]["total"],
             "device_id": f"0000:{readings[i]['pci_bus_id']:02x}:00.0"}
            for k, i in enumerate(order)]


@pytest.fixture(autouse=True)
def _own_environment(monkeypatch):
    for name in (*card_code._VISIBLE["nvidia"], *card_code._VISIBLE["amd"], "LOCALM_CARDS_FOR_GGUF", "LOCALM_CARDS_FOR_PICTURES"):
        monkeypatch.setenv(name, "")
        monkeypatch.delenv(name)
    discover._LLAMA_SLOTS_CACHE.clear()
    yield
    discover._LLAMA_SLOTS_CACHE.clear()


@pytest.fixture
def pc(monkeypatch, tmp_path):
    """``pc(card, ...)``: a Linux PC with these NVIDIA cards and the cuda-12 build, which has
    code from 7.5 on. Returns the runtime folder; ``pc.asked`` counts the readings."""
    folder = tmp_path / "runtime"
    folder.mkdir()
    asked = []

    def make(*cards, driver=(12, 4), marker=f"cuda {sl._PINNED_TAG} for=cuda-12", system="linux"):
        (folder / sl._BACKEND_MARKER).write_text(marker + "\n", encoding="utf-8")
        monkeypatch.setattr(sl, "_platform_key", lambda: system)
        monkeypatch.setattr(sl, "_machine_arch", lambda: "x64")
        monkeypatch.setattr(sl, "runtime_in_use", lambda: {"dir": str(folder)})

        def read():
            asked.append(1)
            if isinstance(cards[0], Exception):
                raise cards[0]
            return (cards[0] if isinstance(cards[0], list) else _cards(*cards)), driver
        monkeypatch.setattr(card_code, "_nvidia_cards", read)
        return folder
    make.asked = asked
    return make


def _visible(folder):
    card_code.hide_unfit_cards(card_family.engine(folder))
    return os.environ.get("CUDA_VISIBLE_DEVICES")


# ------------------------------------------------------------------ hidden from the engine

@pytest.mark.parametrize("cards, shown", [
    ((OLD, NEW), "GPU-b1"), ((NEW, OLD, NEWER), "GPU-a0,GPU-c2"), ((NEW, OLD), "GPU-a0")])
def test_the_old_card_is_hidden_by_uuid_wherever_it_sits(pc, cards, shown):
    assert _visible(pc(*cards)) == shown


def _seen_by_the_engine(monkeypatch, folder):
    """CUDA_VISIBLE_DEVICES as it stands when the real ``load_lib`` loads its first library."""
    (folder / _loader.lib_filename()).write_bytes(b"")
    monkeypatch.setattr(_loader, "_loaded_lib", None)
    monkeypatch.setattr(_loader, "_settled_binary_dir", lambda explicit: folder)
    seen = []

    class FirstLibrary(Exception):
        pass

    def first(_folder):
        seen.append(os.environ.get("CUDA_VISIBLE_DEVICES"))
        raise FirstLibrary
    monkeypatch.setattr(elf_deps, "open_cxx_library", first)
    with pytest.raises(FirstLibrary):
        _loader.load_lib()
    return seen[0]


def test_the_engine_starts_with_the_old_card_hidden(pc, monkeypatch):
    assert _seen_by_the_engine(monkeypatch, pc(NEW, OLD)) == "GPU-a0"


@pytest.mark.parametrize("value, order, shown", [
    ("GPU-c2,GPU-b1,GPU-a0", None, "GPU-c2,GPU-a0"), ("GPU-b1,GPU-a0", None, "GPU-a0"),
    ("2,1,0", "PCI_BUS_ID", "GPU-c2,GPU-a0"), ("1,0", "PCI_BUS_ID", "GPU-a0"),
    ("2,0", "PCI_BUS_ID", "2,0"), ("GPU-a0,GPU-c2", None, "GPU-a0,GPU-c2")])
def test_what_the_person_set_is_only_narrowed(pc, monkeypatch, value, order, shown):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", value)
    if order:
        monkeypatch.setenv("CUDA_DEVICE_ORDER", order)
    assert _visible(pc(NEW, OLD, NEWER)) == shown


def test_numbers_in_an_unknown_order_stay_and_are_named(pc, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1")
    folder = pc(NEW, OLD)
    assert _visible(folder) == "0,1"
    assert card_code.unfit_cards(card_family.engine(folder)) == []
    note = discover.left_out_note()
    assert "GTX 1080. It may be in use" in note and "CUDA_VISIBLE_DEVICES" in note


@pytest.mark.parametrize("value", ["0", "GPU-b1", "-1", ""])
def test_a_person_who_shows_one_card_or_none_is_told_nothing(pc, monkeypatch, value):
    folder = pc(NEW, OLD)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", value)
    assert discover.left_out_note() == ""
    assert _visible(folder) == value
    assert pc.asked == ([] if value == "-1" else [1])


@pytest.mark.parametrize("name", ["HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES"])
def test_a_variable_of_the_other_maker_changes_neither_the_plan_nor_the_start(pc, monkeypatch, name):
    folder = pc(NEW, OLD)
    monkeypatch.setenv(name, "-1")
    engine = card_family.engine(folder)
    assert [c.bus for c in card_code.unfit_cards(engine, ask=True)] == [0x20]
    assert _visible(folder) == "GPU-a0"
    assert os.environ[name] == "-1"


@pytest.mark.parametrize("cards, kw", [
    ((OLD, OLD), {}),                                                # no card has code
    ((NEW,), {}),
    ((NEW, NEWER), {}),
    ((OSError("a card does not answer"),), {}),
    ((NEW, OLD), {"marker": "custom"}),                              # the user's own build
    ((NEW, OLD), {"marker": "vulkan b1"}),
    ((NEW, OLD), {"marker": "cuda b99999 for=cuda-12"}),             # not the release of the table
    ((NEW, OLD), {"marker": f"cuda {sl._PINNED_TAG}"}),              # its line is not recorded
])
def test_nothing_is_hidden_without_proof(pc, cards, kw):
    assert _visible(pc(*cards, **kw)) is None


def test_two_cards_on_one_bus_hide_nothing(pc):
    new, old = _cards(NEW, OLD)
    assert _visible(pc([new, old._replace(bus=new.bus)])) is None


def test_a_driver_too_old_for_one_card_leaves_that_card_out(pc):
    engine = card_family.engine(pc(NEW, OLD, driver=(12, 2), system="win32"))
    (card,) = card_code.unfit_cards(engine, ask=True)
    assert card.sentence() == ("GTX 1080 is not used for GGUF models: the installed engine needs "
                               "a newer NVIDIA driver for it.")
    engine = card_family.engine(pc(NEW, OLD, driver=(12, 4), system="win32"))
    assert card_code.unfit_cards(engine, ask=True) == []


def test_the_answer_goes_with_the_processes_started_until_it_is_asked_anew(pc):
    folder = pc(NEW, OLD)
    engine = card_family.engine(folder)
    assert card_code.unfit_cards(engine) == [] and pc.asked == []      # nobody asked yet
    assert len(card_code.unfit_cards(engine, ask=True)) == 1
    assert len(card_code.unfit_cards(engine)) == 1
    assert _visible(folder) == "GPU-a0" and len(pc.asked) == 1
    assert card_code.unfit_cards(engine) == []                         # it sees one card now


def test_a_new_reading_replaces_the_answer_only_when_it_is_there(pc, monkeypatch):
    engine = card_family.engine(pc(NEW, OLD))
    assert len(card_code.unfit_cards(engine, ask=True)) == 1
    read, during = card_code._nvidia_cards, []

    def slowly():
        during.append(len(card_code.unfit_cards(engine)))
        return read()
    monkeypatch.setattr(card_code, "_nvidia_cards", slowly)
    card_code.unfit_cards(engine, ask=True)
    assert during == [1]


def test_a_failed_reading_is_not_repeated_by_the_engine_but_by_the_next_load(pc):
    engine = card_family.engine(pc(OSError("the driver does not answer")))
    assert card_code.unfit_cards(engine, ask=True) == []
    card_code.hide_unfit_cards(engine)
    assert len(pc.asked) == 1 and "CUDA_VISIBLE_DEVICES" not in os.environ
    pc(NEW, OLD)
    assert len(card_code.unfit_cards(engine, ask=True)) == 1


@pytest.mark.parametrize("cards, level", [
    ((NEW,), "DEBUG"), ((FileNotFoundError("nvml.dll"),), "DEBUG"),
    ((OSError("nvmlInit_v2 returned 15"),), "WARNING"), ((NEW, OLD), "INFO")])
def test_a_pc_with_one_card_or_without_nvml_gets_no_line_at_every_load(pc, caplog, cards, level):
    engine = card_family.engine(pc(*cards))
    with caplog.at_level("DEBUG", logger="localm"):
        card_code.unfit_cards(engine, ask=True)
    assert [r.levelname for r in caplog.records if "cards for GGUF" in r.getMessage()] == [level]


def test_a_pc_without_nvml_is_told_apart_from_one_that_does_not_answer(monkeypatch):
    def missing(name):
        raise OSError(f"{name}: cannot open shared object file")
    monkeypatch.setattr(card_code.ctypes, "CDLL", missing)
    with pytest.raises(FileNotFoundError):
        card_code._nvidia_cards()


def test_nvml_gives_name_chip_bus_and_uuid_of_every_card_in_the_order_of_the_bus(monkeypatch):
    cards = [(b"NVIDIA GeForce RTX 4070", b"GPU-new", 8, 9, 0x41),
             (b"NVIDIA GeForce GTX 1080", b"GPU-old", 6, 1, 0x2d)]

    class Nvml:
        failing = ""

        def __getattr__(self, name):
            def call(*args):
                if name == self.failing:
                    return 15
                if name == "nvmlSystemGetCudaDriverVersion":
                    args[0]._obj.value = 12040
                elif name == "nvmlDeviceGetCount_v2":
                    args[0]._obj.value = len(cards)
                elif name == "nvmlDeviceGetHandleByIndex_v2":
                    args[1]._obj.value = args[0].value + 1
                elif name != "nvmlInit_v2":
                    title, uuid, major, minor, bus = cards[args[0].value - 1]
                    if name == "nvmlDeviceGetName":
                        args[1].value = title
                    elif name == "nvmlDeviceGetUUID":
                        args[1].value = uuid
                    elif name == "nvmlDeviceGetCudaComputeCapability":
                        args[1]._obj.value, args[2]._obj.value = major, minor
                    elif name == "nvmlDeviceGetPciInfo_v3":
                        args[1].raw = b"0000:00:00.0".ljust(16, b"\0") + bytes(4) + (
                            bus.to_bytes(4, "little")) + bytes(232)
                return 0
            return call
    lib = Nvml()
    monkeypatch.setattr(card_code.ctypes, "CDLL", lambda name: lib)
    assert card_code._nvidia_cards() == ([
        card_code.Card("NVIDIA GeForce GTX 1080", "6.1", 0x2d, "GPU-old"),
        card_code.Card("NVIDIA GeForce RTX 4070", "8.9", 0x41, "GPU-new")], (12, 4))
    lib.failing = "nvmlDeviceGetCudaComputeCapability"
    with pytest.raises(OSError):
        card_code._nvidia_cards()


# ------------------------------------------------------------------ AMD

@pytest.fixture
def amd(monkeypatch, tmp_path):
    """``amd(line, ...)``: a PC whose HIP runtime prints these lines, with a ROCm build that
    has code for gfx1201. Returns the runtime folder; ``amd.started`` counts the children."""
    started = []

    def make(*lines, separate=("card at 03", "card at 0c")):
        (tmp_path / sl._BACKEND_MARKER).write_text("hip b1 for=gfx120x\n", encoding="utf-8")
        (tmp_path / "libggml-hip.so").write_bytes(b"--gfx1201\0--gfx1200\0")
        monkeypatch.setattr(card_code, "_separate_amd_cards", lambda: list(separate))

        def run(argv, **_kw):
            started.append(argv)
            return SimpleNamespace(returncode=0, stdout="\n".join(lines) + "\n", stderr="")
        monkeypatch.setattr(card_code.subprocess, "run", run)
        return tmp_path
    make.started = started
    return make


AMD_NEW, AMD_OLD = "0 03 0 gfx1201 AMD Radeon RX 9070 XT", "1 0c 0 gfx906 AMD Radeon VII"
INSIDE = "2 7a 1 gfx1036 AMD Radeon(TM) Graphics"


@pytest.mark.parametrize("person, shown", [(None, "0,2"), ("5,3,1", "5,1")])
def test_an_old_amd_card_is_hidden_by_number(amd, monkeypatch, person, shown):
    if person:
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", person)
    folder = amd(AMD_NEW, AMD_OLD, INSIDE)
    engine = card_family.engine(folder)
    assert [(c.name, c.bus) for c in card_code.unfit_cards(engine, ask=True)] == [
        ("Radeon VII", 0x0c)]
    card_code.hide_unfit_cards(engine)
    assert os.environ["HIP_VISIBLE_DEVICES"] == shown
    assert "CUDA_VISIBLE_DEVICES" not in os.environ


def test_one_amd_card_beside_graphics_in_the_processor_starts_no_child(amd):
    card_code.hide_unfit_cards(card_family.engine(amd(AMD_NEW, INSIDE, separate=["card at 03"])))
    assert amd.started == [] and "HIP_VISIBLE_DEVICES" not in os.environ


def test_the_same_amd_cards_are_asked_once_and_others_anew(amd):
    engine = card_family.engine(amd(AMD_NEW, AMD_OLD))
    for _load_number in range(3):
        assert len(card_code.unfit_cards(engine, ask=True)) == 1
    assert len(amd.started) == 1
    amd(AMD_NEW, "1 0d 0 gfx1200 AMD Radeon RX 9060", separate=("card at 03", "card at 0d"))
    assert card_code.unfit_cards(engine, ask=True) == [] and len(amd.started) == 2


def test_amd_cards_that_could_not_be_read_are_asked_again_by_the_next_load_only(amd):
    engine = card_family.engine(amd(AMD_NEW, "1 0c 0 ? AMD Radeon VII"))
    card_code.unfit_cards(engine, ask=True)
    card_code.hide_unfit_cards(engine)
    assert len(amd.started) == 1
    card_code.unfit_cards(engine, ask=True)
    assert len(amd.started) == 2


def test_the_separate_amd_cards_are_told_apart(monkeypatch):
    monkeypatch.setattr(card_code.gpu_usage, "_dxgi_adapters", lambda group, with_luid=False: [
        (0, 0, 0, "AMD Radeon RX 9070 XT", "0x0_0x1"), (0, 0, 0, "AMD Radeon RX 9070 XT", "0x0_0x2"),
        (0, 0, 0, "AMD Radeon(TM) Graphics", "0x0_0x3"), (0, 0, 0, "NVIDIA GeForce RTX 4070", "0x0_0x4")])
    monkeypatch.setattr(card_code.linux_gpus, "read_cards", lambda **_kw: [
        SimpleNamespace(vendor=0x1002, integrated=None, address="0000:03:00.0", device_id=1),
        SimpleNamespace(vendor=0x1002, integrated=None, address="0000:0c:00.0", device_id=1),
        SimpleNamespace(vendor=0x1002, integrated=True, address="0000:7a:00.0", device_id=2),
        SimpleNamespace(vendor=0x10de, integrated=None, address="0000:41:00.0", device_id=3)])
    for system in ("win32", "linux"):
        monkeypatch.setattr(card_code, "sys", SimpleNamespace(platform=system))
        assert len(set(card_code._separate_amd_cards())) == 2, system


@pytest.mark.parametrize("line", ["1 0c 0 ? AMD Radeon VII", "1 ? 0 gfx906 AMD Radeon VII"])
def test_an_amd_card_that_cannot_be_read_hides_nothing(amd, line):
    card_code.hide_unfit_cards(card_family.engine(amd(AMD_NEW, line)))
    assert amd.started and "HIP_VISIBLE_DEVICES" not in os.environ


def test_the_hip_child_prints_number_bus_chip_and_name(monkeypatch, tmp_path, capsys):
    (tmp_path / "libamdhip64.so.7").write_bytes(b"")

    class Hip:
        def hipGetDeviceCount(self, count):
            count._obj.value = 2
            return 0

        def hipGetDevicePropertiesR0600(self, props, i):
            if i.value == 1:
                return 1
            data = b"AMD Radeon VII".ljust(_hip_probe._NAME_BYTES, b"\0") + b"\0gfx906\0"
            props[:len(data)] = data
            return 0

        def hipDeviceGetAttribute(self, value, attribute, i):
            value._obj.value = 0
            return 0

        def hipDeviceGetPCIBusId(self, address, size, i):
            address.value = b"0000:0c:00.0" if i.value == 0 else b"0000:0d:00.0"
            return 0
    monkeypatch.setattr(_hip_probe.ctypes, "CDLL", lambda path: Hip())
    empty = tmp_path / "empty"
    empty.mkdir()
    assert _hip_probe.main(["probe", "--cards", str(empty), str(tmp_path)]) == 0
    assert capsys.readouterr().out.splitlines() == ["0 0c 0 gfx906 AMD Radeon VII", "1 0d 0 ? "]


def test_a_crash_does_not_blame_the_card_that_was_left_out(amd, monkeypatch):
    folder = amd(AMD_NEW, AMD_OLD)
    monkeypatch.setattr("localm.card_fit.misfit", lambda **_kw: None)
    monkeypatch.setattr(_gpu_targets, "_cards",
                        lambda _d: [sl.Card("gfx1201", False), sl.Card("gfx906", False)])
    assert "gfx906" in _gpu_targets.unsupported_gpu_detail(folder)
    card_code.unfit_cards(card_family.engine(folder), ask=True)
    assert _gpu_targets.unsupported_gpu_detail(folder) == ""


# ------------------------------------------------------------------ the plan of a load

def _planned(tmp_path, readings, order, cfg, *, sized=True):
    """``(backend, what the worker gets)`` of a load that asked for the cards first; with
    *sized* False it also plans which layers go on which card."""
    loader = test_gpu_placement.TestBackendLoad()
    b = _backend(tmp_path) if sized else loader._backend(tmp_path)
    registry = _registry(readings, order)
    with _box(readings, registry), mock.patch("localm.config.load_config", return_value=cfg):
        discover.left_out_note()
        if not sized:
            return b, loader._load(b, readings, registry, cfg)
    return b, _load(b, readings, registry, cfg)


@pytest.mark.parametrize("cards, order", [
    ((NEW, OLD, NEWER), [0, 2]), ((OLD, NEW, NEWER), [1, 2]), ((NEW, NEWER, OLD), [0, 1]),
    ((NEW, OLD, NEWER), [2, 0])])                 # the engine counts them the other way round
@pytest.mark.parametrize("extra", [{}, {"source": discover.GPU_SOURCE_NVIDIA_SMI,
                                        "integrated": None}])
def test_a_model_spreads_over_the_cards_with_code(pc, tmp_path, cards, order, extra):
    pc(*cards)
    readings = _readings(*cards, **extra)
    b, params = _planned(tmp_path, readings, order, _config(
        gpu_split_indices=None, gpu_split_ratios=None, main_gpu_index=None, ctx_auto=False),
                         sized=False)
    assert {d.index: d.slot for d in b._gpu_placement_devices} == {
        i: slot for slot, i in enumerate(order)}
    assert {d["device_id"] for d in params["gpu_devices"]} <= {
        f"0000:{readings[i]['pci_bus_id']:02x}:00.0" for i in order}


@pytest.mark.parametrize("name", ["HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES"])
def test_with_a_variable_of_amd_an_nvidia_load_plans_and_starts_without_the_old_card(
        pc, monkeypatch, tmp_path, name):
    monkeypatch.setenv(name, "-1")
    folder = pc(NEW, OLD, NEWER)
    readings = _readings(NEW, OLD, NEWER)
    b, params = _planned(tmp_path, readings, [0, 2], _config(
        gpu_split_indices=None, gpu_split_ratios=None, main_gpu_index=None, ctx_auto=False),
                         sized=False)
    assert [d.index for d in b._gpu_placement_devices] == [0, 2]
    assert all(d["device_id"] != "0000:20:00.0" for d in params["gpu_devices"])
    # The process of the engine gets the environment of this one.
    assert _seen_by_the_engine(monkeypatch, folder) == "GPU-a0,GPU-c2"
    assert len(pc.asked) == 1


def test_a_split_loses_the_old_card_with_its_share(pc, tmp_path):
    pc(NEW, OLD, NEWER)
    b, _params = _planned(tmp_path, _readings(NEW, OLD, NEWER), [0, 2], _config(
        gpu_split_indices=[2, 1, 0], gpu_split_ratios=[3.0, 2.0, 1.0], main_gpu_index=1,
        ctx_auto=False),
                          sized=False)
    assert [(d.index, d.ratio) for d in b._gpu_placement_devices] == [(2, 3.0), (0, 1.0)]


@pytest.mark.parametrize("extra", [{}, {"source": discover.GPU_SOURCE_NVIDIA_SMI,
                                        "integrated": None}])
def test_a_split_with_one_card_left_loads_on_that_one(pc, tmp_path, extra):
    pc(OLD, NEW)
    readings = _readings(OLD, NEW, **extra)
    cfg = _config(gpu_split_indices=[0, 1], gpu_split_ratios=None, main_gpu_index=0)
    b, params = _planned(tmp_path, readings, [1], cfg)
    assert _worker_writes(params, cfg, readings) == (discover._LLAMA_SPLIT_MODE_NONE, 0, None)
    assert b.load_gpu_index == 1


@pytest.mark.parametrize("saved", [{"gpu_split_indices": [0], "main_gpu_index": None},
                                   {"gpu_split_indices": None, "main_gpu_index": 0}])
def test_a_choice_of_only_the_old_card_goes_on_with_the_other(pc, tmp_path, saved):
    pc(OLD, NEW)
    cfg = _config(gpu_split_ratios=None, **saved)
    readings = _readings(OLD, NEW)
    _b, params = _planned(tmp_path, readings, [1], cfg)
    assert _worker_writes(params, cfg, readings) == (discover._LLAMA_SPLIT_MODE_LAYER, 0, None)


def test_a_saved_split_whose_last_card_cannot_be_matched_is_not_read_by_the_engine(pc, tmp_path):
    pc(NEW, OLD, NEWER)
    readings = _readings(NEW, OLD, NEWER)
    cfg = _config(gpu_split_indices=[0, 1], gpu_split_ratios=[1.0, 4.0], main_gpu_index=1)
    _b, params = _planned(tmp_path, readings, [0], cfg)        # the engine lists one card only
    assert _worker_writes(params, cfg, readings) == (discover._LLAMA_SPLIT_MODE_LAYER, 0, None)


def test_the_settings_of_a_load_name_the_old_card_no_more(pc):
    pc(NEW, OLD, NEWER)
    readings = _readings(NEW, OLD, NEWER)
    cfg = {"gpu_split_indices": [1, 2], "gpu_split_ratios": [1.0, 4.0], "main_gpu_index": 1}
    assert discover.llama_settings(cfg, readings) is cfg               # nobody asked yet
    card_code.unfit_cards(discover._llama_engine(), ask=True)
    assert discover.llama_settings(cfg, readings) == {
        "gpu_split_indices": [2], "gpu_split_ratios": [4.0], "main_gpu_index": 0}
    good = {"gpu_split_indices": [0, 2], "main_gpu_index": 2}
    assert discover.llama_settings(good, readings) is good
    own = [dict(g, numbering=discover.GPU_NUMBERING_NVIDIA_SMI) for g in readings]
    assert discover.llama_settings(cfg, own) is cfg


def test_memory_is_counted_without_the_old_card_and_pytorch_keeps_it(pc):
    pc(OLD, NEW, NEWER)
    readings = _readings(OLD, NEW, NEWER, free=(8, 10, 20))
    cfg = _config(gpu_split_indices=None, gpu_split_ratios=None, main_gpu_index=None)
    with _box(readings, _registry(readings, [1, 2])), \
            mock.patch("localm.config.load_config", return_value=cfg):
        assert discover.left_out_note() == ""
        assert discover.implicit_split_free(cfg)["free"] == 30 * GIB
        assert discover.implicit_split_capacity(cfg)["devices"] == 2
        assert discover.resolve_load_gpu_index(cfg) == 1
        split = dict(cfg, gpu_split_indices=[0, 1, 2])
        both = discover.vram_capacity(split, combined_only=True)
        assert (both["free"], both["devices"]) == (30 * GIB, 2)
        # A HuggingFace model with this main GPU loads on it.
        on_old = dict(cfg, main_gpu_index=0)
        with mock.patch("localm.config.load_config", return_value=on_old):
            assert discover.vram_capacity(on_old)["free"] == 8 * GIB
        assert discover.resolve_preferred_device(dict(cfg, main_gpu_index=0)) == 0
    assert discover._llama_visible_torch_devices(readings) == readings
    assert "CUDA_VISIBLE_DEVICES" not in os.environ


@pytest.mark.parametrize("saved, said", [
    ({"gpu_split_indices": [0, 1], "main_gpu_index": None}, NO_CODE),
    ({"gpu_split_indices": None, "main_gpu_index": 1}, NO_CODE),
    ({"gpu_split_indices": None, "main_gpu_index": 0}, ""),
    ({"gpu_split_indices": None, "main_gpu_index": None}, "")])
def test_a_load_names_the_old_card_the_settings_chose(pc, tmp_path, saved, said, capsys):
    pc(NEW, OLD)
    readings = _readings(NEW, OLD)
    b = _backend(tmp_path)

    class Sized(Exception):
        pass
    with _box(readings, _registry(readings, [0])), \
            mock.patch("localm.config.load_config", return_value=_config(**saved)), \
            mock.patch.object(GgufBackend, "preflight"), \
            mock.patch.object(GgufBackend, "_requested_parallel_slots", side_effect=Sized), \
            pytest.raises(Sized):
        b.load()
    printed = " ".join(capsys.readouterr().out.split())
    assert (NO_CODE in printed) is bool(said)
    assert len(pc.asked) == 1


@pytest.mark.parametrize("cards, order, saved, gets", [
    ((OLD, NEW), [1], {"gpu_split_indices": [0, 1], "main_gpu_index": 0}, {0: 1.0}),
    ((OLD, NEW, NEWER), [1, 2], {"gpu_split_indices": [0, 2], "main_gpu_index": 0}, {1: 1.0}),
    ((OLD, NEW), [1], {"gpu_split_indices": [0], "main_gpu_index": None}, {}),
    ((OLD, NEW), [1], {"gpu_split_indices": None, "main_gpu_index": 0}, {}),
    ((OLD, NEW, NEWER), [1, 2], {"gpu_split_indices": [0, 1, 2], "main_gpu_index": 0},
     {0: 0.5, 1: 0.5})])
def test_the_search_model_gets_a_split_and_a_main_card_without_the_old_one(
        pc, monkeypatch, tmp_path, cards, order, saved, gets):
    from localm.inference.embedder import IsolatedEmbedder
    pc(*cards)
    captured, checked = {}, []

    class Runner:
        def spawn_and_load(self, params, timeout=None):
            captured.update(params)
            return {"dim": 768, "n_ctx": 512}
    monkeypatch.setattr("localm.inference._embedder_runner.EmbedderRunner", Runner)
    monkeypatch.setattr(IsolatedEmbedder, "_check_vram", lambda self: checked.append(1))
    monkeypatch.setattr(discover, "_native_backend_ggml_names", lambda: ["libggml-cuda.so"])
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    model = tmp_path / "embed.gguf"
    model.write_bytes(b"\0" * (2 * 1024 * 1024))
    readings = _readings(*cards)
    with _box(readings, _registry(readings, order)), \
            mock.patch("localm.config.load_config", return_value=_config(
                gpu_split_ratios=None, **saved)):
        IsolatedEmbedder(str(model))
    if len(order) > 1:      # two cards with code: the process sees the chosen ones only
        assert captured["cards"] == {"CUDA_VISIBLE_DEVICES": ",".join(
            ("GPU-a0", "GPU-b1", "GPU-c2")[order[slot]] for slot in gets)}
        units = [d["units"] for d in captured["gpu_devices"]]
        assert [u / sum(units) for u in units] == pytest.approx(list(gets.values()))
    else:
        assert captured["gpu_split_ratios"] == pytest.approx(gets)
        assert captured["main_gpu"] == (max(gets) if len(gets) == 1 else 0)
    assert checked == ([] if len(gets) == 2 else [1])     # one card left is checked as one card


# ------------------------------------------------------------------ the memory of a load

def _two_cards(old, new):
    readings = _readings(OLD, NEW)
    readings[0]["free"], readings[1]["free"] = old, new
    return readings


SPLITS = pytest.mark.parametrize("saved", [
    {"gpu_split_indices": None, "main_gpu_index": None},
    {"gpu_split_indices": [0, 1], "main_gpu_index": None},
    {"gpu_split_indices": None, "main_gpu_index": 0}])


@SPLITS
def test_a_model_switch_asks_for_the_memory_of_the_card_with_code(pc, saved):
    from localm.inference import http_server, switch_admission
    pc(OLD, NEW)
    readings = _two_cards(8 * GIB, 10 * GIB)

    def probe(gguf):
        budget = switch_admission.LoadBudget(
            name="m", vram_required=GIB, headroom=GIB, resident_cap=None, pinned=frozenset(),
            check_split_fit=gguf)

        async def ask():
            return await http_server._switch_probe_vram(asyncio.get_running_loop(), budget)
        return asyncio.run(ask())
    with _box(readings, _registry(readings, [1])), \
            mock.patch("localm.config.load_config", return_value=_config(
                gpu_split_ratios=None, **saved)):
        found = probe(gguf=True)
        assert found.free == 10 * GIB
        assert http_server._probe_free_reader(found)() == 10 * GIB
        routed = http_server.routing_vram_reading()
        assert (routed.free, routed.total, routed.devices) == (10 * GIB, 24 * GIB, 1)
        assert http_server._load_gpu_indices() == {1}
        torch = probe(gguf=False)
        want = 8 * GIB if saved["main_gpu_index"] == 0 else 18 * GIB     # PyTorch uses both
        assert torch.free == want
        assert http_server._probe_free_reader(torch)() == want


@SPLITS
@pytest.mark.parametrize("gguf, fits", [(True, False), (False, None)])
def test_the_mcp_server_asks_for_the_memory_of_the_card_with_code(pc, monkeypatch, saved, gguf, fits):
    from localm.plugins.mcpserver.server import EngineCache
    pc(OLD, NEW)
    readings = _two_cards(8 * GIB, 10 * GIB)
    cache = object.__new__(EngineCache)
    monkeypatch.setattr(EngineCache, "_backend_need_bytes", lambda self, name: None)
    monkeypatch.setattr(EngineCache, "_is_gguf", lambda self, name: gguf)
    with _box(readings, _registry(readings, [1])), \
            mock.patch("localm.config.load_config", return_value=_config(
                gpu_split_ratios=None, **saved)):
        found = cache._fits_alongside("m", 12 * GIB)
    assert found is (saved["main_gpu_index"] is None if fits is None else fits)


@SPLITS
def test_speech_asks_for_the_memory_of_the_card_with_code(pc, monkeypatch, saved):
    from localm.inference import speech
    pc(OLD, NEW)
    readings = _two_cards(8 * GIB, 10 * GIB)
    evicted = []
    monkeypatch.setattr(speech, "_estimate_bytes", lambda model, n_ctx: 12 * GIB)
    monkeypatch.setattr("localm.vram.evict_chat_for_embedder", lambda *a, **k: evicted.append(1))
    with _box(readings, _registry(readings, [1])), \
            mock.patch("localm.config.load_config", return_value=_config(
                gpu_split_ratios=None, n_gpu_layers=99, model_swap_policy="auto", **saved)):
        layers, reason = speech._choose_gpu_layers(speech.SpeechModel("s", "s.gguf", "p.gguf"), 512)
    assert layers == 0 and "10240 MB free" in reason
    assert evicted == [1]


@SPLITS
def test_the_search_model_asks_for_the_memory_of_the_card_with_code(pc, tmp_path, saved):
    from localm.inference import embedder
    pc(OLD, NEW)
    mib = 1024 ** 2
    readings = _two_cards(8 * mib, 10 * mib)
    model = tmp_path / "embed.gguf"
    model.write_bytes(b"\0" * (10 * mib))                # needs 12 MiB
    cfg = _config(gpu_split_ratios=None, **saved)
    with _box(readings, _registry(readings, [1])), \
            mock.patch("localm.config.load_config", return_value=cfg):
        layers, reason = embedder._choose_embedder_gpu_layers(str(model), cfg)
    assert layers == 0 and "10 MB free" in reason


def test_a_load_that_leaves_every_chosen_card_out_takes_the_lease_of_all(pc):
    from localm.inference import load_lease
    pc(OLD, NEW)
    readings = _readings(OLD, NEW)
    with _box(readings, _registry(readings, [1])):
        assert load_lease.lease_keys({"gpu_split_indices": [0]}) == ("all",)
        assert load_lease.lease_keys({"gpu_split_indices": [0, 1]}) == ("gpu0", "gpu1")
        assert load_lease.lease_keys({"gpu_split_indices": [1]}) == ("gpu1",)


#: The places that ask for the memory of every card, each with the reason in a word.
_ASKS_FOR_EVERY_CARD = {
    "plugins/builtin/music/backends/native.py::cpu_reason": "music",
    "sysstats.py::_compute_vram": "meter",
    "sysstats.py::_cheap_vram": "meter",
    "vram.py::decide_media_swap": "media",
    "vram.py::media_keep_note": "media",
    "vram.py::_vram_free_reading": "release",
}


def test_every_caller_that_loads_a_gguf_model_asks_for_the_memory_of_its_cards():
    root = Path(discover.__file__).parent
    names = {"vram_capacity", "vram_capacity_joined"}

    def name(node):
        return getattr(node, "id", getattr(node, "attr", ""))
    without, with_it = set(), set()
    for path in sorted(root.rglob("*.py")):
        text = path.read_text(encoding="utf-8")
        if path.name == "discover.py" or "vram_capacity" not in text:
            continue
        for function in _functions(ast.parse(text).body):
            for call in ast.walk(function):
                if isinstance(call, ast.Call) and names & {name(n) for n in (call.func, *call.args)}:
                    told = {k.arg for k in call.keywords} & {"llama", "combined_only"}
                    (with_it if told else without).add(
                        f"{path.relative_to(root).as_posix()}::{function.name}")
    assert without == set(_ASKS_FOR_EVERY_CARD)
    assert with_it == {
        "cli/models.py::search_cmd",
        "plugins/builtin/jobs/runner.py::_load_engine",
        "plugins/gui/routes/models/discovery.py::register",
        "plugins/gui/routes/models/inventory.py::register",
        "plugins/mcpserver/tools/models.py::build",
        "inference/backends/llamacpp/_sizing.py::_split_free_total_bytes",
        "inference/embedder.py::_choose_embedder_gpu_layers",
        "inference/http_server.py::_probe_free_reader",
        "inference/http_server.py::_switch_probe_vram",
        "inference/http_server.py::routing_vram_reading",
        "inference/speech.py::_choose_gpu_layers",
        "plugins/mcpserver/server.py::_fits_alongside",
        "vram.py::decide_embedder_swap"}


# ------------------------------------------------------------------ lists, estimate, scheduled jobs

BIG = {"file": "m.gguf", "size_bytes": 30 * GIB, "n_parts": 1, "quant": "Q4_K_M"}      # fits two cards of 24 GB, not one


@pytest.fixture
def two(pc, monkeypatch):
    """A PC with a new and an old card, the settings of a new install."""
    from localm.inference.backends.llamacpp._sizing import VramSizingMixin
    pc(NEW, OLD)
    monkeypatch.setattr(VramSizingMixin, "_idle_vram_cap", classmethod(lambda cls, total: None))
    monkeypatch.setattr(discover, "hf_gguf_files", lambda repo, **kw: [dict(BIG)])
    readings = _readings(NEW, OLD)
    with _box(readings, _registry(readings, [0])), \
            mock.patch("localm.config.load_config", return_value=_config(
                gpu_split_indices=None, gpu_split_ratios=None, main_gpu_index=None)):
        yield pc


gui_app = test_discover_route.gui_app
_VRAM_INFO = discover.vram_info


@pytest.fixture
def page(gui_app, monkeypatch):
    """The page's server with the real reading of the cards."""
    monkeypatch.setattr(discover, "vram_info", _VRAM_INFO)
    return gui_app


def _get(page, path, known=True):
    if known:
        discover.left_out_note()            # as the start of the server or a load does
    with TestClient(page[0]) as client:
        r = client.get(path, headers=test_discover_route._hdr())
    assert r.status_code == 200, r.text
    return r.json()


def test_the_file_list_of_the_page_grades_against_the_card_with_code(two, page):
    found = _get(page, "/api/discover/files?repo=o/r")
    assert found["vram"]["total"] == 24 * GIB and found["files"][0]["fit"] == "too-big"


@pytest.mark.parametrize("formats, total", [("gguf", 24), ("gguf,hf", 48), ("hf", 48)])
def test_a_search_with_safetensors_counts_every_card(two, page, monkeypatch, formats, total):
    monkeypatch.setattr(discover, "hf_search", lambda *a, **kw: [])
    assert _get(page, f"/api/discover/search?q=x&formats={formats}")["vram"]["total"] == total * GIB


@pytest.mark.parametrize("name, total", [("m.gguf", 24), ("folder", 48)])
def test_the_estimate_counts_the_cards_of_the_engine_of_the_model(two, page, tmp_path, name, total):
    with mock.patch("localm.config.load_registry", return_value={
            "m": {"path": str(tmp_path / name), "source": "local"}}):
        found = _get(page, "/api/vram-estimate?model=m&n_ctx=4096&n_gpu_layers=99")
    assert found["total"] == total * GIB


def test_the_estimate_without_a_model_counts_every_card(two, page):
    with mock.patch("localm.config.load_registry", return_value={}):
        assert _get(page, "/api/vram-estimate?model=gone")["total"] == 48 * GIB


def test_the_card_list_of_the_page_brings_the_saved_shares(two, page):
    with mock.patch("localm.config.load_config", return_value=_config(
            gpu_split_indices=[0, 1], gpu_split_ratios=[3, 1], main_gpu_index=None)):
        found = _get(page, "/api/gpus")
    assert (found["gpu_split_indices"], found["gpu_split_ratios"]) == ([0, 1], [3, 1])


def test_the_card_list_of_the_page_names_the_old_card(two, page):
    assert [g.get("left_out") for g in _get(page, "/api/gpus")["gpus"]] == [None, "code"]


@pytest.mark.parametrize("path", ["gpus", "discover/files?repo=o/r", "discover/search?q=x&formats=gguf",
                                  "vram-estimate?model=m"])
def test_the_page_never_starts_the_question(two, page, monkeypatch, tmp_path, path):
    monkeypatch.setattr(discover, "hf_search", lambda *a, **kw: [])
    with mock.patch("localm.config.load_registry", return_value={
            "m": {"path": str(tmp_path / "m.gguf"), "source": "local"}}):
        found = _get(page, "/api/" + path, known=False)
    assert not two.asked and "left_out" not in str(found)


def test_the_mcp_file_list_grades_against_the_card_with_code(two):
    from localm.plugins.mcpserver.tools import models
    said = models.build(None)["list_model_files"]["handler"]({"repo": "o/r"})
    assert json.loads(said["content"][0]["text"])[0]["fit"] == "too-big"


@pytest.mark.parametrize("path, free", [("m.gguf", 20), ("folder", 40)])
def test_a_scheduled_job_counts_the_cards_of_the_engine_of_its_model(two, monkeypatch, path, free):
    from localm.plugins.builtin.jobs import runner
    weighed = []
    monkeypatch.setattr("localm.model_manager.unregistered_model_error", lambda name: None)
    monkeypatch.setattr("localm.model_manager.get_model_info", lambda name: (path, name))
    monkeypatch.setattr("localm.inference.engine.Engine", mock.MagicMock())
    monkeypatch.setattr("localm.inference.http_server._engine",
                        SimpleNamespace(loaded=True, display_name="other"))
    monkeypatch.setattr(vram, "should_swap_for_media", lambda free, est: weighed.append(free))
    runner._load_engine("m")
    assert weighed == [free * GIB]


# ------------------------------------------------------------------ said by its name

@pytest.mark.parametrize("cards, said", [((NEW, OLD), True), ((NEW, NEWER), False)])
def test_the_terminal_names_the_old_card(two, cards, said):
    from localm.cli import main
    two(*cards)
    readings = _readings(*cards)
    with _box(readings, _registry(readings, [0])), \
            mock.patch("localm.config.load_config", return_value=_config(
                gpu_split_indices=[0, 1], gpu_split_ratios=None, main_gpu_index=None)):
        shown = CliRunner().invoke(main, ["gpus"])
        files = CliRunner().invoke(main, ["search", "--files", "o/r"])
    assert shown.exit_code == files.exit_code == 0, shown.output + files.output
    assert (NO_CODE in " ".join(shown.output.split())) is said
    listed = " ".join(files.output.split())
    assert ("needs partial CPU offload" in listed) is said
    assert ("your main GPU's 24 GB" if said else "48 GB combined across your 2-GPU split") in listed


@pytest.mark.parametrize("cards, said", [((NEW, OLD), [NO_CODE]), ((NEW, NEWER), [])])
def test_doctor_and_the_start_of_the_server_name_the_old_card(pc, monkeypatch, capsys, cards, said):
    from localm.plugins.gui import cli as gui
    doctor = importlib.import_module("localm.cli.doctor")
    pc(*cards)
    monkeypatch.setattr(doctor, "_probe_gpu_devices", lambda: {
        "loaded": True, "devices": [["CUDA0", _loader.GGML_DEV_TYPE_GPU]], "error": ""})
    monkeypatch.setattr(doctor, "_provisioned_backend_name", lambda find: "cuda")
    assert doctor._check_gpu_verdict(lambda: None, True, True, kernels_ok=True) is True
    assert (NO_CODE in " ".join(capsys.readouterr().out.split())) is bool(said)
    printed, looked = [], threading.Event()
    monkeypatch.setattr(gui.card_fit, "notice", lambda: ["first"])
    monkeypatch.setattr("socket.create_connection", lambda *a: SimpleNamespace(close=lambda: None))
    real = discover.left_out_sentences
    monkeypatch.setattr(discover, "left_out_sentences", lambda: (real(), looked.set())[0])
    before = set(threading.enumerate())
    gui._say_unused_card(SimpleNamespace(print=lambda text, **kw: printed.append(text)),
                         "127.0.0.1", 1, threading.Event())
    assert looked.wait(20)
    for thread in set(threading.enumerate()) - before:
        thread.join(20)
    assert printed == ["first", *said]


def test_cards_that_cannot_be_told_apart_are_named_with_the_reason(pc, monkeypatch):
    pc(NEW, OLD)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1")
    said, = discover.left_out_sentences()
    assert "GTX 1080" in said and "CUDA_VISIBLE_DEVICES" in said


@pytest.mark.parametrize("left_out, status, said", [
    (["gfx1031"], "ok", "has kernels for your GPU (gfx1201)"),
    ([], "fail", "no GPU kernels for your GPU (gfx1031)")])
def test_doctor_reports_no_fault_for_an_old_amd_card_that_is_left_out(monkeypatch, tmp_path, left_out, status, said):
    from localm import diagnostics
    cards = [SimpleNamespace(arch=arch, integrated=False) for arch in ("gfx1201", "gfx1031")]
    monkeypatch.setattr(_gpu_targets, "cards_and_kernels", lambda folder: (cards, {"gfx1201"}))
    monkeypatch.setattr(card_code, "unfit_cards", lambda engine, ask=False: [
        card_code.Unfit("Old", chip, 0x20, "code", "GGUF models") for chip in left_out if ask])
    found = diagnostics.check_gpu_kernels(lambda: tmp_path)
    assert found.status == getattr(diagnostics, status.upper())
    assert said in found.findings[0].text


# ------------------------------------------------------------------ nothing changes

INSIDE_CARD = ("AMD Radeon(TM) Graphics", "gfx1036")
NOTHING_SAVED = {"gpu_split_indices": None, "main_gpu_index": None}
ONE_CARD = {"load index": 0, "capacity": (20, 24), "default split": None, "lease": ("all",),
            "split": None}

#: What the functions answered before cards were left out.
@pytest.mark.parametrize("engine, cards, order, saved, before", [
    ("nvidia", (NEW,), [0], NOTHING_SAVED, ONE_CARD),
    ("none", (), [], NOTHING_SAVED, {"load index": 0, "capacity": None, "default split": None,
                                     "lease": ("all",)}),
    ("vulkan", (NEW, OLD), [0, 1], {"gpu_split_indices": [0, 1], "main_gpu_index": 1},
     {"load index": 1, "capacity": (40, 48), "default split": None, "lease": ("gpu0", "gpu1"),
      "split": [0.5, 0.5]}),
    ("vulkan", (NEW, OLD), [0, 1], NOTHING_SAVED,
     {"load index": 0, "capacity": (40, 48), "default split": None, "lease": ("all",)}),
    ("amd", (("AMD Radeon RX 9070 XT", "gfx1201"),), [0], NOTHING_SAVED, ONE_CARD),
    ("amd", (INSIDE_CARD, ("AMD Radeon RX 9070 XT", "gfx1201")), [1], NOTHING_SAVED,
     {"load index": 1, "capacity": (20, 24), "default split": (20, 1), "lease": ("all",),
      "split": None})])
def test_nothing_changes_without_a_second_card_the_engine_cannot_use(
        pc, amd, monkeypatch, tmp_path, engine, cards, order, saved, before):
    from localm.inference import load_lease
    if engine == "amd":
        folder = amd(AMD_NEW, INSIDE, separate=["card at 03"])
        monkeypatch.setattr(sl, "runtime_in_use", lambda: {"dir": str(folder)})
    elif engine == "vulkan":
        folder = pc(*cards, marker="vulkan b1")
    else:
        folder = pc(*(cards or (FileNotFoundError("nvml.dll"),)))
    monkeypatch.setattr(discover, "_windows_largest_adapter_registry_entry", lambda: None)
    readings = _readings(*cards)
    for g in readings:
        g["integrated"] = g["name"] == INSIDE_CARD[0]
    cfg = _config(gpu_split_ratios=None, **saved)
    registry = _registry(readings, order)

    def capacity(**kw):
        found = discover.vram_capacity(**kw)
        return (found["free"] // GIB, found["total"] // GIB) if found else None
    with _box(readings, registry), \
            mock.patch.object(discover, "_native_gpu_index_space_is_opaque",
                              return_value=engine == "vulkan"), \
            mock.patch("localm.config.load_config", return_value=cfg):
        assert discover.left_out_note() == ""
        spread = discover.implicit_split_free()
        assert {"load index": discover.resolve_load_gpu_index(),
                "capacity": capacity(llama=True), "lease": load_lease.lease_keys(),
                "default split": spread and (spread["free"] // GIB, spread["devices"])} == {
                    k: v for k, v in before.items() if k != "split"}
        assert capacity() == before["capacity"]
        assert discover.llama_settings(cfg, readings, ask=True) is cfg
        assert discover.default_split_main_gpu(gpus=readings) is None
    if "split" in before and engine != "vulkan":
        params = _load(_backend(tmp_path), readings, registry, cfg)
        assert params["gpu_split_ratios"] == before["split"] and "main_gpu" not in params
    elif "split" in before:
        with _box(readings, registry), mock.patch.object(
                discover, "_native_gpu_index_space_is_opaque", return_value=True):
            assert discover.resolve_auto_split_ratios(cfg) == before["split"]
            assert discover.configured_split_placement(cfg) is None
    card_code.hide_unfit_cards(card_family.engine(folder))
    assert not [v for maker in card_code._VISIBLE.values() for v in maker if v in os.environ]
    assert amd.started == []


#: The functions of ``discover`` that load the saved settings themselves: for PyTorch, ComfyUI
#: and labels, or in the worker, whose reading has its own numbers.
_LOAD_SAVED = {
    "llama_settings", "left_out_note", "load_gpu_entry", "apply_main_gpu", "apply_gpu_split",
    "_vram_info_from", "vram_capacity", "split_device_count", "applied_split_device_count",
    "gpu_split_shortfall", "resolve_preferred_device", "listed_gpu_order", "torch_cards",
    "visible_device_order", "comfy_gpu_option", "plan_media_placement", "comfy_env", "media_card",
    "missing_cards", "unusable_choice_refusal", "implicit_split_capacity",
    "_on_the_runtimes_list", "unclear_cards", "_unclear_news", "_may_open",
    "job_card_numbers", "load_card_numbers"}

#: Every place that may read a GPU choice as it is saved, and why; a file or one function of it.
_MAY_READ_SAVED = {
    "inference/backends/_hf_worker.py": "PyTorch",
    "vram.py": "ComfyUI and the picture engine",
    "cli/models.py": "shows the settings",
    "plugins/gui/routes/models/inventory.py": "shows the settings",
    "gpu_choice.py": "keeps the saved choice itself up to the cards, an old one too",
    "discover.py::_device_choice_configured": "PyTorch and ComfyUI",
    "discover.py::resolve_preferred_device": "ComfyUI",
    "discover.py::visible_device_order": "ComfyUI",
    "discover.py::media_card": "the media engines, whose own cards without code it takes out",
    "discover.py::_chosen_numbers": "is given the settings",
    "discover.py::in_torch_numbers": "is given the settings",
    "discover.py::missing_cards": "names what the settings chose",
    "discover.py::unusable_choice_refusal": "names what the settings chose",
    "discover.py::unclear_cards": "names what the settings chose",
    "discover.py::main_gpu_of_its_own": "is given the settings",
    "discover.py::untold_spread": "is given the settings",
    "card_use.py::choice": "compares what was chosen",
    "discover.py::listed_gpu_order": "the wording of a warning",
    "discover.py::torch_cards": "PyTorch",
    "discover.py::_may_open": "every chosen card may be opened, an old one too",
    "discover.py::split_device_count": "a label",
    "discover.py::applied_split_device_count": "counts the settings it is given",
    "discover.py::_implicit_split_readings": "is given the settings",
    "discover.py::_primary_slot": "is given the settings",
    "discover.py::left_out_note": "names what the settings chose",
    "discover.py::apply_gpu_split": "the worker",
    "discover.py::apply_main_gpu": "the worker",
    "inference/backends/llamacpp/_sizing.py::_split_free_total_bytes": "vram_capacity decides",
    "inference/backends/llamacpp/_sizing.py::_implicit_split_inputs": "plans no saved split",
    "inference/backends/llamacpp/_sizing.py::_gpu_split_configured": "whether one is saved",
}
_CHOICES = {"gpu_split_indices", "gpu_split_ratios", "main_gpu_index"}


def _functions(body):
    """The functions and methods in *body*, without those inside another one."""
    for node in body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            yield node
        elif isinstance(node, ast.ClassDef):
            yield from _functions(node.body)


def _called(function):
    return {getattr(c.func, "id", getattr(c.func, "attr", ""))
            for c in ast.walk(function) if isinstance(c, ast.Call)}


def _reads_a_choice(function):
    for node in ast.walk(function):
        if isinstance(node, ast.Call) and getattr(node.func, "attr", "") == "get" and node.args:
            key = node.args[0]
        elif isinstance(node, ast.Subscript) and isinstance(node.ctx, ast.Load):
            key = node.slice
        else:
            continue
        if isinstance(key, ast.Constant) and key.value in _CHOICES:
            return True
    return False


def test_every_llama_cpp_plan_takes_the_settings_without_the_old_card():
    root = Path(discover.__file__).parent
    raw = set()
    for path in sorted(root.rglob("*.py")):
        text = path.read_text(encoding="utf-8")
        if not any(choice in text for choice in _CHOICES):
            continue
        rel = path.relative_to(root).as_posix()
        raw |= {f"{rel}::{f.name}" for f in _functions(ast.parse(text).body)
                if _reads_a_choice(f) and "llama_settings" not in _called(f)}
    assert {r for r in raw if r not in _MAY_READ_SAVED and r.split("::")[0] not in _MAY_READ_SAVED} == {
        "discover.py::llama_settings"}
    calls = {f.name: _called(f) for f in _functions(ast.parse(
        Path(discover.__file__).read_text(encoding="utf-8")).body)}
    assert {name for name, called in calls.items() if "load_config" in called} <= _LOAD_SAVED
    # These serve PyTorch as well, and take the old card out for llama.cpp.
    for name in ("vram_capacity", "gpu_split_shortfall"):
        assert "llama_settings" in calls[name], name


# ------------------------------------------------------------------ pictures

@pytest.fixture
def pictures(pc, monkeypatch, tmp_path):
    """The stable-diffusion.cpp CUDA build on a PC with a GTX 980 Ti and an RTX 4070."""
    pc(MAXWELL, NEW)
    folder = tmp_path / f"{pins.TAG}-cuda"
    folder.mkdir()
    (folder / runtime.MARKER).write_text("{}", encoding="utf-8")
    monkeypatch.setattr(runtime, "resolve",
                        lambda choice="auto": runtime.Runtime(backend="cuda", path=folder))
    return folder


def test_pictures_start_with_the_card_without_code_hidden(pictures):
    (card,) = card_code.unfit_cards(runtime.card_engine(pictures), ask=True)
    assert card.sentence() == (
        "GTX 980 Ti is not used for pictures: the installed engine does not support it.")
    _child._prepare_environment(pictures)
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "GPU-b1"


def test_the_picture_engine_judges_by_its_own_chips(pc, pictures):
    pc(OLD, NEW)
    assert card_code.unfit_cards(runtime.card_engine(pictures), ask=True) == []


@pytest.mark.parametrize("plugin, settings, short", [
    ("image", {"backend": "native"}, {"index": 1, "free": 2 * GIB}),
    ("video", {"backend": "native"}, {"index": 1, "free": 2 * GIB}),
    ("image", {"backend": "comfy"}, None),
    (None, {"backend": "native", "native_engine": "koboldcpp"}, None)])     # music
def test_the_memory_sentence_of_a_picture_names_the_card_it_goes_to(
        pictures, plugin, settings, short):
    settings = {"native": {}, **settings}
    if plugin:
        backend = importlib.import_module(f"localm.plugins.builtin.{plugin}.backend")
        settings = backend.prepare_for_job(
            settings, {"plugins": {plugin: {"vram_estimate_gb": 4}}})
    settings = {**settings, "swap_policy": "auto", "vram_estimate_bytes": 4 * GIB}
    readings = _readings(MAXWELL, NEW, free=(6, 2))
    cfg = _config(gpu_split_indices=None, gpu_split_ratios=None, main_gpu_index=None)
    with _box(readings, []):
        found = vram.media_single_device_shortfall(settings, config=cfg)
    assert (found and {k: found[k] for k in ("index", "free")}) == short
