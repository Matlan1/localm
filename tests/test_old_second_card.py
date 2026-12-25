# SPDX-License-Identifier: AGPL-3.0-or-later
"""A second graphics card the installed engine has no code for is left out: hidden from the
engine before it starts, out of the plan of a llama.cpp load, and named in one sentence.
With invented cards; that the engine really passes over a hidden card is not shown here."""

from __future__ import annotations

import ast
import inspect
import os
from types import SimpleNamespace
from unittest import mock

import pytest

from localm import card_code, discover, vram
from localm import setup_llama as sl
from localm.inference.backends.gguf import GgufBackend
from localm.inference.backends.llamacpp import _gpu_targets, _loader
from localm.media.sdcpp import _child, pins, runtime
from localm.setup_llama import _hip_probe, card_family
from tests import test_gpu_placement
from tests.test_implicit_split_fit import _config
from tests.test_multigpu_config_placement import _backend, _box, _load, _worker_writes

GIB = 1024 ** 3
NEW, OLD, NEWER = ("NVIDIA GeForce RTX 4070", "8.9"), ("NVIDIA GeForce GTX 1080", "6.1"), (
    "NVIDIA GeForce RTX 4090", "8.9")
MAXWELL = ("NVIDIA GeForce GTX 980 Ti", "5.2")
NO_CODE = "GTX 1080 is not used for GGUF models: the installed engine has no code for it."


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
    for name in (*card_code._VISIBILITY, "LOCALM_CARDS_FOR_GGUF", "LOCALM_CARDS_FOR_PICTURES"):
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


def test_the_engine_starts_with_the_old_card_hidden(pc, monkeypatch):
    folder = pc(NEW, OLD)
    (folder / _loader.lib_filename()).write_bytes(b"")
    monkeypatch.setattr(_loader, "_loaded_lib", None)
    monkeypatch.setattr(_loader, "_settled_binary_dir", lambda explicit: folder)
    seen = []

    class FirstLibrary(Exception):
        pass

    def first(_folder):
        seen.append(os.environ.get("CUDA_VISIBLE_DEVICES"))
        raise FirstLibrary
    monkeypatch.setattr(_loader, "_preload_newer_libstdcxx", first)
    with pytest.raises(FirstLibrary):
        _loader.load_lib()
    assert seen == ["GPU-a0"]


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
    assert "GTX 1080" in note and "CUDA_VISIBLE_DEVICES" in note


def test_a_process_that_hides_every_card_is_left_alone(pc, monkeypatch):
    folder = pc(NEW, OLD)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "-1")
    assert _visible(folder) == "-1"
    assert pc.asked == []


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
    del os.environ["CUDA_VISIBLE_DEVICES"]
    pc(OSError("the driver does not answer"))
    assert card_code.unfit_cards(engine, ask=True) == []
    assert card_code.unfit_cards(engine) == []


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

    def make(*lines, separate=2):
        (tmp_path / sl._BACKEND_MARKER).write_text("hip b1 for=gfx120x\n", encoding="utf-8")
        (tmp_path / "libggml-hip.so").write_bytes(b"--gfx1201\0--gfx1200\0")
        monkeypatch.setattr(card_code, "_separate_amd_cards", lambda: separate)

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
    card_code.hide_unfit_cards(card_family.engine(amd(AMD_NEW, INSIDE, separate=1)))
    assert amd.started == [] and "HIP_VISIBLE_DEVICES" not in os.environ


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
        assert discover.vram_capacity(cfg)["free"] == 38 * GIB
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


#: The functions of ``discover`` that read the saved settings as they are: for PyTorch,
#: ComfyUI and labels, or in the worker, whose reading has its own numbers.
_AS_SAVED = {
    "llama_settings", "left_out_note", "load_gpu_entry", "apply_main_gpu", "apply_gpu_split",
    "_vram_info_from", "vram_capacity", "split_device_count", "applied_split_device_count",
    "gpu_split_shortfall", "resolve_preferred_device", "listed_gpu_order", "hf_gpu_order",
    "visible_device_order", "comfy_gpu_option", "plan_media_placement"}


def test_every_llama_cpp_plan_takes_the_settings_without_the_old_card():
    calls = {}
    for node in ast.parse(inspect.getsource(discover)).body:
        if isinstance(node, ast.FunctionDef):
            calls[node.name] = {getattr(c.func, "id", getattr(c.func, "attr", ""))
                                for c in ast.walk(node) if isinstance(c, ast.Call)}
    assert {name for name, called in calls.items() if "load_config" in called} <= _AS_SAVED
    # These two serve both, and take the old card out for llama.cpp.
    for name in ("vram_capacity", "gpu_split_shortfall", "gguf_split_devices"):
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
        "GTX 980 Ti is not used for pictures: the installed engine has no code for it.")
    _child._prepare_environment(pictures)
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "GPU-b1"


def test_the_picture_engine_judges_by_its_own_chips(pc, pictures):
    pc(OLD, NEW)
    assert card_code.unfit_cards(runtime.card_engine(pictures), ask=True) == []


@pytest.mark.parametrize("settings, short", [
    ({"backend": "native", "native": {}}, {"index": 1, "free": 2 * GIB}),
    ({"backend": "comfy", "native": {}}, None),
    ({"backend": "native", "native": {}, "native_runtime": "auto"}, None)])     # music
def test_the_memory_sentence_of_a_picture_names_the_card_it_goes_to(pictures, settings, short):
    readings = _readings(MAXWELL, NEW, free=(6, 2))
    cfg = _config(gpu_split_indices=None, gpu_split_ratios=None, main_gpu_index=None)
    with _box(readings, []):
        found = vram.media_single_device_shortfall(
            {"swap_policy": "auto", "vram_estimate_bytes": 4 * GIB, **settings}, config=cfg)
    assert (found and {k: found[k] for k in ("index", "free")}) == short
