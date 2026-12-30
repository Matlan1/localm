# SPDX-License-Identifier: AGPL-3.0-or-later
"""LocaLM reads what the NVIDIA cards have free without opening one of them."""

import importlib
import io
import json
import subprocess
import sys
import uuid
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from localm import _torch_gpu_probe, card_use, discover, nvidia_look
from localm.inference.backends.gguf import GgufBackend
from localm.inference.backends.llamacpp import _loader, _sizing

GB = 1024 ** 3
IDS = [uuid.UUID(int=i + 1) for i in range(3)]


def _set(ref, value):
    ref._obj.value = value


class _Driver:
    """Three cards; CUDA counts them 2, 0, 1 of NVML's. A function in *fails* answers with an error."""

    def __init__(self, free=(3, 15, 9), total=16, mig=False, fails=()):
        self.free, self.total, self.mig, self.fails, self.asked = free, total, mig, fails, []

    def __getattr__(self, name):
        def call(*args):
            self.asked.append(name)
            return 999 if name in self.fails else getattr(self, f"_{name}", lambda *a: None)(*args) or 0
        if name.startswith("_"):
            raise AttributeError(name)
        return call

    def _cuDeviceGetCount(self, n):
        _set(n, 3)

    def _cuDeviceGet(self, device, i):
        _set(device, i.value)

    def _cuDeviceGetName(self, name, _size, device):
        name.value = f"RTX {device.value}".encode()

    def _cuDeviceTotalMem_v2(self, total, _device):
        _set(total, self.total * GB)

    def _cuDeviceGetUuid(self, ident, device):
        ident._obj[:] = IDS[(device.value + 2) % 3].bytes

    def _cuDeviceGetPCIBusId(self, place, _size, device):
        place.value = f"0000:{0x41 + (device.value + 2) % 3:02X}:00.0".encode()

    def _nvmlDeviceGetHandleByUUID(self, ident, handle):
        _set(handle, 1 + [f"GPU-{i}".encode() for i in IDS].index(ident))

    def _nvmlDeviceGetMemoryInfo(self, handle, memory):
        memory._obj.free = self.free[handle.value - 1] * GB
        memory._obj.total = self.total * GB * (4 if self.mig else 1)


@pytest.fixture
def driver(monkeypatch):
    def make(**kw):
        d = _Driver(**kw)
        monkeypatch.setattr(nvidia_look, "_library", lambda *names: d)
        return d
    return make


def test_the_cards_are_read_in_cudas_order_without_opening_one(driver):
    d = driver()
    found = nvidia_look.cards()
    assert [(c["index"], c["name"], c["free"] // GB, c["pci_bus_id"], c["device_id"]) for c in found] == [
        (0, "RTX 0", 9, 0x43, "0000:43:00.0"), (1, "RTX 1", 3, 0x41, "0000:41:00.0"),
        (2, "RTX 2", 15, 0x42, "0000:42:00.0")]
    assert found[0]["uuid"] == f"GPU-{IDS[2]}" and found[0]["total"] == 16 * GB
    assert not [a for a in d.asked if "Ctx" in a or "MemGetInfo" in a]


@pytest.fixture(autouse=True)
def smi(monkeypatch):
    """What nvidia-smi says of each card (its number there: free GB); it does not answer until it is told."""
    said: dict = {}

    def run(command, **kw):
        assert command == ["nvidia-smi", "--query-gpu=uuid,memory.total,memory.free", "--format=csv,noheader,nounits"]
        if not said:
            raise subprocess.TimeoutExpired(command, 5)
        return SimpleNamespace(returncode=0, stdout="".join(
            f"GPU-{IDS[i]}, {total * 1024}, {free * 1024}\n" for i, (total, free) in said.items()))
    monkeypatch.setattr("localm.sysprog.find", lambda name: name)
    monkeypatch.setattr(nvidia_look.subprocess, "run", run)
    monkeypatch.setattr(nvidia_look, "_SMI_PAUSE_S", 0)
    return said


@pytest.mark.parametrize("state", [{"fails": ("cuInit",)}, {"fails": ("cuDeviceGetUuid",)}, {"mig": True}])
def test_a_driver_that_does_not_answer_for_each_card_gives_nothing(driver, state):
    driver(**state)
    assert nvidia_look.cards() is None


@pytest.mark.parametrize("fails", ["nvmlInit_v2", "nvmlDeviceGetHandleByUUID", "nvmlDeviceGetMemoryInfo"])
def test_where_nvml_is_silent_nvidia_smi_says_what_is_free(driver, smi, fails):
    driver(fails=(fails,))
    assert [(c["name"], c["total"] // GB, c["pci_bus_id"], c["free"]) for c in nvidia_look.cards()] == [
        ("RTX 0", 16, 0x43, None), ("RTX 1", 16, 0x41, None), ("RTX 2", 16, 0x42, None)], "nobody says it"
    smi.update({0: (16, 3), 2: (16, 9)})
    assert [c["free"] and c["free"] // GB for c in nvidia_look.cards()] == [9, 3, None], "by its UUID"
    smi[1] = (64, 15)
    assert nvidia_look.cards() is None, "a part of a larger card"


def test_nvidia_smi_is_not_asked_where_nvml_answers(driver, monkeypatch):
    driver()
    monkeypatch.setattr(nvidia_look, "_by_nvidia_smi", lambda: pytest.fail("asked"))
    assert [c["free"] // GB for c in nvidia_look.cards()] == [9, 3, 15]


def test_an_nvidia_smi_that_hangs_costs_one_short_wait(driver, monkeypatch):
    """The reading in this process is given up after ``_TORCH_RESIDENT_READ_TIMEOUT``."""
    driver(fails=("nvmlInit_v2",))
    waited = []

    def hang(command, timeout=None, **kw):
        waited.append(timeout)
        raise subprocess.TimeoutExpired(command, timeout)
    monkeypatch.setattr(nvidia_look.subprocess, "run", hang)
    monkeypatch.setattr(nvidia_look, "_SMI_PAUSE_S", 60)
    monkeypatch.setattr(nvidia_look, "_smi_paused_until", 0.0)
    assert [[c["free"] for c in nvidia_look.cards()] for _ in range(3)] == [[None] * 3] * 3
    assert len(waited) == 1 and waited[0] < discover._TORCH_RESIDENT_READ_TIMEOUT
    monkeypatch.setattr(nvidia_look.time, "monotonic", lambda real=nvidia_look.time.monotonic: real() + 61)
    nvidia_look.cards()
    assert len(waited) == 2, "asked again after the pause"


def test_a_computer_without_the_driver_gives_nothing(monkeypatch):
    def none(*names):
        raise OSError("no such library")
    monkeypatch.setattr(nvidia_look, "_library", none)
    assert nvidia_look.cards() is None


def _torch(cuda="12.8", count=3):
    torch = MagicMock()
    torch.version = SimpleNamespace(cuda=cuda, hip=None if cuda else "7.1")
    torch.cuda.is_available.return_value = True
    torch.cuda.device_count.return_value = count
    torch.cuda.mem_get_info.return_value = (1 * GB, 2 * GB)
    torch.cuda.get_device_name.return_value = "X"
    return torch


@pytest.mark.parametrize("read", [_torch_gpu_probe._enumerate, discover._torch_gpus_resident])
def test_pytorch_opens_a_card_only_where_the_driver_does_not_answer(driver, monkeypatch, smi, read):
    d = driver()
    torch = _torch()
    monkeypatch.setitem(__import__("sys").modules, "torch", torch)
    assert [(g["index"], g["free"] // GB, g["pci_bus_id"], g["integrated"]) for g in read()] == [
        (0, 9, 0x43, False), (1, 3, 0x41, False), (2, 15, 0x42, False)]
    torch.cuda.mem_get_info.assert_not_called()
    d.fails = ("nvmlDeviceGetMemoryInfo",)
    smi.update({0: (16, 3), 1: (16, 15), 2: (16, 9)})
    assert [g["free"] // GB for g in read()] == [9, 3, 15]
    torch.cuda.mem_get_info.assert_not_called()
    smi.clear()
    assert [g["free"] // GB for g in read()] == [1, 1, 1], "nothing is chosen, so each may be used"


@pytest.fixture
def silent(driver, monkeypatch):
    """``silent(cuda=True, **settings)``: three cards of which nothing says the free memory. Returns the cards PyTorch opened."""
    def put(cuda=True, opaque=False, entered=False, **settings):
        driver(fails=("nvmlInit_v2",) if cuda else ("cuDeviceGetUuid",))
        torch = _torch()
        torch.cuda.get_device_properties.side_effect = lambda i: SimpleNamespace(
            total_memory=16 * GB, is_integrated=0, pci_bus_id=0x41 + i)
        opened: list = []
        torch.cuda.mem_get_info.side_effect = lambda i: opened.append(i) or (1 * GB, 16 * GB)
        monkeypatch.setitem(sys.modules, "torch", torch)
        monkeypatch.setattr("localm.config.load_config", lambda: settings)
        monkeypatch.setattr(card_use, "_entered", entered)
        monkeypatch.setattr(discover, "_native_gpu_index_space_is_opaque", lambda: opaque)
        monkeypatch.setattr(discover, "_opened_said", {})
        return opened
    return put


@pytest.mark.parametrize("cuda", [True, False])
@pytest.mark.parametrize("settings, may", [
    (dict(gpu_split_indices=[2]), [2]), (dict(main_gpu_index=0), [0]), (dict(gpu_split_indices=[2, 0], main_gpu_index=1), [0, 2]),
    (dict(gpu_split_indices=[1], opaque=True), []), (dict(), [0, 1, 2]), (dict(gpu_split_indices=[2], entered=True), [0, 1, 2])])
def test_of_silent_cards_only_those_that_may_be_used_are_opened(silent, cuda, settings, may):
    opened = silent(cuda=cuda, **settings)
    found = discover._torch_gpus_resident()
    assert opened == may
    assert [(g["index"], g["total"] // GB, "free" in g, "opened" in g) for g in found] == [
        (i, 16, i in may, False) for i in range(3)], "every card stays in the list"


def _kept(number, card, **more):
    """The settings after card *card* was chosen as number *number*."""
    return {"gpu_split_indices": [number], **more, "gpu_choice": {
        "names": {str(number): "RTX"}, "ids": {str(number): f"GPU-{IDS[card]}"}}}


@pytest.mark.parametrize("settings, may", [
    (_kept(1, card=2), [0]), (_kept(1, card=0), [1]), (_kept(1, card=2, gpu_choice_follows="number"), [1])])
def test_the_chosen_card_is_opened_also_when_its_number_changed(silent, settings, may):
    opened = silent(**settings)
    assert ["free" in g for g in discover._torch_gpus_resident()] == [i in may for i in range(3)] and opened == may
    assert not any("uuid" in g for g in discover._torch_gpus_resident())
    allowed = discover._may_open()
    assert nvidia_look.from_text(nvidia_look.as_text(allowed)) == allowed


def test_a_chosen_card_is_opened_by_its_number_where_no_id_is_known(silent):
    opened = silent(cuda=False, **_kept(1, card=2))
    discover._torch_gpus_resident()
    assert opened == [1]


def test_an_opening_is_said_once_until_a_reading_needs_none(monkeypatch, caplog):
    monkeypatch.setattr(discover, "_opened_said", {})
    with caplog.at_level("INFO", logger="localm"):
        for process, card in (("a (1)", 0), ("b (2)", 0), ("a (3)", 0), ("b (4)", 0), ("a (5)", 1), ("a (6)", None), ("a (7)", 1)):
            discover._say_opened([{"index": card, "name": "RTX", "opened": True}] if card is not None else [], process)
    assert [r.getMessage().rpartition("by ")[2] for r in caplog.records] == ["a (1)", "b (2)", "a (5)", "a (7)"]


def test_the_only_card_is_opened_as_before(silent):
    opened = silent(main_gpu_index=4)
    sys.modules["torch"].cuda.device_count.return_value = 1
    assert [g["free"] // GB for g in discover._torch_gpus_resident()] == [1] and opened == [0]


def test_an_amd_build_is_asked_as_before(silent):
    opened = silent(gpu_split_indices=[2])
    sys.modules["torch"].version = SimpleNamespace(cuda=None, hip="7.1")
    assert ["free" in g for g in discover._torch_gpus_resident()] == [True] * 3 and opened == [0, 1, 2]


@pytest.mark.parametrize("settings, given", [(dict(gpu_split_indices=[2, 0]), "--may-open=0,2"), (dict(gpu_split_indices=[1], opaque=True), "--may-open="),
                                             (dict(), None)])
def test_the_pytorch_probe_is_told_which_cards_it_may_open(silent, monkeypatch, caplog, settings, given):
    opened = silent(**settings)
    asked = []

    class Child:
        pid, returncode = 77, 0

        def __init__(self, argv, **kw):
            asked.append(argv)

        def communicate(self, timeout=None):
            return json.dumps(_torch_gpu_probe._enumerate(_torch_gpu_probe._may_open(asked[-1]))), ""
    monkeypatch.setattr("subprocess.Popen", Child)
    with caplog.at_level("INFO", logger="localm"):
        found = [discover._torch_gpus_isolated() for _ in range(2)]
    assert [a for a in asked[0] if a.startswith("--may-open")] == ([given] if given is not None else [])
    assert [[g["index"] for g in f] for f in found] == [[0, 1, 2]] * 2 and not any("opened" in g for f in found for g in f)
    said = [r.getMessage() for r in caplog.records if r.levelname == "INFO" and "opened for their free memory" in r.getMessage()]
    assert len(said) == (1 if opened else 0), "said once, not at every reading"
    if opened:
        cards = ", ".join(f"GPU {i} (RTX {i})" for i in sorted(set(opened)))
        assert said == [f"opened for their free memory, because neither the NVIDIA driver nor nvidia-smi told it: {cards}; "
                        "by the PyTorch probe (77)"]


def test_a_card_without_a_figure_gets_it_once_one_of_them_says_it(monkeypatch):
    kept = [{"index": 0, "name": "RTX A4000", "total": 16 * GB, "free": 1 * GB, "pci_bus_id": 0x41},
            {"index": 1, "name": "RTX A4000", "total": 16 * GB, "pci_bus_id": 0x42}]
    fresh = discover.fresh_device_readings(kept, nvidia_smi=lambda: {0x41: (16 * GB, 3 * GB), 0x42: (16 * GB, 15 * GB)})
    assert [(g["free"] // GB, g["free_scope"]) for g in fresh] == [(3, discover.FREE_SCOPE_DEVICE), (15, discover.FREE_SCOPE_DEVICE)]
    fresh = discover.fresh_device_readings(kept, nvidia_smi=lambda: {0x41: (16 * GB, 3 * GB)})
    assert [g.get("free") for g in fresh] == [3 * GB, None]
    asked = []
    monkeypatch.setattr(discover.sys, "platform", "linux")
    monkeypatch.setattr(discover, "_linux_used_by_bus", lambda bus, cards: {0x41: 13 * GB, 0x42: 1 * GB}[bus])
    fresh = discover.fresh_device_readings(kept, nvidia_smi=lambda: asked.append(1) or {})
    assert [g["free"] // GB for g in fresh] == [3, 15] and len(asked) == 1, "from the Linux driver, nvidia-smi asked once"


@pytest.fixture
def listing(silent, monkeypatch):
    """The list of cards of a computer whose driver is silent and where card 2 of three is chosen."""
    opened = silent(gpu_split_indices=[2], main_gpu_index=None)
    monkeypatch.setattr(discover, "_list_gpus_probe", lambda: (
        out := discover._torch_gpus_resident(), discover._apply_device_global_free(out))[0])
    return opened


def test_the_terminal_lists_a_card_that_was_not_opened(listing, monkeypatch):
    from click.testing import CliRunner

    from localm.cli.models import gpus_cmd
    monkeypatch.setattr("localm.cli.models.load_config", lambda: {"gpu_split_indices": [2]}, raising=False)
    said = CliRunner().invoke(gpus_cmd).output
    assert [" ".join(line.split()) for line in said.splitlines() if "RTX" in line] == [
        "0 RTX 0 16.0 GB total", "1 RTX 1 16.0 GB total", "2 RTX 2 1.0 GB free / 16.0 GB total (split)"]
    assert set(listing) == {2}


def test_the_choice_and_the_meter_keep_a_card_that_was_not_opened(listing):
    from localm import sysstats
    gpus = discover.list_gpus()
    assert discover.resolve_gpu_split([0, 2], None, gpus=gpus) and {i for i, _ in discover.resolve_gpu_split([0, 2], None, gpus=gpus)} == {0, 2}
    rows = sysstats._compute_vram()["vram"]["devices"]
    assert [(r["index"], r["total"] // GB, "used" in r) for r in rows] == [(0, 16, False), (1, 16, False), (2, 16, True)]
    assert set(listing) == {2}


@pytest.mark.parametrize("torch", [_torch(cuda=None), _torch(count=2)])
def test_another_build_or_another_count_is_asked_as_before(driver, torch):
    driver()
    assert _torch_gpu_probe.unopened(torch) is None


@pytest.fixture
def registry(monkeypatch):
    """A llama.cpp runtime with three CUDA cards; returns the list of cards it opened."""
    opened = []

    class Call:
        def __init__(self, f):
            self.f = f

        def __call__(self, *a):
            return self.f(*a)

    def memory(dev, free, total):
        opened.append(dev)
        free._obj.value, total._obj.value = 1 * GB, 2 * GB

    def props(dev, out):
        opened.append(dev)
        out._obj.device_id = b"0000:99:00.0"
    calls = {"count": lambda: 4, "get": lambda i: i + 1, "type": lambda d: 0 if d == 4 else _loader.GGML_DEV_TYPE_GPU,
             "name": lambda d: f"CUDA{d - 1}".encode(), "description": lambda d: b"RTX", "memory": memory,
             "get_props": props}
    symbols = {f"ggml_backend_dev_{k}": Call(f) for k, f in calls.items()}
    monkeypatch.setattr(_loader, "load_lib", lambda: None)
    monkeypatch.setattr(_loader, "_ggml_dev_handles", lambda: [])
    monkeypatch.setattr(_loader, "_ggml_sym", lambda handles, name: symbols.get(name))
    return opened


@pytest.mark.parametrize("known, may, opened", [
    (True, {2: None}, [2]), (True, {1: f"GPU-{IDS[2]}"}, [0]), (True, {}, []), (True, None, [0, 1, 2]),
    (False, {2: None}, [2]), (False, {1: f"GPU-{IDS[2]}"}, [1]), (False, {}, []), (False, None, [0, 1, 2])])
def test_of_cards_nobody_says_the_free_memory_of_the_llama_cpp_list_opens_only_those_that_may_be(
        driver, registry, known, may, opened):
    driver(fails=("nvmlInit_v2",) if known else ("cuInit",))
    found = _loader.native_device_inventory(may)
    assert [(x["name"], x["free"] // GB, x["total"] // GB, x.get("opened", False)) for x in found] == [
        (f"CUDA{i}", 1, 2, True) if i in opened else (f"CUDA{i}", 0, 16 if known else 0, False) for i in range(3)]
    assert {d - 1 for d in registry} == set(opened)


def _by_the_probe(monkeypatch):
    """The llama.cpp list as the probe process makes it, from the line it is sent."""
    from localm.inference.backends.llamacpp import _vram_probe
    lines = []

    def ask(line, parse, opens=False):
        lines.append(line)
        out = io.StringIO()
        with monkeypatch.context() as m:
            m.setattr(sys, "stdin", io.StringIO(line))
            m.setattr(sys, "stdout", out)
            _vram_probe.main()
        return parse(out.getvalue().strip())
    monkeypatch.setattr(_loader, "_probe_roundtrip", ask)
    monkeypatch.setattr(_loader, "runtime_identity", lambda: "x")
    monkeypatch.setattr(_loader, "leave_cards", lambda: None)
    return lines


@pytest.mark.parametrize("settings, line, opened", [
    (dict(gpu_split_indices=[2, 0]), "devices may-open=0,2\n", [0, 2]), (dict(), "devices\n", [0, 1, 2]),
    (_kept(1, card=2), f"devices may-open=1=GPU-{IDS[2]}\n", [0]),
    (dict(gpu_split_indices=[1], opaque=True), "devices may-open=\n", [])])
def test_the_llama_cpp_probe_is_told_which_cards_it_may_open(silent, registry, monkeypatch, caplog, settings, line, opened):
    silent(**settings)
    lines = _by_the_probe(monkeypatch)
    with caplog.at_level("INFO", logger="localm"):
        found = [_loader.gpu_devices_isolated() for _ in range(2)]
    assert lines == [line] * 2
    assert [[x["free"] // GB for x in f] for f in found] == [[int(i in opened) for i in range(3)]] * 2
    assert not any("opened" in x for f in found for x in f)
    said = [r.getMessage() for r in caplog.records if "by the llama.cpp probe" in r.getMessage()]
    assert len(said) == (1 if opened else 0) and all(f"GPU {i} (RTX)" in said[0] for i in opened)


@pytest.mark.parametrize("chosen, units, room", [([0, 1], [23, 7], None), ([1], None, 7)])
def test_without_pytorch_the_chosen_cards_get_their_shares_and_their_room(silent, registry, monkeypatch, chosen, units, room):
    silent(gpu_split_indices=chosen)
    _by_the_probe(monkeypatch)
    _loader._ggml_sym([], "ggml_backend_dev_memory").f = lambda dev, free, total: registry.append(dev) or [
        _set(ref, size * GB) for ref, size in zip((free, total), {1: (23, 24), 2: (7, 8)}[dev], strict=True)]
    monkeypatch.setattr(discover, "_native_backend_ggml_names", lambda: ["ggml-cuda.dll"])
    monkeypatch.setattr(discover, "_list_gpus_kw", lambda **k: ([], discover.GPU_PROBE_OK))
    monkeypatch.setattr(discover, "last_gpu_reading", lambda: [])
    monkeypatch.setattr(discover, "left_out_cards", lambda *a, **k: {})
    cfg = {"gpu_split_indices": chosen}
    cards = discover.chosen_cards(cfg)
    assert [c["index"] for c in cards] == chosen and [c["free"] // GB for c in cards] == [[23, 7][i] for i in chosen]
    if units:
        assert cards[0]["units"] * units[1] == cards[1]["units"] * units[0]
    assert discover.implicit_split_capacity(cfg).get("free") == (room and room * GB)
    assert {d - 1 for d in registry} == set(chosen)


def test_the_doctor_opens_only_the_chosen_one_of_silent_cards(listing, monkeypatch, capsys):
    doctor = importlib.import_module("localm.cli.doctor")
    torch = sys.modules["torch"]
    torch.__version__ = "2.9"
    torch.cuda.get_device_properties.side_effect = lambda i: SimpleNamespace(
        name=f"RTX {i}", total_memory=16 * GB, is_integrated=0, pci_bus_id=0x41 + i, uuid=IDS[(i + 2) % 3])
    assert doctor._check_vram_torch() is True
    said = [" ".join(row.split()) for row in capsys.readouterr().out.splitlines() if "RTX" in row]
    assert [("RTX %d" % i in row, "16.0 GB total" in row) for i, row in enumerate(said)] == [(True, True)] * 3
    assert set(listing) == {2}


def test_a_card_without_a_figure_is_not_taken_for_a_full_one(driver, registry, monkeypatch):
    driver(fails=("nvmlInit_v2",))
    monkeypatch.setattr(_sizing.VramSizingMixin, "_driver_split_reading", classmethod(lambda cls, names: None))
    monkeypatch.setattr(_loader, "gpu_devices_isolated", lambda: _loader.native_device_inventory({}))
    assert _sizing.VramSizingMixin._split_card_reading(["CUDA0", "CUDA2"]) is None


def test_cards_llama_cpp_divides_itself_are_asked_there(driver, registry, monkeypatch):
    driver()
    monkeypatch.setenv("GGML_CUDA_DEVICES", "3")
    assert [x["free"] // GB for x in _loader.native_device_inventory()] == [1, 1, 1]


def test_the_list_of_the_llama_cpp_cards_opens_none(driver, registry):
    driver()
    assert [(x["index"], x["name"], x["free"] // GB, x["device_id"]) for x in _loader.native_device_inventory()] == [
        (0, "CUDA0", 9, "0000:43:00.0"), (1, "CUDA1", 3, "0000:41:00.0"), (2, "CUDA2", 15, "0000:42:00.0")]
    assert registry == []


def test_the_only_card_of_the_llama_cpp_list_is_opened_as_before(driver, registry, monkeypatch):
    driver(fails=("cuInit",))
    count = _loader._ggml_sym([], "ggml_backend_dev_count")
    count.f = lambda: 1
    assert [x["device_id"] for x in _loader.native_device_inventory()] == ["0000:99:00.0"] and set(registry) == {1}


@pytest.mark.parametrize("chosen, named", [
    (None, None),
    ([{"slot": 2, "index": 1, "units": 5, "ratio": 3}, {"slot": 0, "index": 0, "units": 9, "ratio": 1}],
     [{"slot": 2, "device_id": None, "units": 3}, {"slot": 0, "device_id": None, "units": 1}]),
    ([{"slot": 2, "device_id": "0000:42:00.0", "index": 1, "units": 5}],
                   [{"slot": 2, "device_id": "0000:42:00.0", "units": 1}]),
])
def test_the_measuring_process_is_told_the_chosen_cards(monkeypatch, tmp_path, chosen, named):
    model = tmp_path / "m.gguf"
    model.write_bytes(b"x")
    monkeypatch.setattr(discover, "chosen_cards", lambda **k: chosen)
    backend = GgufBackend(str(model), n_ctx=512, n_gpu_layers=99)
    monkeypatch.setattr(backend, "_use_repaired_copy", lambda: None)
    assert backend._measure_params(99, 0, 512).get("gpu_devices") == named
