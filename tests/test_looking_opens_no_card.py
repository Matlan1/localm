# SPDX-License-Identifier: AGPL-3.0-or-later
"""LocaLM reads what the NVIDIA cards have free without opening one of them."""

import uuid
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from localm import _torch_gpu_probe, discover, nvidia_look
from localm.inference.backends.gguf import GgufBackend
from localm.inference.backends.llamacpp import _loader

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


@pytest.mark.parametrize("state", [{"fails": ("cuInit",)}, {"fails": ("nvmlInit_v2",)},
                                   {"fails": ("nvmlDeviceGetHandleByUUID",)}, {"mig": True}])
def test_a_driver_that_does_not_answer_for_each_card_gives_nothing(driver, state):
    driver(**state)
    assert nvidia_look.cards() is None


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
def test_pytorch_opens_a_card_only_where_the_driver_does_not_answer(driver, monkeypatch, read):
    d = driver()
    torch = _torch()
    monkeypatch.setitem(__import__("sys").modules, "torch", torch)
    assert [(g["index"], g["free"] // GB, g["pci_bus_id"], g["integrated"]) for g in read()] == [
        (0, 9, 0x43, False), (1, 3, 0x41, False), (2, 15, 0x42, False)]
    torch.cuda.mem_get_info.assert_not_called()
    d.fails = ("nvmlDeviceGetMemoryInfo",)
    assert [g["free"] // GB for g in read()] == [1, 1, 1]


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


def test_cards_llama_cpp_divides_itself_are_asked_there(driver, registry, monkeypatch):
    driver()
    monkeypatch.setenv("GGML_CUDA_DEVICES", "3")
    assert [x["free"] // GB for x in _loader.native_device_inventory()] == [1, 1, 1]


def test_the_list_of_the_llama_cpp_cards_opens_none(driver, registry):
    d = driver()
    assert [(x["index"], x["name"], x["free"] // GB, x["device_id"]) for x in _loader.native_device_inventory()] == [
        (0, "CUDA0", 9, "0000:43:00.0"), (1, "CUDA1", 3, "0000:41:00.0"), (2, "CUDA2", 15, "0000:42:00.0")]
    assert registry == []
    d.fails = ("cuInit",)
    assert [x["device_id"] for x in _loader.native_device_inventory()] == ["0000:99:00.0"] * 3
    assert set(registry) == {1, 2, 3}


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
