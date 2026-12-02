# SPDX-License-Identifier: AGPL-3.0-or-later
"""HF backend on the Apple GPU: with no explicit device the load picks MPS when
PyTorch can use it (after CUDA and XPU), in bfloat16 where MPS runs it (macOS 14
and newer) and float16 otherwise, with PyTorch's CPU fallback for missing MPS
operations switched on. An automatic pick that lands on the CPU of an Apple
Silicon Mac says why. An explicit device keeps its index (``cuda:1`` pins GPU 1,
not the CPU). torch is injected, so this runs without Apple hardware."""

import logging
import os

import pytest

from localm import hwdetect
from localm.inference.backends import _hf_worker
from localm.inference.backends._hf_worker import (
    _auto_device, _device_choice, _load_dtype, _on_demand_experts_device, _placement,
    _resolve_device)


class _Avail:
    def __init__(self, available):
        self._available = available

    def is_available(self):
        return self._available


class _MpsWithoutMacosCheck:
    def __init__(self, built=True, available=True):
        self._built, self._available = built, available

    def is_built(self):
        return self._built

    def is_available(self):
        return self._available


class _Mps(_MpsWithoutMacosCheck):
    def __init__(self, built=True, available=True, macos14: "bool | Exception" = True):
        super().__init__(built, available)
        self._macos14 = macos14

    def is_macos_or_newer(self, major, minor):
        if isinstance(self._macos14, Exception):
            raise self._macos14
        return self._macos14 if (major, minor) == (14, 0) else True


class _Backends:
    def __init__(self, mps):
        if mps is not None:
            self.mps = mps


class _FakeTorch:
    bfloat16, float16, float32 = "bf16", "fp16", "fp32"

    def __init__(self, cuda=False, xpu=None, mps=None):
        self.cuda: object = _Avail(cuda)
        if xpu is not None:
            self.xpu = _Avail(xpu)
        self.backends = _Backends(mps)


@pytest.mark.parametrize("torch,override,expected", [
    pytest.param(_FakeTorch(mps=_Mps()), None, "mps", id="apple_gpu_used"),
    pytest.param(_FakeTorch(mps=_Mps()), "auto", "mps", id="auto_is_no_override"),
    pytest.param(_FakeTorch(mps=_Mps(available=False)), None, "cpu", id="mps_not_available"),
    pytest.param(_FakeTorch(mps=_Mps(built=False)), None, "cpu", id="torch_without_mps"),
    pytest.param(_FakeTorch(), None, "cpu", id="torch_without_backends_mps"),
    pytest.param(_FakeTorch(cuda=True, mps=_Mps()), None, "cuda", id="cuda_before_mps"),
    pytest.param(_FakeTorch(xpu=True, mps=_Mps()), None, "xpu", id="xpu_before_mps"),
    pytest.param(_FakeTorch(mps=_Mps()), "cpu", "cpu", id="explicit_cpu_wins"),
    pytest.param(_FakeTorch(), "mps", "mps", id="explicit_mps"),
    pytest.param(_FakeTorch(), "Metal", "mps", id="metal_spells_mps"),
    pytest.param(_FakeTorch(), "cuda:1", "cuda", id="indexed_cuda_is_cuda"),
])
def test_auto_device(torch, override, expected):
    assert _auto_device(torch, override) == expected


@pytest.mark.parametrize("text,expected", [
    (None, (None, None)), ("", (None, None)), (" AUTO ", (None, None)),
    ("cuda", ("cuda", None)), ("cuda:1", ("cuda", 1)), ("xpu:0", ("xpu", 0)),
    ("mps", ("mps", None)), ("metal", ("mps", None)), ("cpu", ("cpu", None)),
])
def test_device_choice(text, expected):
    assert _device_choice(text) == expected


@pytest.mark.parametrize("text", ["gpu", "cuda:", "cuda:x", "mps:0", "cpu:1", "rocm"])
def test_an_unknown_device_is_refused_by_name(text):
    with pytest.raises(RuntimeError, match="unknown device"):
        _device_choice(text)


@pytest.mark.parametrize("mps,expected", [
    pytest.param(_Mps(macos14=True), "bf16", id="macos14_bfloat16"),
    pytest.param(_Mps(macos14=False), "fp16", id="older_macos_float16"),
    pytest.param(_Mps(macos14=RuntimeError("no")), "fp16", id="check_failed_float16"),
])
def test_mps_dtype(mps, expected):
    assert _load_dtype(_FakeTorch(mps=mps), "mps") == expected


def test_mps_dtype_on_a_torch_that_cannot_report_macos():
    assert _load_dtype(_FakeTorch(mps=_MpsWithoutMacosCheck()), "mps") == "fp16"


@pytest.mark.parametrize("device,expected", [("cuda", "bf16"), ("xpu", "bf16"), ("cpu", "fp32")])
def test_other_devices_keep_their_dtype(device, expected):
    assert _load_dtype(_FakeTorch(), device) == expected


def test_an_mps_load_turns_on_the_cpu_fallback_for_missing_operations(monkeypatch):
    monkeypatch.setenv("PYTORCH_ENABLE_MPS_FALLBACK", "set by the test")
    monkeypatch.delenv("PYTORCH_ENABLE_MPS_FALLBACK")
    assert _resolve_device(_FakeTorch(mps=_Mps()), None) == ("mps", None, [])
    assert os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] == "1"


def test_an_mps_load_keeps_the_users_fallback_setting(monkeypatch):
    monkeypatch.setenv("PYTORCH_ENABLE_MPS_FALLBACK", "0")
    _resolve_device(_FakeTorch(mps=_Mps()), "mps")
    assert os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] == "0"


def test_an_explicit_mps_that_torch_cannot_use_says_why():
    with pytest.raises(RuntimeError, match="no Apple GPU"):
        _resolve_device(_FakeTorch(mps=_Mps(built=False)), "mps")


@pytest.mark.parametrize("mps,reason", [
    pytest.param(_Mps(built=False), "no Apple GPU (MPS) support", id="torch_without_mps"),
    pytest.param(_Mps(available=False), "not available on this machine", id="mps_not_available"),
])
def test_the_cpu_fallback_on_apple_silicon_says_why(monkeypatch, caplog, mps, reason):
    monkeypatch.setattr(hwdetect, "on_apple_silicon", lambda: True)
    with caplog.at_level(logging.WARNING, logger="localm"):
        device, index, notes = _resolve_device(_FakeTorch(mps=mps), None)
    assert (device, index) == ("cpu", None)
    assert len(notes) == 1 and reason in notes[0] and "runs on the CPU" in notes[0]
    assert any(reason in r.getMessage() and "runs on the CPU" in r.getMessage()
               for r in caplog.records if r.levelno == logging.WARNING)


def test_no_apple_note_off_apple_silicon_or_for_an_explicit_cpu(monkeypatch, caplog):
    unbuilt = _FakeTorch(mps=_Mps(built=False))
    monkeypatch.setattr(hwdetect, "on_apple_silicon", lambda: False)
    assert _resolve_device(unbuilt, None) == ("cpu", None, [])
    monkeypatch.setattr(hwdetect, "on_apple_silicon", lambda: True)
    with caplog.at_level(logging.WARNING, logger="localm"):
        assert _resolve_device(unbuilt, "cpu") == ("cpu", None, [])
    assert not [r for r in caplog.records if "Apple GPU" in r.getMessage()]


def test_placement_loads_straight_onto_the_apple_gpu():
    assert _placement(_FakeTorch(), "unused", "mps", None) == ({"device_map": "mps"}, False)


def test_an_explicit_cuda_index_pins_that_gpu(monkeypatch):
    monkeypatch.setattr(_hf_worker, "_cuda_device_map",
                        lambda torch: pytest.fail("an explicit index must not be replaced"))
    assert _placement(_FakeTorch(cuda=True), "unused", "cuda", 1) == ({"device_map": {"": 1}}, False)


def test_an_explicit_xpu_index_loads_on_the_cpu_first():
    assert _placement(_FakeTorch(xpu=True), "unused", "xpu", 1) == ({"device_map": "cpu"}, False)


def test_on_demand_experts_read_the_pinned_gpu(monkeypatch):
    import sys
    import types

    from localm.inference import backends
    _hf_on_demand_experts = types.ModuleType("localm.inference.backends._hf_on_demand_experts")
    monkeypatch.setitem(sys.modules, _hf_on_demand_experts.__name__, _hf_on_demand_experts)
    monkeypatch.setattr(backends, "_hf_on_demand_experts", _hf_on_demand_experts, raising=False)
    asked = []

    class _Cuda:
        @staticmethod
        def mem_get_info(idx):
            asked.append(idx)
            return (1, 2)

    torch = _FakeTorch(cuda=True)
    torch.cuda = _Cuda()
    monkeypatch.setattr(_hf_on_demand_experts, "worth_using", lambda path, free: True, raising=False)
    assert _on_demand_experts_device(torch, "unused", "cuda", {"device_map": {"": 1}}) == 1
    assert asked == [1]


@pytest.mark.parametrize("available,apple,line", [
    (True, True, "GPU: Apple GPU (mps)"),
    (False, True, "torch cannot use the Apple GPU: PyTorch reports the Apple GPU (MPS) as not available"),
    (False, False, "torch.cuda.is_available() = False"),
])
def test_doctor_reports_the_apple_gpu(monkeypatch, available, apple, line):
    import importlib
    import io
    import sys
    from unittest.mock import MagicMock

    from rich.console import Console

    from localm.inference.backends.llamacpp import _loader
    doctor_mod = importlib.import_module("localm.cli.doctor")
    monkeypatch.setattr(_loader, "native_lib_loaded", lambda: False)
    monkeypatch.setattr(hwdetect, "on_apple_silicon", lambda: apple)
    torch = MagicMock()
    torch.cuda.is_available.return_value = False
    torch.backends.mps.is_built.return_value = True
    torch.backends.mps.is_available.return_value = available
    monkeypatch.setitem(sys.modules, "torch", torch)
    out = io.StringIO()
    monkeypatch.setattr(doctor_mod, "console", Console(file=out, force_terminal=False, width=200))
    assert doctor_mod._check_vram_torch() is available
    assert line in out.getvalue()
