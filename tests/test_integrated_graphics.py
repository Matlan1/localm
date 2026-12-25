# SPDX-License-Identifier: AGPL-3.0-or-later
"""Graphics inside the processor count as a GPU: in the load test setup and an update
run, and in ``localm doctor``. Not on a machine with a separate card, which is named
instead."""

import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

import localm.setup_llama as sl
from localm import hwdetect
from localm.cli import doctor as _doctor_command  # noqa: F401 - imports the module below

doctor = sys.modules["localm.cli.doctor"]

LAPTOP = hwdetect.Detection(vendors=["intel"], gpu_labels=["Intel(R) Iris(R) Xe Graphics"])
HYBRID = hwdetect.Detection(vendors=["nvidia", "intel"],
                            gpu_labels=["NVIDIA GeForce RTX 4070 Laptop GPU",
                                        "Intel(R) Iris(R) Xe Graphics"])


@pytest.mark.parametrize("det,cards", [
    (LAPTOP, []),
    (HYBRID, ["NVIDIA GeForce RTX 4070 Laptop GPU"]),
    (hwdetect.Detection(vendors=["amd"], gpu_labels=["AMD Radeon 780M Graphics"]), []),
    (hwdetect.Detection(vendors=["amd"], gpu_labels=["AMD Radeon RX 9070 XT"]),
     ["AMD Radeon RX 9070 XT"]),
    (hwdetect.Detection(vendors=["amd"], gpu_labels=["AMD Custom GPU 0405"],
                        gpu_archs=["gfx1033"]), []),
    (hwdetect.Detection(vendors=["amd"], gpu_labels=["AMD Custom GPU 0405"]), []),
    (hwdetect.Detection(vendors=["amd"], gpu_labels=["AMD Some New Chip"],
                        gpu_archs=["gfx1103"]), []),
    (hwdetect.Detection(vendors=["amd"], gpu_labels=["AMD Radeon HD 8570D"]), []),
    (hwdetect.Detection(vendors=["amd"], gpu_labels=["AMD Radeon HD 7870"]),
     ["AMD Radeon HD 7870"]),
    (hwdetect.Detection(vendors=["amd"], gpu_archs=["gfx1103"],
                        gpu_labels=["AMD Radeon 780M Graphics", "AMD Radeon RX 9070 XT"]),
     ["AMD Radeon RX 9070 XT"]),
    (hwdetect.Detection(vendors=["amd"], gpu_archs=["gfx1103"],
                        gpu_labels=["AMD Radeon 780M Graphics", "AMD Radeon RX 580 Series"]),
     ["AMD Radeon RX 580 Series"]),
    (hwdetect.Detection(vendors=["amd"], gpu_archs=["gfx1201"]), ["AMD"]),
    (hwdetect.Detection(vendors=["nvidia", "intel"],
                        gpu_labels=["Intel(R) UHD Graphics 770"]), []),
    (hwdetect.Detection(), []),
])
def test_separate_cards(det, cards):
    assert hwdetect.separate_cards(det) == cards


DRIVER = textwrap.dedent("""\
    import sys
    from localm.inference.backends.llamacpp import _loader
    registered = {devices!r}
    _loader.load_lib = lambda: None
    _loader.compute_devices = lambda: [(name, kind) for name, kind, _ in registered]
    _loader.has_gpu_device = lambda: _loader.classify_gpu_devices(
        [(kind, backend) for _, kind, backend in registered])
    exec(compile(sys.argv[1], "<probe>", "exec"))
""")
CPU = ("CPU", 0, "CPU")


@pytest.mark.parametrize("devices,code", [
    ([("Vulkan0", 2, "Vulkan"), CPU], "_PROBE_ONLY_INTEGRATED"),
    ([("Vulkan0", 1, "Vulkan"), ("Vulkan1", 2, "Vulkan"), CPU], None),
    ([("BLAS", 2, "BLAS"), CPU], "_PROBE_NO_GPU_DEVICE"),
    ([("X", 2, None), CPU], "_PROBE_NO_GPU_DEVICE"),
    ([CPU], "_PROBE_NO_GPU_DEVICE"),
])
def test_the_load_test_tells_integrated_graphics_from_an_accelerator(devices, code):
    proc = subprocess.run(
        [sys.executable, "-c", DRIVER.format(devices=devices), sl._GPU_LOAD_PROBE_CODE],
        capture_output=True, text=True, timeout=120,
        env={**os.environ, "PYTHONPATH": str(Path(sl.__file__).resolve().parents[2])})
    assert proc.returncode == (getattr(sl, code) if code else 0), proc.stderr


@pytest.mark.parametrize("det,ok", [(LAPTOP, True), (HYBRID, False)])
def test_integrated_graphics_pass_only_without_a_separate_card(monkeypatch, det, ok):
    monkeypatch.setattr(sl.subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(
        a, sl._PROBE_ONLY_INTEGRATED, stdout="Vulkan0, CPU", stderr=""))
    monkeypatch.setattr(hwdetect, "detect", lambda *a, **k: det)
    passed, detail = sl._native_gpu_loads_ok()
    assert passed is ok
    if not ok:
        assert "registered no GPU device (registered: Vulkan0, CPU)" in detail
        assert "NVIDIA GeForce RTX 4070 Laptop GPU" in detail


def test_setup_names_the_separate_card_that_is_missing(monkeypatch, capsys):
    from localm.setup_llama import load_probe, provision
    detail = f"registered no GPU device; {load_probe._ONLY_INTEGRATED}AMD Radeon RX 9070 XT"
    monkeypatch.setattr(sl, "_native_gpu_loads_ok", lambda: (False, detail))
    provision._note_vulkan_without_gpu()
    out = " ".join(capsys.readouterr().out.split())
    assert "does not find AMD Radeon RX 9070 XT" in out and "run on the CPU" not in out


def _verdict(monkeypatch, capsys, devices, has_gpu, det):
    monkeypatch.setattr(doctor, "_provisioned_backend_name", lambda f: "vulkan")
    monkeypatch.setattr(doctor, "_probe_gpu_devices", lambda: {
        "loaded": True, "devices": devices, "has_gpu": has_gpu, "error": "",
        "inside": [name for name, kind in devices if kind == 2] if has_gpu else []})
    monkeypatch.setattr(hwdetect, "detect", lambda *a, **k: det)
    used = doctor._check_gpu_verdict(lambda: None, True, False)
    return used, " ".join(capsys.readouterr().out.split())


def test_doctor_names_integrated_graphics_as_used(monkeypatch, capsys):
    used, out = _verdict(monkeypatch, capsys, [["Vulkan0", 2], ["CPU", 0]], True, LAPTOP)
    assert used is True
    assert "GPU: Vulkan0 (vulkan) - used for inference" in out
    assert "Graphics inside the processor" in out and "CPU mode only" not in out


def test_doctor_names_the_separate_card_that_is_missing(monkeypatch, capsys):
    _used, out = _verdict(monkeypatch, capsys, [["Vulkan0", 2], ["CPU", 0]], True, HYBRID)
    assert "only the graphics inside the processor" in out
    assert "does not find NVIDIA GeForce RTX 4070 Laptop GPU" in out


@pytest.mark.parametrize("has_gpu", [False, None])
def test_doctor_says_cpu_only_without_a_gpu(monkeypatch, capsys, has_gpu):
    used, out = _verdict(monkeypatch, capsys, [["BLAS", 2], ["CPU", 0]], has_gpu, LAPTOP)
    assert used is False and "CPU mode only" in out


def test_an_accelerator_is_not_named_as_graphics(monkeypatch):
    """The device list of a runtime with graphics inside the processor and a BLAS library."""
    from localm.inference.backends.llamacpp import _loader
    monkeypatch.setattr(_loader, "_compute_device_entries", lambda: [
        ("Vulkan0", 2, 11), ("BLAS", 3, 12), ("CPU", 0, 13)])
    monkeypatch.setattr(_loader, "_device_backends", lambda: [
        (11, 2, "Vulkan"), (12, 3, "BLAS"), (13, 0, "CPU")])
    assert _loader.integrated_gpu_names() == ["Vulkan0"] and _loader.has_gpu_device() is True
    monkeypatch.setattr(_loader, "_device_backends", lambda: None)
    assert _loader.integrated_gpu_names() == [] and _loader.has_gpu_device() is None
