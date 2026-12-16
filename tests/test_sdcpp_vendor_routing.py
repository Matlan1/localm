# SPDX-License-Identifier: AGPL-3.0-or-later
"""Every GPU vendor on every platform maps to a pinned stable-diffusion.cpp
archive: the vendor's own build where upstream publishes one for the card, else
the Vulkan build with a sentence saying why. The archive table carries a sha256
for every file and the kernel tables are read from the pinned release."""

from __future__ import annotations

import itertools
import re
from pathlib import Path

import pytest

from localm import hwdetect
from localm.hwdetect import Detection
from localm.media.sdcpp import pins, runtime

PLATFORMS = ("windows", "linux", "macos-arm64")
VENDOR_BUILD = {"nvidia": "cuda", "amd": "rocm", "intel": "sycl"}


def _route(monkeypatch, plat, vendors, *, caps=(), archs=(), hipblas=True):
    monkeypatch.setattr(runtime, "platform_key", lambda: plat)
    monkeypatch.setattr(runtime, "rocm_library_dirs", lambda: [Path("x")] if hipblas else [])
    monkeypatch.setattr(hwdetect, "_cuda_compute_capabilities", lambda: list(caps))
    det = Detection(vendors=list(vendors), gpu_archs=list(archs), gpu_names=" ".join(vendors))
    return runtime.route(det)


def test_every_archive_has_a_sha256_and_a_unique_name():
    entries = list(pins.ASSETS.values())
    for extra in pins.EXTRA_ASSETS.values():
        entries += extra
    assert entries
    for name, sha in entries:
        assert re.fullmatch(r"[0-9a-f]{64}", sha), name
    names = [name for name, _sha in entries]
    assert len(names) == len(set(names))
    for key in pins.EXTRA_ASSETS:
        assert key in pins.ASSETS


def test_the_kernel_tables_were_read_from_the_pinned_release():
    assert pins.KERNELS_VERIFIED_TAG == pins.TAG


#: Chips localm knows that no stable-diffusion.cpp ROCm archive has kernels for.
NO_SDCPP_ROCM = ("gfx1170", "gfx1171")


@pytest.mark.parametrize("plat", ["windows", "linux"])
@pytest.mark.parametrize("arch", NO_SDCPP_ROCM)
def test_a_chip_without_sdcpp_rocm_kernels_takes_vulkan(monkeypatch, plat, arch):
    assert arch not in pins.ROCM_ARCHS.get(plat, ())
    out = _route(monkeypatch, plat, ["amd"], archs=[arch])
    assert out.backend == "vulkan" and out.note


def test_the_rocm_archives_cover_every_amd_family_localm_knows():
    windows_only_missing = {"gfx90a", "gfx908"}
    for fam in hwdetect.AMD_ROCM_FAMILIES.values():
        for arch in (a for a in fam.archs if a not in NO_SDCPP_ROCM):
            assert arch in pins.ROCM_ARCHS["linux"], arch
            if arch not in windows_only_missing:
                assert arch in pins.ROCM_ARCHS["windows"], arch


def test_every_missing_vendor_build_is_a_declared_upstream_gap():
    for plat in ("windows", "linux"):
        for vendor, backend in VENDOR_BUILD.items():
            if (plat, backend) not in pins.ASSETS:
                assert (plat, vendor) in pins.UPSTREAM_GAPS, (plat, vendor)
    for (plat, vendor), why in pins.UPSTREAM_GAPS.items():
        assert (plat, VENDOR_BUILD[vendor]) not in pins.ASSETS
        assert why


@pytest.mark.parametrize("plat,vendors", [
    (plat, combo)
    for plat in PLATFORMS
    for n in (0, 1, 2, 3)
    for combo in itertools.combinations(("nvidia", "amd", "intel"), n)])
def test_every_vendor_on_every_platform_maps_to_a_pinned_archive(monkeypatch, plat, vendors):
    out = _route(monkeypatch, plat, vendors)
    assert (plat, out.backend) in pins.ASSETS
    native = [VENDOR_BUILD[v] for v in vendors if (plat, VENDOR_BUILD[v]) in pins.ASSETS]
    if plat == "macos-arm64":
        assert out.backend == "metal" and not out.note
    elif not vendors:
        assert out.backend == "cpu"
    elif native:
        assert out.backend == native[0] and not out.note
    else:
        assert out.backend == "vulkan"
        assert out.note, "falling back to Vulkan must be said"


def test_linux_nvidia_runs_on_vulkan_and_says_cuda_is_windows_only(monkeypatch):
    out = _route(monkeypatch, "linux", ["nvidia"], caps=[(12, 0)])
    assert out.backend == "vulkan"
    assert "CUDA build for Windows only" in out.note and "NVIDIA" in out.note


def test_windows_intel_runs_on_vulkan_and_says_there_is_no_sycl_build(monkeypatch):
    out = _route(monkeypatch, "windows", ["intel"])
    assert out.backend == "vulkan" and "no SYCL" in out.note and "Intel" in out.note


@pytest.mark.parametrize("cap,backend", [
    ((12, 0), "cuda"), ((12, 1), "cuda"), ((10, 0), "cuda"), ((8, 9), "cuda"),
    ((6, 1), "cuda"), ((6, 0), "vulkan"), ((5, 2), "vulkan"), ((3, 5), "vulkan")])
def test_the_nvidia_build_is_chosen_by_compute_capability(monkeypatch, cap, backend):
    out = _route(monkeypatch, "windows", ["nvidia"], caps=[cap])
    assert out.backend == backend
    assert bool(out.note) == (backend == "vulkan")
    if out.note:
        assert f"{cap[0]}.{cap[1]}" in out.note


def test_the_newest_nvidia_card_decides(monkeypatch):
    assert _route(monkeypatch, "windows", ["nvidia"], caps=[(5, 2), (12, 0)]).backend == "cuda"


def test_the_cuda_archive_is_not_chosen_for_a_card_it_has_no_code_for(monkeypatch):
    assert pins.CUDA_MIN_CAPABILITY == (6, 1)
    assert _route(monkeypatch, "windows", ["nvidia"], caps=[(6, 0)]).backend == "vulkan"


@pytest.mark.parametrize("plat,arch,backend", [
    ("windows", "gfx1201", "rocm"), ("windows", "gfx1030", "rocm"),
    ("windows", "gfx1151", "rocm"), ("windows", "gfx1010", "rocm"),
    ("windows", "gfx803", "vulkan"), ("windows", "gfx900", "vulkan"),
    ("linux", "gfx900", "rocm"), ("linux", "gfx90a", "rocm"),
    ("linux", "gfx1201", "rocm"), ("linux", "gfx803", "vulkan")])
def test_the_amd_build_is_chosen_by_the_chips_kernels(monkeypatch, plat, arch, backend):
    out = _route(monkeypatch, plat, ["amd"], archs=[arch])
    assert out.backend == backend
    assert bool(out.note) == (backend == "vulkan")
    if out.note:
        assert arch in out.note


def test_a_discrete_amd_chip_decides_over_an_integrated_one(monkeypatch):
    out = _route(monkeypatch, "windows", ["amd"], archs=["gfx1036", "gfx1201"])
    assert out.backend == "rocm"
    out = _route(monkeypatch, "windows", ["amd"], archs=["gfx1036", "gfx803"])
    assert out.backend == "vulkan"


def test_an_amd_gpu_without_hipblas_runs_on_vulkan_and_says_so(monkeypatch):
    out = _route(monkeypatch, "windows", ["amd"], archs=["gfx1201"], hipblas=False)
    assert out.backend == "vulkan" and "hipBLAS" in out.note


def test_an_amd_chip_that_cannot_be_read_still_tries_the_rocm_build(monkeypatch):
    assert _route(monkeypatch, "windows", ["amd"]).backend == "rocm"


def test_a_second_vendor_with_a_build_beats_a_vendor_without_one(monkeypatch):
    out = _route(monkeypatch, "linux", ["nvidia", "amd"], archs=["gfx1201"])
    assert out.backend == "rocm" and not out.note


def test_an_unanswered_gpu_probe_is_vulkan_with_a_note(monkeypatch):
    monkeypatch.setattr(runtime, "platform_key", lambda: "windows")
    det = Detection(vendors=[], probe_ok=False, probe_error="no wmic")
    out = runtime.route(det)
    assert out.backend == "vulkan" and "could not be read" in out.note


def test_auto_provisioning_says_why_it_is_not_the_vendor_build(monkeypatch):
    monkeypatch.setattr(runtime, "platform_key", lambda: "linux")
    monkeypatch.setattr(runtime, "_detected", lambda: Detection(vendors=["nvidia"]))
    monkeypatch.setattr(hwdetect, "_cuda_compute_capabilities", lambda: [(12, 0)])
    monkeypatch.setattr(runtime, "installed", lambda backend: None)
    monkeypatch.setattr(runtime, "load_test_failed", lambda backend: None)
    installed = []

    def fake_install(backend, **kwargs):
        installed.append(backend)
        return runtime.Runtime(backend=backend, path=Path("x"))

    monkeypatch.setattr(runtime, "install", fake_install)
    said = []
    rt = runtime.provision("auto", force=True, on_progress=said.append)
    assert rt.backend == "vulkan" and installed == ["vulkan"]
    assert any("CUDA build for Windows only" in m for m in said)


def test_asking_for_a_missing_vendor_build_names_the_gap_and_the_vulkan_build(monkeypatch):
    monkeypatch.setattr(runtime, "platform_key", lambda: "linux")
    with pytest.raises(runtime.ProvisionError) as e:
        runtime.install("cuda")
    assert "no 'cuda' build" in str(e.value)
    assert "Windows only" in str(e.value) and "--backend vulkan" in str(e.value)
