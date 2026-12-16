# SPDX-License-Identifier: AGPL-3.0-or-later
"""Every AMD GPU family in hwdetect.AMD_ROCM_FAMILIES is served by every feature
that installs something per family: the install recommendation, the amd-rocm
llama.cpp build, the HF PyTorch wheels on Windows and Linux, the managed
ComfyUI's PyTorch and the replication of an existing ComfyUI. A family added to
the table and missed by one of them turns a case here red."""
from __future__ import annotations

import ctypes
import re
import shlex
import sys
from pathlib import Path

import click
import pytest

from localm import hwdetect
from localm.hwdetect import Detection
from localm.media import managed_comfy_fresh as fresh
from localm.media import managed_comfy_provision as prov
from localm.setup_llama import _hip_probe
from localm.setup_llama import assets as sl_assets
from localm.setup_llama import pins

ROOT = Path(__file__).resolve().parents[1]
FAMILIES = sorted(hwdetect.AMD_ROCM_FAMILIES)


def _chip(family: str) -> Detection:
    fam = hwdetect.AMD_ROCM_FAMILIES[family]
    return Detection(vendors=["amd"], gpu_names="amd radeon(tm) graphics",
                     gpu_archs=[a for a in fam.archs if a not in fam.rocm_gaps][-1:])


@pytest.mark.parametrize("family", FAMILIES)
def test_every_amd_family_has_its_amd_rocm_build_pinned(family):
    tag = hwdetect.AMD_ROCM_FAMILIES[family].tag
    assert pins._AMD_ROCM_ASSET_TAG[family] == tag
    assert f"llama-{pins._ROCM_TAG}-windows-rocm-{tag}-x64.zip" in pins._PINNED_FALLBACK_SHA256


@pytest.mark.parametrize("family", FAMILIES)
def test_every_amd_family_is_recommended_amd_rocm_on_windows(monkeypatch, family):
    monkeypatch.setattr(hwdetect.sys, "platform", "win32")
    monkeypatch.setattr(hwdetect, "machine_arch", lambda: "x64")
    monkeypatch.setattr(hwdetect, "_rocm_toolkit_present", lambda: False)
    assert hwdetect.recommended_install_backend(_chip(family)) == "amd-rocm"


@pytest.mark.parametrize("family", FAMILIES)
def test_every_amd_family_gets_its_amd_rocm_build(monkeypatch, family):
    monkeypatch.setattr(sl_assets.sys, "platform", "win32")
    monkeypatch.setattr(sl_assets, "_require_prebuilt", lambda *a: None)
    monkeypatch.setattr(sl_assets._sl, "_release_assets", lambda tag, repo=None: [])
    monkeypatch.setattr(hwdetect, "detect", lambda: _chip(family))
    url, sha, _ = sl_assets._resolve_amd_rocm_asset()
    tag = hwdetect.AMD_ROCM_FAMILIES[family].tag
    assert url.endswith(f"-windows-rocm-{tag}-x64.zip")
    assert sha == pins._PINNED_FALLBACK_SHA256[url.rsplit("/", 1)[1]]


def test_an_unrecognised_amd_card_is_refused_the_amd_rocm_build(monkeypatch):
    monkeypatch.setattr(sl_assets.sys, "platform", "win32")
    monkeypatch.setattr(sl_assets, "_require_prebuilt", lambda *a: None)
    monkeypatch.setattr(hwdetect, "detect", lambda: Detection(
        vendors=["amd"], gpu_names="amd radeon rx 5700 xt", gpu_archs=["gfx1010"]))
    with pytest.raises(click.ClickException) as e:
        sl_assets._resolve_amd_rocm_asset()
    assert "gfx1010" in e.value.message and "--backend vulkan" in e.value.message


@pytest.mark.parametrize("plat", ["win32", "linux"])
@pytest.mark.parametrize("family", FAMILIES)
def test_every_amd_family_gets_its_pytorch(monkeypatch, family, plat):
    monkeypatch.setattr(hwdetect.sys, "platform", plat)
    fam = hwdetect.AMD_ROCM_FAMILIES[family]
    folder = fam.win_torch if plat == "win32" else fam.linux_torch
    args = hwdetect.torch_pip_args("amd-rocm", _chip(family))
    if plat == "win32" and family == "gfx103x":
        assert args == "-e .[gpu]"
    elif folder:
        words = shlex.split(args)
        assert words[words.index("--index-url") + 1] == f"https://repo.amd.com/rocm/whl/{folder}/"
        assert f"rocm-sdk-libraries-{folder.lower()}==7.13.0" in words
        for package in hwdetect.AMD_FAMILY_BUILT:
            assert f"--reinstall-package={package}" in words
    elif plat == "linux":
        assert args == "torch torchvision --torch-backend=rocm7.2"
    else:
        assert args == ""


@pytest.mark.parametrize("plat", ["win32", "linux"])
@pytest.mark.parametrize("family", FAMILIES)
def test_every_amd_family_gets_its_comfyui_pytorch(monkeypatch, family, plat):
    monkeypatch.setattr(sys, "platform", plat)
    spec = fresh.comfy_torch_spec(_chip(family))
    index = hwdetect.amd_rocm_index(family, plat)
    if index:
        assert spec.variant == "rocm" and spec.index_url == index
        assert hwdetect.amd_rocm_win_sdk_packages(family)[2] in spec.packages
        freeze = [f"{p}" for p in spec.packages]
        assert prov.torch_index_url_from_freeze(freeze) == index
    elif plat == "linux":
        assert spec.index_url == hwdetect.pytorch_index_url("rocm-linux")
    else:
        assert spec.variant == "cpu" and spec.note


#: The modules that choose something per AMD GPU family.
FAMILY_CONSUMERS = ("localm/media/managed_comfy_fresh.py", "localm/media/managed_comfy_provision.py",
                    "localm/setup_llama/assets.py", "localm/setup_llama/pins.py", "localm/setup_spec.py",
                    "localm/media/sdcpp/runtime.py", "localm/inference/backends/llamacpp/_gpu_targets.py",
                    "localm/updater_components.py", "installer/gui.py", "scripts/bump_amd_wheels_pin.py")


def test_no_family_consumer_lists_amd_families_itself():
    family_list = re.compile(r"""["']gfx[0-9a-f]{2,3}[0-9a-fx]["']\s*,\s*["']gfx[0-9a-f]{2,3}[0-9a-fx]["']""",
                             re.IGNORECASE)
    found = []
    for rel in FAMILY_CONSUMERS:
        path = ROOT / rel
        for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if family_list.search(line):
                found.append(f"{path.relative_to(ROOT)}:{n}: {line.strip()}")
    assert not found, "read hwdetect.AMD_ROCM_FAMILIES instead:\n" + "\n".join(found)


@pytest.mark.parametrize("value, arch", [(120001, "gfx1201"), (110003, "gfx1103"),
                                         (100300, "gfx1030"), (90010, "gfx90a"),
                                         (90008, "gfx908"), (110501, "gfx1151"), (0, "")])
def test_a_linux_gfx_target_version_names_its_chip(value, arch):
    assert hwdetect._arch_from_kfd_version(value) == arch


def test_the_linux_chips_are_read_from_the_kernel_topology(tmp_path):
    for node, version in (("0", 0), ("1", 120001), ("2", 110003), ("10", 120001)):
        (tmp_path / node).mkdir()
        (tmp_path / node / "properties").write_text(
            f"cpu_cores_count 8\ngfx_target_version {version}\nvendor_id 4098\n", encoding="ascii")
    assert hwdetect._linux_amd_archs(str(tmp_path)) == ["gfx1201", "gfx1103"]
    assert hwdetect._linux_amd_archs(str(tmp_path / "absent")) == []


def test_the_chip_wins_over_the_name_and_the_name_is_the_fallback():
    det = Detection(vendors=["amd"], gpu_names="amd radeon rx 6900 xt", gpu_archs=["gfx1201"])
    assert hwdetect.amd_family(det) == "gfx120x"
    det = Detection(vendors=["amd"], gpu_names="amd radeon rx 6900 xt", gpu_archs=["gfx1010"])
    assert hwdetect.amd_family(det) == "gfx103x"
    det = Detection(vendors=["amd"], gpu_names="amd radeon(tm) graphics", gpu_archs=[])
    assert hwdetect.amd_family(det) == ""
    assert hwdetect.amd_family(Detection(vendors=["nvidia"], gpu_archs=["gfx1201"])) == ""


@pytest.mark.parametrize("names, archs, family", [
    ("amd radeon(tm) 780m graphics\namd radeon rx 6900 xt", ["gfx1103", "gfx1030"], "gfx103x"),
    ("amd radeon(tm) graphics\namd radeon rx 9070 xt", ["gfx1036", "gfx1201"], "gfx120x"),
    ("amd radeon(tm) 8060s graphics", ["gfx1151"], "gfx1151"),
])
def test_a_discrete_gpu_wins_over_an_integrated_one(names, archs, family):
    assert hwdetect.amd_family(Detection(vendors=["amd"], gpu_names=names, gpu_archs=archs)) == family
    assert hwdetect.amd_family(Detection(vendors=["amd"], gpu_names=names)) == family


@pytest.mark.parametrize("name, family", [("amd radeon 680m", "gfx103x"), ("amd radeon 660m", "gfx103x"),
                                          ("amd radeon(tm) 780m graphics", "gfx110x"),
                                          ("amd radeon 860m", "gfx1152")])
def test_integrated_gpus_are_named_when_alone(name, family):
    assert hwdetect.amd_gfx_family(name) == family


class _FakeHip:
    def __init__(self, archs, integrated=None):
        self.archs = archs
        self.integrated = integrated
        self.attrs = []

    def __getattr__(self, name):
        if name == "hipDeviceGetAttribute" and self.integrated is not None:
            return self._get_attribute
        raise AttributeError(name)

    def _get_attribute(self, value, attr, i):
        self.attrs.append(attr.value)
        flag = self.integrated[i.value]
        if flag is None:
            return 1
        ctypes.cast(value, ctypes.POINTER(ctypes.c_int))[0] = flag
        return 0

    def hipGetDeviceCount(self, count):
        ctypes.cast(count, ctypes.POINTER(ctypes.c_int))[0] = len(self.archs)
        return 0

    def hipGetDevicePropertiesR0600(self, props, i):
        name = b"AMD Radeon test".ljust(_hip_probe._NAME_BYTES, b"\0")
        data = name + b"\0" * 32 + self.archs[i.value] + b":sramecc-\0"
        ctypes.memmove(props, data, len(data))
        return 0


def test_the_driver_probe_prints_every_chip_device_0_first(monkeypatch, capsys):
    loaded = []

    def cdll(name):
        loaded.append(name)
        if name != "amdhip64_6.dll":
            raise OSError(f"{name} not found")
        return _FakeHip([b"gfx1201", b"gfx1036"])

    monkeypatch.setattr(_hip_probe.ctypes, "CDLL", cdll)
    assert _hip_probe.main(["_hip_probe.py", "--driver"]) == 0
    assert capsys.readouterr().out.splitlines() == ["gfx1201 ?", "gfx1036 ?"]
    assert loaded == ["amdhip64_7.dll", "amdhip64_6.dll"]


def test_the_probe_prints_whether_each_gpu_is_integrated(monkeypatch, capsys):
    hip = _FakeHip([b"gfx1201", b"gfx1157", b"gfx1036"], integrated=[0, 1, None])
    monkeypatch.setattr(_hip_probe.ctypes, "CDLL", lambda name: hip)
    assert _hip_probe.main(["_hip_probe.py", "--driver"]) == 0
    assert capsys.readouterr().out.splitlines() == ["gfx1201 0", "gfx1157 1", "gfx1036 ?"]
    assert hip.attrs == [_hip_probe._ATTR_INTEGRATED] * 3


def test_the_windows_chip_list_reads_the_architecture_of_each_probe_line(monkeypatch):
    class _Done:
        returncode = 0
        stdout = "gfx1201 0\ngfx1036 1\ngfx1201 0\ngfx1103\n"
        stderr = ""
    monkeypatch.setattr(hwdetect.subprocess, "run", lambda *a, **k: _Done())
    assert hwdetect._windows_amd_archs() == ["gfx1201", "gfx1036", "gfx1103"]


def test_the_driver_probe_without_a_driver_runtime_says_so(monkeypatch, capsys):
    def cdll(name):
        raise OSError(f"{name} not found")

    monkeypatch.setattr(_hip_probe.ctypes, "CDLL", cdll)
    assert _hip_probe.main(["_hip_probe.py", "--driver"]) == 2
    assert "no HIP runtime of the display driver loaded" in capsys.readouterr().err


#: The chips each pinned Windows amd-rocm archive has ggml-hip kernels for.
_ARCHIVE_TARGETS = {"gfx103X": {"gfx1030", "gfx1031", "gfx1032", "gfx1034"},
                    "gfx117X": {"gfx1170", "gfx1171"}}


@pytest.mark.parametrize("arch, build", [
    ("gfx1030", "gfx103X"), ("gfx1031", "gfx103X"), ("gfx1032", "gfx103X"),
    ("gfx1034", "gfx103X"), ("gfx1033", None), ("gfx1035", None), ("gfx1036", None),
    ("gfx1170", "gfx117X"), ("gfx1171", "gfx117X"), ("gfx1172", None)])
def test_a_chip_takes_only_an_amd_rocm_build_that_contains_it(monkeypatch, arch, build):
    monkeypatch.setattr(hwdetect.sys, "platform", "win32")
    monkeypatch.setattr(hwdetect, "machine_arch", lambda: "x64")
    monkeypatch.setattr(hwdetect, "_rocm_toolkit_present", lambda: False)
    det = Detection(vendors=["amd"], gpu_names="amd radeon(tm) graphics", gpu_archs=[arch])
    family = hwdetect.amd_rocm_family(det)
    assert (hwdetect.AMD_ROCM_FAMILIES[family].tag if family else None) == build
    pick = hwdetect.recommended_install_backend(det)
    assert (pick == "amd-rocm") is bool(build), pick
    if build:
        assert arch in _ARCHIVE_TARGETS[build]


@pytest.mark.parametrize("names, archs, served", [
    ("amd radeon 680m", [], False), ("amd radeon 660m", [], False), ("amd radeon 610m", [], False),
    ("amd radeon rx 6800", [], True),
    ("amd radeon 680m\namd radeon rx 6800", [], True),
    ("amd radeon 680m\namd radeon rx 6800", ["gfx1035", "gfx1030"], True),
    ("amd radeon 680m\namd radeon rx 5700 xt", ["gfx1035", "gfx1010"], False)])
def test_an_integrated_rdna2_gpu_is_not_given_the_gfx103x_build(names, archs, served):
    det = Detection(vendors=["amd"], gpu_names=names, gpu_archs=archs)
    assert hwdetect.amd_rocm_family(det) == ("gfx103x" if served else "")


def test_a_recorded_amd_rocm_still_resolves_for_a_chip_setup_would_not_pick_it_for(monkeypatch):
    det = Detection(vendors=["amd"], gpu_names="amd radeon(tm) graphics", gpu_archs=["gfx1035"])
    monkeypatch.setattr(sl_assets.sys, "platform", "win32")
    monkeypatch.setattr(hwdetect, "machine_arch", lambda: "x64")
    monkeypatch.setattr(hwdetect, "_rocm_toolkit_present", lambda: False)
    monkeypatch.setattr(sl_assets, "_require_prebuilt", lambda *a: None)
    monkeypatch.setattr(sl_assets._sl, "_release_assets", lambda tag, repo=None: [])
    monkeypatch.setattr(hwdetect, "detect", lambda: det)
    assert hwdetect.recommended_install_backend(det) != "amd-rocm"
    url, _sha, _ = sl_assets._resolve_amd_rocm_asset()
    assert url.endswith("-windows-rocm-gfx103X-x64.zip")
