"""Every AMD family setup-llama can install the self-contained amd-rocm build for
is recommended by setup on Windows and offered first in its list, so a newly pinned
family cannot fall behind the list."""
from __future__ import annotations

import pytest

from localm import hwdetect, setup_spec
from localm.hwdetect import Detection
from localm.setup_llama import pins

FAMILIES = sorted(pins._AMD_ROCM_ASSET_TAG)


def _names(family: str) -> list:
    """An adapter name for every marker of *family*: "rx 9" as "rx 9070 xt", "890m" as
    "890m graphics"."""
    fam = hwdetect.AMD_ROCM_FAMILIES[family]
    return ([f"amd radeon {m}070 xt" for m in fam.markers]
            + [f"amd radeon(tm) {m} graphics" for m in fam.igpu_markers])


NAMED = [f for f in FAMILIES if _names(f)]


def _card(family: str) -> str:
    return _names(family)[0]


def _detection(family: str) -> Detection:
    fam = hwdetect.AMD_ROCM_FAMILIES[family]
    return Detection(vendors=["amd"], gpu_names="amd radeon(tm) graphics",
                     gpu_archs=[[a for a in fam.archs if a not in fam.rocm_gaps][-1]])


def _windows(monkeypatch, toolkit: bool = False) -> None:
    monkeypatch.setattr(hwdetect.sys, "platform", "win32")
    monkeypatch.setattr(hwdetect, "machine_arch", lambda: "x64")
    monkeypatch.setattr(hwdetect, "_rocm_toolkit_present", lambda: toolkit)


def test_the_pins_and_the_detection_table_name_the_same_families():
    assert set(pins._AMD_ROCM_ASSET_TAG) == set(hwdetect.AMD_ROCM_FAMILIES)
    for family, tag in pins._AMD_ROCM_ASSET_TAG.items():
        assert tag == hwdetect.AMD_ROCM_FAMILIES[family].tag


@pytest.mark.parametrize("family", NAMED)
def test_every_named_family_is_recognised_from_its_card_name(family):
    for name in _names(family):
        assert hwdetect.amd_gfx_family(name) == family, name


@pytest.mark.parametrize("family", FAMILIES)
def test_every_pinned_family_is_recognised_from_its_chip(family):
    for arch in hwdetect.AMD_ROCM_FAMILIES[family].archs:
        assert hwdetect.family_of_arch(arch) == family
    assert hwdetect.amd_family(_detection(family)) == family


@pytest.mark.parametrize("toolkit", [False, True])
@pytest.mark.parametrize("family", FAMILIES)
def test_every_pinned_family_is_recommended_amd_rocm_on_windows(monkeypatch, family, toolkit):
    _windows(monkeypatch, toolkit)
    assert hwdetect.recommended_install_backend(_detection(family)) == "amd-rocm"


@pytest.mark.parametrize("arch", [a for f in FAMILIES for a in hwdetect.AMD_ROCM_FAMILIES[f].rocm_gaps])
def test_a_chip_its_family_build_leaves_out_is_recommended_hip_on_windows(monkeypatch, arch):
    _windows(monkeypatch)
    det = Detection(vendors=["amd"], gpu_names="amd radeon(tm) graphics", gpu_archs=[arch])
    assert hwdetect.recommended_install_backend(det) == "hip"


@pytest.mark.parametrize("family", FAMILIES)
def test_the_setup_list_offers_amd_rocm_first_to_every_pinned_family(monkeypatch, family):
    _windows(monkeypatch)
    det = _detection(family)
    det.gpu_labels = ["AMD Radeon Test 1"]
    first = next(r for r in setup_spec.backend_rows(det) if r.key)
    assert (first.key, first.mark) == ("amd-rocm", "(recommended)")
    assert first.text == "the build for your Radeon Test 1, everything included"


def test_a_list_never_detects_and_the_command_detects_once(monkeypatch, capsys, tmp_path):
    _windows(monkeypatch)
    calls = []

    def fake_detect():
        calls.append(1)
        return Detection(vendors=["amd"], gpu_names=_card("gfx120x"))

    monkeypatch.setattr(hwdetect, "detect", fake_detect)
    setup_spec.backend_rows(Detection())
    assert calls == []
    setup_spec.main(["backend-menu", "--keys", str(tmp_path / "keys.txt")])
    capsys.readouterr()
    assert len(calls) == 1


def test_an_amd_card_outside_the_pinned_families_is_not_given_amd_rocm(monkeypatch):
    _windows(monkeypatch)
    det = Detection(vendors=["amd"], gpu_names="amd radeon rx 5700")
    assert hwdetect.recommended_install_backend(det) == "vulkan"
    _windows(monkeypatch, toolkit=True)
    assert hwdetect.recommended_install_backend(det) == "hip"


@pytest.mark.parametrize("family", FAMILIES)
def test_no_amd_rocm_recommendation_off_windows(monkeypatch, family):
    monkeypatch.setattr(hwdetect.sys, "platform", "linux")
    monkeypatch.setattr(hwdetect, "machine_arch", lambda: "x64")
    monkeypatch.setattr(hwdetect, "_rocm_toolkit_present", lambda: False)
    assert hwdetect.recommended_install_backend(_detection(family)) == "vulkan"
