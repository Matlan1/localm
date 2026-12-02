"""Every AMD family setup-llama can install the self-contained amd-rocm build for
is recommended by setup on Windows and named in the amd-rocm menu label, so a newly
pinned family cannot fall behind the menu."""
from __future__ import annotations

import pytest

from localm import hwdetect, setup_spec
from localm.hwdetect import Detection
from localm.setup_llama import pins

FAMILIES = sorted(pins._AMD_ROCM_ASSET_TAG)


def _card(family: str) -> str:
    marker = hwdetect.AMD_ROCM_FAMILIES[family][0]
    return f"amd radeon {marker}70 xt"


@pytest.fixture(autouse=True)
def _fresh_family_cache():
    setup_spec._detected_amd_family.cache_clear()
    yield
    setup_spec._detected_amd_family.cache_clear()


def _windows(monkeypatch, toolkit: bool = False) -> None:
    monkeypatch.setattr(hwdetect.sys, "platform", "win32")
    monkeypatch.setattr(hwdetect, "machine_arch", lambda: "x64")
    monkeypatch.setattr(hwdetect, "_rocm_toolkit_present", lambda: toolkit)


def test_the_pins_and_the_detection_table_name_the_same_families():
    assert set(pins._AMD_ROCM_ASSET_TAG) == set(hwdetect.AMD_ROCM_FAMILIES)
    for family, tag in pins._AMD_ROCM_ASSET_TAG.items():
        assert tag == hwdetect.AMD_ROCM_FAMILIES[family][2]


@pytest.mark.parametrize("family", FAMILIES)
def test_every_pinned_family_is_recognised_from_its_card_name(family):
    assert hwdetect.amd_gfx_family(_card(family)) == family


@pytest.mark.parametrize("toolkit", [False, True])
@pytest.mark.parametrize("family", FAMILIES)
def test_every_pinned_family_is_recommended_amd_rocm_on_windows(monkeypatch, family, toolkit):
    _windows(monkeypatch, toolkit)
    det = Detection(vendors=["amd"], gpu_names=_card(family))
    assert hwdetect.recommended_install_backend(det) == "amd-rocm"


@pytest.mark.parametrize("family", FAMILIES)
def test_the_amd_rocm_label_names_the_detected_family(monkeypatch, family):
    _windows(monkeypatch)
    det = Detection(vendors=["amd"], gpu_names=_card(family))
    monkeypatch.setattr(hwdetect, "detect", lambda: det)
    label = setup_spec.backend_label("amd-rocm")
    assert pins._AMD_ROCM_ASSET_TAG[family] in label
    others = [t for f, t in pins._AMD_ROCM_ASSET_TAG.items() if f != family]
    assert not any(t in label for t in others)
    rows = {key: text for _n, key, text in setup_spec.backend_menu("amd-rocm")}
    assert pins._AMD_ROCM_ASSET_TAG[family] in rows["amd-rocm"]


def test_one_menu_render_detects_the_gpu_at_most_once(monkeypatch):
    _windows(monkeypatch)
    calls = []

    def fake_detect():
        calls.append(1)
        return Detection(vendors=["amd"], gpu_names=_card("gfx120x"))

    monkeypatch.setattr(hwdetect, "detect", fake_detect)
    setup_spec.backend_menu("amd-rocm")
    for key in setup_spec.offered_backends():
        setup_spec.backend_label(key)
    assert len(calls) <= 1


def test_the_amd_rocm_label_without_a_detected_family_names_every_pinned_family():
    label = setup_spec.backend_label("amd-rocm", "win32")
    for tag in pins._AMD_ROCM_ASSET_TAG.values():
        assert tag.removeprefix("gfx").removesuffix("X") in label
    assert hwdetect.amd_rocm_label("") == label


def test_the_hip_label_says_the_windows_build_fetches_its_libraries():
    assert "needs the ROCm runtime" not in setup_spec.backend_label("hip", "win32")
    assert "needs the ROCm runtime" in setup_spec.backend_label("hip", "linux")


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
    det = Detection(vendors=["amd"], gpu_names=_card(family))
    assert hwdetect.recommended_install_backend(det) == "vulkan"
