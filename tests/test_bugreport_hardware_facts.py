"""A bug report never states a failed or unanswered hardware probe as "no GPU",
and names what each part of an amd-rocm build tag is."""

from localm import bugreport, hwdetect
from localm.bugreport import assembly
from localm.setup_llama import describe_build
from localm.setup_llama.pins import _ROCM_BUILD, _ROCM_CPU_TAG, _ROCM_TAG


def _raising_detect():
    raise RuntimeError("wmi went away")


def _unanswered_detect():
    return hwdetect.Detection(vendors=[], recommended="cpu", source="win32 video controllers",
                              probe_ok=False,
                              probe_error="the display-adapter enumeration did not run")


def test_raising_probe_is_recorded_as_a_failure_not_as_no_gpu(monkeypatch):
    monkeypatch.setattr(hwdetect, "detect", _raising_detect)
    diag = bugreport.collect_diagnostics({})
    assert diag["gpu_vendors"] == "detection failed (RuntimeError)"
    lines = assembly._environment_lines(diag)
    vendor_line = [ln for ln in lines if ln.startswith("- GPU vendor(s):")]
    assert vendor_line == ["- GPU vendor(s): detection failed (RuntimeError)"]
    assert "(none)" not in vendor_line[0]


def test_unanswered_probe_is_recorded_as_a_failure_not_as_no_gpu(monkeypatch):
    monkeypatch.setattr(hwdetect, "detect", _unanswered_detect)
    diag = bugreport.collect_diagnostics({})
    assert diag["gpu_vendors"] == (
        "detection failed (the display-adapter enumeration did not run)")


def test_a_measured_absence_and_a_found_vendor_are_unchanged(monkeypatch):
    monkeypatch.setattr(hwdetect, "detect", lambda: hwdetect.Detection(
        vendors=[], recommended="cpu", source="x", probe_ok=True))
    assert bugreport.collect_diagnostics({})["gpu_vendors"] == []
    monkeypatch.setattr(hwdetect, "detect", lambda: hwdetect.Detection(
        vendors=["amd"], recommended="vulkan", source="x", probe_ok=True))
    assert bugreport.collect_diagnostics({})["gpu_vendors"] == ["amd"]


def test_amd_rocm_build_tag_names_both_parts():
    text = describe_build(_ROCM_BUILD, "amd-rocm")
    assert text.startswith(_ROCM_BUILD)
    assert f"amd-rocm build {_ROCM_TAG}" in text
    assert f"SIMD CPU backend {_ROCM_CPU_TAG}" in text


def test_other_build_tags_are_unchanged():
    assert describe_build("b9999", "vulkan") == "b9999"
    assert describe_build("b9999-cpu-b1", "vulkan") == "b9999-cpu-b1"
    assert describe_build(_ROCM_TAG, "amd-rocm") == _ROCM_TAG


def test_report_labels_the_recorded_amd_rocm_build(monkeypatch):
    import localm.setup_llama as sl
    monkeypatch.setattr(sl, "installed_build", lambda: _ROCM_BUILD)
    monkeypatch.setattr(sl, "installed_backend", lambda: "amd-rocm")
    diag = bugreport.collect_diagnostics({})
    assert diag["native_runtime_build"] == describe_build(_ROCM_BUILD, "amd-rocm")
    assert "SIMD CPU backend" in diag["native_runtime_build"]
