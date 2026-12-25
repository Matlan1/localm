# SPDX-License-Identifier: AGPL-3.0-or-later
"""An engine that surely cannot start on this PC is not downloaded: a system older than every
build, a driver or a card the CUDA build of pictures or music does not run with, an old ROCm.
What was not read is tried."""

from __future__ import annotations

import json
import platform

import pytest

from localm import hwdetect
from localm import setup_llama as sl
from localm.hwdetect import Detection
from localm.media.koboldcpp import runtime as kobold
from localm.media.sdcpp import runtime as sdcpp
from localm.setup_llama import cli


@pytest.fixture
def system(monkeypatch):
    """``system("linux", "2.31")``: this PC has that system, with that glibc."""
    def make(name, version):
        monkeypatch.setattr(hwdetect.sys, "platform", name)
        monkeypatch.setattr(platform, "libc_ver", lambda *a, **k: ("glibc", version) if version else ("", ""))
    return make


@pytest.mark.parametrize("name, version, said", [
    ("linux", "2.31", "need a Linux with glibc 2.34 or newer, such as Ubuntu 22.04, Debian 12 or Red Hat 9. "
                      "This one has glibc 2.31."),
    ("linux", "2.28", "glibc 2.28"),
    ("linux", "2.34", ""), ("linux", "2.39", ""), ("linux", "", ""), ("linux", "odd", ""),
    ("darwin", "2.0", ""), ("win32", "2.0", "")])
def test_only_a_system_known_to_be_too_old_is_named(system, name, version, said):
    system(name, version)
    got = hwdetect.system_too_old()
    assert said in got and bool(got) is bool(said)


def test_setup_ends_before_any_download_on_such_a_system(system, monkeypatch, tmp_path, capsys):
    system("linux", "2.31")
    monkeypatch.setattr(sl, "_auto_backend", lambda: "vulkan")
    monkeypatch.setattr(sl, "_provision_with_fallback", lambda *a, **k: pytest.fail("went on"))
    with pytest.raises(SystemExit) as end:
        cli._provision_release("auto", tmp_path, None, True)
    said = " ".join(capsys.readouterr().out.split())
    assert end.value.code == sl.BUILD_UNUSABLE_EXIT         # an update keeps the installed engine with it
    assert "This one has glibc 2.31. Nothing was downloaded." in said


@pytest.mark.parametrize("choice", ["auto", "cpu"])
def test_pictures_end_before_any_download_and_name_the_way_there_is(system, monkeypatch, tmp_path, choice):
    system("linux", "2.31")
    monkeypatch.setattr(sdcpp, "platform_key", lambda: "linux")
    monkeypatch.setattr(sdcpp, "runtimes_root", lambda: tmp_path)
    monkeypatch.setattr(sdcpp, "_detected", lambda: Detection())
    monkeypatch.setattr(sdcpp, "_fetch_into", lambda *a: pytest.fail("downloaded"))
    with pytest.raises(sdcpp.LoadTestError) as e:            # an update goes on with this one
        sdcpp.provision(choice)
    assert str(e.value).endswith("This one has glibc 2.31. Pictures and video can still be made with ComfyUI.")
    assert not list(tmp_path.glob("*/" + sdcpp.FAILED_MARKER))


# ------------------------------------------------------------------ driver and card

def _nvidia(chips=(), driver=""):
    return Detection(vendors=["nvidia"], gpu_labels=["NVIDIA card"], gpu_names="nvidia card",
                     cuda_caps=list(chips), cuda_driver=driver)


@pytest.mark.parametrize("chips, driver, pictures, music", [
    ([(8, 6)], "11.7", "vulkan", "vulkan"), ([(3, 5)], "12.4", "vulkan", "vulkan"),
    ([(5, 2)], "12.4", "vulkan", "cuda"), ([(8, 6)], "12.0", "cuda", "cuda"),
    ([(8, 6), (3, 5)], "12.4", "cuda", "cuda"), ([(14, 0)], "14.0", "cuda", "cuda"),
    ([], "", "cuda", "cuda"), ([(8, 6)], "", "cuda", "cuda"), ([(8, 6)], "odd", "cuda", "cuda")])
def test_pictures_and_music_take_cuda_only_where_it_can_run(monkeypatch, chips, driver, pictures, music):
    for media in (sdcpp, kobold):
        monkeypatch.setattr(media, "platform_key", lambda: "windows")
    monkeypatch.setattr(hwdetect, "_cuda_compute_capabilities", lambda: [])
    det = _nvidia(chips, driver)
    route = sdcpp.route(det)
    assert (route.backend, kobold.recommended_backend(det)) == (pictures, music)
    if pictures == "vulkan":
        assert ("supports CUDA 11.7 and the CUDA build needs 12.0" if driver == "11.7" else
                "compute capability") in route.note


@pytest.mark.parametrize("state, backend", [("old", "vulkan"), ("ready", "rocm"), ("", "rocm")])
def test_pictures_take_rocm_by_the_rule_of_the_text_engine(monkeypatch, tmp_path, state, backend):
    monkeypatch.setattr(sdcpp, "platform_key", lambda: "linux")
    monkeypatch.setattr(sdcpp, "rocm_library_dirs", lambda: [tmp_path])
    det = Detection(vendors=["amd"], gpu_archs=["gfx1030"], gpu_names="amd radeon rx 6800",
                    rocm=state, rocm_version="6.4" if state == "old" else "")
    route = sdcpp.route(det)
    assert route.backend == backend and ("needs ROCm 7 or newer, and 6.4 is installed" in route.note) is (state == "old")


# ------------------------------------------------------------------ one new try

@pytest.mark.parametrize("change, tried_again", [
    ({}, False), ({"cuda_driver": "12.4"}, True), ({"gpu_names": "nvidia another card"}, True),
    ({"rocm_version": "7.2"}, True), ({"cuda_driver": "", "gpu_names": ""}, False)])      # not read this time
def test_a_failed_trial_holds_until_card_driver_or_system_change(monkeypatch, tmp_path, change, tried_again):
    now = {"gpu_names": "nvidia card", "cuda_driver": "12.0"}
    monkeypatch.setattr(sdcpp, "runtimes_root", lambda: tmp_path)
    monkeypatch.setattr(sdcpp, "platform_key", lambda: "windows")
    monkeypatch.setattr(sdcpp, "_detected", lambda: Detection(**now))
    monkeypatch.setattr(sdcpp, "_fetch_into", lambda name, sha, staging, tmp, say: None)
    monkeypatch.setattr(sdcpp, "_require_vc_runtime", lambda *a: None)

    def fails(rt):
        raise RuntimeError("no driver")
    with pytest.raises(sdcpp.LoadTestError):
        sdcpp.install("cpu", probe=fails)
    assert sdcpp.load_test_failed("cpu") == "no driver"
    now.update(change)
    assert (sdcpp.load_test_failed("cpu") is None) is tried_again


def test_a_failed_trial_holds_until_amds_libraries_change(monkeypatch, tmp_path):
    test_a_failed_trial_holds_until_card_driver_or_system_change(monkeypatch, tmp_path, {}, False)
    monkeypatch.setattr(sdcpp, "rocm_library_dirs", lambda: [tmp_path / "_rocm_sdk_libraries" / "bin"])
    assert sdcpp.load_test_failed("cpu") is None


def test_a_failure_recorded_without_the_machine_gives_one_new_try(monkeypatch, tmp_path):
    monkeypatch.setattr(sdcpp, "runtimes_root", lambda: tmp_path)
    monkeypatch.setattr(sdcpp, "_detected", lambda: Detection())
    folder = sdcpp.runtime_dir("cpu")
    folder.mkdir()
    (folder / sdcpp.FAILED_MARKER).write_text(json.dumps({"tag": sdcpp.pins.TAG, "reason": "x"}), encoding="utf-8")
    assert sdcpp.load_test_failed("cpu") is None


@pytest.mark.parametrize("system, names", [
    ({"ID": "ubuntu", "ID_LIKE": "debian"}, "libgl1, libxext6"), ({"ID": "debian"}, "libgl1, libxext6"),
    ({"ID": "rocky", "ID_LIKE": "rhel centos fedora"}, "libglvnd-glx, libXext"), ({"ID": "fedora"}, "libglvnd-glx, libXext"),
    ({"ID": "arch"}, "libGL.so.1, libXext.so.6"), (None, "libGL.so.1, libXext.so.6")])
def test_packages_missing_for_nvidias_vulkan_are_named_and_once_there_it_is_tried_again(
        monkeypatch, tmp_path, system, names):
    import ctypes
    import platform
    there = {"libvulkan.so.1", "libEGL.so.1"}

    def opens(name):
        if name not in there:
            raise OSError(name)

    def release():
        if system is None:
            raise OSError("no os-release")
        return system
    monkeypatch.setattr(ctypes, "CDLL", opens)
    monkeypatch.setattr(platform, "freedesktop_os_release", release, raising=False)
    monkeypatch.setattr(sdcpp, "platform_key", lambda: "linux")
    monkeypatch.setattr(sdcpp, "runtimes_root", lambda: tmp_path)
    monkeypatch.setattr(sdcpp, "_detected", lambda: _nvidia([(8, 6)], "13.2"))
    monkeypatch.setattr(hwdetect, "system_too_old", lambda: "")
    monkeypatch.setattr(sdcpp, "_fit_to_linux", lambda *a: None)
    monkeypatch.setattr(sdcpp, "_fetch_into", lambda name, sha, staging, tmp, say: None)
    said = []
    rt = sdcpp.provision("auto", on_progress=said.append, probe=lambda rt: {"devices": [["CPU", "a processor"]]})
    assert rt.backend == "cpu"
    advice = (f"NVIDIA's Vulkan driver needs system packages that are not installed: {names}. Install them "
              "with your system's package manager; LocaLM then uses the card.")
    assert advice in said and "localm " not in advice
    assert any(line.endswith("only the CPU); trying the next one.") for line in said)
    assert advice in sdcpp.load_test_failed("vulkan")
    there |= {"libGL.so.1", "libXext.so.6"}
    assert sdcpp.load_test_failed("vulkan") is None


@pytest.mark.parametrize("system, vendor", [("windows", "nvidia"), ("linux", "amd")])
def test_no_package_is_named_for_another_system_or_card(monkeypatch, system, vendor):
    monkeypatch.setattr(sdcpp, "platform_key", lambda: system)
    assert sdcpp.missing_driver_libraries(Detection(vendors=[vendor])) == []
