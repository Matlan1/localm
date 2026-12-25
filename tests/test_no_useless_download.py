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
    """``system("linux", "2.31")`` or ``system("darwin", "12.7")``: the system this PC has."""
    def make(name, version):
        monkeypatch.setattr(hwdetect.sys, "platform", name)
        monkeypatch.setattr(platform, "libc_ver", lambda *a, **k: ("glibc", version) if version else ("", ""))
        monkeypatch.setattr(platform, "mac_ver", lambda *a, **k: (version, ("", "", ""), "arm64"))
    return make


@pytest.mark.parametrize("name, version, said", [
    ("linux", "2.31", "need a Linux with glibc 2.34 or newer, such as Ubuntu 22.04, Debian 12 or Red Hat 9. "
                      "This one has glibc 2.31."),
    ("linux", "2.28", "glibc 2.28"), ("darwin", "12.7.6", "needs macOS 13.3 or newer. This Mac has macOS 12.7.6."),
    ("darwin", "13.2", "13.2"),
    ("linux", "2.34", ""), ("linux", "2.39", ""), ("linux", "", ""), ("linux", "odd", ""),
    ("darwin", "13.3", ""), ("darwin", "26.0", ""), ("darwin", "", ""), ("win32", "2.0", "")])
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
    ([(8, 6)], "11.7", "vulkan", "vulkan"), ([(3, 5)], "11.4", "vulkan", "vulkan"),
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
    ({"rocm_version": "7.2"}, True)])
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


def test_a_failure_recorded_without_the_machine_gives_one_new_try(monkeypatch, tmp_path):
    monkeypatch.setattr(sdcpp, "runtimes_root", lambda: tmp_path)
    monkeypatch.setattr(sdcpp, "_detected", lambda: Detection())
    folder = sdcpp.runtime_dir("cpu")
    folder.mkdir()
    (folder / sdcpp.FAILED_MARKER).write_text(json.dumps({"tag": sdcpp.pins.TAG, "reason": "x"}), encoding="utf-8")
    assert sdcpp.load_test_failed("cpu") is None
