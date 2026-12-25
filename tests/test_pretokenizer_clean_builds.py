# SPDX-License-Identifier: AGPL-3.0-or-later
"""The pre-tokenizer guard is off on the llama.cpp builds that handle every guarded kind of
text, and on for every other build. It goes by the library this process has loaded."""

from __future__ import annotations

import pytest

from localm import comgr_temp, hwdetect
from localm.inference import pretokenizer_guard as guard
from localm.inference.backends.llamacpp import _loader
from localm.setup_llama import pins, runtime_dir

REAL = guard.CLEAN_BUILDS
SHOWN = [(*where, build) for where, builds in REAL.items() for build in sorted(builds)]


@pytest.fixture
def runtime(monkeypatch, tmp_path):
    """Make this a PC of *system* and *arch* whose runtime folder records *build*."""
    monkeypatch.setattr(guard, "CLEAN_BUILDS", REAL)
    monkeypatch.setattr(_loader, "_loaded_lib", None)

    def make(system, arch, build, backend="cpu"):
        folder = tmp_path / "runtime"
        folder.mkdir(exist_ok=True)
        marker = folder / runtime_dir._BACKEND_MARKER
        marker.unlink(missing_ok=True)
        if build:
            marker.write_text(f"{backend} {build}", encoding="utf-8")
        monkeypatch.setattr(guard.sys, "platform", system)
        monkeypatch.setattr(hwdetect, "machine_arch", lambda: arch)
        monkeypatch.setattr(_loader, "runtime_binary_dir", lambda: folder)
    return make


@pytest.mark.parametrize("system, arch, build", SHOWN)
@pytest.mark.parametrize("name", sorted(guard.UNSAFE_PRE_TYPES))
def test_on_a_build_that_was_shown_clean_nothing_is_refused(runtime, system, arch, build, name):
    runtime(system, arch, build)
    assert guard.load_refusal(name) is None and guard.hazard_note(name) is None
    guard.check_text(name, "a" * 200_000 + "7" * 5_000 + "\n" * 5_000)
    assert guard.can_split(name) is False


def _is_guarded():
    with pytest.raises(guard.PretokenizerUnsafeInputError):
        guard.check_text("tekken", "a" * 200_000)
    return "exaone-moe" in guard.load_refusal("exaone-moe")


@pytest.mark.parametrize("system, arch, build", [
    ("win32", "x64", "b13361"), ("linux", "x64", "b13361"), ("linux", "x64", "b13576"),
    ("linux", "s390x", "b13683"), ("win32", "x64", None), ("win32", "x64", "b99999"),
    ("win32", "x64", "custom")])
def test_every_other_build_keeps_the_guard(runtime, system, arch, build):
    runtime(system, arch, build)
    assert _is_guarded()


def test_a_folder_that_cannot_be_read_keeps_the_guard(runtime, monkeypatch):
    runtime("win32", "x64", "b13683")

    def fails():
        raise OSError("no folder")
    monkeypatch.setattr(_loader, "runtime_binary_dir", fails)
    assert _is_guarded()


@pytest.mark.parametrize("loaded, on_disk, guarded", [
    ("b13361", "b13683", True), (None, "b13683", True), ("b13683", "b13361", False)])
def test_the_library_in_use_decides_and_not_the_one_on_disk(runtime, monkeypatch, loaded, on_disk, guarded):
    runtime("win32", "x64", on_disk)
    monkeypatch.setattr(_loader, "_loaded_lib", object())
    monkeypatch.setattr(_loader, "_loaded_build", loaded)
    if guarded:
        assert _is_guarded()
    else:
        assert guard.load_refusal("exaone-moe") is None


def test_loading_records_the_build_of_the_folder(monkeypatch, tmp_path):
    monkeypatch.setattr(_loader, "_loaded_lib", None)
    monkeypatch.setattr(_loader, "_loaded_build", None)
    (tmp_path / runtime_dir._BACKEND_MARKER).write_text("cpu b13361", encoding="utf-8")
    (tmp_path / _loader.lib_filename()).write_bytes(b"not a library")
    monkeypatch.setattr(_loader, "_settled_binary_dir", lambda explicit: tmp_path)

    def stop(folder):
        raise RuntimeError("far enough")
    monkeypatch.setattr(comgr_temp, "register_if_hip", stop)
    with pytest.raises(RuntimeError, match="far enough"):
        _loader.load_lib()
    assert _loader._loaded_build == "b13361"


def test_the_pinned_build_is_one_that_was_shown_clean():
    """After the pin moves: run every guarded name with long runs on it, then enter it."""
    for builds in REAL.values():
        assert pins._PINNED_TAG in builds
    assert {pins._ROCM_TAG, pins._ROCM_BUILD} <= REAL["win32", "x64"]
