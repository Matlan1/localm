# SPDX-License-Identifier: AGPL-3.0-or-later
"""The native runtime of an install lives in one folder, derived from the install
root: setup-llama, the updater, the loader and the settings read it from
``runtime_location``, never from where the editable ``localm_llama_runtime``
package happens to be imported from (another tree sharing the venv)."""

from __future__ import annotations

import os
import subprocess
import sys
import types
from pathlib import Path

import pytest

from localm import runtime_location, updater, updater_runtime
from localm.inference.backends.llamacpp import _loader
from localm.setup_llama import _repo_runtime_lib

REPO = Path(__file__).resolve().parents[1]


def _other_tree(tmp_path, monkeypatch, *, provisioned=True):
    """A localm_llama_runtime package that belongs to another tree."""
    other = tmp_path / "other-tree" / "runtime" / "localm_llama_runtime" / "lib"
    other.mkdir(parents=True)
    if provisioned:
        (other / _loader.lib_filename()).write_bytes(b"x")
    mod = types.ModuleType("localm_llama_runtime")
    mod.LIB_DIR = other
    mod.lib_dir = lambda: other if provisioned else None
    monkeypatch.setitem(sys.modules, "localm_llama_runtime", mod)
    return other


def _own_lib(root: Path) -> Path:
    return root / "runtime" / "localm_llama_runtime" / "lib"


def test_the_runtime_folder_is_the_install_roots_whatever_package_is_imported(
        tmp_path, monkeypatch):
    other = _other_tree(tmp_path, monkeypatch)
    assert runtime_location.runtime_lib_dir() == _own_lib(REPO)
    assert _repo_runtime_lib() == _own_lib(REPO)
    assert _repo_runtime_lib() != other


def test_setup_llama_and_the_updater_name_the_same_runtime_folder(tmp_path, monkeypatch):
    _other_tree(tmp_path, monkeypatch)
    assert _repo_runtime_lib() == updater_runtime.runtime_lib(updater.repo_root())


def test_a_child_started_in_the_install_root_names_the_parents_runtime_folder(
        tmp_path):
    out = subprocess.run(
        [sys.executable, "-c",
         "from localm.setup_llama import _repo_runtime_lib; print(_repo_runtime_lib())"],
        cwd=str(REPO), capture_output=True, text=True, check=True,
        env={**os.environ, "LOCALM_HOME": str(tmp_path / "home")})
    assert Path(out.stdout.strip().splitlines()[-1]) == _repo_runtime_lib()


def test_an_install_without_a_runtime_folder_uses_the_imported_package(
        tmp_path, monkeypatch):
    wheel = tmp_path / "site-packages" / "localm_llama_runtime" / "lib"
    mod = types.ModuleType("localm_llama_runtime")
    mod.LIB_DIR = wheel
    monkeypatch.setitem(sys.modules, "localm_llama_runtime", mod)
    monkeypatch.setattr(runtime_location, "install_root", lambda: tmp_path / "site-packages")
    assert runtime_location.runtime_lib_dir() == wheel


def test_an_install_with_neither_has_no_runtime_folder(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "localm_llama_runtime", None)
    monkeypatch.setattr(runtime_location, "install_root", lambda: tmp_path / "empty")
    with pytest.raises(ImportError):
        runtime_location.runtime_lib_dir()
    assert _repo_runtime_lib() == _own_lib(tmp_path / "empty")


def test_provisioned_means_a_loadable_library_is_in_the_folder(tmp_path, monkeypatch):
    monkeypatch.setattr(runtime_location, "install_root", lambda: tmp_path)
    lib = _own_lib(tmp_path)
    lib.mkdir(parents=True)
    assert runtime_location.provisioned_lib_dir() is None
    (lib / "libllama.so").write_bytes(b"x")
    assert runtime_location.provisioned_lib_dir() == lib


def test_the_loader_does_not_take_a_candidate_from_another_trees_package(
        tmp_path, monkeypatch):
    other = _other_tree(tmp_path, monkeypatch)
    monkeypatch.delenv("LLAMA_CPP_LIB", raising=False)
    assert other not in _loader._candidate_dirs()


def test_the_loader_takes_the_install_roots_runtime_as_a_candidate(tmp_path, monkeypatch):
    monkeypatch.delenv("LLAMA_CPP_LIB", raising=False)
    monkeypatch.setattr(runtime_location, "install_root", lambda: tmp_path)
    lib = _own_lib(tmp_path)
    lib.mkdir(parents=True)
    (lib / _loader.lib_filename()).write_bytes(b"x")
    assert lib in _loader._candidate_dirs()
