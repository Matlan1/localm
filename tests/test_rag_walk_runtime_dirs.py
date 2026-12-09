# SPDX-License-Identifier: AGPL-3.0-or-later
"""A folder add does not enter program runtime folders (localm's llama.cpp
runtime package, a localm home's runtimes store, a Python environment's
site-packages): their files are neither read nor listed one by one, and each
folder is named once in the add's skipped list."""

from __future__ import annotations

import os

import pytest

from localm.rag.store import Collection, not_indexed_summary


def _runtime_tree(tmp_path):
    """A folder holding notes beside a localm install and home layout."""
    d = tmp_path / "tree"
    (d / "docs").mkdir(parents=True)
    (d / "docs" / "notes.md").write_text("# Notes\n\nalpha turbine gearbox",
                                         encoding="utf-8")
    lib = d / "install" / "runtime" / "localm_llama_runtime" / "lib"
    (lib / "rocblas" / "library").mkdir(parents=True)
    (lib / "rocblas" / "library" / "kernels.hsaco").write_bytes(os.urandom(512))
    (lib / "rocblas" / "library" / "TensileLibrary.kpack").write_bytes(os.urandom(512))
    (lib / "README.txt").write_text("runtime readme", encoding="utf-8")
    sd = d / "home" / "runtimes" / "sdcpp"
    sd.mkdir(parents=True)
    (sd / "sd.dll").write_bytes(os.urandom(256))
    (sd / "LICENSE.txt").write_text("license text", encoding="utf-8")
    sp = d / "env" / "Lib" / "site-packages" / "pkg"
    sp.mkdir(parents=True)
    (sp / "__init__.py").write_text("x = 1\n", encoding="utf-8")
    return d


def _coll(tmp_path):
    return Collection("kb", base=tmp_path / "rag").create()


def test_runtime_folders_are_not_entered_and_are_named_once(tmp_path):
    tree = _runtime_tree(tmp_path)
    res = _coll(tmp_path).add_paths([tree])

    assert res["added"] == 1
    assert res["failed"] == []
    reasons = sorted(item["reason"] for item in res["not_indexed"])
    want = sorted(
        f"runtime folder not searched: {p}" for p in (
            tree / "install" / "runtime" / "localm_llama_runtime",
            tree / "home" / "runtimes",
            tree / "env" / "Lib" / "site-packages"))
    assert reasons == want
    names = {os.path.basename(i["path"]) for i in res["not_indexed"]}
    assert not names & {"kernels.hsaco", "TensileLibrary.kpack", "sd.dll"}


def test_the_summary_names_each_runtime_folder(tmp_path):
    tree = _runtime_tree(tmp_path)
    res = _coll(tmp_path).add_paths([tree])
    lines = not_indexed_summary(res["not_indexed"])
    assert (f"1 runtime folder not searched: "
            f"{tree / 'home' / 'runtimes'}") in lines


def test_a_runtimes_folder_without_a_localm_runtime_is_searched(tmp_path):
    d = tmp_path / "tree" / "runtimes"
    d.mkdir(parents=True)
    (d / "plan.md").write_text("# Plan\n\nruntimes of the project",
                               encoding="utf-8")
    res = _coll(tmp_path).add_paths([tmp_path / "tree"])
    assert res["added"] == 1
    assert res["not_indexed"] == []


def test_a_runtime_folder_picked_as_the_root_is_searched(tmp_path):
    tree = _runtime_tree(tmp_path)
    root = tree / "install" / "runtime" / "localm_llama_runtime"
    res = _coll(tmp_path).add_paths([root])
    assert res["added"] == 1
    assert {os.path.basename(i["path"]) for i in res["not_indexed"]} == {
        "kernels.hsaco", "TensileLibrary.kpack"}


@pytest.mark.parametrize("name", ["localm_llama_runtime", "site-packages"])
def test_each_runtime_folder_name_is_pruned(tmp_path, name):
    from localm.rag._store.indexing import _walk_files
    d = tmp_path / "tree"
    (d / name / "inner").mkdir(parents=True)
    (d / name / "inner" / "x.txt").write_text("x", encoding="utf-8")
    (d / "keep.txt").write_text("keep", encoding="utf-8")
    pruned = []
    files = sorted(p.name for p in _walk_files(
        d, on_pruned_dir=lambda p, why: pruned.append((p, why))))
    assert files == ["keep.txt"]
    assert pruned == [(d / name, f"runtime folder not searched: {d / name}")]


def test_a_picked_folder_under_a_build_folder_is_indexed(tmp_path):
    """A skip-folder name above the picked folder does not drop its files."""
    root = tmp_path / "work" / "build" / "proj"
    (root / "node_modules").mkdir(parents=True)
    (root / "notes.md").write_text("# Notes\n\nalpha turbine gearbox", encoding="utf-8")
    (root / "node_modules" / "x.md").write_text("# X\n\nvendored", encoding="utf-8")
    res = _coll(tmp_path).add_paths([root])
    assert res["added"] == 1
    assert res["not_indexed"] == [{"path": str(root / "node_modules"),
                                   "reason": "node_modules folder (not searched)"}]


def test_every_skipped_folder_kind_is_counted_in_the_summary(tmp_path):
    root = tmp_path / "repo"
    for name in (".git", "a/__pycache__", "b/__pycache__", "c/__pycache__"):
        (root / name).mkdir(parents=True)
        (root / name / "x.txt").write_text("x", encoding="utf-8")
    (root / "readme.md").write_text("# Readme\n\nalpha", encoding="utf-8")
    res = _coll(tmp_path).add_paths([root])
    assert res["added"] == 1
    assert not_indexed_summary(res["not_indexed"]) == [
        "3 __pycache__ folder (not searched)", "1 .git folder (not searched)"]


def test_a_runtimes_folder_that_cannot_be_read_is_logged_and_searched(tmp_path, monkeypatch, caplog):
    import logging

    from localm.rag._store import indexing
    real_stat = os.stat

    def stat(path, *a, **kw):
        if os.path.basename(str(path)) in ("sdcpp", "koboldcpp"):
            raise PermissionError(13, "Access is denied", str(path))
        return real_stat(path, *a, **kw)

    monkeypatch.setattr(indexing.os, "stat", stat)
    d = tmp_path / "runtimes"
    d.mkdir()
    with caplog.at_level(logging.DEBUG, logger="localm"):
        assert indexing._is_runtime_dir(str(d), "runtimes") is False
    logged = [r.getMessage() for r in caplog.records]
    assert any("could not check" in m and "sdcpp" in m for m in logged), logged
