# SPDX-License-Identifier: AGPL-3.0-or-later
"""What uv gets from the environment during an update: a self-contained install's own
cache and Python folders, and files of its own in what it installs, so that a program
which has a library of another cache loaded does not stop the update."""

from __future__ import annotations

import ctypes
import json
import os
import subprocess
from pathlib import Path

import pytest

from localm import updater
from localm.media import managed_comfy_update
from localm.update_mechanism import applier, job, packages, restoring, steps_packages
from tests import _update_mechanism as um
from tests import test_update_mechanism_packages as tp
from tests.test_update_gate import _statement
from tests.test_update_mechanism_packages import (
    ID, LIBRARY, imported, site, versions, windows_only)

world = tp.world


def _record(root: Path, **entries) -> None:
    (root / ".localm-install.json").write_text(json.dumps({"schema": 3, **entries}),
                                               encoding="utf-8")


def _install_and_release(world, tmp_path: Path, *, contained: bool) -> Path:
    """An install of alpha 1.0 with an update to alpha 2.0 extracted for it."""
    root = world.install(tmp_path / "inst", ["alpha==1.0"])
    release = tmp_path / "release"
    release.mkdir()
    (release / "VERSION").write_text("2", encoding="utf-8")
    world.lock(release, ["alpha==2.0"])
    files = {name: (release / name).read_text(encoding="utf-8")
             for name in ("VERSION", "pyproject.toml", "uv.lock")}
    old = {name: (root / name).read_text(encoding="utf-8") for name in files}
    um.write(root, {"update-package.json": _statement(old, "1")})
    um.write(root / ".localm-update" / ID / "new",
             {**files, "update-package.json": _statement(files, "2")})
    _record(root, runtime_contained=contained, uv_exe=world.uv)
    return root


def _holds_the_new_library(world, tmp_path: Path):
    """Another program's Python environment with alpha 2.0 from the same cache, whose
    library this process has loaded. Returns the loaded library."""
    other = world.install(tmp_path / "other", ["alpha==2.0"])
    return ctypes.WinDLL(str(site(other) / LIBRARY))


@windows_only
@pytest.mark.parametrize("contained", [True, False], ids=["portable", "shared"])
def test_an_update_completes_while_another_program_has_a_new_library_loaded(
        world, tmp_path, monkeypatch, contained):
    root = _install_and_release(world, tmp_path, contained=contained)
    outer = world.env["UV_CACHE_DIR"]
    for key, value in world.env.items():
        if key.startswith("UV_"):
            monkeypatch.setenv(key, value)
    monkeypatch.setenv("UV_PYTHON_INSTALL_DIR", str(tmp_path / "outer-python"))
    monkeypatch.setenv("LOCALM_HOME", str(root / "home"))
    expected = ((str(root / ".cache"), str(root / ".python")) if contained
                else (outer, str(tmp_path / "outer-python")))

    calls: list = []
    real = subprocess.run

    def run(argv, *args, **kw):
        if str(argv[0]) == world.uv and argv[1] != "lock":
            env = kw.get("env") or os.environ
            calls.append((argv[1], env.get("UV_CACHE_DIR"), env.get("UV_PYTHON_INSTALL_DIR"),
                          env.get("UV_LINK_MODE")))
        return real(argv, *args, **kw)

    holder = _holds_the_new_library(world, tmp_path)
    try:
        monkeypatch.setattr(packages.subprocess, "run", run)
        assert applier.check(root, ID, lambda _t: None) == restoring.OK, (
            root / ".localm-update" / ID / applier.CHECK).read_text(encoding="utf-8")
        checked = len(calls)

        monkeypatch.setattr(applier.Applier, "_wait_for_primary", lambda _self: "0-0")
        monkeypatch.setattr(applier.Applier, "_wait_for_restarts", lambda _self: None)
        monkeypatch.setattr(applier.Applier, "_end_others", lambda _self: None)
        monkeypatch.setattr(applier.steps_probe, "probe", lambda *_a, **_kw: None)
        handoff = {"mode": applier.COMMAND, "starter": "0-0", "confirmed": [],
                   "home": str(root / "home"), "old": "1", "new": "2", "watch": None}
        with job.Lock(root) as lock:
            job.start(lock, ID, old="1", new="2")
            run_it = applier.Applier(root, ID, handoff)
            result = run_it.run(lock)
    finally:
        ctypes.windll.kernel32.FreeLibrary(ctypes.c_void_p(holder._handle))

    assert result["state"] == "new", result
    assert versions(root)["alpha"] == "2.0" and imported(root, "import alpha; print(alpha.V)") == "2"
    assert 0 < checked < len(calls), calls
    assert {c[1:] for c in calls} == {(*expected, "copy")}, calls
    assert run_it.env["UV_CACHE_DIR"] == outer, "what starts localm again keeps the user's folders"


def test_a_self_contained_install_overrides_what_the_environment_names(tmp_path, monkeypatch):
    monkeypatch.setenv("UV_CACHE_DIR", "outer-cache")
    monkeypatch.setenv("UV_PYTHON_INSTALL_DIR", "outer-python")
    monkeypatch.setenv("UV_NO_CACHE", "1")
    _record(tmp_path, runtime_contained=True)
    for env in (restoring.environment(tmp_path), updater._deps_env(tmp_path)):
        assert env["UV_CACHE_DIR"] == str(tmp_path / ".cache")
        assert env["UV_PYTHON_INSTALL_DIR"] == str(tmp_path / ".python")
        assert "UV_NO_CACHE" not in env
    over = restoring.environment(tmp_path, {"UV_CACHE_DIR": "handed-in", "OTHER": "kept"})
    assert over["UV_CACHE_DIR"] == str(tmp_path / ".cache") and over["OTHER"] == "kept"


@pytest.mark.parametrize("record", [None, "not json", json.dumps({"schema": 3})])
def test_any_other_install_keeps_what_the_environment_names(tmp_path, monkeypatch, record):
    monkeypatch.setenv("UV_CACHE_DIR", "outer-cache")
    monkeypatch.delenv("UV_PYTHON_INSTALL_DIR", raising=False)
    if record is not None:
        (tmp_path / ".localm-install.json").write_text(record, encoding="utf-8")
    for env in (restoring.environment(tmp_path), updater._deps_env(tmp_path)):
        assert env["UV_CACHE_DIR"] == "outer-cache" and "UV_PYTHON_INSTALL_DIR" not in env


def test_the_uv_of_an_update_gets_its_files_as_copies(monkeypatch):
    env = packages._environment({"UV_LINK_MODE": "symlink", "UV_NO_CACHE": "1", "KEPT": "x"})
    assert env["UV_LINK_MODE"] == "copy" and env["KEPT"] == "x" and "UV_NO_CACHE" not in env


def test_the_packages_of_the_managed_comfyui_come_back_with_the_installs_folders(
        tmp_path, monkeypatch):
    _record(tmp_path, runtime_contained=True)
    monkeypatch.setenv("UV_CACHE_DIR", "outer-cache")
    monkeypatch.setattr("localm.uv_tool.install_root", lambda: tmp_path)
    monkeypatch.setattr("localm.uv_tool.own_uv", lambda _root: "uv")
    seen: dict = {}
    monkeypatch.setattr(steps_packages, "reinstaller",
                        lambda *_a, **kw: seen.update(kw["env"]))
    managed_comfy_update._reinstall(tmp_path / "comfy", lambda _t: None)
    assert seen["UV_CACHE_DIR"] == str(tmp_path / ".cache")
