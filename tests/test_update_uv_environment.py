# SPDX-License-Identifier: AGPL-3.0-or-later
"""What uv gets from the environment during an update: the cache the install recorded,
else its own one, else the cache that holds its packages, else the one inside it; the
Python folder of a self-contained install; and files of its own in what it installs, so
that a program which has a library of the cache loaded does not stop the update."""

from __future__ import annotations

import ctypes
import json
import os
import subprocess
from pathlib import Path

import pytest

from localm import install_manifest, updater
from localm.media import managed_comfy_update
from localm.update_mechanism import applier, job, packages, restoring, steps_packages
from tests import _update_mechanism as um
from tests import test_update_mechanism_packages as tp
from tests.test_update_gate import REPO, _statement
from tests.test_update_mechanism_packages import (
    ID, LIBRARY, imported, site, versions, windows_only)

world = tp.world
uv = pytest.importorskip("uv")


def _record(folder: Path, **entries) -> None:
    (folder / ".localm-install.json").write_text(json.dumps({"schema": 3, **entries}),
                                               encoding="utf-8")


def _install_and_release(world, tmp_path: Path, **recorded) -> Path:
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
    _record(root, uv_exe=world.uv, **recorded)
    return root


def _holds_a_library(world, tmp_path: Path, version: str):
    """Another program's Python environment with alpha *version* from the same cache,
    whose library this process has loaded. Returns the loaded library."""
    other = world.install(tmp_path / "other", [f"alpha=={version}"])
    return ctypes.WinDLL(str(site(other) / LIBRARY))


@windows_only
@pytest.mark.parametrize("kind, held", [("portable", "2.0"), ("shared", "2.0"),
                                        ("shared-no-record", "2.0"), ("shared", "1.0")])
def test_an_update_uses_the_installs_cache_while_another_program_has_a_library_loaded(
        world, tmp_path, monkeypatch, kind, held):
    """The other program's library comes from the shared cache ``world.env`` names. The
    environment of the update names that cache for a portable install and for an older
    shared install, which finds its packages there, and another folder for a shared
    install that recorded it."""
    shared = world.env["UV_CACHE_DIR"]
    record = {"portable": {"runtime_contained": True},
              "shared": {"uv_cache_dir": shared},
              "shared-no-record": {}}[kind]
    root = _install_and_release(world, tmp_path, **record)
    named = str(tmp_path / "named-at-update") if kind == "shared" else shared
    for key, value in world.env.items():
        if key.startswith("UV_"):
            monkeypatch.setenv(key, value)
    monkeypatch.setenv("UV_CACHE_DIR", named)
    monkeypatch.setenv("UV_PYTHON_INSTALL_DIR", str(tmp_path / "named-python"))
    monkeypatch.setenv("LOCALM_HOME", str(root / "home"))
    expected = (str(root / ".cache") if kind == "portable" else shared,
                str(root / ".python" if kind == "portable" else tmp_path / "named-python"))

    calls: list = []
    real = subprocess.run

    def run(argv, *args, **kw):
        if str(argv[0]) == world.uv and argv[1] not in ("lock", "--color"):
            env = kw.get("env") or os.environ
            calls.append((argv[1], env.get("UV_CACHE_DIR"), env.get("UV_PYTHON_INSTALL_DIR"),
                          env.get("UV_LINK_MODE")))
        return real(argv, *args, **kw)

    holder = _holds_a_library(world, tmp_path, held)
    if held == "1.0":
        assert os.path.samefile(holder._name, site(root) / LIBRARY), "the install links the cache"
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
    assert checked == 0 < len(calls), calls
    assert {c[1:] for c in calls} == {(*expected, "copy")}, calls
    noted = json.loads((root / ".localm-install.json").read_text(encoding="utf-8"))
    assert noted["uv_cache_dir"] == expected[0]
    assert run_it.env["UV_CACHE_DIR"] == named, "what starts localm again keeps the user's folders"


def _environments(root: Path) -> list:
    return [restoring.environment(root), updater._deps_env(root)]


def test_the_recorded_cache_and_folders_win_over_the_environment(tmp_path, monkeypatch):
    monkeypatch.setenv("UV_CACHE_DIR", "named-cache")
    monkeypatch.setenv("UV_PYTHON_INSTALL_DIR", "named-python")
    monkeypatch.setenv("UV_NO_CACHE", "1")
    _record(tmp_path, runtime_contained=True, cache_dir=str(tmp_path / ".cache"),
            python_dir=str(tmp_path / ".python"), uv_cache_dir=str(tmp_path / "used-by-setup"))
    for env in _environments(tmp_path):
        assert env["UV_CACHE_DIR"] == str(tmp_path / "used-by-setup")
        assert env["UV_PYTHON_INSTALL_DIR"] == str(tmp_path / ".python")
        assert "UV_NO_CACHE" not in env
    _record(tmp_path, cache_dir=str(tmp_path / "older-field"))
    assert restoring.environment(tmp_path)["UV_CACHE_DIR"] == str(tmp_path / "older-field")
    over = restoring.environment(tmp_path, {"UV_CACHE_DIR": "handed-in", "OTHER": "kept"})
    assert over["UV_CACHE_DIR"] == str(tmp_path / "older-field") and over["OTHER"] == "kept"


@pytest.mark.parametrize("record", [None, "not json", json.dumps({"schema": 3}),
                                    json.dumps({"schema": 3, "uv_cache_dir": "relative"})])
def test_without_a_recorded_cache_the_one_inside_the_install_is_used(
        tmp_path, monkeypatch, record):
    monkeypatch.setenv("UV_CACHE_DIR", "named-cache")
    monkeypatch.setenv("UV_PYTHON_INSTALL_DIR", "named-python")
    monkeypatch.setattr(restoring, "find_uv", lambda _root: None)
    if record is not None:
        (tmp_path / ".localm-install.json").write_text(record, encoding="utf-8")
    for env in _environments(tmp_path):
        assert env["UV_CACHE_DIR"] == str(tmp_path / ".cache")
        assert env["UV_PYTHON_INSTALL_DIR"] == "named-python"
    (tmp_path / ".python").mkdir()
    for env in _environments(tmp_path):
        assert env["UV_PYTHON_INSTALL_DIR"] == str(tmp_path / ".python")


def _packages(folder: Path, *names: str) -> None:
    """Folders of unpacked packages in *folder*, as site-packages and a uv cache's
    archive entries have them."""
    for name in names:
        info = folder / f"{name}-1.0.dist-info"
        info.mkdir(parents=True)
        (info / "METADATA").write_text(f"Name: {name}\nVersion: 1.0\n", encoding="utf-8")


@pytest.fixture
def places(tmp_path, monkeypatch):
    """An unrecorded install with the packages one and two, and no uv cache anywhere."""
    root, home = tmp_path / "inst", tmp_path / "user"
    _packages(root / ".venv" / "Lib" / "site-packages", "one", "two")
    for key, value in (("USERPROFILE", home), ("HOME", home), ("LOCALAPPDATA", home / "local"),
                       ("XDG_CACHE_HOME", home / "xdg"), ("UV_CACHE_DIR", tmp_path / "named")):
        monkeypatch.setenv(key, str(value))
    monkeypatch.setattr(restoring, "find_uv", lambda _root: None)
    default = (home / "local" / "uv" / "cache") if os.name == "nt" else (home / "xdg" / "uv")
    return root, tmp_path / "named", default


def _chosen(root: Path) -> str:
    return restoring.environment(root)["UV_CACHE_DIR"]


def test_an_unrecorded_install_uses_the_cache_that_holds_its_packages(places):
    root, named, default = places
    assert _chosen(root) == str(root / ".cache"), "no cache holds anything"
    _packages(named / "archive-v0" / "a", "other")
    assert _chosen(root) == str(root / ".cache")
    _packages(default / "archive-v0" / "b", "one")
    assert _chosen(root) == str(default)
    _packages(named / "archive-v0" / "c", "one")
    assert _chosen(root) == str(named), "of equals the one the environment names"
    _packages(default / "archive-v0" / "d", "two")
    assert _chosen(root) == str(default), "the one that holds more"
    _packages(named / "archive-v0" / "e", "two")
    assert _chosen(root) == str(named)
    (root / ".cache" / "tmp").mkdir(parents=True)
    assert _chosen(root) == str(named), "a folder uv has not used is not a cache"
    (root / ".cache" / "archive-v0").mkdir()
    assert _chosen(root) == str(root / ".cache")


def test_a_shared_install_with_no_cache_anywhere_uses_the_folder_uv_names_not_one_inside_it(
        places, monkeypatch):
    root, _named, default = places
    monkeypatch.setattr(restoring, "find_uv", lambda _root: uv.find_uv_bin())
    assert _chosen(root) == str(default)
    assert not str(default).startswith(str(root))
    _record(root, runtime_contained=True)
    assert _chosen(root) == str(root / ".cache"), "a self-contained install keeps its own"


def test_a_recorded_cache_on_a_drive_that_is_gone_is_skipped_and_said(
        places, tmp_path, capsys):
    root, _named, _default = places
    gone = str(Path(tmp_path.anchor or "/") / "no-such-folder-localm" / "deeper" / "cache")
    root.mkdir(parents=True, exist_ok=True)
    _record(root, uv_cache_dir=gone)
    assert _chosen(root) == str(root / ".cache")
    assert gone in capsys.readouterr().err
    made = tmp_path / "parent-there" / "cache"
    made.parent.mkdir()
    _record(root, uv_cache_dir=str(made))
    assert _chosen(root) == str(made), "a folder uv can make is used"
    _record(root, uv_cache_dir=gone, cache_dir=str(made))
    assert _chosen(root) == str(made), "the older field is tried when the newer one is gone"


def test_the_cache_an_update_used_is_recorded_when_none_is(tmp_path):
    cache = tmp_path / "cache"
    record = tmp_path / ".localm-install.json"

    def noted() -> dict:
        return json.loads(record.read_text(encoding="utf-8"))

    _record(tmp_path, venv="kept")
    restoring.note_cache(tmp_path, str(cache))
    assert "uv_cache_dir" not in noted(), "uv has not used that folder"
    (cache / "archive-v0").mkdir(parents=True)
    restoring.note_cache(tmp_path, str(cache))
    assert noted() == {"schema": 3, "venv": "kept", "uv_cache_dir": str(cache)}
    for named in ({"uv_cache_dir": "other"}, {"cache_dir": "other"}):
        _record(tmp_path, **named)
        restoring.note_cache(tmp_path, str(cache))
        assert noted() == {"schema": 3, **named}
    record.unlink()
    restoring.note_cache(tmp_path, str(cache))
    assert not record.exists()


def test_only_the_updates_own_uv_calls_ask_for_copies(tmp_path, monkeypatch):
    """The environments of repair, component and runtime installs keep the link mode
    they are given: a reinstall with copies cannot replace a file the running server holds."""
    monkeypatch.delenv("UV_LINK_MODE", raising=False)
    assert "UV_LINK_MODE" not in restoring.environment(tmp_path)
    assert "UV_LINK_MODE" not in updater._deps_env(tmp_path)
    monkeypatch.setenv("UV_LINK_MODE", "hardlink")
    assert updater._deps_env(tmp_path)["UV_LINK_MODE"] == "hardlink"


def test_a_self_contained_install_never_looks_outside_its_folder(places):
    root, named, _default = places
    _packages(named / "archive-v0" / "a", "one", "two")
    _record(root, runtime_contained=True)
    assert _chosen(root) == str(root / ".cache")


def test_an_entry_that_cannot_be_read_does_not_hide_the_rest(places, monkeypatch, capsys):
    root, named, _default = places
    _packages(root / ".venv" / "Lib" / "site-packages", "three")
    for folder, name in (("broken", "other"), ("b", "one"), ("c", "two")):
        _packages(named / "archive-v0" / folder, name)
    listdir = os.listdir

    def refuses(path=".", *args):
        if os.path.basename(str(path)) == "broken":
            raise PermissionError("denied")
        return listdir(path, *args)

    monkeypatch.setattr(restoring.os, "listdir", refuses)
    assert _chosen(root) == str(named)
    assert "could be read: denied" in capsys.readouterr().err


def test_a_recorded_cache_wins_over_one_that_holds_the_packages(places, tmp_path):
    root, named, _default = places
    _packages(named / "archive-v0" / "a", "one", "two")
    _record(root, uv_cache_dir=str(tmp_path / "recorded"))
    assert _chosen(root) == str(tmp_path / "recorded")


def test_the_cache_uvs_settings_name_is_looked_at(places, tmp_path, monkeypatch):
    root, _named, _default = places
    monkeypatch.setattr(restoring, "find_uv", lambda _root: uv.find_uv_bin())
    configured = tmp_path / "configured"
    (root / "uv.toml").write_text(f"cache-dir = '{configured}'\n", encoding="utf-8")
    _packages(configured / "archive-v0" / "a", "one")
    assert _chosen(root) == str(configured)


def test_a_moved_install_uses_the_folders_where_it_is_now(tmp_path):
    before, now = tmp_path / "before", tmp_path / "now"
    now.mkdir()
    _record(now, root=str(before), runtime_contained=True,
            uv_cache_dir=str(before / ".cache"), python_dir=str(before / ".python"))
    env = restoring.environment(now)
    assert env["UV_CACHE_DIR"] == str(now / ".cache")
    assert env["UV_PYTHON_INSTALL_DIR"] == str(now / ".python")
    _record(now, root=str(before), uv_cache_dir=str(tmp_path / "outside"))
    assert restoring.environment(now)["UV_CACHE_DIR"] == str(tmp_path / "outside")


def test_setup_records_the_cache_its_uv_uses_and_uninstall_leaves_it(tmp_path, monkeypatch):
    root, cache = tmp_path / "inst", tmp_path / "shared-cache"
    root.mkdir()
    cache.mkdir()
    monkeypatch.setenv("UV_CACHE_DIR", str(cache))
    monkeypatch.setenv("FORCE_COLOR", "1")
    monkeypatch.setenv("PATH", str(Path(uv.find_uv_bin()).parent) + os.pathsep
                       + os.environ.get("PATH", ""))
    assert install_manifest.main(["record", "--root", str(root), "--venv", str(root / ".venv"),
                                  "--note-uv-cache"]) == 0
    assert install_manifest.load(root)["uv_cache_dir"] == str(cache)
    monkeypatch.setenv("UV_CACHE_DIR", "named-cache")
    assert restoring.environment(root)["UV_CACHE_DIR"] == str(cache)
    said = json.dumps(install_manifest.uninstall(root, dry_run=True), default=str)
    assert json.dumps(str(root))[1:-1] in said
    assert json.dumps(str(cache))[1:-1] not in said


def test_no_cache_is_recorded_while_uv_keeps_none(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("UV_NO_CACHE", "1")
    assert install_manifest.uv_cache_of(tmp_path, uv.find_uv_bin()) == ""
    assert "UV_NO_CACHE" in capsys.readouterr().err
    assert install_manifest.uv_cache_of(tmp_path, uv.find_uv_bin(),
                                        {**os.environ, "UV_NO_CACHE": "0",
                                         "UV_CACHE_DIR": str(tmp_path / "c")}) == str(tmp_path / "c")


def test_setup_run_again_after_a_move_records_the_folders_where_they_are_now(tmp_path):
    before, now = tmp_path / "before", tmp_path / "now"
    now.mkdir()
    _record(now, root=str(before), runtime_contained=True,
            python_dir=str(before / ".python"), uv_cache_dir=str(before / ".cache"))
    install_manifest.record(now, venv=str(now / ".venv"))
    env = restoring.environment(now)
    assert env["UV_PYTHON_INSTALL_DIR"] == str(now / ".python")
    assert env["UV_CACHE_DIR"] == str(now / ".cache")


def test_every_setup_records_the_cache_it_used():
    """Both records the console setups make, and the setup window's last one."""
    for name in ("setup.bat", "setup.sh"):
        text = (REPO / name).read_text(encoding="utf-8").replace("\\\n", " ")
        records = [line for line in text.splitlines()
                   if "install_manifest record" in line and "--venv" in line]
        assert len(records) == 2 and all("--note-uv-cache" in r for r in records), (name, records)
    gui = (REPO / "installer" / "gui.py").read_text(encoding="utf-8")
    assert '"--note-uv-cache"' in gui


def test_the_uv_of_an_update_gets_its_files_as_copies(monkeypatch):
    env = packages._environment({"UV_LINK_MODE": "symlink", "UV_NO_CACHE": "1", "KEPT": "x"})
    assert env["UV_LINK_MODE"] == ("copy" if os.name == "nt" else "symlink")
    assert env["KEPT"] == "x" and "UV_NO_CACHE" not in env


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
