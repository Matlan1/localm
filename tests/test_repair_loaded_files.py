# SPDX-License-Identifier: AGPL-3.0-or-later
"""``update --repair`` reinstalls a dependency whose native library a running process has
loaded, whatever the install and its venv snapshot are made of, and puts every file back
when the reinstall fails."""

from __future__ import annotations

import ctypes
import os
import shutil
import subprocess
from pathlib import Path

import pytest

from localm import _apply_update as au
from localm import updater, updater_components as uc, updater_parts
from localm.bugreport import LocalmError
from tests import test_update_mechanism_packages as tp
from tests.test_update_mechanism_packages import LIBRARY, imported, site, windows_only

world = tp.world
pytestmark = windows_only
SYNC = [*tp.SYNC, "--offline", "--no-install-project"]
VERSION = "import alpha; print(alpha.V)"


def _map_file(path: Path):
    """Map *path* into this process the way a program that reads a data file through
    memory does (the file handle is closed, the mapping stays; the file can then be moved
    but not deleted). Returns the function that unmaps it."""
    k32 = ctypes.windll.kernel32
    for name in ("CreateFileW", "CreateFileMappingW", "MapViewOfFile"):
        getattr(k32, name).restype = ctypes.c_void_p
    k32.CloseHandle.argtypes = [ctypes.c_void_p]
    k32.UnmapViewOfFile.argtypes = [ctypes.c_void_p]
    k32.CreateFileMappingW.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32,
                                       ctypes.c_uint32, ctypes.c_uint32, ctypes.c_wchar_p]
    k32.MapViewOfFile.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32,
                                  ctypes.c_uint32, ctypes.c_size_t]
    k32.CreateFileW.argtypes = [ctypes.c_wchar_p, ctypes.c_uint32, ctypes.c_uint32,
                                ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32,
                                ctypes.c_void_p]
    handle = k32.CreateFileW(str(path), 0x80000000, 7, None, 3, 0, None)
    assert handle not in (None, ctypes.c_void_p(-1).value), "the file could not be opened"
    mapping = k32.CreateFileMappingW(handle, None, 2, 0, 0, None)
    view = k32.MapViewOfFile(mapping, 4, 0, 0, 0)
    k32.CloseHandle(mapping)
    k32.CloseHandle(handle)
    assert view, "the file could not be mapped"

    def unmap() -> None:
        k32.UnmapViewOfFile(view)
    return unmap


@pytest.fixture
def repair(world, tmp_path, monkeypatch):
    """An install made of copies with alpha 1.0 whose lock wants alpha 2.0, and a way to
    run the repair against it with the real uv."""
    world.env["UV_LINK_MODE"] = "copy"
    root = world.install(tmp_path / "inst", ["alpha==1.0"])
    world.env.pop("UV_LINK_MODE")
    world.lock(root, ["alpha==2.0"])
    monkeypatch.setenv("LOCALM_HOME", str(tmp_path / "home"))
    monkeypatch.setattr(au, "post_swap_command", lambda klass, backend=None, uv=None: [uv, *SYNC])
    monkeypatch.setattr(updater, "_uv_for_deps", lambda target: world.uv)
    monkeypatch.setattr(updater, "_require_deps_source", lambda tree: None)
    monkeypatch.setattr(updater, "_deps_env", lambda target: dict(world.env))

    def run(cmd) -> int:
        return subprocess.run([str(c) for c in cmd], cwd=str(root), env=world.env,
                              capture_output=True, text=True).returncode

    held = ctypes.WinDLL(str(site(root) / LIBRARY))
    unmap = _map_file(site(root) / "alpha" / "data.txt")
    yield root, run
    unmap()
    ctypes.windll.kernel32.FreeLibrary(ctypes.c_void_p(held._handle))


@pytest.mark.parametrize("snapshot", ["hard links", "copies"])
def test_repair_replaces_a_package_a_running_process_has_loaded(repair, monkeypatch, snapshot):
    root, run = repair
    if snapshot == "copies":
        monkeypatch.setattr(uc, "_link", shutil.copy2)
    said: list = []
    note = updater_parts._reinstall_deps(root, runner=run, say=said.append)
    assert note == "reinstalled localm and its dependencies"
    assert imported(root, VERSION) == "2"
    assert (site(root) / "alpha" / "data.txt").read_text(encoding="utf-8") == "two\n"


def test_repair_puts_every_moved_file_back_when_uv_changes_nothing_and_fails(
        repair, monkeypatch):
    root, _run = repair
    monkeypatch.setattr(uc, "_link", shutil.copy2)
    before = sorted(p.relative_to(root).as_posix() for p in (root / ".venv").rglob("*"))
    assert not (root / ".venv.localm-replaced").exists()
    with pytest.raises(LocalmError) as failed:
        updater_parts._reinstall_deps(root, runner=lambda _cmd: 1, say=lambda _m: None)
    assert "previous ones were put back" in str(failed.value)
    assert sorted(p.relative_to(root).as_posix() for p in (root / ".venv").rglob("*")) == before
    assert (site(root) / LIBRARY).is_file()
    assert (site(root) / "alpha" / "__init__.py").is_file()
    assert any(p.startswith(".venv/Scripts/alpha-run") for p in before)
    assert imported(root, VERSION) == "1"


def test_a_skipped_dry_run_is_said_and_the_reinstall_still_runs(repair, monkeypatch):
    root, run = repair
    real = subprocess.run

    def refuses_the_dry_run(argv, *args, **kw):
        if "--dry-run" in argv:
            return subprocess.CompletedProcess(argv, 2, "", "error: no")
        return real(argv, *args, **kw)

    monkeypatch.setattr(updater_parts.subprocess, "run", refuses_the_dry_run)
    said: list = []
    updater_parts._reinstall_deps(root, runner=run, say=said.append)
    assert any("Could not tell which packages uv replaces" in line for line in said), said
    assert imported(root, VERSION) == "2"


def test_a_file_that_cannot_be_moved_leaves_every_file_where_it_was(repair, monkeypatch):
    root, _run = repair
    venv = root / ".venv"
    removed = [("alpha", "1.0", False)]
    real, calls = os.replace, []

    def fails_the_second(src, dst):
        calls.append(src)
        if len(calls) == 2:
            raise PermissionError("in use")
        return real(src, dst)

    monkeypatch.setattr(uc.os, "replace", fails_the_second)
    with pytest.raises(OSError):
        uc.move_replaced_aside(venv, removed)
    monkeypatch.undo()
    assert len(calls) == 3 and calls[2] != calls[0]
    assert (site(root) / LIBRARY).is_file()
    assert (site(root) / "alpha" / "__init__.py").is_file()
    assert sorted(p.name for p in (venv / "Scripts").glob("alpha-run*"))


def test_put_back_aside_moves_back_only_what_is_missing(tmp_path):
    kept, gone = tmp_path / "kept.pyd", tmp_path / "gone" / "gone.pyd"
    aside_kept, aside_gone = tmp_path / "a" / "0-kept.pyd", tmp_path / "a" / "1-gone.pyd"
    aside_kept.parent.mkdir()
    for path, text in ((kept, "new"), (aside_kept, "old"), (aside_gone, "old")):
        path.write_text(text)
    assert uc.put_back_aside([(kept, aside_kept), (gone, aside_gone)]) == []
    assert kept.read_text() == "new" and gone.read_text() == "old"
    assert uc.put_back_aside([(gone, tmp_path / "nowhere")]) == []
