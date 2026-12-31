# SPDX-License-Identifier: AGPL-3.0-or-later
"""``update --repair`` reinstalls a dependency whose native library a running process has
loaded, whatever the install and its venv snapshot are made of, and puts every file back
when the reinstall fails."""

from __future__ import annotations

import ctypes
import importlib.metadata
import json
import os
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import pytest

import localm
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
    run the repair against it with the real uv. Until ``run.release()`` this process has
    alpha's library loaded and its data file mapped."""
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
    holds = [_map_file(site(root) / "alpha" / "data.txt"),
             lambda: ctypes.windll.kernel32.FreeLibrary(ctypes.c_void_p(held._handle))]

    def release() -> None:
        while holds:
            holds.pop()()

    run.release = release
    yield root, run
    release()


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
    assert not list(root.glob("..venv-*")), "the copy of the venv is deleted whole"


def test_a_repair_runs_over_a_leftover_copy_that_holds_a_loaded_file(repair):
    root, run = repair
    venv = root / ".venv"
    snapshot = updater._updates_dir() / updater_parts.REPAIR_SNAPSHOT
    left = uc._venv_copy_path(venv, snapshot, "deps")
    loaded = left / site(root).relative_to(venv) / LIBRARY
    loaded.parent.mkdir(parents=True)
    os.link(site(root) / LIBRARY, loaded)
    note = updater_parts._reinstall_deps(root, runner=run, say=lambda _line: None)
    assert note == "reinstalled localm and its dependencies"
    assert not left.exists()
    run.release()
    assert uc._clear_moved_aside(venv)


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


def test_put_back_aside_moves_back_only_what_is_missing_and_says_what_is_gone(tmp_path):
    venv = tmp_path / ".venv"
    venv.mkdir()
    aside = tmp_path / ".venv.localm-replaced" / "repair-1"
    kept, gone, lost = venv / "kept.pyd", venv / "gone" / "gone.pyd", venv / "lost.pyd"
    aside_kept, aside_gone, aside_lost = aside / "0-kept.pyd", aside / "1-gone.pyd", aside / "2-lost.pyd"
    for path, text in ((kept, "new"), (aside_kept, "old"), (aside_gone, "old")):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    for original, moved in ((kept, aside_kept), (gone, aside_gone), (lost, aside_lost)):
        uc._journal_write(venv, {"move": [str(original), str(moved)]})
    errors = uc.put_back_aside(venv)
    assert kept.read_text() == "old" and gone.read_text() == "old"
    assert [p.read_text() for p in aside.glob("displaced-*-kept.pyd")] == ["new"]
    assert len(errors) == 1 and "lost.pyd" in errors[0] and "is not there" in errors[0]
    assert len(uc.aside_pending(venv)) == 3
    assert uc._clear_moved_aside(venv) is False and aside.is_dir()
    (tmp_path / ".venv.localm-replaced" / uc._JOURNAL).write_text("", encoding="utf-8")
    assert uc.aside_pending(venv) == [] and uc._clear_moved_aside(venv) is True


def test_a_journal_line_cut_off_at_the_end_is_ignored_and_a_damaged_one_is_refused(tmp_path):
    venv = tmp_path / ".venv"
    aside = tmp_path / ".venv.localm-replaced" / "repair-1"
    uc._journal_write(venv, {"move": [str(venv / "a"), str(aside / "0-a")]})
    journal = tmp_path / ".venv.localm-replaced" / uc._JOURNAL
    journal.write_bytes(journal.read_bytes() + b'{"move": ["c"')
    assert uc.aside_pending(venv) == [(str(venv / "a"), str(aside / "0-a"))]
    journal.write_bytes(b'{"move": ["c"\n' + journal.read_bytes())
    with pytest.raises(OSError, match="damaged at line 1"):
        uc.aside_pending(venv)
    assert uc._clear_moved_aside(venv) is False


def test_a_deeply_nested_journal_line_is_a_damaged_line_not_a_crash(tmp_path):
    venv = tmp_path / ".venv"
    aside = tmp_path / ".venv.localm-replaced" / "repair-1"
    uc._journal_write(venv, {"move": [str(venv / "a"), str(aside / "0-a")]})
    journal = tmp_path / ".venv.localm-replaced" / uc._JOURNAL
    nested = b"[" * 200000
    journal.write_bytes(journal.read_bytes() + nested)
    assert len(uc.aside_pending(venv)) == 1
    journal.write_bytes(nested + b"\n" + journal.read_bytes())
    with pytest.raises(OSError, match="damaged at line 1"):
        uc.aside_pending(venv)


def test_a_journal_that_names_files_outside_the_venv_or_a_copy_elsewhere_is_refused(tmp_path):
    venv = tmp_path / ".venv"
    aside = tmp_path / ".venv.localm-replaced" / "repair-1"
    for original, moved in ((tmp_path / "outside.txt", aside / "0-x"), (venv / "a", tmp_path / "elsewhere")):
        (tmp_path / ".venv.localm-replaced").mkdir(exist_ok=True)
        journal = tmp_path / ".venv.localm-replaced" / uc._JOURNAL
        journal.write_text(json.dumps({"move": [str(original), str(moved)]}) + "\n", encoding="utf-8")
        with pytest.raises(OSError, match="names a file outside the venv"):
            uc.aside_pending(venv)
        assert uc.put_back_aside(venv) and uc._clear_moved_aside(venv) is False
    for line, said in (({"displaced": str(tmp_path / "elsewhere")}, "outside the aside folder"),
                       ({"tmp": str(tmp_path / "outside.localm-new")}, "not one of the venv"),
                       ({"tmp": str(venv / "python.exe")}, "not one of the venv")):
        journal.write_text(json.dumps(line) + "\n", encoding="utf-8")
        with pytest.raises(OSError, match=said):
            uc.aside_state(venv)
    journal.write_text(json.dumps({"copy": str(tmp_path / "somewhere" / "..venv-x-deps"), "snapshot": ""}) + "\n",
                       encoding="utf-8")
    with pytest.raises(OSError, match="not beside it"):
        uc.aside_state(venv)
    journal.write_text(json.dumps({"copy": str(uc._venv_copy_path(venv, tmp_path / "repair-venv", "deps")),
                                   "snapshot": str(tmp_path / "someone-elses-folder")}) + "\n", encoding="utf-8")
    with pytest.raises(OSError, match="was not made for"):
        uc.aside_state(venv)
    for original, moved in ((venv, aside / "0-x"), (venv / "a", tmp_path / ".venv.localm-replaced")):
        journal.write_text(json.dumps({"move": [str(original), str(moved)]}) + "\n", encoding="utf-8")
        with pytest.raises(OSError, match="names a file outside the venv"):
            uc.aside_state(venv)


@pytest.mark.parametrize("line", ["whole", "cut off"])
def test_a_move_outside_the_venv_is_refused_in_a_whole_and_in_a_cut_off_line(tmp_path, line):
    venv = tmp_path / "inst" / ".venv"
    venv.mkdir(parents=True)
    outside = tmp_path / "outside"
    outside.mkdir()
    victim, evil = outside / "victim.txt", outside / "evil.txt"
    victim.write_text("mine")
    evil.write_text("not mine")
    text = json.dumps({"move": [str(victim), str(evil)]})
    journal = venv.parent / ".venv.localm-replaced" / uc._JOURNAL
    journal.parent.mkdir()
    journal.write_text(text + "\n" if line == "whole" else text[:-1], encoding="utf-8")
    with pytest.raises(OSError, match="names a file outside the venv"):
        uc.aside_pending(venv)
    assert uc.put_back_aside(venv)
    assert victim.read_text() == "mine" and evil.read_text() == "not mine"


def test_a_snapshot_is_only_discarded_when_its_copy_names_it_back(repair, tmp_path):
    root, _run = repair
    venv = root / ".venv"
    snap = updater._updates_dir() / updater_parts.REPAIR_SNAPSHOT
    uc.snapshot([uc.DEPS], snap, root=root)
    copy = uc._venv_copy_path(venv, snap, "deps")
    assert uc._holds_copy(snap, copy)
    forged = tmp_path / "elsewhere" / updater_parts.REPAIR_SNAPSHOT
    forged.mkdir(parents=True)
    shutil.copy2(snap / uc.STATE_FILE, forged / uc.STATE_FILE)
    assert not uc._holds_copy(forged, copy)


def test_an_undecodable_record_moves_nothing_and_is_named(repair):
    root, _run = repair
    venv = root / ".venv"
    (site(root) / "beta-1.0.dist-info").mkdir()
    (site(root) / "beta-1.0.dist-info" / "METADATA").write_text("Name: beta\nVersion: 1.0\n")
    (site(root) / "beta-1.0.dist-info" / "RECORD").write_bytes(b"\xff\xfe\x00beta.py,,\n")
    before = sorted(p.relative_to(root).as_posix() for p in venv.rglob("*"))
    with pytest.raises(OSError, match="RECORD\\) of beta cannot be read"):
        uc.move_replaced_aside(venv, [("alpha", "1.0", False), ("beta", "1.0", False)])
    assert sorted(p.relative_to(root).as_posix() for p in venv.rglob("*")) == before
    assert not (root / ".venv.localm-replaced").exists()


def test_a_record_that_names_a_file_outside_the_venv_is_refused(repair):
    root, _run = repair
    venv = root / ".venv"
    record = site(root) / "alpha-1.0.dist-info" / "RECORD"
    record.write_text(record.read_text(encoding="utf-8") + "../../../outside.txt,,\n", encoding="utf-8")
    with pytest.raises(OSError, match="lists a file outside the venv"):
        uc.move_replaced_aside(venv, [("alpha", "1.0", False)])
    assert (site(root) / LIBRARY).is_file() and not (root / ".venv.localm-replaced").exists()


def test_a_record_row_for_an_interpreter_is_never_moved(repair):
    root, _run = repair
    venv = root / ".venv"
    record = site(root) / "alpha-1.0.dist-info" / "RECORD"
    record.write_text(record.read_text(encoding="utf-8") + "../../Scripts/python.exe,,\n", encoding="utf-8")
    moved = uc.move_replaced_aside(venv, [("alpha", "1.0", False)])
    assert moved and (venv / "Scripts" / "python.exe").is_file()
    assert uc.put_back_aside(venv) == []


def test_any_error_after_the_first_move_puts_every_file_back(repair, monkeypatch):
    root, _run = repair
    before = sorted(p.relative_to(root).as_posix() for p in (root / ".venv").rglob("*"))
    writes = []
    real = uc._journal_write

    def fails_the_fourth_write(venv, entry):
        writes.append(entry)
        if len(writes) == 4:
            raise ValueError("not an OSError")
        return real(venv, entry)

    monkeypatch.setattr(uc, "_journal_write", fails_the_fourth_write)
    with pytest.raises(LocalmError) as failed:
        updater_parts._reinstall_deps(root, runner=lambda _cmd: 0, say=lambda _m: None)
    assert "previous ones were put back" in str(failed.value)
    assert "ValueError" in failed.value.reason
    monkeypatch.undo()
    assert sorted(p.relative_to(root).as_posix() for p in (root / ".venv").rglob("*")
                  if ".localm-replaced" not in p.as_posix()) == before
    assert not (root / ".venv.localm-replaced" / "journal.jsonl").exists() or uc.aside_pending(root / ".venv") == []
    assert not (root / ".localm-update" / "job.json").exists()


def test_a_package_that_cannot_be_restored_keeps_the_aside_folder_the_snapshot_and_the_record(
        repair, monkeypatch):
    root, _run = repair
    venv = root / ".venv"
    real = uc._link

    def refuses_the_library(src, dst):
        if str(dst).endswith("_uuid.pyd") and "\\.venv\\" in str(dst):
            raise PermissionError("in use")
        return real(src, dst)

    monkeypatch.setattr(uc, "_link", refuses_the_library)
    with pytest.raises(LocalmError) as failed:
        updater_parts._reinstall_deps(root, runner=lambda _cmd: 1, say=lambda _m: None)
    assert "putting the previous ones back failed" in str(failed.value)
    assert ".localm-replaced" in failed.value.reason and "_uuid.pyd" in failed.value.reason
    assert (root / ".venv.localm-replaced").is_dir()
    assert uc.aside_pending(venv)
    assert any(Path(a).is_file() for _o, a in uc.aside_pending(venv))
    assert (updater._updates_dir() / updater_parts.REPAIR_SNAPSHOT).exists()
    assert (root / ".localm-update" / "job.json").is_file()
    monkeypatch.undo()
    assert uc.replay_aside(venv) == [] and (site(root) / LIBRARY).is_file()
    assert imported(root, VERSION) == "1"
    assert not (root / ".venv.localm-replaced").exists()


def test_without_the_kept_copy_the_files_are_only_moved_back_and_that_is_said(repair):
    root, _run = repair
    venv = root / ".venv"
    uc._journal_write(venv, {"dist": "alpha"})
    uc._journal_write(venv, {"copy": str(uc._venv_copy_path(venv, root / "gone", "deps")), "snapshot": ""})
    moved = uc.move_replaced_aside(venv, [("alpha", "1.0", False)])
    assert moved and not (site(root) / LIBRARY).exists()
    (site(root) / LIBRARY).write_bytes(b"half of a new library")
    said = uc.replay_aside(venv)
    assert len(said) == 1 and "kept copy of the environment" in said[0]
    assert (site(root) / LIBRARY).stat().st_size > 100, "a half-written file is replaced by the original"


def test_the_replay_can_be_ended_halfway_and_run_again(repair, monkeypatch):
    root, _run = repair
    venv = root / ".venv"
    snap = updater._updates_dir() / updater_parts.REPAIR_SNAPSHOT
    uc.snapshot([uc.DEPS], snap, root=root)
    uc.aside_note(venv, uc._venv_copy_path(venv, snap, "deps"), snap)
    assert uc.move_replaced_aside(venv, [("alpha", "1.0", False)])
    real, calls = uc._link, []

    def ends_the_second_link(src, dst):
        calls.append(dst)
        if len(calls) == 2:
            raise KeyboardInterrupt
        return real(src, dst)

    monkeypatch.setattr(uc, "_link", ends_the_second_link)
    with pytest.raises(KeyboardInterrupt):
        uc.replay_aside(venv)
    monkeypatch.undo()
    assert uc.aside_open(venv)
    assert uc.replay_aside(venv) == []
    assert uc.aside_pending(venv) == [] and not uc.aside_open(venv)
    assert imported(root, VERSION) == "1"
    assert (site(root) / "alpha" / "data.txt").read_text(encoding="utf-8") == "one\n"


def test_the_installs_own_package_and_path_files_and_pyvenv_cfg_are_never_moved(repair):
    root, _run = repair
    venv = root / ".venv"
    info = site(root) / "localm-0.0.dist-info"
    info.mkdir()
    (info / "METADATA").write_text("Name: localm\nVersion: 0.0\n", encoding="utf-8")
    (site(root) / "_editable_impl_localm.pth").write_text("x", encoding="utf-8")
    (site(root) / "alpha.pth").write_text("x", encoding="utf-8")
    (venv / "Scripts" / "localm.exe").write_bytes(b"MZ")
    (info / "RECORD").write_text("_editable_impl_localm.pth,,\n../../Scripts/localm.exe,,\n",
                                 encoding="utf-8")
    record = site(root) / "alpha-1.0.dist-info" / "RECORD"
    record.write_text(record.read_text(encoding="utf-8")
                      + "alpha.pth,,\n../../pyvenv.cfg,,\n../../Scripts/alpha-run,,\n",
                      encoding="utf-8")
    moved = uc.move_replaced_aside(venv, [("localm", "0.0", False), ("alpha", "1.0", False)])
    names = [Path(o).name for o, _a in moved]
    assert {"_uuid.pyd", "__init__.py", "alpha-run", "localm.exe"} <= set(names)
    assert not set(names) & {"_editable_impl_localm.pth", "alpha.pth", "pyvenv.cfg"}
    for kept in (venv / "Scripts" / "localm.exe", site(root) / "_editable_impl_localm.pth",
                 site(root) / "alpha.pth", venv / "pyvenv.cfg"):
        assert kept.is_file(), kept
    assert (venv / "Scripts" / "localm.exe").read_bytes() == b"MZ"
    assert uc.put_back_aside(venv) == []


ORIGINAL = ((Path(os.environ["SystemRoot"]) / "System32" / "ping.exe").read_bytes()
            if os.name == "nt" else b"")


class Killed(BaseException):
    """What a process that is ended at that point leaves behind: nothing runs after it."""


@pytest.fixture
def own_program(repair):
    """The install's own command program with a kept copy of the venv and the journal
    that names it, as a repair has them before it moves anything."""
    root, _run = repair
    venv = root / ".venv"
    info = site(root) / "localm-0.0.dist-info"
    info.mkdir()
    (info / "METADATA").write_text("Name: localm\nVersion: 0.0\n", encoding="utf-8")
    (info / "RECORD").write_text("../../Scripts/localm.exe,,\n", encoding="utf-8")
    program = venv / "Scripts" / "localm.exe"
    program.write_bytes(ORIGINAL)
    snap = updater._updates_dir() / updater_parts.REPAIR_SNAPSHOT
    uc.snapshot([uc.DEPS], snap, root=root)
    uc.aside_note(venv, uc._venv_copy_path(venv, snap, "deps"), snap)
    return venv, program


@pytest.mark.parametrize("ended", ["killed", "failing"])
@pytest.mark.parametrize("at", ["during the copy", "after the copy", "after the move", "after the replace"])
def test_the_replacement_of_a_command_program_ends_whole_at_every_step(
        own_program, monkeypatch, at, ended):
    venv, program = own_program
    real_replace, replaces = os.replace, []

    def replace(src, dst):
        replaces.append(src)
        if len(replaces) == 1 and at == "after the copy":
            raise Killed
        if len(replaces) == 2 and at == "after the move":
            raise Killed
        real_replace(src, dst)
        if len(replaces) == 2 and at == "after the replace":
            raise Killed

    def copyfileobj(a, b, *args):
        b.write(a.read(100))
        raise Killed

    monkeypatch.setattr(uc.os, "replace", replace)
    if at == "during the copy":
        monkeypatch.setattr(uc.shutil, "copyfileobj", copyfileobj)
    if ended == "killed":
        monkeypatch.setattr(uc, "put_back_aside", lambda _venv: [])
    with pytest.raises(Killed):
        uc.move_replaced_aside(venv, [("localm", "0.0", False)])
    monkeypatch.undo()
    assert uc.replay_aside(venv) == []
    assert program.read_bytes() == ORIGINAL
    assert not list(program.parent.glob("*.localm-new"))
    assert not uc.aside_open(venv)
    assert not (venv.parent / ".venv.localm-replaced").exists()


def _run(program):
    return subprocess.Popen([str(program), "-n", "60", "127.0.0.1"], stdout=subprocess.DEVNULL,
                            creationflags=subprocess.CREATE_NO_WINDOW)


@pytest.mark.parametrize("kept_copy", [True, False])
@pytest.mark.parametrize("present", ["same bytes", "other bytes"])
def test_a_start_through_the_copy_does_not_stop_the_put_back(own_program, present, kept_copy):
    venv, program = own_program
    uc.move_replaced_aside(venv, [("localm", "0.0", False)])
    if present == "other bytes":
        program.unlink()
        program.write_bytes(ORIGINAL + b"\0")
    running = _run(program)
    at_the_name = os.stat(program).st_ino
    try:
        if not kept_copy:
            shutil.rmtree(uc.aside_state(venv)["copy"])
        said = uc.replay_aside(venv)
        assert [e for e in said if "kept copy" not in e] == [], said
        assert uc.aside_pending(venv) == []
        assert program.read_bytes() == ORIGINAL
        if present == "same bytes" and not kept_copy:
            assert os.stat(program).st_ino == at_the_name, "a file with the original's bytes stays"
        assert not uc.aside_open(venv)
        assert not list(program.parent.glob("*.localm-new"))
    finally:
        running.kill()
        running.wait()


def test_a_temporary_copy_that_cannot_be_deleted_does_not_keep_the_journal_open(own_program, monkeypatch):
    venv, program = own_program
    uc.move_replaced_aside(venv, [("localm", "0.0", False)])
    tmp = program.with_name(program.name + uc._TMP_SUFFIX)
    tmp.write_bytes(b"left")
    uc._journal_write(venv, {"tmp": str(tmp)})
    real = os.unlink

    def unlink(path, *a, **k):
        if str(path).endswith(uc._TMP_SUFFIX) or str(path).endswith(uc._TMP_SUFFIX + "\\"):
            raise PermissionError(5, "held by a scanner")
        return real(path, *a, **k)

    monkeypatch.setattr(uc.os, "unlink", unlink)
    assert uc.put_back_aside(venv) == []
    monkeypatch.undo()
    assert not uc.aside_open(venv)
    assert program.read_bytes() == ORIGINAL


def test_a_repair_run_while_its_command_program_runs_leaves_no_copy_of_the_venv(repair):
    root, run = repair
    venv = root / ".venv"
    info = site(root) / "localm-0.0.dist-info"
    info.mkdir()
    (info / "METADATA").write_text("Name: localm\nVersion: 0.0\n", encoding="utf-8")
    (info / "RECORD").write_text("localm-0.0.dist-info/METADATA,,\nlocalm-0.0.dist-info/RECORD,,\n"
                                 "../../Scripts/localm.exe,,\n", encoding="utf-8")
    program = venv / "Scripts" / "localm.exe"
    program.write_bytes(ORIGINAL)
    folder = venv.parent / ".venv.localm-replaced"
    running = _run(program)
    try:
        note = updater_parts._reinstall_deps(root, runner=run, say=lambda _line: None)
        assert note == "reinstalled localm and its dependencies"
        assert not list(root.glob("..venv-*")), "the copy of the venv is deleted whole"
        assert folder.is_dir(), "the running program's file waits in the aside folder"
        assert not uc.aside_open(venv)
    finally:
        running.kill()
        running.wait()
    run.release()
    assert uc.replay_aside(venv) == []
    assert not folder.exists(), sorted(p.name for p in folder.rglob("*"))


def test_the_command_program_a_process_started_from_can_be_replaced_while_it_runs(tmp_path, monkeypatch):
    scripts = tmp_path / "Scripts"
    scripts.mkdir()
    program = scripts / "localm.exe"
    with zipfile.ZipFile(program, "w") as z:
        z.writestr("__main__.py", "")
    monkeypatch.setattr(sys, "executable", str(scripts / "python.exe"))
    monkeypatch.setattr(sys, "path", [str(program), *sys.path])
    list(importlib.metadata.distributions())
    with pytest.raises(PermissionError):
        os.replace(program, scripts / "moved.exe")
    localm._release_launcher()
    assert str(program) not in sys.path
    os.replace(program, scripts / "moved.exe")


def test_a_command_program_that_is_running_can_be_deleted_by_uv_after_the_move(repair):
    root, _run = repair
    venv = root / ".venv"
    info = site(root) / "localm-0.0.dist-info"
    info.mkdir()
    (info / "METADATA").write_text("Name: localm\nVersion: 0.0\n", encoding="utf-8")
    (info / "RECORD").write_text("../../Scripts/localm.exe,,\n", encoding="utf-8")
    program = venv / "Scripts" / "localm.exe"
    shutil.copy2(Path(os.environ["SystemRoot"]) / "System32" / "ping.exe", program)
    running = subprocess.Popen([str(program), "-n", "60", "127.0.0.1"], stdout=subprocess.DEVNULL,
                               creationflags=subprocess.CREATE_NO_WINDOW)
    try:
        with pytest.raises(PermissionError):
            program.unlink()
        uc.move_replaced_aside(venv, [("localm", "0.0", False)])
        assert program.is_file()
        program.unlink()
        assert not program.exists()
    finally:
        running.kill()
        running.wait()


def test_a_cut_off_last_line_is_read_as_far_as_it_goes_and_unnamed_files_are_refused(tmp_path):
    venv = tmp_path / ".venv"
    aside = tmp_path / ".venv.localm-replaced" / "repair-1"
    uc._journal_write(venv, {"move": [str(venv / "a"), str(aside / "0-a")]})
    journal = tmp_path / ".venv.localm-replaced" / uc._JOURNAL
    both = json.dumps({"move": [str(venv / "b"), str(aside / "1-b")]})
    journal.write_bytes(journal.read_bytes() + both[:-1].encode("utf-8"))
    assert [Path(o).name for o, _a in uc.aside_pending(venv)] == ["a", "b"]
    journal.write_bytes(journal.read_bytes().rsplit(b"\n", 1)[0] + b"\n" + both[:20].encode("utf-8"))
    assert [Path(o).name for o, _a in uc.aside_pending(venv)] == ["a"]
    stray = aside / "9-c"
    stray.parent.mkdir(parents=True, exist_ok=True)
    stray.write_text("moved by the cut move")
    (venv).mkdir()
    (aside / "0-a").write_text("a")
    errors = uc.put_back_aside(venv)
    assert any("the journal does not name" in e and "9-c" in e for e in errors)
    assert uc._clear_moved_aside(venv) is False


KILLED = r"""
import os, sys, time
from pathlib import Path
from localm import _apply_update as au, updater, updater_parts
root, UV, flag, sync = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]), sys.argv[4:]
au.post_swap_command = lambda klass, backend=None, uv=None: [UV, *sync]
updater._uv_for_deps = lambda target: UV
updater._require_deps_source = lambda tree: None
updater._deps_env = lambda target: dict(os.environ)


def runner(cmd):
    if os.environ.get("HALFWAY"):
        import shutil
        site = root / ".venv" / "Lib" / "site-packages"
        if os.environ["HALFWAY"] == "uninstalled":
            shutil.rmtree(site / "alpha-1.0.dist-info")
        (site / "alpha" / "new.py").write_text("x = 2\n")
        (site / "alpha" / "data.txt").write_text("two\n")
    flag.write_text("moved")
    time.sleep(600)


updater_parts._reinstall_deps(root, runner=runner, say=lambda m: None)
"""


def test_a_repair_killed_after_the_move_is_put_back_by_the_next_start_and_repairs_again(
        repair, world, tmp_path):
    root, run = repair
    venv = root / ".venv"
    mechanism = Path(updater.__file__).resolve().parent / "update_mechanism"
    flag = tmp_path / "moved.flag"
    env = {**world.env, "LOCALM_HOME": str(tmp_path / "home")}
    child = subprocess.Popen(
        [sys.executable, "-c", KILLED, str(root), str(world.uv), str(flag), *SYNC],
        env=env, cwd=str(Path(updater.__file__).resolve().parents[1]),
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(600):
            if flag.exists() or child.poll() is not None:
                break
            time.sleep(0.2)
        assert flag.exists(), "the repair never reached uv"
        assert not (site(root) / LIBRARY).exists()
        assert uc.aside_pending(venv)
        assert (root / ".localm-update" / "job.json").is_file()
    finally:
        child.kill()
        child.wait()
    start = subprocess.run([sys.executable, "-I", "-S", str(mechanism), "restore", str(root)],
                           capture_output=True, text=True)
    assert start.returncode == 0, start.stderr
    assert "packages are as they were before it" in start.stderr
    assert (site(root) / LIBRARY).is_file() and (site(root) / "alpha" / "data.txt").is_file()
    assert uc.aside_pending(venv) == []
    assert not (root / ".localm-update" / "job.json").exists()
    assert imported(root, VERSION) == "1"
    said: list = []
    assert updater_parts._reinstall_deps(root, runner=run, say=said.append) == (
        "reinstalled localm and its dependencies")
    assert imported(root, VERSION) == "2"
    # What this process still has loaded or mapped waits for a later repair; nothing else.
    assert not uc.aside_open(venv)
    left = {p.name.split("-", 1)[-1] for p in (root / ".venv.localm-replaced").rglob("*") if p.is_file()}
    assert left <= {Path(LIBRARY).name, "data.txt"}
    assert not (root / ".localm-update" / "job.json").exists()


def _record_problems(root: Path) -> list:
    """What differs between the files of alpha 1.0 and the hashes its RECORD states."""
    import base64
    import csv
    import hashlib
    problems = []
    record = site(root) / "alpha-1.0.dist-info" / "RECORD"
    if not record.is_file():
        return ["alpha-1.0.dist-info/RECORD is missing"]
    with open(record, encoding="utf-8", newline="") as fh:
        for row in csv.reader(fh):
            if not row or row[0].endswith("RECORD") or ".." in row[0] or "__pycache__" in row[0]:
                continue
            path = site(root) / row[0]
            if not path.is_file():
                problems.append(f"{row[0]} is missing")
            elif row[1]:
                digest = base64.urlsafe_b64encode(hashlib.sha256(path.read_bytes()).digest())
                if f"sha256={digest.rstrip(b'=').decode()}" != row[1]:
                    problems.append(f"{row[0]} differs")
    return problems


@pytest.mark.parametrize("halfway", ["uninstalled", "same dist-info kept"])
def test_a_repair_killed_with_uv_halfway_leaves_every_package_all_old_by_its_record(
        repair, world, tmp_path, halfway):
    root, _run = repair
    mechanism = Path(updater.__file__).resolve().parent / "update_mechanism"
    flag = tmp_path / "moved.flag"
    env = {**world.env, "LOCALM_HOME": str(tmp_path / "home"), "HALFWAY": halfway}
    child = subprocess.Popen(
        [sys.executable, "-c", KILLED, str(root), str(world.uv), str(flag), *SYNC],
        env=env, cwd=str(Path(updater.__file__).resolve().parents[1]),
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(600):
            if flag.exists() or child.poll() is not None:
                break
            time.sleep(0.2)
        assert flag.exists(), "the repair never reached uv"
        assert (site(root) / "alpha" / "new.py").is_file()
        assert (site(root) / "alpha-1.0.dist-info").exists() == (halfway != "uninstalled")
    finally:
        child.kill()
        child.wait()
    start = subprocess.run([sys.executable, "-I", "-S", str(mechanism), "restore", str(root)],
                           capture_output=True, text=True)
    assert start.returncode == 0, start.stderr
    assert _record_problems(root) == []
    assert not (site(root) / "alpha" / "new.py").exists()
    assert (site(root) / "alpha" / "old.py").is_file()
    assert (site(root) / "alpha" / "data.txt").read_text(encoding="utf-8") == "one\n"
    assert imported(root, VERSION) == "1"
    assert not (root / ".localm-update" / "job.json").exists()
    assert not (updater._updates_dir() / updater_parts.REPAIR_SNAPSHOT).exists()
