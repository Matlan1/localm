# SPDX-License-Identifier: AGPL-3.0-or-later
"""``update --repair`` reinstalls a dependency whose native library a running process has
loaded, whatever the install and its venv snapshot are made of, and puts every file back
when the reinstall fails."""

from __future__ import annotations

import ctypes
import os
import shutil
import subprocess
import sys
import time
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


def test_put_back_aside_moves_back_only_what_is_missing_and_says_what_is_gone(tmp_path):
    venv = tmp_path / ".venv"
    venv.mkdir()
    aside = tmp_path / ".venv.localm-replaced"
    kept, gone, lost = tmp_path / "kept.pyd", tmp_path / "gone" / "gone.pyd", tmp_path / "lost.pyd"
    aside_kept, aside_gone, aside_lost = aside / "0-kept.pyd", aside / "1-gone.pyd", aside / "2-lost.pyd"
    for path, text in ((kept, "new"), (aside_kept, "old"), (aside_gone, "old")):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    for original, moved in ((kept, aside_kept), (gone, aside_gone), (lost, aside_lost)):
        uc._journal_write(venv, {"move": [str(original), str(moved)]})
    errors = uc.put_back_aside(venv)
    assert kept.read_text() == "new" and gone.read_text() == "old"
    assert len(errors) == 1 and "lost.pyd" in errors[0] and "is not there" in errors[0]
    assert len(uc.aside_pending(venv)) == 3
    assert uc._clear_moved_aside(venv) is False and aside.is_dir()
    uc._journal_write(venv, {"move": [str(tmp_path / "ok.pyd"), str(aside_kept)]})
    (aside / uc._JOURNAL).write_text("", encoding="utf-8")
    assert uc.aside_pending(venv) == [] and uc._clear_moved_aside(venv) is True


def test_a_journal_line_cut_off_at_the_end_is_ignored_and_a_damaged_one_is_refused(tmp_path):
    venv = tmp_path / ".venv"
    uc._journal_write(venv, {"move": ["a", "b"]})
    journal = tmp_path / ".venv.localm-replaced" / uc._JOURNAL
    journal.write_bytes(journal.read_bytes() + b'{"move": ["c"')
    assert uc.aside_pending(venv) == [("a", "b")]
    journal.write_bytes(b'{"move": ["c"\n' + journal.read_bytes())
    with pytest.raises(OSError, match="damaged at line 1"):
        uc.aside_pending(venv)
    assert uc._clear_moved_aside(venv) is False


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

    def fails_the_third_write(venv, entry):
        writes.append(entry)
        if len(writes) == 3:
            raise ValueError("not an OSError")
        return real(venv, entry)

    monkeypatch.setattr(uc, "_journal_write", fails_the_third_write)
    with pytest.raises(LocalmError) as failed:
        updater_parts._reinstall_deps(root, runner=lambda _cmd: 0, say=lambda _m: None)
    assert "previous ones were put back" in str(failed.value)
    assert "ValueError" in failed.value.reason
    monkeypatch.undo()
    assert sorted(p.relative_to(root).as_posix() for p in (root / ".venv").rglob("*")
                  if ".localm-replaced" not in p.as_posix()) == before
    assert not (root / ".venv.localm-replaced" / "journal.jsonl").exists() or uc.aside_pending(root / ".venv") == []
    assert not (root / ".localm-update" / "job.json").exists()


def test_a_file_that_cannot_be_put_back_keeps_the_aside_folder_the_snapshot_and_the_record(
        repair, monkeypatch):
    root, _run = repair
    venv = root / ".venv"
    real = os.replace

    def refuses_the_library(src, dst):
        if ".localm-replaced" in str(src) and str(dst).endswith("_uuid.pyd"):
            raise PermissionError("in use")
        return real(src, dst)

    monkeypatch.setattr(uc.os, "replace", refuses_the_library)
    with pytest.raises(LocalmError) as failed:
        updater_parts._reinstall_deps(root, runner=lambda _cmd: 1, say=lambda _m: None)
    monkeypatch.undo()
    assert "putting the previous ones back failed" in str(failed.value)
    assert ".localm-replaced" in failed.value.reason and "_uuid.pyd" in failed.value.reason
    assert (root / ".venv.localm-replaced").is_dir()
    assert [Path(o).name for o, _a in uc.aside_pending(venv)] == ["_uuid.pyd"]
    assert any(Path(a).is_file() for _o, a in uc.aside_pending(venv))
    assert (updater._updates_dir() / updater_parts.REPAIR_SNAPSHOT).exists()
    assert (root / ".localm-update" / "job.json").is_file()
    assert uc.put_back_aside(venv) == [] and (site(root) / LIBRARY).is_file()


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
    assert "files it moved out of the Python environment are back" in start.stderr
    assert (site(root) / LIBRARY).is_file() and (site(root) / "alpha" / "data.txt").is_file()
    assert uc.aside_pending(venv) == []
    assert not (root / ".localm-update" / "job.json").exists()
    assert imported(root, VERSION) == "1"
    said: list = []
    assert updater_parts._reinstall_deps(root, runner=run, say=said.append) == (
        "reinstalled localm and its dependencies")
    assert imported(root, VERSION) == "2"
    assert not (root / ".venv.localm-replaced").exists()
    assert not (root / ".localm-update" / "job.json").exists()
