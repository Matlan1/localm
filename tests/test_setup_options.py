# SPDX-License-Identifier: AGPL-3.0-or-later
"""Every setup way answers --help and refuses an option it does not know, changing nothing.

Each real script runs alone in a bare folder. ``LOCALM_SETUP_ABORT_AFTER`` stops a console setup
that starts an install after its first step, and the graphical launchers find no display (POSIX)
or a stand-in uv that does nothing (Windows).
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from tests._bash import bash_env, find_bash

ROOT = Path(__file__).resolve().parents[1]
_BASH = find_bash()
_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def _env(**extra) -> dict:
    env = dict(os.environ, LOCALM_SETUP_ABORT_AFTER="portable-choice", **extra)
    for name in ("DISPLAY", "WAYLAND_DISPLAY", "LOCALM_GATE"):
        env.pop(name, None)
    return env


def _alone(tmp_path: Path, script: str) -> Path:
    folder = tmp_path / "clone"
    folder.mkdir()
    shutil.copy(ROOT / script, folder / script)
    return folder


def _files(folder: Path) -> list:
    return sorted(p.relative_to(folder).as_posix() for p in folder.rglob("*"))


def _run(command: list, folder: Path, env: dict):
    return subprocess.run(command, cwd=str(folder), env=env, stdin=subprocess.DEVNULL,
                          capture_output=True, text=True, errors="replace", timeout=120,
                          creationflags=_NO_WINDOW)


def _answered(r, folder, before, said, *, code):
    out = r.stdout + r.stderr
    assert r.returncode == code, out
    assert said in out, out
    assert _files(folder) == before, out


_SH = pytest.mark.skipif(_BASH is None, reason="needs bash (on Windows, Git for Windows' bash)")
_BAT = pytest.mark.skipif(sys.platform != "win32", reason="runs a batch file")


@_SH
@pytest.mark.parametrize("script", ["setup.sh", "setup-gui.sh"])
@pytest.mark.parametrize("args, code, said", [
    (["--help"], 0, "Usage: bash"),
    (["-h"], 0, "Usage: bash"),
    (["--yes", "--help"], 0, "Usage: bash"),
    (["--no-such-option"], 1, 'does not know the option "--no-such-option", so it changed nothing'),
    (["", "--no-such-option"], 1, 'does not know the option "--no-such-option", so it changed nothing'),
], ids=["help", "h", "help among others", "unknown", "unknown after an empty one"])
def test_a_shell_setup_answers_and_changes_nothing(tmp_path, script, args, code, said):
    if script == "setup-gui.sh" and "--yes" in args:
        args = ["--help"]
    folder = _alone(tmp_path, script)
    before = _files(folder)
    r = _run([_BASH, script, *args], folder, bash_env(_env()))
    _answered(r, folder, before, said, code=code)


@_BAT
@pytest.mark.parametrize("script", ["setup.bat", "setup-gui.bat"])
@pytest.mark.parametrize("args, code, said", [
    (["--help"], 0, "Usage: setup"),
    (["-h"], 0, "Usage: setup"),
    (["/?"], 0, "Usage: setup"),
    (["--no-such-option"], 1, 'does not know the option "--no-such-option", so it changed nothing'),
    (["", "--no-such-option"], 1, 'does not know the option "--no-such-option", so it changed nothing'),
], ids=["help", "h", "question mark", "unknown", "unknown after an empty one"])
def test_a_batch_setup_answers_and_changes_nothing(tmp_path, script, args, code, said):
    folder = _alone(tmp_path, script)
    (folder / ".uv").mkdir()
    shutil.copy(Path(os.environ["SystemRoot"]) / "System32" / "whoami.exe", folder / ".uv" / "uv.exe")
    before = _files(folder)
    r = _run([os.environ.get("COMSPEC", "cmd.exe"), "/d", "/c", ".\\" + script, *args], folder,
             _env(LOCALM_SETUP_GUI_INPLACE="1"))
    _answered(r, folder, before, said, code=code)


@pytest.mark.parametrize("args, code, said", [
    (["--help"], 0, "Usage: python installer/gui.py"),
    (["-h"], 0, "Usage: python installer/gui.py"),
    (["--no-such-option"], 1, 'does not know the option "--no-such-option", so it changed nothing'),
], ids=["help", "h", "unknown"])
def test_the_setup_window_program_answers_without_opening_a_window(args, code, said):
    r = _run([sys.executable, str(ROOT / "installer" / "gui.py"), *args], ROOT, _env())
    out = r.stdout + r.stderr
    assert r.returncode == code, out
    assert said in out, out
