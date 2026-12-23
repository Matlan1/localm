# SPDX-License-Identifier: AGPL-3.0-or-later
"""Every setup stops when ``.venv`` is a file, before uv can follow it to another
environment."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from installer import gui

ROOT = Path(__file__).resolve().parents[1]


def _block(script: str, start: str, end: str) -> str:
    text = (ROOT / script).read_text(encoding="utf-8").replace("\r\n", "\n")
    first = text.index(start)
    return text[first:text.index(end, first) + len(end)]


def test_the_gui_setup_stops_on_a_venv_file(tmp_path, monkeypatch):
    (tmp_path / ".venv").write_text("../elsewhere\n", encoding="utf-8")
    monkeypatch.setattr(gui, "ROOT", tmp_path)
    made = []
    monkeypatch.setattr(gui, "create_venv", lambda plan, emit: made.append(plan))
    venv = next(s for s in gui.build_steps(gui.Plan(replace_venv=True)) if s.key == "venv")
    with pytest.raises(gui.StepFailed, match="is a file"):
        venv.run(lambda line: None)
    assert made == []
    assert (tmp_path / ".venv").read_text(encoding="utf-8") == "../elsewhere\n"


@pytest.mark.skipif(sys.platform == "win32" or shutil.which("bash") is None,
                    reason="setup.sh runs on Linux and macOS")
@pytest.mark.parametrize("is_file", [True, False])
def test_setup_sh_stops_only_on_a_venv_file(tmp_path, is_file):
    if is_file:
        (tmp_path / ".venv").write_text("../elsewhere\n", encoding="utf-8")
    else:
        (tmp_path / ".venv").mkdir()
    guard = _block("setup.sh", "if [ -f .venv ]; then", "\nfi\n")
    done = subprocess.run(["bash", "-c", "say() { echo \"$@\"; }\n" + guard + "echo went-on"],
                          cwd=tmp_path, capture_output=True, text=True, timeout=60)
    assert (done.returncode, "went-on" in done.stdout) == ((1, False) if is_file else (0, True))


@pytest.mark.skipif(sys.platform != "win32", reason="cmd.exe only")
@pytest.mark.parametrize("is_file", [True, False])
def test_setup_bat_stops_only_on_a_venv_file(tmp_path, is_file):
    if is_file:
        (tmp_path / ".venv").write_text("../elsewhere\n", encoding="utf-8")
    else:
        (tmp_path / ".venv").mkdir()
    guard = _block("setup.bat", 'if exist ".venv" if not exist ".venv\\" (', "\n)\n")
    script = tmp_path / "guard.bat"
    script.write_text("@echo off\nsetlocal EnableDelayedExpansion\n" + guard + "echo went-on\n",
                      encoding="utf-8", newline="\r\n")
    done = subprocess.run(["cmd", "/d", "/c", str(script)], cwd=tmp_path, input="\n",
                          capture_output=True, text=True, timeout=60,
                          creationflags=subprocess.CREATE_NO_WINDOW)
    assert (done.returncode, "went-on" in done.stdout) == ((1, False) if is_file else (0, True))
    assert ("[!] .venv in this folder is a file" in done.stdout) == is_file


@pytest.mark.parametrize("script, guard", [
    ("setup.sh", "if [ -f .venv ]; then"),
    ("setup.bat", 'if exist ".venv" if not exist ".venv\\" ('),
])
def test_the_guard_comes_before_the_venv_is_made(script, guard):
    text = (ROOT / script).read_text(encoding="utf-8")
    assert text.index(guard) < text.index("venv_create\n" if script.endswith(".bat")
                                          else "\n  create_venv\n")
