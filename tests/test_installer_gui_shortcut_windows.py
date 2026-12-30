# SPDX-License-Identifier: AGPL-3.0-or-later
"""The setup window's desktop shortcut, made by the real PowerShell in a stand-in
Desktop folder whose name is outside the console's code page, then recorded and uninstalled."""
from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from localm import install_manifest, winshortcut

pytestmark = pytest.mark.skipif(os.name != "nt", reason="Windows shortcuts")

NAMES = ["plain", "O'Brien", "O\u2019Brien", "\u2018a\u201a b\u201b", "Andr\u00e9", "J\u00fcrgen",
         "\u0418\u0432\u0430\u043d", "$(x) `y"]


def _load():
    """installer/gui.py as a module of its own."""
    path = Path(__file__).resolve().parents[1] / "installer" / "gui.py"
    spec = importlib.util.spec_from_file_location("localm_installer_gui_shortcut", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize("name", NAMES)
def test_the_shortcut_is_made_read_back_and_uninstalled(tmp_path, monkeypatch, name):
    gui = _load()
    root = tmp_path / name / "localm"
    desktop = tmp_path / name / "Desktop"
    root.mkdir(parents=True)
    desktop.mkdir()
    (root / "localm-launcher.bat").write_text("@echo off\n", encoding="ascii")
    monkeypatch.setattr(gui, "ROOT", root)
    monkeypatch.setattr(winshortcut, "DESKTOP", "$env:LOCALM_TEST_DESKTOP")
    monkeypatch.setenv("LOCALM_TEST_DESKTOP", str(desktop))

    intended = gui.intended_shortcut_path()
    said = []
    written = gui.make_shortcut(gui.Plan(shortcut="launcher"), said.append)

    assert intended == written == str(desktop / "LocaLM.lnk")
    assert (desktop / "LocaLM.lnk").is_file()
    assert install_manifest._mentions_folder(desktop / "LocaLM.lnk", root) is True

    assert not (desktop / "LocaLM.new.lnk").exists()
    gui.make_shortcut(gui.Plan(shortcut="launcher"), said.append)

    install_manifest.record(root, shortcut=written)
    report = install_manifest.uninstall(root)

    assert not (desktop / "LocaLM.lnk").exists(), report


def test_a_step_that_fails_keeps_the_old_shortcut_and_says_so(tmp_path, monkeypatch):
    gui = _load()
    root = tmp_path / "localm"
    desktop = tmp_path / "Desktop"
    root.mkdir()
    desktop.mkdir()
    (desktop / "LocaLM.lnk").write_bytes(b"old")
    monkeypatch.setattr(gui, "ROOT", root)
    monkeypatch.setattr(winshortcut, "DESKTOP", "$env:LOCALM_TEST_DESKTOP")
    monkeypatch.setenv("LOCALM_TEST_DESKTOP", str(desktop))
    real = gui.subprocess.run

    def failing_save(cmd, **kw):
        return real([*cmd[:-1], cmd[-1].replace("$l.Save();", "Write-Error 'disk full';")], **kw)

    monkeypatch.setattr(gui.subprocess, "run", failing_save)
    said = []

    with pytest.raises(gui.StepFailed) as raised:
        gui.make_shortcut(gui.Plan(shortcut="launcher"), said.append)

    assert str(raised.value) == "the desktop shortcut was not made: disk full"
    assert (desktop / "LocaLM.lnk").read_bytes() == b"old"
    assert not (desktop / "LocaLM.new.lnk").exists()
    assert said == []


def _wscript(lnk, script):
    """Run *script* on the shortcut *lnk* as ``$s`` through WScript.Shell, its answer as text."""
    done = subprocess.run(
        ["powershell", "-NoProfile", "-Command",
         f"$s = (New-Object -ComObject WScript.Shell).CreateShortcut($env:T_LNK); {script}"],
        env={**os.environ, "T_LNK": str(lnk)}, check=True, capture_output=True, text=True)
    return done.stdout.strip()


def test_an_existing_shortcut_keeps_its_own_settings_and_takes_the_new_choice(tmp_path, monkeypatch):
    gui = _load()
    root = tmp_path / "localm"
    desktop = tmp_path / "Desktop"
    root.mkdir()
    desktop.mkdir()
    (root / "localm-launcher.bat").write_text("@echo off\n", encoding="ascii")
    lnk = desktop / "LocaLM.lnk"
    _wscript(lnk, "$s.TargetPath = $env:ComSpec; $s.Arguments = 'gui'; $s.Hotkey = 'Ctrl+Alt+L';"
                  " $s.WindowStyle = 7; $s.Save()")
    monkeypatch.setattr(gui, "ROOT", root)
    monkeypatch.setattr(winshortcut, "DESKTOP", "$env:LOCALM_TEST_DESKTOP")
    monkeypatch.setenv("LOCALM_TEST_DESKTOP", str(desktop))

    gui.make_shortcut(gui.Plan(shortcut="launcher"), lambda s: None)

    assert _wscript(lnk, "$s.Hotkey + '|' + $s.WindowStyle + '|' + $s.Arguments") == "Alt+Ctrl+L|7|"
    assert install_manifest._mentions_folder(lnk, root) is True


def test_an_old_shortcut_that_is_no_link_is_made_anew(tmp_path, monkeypatch):
    gui = _load()
    root = tmp_path / "localm"
    desktop = tmp_path / "Desktop"
    root.mkdir()
    desktop.mkdir()
    (root / "localm-launcher.bat").write_text("@echo off\n", encoding="ascii")
    (desktop / "LocaLM.lnk").write_bytes(b"old")
    monkeypatch.setattr(gui, "ROOT", root)
    monkeypatch.setattr(winshortcut, "DESKTOP", "$env:LOCALM_TEST_DESKTOP")
    monkeypatch.setenv("LOCALM_TEST_DESKTOP", str(desktop))

    gui.make_shortcut(gui.Plan(shortcut="launcher"), lambda s: None)

    assert install_manifest._mentions_folder(desktop / "LocaLM.lnk", root) is True


def test_an_answer_that_is_no_path_is_empty():
    assert [winshortcut.printed_text(text) for text in ("", "not base64 !", "  \n")] == ["", "", ""]


@pytest.mark.parametrize("name", ["plain", "\u0418\u0432\u0430\u043d"])
def test_setup_bats_call_journals_makes_and_records_the_shortcut(tmp_path, monkeypatch, capsys, name):
    root = tmp_path / name / "localm"
    desktop = tmp_path / name / "Desktop"
    root.mkdir(parents=True)
    desktop.mkdir()
    (root / "localm-launcher.bat").write_text("@echo off\n", encoding="ascii")
    monkeypatch.setattr(winshortcut, "DESKTOP", "$env:LOCALM_TEST_DESKTOP")
    monkeypatch.setenv("LOCALM_TEST_DESKTOP", str(desktop))
    monkeypatch.chdir(root)

    assert winshortcut.main(["launcher", "--root", "."]) == 0

    assert "Shortcut created: Desktop\\LocaLM.lnk  (opens the launcher)" in capsys.readouterr().out
    assert json.loads((root / ".localm-install.json").read_text(encoding="utf-8"))["shortcut"] == str(
        desktop / "LocaLM.lnk")
    install_manifest.uninstall(root)
    assert not (desktop / "LocaLM.lnk").exists()


def test_setup_bats_call_fails_when_no_shortcut_is_made(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(winshortcut, "DESKTOP", "$env:LOCALM_TEST_DESKTOP")
    monkeypatch.setenv("LOCALM_TEST_DESKTOP", str(tmp_path / "no such folder"))

    assert winshortcut.main(["gui", "--root", str(tmp_path)]) == 1

    out = capsys.readouterr().out
    assert "[!] the desktop shortcut was not made: " in out
    assert "Shortcut created" not in out


def test_setup_bats_shortcut_names_the_folder_as_it_was_typed(tmp_path, monkeypatch):
    import _winapi
    real = tmp_path / "real"
    desktop = tmp_path / "Desktop"
    real.mkdir()
    desktop.mkdir()
    (real / "localm-launcher.bat").write_text("@echo off\n", encoding="ascii")
    typed = tmp_path / "typed"
    _winapi.CreateJunction(str(real), str(typed))
    monkeypatch.setattr(winshortcut, "DESKTOP", "$env:LOCALM_TEST_DESKTOP")
    monkeypatch.setenv("LOCALM_TEST_DESKTOP", str(desktop))

    assert winshortcut.main(["launcher", "--root", str(typed)]) == 0

    target = _wscript(desktop / "LocaLM.lnk", "Write-Output $s.TargetPath")
    assert target == str(typed / "localm-launcher.bat")
