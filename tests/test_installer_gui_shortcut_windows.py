# SPDX-License-Identifier: AGPL-3.0-or-later
"""The setup window's desktop shortcut, made by the real PowerShell in a stand-in
Desktop folder whose name is outside the console's code page, then recorded and uninstalled."""
from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

import pytest

from localm import install_manifest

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
    monkeypatch.setattr(gui, "_PS_DESKTOP", "$env:LOCALM_TEST_DESKTOP")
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
    monkeypatch.setattr(gui, "_PS_DESKTOP", "$env:LOCALM_TEST_DESKTOP")
    monkeypatch.setenv("LOCALM_TEST_DESKTOP", str(desktop))
    real = gui.subprocess.run

    def failing_save(cmd, **kw):
        return real([*cmd[:-1], cmd[-1].replace("$l.Save();", "Write-Error 'disk full';")], **kw)

    monkeypatch.setattr(gui.subprocess, "run", failing_save)
    said = []

    with pytest.raises(gui.subprocess.CalledProcessError):
        gui.make_shortcut(gui.Plan(shortcut="launcher"), said.append)

    assert (desktop / "LocaLM.lnk").read_bytes() == b"old"
    assert not (desktop / "LocaLM.new.lnk").exists()
    assert said == []


def test_an_answer_that_is_no_path_is_empty():
    gui = _load()

    assert [gui._printed_path(text) for text in ("", "not base64 !", "  \n")] == ["", "", ""]
