# SPDX-License-Identifier: AGPL-3.0-or-later
"""The setup window's desktop shortcut, made by the real PowerShell and WScript.Shell in a stand-in
Desktop folder whose name is outside the console's code page, then recorded and uninstalled."""
from __future__ import annotations

import os

import pytest

from localm import install_manifest
from test_installer_gui import _load

pytestmark = pytest.mark.skipif(os.name != "nt", reason="Windows shortcuts")

NAMES = ["plain", "O'Brien", "O\u2019Brien", "\u2018a\u201a b\u201b", "Andr\u00e9", "J\u00fcrgen",
         "\u0418\u0432\u0430\u043d", "$(x) `y"]


@pytest.mark.parametrize("name", NAMES)
def test_the_shortcut_is_made_read_back_and_uninstalled(tmp_path, monkeypatch, name):
    gui = _load()
    root = tmp_path / name / "localm"
    desktop = tmp_path / name / "Desktop"
    root.mkdir(parents=True)
    desktop.mkdir()
    monkeypatch.setattr(gui, "ROOT", root)
    monkeypatch.setattr(gui, "_PS_DESKTOP", "$env:LOCALM_TEST_DESKTOP")
    monkeypatch.setenv("LOCALM_TEST_DESKTOP", str(desktop))

    intended = gui.intended_shortcut_path()
    said = []
    written = gui.make_shortcut(gui.Plan(shortcut="launcher"), said.append)

    assert intended == written == str(desktop / "LocaLM.lnk")
    assert (desktop / "LocaLM.lnk").is_file()
    assert install_manifest._mentions_folder(desktop / "LocaLM.lnk", root) is True

    install_manifest.record(root, shortcut=written)
    report = install_manifest.uninstall(root)

    assert not (desktop / "LocaLM.lnk").exists(), report


def test_an_answer_that_is_no_path_is_empty():
    gui = _load()

    assert [gui._printed_path(text) for text in ("", "not base64 !", "  \n")] == ["", "", ""]
