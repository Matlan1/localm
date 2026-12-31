# SPDX-License-Identifier: AGPL-3.0-or-later
"""Setup offers the app window only where its packages have files.

On Linux the window's packages (PyQt6 and its web engine) are built for a certain glibc,
newer on ARM64 than on x64. Where the system's is older, setup says so and goes on with
the browser: installing the packages would end the whole install.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from localm import setup_spec as spec
from tests._bash import bash_env, find_bash
from tests._tk_root import build_tk_root, collect_tk_garbage  # noqa: F401
from tests.test_setup_variants_parity import _gui_module

ROOT = Path(__file__).resolve().parents[1]
NOTE = ("The app window needs glibc 2.39 or newer and this system has 2.35. "
        "LocaLM opens in your browser.")


def _note(machine, version, *, plat="linux", name="glibc", root=ROOT):
    return spec.app_window_refusal(root, plat=plat, machine=machine, libc=(name, version))


def test_an_older_arm_system_is_told_what_the_window_needs():
    assert _note("aarch64", "2.35") == NOTE


@pytest.mark.parametrize("machine, version", [
    ("aarch64", "2.39"), ("aarch64", "2.41"), ("x86_64", "2.34"), ("x86_64", "2.35")])
def test_a_system_the_packages_have_files_for_gets_the_window(machine, version):
    assert _note(machine, version) == ""


def test_other_systems_and_an_unknown_version_are_left_alone(tmp_path):
    assert _note("ARM64", "", plat="win32", name="") == ""
    assert _note("arm64", "", plat="darwin", name="") == ""
    assert _note("aarch64", "", name="") == ""
    assert _note("aarch64", "2.35", root=tmp_path) == ""


def _lock(folder, *files):
    (folder / "pyproject.toml").write_text("[project]\nname = 'x'\n", encoding="utf-8")
    (folder / "uv.lock").write_text("version = 1\n" + "".join(
        f'\n[[package]]\nname = "{name}"\nwheels = [{{ url = "https://example.invalid/{wheel}" }}]\n'
        for name, wheel in files), encoding="utf-8")
    return folder


def test_the_number_comes_from_the_window_packages_of_the_lock(tmp_path):
    root = _lock(tmp_path,
                 ("numpy", "numpy-3-cp312-cp312-manylinux_2_99_aarch64.whl"),
                 ("pyqt6", "pyqt6-7-cp310-abi3-manylinux_2_36_aarch64.whl"),
                 ("pyqt6-qt6", "pyqt6_qt6-7-py3-none-manylinux_2_42_aarch64.whl"),
                 ("pyqt6-sip", "pyqt6_sip-1-cp312-cp312-manylinux_2_17_aarch64.manylinux2014_aarch64.whl"))
    assert "needs glibc 2.42 or newer and this system has 2.41" in _note("aarch64", "2.41", root=root)
    assert _note("aarch64", "2.42", root=root) == ""


def _older_arm(monkeypatch):
    monkeypatch.setattr(spec.sys, "platform", "linux")
    monkeypatch.setattr(spec.platform, "machine", lambda: "aarch64")
    monkeypatch.setattr(spec.platform, "libc_ver", lambda *a: ("glibc", "2.35"))


def test_the_extra_of_the_window_is_left_out_there(tmp_path, monkeypatch, capsys):
    root = _lock(tmp_path, ("pyqt6", "pyqt6-7-cp310-abi3-manylinux_2_39_aarch64.whl"))
    monkeypatch.chdir(root)
    _older_arm(monkeypatch)
    assert spec.extras(True, root) == spec.extras(False, root) == spec.BASE_EXTRAS
    assert spec.main(["extras", "app-window"]) == 0
    assert capsys.readouterr().out.strip() == spec.BASE_EXTRAS
    assert spec.main(["app-window-note"]) == 0
    assert capsys.readouterr().out.strip() == NOTE


def test_an_install_that_has_a_window_is_asked_and_keeps_it(tmp_path, monkeypatch):
    """Its packages are older ones that fit; setup installs no newer ones over them."""
    root = _lock(tmp_path, ("pyqt6", "pyqt6-7-cp310-abi3-manylinux_2_39_aarch64.whl"))
    _older_arm(monkeypatch)
    assert spec.app_window_note(root) == NOTE
    (root / ".venv" / "lib" / "python3.12" / "site-packages" / "webview").mkdir(parents=True)
    assert spec.app_window_note(root) == ""
    assert spec.extras(True, root) == spec.BASE_EXTRAS


def _window_question() -> str:
    text = (ROOT / "setup.sh").read_text(encoding="utf-8")
    begin, end = text.index("WINNOTE="), text.index("# The pip extras come from localm.setup_spec")
    return text[begin:end]


@pytest.mark.skipif(find_bash() is None, reason="no bash on PATH")
@pytest.mark.parametrize("note, yes, answers, picked", [
    (NOTE, "0", "2\nnext\n", "browser next"),
    (NOTE, "1", "next\n", "browser next"),
    ("", "0", "2\nnext\n", "window next"),
    ("", "0", "1\nnext\n", "browser next"),
])
def test_setup_sh_does_not_ask_and_the_answers_after_it_stay_in_place(tmp_path, note, yes, answers, picked):
    stand_in = tmp_path / ".venv" / "bin"
    stand_in.mkdir(parents=True)
    answer = f"printf '%s\\n' '{note}'" if note else ":"
    (stand_in / "python").write_text(
        f'#!/bin/sh\n[ "$*" = "-m localm.setup_spec app-window-note" ] || exit 2\n{answer}\n',
        encoding="utf-8", newline="\n")
    script = (f'set -euo pipefail\nYES={yes}\nsay() {{ printf "%s\\n" "$*"; }}\n'
              'ask_pick() { local a; read -r a; echo "$a"; }\n'
              'chmod +x .venv/bin/python\n' + _window_question()
              + '\nread -r after\n[ -n "$XWIN" ] && kind=window || kind=browser\necho "PICKED $kind $after"\n')
    done = subprocess.run([find_bash(), "-c", script], cwd=tmp_path, input=answers, env=bash_env(),
                          capture_output=True, text=True, encoding="utf-8", timeout=60)
    assert done.returncode == 0, done.stderr
    assert f"PICKED {picked}" in done.stdout
    assert (NOTE in done.stdout) is bool(note)
    assert ("Open localm's GUI as its own app window" in done.stdout) is not bool(note)


@pytest.mark.parametrize("note, state", [(NOTE, "disabled"), ("", "normal")])
def test_the_setup_window_switches_its_box_off_and_says_why(tmp_path, monkeypatch, note, state):
    tk = pytest.importorskip("tkinter")
    from tkinter import filedialog, ttk
    gui = _gui_module(tmp_path, monkeypatch)
    monkeypatch.setattr(gui.spec, "app_window_refusal", lambda root=".", **_: note)
    monkeypatch.setattr(gui.sys, "platform", "linux")
    root = build_tk_root(tk.Tk)
    root.withdraw()
    try:
        w = gui.Wizard(root, tk, ttk, filedialog)
        boxes, texts, todo = [], [], [root]
        while todo:
            item = todo.pop()
            todo += item.winfo_children()
            if item.winfo_class() == "TCheckbutton" and "app window" in str(item.cget("text")):
                boxes.append(str(item.cget("state")))
            elif item.winfo_class() == "TLabel":
                texts.append(str(item.cget("text")))
        w.appwin_var.set(True)
        extras = w.current_plan().extras
    finally:
        root.destroy()
    assert boxes == [state]
    assert (NOTE in texts) is bool(note)
    assert ("desktop" in extras) is not bool(note)
