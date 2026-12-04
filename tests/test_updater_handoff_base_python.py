# SPDX-License-Identifier: AGPL-3.0-or-later
"""``updater_handoff.base_python``: the interpreter that checks and carries out an
update must be a file that exists, also under the branded LocaLM.exe, where CPython
names a ``sys._base_executable`` (``<base_prefix>/LocaLM.exe``) that is not there."""

from __future__ import annotations

import sys

from localm import _mp_spawn, updater_handoff


def test_an_existing_base_executable_is_used(tmp_path, monkeypatch):
    exe = tmp_path / "python.exe"
    exe.write_bytes(b"")
    monkeypatch.setattr(sys, "_base_executable", str(exe), raising=False)
    assert updater_handoff.base_python() == str(exe)


def test_a_base_executable_that_does_not_exist_gives_the_python_of_the_base_prefix(tmp_path, monkeypatch):
    real = tmp_path / "python.exe"
    real.write_bytes(b"")
    monkeypatch.setattr(sys, "_base_executable", str(tmp_path / "LocaLM.exe"), raising=False)
    monkeypatch.setattr(sys, "base_prefix", str(tmp_path))
    monkeypatch.setattr(sys, "platform", "win32")
    assert _mp_spawn.real_base_python() == real
    assert updater_handoff.base_python() == str(real)


def test_with_no_base_python_to_find_the_recorded_executable_is_returned(tmp_path, monkeypatch):
    missing = str(tmp_path / "LocaLM.exe")
    monkeypatch.setattr(sys, "_base_executable", missing, raising=False)
    monkeypatch.setattr(sys, "base_prefix", str(tmp_path))
    monkeypatch.setattr(sys, "platform", "win32")
    assert updater_handoff.base_python() == missing
