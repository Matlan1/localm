# SPDX-License-Identifier: AGPL-3.0-or-later
"""Which certificates uv checks a server with: setup asks the system's first and then, once,
uv's own list (UV_SYSTEM_CERTS=false, which means the same in every uv; unset does not); what
localm installs later accepts either (UV_TLS_CA_STORE). The real setup routines run with a
stub uv that notes the setting it was given."""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys

import pytest

from localm import config, selfcmd
from localm.model_manager import model_packages
from localm.plugins.coder import toolchains
from localm.update_mechanism import restoring
from tests import test_setup_gui_uv_choice as window_bat
from tests import test_setup_gui_uv_choice_sh as window_sh
from tests import test_setup_step_retry as retry
from tests._bash import bash_env, find_bash

UNKNOWN = "error: Failed to fetch: https://pypi.org/x\n  cause: invalid peer certificate: UnknownIssuer\n"
EITHER = {"UV_TLS_CA_STORE": "system,bundled"}


def _settings(env: dict) -> dict:
    return {k: v for k, v in env.items() if k.upper() in ("UV_TLS_CA_STORE", "UV_SYSTEM_CERTS")}


@pytest.fixture(autouse=True)
def _nothing_set(monkeypatch):
    for name in ("UV_TLS_CA_STORE", "UV_SYSTEM_CERTS"):
        monkeypatch.delenv(name, raising=False)


# --------------------------------------------------------------------------- #
# What localm installs by itself
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("given, used", [
    ({}, EITHER), ({"UV_SYSTEM_CERTS": ""}, EITHER),
    ({"UV_SYSTEM_CERTS": "false"}, {"UV_SYSTEM_CERTS": "false"}),
    ({"UV_TLS_CA_STORE": "system"}, {"UV_TLS_CA_STORE": "system"})])
def test_every_uv_localm_starts_accepts_either_store_unless_the_person_chose(
        tmp_path, monkeypatch, given, used):
    for name, value in given.items():
        monkeypatch.setenv(name, value)
    base = {"OTHER": "kept", **given}
    assert selfcmd.uv_certificates(base) == {"OTHER": "kept", **used}
    assert base == {"OTHER": "kept", **given}, "the caller's own dict was changed"
    assert _settings(config.contained_pip_env()) == used
    assert _settings(model_packages._run_kwargs()["env"]) == used
    assert _settings(restoring.environment(tmp_path)) == used

    seen = {}

    def run(argv, **kw):
        seen.update(kw["env"])
        return subprocess.CompletedProcess(argv, 1, b"", b"stopped here")

    monkeypatch.setattr(toolchains, "python_install_refusal", lambda: None)
    monkeypatch.setattr(toolchains, "toolchains_home", lambda: tmp_path)
    monkeypatch.setattr("localm.uv_tool.find_uv", lambda root: "uv")
    monkeypatch.setattr(toolchains.subprocess, "run", run)
    with pytest.raises(toolchains.ToolchainError, match="stopped here"):
        toolchains.install_python("3.12")
    assert _settings(seen) == used


# --------------------------------------------------------------------------- #
# Setup: the system's first, then uv's own list, once
# --------------------------------------------------------------------------- #

@pytest.fixture
def noting(monkeypatch):
    """The stub uv notes UV_SYSTEM_CERTS at each try of a step; setup has set it to 1."""
    monkeypatch.setenv("UV_SYSTEM_CERTS", "1")
    monkeypatch.setattr(retry, "STUB", retry.STUB.replace(
        "done.append(sys.argv[1:])", 'if sys.argv[1] == "cache":\n    sys.exit(0)\n'
        'done.append([os.environ.get("UV_SYSTEM_CERTS", "unset")])'))


@retry.needs_bash
def test_sh_a_step_tries_uvs_own_list_once(tmp_path, noting):
    _clone, result = retry._run_sh(tmp_path, [[2, UNKNOWN]] * 9, answers="n\n")
    assert "GAVE-UP" in result.stdout, (result.stdout, result.stderr)
    assert retry._calls(tmp_path) == [["1"], ["false"]]


@retry.windows_only
def test_bat_a_step_tries_uvs_own_list_once(tmp_path, noting):
    _clone, result = retry._run_bat(tmp_path, [[2, UNKNOWN]] * 9, answers="n\n")
    assert "GAVE-UP" in result.stdout, (result.stdout, result.stderr)
    assert retry._calls(tmp_path) == [["1"], ["false"]]


@retry.needs_bash
def test_sh_a_later_step_does_not_repeat_what_uvs_own_list_refused(tmp_path, noting, monkeypatch):
    monkeypatch.setenv("UV_SYSTEM_CERTS", "false")
    _clone, result = retry._run_sh(tmp_path, [[2, UNKNOWN]] * 9, answers="n\n")
    assert "GAVE-UP" in result.stdout, (result.stdout, result.stderr)
    assert retry._calls(tmp_path) == [["false"]]


@retry.windows_only
def test_bat_a_later_step_does_not_repeat_what_uvs_own_list_refused(tmp_path, noting, monkeypatch):
    monkeypatch.setenv("UV_SYSTEM_CERTS", "false")
    _clone, result = retry._run_bat(tmp_path, [[2, UNKNOWN]] * 9, answers="n\n")
    assert "GAVE-UP" in result.stdout, (result.stdout, result.stderr)
    assert retry._calls(tmp_path) == [["false"]]


@retry.needs_bash
def test_sh_making_the_environment_tries_uvs_own_list_once(tmp_path, noting):
    clone = retry._clone(tmp_path, [[2, UNKNOWN]] * 9)
    source = (retry.ROOT / "setup.sh").read_text(encoding="utf-8")
    script = ("set -euo pipefail\nYES=1\nPYPREF=\nSTMP=.\nsay() { :; }\nheartbeat_start() { :; }\n"
              "heartbeat_stop() { :; }\nrecord_text() { :; }\nrecord_runtime() { :; }\n"
              "offer_report() { :; }\n" + retry._sh_between(source, "create_venv() {", "\n}\n")
              + "\n}\ncreate_venv\n")
    env = dict(os.environ, PATH=str(tmp_path / "tools") + os.pathsep + os.environ.get("PATH", ""))
    result = subprocess.run([find_bash(), "-c", script], cwd=str(clone), env=bash_env(env),
                            stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=120)
    assert result.returncode == 1, (result.stdout, result.stderr)
    assert retry._calls(tmp_path) == [["1"], ["false"]]


@retry.windows_only
def test_bat_making_the_environment_tries_uvs_own_list_once(tmp_path, noting):
    clone = retry._clone(tmp_path, [[2, UNKNOWN]] * 9)
    text = (retry.ROOT / "setup.bat").read_text(encoding="utf-8", errors="replace")
    block = text[text.index("\n:venv_retry\n"):text.index("\n:venv_show_failure\n")]
    assert block.count("\nuv venv ") == 1
    (clone / "probe.bat").write_text(
        ("@echo off\nsetlocal EnableDelayedExpansion\nset \"STMP=.\"\n"
         + block.replace("\nuv venv ", "\ncall uv venv ")
         + "\n:venv_create_ok\necho MADE\nexit /b 0\n:venv_show_failure\necho SHOWN\nexit /b 0\n"
         ":heartbeat_start\n:heartbeat_stop\nexit /b 0\n").replace("\n", "\r\n"), encoding="utf-8")
    env = dict(os.environ, PATH=str(tmp_path / "tools") + os.pathsep + os.environ.get("PATH", ""))
    result = subprocess.run(["cmd", "/c", str(clone / "probe.bat")], cwd=str(clone), env=env,
                            stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=120,
                            creationflags=subprocess.CREATE_NO_WINDOW)
    assert "SHOWN" in result.stdout, (result.stdout, result.stderr)
    assert retry._calls(tmp_path) == [["1"], ["false"]]


@retry.needs_bash
@pytest.mark.parametrize("codes, certs, code", [("0", ["1"], 0), ("2 0", ["1", "false"], 0),
                                                ("2 2", ["1", "false"], 2), ("1", ["1"], 1)])
def test_sh_opening_the_window_tries_uvs_own_list_once(tmp_path, monkeypatch, codes, certs, code):
    monkeypatch.setattr(window_sh, "_REPORT", window_sh._REPORT.replace(
        "code=0\n", 'code=0\necho "WINDOW-CERTS=${UV_SYSTEM_CERTS:-}"\n', 1))
    _clone, _system, _home, out = window_sh._run(tmp_path, codes=codes)
    assert window_sh._fields(out, "WINDOW-CERTS") == certs, (out.stdout, out.stderr)
    assert out.returncode == code


@retry.windows_only
@pytest.mark.parametrize("codes, certs, code", [("0", ["1"], 0), ("2 0", ["1", "false"], 0),
                                                ("2 2", ["1", "false"], 2), ("1", ["1"], 1)])
def test_bat_opening_the_window_tries_uvs_own_list_once(tmp_path, monkeypatch, codes, certs, code):
    monkeypatch.setattr(window_bat, "_STUB_WINDOW", window_bat._STUB_WINDOW.replace(
        "echo WINDOW-UV=!UVEXE!\r\n", "echo WINDOW-UV=!UVEXE!\r\necho WINDOW-CERTS=!UV_SYSTEM_CERTS!\r\n"))
    _clone, _system, _home, out = window_bat._run(tmp_path, codes=codes)
    assert window_bat._fields(out, "WINDOW-CERTS") == certs, (out.stdout, out.stderr)
    assert out.returncode == code


@retry.windows_only
def test_bat_the_kept_output_of_a_window_that_never_opened_has_both_tries(tmp_path, monkeypatch):
    monkeypatch.setattr(window_bat, "_STUB_WINDOW", window_bat._STUB_WINDOW.replace(
        "echo WINDOW-UV=!UVEXE!\r\n", "echo WINDOW-UV=!UVEXE!\r\necho WINDOW-CERTS=!UV_SYSTEM_CERTS!\r\n"))
    clone, _system, _home, _out = window_bat._run(tmp_path, codes="2 2", hidden=True)
    kept = (clone / ".localm-setup-gui.log").read_text(encoding="utf-8", errors="replace")
    assert "WINDOW-CERTS=1" in kept and "WINDOW-CERTS=false" in kept, kept


def _window(monkeypatch, tmp_path):
    spec = importlib.util.spec_from_file_location("gui_uv_certificates", retry.ROOT / "installer" / "gui.py")
    gui = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "gui_uv_certificates", gui)
    spec.loader.exec_module(gui)
    monkeypatch.setattr(gui, "ROOT", tmp_path)
    return gui


def test_the_window_asks_the_system_first_whatever_it_was_opened_with(tmp_path, monkeypatch):
    monkeypatch.setenv("UV_SYSTEM_CERTS", "false")
    gui = _window(monkeypatch, tmp_path)
    assert gui._env_for(gui.Plan())["UV_SYSTEM_CERTS"] == "1"


def test_localm_started_from_the_window_does_not_keep_setups_choice(tmp_path, monkeypatch):
    monkeypatch.setenv("UV_SYSTEM_CERTS", "1")
    gui = _window(monkeypatch, tmp_path)
    started = []
    monkeypatch.setattr(gui.subprocess, "Popen", lambda argv, **kw: started.append(kw["env"]))
    wizard = gui.Wizard.__new__(gui.Wizard)
    wizard.root = type("Root", (), {"destroy": lambda self: None})()
    wizard._launch()
    assert len(started) == 1 and "UV_SYSTEM_CERTS" not in started[0]
