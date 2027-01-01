# SPDX-License-Identifier: AGPL-3.0-or-later
"""setup.sh's uv_step, setup.bat's :uv_step and the window's run_uv: what happens
after a uv step fails. The real routines run with a stub uv."""

from __future__ import annotations

import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from tests._bash import bash_env, find_bash
from tests._setup_bat import ask_routine

ROOT = Path(__file__).resolve().parents[1]
UNREACHABLE = ("error: Request failed after 3 retries\n  cause: Failed to fetch: "
               "http://127.0.0.1:9/simple/x/\n  cause: client error (Connect)\n")
BROKE_OFF = ("error: Failed to download `torch==1.0`\n  cause: error decoding response body\n"
             "  cause: end of file before message length reached\n")

STUB = r'''
import json, os, sys
from pathlib import Path
home = Path(__file__).resolve().parent
calls = home / "calls.json"
done = json.loads(calls.read_text()) if calls.exists() else []
done.append(sys.argv[1:])
calls.write_text(json.dumps(done))
if sys.argv[1] == "cache":
    sys.exit(0)
done = [call for call in done if call[0] != "cache"]
plan = json.loads((home / "plan.json").read_text())
code, message = plan[len(done) - 1] if len(done) <= len(plan) else (0, "")
sys.stderr.write(message)
if code:
    # a failed install leaves a package only partly there
    info = Path(".venv/Lib/site-packages/aaa-1.0.dist-info")
    info.mkdir(parents=True, exist_ok=True)
    (info / "METADATA").write_text("Name: aaa\nVersion: 1.0\n")
    (info / "RECORD").write_text("aaa/__init__.py,,9")
sys.exit(code)
'''


def _clone(tmp_path: Path, plan: list) -> Path:
    """A folder holding the real helper and a uv that fails as *plan* says."""
    clone = tmp_path / "clone"
    (clone / "scripts").mkdir(parents=True)
    shutil.copy(ROOT / "scripts" / "setup_failure.py", clone / "scripts")
    tools = tmp_path / "tools"
    tools.mkdir()
    (tools / "stub.py").write_text(STUB, encoding="utf-8")
    (tools / "plan.json").write_text(json.dumps(plan), encoding="utf-8")
    if sys.platform == "win32":
        (tools / "uv.cmd").write_text(f'@"{sys.executable}" "%~dp0stub.py" %*\r\n', encoding="utf-8")
    shim = tools / "uv"
    shim.write_text(f'#!/bin/sh\nexec "{Path(sys.executable).as_posix()}" "$(dirname "$0")/stub.py" "$@"\n',
                    encoding="utf-8", newline="\n")
    shim.chmod(0o755)
    return clone


def _calls(tmp_path: Path) -> list:
    path = tmp_path / "tools" / "calls.json"
    return json.loads(path.read_text()) if path.exists() else []


def _record(clone: Path) -> str:
    path = clone / ".localm-setup-failure.log"
    return path.read_text(encoding="utf-8", errors="replace") if path.exists() else ""


# --------------------------------------------------------------------------- #
# setup.sh
# --------------------------------------------------------------------------- #

def _sh_between(source: str, start: str, end: str) -> str:
    i = source.index(start)
    return source[i:source.index(end, i)]


_SH_ONE_STEP = ('if uv_step "Installing" offer pip install -p .venv thing; then echo WORKED; '
                'else echo GAVE-UP; fi\n')


def _run_sh(tmp_path: Path, plan: list, *, answers: str = "", yes: int = 0, helper: bool = True,
            body: str = _SH_ONE_STEP):
    clone = _clone(tmp_path, plan)
    python = clone / ".venv" / "bin" / "python"
    python.parent.mkdir(parents=True)
    python.write_text(f'#!/bin/sh\nexec "{Path(sys.executable).as_posix()}" "$@"\n',
                      encoding="utf-8", newline="\n")
    python.chmod(0o755)
    if not helper:
        (clone / "scripts" / "setup_failure.py").unlink()
    source = (ROOT / "setup.sh").read_text(encoding="utf-8")
    script = ("set -euo pipefail\n"
              f"YES={yes}\nRESUMING=0\n"
              'say() { printf "%s\\n" "$*"; }\n'
              + _sh_between(source, "ask() {", "ask_pick() {")
              + _sh_between(source, "# ---- a step that fails", "# ---- uninstall")
              + body)
    env = dict(os.environ)
    env["PATH"] = str(tmp_path / "tools") + os.pathsep + env.get("PATH", "")
    # Bytes, so the answers reach bash with the line ends a terminal gives it.
    done = subprocess.run([find_bash(), "-c", script], cwd=str(clone), env=bash_env(env),
                          input=answers.encode(), capture_output=True, timeout=120)
    return clone, subprocess.CompletedProcess(
        done.args, done.returncode, done.stdout.decode("utf-8", "replace"),
        done.stderr.decode("utf-8", "replace"))


needs_bash = pytest.mark.skipif(find_bash() is None, reason="no bash on PATH")
windows_only = pytest.mark.skipif(sys.platform != "win32", reason="cmd.exe only")


@needs_bash
def test_sh_a_step_that_works_runs_once_as_given(tmp_path):
    clone, result = _run_sh(tmp_path, [[0, ""]])
    assert "WORKED" in result.stdout, result.stderr
    assert _calls(tmp_path) == [["pip", "install", "-p", ".venv", "thing"]]
    assert _record(clone) == ""


@needs_bash
def test_sh_a_broken_download_is_tried_again_and_the_half_installed_package_reinstalled(tmp_path):
    clone, result = _run_sh(tmp_path, [[2, BROKE_OFF], [0, ""]])
    assert "WORKED" in result.stdout, (result.stdout, result.stderr)
    assert "The download broke off. Trying once more" in result.stdout
    assert [call[-1] for call in _calls(tmp_path)] == ["thing", "aaa", "--reinstall-package=aaa"]
    assert _calls(tmp_path)[1] == ["cache", "clean", "aaa"]
    assert "missing or damaged, so they are downloaded again: aaa" in result.stdout
    assert "cause: download_broke" in _record(clone)


@needs_bash
@pytest.mark.parametrize("answers, calls, outcome", [("n\n", 1, "GAVE-UP"), ("y\n", 2, "WORKED"),
                                                     ("\n", 2, "WORKED")])
def test_sh_an_unreachable_server_asks_and_enter_means_yes(tmp_path, answers, calls, outcome):
    _clone_dir, result = _run_sh(tmp_path, [[2, UNREACHABLE], [0, ""]], answers=answers)
    assert outcome in result.stdout, (result.stdout, result.stderr)
    assert "Setup cannot reach 127.0.0.1." in result.stdout
    assert len([call for call in _calls(tmp_path) if call[0] != "cache"]) == calls


@needs_bash
def test_sh_an_unknown_failure_is_not_tried_again_on_enter(tmp_path):
    _clone_dir, result = _run_sh(tmp_path, [[2, "error: something new\n"], [0, ""]], answers="\n")
    assert "GAVE-UP" in result.stdout, (result.stdout, result.stderr)
    assert len(_calls(tmp_path)) == 1


@needs_bash
def test_sh_yes_mode_asks_nothing(tmp_path):
    _clone_dir, result = _run_sh(tmp_path, [[2, UNREACHABLE], [0, ""]], yes=1, answers="y\n")
    assert "GAVE-UP" in result.stdout, (result.stdout, result.stderr)
    assert "Try again?" not in result.stdout + result.stderr
    assert len(_calls(tmp_path)) == 1


@needs_bash
@pytest.mark.parametrize("repair, extra", [("", []), ("1", ["--reinstall-package=aaa"])])
def test_sh_half_installed_packages_are_looked_for_only_when_something_can_be_broken(
        tmp_path, monkeypatch, repair, extra):
    info = tmp_path / "clone" / ".venv" / "Lib" / "site-packages" / "aaa-1.0.dist-info"
    info.mkdir(parents=True)
    (info / "METADATA").write_text("Name: aaa\nVersion: 1.0\n", encoding="utf-8")
    (info / "RECORD").write_text("aaa/__init__.py,,9", encoding="utf-8")
    if repair:
        monkeypatch.setenv("LOCALM_SETUP_REPAIR", repair)
    else:
        monkeypatch.delenv("LOCALM_SETUP_REPAIR", raising=False)
    _clone_dir, result = _run_sh(tmp_path, [[0, ""]])
    assert "WORKED" in result.stdout, result.stderr
    assert _calls(tmp_path) == [*([["cache", "clean", "aaa"]] if repair else []),
                                ["pip", "install", "-p", ".venv", "thing", *extra]]
    assert ("downloaded again: aaa" in result.stdout) is bool(repair)


@needs_bash
@pytest.mark.parametrize("present, expected", [([], "unset"), ([".localm-install.json"], "1"),
                                               ([".venv/.localm-venv"], "1"), ([".venv/bin/localm"], "1")])
def test_sh_an_install_again_asks_for_the_repair_scan(tmp_path, present, expected):
    for name in present:
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text("#!/bin/sh\n", encoding="utf-8", newline="\n")
        (tmp_path / name).chmod(0o755)
    source = (ROOT / "setup.sh").read_text(encoding="utf-8")
    block = _sh_between(source, "unset LOCALM_SETUP_REPAIR", "\nfi\n") + "\nfi\n"
    script = "set -euo pipefail\n" + block + 'echo "${LOCALM_SETUP_REPAIR:-unset}"\n'
    result = subprocess.run([find_bash(), "-c", script], cwd=str(tmp_path),
                            env=bash_env({**os.environ, "LOCALM_SETUP_REPAIR": "inherited"}),
                            capture_output=True, text=True, timeout=60)
    assert result.stdout.strip() == expected, result.stderr
    assert "RESUMING=1\n    export LOCALM_SETUP_REPAIR=1\n" in source


@windows_only
@pytest.mark.parametrize("present, expected", [([], "[]"), ([".localm-install.json"], "[1]"),
                                               ([".venv/Scripts/localm.exe"], "[1]")])
def test_bat_an_install_again_asks_for_the_repair_scan(tmp_path, present, expected):
    for name in present:
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_bytes(b"MZ\0\0")     # looked for, never run
    text = (ROOT / "setup.bat").read_text(encoding="utf-8", errors="replace").replace("\r\n", "\n")
    block = _block(text, 'set "HAVEINSTALL=0"', 'if "%HAVEINSTALL%"=="0" goto fresh_install')
    probe = tmp_path / "probe.bat"
    probe.write_text(("@echo off\nsetlocal EnableDelayedExpansion\nset \"LOCALM_SETUP_REPAIR=inherited\"\n"
                      + block + "echo [%LOCALM_SETUP_REPAIR%]\n").replace("\n", "\r\n"), encoding="utf-8")
    result = subprocess.run(["cmd", "/c", str(probe)], cwd=str(tmp_path), capture_output=True, text=True,
                            errors="replace", timeout=60, creationflags=subprocess.CREATE_NO_WINDOW)
    assert result.stdout.strip() == expected, result.stderr
    assert 'if "%RESUMING%"=="1" set "LOCALM_SETUP_REPAIR=1"\n' in text


@pytest.mark.parametrize("resume, present, expected", [
    (None, None, False), ({"exists": True, "started": ["torch"]}, None, True),
    (None, ".localm-install.json", True)])
def test_window_looks_for_half_installed_packages_only_on_a_resume_or_repair(
        tmp_path, monkeypatch, resume, present, expected):
    gui, _calls_, _asked, _shown = _gui(tmp_path, monkeypatch, [], [])
    if present:
        (tmp_path / present).write_text("{}", encoding="utf-8")
    gui.build_steps(gui.Plan(backend="cpu"), resume)
    assert gui._REPAIR["on"] is expected


def test_window_looks_for_them_when_only_the_localm_program_is_there(tmp_path, monkeypatch):
    gui, _calls_, _asked, _shown = _gui(tmp_path, monkeypatch, [], [])
    program = gui.venv_bin(tmp_path) / ("localm.exe" if gui.IS_WINDOWS else "localm")
    program.parent.mkdir(parents=True)
    program.write_bytes(b"MZ\0\0")     # looked for, never run
    gui.build_steps(gui.Plan(backend="cpu"), None)
    assert gui._REPAIR["on"] is True


@needs_bash
def test_sh_without_the_helper_uv_still_runs_and_it_is_said(tmp_path):
    clone, result = _run_sh(tmp_path, [[2, UNREACHABLE]], helper=False, answers="n\n")
    assert "GAVE-UP" in result.stdout, (result.stdout, result.stderr)
    assert len(_calls(tmp_path)) == 1
    assert "This step's output could not be recorded." in _record(clone)


# --------------------------------------------------------------------------- #
# setup.bat
# --------------------------------------------------------------------------- #

_BAT_ONE_STEP = ('set "UVNAME=Installing"\nset "UVHOW=offer"\n'
                 'set "UVARGS=pip install -p .venv thing"\n'
                 "call :uv_step\n"
                 'if "!errorlevel!"=="0" (echo WORKED) else (echo GAVE-UP)\n')


def _run_bat(tmp_path: Path, plan: list, *, answers: str = "", body: str = _BAT_ONE_STEP, **more: str):
    clone = _clone(tmp_path, plan)
    subprocess.run([sys.executable, "-m", "venv", "--without-pip", str(clone / ".venv")], check=True,
                   timeout=120)
    (clone / "stmp").mkdir()
    text = (ROOT / "setup.bat").read_text(encoding="utf-8", errors="replace")
    start = text.index("\n:uv_step\n")
    routines = text[start:text.index("\nrem ====", start)]
    probe = clone / "probe.bat"
    probe.write_text(
        ("@echo off\nsetlocal EnableDelayedExpansion\n"
         'set "STMP=stmp"\n'
         'set "FAILLOG=.localm-setup-failure.log"\n'
         'set "GAVEUP="\n'
         + body +
         "exit /b 0\n"
         + routines + "\n" + ask_routine(text).replace("\r\n", "\n")
         + "\n:flush\nexit /b 0\n").replace("\n", "\r\n"), encoding="utf-8")
    env = dict(os.environ)
    env["PATH"] = str(tmp_path / "tools") + os.pathsep + env.get("PATH", "")
    env.update(more)
    result = subprocess.run(["cmd", "/c", str(probe)], cwd=str(clone), env=env, input=answers,
                            capture_output=True, text=True, errors="replace", timeout=120,
                            creationflags=subprocess.CREATE_NO_WINDOW)
    return clone, result




@windows_only
def test_bat_a_broken_download_is_tried_again_and_the_half_installed_package_reinstalled(tmp_path):
    clone, result = _run_bat(tmp_path, [[2, BROKE_OFF], [0, ""]])
    assert "WORKED" in result.stdout, (result.stdout, result.stderr)
    assert [call[-1] for call in _calls(tmp_path)] == ["thing", "aaa", "--reinstall-package=aaa"]
    assert _calls(tmp_path)[1] == ["cache", "clean", "aaa"]
    assert "missing or damaged, so they are downloaded again: aaa" in result.stdout
    assert "cause: download_broke" in _record(clone)


@windows_only
@pytest.mark.parametrize("answers, calls, outcome", [("n\n", 1, "GAVE-UP"), ("y\n", 2, "WORKED")])
def test_bat_an_unreachable_server_asks(tmp_path, answers, calls, outcome):
    _clone_dir, result = _run_bat(tmp_path, [[2, UNREACHABLE], [0, ""]], answers=answers)
    assert outcome in result.stdout, (result.stdout, result.stderr)
    assert len([call for call in _calls(tmp_path) if call[0] != "cache"]) == calls


@windows_only
def test_bat_a_crashed_uv_is_a_failure(tmp_path):
    clone, result = _run_bat(tmp_path, [[-1073741819, ""]], answers="n\n")
    assert "GAVE-UP" in result.stdout, (result.stdout, result.stderr)
    assert "cause: unknown" in _record(clone)


def test_bat_numeric_errorlevel_tests_follow_only_windows_own_tools():
    """``if errorlevel 1`` takes a crash (a negative exit code) for success, so it
    may follow only where and findstr."""
    lines = [line.strip() for line in (ROOT / "setup.bat").read_text(
        encoding="utf-8", errors="replace").splitlines()]
    # A plain `set "X=Y"` leaves the exit code as it was.
    code = [line for line in lines
            if line and not line.lower().startswith(("rem ", "rem\t", "::", 'set "'))]
    wrong = []
    for before, line in zip(code, code[1:], strict=False):
        if re.search(r"(?i)\bif\s+(not\s+)?errorlevel\s+1\b", line):
            if not re.match(r"(?i)(where|findstr)\b", before):
                wrong.append(f"{before} -> {line}")
    assert not wrong, wrong


@windows_only
def test_bat_a_crashed_data_folder_record_is_not_success(tmp_path):
    subprocess.run([sys.executable, "-m", "venv", "--without-pip", str(tmp_path / ".venv")],
                   check=True, timeout=120)
    package = tmp_path / "localm"
    package.mkdir()
    (package / "__init__.py").write_text("", encoding="utf-8")
    (package / "install_manifest.py").write_text("import os\nos._exit(-1073741819)\n", encoding="utf-8")
    text = (ROOT / "setup.bat").read_text(encoding="utf-8", errors="replace")
    start = text.index("\n:portable_home\n")
    routine = text[start:text.index("\nrem ====", start)]
    probe = tmp_path / "probe.bat"
    probe.write_text(("@echo off\nsetlocal EnableDelayedExpansion\ncall :portable_home\nexit /b 0\n"
                      + routine + "\n").replace("\n", "\r\n"), encoding="utf-8")
    result = subprocess.run(["cmd", "/c", str(probe)], cwd=str(tmp_path), capture_output=True,
                            text=True, errors="replace", timeout=120,
                            creationflags=subprocess.CREATE_NO_WINDOW)
    assert "Could not record the data folder" in result.stdout, (result.stdout, result.stderr)


# --------------------------------------------------------------------------- #
# uv itself could not be downloaded
# --------------------------------------------------------------------------- #

def _block(text: str, start: str, end: str) -> str:
    i = text.index(start)
    return text[i:text.index(end, i + len(start))]


@windows_only
@pytest.mark.parametrize("name", ["setup.bat", "setup-gui.bat"])
def test_bat_why_uv_could_not_be_downloaded_is_kept(tmp_path, name):
    text = (ROOT / name).read_text(encoding="utf-8", errors="replace")
    line = next(ln for ln in text.splitlines() if ln.startswith("powershell -NoProfile") and "exit 61" in ln)
    line = line.replace("https://github.com/astral-sh/uv/releases/download/", "http://127.0.0.1:9/")
    assert "github.com" not in line
    if name == "setup.bat":
        refused = (_block(text, "\n:uv_refused\n", "\nexit /b 1") + "\nexit /b 0\n"
                   + _block(text, "\n:record_file\n", "goto :eof") + "goto :eof\n"
                   ":jr\ngoto :eof\n:uv_manual_hint\ngoto :eof\n:offer_report\ngoto :eof\n")
    else:
        refused = (_block(text, "\n:uv_refused\n", "\n:open_window\n").replace("exit /b 1", "exit /b 0")
                   + "\n:notify\ngoto :eof\n")
    probe = tmp_path / "probe.bat"
    probe.write_text(("@echo off\nsetlocal DisableDelayedExpansion\n"
                      'set "STMP=.localm-setup-tmp"\nmkdir "%STMP%"\n'
                      'set "FAILLOG=.localm-setup-failure.log"\nset "UVSTEP=uv-portable"\n'
                      'set "UV_INSTALLER_VERSION=0.0.0"\nset "DATE=23.12.2026 (Wed)"\n' + line + "\n"
                      'set "UVRC=%errorlevel%"\necho RC=%UVRC%\ngoto uv_refused\n' + refused
                      ).replace("\r\n", "\n").replace("\n", "\r\n"), encoding="utf-8")
    result = subprocess.run(["cmd", "/c", str(probe)], cwd=str(tmp_path), capture_output=True,
                            text=True, errors="replace", timeout=120, stdin=subprocess.DEVNULL,
                            creationflags=subprocess.CREATE_NO_WINDOW)
    assert "RC=61" in result.stdout, (result.stdout, result.stderr)
    kept = _record(tmp_path)
    assert "=== setup step: Installing uv" in kept, (result.stdout, result.stderr)
    assert "connect" in kept.lower(), kept
    assert "when: 23.12.2026 (Wed)" in kept, kept


@needs_bash
@pytest.mark.parametrize("name", ["setup.sh", "setup-gui.sh"])
def test_sh_why_uv_could_not_be_downloaded_is_kept(tmp_path, name):
    tools = tmp_path / "tools"
    tools.mkdir()
    curl = tools / "curl"
    curl.write_text('#!/bin/sh\necho "curl: (7) Failed to connect to the server" >&2\nexit 7\n',
                    encoding="utf-8", newline="\n")
    curl.chmod(0o755)
    source = (ROOT / name).read_text(encoding="utf-8")
    fetch = _block(source, "fetch_uv_installer() {", "\n}\n") + "\n}\n"
    (tmp_path / "helper.sh").write_bytes((ROOT / "scripts" / "system_proxy.sh").read_bytes().replace(b"\r\n", b"\n"))
    script = 'set -euo pipefail\nUV_INSTALLER_VERSION=0.0.0\nsay() { printf "%s\\n" "$*"; }\n. ./helper.sh\n' + fetch
    if name == "setup.sh":
        script += ('FAILLOG=".localm-setup-failure.log"\nUVSTEP=uv-portable\n'
                   "jr() { :; }\nuv_manual_hint() { :; }\noffer_report() { :; }\n"
                   + _block(source, "record_text() {", "\n}\n") + "\n}\n"
                   + 'UV_REFUSED=0\nfetch_uv_installer "$PWD/installer.sh" || UV_REFUSED=1\n'
                   + _block(source, '  if [ "$UV_REFUSED" = 1 ]; then', "\n  fi\n") + "\n  fi\n")
    else:
        script += _block(source, "run_uv_installer() {", "\n}\n") + "\n}\nrun_uv_installer\n"
    env = dict(os.environ)
    env["PATH"] = str(tools) + os.pathsep + env.get("PATH", "")
    result = subprocess.run([find_bash(), "-c", script], cwd=str(tmp_path), env=bash_env(env),
                            capture_output=True, text=True, encoding="utf-8", errors="replace",
                            timeout=120)
    assert result.returncode == 1, (result.stdout, result.stderr)
    kept = _record(tmp_path)
    assert "=== setup step: Installing uv" in kept, (result.stdout, result.stderr)
    assert "curl: (7) Failed to connect" in kept


# --------------------------------------------------------------------------- #
# The window
# --------------------------------------------------------------------------- #

def _gui(tmp_path, monkeypatch, plan: list, answers: list):
    spec_ = importlib.util.spec_from_file_location("gui_step_retry", ROOT / "installer" / "gui.py")
    gui = importlib.util.module_from_spec(spec_)
    monkeypatch.setitem(sys.modules, "gui_step_retry", gui)
    spec_.loader.exec_module(gui)
    monkeypatch.setattr(gui, "ROOT", tmp_path)
    monkeypatch.setattr(gui, "uv_argv", lambda *args: ["uv", *args])
    calls, asked, shown = [], [], []

    def run(cmd, emit, plan_, *, allow_fail=False, collect=None, answers=False):
        calls.append(cmd)
        if cmd[1] == "cache":
            return 0
        tries = len([c for c in calls if c[1] != "cache"])
        code, message = plan[tries - 1] if tries <= len(plan) else (0, "")
        if code:
            info = tmp_path / ".venv" / "Lib" / "site-packages" / "aaa-1.0.dist-info"
            info.mkdir(parents=True, exist_ok=True)
            (info / "METADATA").write_text("Name: aaa\nVersion: 1.0\n", encoding="utf-8")
            (info / "RECORD").write_text("aaa/__init__.py,,9", encoding="utf-8")
        collect.extend(message.splitlines())
        return code

    def ask(question):
        asked.append(question)
        return answers.pop(0) if answers else question["default"]

    monkeypatch.setattr(gui, "_run", run)
    monkeypatch.setattr(gui, "ASK", ask)
    return gui, calls, asked, shown


def test_window_a_broken_download_is_tried_again_by_itself(tmp_path, monkeypatch):
    gui, calls, asked, shown = _gui(tmp_path, monkeypatch, [(2, BROKE_OFF), (0, "")], [])
    assert gui.run_uv(["pip", "install", "x"], shown.append, gui.Plan(), step="Installing") == 0
    assert calls == [["uv", "pip", "install", "x"], ["uv", "cache", "clean", "aaa"],
                     ["uv", "pip", "install", "x", "--reinstall-package=aaa"]]
    assert "Files of these packages are missing or damaged, so they are downloaded again: aaa" in shown
    assert asked == []


@pytest.mark.parametrize("answer, calls_made", [("n", 1), ("y", 2)])
def test_window_an_unreachable_server_asks_and_no_ends_the_step(tmp_path, monkeypatch, answer,
                                                                calls_made):
    gui, calls, asked, shown = _gui(tmp_path, monkeypatch, [(2, UNREACHABLE), (0, "")], [answer])
    if answer == "n":
        with pytest.raises(gui.StepFailed) as failed:
            gui.run_uv(["sync"], shown.append, gui.Plan(), step="Installing")
        assert "Setup cannot reach 127.0.0.1." in str(failed.value)
    else:
        assert gui.run_uv(["sync"], shown.append, gui.Plan(), step="Installing") == 0
    assert len([c for c in calls if c[1] != "cache"]) == calls_made
    assert asked[0]["id"] == "step-retry" and asked[0]["default"] == "y"
    assert "cause: server_unreachable" in _record(tmp_path)


def test_window_an_optional_step_given_up_returns_the_exit_code(tmp_path, monkeypatch):
    gui, calls, asked, shown = _gui(tmp_path, monkeypatch, [(2, "error: something new\n")], [])
    assert gui.run_uv(["pip", "install", "torch"], shown.append, gui.Plan(), step="Installing PyTorch",
                      allow_fail=True) == 2
    assert asked[0]["id"] == "step-retry-unsure" and asked[0]["default"] == "n"
    assert len(calls) == 1


def test_window_a_run_without_failures_removes_the_old_record(tmp_path, monkeypatch):
    gui, _calls_, _asked, shown = _gui(tmp_path, monkeypatch, [], [])
    gui.failure_log().write_text("old", encoding="utf-8")
    monkeypatch.setattr(gui, "journal", lambda *a, **k: None)
    assert gui.run_steps([gui.Step("nothing", lambda emit: None)], shown.append) == ([], None)
    assert not gui.failure_log().exists()


def test_window_a_first_broken_python_download_is_not_called_a_second(tmp_path, monkeypatch):
    gui, _calls_, _asked, shown = _gui(tmp_path, monkeypatch, [(2, BROKE_OFF)], ["n"])
    monkeypatch.setattr(gui, "uv_argv", lambda *args: ["uv", *args])
    with pytest.raises(gui.StepFailed):
        gui.create_venv(gui.Plan(), shown.append)
    said = "\n".join(shown)
    assert "The download broke off." in said and "again." not in said


@pytest.mark.parametrize("cause, start", [
    ("Setup cannot reach x. Then run setup again.", "In setup, pick install again"),
    ("x, then run setup again.", "In setup, pick install again"),
    ("Something broke.", "Run setup again and pick install again"),
])
def test_window_a_failed_install_says_once_to_run_setup_again(tmp_path, monkeypatch, cause, start):
    gui, _calls_, _asked, shown = _gui(tmp_path, monkeypatch, [], [])

    def given_up(*args, **kwargs):
        raise gui.StepFailed(cause)

    monkeypatch.setattr(gui, "run_uv", given_up)
    step = next(s for s in gui.build_steps(gui.Plan(backend="cpu")) if s.key == "install-localm")
    with pytest.raises(gui.StepFailed) as failed:
        step.run(shown.append)
    said = str(failed.value)
    assert start in said and "partly updated" in said
    assert said.lower().count("run setup again") == 1, said


def test_window_a_question_that_cannot_be_shown_counts_as_no(tmp_path, monkeypatch):
    gui, _calls_, _asked, _shown = _gui(tmp_path, monkeypatch, [], [])

    class Window:
        class lines:
            @staticmethod
            def put(item):
                item[1][2].set()        # shown failed: no answer is left

        _ask_from_worker = gui.Wizard._ask_from_worker

    assert gui.Wizard._confirm_from_worker(Window(), "Send it?", True) is False


# --------------------------------------------------------------------------- #
# setup-llama
# --------------------------------------------------------------------------- #

def test_setup_llama_record_keeps_long_paths_whole_and_hides_the_own_build(tmp_path, monkeypatch):
    from localm.setup_llama import cli

    build = tmp_path / "Secret Client Name" / ("deeply nested build folder " * 3).strip() / "Release"
    build.mkdir(parents=True)
    log = tmp_path / "setup-failure.log"
    monkeypatch.setenv("LOCALM_SETUP_FAILURE_LOG", str(log))
    monkeypatch.setattr(cli._sl, "_provisioned_backend", lambda target: "custom")

    def failing(**kwargs):
        cli.console.print(f"Copying binaries from {kwargs['from_dir']} into the runtime folder "
                          "of this installation, which is a long sentence to wrap")
        raise SystemExit(1)

    with pytest.raises(SystemExit):
        cli._keeps_failure(failing)(from_dir=str(build))
    written = log.read_text(encoding="utf-8")
    assert "Copying binaries from <own-build> into" in written
    assert "Secret" not in written and "nested" not in written
    assert "print" not in cli.console.__dict__


def test_setup_llama_record_keeps_its_words_for_a_build_folder_named_like_one(tmp_path, monkeypatch):
    from localm.setup_llama import cli

    (tmp_path / "llama").mkdir()
    monkeypatch.chdir(tmp_path)
    written = cli._without_folder(f"llama.dll of setup-llama in {tmp_path / 'llama'} failed", "llama")
    assert written == "llama.dll of setup-llama in <own-build> failed"


def test_setup_llama_adds_what_it_printed_when_it_fails(tmp_path, monkeypatch):
    from localm.setup_llama import cli, load_probe

    log = tmp_path / "home" / "setup-failure.log"
    monkeypatch.setenv("LOCALM_SETUP_FAILURE_LOG", str(log))
    monkeypatch.setattr(load_probe, "last_failed_output", "RuntimeError: Failed to load llama.dll")
    monkeypatch.setattr(cli._sl, "_provisioned_backend", lambda target: "vulkan")

    def failing(**kwargs):
        cli.console.print("Copied, but the library did not load")
        raise SystemExit(1)

    with pytest.raises(SystemExit):
        cli._keeps_failure(failing)(from_dir=None)
    written = log.read_text(encoding="utf-8")
    assert "=== setup step: setup-llama" in written and "exit code: 1" in written
    assert "Copied, but the library did not load" in written
    assert "RuntimeError: Failed to load llama.dll" in written
    assert "Own llama.cpp build" not in written


def test_setup_llama_describes_an_own_build_without_its_folder(tmp_path, monkeypatch):
    from localm.setup_llama import cli

    lib = tmp_path / "secret-project" / "llama.dll"
    lib.parent.mkdir()
    lib.write_bytes(b"not a library")
    log = tmp_path / "setup-failure.log"
    monkeypatch.setenv("LOCALM_SETUP_FAILURE_LOG", str(log))
    monkeypatch.setattr(cli._sl, "_repo_runtime_lib", lambda: lib.parent)
    monkeypatch.setattr(cli._sl, "_provisioned_backend", lambda target: "custom")

    def failing(**kwargs):
        raise SystemExit(1)

    with pytest.raises(SystemExit):
        cli._keeps_failure(failing)(from_dir=None)
    written = log.read_text(encoding="utf-8")
    assert "Own llama.cpp build:\nllama.dll: 13 bytes" in written
    assert "secret-project" not in written


def test_setup_llama_writes_nothing_when_it_works_or_no_setup_runs_it(tmp_path, monkeypatch):
    from localm.setup_llama import cli

    log = tmp_path / "setup-failure.log"
    monkeypatch.setenv("LOCALM_SETUP_FAILURE_LOG", str(log))
    cli._keeps_failure(lambda **kwargs: None)(from_dir=None)
    monkeypatch.delenv("LOCALM_SETUP_FAILURE_LOG")

    def failing(**kwargs):
        raise SystemExit(1)

    with pytest.raises(SystemExit):
        cli._keeps_failure(failing)(from_dir=None)
    assert not log.exists()


# --------------------------------------------------------------------------- #
# The end of setup, the report under --yes, and where the offer is found
# --------------------------------------------------------------------------- #

def _two_steps_sh(names=("Installing PyTorch", "Installing transformers")) -> str:
    source = (ROOT / "setup.sh").read_text(encoding="utf-8")
    closing = _sh_between(source, 'if [ -n "$GAVE_UP" ]; then', "\nfi\n") + "\nfi\n"
    steps = "".join(f'uv_step "{name}" no-offer pip install -p .venv thing || true\n' for name in names)
    return steps + closing + "echo END\n"


@needs_bash
@pytest.mark.parametrize("plan, yes", [([[2, "error: something new\n"], [2, BROKE_OFF], [0, ""]], 0),
                                       ([[2, "error: something new\n"], [0, ""]], 1)])
def test_sh_the_end_of_setup_names_only_what_was_given_up(tmp_path, plan, yes):
    _clone_dir, result = _run_sh(tmp_path, plan, yes=yes, answers="\n", body=_two_steps_sh())
    assert ("Setup finished without: PyTorch. To add them, run bash setup.sh again and pick "
            "install again / repair.") in result.stdout, (result.stdout, result.stderr)
    assert "please send a report with report-issue.sh" in result.stdout


@needs_bash
def test_sh_nothing_given_up_ends_as_before(tmp_path):
    _clone_dir, result = _run_sh(tmp_path, [[2, BROKE_OFF], [0, ""], [0, ""]], body=_two_steps_sh())
    assert "finished without" not in result.stdout and result.stdout.rstrip().endswith("END"), result.stdout


@windows_only
@pytest.mark.parametrize("plan, named", [
    ([[2, "error: something new\n"], [2, BROKE_OFF], [0, ""]], "PyTorch"),
    ([[2, "error: something new\n"], [2, "error: something new\n"]], "PyTorch, transformers"),
    ([[0, ""], [0, ""]], None)])
def test_bat_the_end_of_setup_names_only_what_was_given_up(tmp_path, plan, named):
    text = (ROOT / "setup.bat").read_text(encoding="utf-8", errors="replace").replace("\r\n", "\n")
    closing = "\n".join(line for line in text.splitlines() if line.startswith("if defined GAVEUP echo"))
    body = "".join(f'set "UVNAME=Installing {name}"\nset "UVHOW=no-offer"\n'
                   'set "UVARGS=pip install -p .venv thing"\ncall :uv_step\n'
                   for name in ("PyTorch", "transformers")) + closing + "\necho END\n"
    _clone_dir, result = _run_bat(tmp_path, plan, answers="\n\n", body=body)
    assert "END" in result.stdout, (result.stdout, result.stderr)
    if named is None:
        assert "finished without" not in result.stdout
    else:
        assert (f"[!] Setup finished without: {named}. To add them, run setup.bat again and pick "
                "install again / repair.") in result.stdout, (result.stdout, result.stderr)
        assert "please send a report with report-issue.bat" in result.stdout


def _sh_offer() -> str:
    source = (ROOT / "setup.sh").read_text(encoding="utf-8")
    return ('say() { printf "%s\\n" "$*"; }\n' + _sh_between(source, "ask() {", "ask_pick() {")
            + _sh_between(source, "offer_report() {", "# ---- a step that fails"))


def _report_stub(folder: Path) -> None:
    (folder / "report-issue.sh").write_text('echo "REPORTER $*"\n', encoding="utf-8", newline="\n")


@needs_bash
@pytest.mark.parametrize("folder, quote", [("plain", ""), ("with space", '"')])
def test_sh_yes_mode_says_how_to_report_instead_of_nothing(tmp_path, folder, quote):
    clone = tmp_path / folder
    clone.mkdir()
    _report_stub(clone)
    script = "set -euo pipefail\nYES=1\n" + _sh_offer() + 'offer_report "s" "d"\n'
    result = subprocess.run([find_bash(), "-c", script], cwd=str(clone), env=bash_env(dict(os.environ)),
                            capture_output=True, text=True, timeout=60)
    said = result.stdout.rstrip("\n")
    assert said.startswith("  If running setup again does not help, please send a report:  bash " + quote + "/"), (
        said, result.stderr)
    assert said.endswith(f"/{folder}/report-issue.sh{quote}") and "\n" not in said and "REPORTER" not in said


@needs_bash
def test_sh_the_offer_is_found_when_setup_was_started_from_outside_its_folder(tmp_path):
    clone = tmp_path / "myclone"
    clone.mkdir()
    _report_stub(clone)
    (clone / "setup.sh").write_text(
        'set -euo pipefail\ncd "$(dirname "$0")"\nYES=0\n' + _sh_offer() + 'offer_report "s" "d"\necho END\n',
        encoding="utf-8", newline="\n")
    result = subprocess.run([find_bash(), "myclone/setup.sh"], cwd=str(tmp_path),
                            env=bash_env(dict(os.environ)), input="y\n", capture_output=True, text=True,
                            timeout=60)
    assert "REPORTER --summary s --detail d" in result.stdout, (result.stdout, result.stderr)
    assert result.stdout.rstrip().endswith("END")


@needs_bash
def test_sh_yes_mode_also_says_it_when_the_environment_cannot_be_made():
    source = (ROOT / "setup.sh").read_text(encoding="utf-8")
    start = source.index('if [ "$YES" = 1 ]; then\n      say "  Setup aborted')
    block = source[start:source.index("\n    fi\n", start)] + "\n    fi\n"
    script = ("YES=1\nerrtext=boom\nsay() { :; }\nrecord_text() { echo RECORDED; }\n"
              'offer_report() { echo "OFFER $1"; }\n' + block)
    result = subprocess.run([find_bash(), "-c", script], env=bash_env(dict(os.environ)),
                            capture_output=True, text=True, timeout=60)
    assert result.stdout.splitlines() == [
        "RECORDED", "OFFER localm setup could not create the environment"], (result.stdout, result.stderr)
    assert result.returncode == 1


def test_window_names_nothing_for_a_retry_that_worked_and_adds_the_hint_for_a_given_up_step(
        tmp_path, monkeypatch):
    gui, _calls_, _asked, shown = _gui(tmp_path, monkeypatch, [(2, BROKE_OFF), (0, "")], [])
    gui.run_uv(["pip", "install", "torch"], shown.append, gui.Plan(), step="Installing PyTorch",
               allow_fail=True)
    assert gui.missing_hint() == ""
    gui, _calls_, _asked, shown = _gui(tmp_path, monkeypatch, [(2, "error: something new\n")], [])
    gui.run_uv(["pip", "install", "torch"], shown.append, gui.Plan(), step="Installing PyTorch",
               allow_fail=True)
    hint = gui.missing_hint()
    assert "install again / repair" in hint and "report-issue." in hint
    gui.build_steps(gui.Plan(backend="cpu"), None)
    assert gui.missing_hint() == ""


def _finished_window(gui, error):
    """The window's status text after a run that ended with *error*."""
    class Widget(dict):
        text = ""

        def configure(self, **options):
            self.text = options.get("text", self.text)

    window = type("W", (), {})()
    window.bar = Widget(maximum=1)
    window.step_label, window.status, window.data_label, window.action = (Widget() for _ in range(4))
    window._launch = None
    gui.Wizard._finish(window, error)
    return window.status.text


def _torch_step_with(tmp_path, monkeypatch, failing: str):
    """The window's torch step, run with the uv command holding *failing* failing."""
    gui, _calls_, _asked, shown = _gui(tmp_path, monkeypatch, [], [])

    def run(cmd, emit, plan, *, allow_fail=False, collect=None, answers=False):
        if "install" in cmd and failing in " ".join(cmd):
            collect.extend(["error: something new"])
            return 2
        return 0

    monkeypatch.setattr(gui, "_run", run)
    monkeypatch.setattr(gui, "torch_spec_for", lambda backend: ("torch torchvision", None))
    step = next(s for s in gui.build_steps(gui.Plan(backend="cpu"), None) if s.key == "torch")
    return gui, step, shown


def test_window_a_given_up_pytorch_part_ends_the_step_with_its_summary(tmp_path, monkeypatch):
    gui, step, shown = _torch_step_with(tmp_path, monkeypatch, ".[hf,audio]")
    with pytest.raises(gui.StepFailed) as failed:
        step.run(shown.append)
    assert str(failed.value).startswith("the PyTorch stack did not install")
    assert _finished_window(gui, f"PARTIAL:{failed.value}") == f"{failed.value}\n{gui.missing_hint()}"
    assert gui.missing_hint() != ""


def test_window_a_given_up_timm_step_is_named_under_done(tmp_path, monkeypatch):
    gui, step, shown = _torch_step_with(tmp_path, monkeypatch, "torch-coupled.txt")
    step.run(shown.append)
    assert _finished_window(gui, None) == (
        "Done.\ntimm / open_clip install failed. Image and CLIP models need them.\n" + gui.missing_hint())
    assert gui.missing_hint() != ""


@pytest.mark.parametrize("error, summary", [(None, "Done."),
                                            ("PARTIAL:PyTorch: did not install", "PyTorch: did not install")])
def test_window_the_summary_stays_as_before_when_no_uv_step_was_given_up(tmp_path, monkeypatch, error,
                                                                         summary):
    gui, _calls_, _asked, _shown = _gui(tmp_path, monkeypatch, [], [])
    monkeypatch.setattr(gui, "_GAVE_UP", [])
    assert _finished_window(gui, error) == summary


# --------------------------------------------------------------------------- #
# the uv of the PyTorch steps
# --------------------------------------------------------------------------- #

_SAYS_WHICH_UV = """
import sys
if "--" in sys.argv:
    with open("commands.txt", "a", encoding="utf-8") as f:
        f.write(" ".join(sys.argv[sys.argv.index("--") + 1:]) + "\\n")
"""


def _pytorch_commands(clone: Path) -> list:
    lines = (clone / "commands.txt").read_text(encoding="utf-8").splitlines()
    assert [line.split()[1:3] for line in lines] == [["pip", "install"]] * 3, lines
    return [line.split()[0] for line in lines]


@needs_bash
@pytest.mark.parametrize("listed", [True, False])
def test_sh_the_pytorch_steps_run_the_uv_of_localms_own_list(tmp_path, listed):
    """An own uv of the person can refuse a package LocaLM installs, as uv 0.14 does with
    AMD's rocm-sdk-core."""
    source = (ROOT / "setup.sh").read_text(encoding="utf-8")
    block = _sh_between(source, "  # The uv of LocaLM's own list", '\nelse\n  say ""\n  say "  Skipping the PyTorch')
    helper = f"cat > scripts/setup_failure.py <<'EOF'\n{_SAYS_WHICH_UV}\nEOF\n"
    own = "printf '#!/bin/sh\\n' > .venv/bin/uv; chmod +x .venv/bin/uv\n" if listed else ""
    clone, result = _run_sh(tmp_path, [], body=helper + own + "TORCHSPEC=torch\n" + block + "\n")
    assert _pytorch_commands(clone) == [".venv/bin/uv" if listed else "uv"] * 3, result.stderr


@windows_only
@pytest.mark.parametrize("listed", [True, False])
def test_bat_the_pytorch_steps_run_the_uv_of_localms_own_list(tmp_path, listed):
    text = (ROOT / "setup.bat").read_text(encoding="utf-8")
    block = _block(text, "rem  The uv of LocaLM's own list", "\ncall :step_done torch")
    (tmp_path / "which.py").write_text(_SAYS_WHICH_UV, encoding="utf-8")
    own = "type nul > .venv\\Scripts\\uv.exe\n" if listed else ""
    # In the environment, not in a line of the file: cmd drops a line of over 8,191 characters.
    clone, result = _run_bat(
        tmp_path, [], PYTHONPATH=os.pathsep.join(p for p in dict.fromkeys((str(ROOT), *sys.path)) if p),
        body='copy /y "%~dp0..\\which.py" scripts\\setup_failure.py >nul\n' + own + 'set "TORCHSPEC=torch"\n' + block + "\n")
    assert _pytorch_commands(clone) == [".venv\\Scripts\\uv.exe" if listed else "uv"] * 3, result.stdout


@pytest.mark.parametrize("listed", [True, False])
def test_window_the_pytorch_steps_run_the_uv_of_localms_own_list(tmp_path, monkeypatch, listed):
    gui, _calls_, _asked, shown = _gui(tmp_path, monkeypatch, [], [])
    ran: list = []

    def run(cmd, emit, plan, *, allow_fail=False, collect=None, answers=False):
        ran.append(cmd)
        return 0

    monkeypatch.setattr(gui, "_run", run)
    monkeypatch.setattr(gui, "torch_spec_for", lambda backend: ("torch torchvision", None))
    own = gui.venv_python(tmp_path).with_name("uv.exe" if sys.platform == "win32" else "uv")
    if listed:
        own.parent.mkdir(parents=True)
        own.write_bytes(b"")
    next(s for s in gui.build_steps(gui.Plan(backend="cpu"), None) if s.key == "torch").run(shown.append)
    assert [cmd[0] for cmd in ran if cmd[1:3] == ["pip", "install"]] == [str(own) if listed else "uv"] * 3
