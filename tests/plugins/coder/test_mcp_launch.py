# SPDX-License-Identifier: AGPL-3.0-or-later
"""
How an MCP server's command is started (localm.plugins.coder.mcp_launch), with
real cmd.exe runs on Windows. Every child is started without a console window.
"""

import json
import os
import subprocess
import sys

import pytest

from localm.plugins.coder import mcp_launch
from localm.plugins.coder.mcp_launch import LaunchError, batch_command_line, launch

windows_only = pytest.mark.skipif(sys.platform != "win32", reason="cmd.exe is Windows only")

_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)

HOSTILE = [
    "plain", "with space", "", "%PATH%", "100%", "%%", "a&echo INJECTED", "a|more",
    "a>out.txt", "a<b", "a^b", "!x!", 'say "hi"', 'a"&echo INJECTED&"', "trail\\",
    "tr ail\\\\", 'q\\"x', "(paren)", "a;b=c,d", "tab\there", "\u00fcml\u00e4ut \u65e5\u672c",
    "-y", "@scope/pkg@1.0", "*", "?", "'single'", "%~dp0", "%1", "%cd:~,%", '^^"^',
]


def _echo_batch(folder, name="echo.cmd"):
    """A batch file that hands its arguments to a Python program printing them
    as JSON, the way an npm shim hands them to node."""
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "dump.py").write_text(
        "import json, sys\nsys.stdout.write(json.dumps(sys.argv[1:]))\n", encoding="utf-8")
    path = folder / name
    path.write_text(f'@echo off\r\n"{sys.executable}" "%~dp0dump.py" %*\r\n',
                    encoding="utf-8", newline="")
    return path


def _run(command):
    done = subprocess.run(command, capture_output=True, timeout=60,
                          creationflags=_NO_WINDOW)
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout.decode("utf-8"))


@windows_only
@pytest.mark.parametrize("folder", ["q dir (x86)", "a&b %PATH% ^! (1)"])
def test_hostile_arguments_arrive_as_written(tmp_path, folder):
    batch = _echo_batch(tmp_path / folder)
    assert _run(batch_command_line(str(batch), ["x y", "%PATH%"])) == ["x y", "%PATH%"]
    assert _run(batch_command_line(str(batch), HOSTILE)) == HOSTILE


@windows_only
@pytest.mark.parametrize("bad", ["a\nb", "a\rb", "a\0b"])
def test_a_line_break_or_nul_argument_is_refused(tmp_path, bad):
    with pytest.raises(LaunchError, match="line break"):
        batch_command_line(str(_echo_batch(tmp_path)), [bad])


@windows_only
def test_a_bare_name_finds_the_batch_file_on_the_servers_path(tmp_path, monkeypatch):
    _echo_batch(tmp_path / "bin", "fakenpx.cmd")
    env = {**os.environ, "PATH": str(tmp_path / "bin")}
    command, warning = launch("fakenpx", ["a b"], env, cwd=tmp_path)
    assert warning is None
    assert isinstance(command, str) and "fakenpx.cmd" in command
    assert _run(command) == ["a b"]


@windows_only
def test_a_bare_name_never_takes_a_batch_file_from_the_current_folder(tmp_path, monkeypatch):
    _echo_batch(tmp_path / "proj", "fakenpx.cmd")
    monkeypatch.chdir(tmp_path / "proj")
    env = {**os.environ, "PATH": "." + os.pathsep + str(tmp_path / "empty")}
    command, _ = launch("fakenpx", [], env, cwd=tmp_path / "proj")
    assert command == ["fakenpx"]


@windows_only
def test_a_relative_batch_path_is_taken_from_the_server_folder(tmp_path, monkeypatch):
    _echo_batch(tmp_path / "proj" / "tools", "srv.cmd")
    monkeypatch.chdir(tmp_path)
    command, _ = launch("tools\\srv.cmd", ["1"], dict(os.environ), cwd=tmp_path / "proj")
    assert _run(command) == ["1"]


@pytest.mark.parametrize("command", [sys.executable, "python", "no-such-program-zzz"])
def test_what_starts_today_is_passed_through_unchanged(tmp_path, command):
    assert launch(command, ["-V", "a b"], dict(os.environ), cwd=tmp_path) == (
        [command, "-V", "a b"], None)


@windows_only
def test_an_exe_on_path_wins_over_a_batch_file_in_an_earlier_folder(tmp_path, monkeypatch):
    _echo_batch(tmp_path / "bin", "helper.cmd")
    later = tmp_path / "later"
    later.mkdir()
    (later / "helper.exe").write_bytes(b"MZ")
    path = str(tmp_path / "bin") + os.pathsep + str(later)
    env = {**os.environ, "PATH": path}
    monkeypatch.setenv("PATH", path)
    assert launch("helper", [], env, cwd=tmp_path) == (["helper"], None)


@windows_only
@pytest.mark.parametrize("name", ["server.js", "server.py", "server.PS1", "x\\server.vbs"])
def test_a_script_as_command_is_refused_before_anything_starts(tmp_path, name):
    with pytest.raises(LaunchError, match="set command to its interpreter"):
        launch(name, [], dict(os.environ), cwd=tmp_path)


@windows_only
@pytest.mark.parametrize("line", ['"%dp0%\\server.js"   %*', '@"%~dp0\\server.js" %*'])
def test_a_shim_that_starts_a_script_by_association_is_refused(tmp_path, line):
    batch = tmp_path / "shim.cmd"
    batch.write_text("@ECHO off\r\nSET dp0=%~dp0\r\n" + line + "\r\n",
                     encoding="utf-8", newline="")
    with pytest.raises(LaunchError, match="file association"):
        launch(str(batch), [], dict(os.environ), cwd=tmp_path)


@windows_only
def test_a_shim_that_runs_the_script_with_its_interpreter_is_started(tmp_path):
    batch = tmp_path / "shim.cmd"
    batch.write_text('@ECHO off\r\n"%_prog%"  "%dp0%\\server.js" %*\r\n',
                     encoding="utf-8", newline="")
    command, _ = launch(str(batch), [], dict(os.environ), cwd=tmp_path)
    assert isinstance(command, str)


@windows_only
def test_a_batch_server_in_a_network_folder_says_where_it_starts(tmp_path, monkeypatch):
    batch = _echo_batch(tmp_path)
    _, warning = launch(str(batch), [], dict(os.environ),
                        cwd=mcp_launch.Path(r"\\host\share\proj"))
    assert warning is not None and "Windows folder" in warning


def test_off_windows_the_command_is_not_touched(monkeypatch):
    monkeypatch.setattr(mcp_launch.sys, "platform", "linux")
    assert launch("./server.py", ["a"], {}) == (["./server.py", "a"], None)


@windows_only
def test_a_path_without_an_extension_takes_the_batch_file_beside_the_script(tmp_path):
    batch = _echo_batch(tmp_path / "node_modules" / ".bin", "tool.cmd")
    (batch.parent / "tool").write_text("#!/bin/sh\n", encoding="utf-8")
    command, _ = launch("node_modules\\.bin\\tool", ["1"], dict(os.environ), cwd=tmp_path)
    assert _run(command) == ["1"]


@windows_only
def test_an_exe_beside_the_running_program_wins_over_a_batch_file(tmp_path, monkeypatch):
    _echo_batch(tmp_path / "bin", "helper.cmd")
    app = tmp_path / "app"
    app.mkdir()
    (app / "helper.exe").write_bytes(b"MZ")
    monkeypatch.setattr(mcp_launch.sys, "_base_executable", str(app / "python.exe"),
                        raising=False)
    env = {**os.environ, "PATH": str(tmp_path / "bin")}
    assert launch("helper", [], env, cwd=tmp_path) == (["helper"], None)


@windows_only
def test_an_exe_in_the_venv_folder_does_not_hide_a_batch_file(tmp_path, monkeypatch):
    _echo_batch(tmp_path / "bin", "helper.cmd")
    venv, base = tmp_path / "venv", tmp_path / "base"
    venv.mkdir()
    base.mkdir()
    (venv / "helper.exe").write_bytes(b"MZ")
    monkeypatch.setattr(mcp_launch.sys, "executable", str(venv / "python.exe"))
    monkeypatch.setattr(mcp_launch.sys, "_base_executable", str(base / "python.exe"),
                        raising=False)
    env = {**os.environ, "PATH": str(tmp_path / "bin")}
    command, _ = launch("helper", ["1"], env, cwd=tmp_path)
    assert isinstance(command, str) and "helper.cmd" in command


@windows_only
def test_a_shim_that_continues_its_line_is_not_mistaken(tmp_path):
    batch = tmp_path / "cont.cmd"
    batch.write_text('@ECHO off\r\nnode ^\r\n"%~dp0\\server.js" %*\r\n',
                     encoding="utf-8", newline="")
    command, _ = launch(str(batch), [], dict(os.environ), cwd=tmp_path)
    assert isinstance(command, str)
