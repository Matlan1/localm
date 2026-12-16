# SPDX-License-Identifier: AGPL-3.0-or-later
"""Commands the coder runs (run_shell, run_tests, background jobs) hand their
output to localm in an encoding localm decodes: a Python program writes its
standard streams as UTF-8, and a line in the Windows OEM code page (cmd.exe and
console programs) is read in that code page. Real child processes throughout."""

import sys
import time
from pathlib import Path

import pytest

from localm.plugins.coder.background import reset_registry
from localm.plugins.coder.tools import base
from localm.plugins.coder.tools.shell import (
    tool_check_shell_job, tool_kill_shell_job, tool_run_shell, tool_run_shell_background,
)

windows_only = pytest.mark.skipif(sys.platform != "win32",
                                  reason="the code page pipe encoding is Windows behaviour")

_CHECK = "✓"
_UMLAUT = "grün"


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    monkeypatch.delenv("PYTHONIOENCODING", raising=False)
    monkeypatch.delenv("PYTHONUTF8", raising=False)
    reset_registry()
    yield
    reset_registry()


def _script(tmp_path: Path) -> str:
    (tmp_path / "check.py").write_text(
        "import sys\n"
        f"print('done {_CHECK}')\n"
        f"print('err {_CHECK}', file=sys.stderr)\n", encoding="utf-8")
    return f'"{sys.executable}" check.py'


def test_a_python_script_printing_a_check_mark_runs_through_run_shell(tmp_path):
    result = tool_run_shell(tmp_path, _script(tmp_path))
    assert result.ok, result.output
    assert f"done {_CHECK}" in result.output
    assert f"err {_CHECK}" in result.output


def test_a_python_test_run_printing_a_check_mark_runs(tmp_path):
    result = base.run_subprocess([sys.executable, "-c", f"print('ok {_CHECK}')"],
                                 tmp_path, timeout=60)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == f"ok {_CHECK}"


def test_a_background_job_printing_a_check_mark_and_an_oem_line(tmp_path):
    code = (f"import sys; print('job {_CHECK}', flush=True); "
            f"sys.stdout.buffer.write('{_UMLAUT}\\n'.encode('{base.COMMAND_OUTPUT_FALLBACK}')); "
            "sys.stdout.flush()")
    (tmp_path / "job.py").write_text(code, encoding="utf-8")
    started = tool_run_shell_background(tmp_path, f'"{sys.executable}" job.py')
    assert started.ok, started.output
    job_id = started.output.split("<job>")[1].split("</job>")[0]
    try:
        deadline = time.monotonic() + 30
        while True:
            status = tool_check_shell_job(tmp_path, job_id)
            if _UMLAUT in status.output or time.monotonic() > deadline:
                break
            time.sleep(0.2)
    finally:
        tool_kill_shell_job(tmp_path, job_id)
    assert f"job {_CHECK}" in status.output, status.output
    assert _UMLAUT in status.output, status.output


@windows_only
def test_cmd_output_in_the_oem_code_page_is_read_in_it(tmp_path):
    (tmp_path / f"{_UMLAUT}.txt").write_text("x", encoding="utf-8")
    result = tool_run_shell(tmp_path, f"cmd /c dir /b *.txt & \"{sys.executable}\" -c \"print('{_CHECK}')\"")
    assert result.ok, result.output
    assert f"{_UMLAUT}.txt" in result.output
    assert _CHECK in result.output


@windows_only
def test_a_value_the_user_set_is_kept(monkeypatch):
    monkeypatch.setenv("PYTHONIOENCODING", "cp1252:backslashreplace")
    assert base.command_env()["PYTHONIOENCODING"] == "cp1252:backslashreplace"
    monkeypatch.delenv("PYTHONIOENCODING")
    monkeypatch.setenv("PYTHONUTF8", "0")
    env = base.command_env()
    assert env["PYTHONUTF8"] == "0" and "PYTHONIOENCODING" not in env
    monkeypatch.delenv("PYTHONUTF8")
    env = base.command_env()
    assert env["PYTHONIOENCODING"] == "utf-8" and "PYTHONUTF8" not in env


def test_off_windows_the_environment_gets_no_encoding(monkeypatch):
    monkeypatch.setattr(base.sys, "platform", "linux")
    assert "PYTHONIOENCODING" not in base.command_env()


def test_the_decoder_keeps_characters_split_across_chunks():
    oem = base.COMMAND_OUTPUT_FALLBACK
    data = f"a {_CHECK} b\n".encode() + f"{_UMLAUT} x\n".encode(oem) + b"end"
    for cut in range(1, len(data)):
        decoder = base.CommandOutputDecoder()
        text = decoder.decode(data[:cut]) + decoder.decode(data[cut:]) + decoder.decode(b"", True)
        assert text == f"a {_CHECK} b\n{_UMLAUT} x\nend", cut


def test_the_decoder_hands_back_text_before_the_line_ends():
    decoder = base.CommandOutputDecoder()
    assert decoder.decode(b"Listening on port 8000") == "Listening on port 8000"
    assert decoder.decode(_CHECK.encode("utf-8")[:2]) == ""
    assert decoder.decode(_CHECK.encode("utf-8")[2:]) == _CHECK
