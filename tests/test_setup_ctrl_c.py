# SPDX-License-Identifier: AGPL-3.0-or-later
"""Ctrl+C at a setup question stops setup; it never takes the question's
default and goes on installing.

setup.bat runs in a pseudo console (the console Windows Terminal gives it),
where the Ctrl+C sent as input is the real one: the console raises CTRL_C_EVENT
in setup's processes. setup.sh runs in a pty, where the Ctrl+C is the terminal
driver's SIGINT to the foreground process group. Both copies run in a fresh
folder and are stopped at their first questions, before anything is installed.
"""

from __future__ import annotations

import os
import shutil
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
CTRL_C = "\x03"


def _bat(tmp_path: Path, steps: list) -> dict:
    from tests import _conpty
    folder = tmp_path / "clone"
    folder.mkdir()
    shutil.copyfile(ROOT / "setup.bat", folder / "setup.bat")
    return _conpty.drive(steps, ["cmd.exe", "/d", "/c", str(folder / "setup.bat")])


windows = pytest.mark.skipif(sys.platform != "win32", reason="setup.bat in a Windows console")


@windows
def test_ctrl_c_at_a_question_stops_setup(tmp_path):
    """Ctrl+C, then N at cmd's "Terminate batch job (Y/N)?", still stops setup
    with its own message instead of answering the question."""
    r = _bat(tmp_path, [
        {"wait": "[1]: "}, {"sleep": 0.5}, {"send": CTRL_C},
        {"wait": "(Y/N)?"}, {"send": "n\r"},
        {"wait": "Press any key"}, {"send": "x"},
    ])
    assert r["timed_out"] is None, r["text"]
    after = r["text"].split("(Y/N)?", 1)[1]
    assert "Setup stopped: Ctrl+C was pressed at a question." in after
    assert "Portable:" not in after and "Shared:" not in after
    assert r["exit"] not in (None, 0)


@windows
def test_ctrl_c_then_yes_ends_setup_at_once(tmp_path):
    r = _bat(tmp_path, [
        {"wait": "[1]: "}, {"sleep": 0.5}, {"send": CTRL_C},
        {"wait": "(Y/N)?"}, {"send": "y\r"}, {"sleep": 2},
    ])
    assert r["timed_out"] is None, r["text"]
    after = r["text"].split("(Y/N)?", 1)[1]
    assert "Portable:" not in after and "Shared:" not in after
    assert r["exit"] not in (None, 0)


@windows
def test_enter_still_takes_the_default_and_a_later_ctrl_c_stops(tmp_path):
    """The answer path is unchanged: an empty Enter takes the default and setup
    moves on; Ctrl+C at the next question stops it."""
    r = _bat(tmp_path, [
        {"wait": "[1]: "}, {"sleep": 0.5}, {"send": "\r"},
        {"wait": "Portable:"}, {"wait": "[Y/n]: "}, {"sleep": 0.5}, {"send": CTRL_C},
        {"wait": "(Y/N)?"}, {"send": "n\r"},
        {"wait": "Press any key"}, {"send": "x"},
    ])
    assert r["timed_out"] is None, r["text"]
    assert "Setup stopped: Ctrl+C was pressed at a question." in r["text"]
    assert r["exit"] not in (None, 0)


@pytest.mark.skipif(os.name != "posix", reason="setup.sh in a pty")
def test_ctrl_c_at_a_setup_sh_question_stops_setup(tmp_path):
    import pty
    import select

    folder = tmp_path / "clone"
    folder.mkdir()
    shutil.copyfile(ROOT / "setup.sh", folder / "setup.sh")
    pid, fd = pty.fork()
    if pid == 0:
        os.chdir(folder)
        os.execvp("bash", ["bash", "./setup.sh"])
    buf = b""

    def pump(seconds: float) -> None:
        nonlocal buf
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            ready, _, _ = select.select([fd], [], [], 0.1)
            if ready:
                try:
                    chunk = os.read(fd, 4096)
                except OSError:
                    return
                if not chunk:
                    return
                buf += chunk

    end = time.monotonic() + 120
    while b"]: " not in buf and time.monotonic() < end:
        pump(0.2)
    assert b"]: " in buf, buf.decode("utf-8", "replace")
    pump(0.5)
    os.write(fd, CTRL_C.encode())
    status = None
    end = time.monotonic() + 30
    while status is None and time.monotonic() < end:
        done, st = os.waitpid(pid, os.WNOHANG)
        if done:
            status = st
        else:
            pump(0.2)
    pump(0.3)
    if status is None:
        os.kill(pid, 9)
        os.waitpid(pid, 0)
    text = buf.decode("utf-8", "replace")
    assert status is not None, text
    assert os.WIFEXITED(status) and os.WEXITSTATUS(status) == 130, (status, text)
    assert "Setup stopped: Ctrl+C was pressed." in text


def _ask_driver(tmp_path: Path) -> Path:
    """A batch file that asks two questions through setup.bat's own :ask and
    :flush and prints each answer as GOT1=[...] and GOT2=[...]."""
    import re

    from tests._setup_bat import ask_routine
    bat = (ROOT / "setup.bat").read_text(encoding="utf-8")
    flush = bat[re.search(r"(?m)^:flush$", bat).start():]
    flush = flush[:flush.index("goto :eof") + len("goto :eof")]
    driver = tmp_path / "driver.bat"
    driver.write_bytes((
        "@echo off\nsetlocal EnableDelayedExpansion\n"
        'set "ASKQ=  First answer [blank]: " & call :ask ANS1\n'
        "echo GOT1=[!ANS1!]\n"
        'set "ASKQ=  Second answer [blank]: " & call :ask ANS2\n'
        "echo GOT2=[!ANS2!]\nexit /b 0\n" + flush + "\n" + ask_routine(bat) + "\n"
    ).replace("\n", "\r\n").encode("utf-8"))
    return driver


ANSWER = "\u00e9\u6f22 a&b!c%d^e"
TWO_ANSWERS = [{"wait": "First answer [blank]: "}, {"sleep": 0.5}, {"send": ANSWER + "\r"},
               {"wait": "Second answer [blank]: "}, {"sleep": 0.5}, {"send": "\r"},
               {"wait": "GOT2=["}]


@windows
def test_a_non_ascii_answer_comes_back_exactly(tmp_path):
    """Through PowerShell's Read-Host, an answer outside the console's code
    page and with batch special characters is the same string in the batch."""
    from tests import _conpty
    r = _conpty.drive(TWO_ANSWERS, ["cmd.exe", "/d", "/c", str(_ask_driver(tmp_path))])
    assert r["timed_out"] is None, r["text"]
    assert f"GOT1=[{ANSWER}]" in r["text"], r["text"]
    assert "GOT2=[]" in r["text"], r["text"]
    assert "PowerShell was not found" not in r["text"]
    assert r["exit"] == 0


@windows
def test_without_powershell_a_question_is_read_with_set_p(tmp_path):
    """With no PowerShell on PATH the reader falls back to set /p, says so once,
    shows each question in the same console and keeps the answer exactly."""
    from tests import _conpty
    system32 = os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "System32")
    env = {**os.environ, "PATH": system32}

    r = _conpty.drive(TWO_ANSWERS, ["cmd.exe", "/d", "/c", str(_ask_driver(tmp_path))], env=env)

    assert r["timed_out"] is None, r["text"]
    assert f"GOT1=[{ANSWER}]" in r["text"], r["text"]
    assert "GOT2=[]" in r["text"], r["text"]
    assert r["text"].count("Windows PowerShell was not found") == 1, r["text"]
    assert r["exit"] == 0
