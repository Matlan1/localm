# SPDX-License-Identifier: AGPL-3.0-or-later
"""Ctrl+C in the terminal stops `localm gui` with its app window open: the real
command and the real window in a pseudo-terminal. No browser is opened."""

from __future__ import annotations

import json
import os
import select
import signal
import socket
import sys
import time
from pathlib import Path

import pytest

if sys.platform == "win32":
    pytest.skip("needs a POSIX pseudo-terminal", allow_module_level=True)

pytest.importorskip("webview")
if sys.platform != "darwin":
    pytest.importorskip("PyQt6.QtWebEngineCore")

_ROOT = Path(__file__).resolve().parents[1]

_RUNNER = """
import faulthandler, os, signal, sys, webbrowser
sys.path.insert(0, sys.argv.pop(1))
# SIGUSR1 prints the stack of every thread to the terminal.
faulthandler.register(signal.SIGUSR1, all_threads=True)
install = signal.signal
def watch(number, handler):
    if number == signal.SIGINT and str(getattr(handler, "__module__", "")).startswith("webview."):
        print("LIBRARY CTRL-C HANDLER INSTALLED", flush=True)
    return install(number, handler)
signal.signal = watch
def refuse(*args, **kwargs):
    print("BLOCKED browser launch", flush=True)
    return True
webbrowser.open = webbrowser.open_new = webbrowser.open_new_tab = refuse
from localm import appface
appface.start_app_face = lambda **kwargs: None
from localm.cli import console_main
sys.argv = ["localm"] + sys.argv[1:]
console_main()
"""


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _port_up(port: int) -> bool:
    with socket.socket() as s:
        s.settimeout(0.5)
        return s.connect_ex(("127.0.0.1", port)) == 0


def test_ctrl_c_stops_localm_with_the_app_window_open(tmp_path):
    import pty

    home = tmp_path / "home"
    home.mkdir()
    (home / "config.json").write_text(json.dumps(
        {"mode": "full", "update_url": "", "bugreport_upload_url": ""}), encoding="utf-8")
    env = dict(os.environ, LOCALM_HOME=str(home), PYTHONUNBUFFERED="1")
    if sys.platform != "darwin":
        env.update(QT_QPA_PLATFORM="offscreen", QTWEBENGINE_DISABLE_SANDBOX="1")
    port = _free_port()
    pid, terminal = pty.fork()
    if pid == 0:
        os.execve(sys.executable, [sys.executable, "-c", _RUNNER, str(_ROOT), "gui",
                                   "--no-model", "--isolated", "--debug", "-p", str(port)], env)
    output = bytearray()
    ended: list = []

    def read_until(done, seconds) -> bool:
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            if select.select([terminal], [], [], 0.1)[0]:
                try:
                    output.extend(os.read(terminal, 65536))
                except OSError:
                    time.sleep(0.05)
            if not ended:
                gone, status = os.waitpid(pid, os.WNOHANG)
                if gone:
                    ended.append(os.waitstatus_to_exitcode(status))
            if done():
                return True
        return False

    def tail() -> str:
        return output.decode("utf-8", "replace")[-3000:]

    try:
        # The window's page asks for the capabilities once it has loaded.
        assert read_until(lambda: b"/api/capabilities" in output or ended, 90) and not ended, (
            "the app window did not load its page:\n" + tail())
        mark = len(output)
        os.write(terminal, b"\x03")
        if not read_until(lambda: bool(ended), 40):
            said = tail()
            stacks_from = len(output)
            os.kill(pid, signal.SIGUSR1)
            read_until(lambda: bool(ended), 3)
            pytest.fail("still running after Ctrl+C:\n%s\n--- every thread's stack ---\n%s"
                        % (said, output[stacks_from:].decode("utf-8", "replace")))
        read_until(lambda: False, 0.5)
        after = output[mark:].decode("utf-8", "replace")
        assert ended == [0], tail()
        assert after.count("Stopping localm") == 1, after[-3000:]
        assert not _port_up(port)
        assert b"BLOCKED browser launch" not in output
        assert b"LIBRARY CTRL-C HANDLER INSTALLED" not in output, (
            "pywebview's own Ctrl+C handler still runs:\n" + tail())
    finally:
        if not ended:
            # A second Ctrl+C ends localm by itself; a killed one is restarted
            # by its crash watchdog.
            os.write(terminal, b"\x03")
            read_until(lambda: bool(ended), 10)
        if not ended:
            os.killpg(pid, signal.SIGKILL)
            os.waitpid(pid, 0)
        os.close(terminal)
