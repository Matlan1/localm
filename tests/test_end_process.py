# SPDX-License-Identifier: AGPL-3.0-or-later
"""How localm ends its own process (localm.debuglog.end_process), as the Stop
button, the tray's Quit and the window's close do through _do_shutdown."""

from __future__ import annotations

import os
import subprocess
import sys
import time
from types import ModuleType

import pytest

from localm import debuglog

#: The real step, taken before the suite's fixture replaces it.
_EXIT_PAST_DOTNET = debuglog._exit_past_dotnet


class _Left(BaseException):
    pass


def test_the_log_is_written_out_right_before_the_exit(monkeypatch):
    done: list = []

    def leave(code):
        done.append(code)
        raise _Left

    monkeypatch.setattr("localm.debuglog.flush_log_handlers", lambda: done.append("log"))
    monkeypatch.setattr("os._exit", leave)

    with pytest.raises(_Left):
        debuglog.end_process(7)

    assert done == ["log", 7]


@pytest.mark.skipif(sys.platform != "win32", reason="ExitProcess is Windows only")
def test_with_dotnet_loaded_the_process_ends_through_exitprocess(monkeypatch):
    done: list = []

    def leave(code):
        done.append(code)
        raise _Left

    monkeypatch.setattr(debuglog, "_exit_past_dotnet", _EXIT_PAST_DOTNET)
    def fell_through(code):
        done.append("os._exit")
        raise _Left

    monkeypatch.setattr("_winapi.ExitProcess", leave)
    monkeypatch.setattr("os._exit", fell_through)
    monkeypatch.setitem(sys.modules, "clr", ModuleType("clr"))

    with pytest.raises(_Left):
        debuglog.end_process(7)

    assert done == [7]


@pytest.mark.skipif(sys.platform != "win32", reason="ExitProcess is Windows only")
def test_a_test_that_stubs_os_exit_is_not_ended_by_the_dotnet_step(monkeypatch):
    done: list = []

    def leave(code):
        done.append(code)
        raise _Left

    monkeypatch.setitem(sys.modules, "clr", ModuleType("clr"))
    monkeypatch.setattr("_winapi.ExitProcess", lambda code: done.append("ExitProcess"))
    monkeypatch.setattr("os._exit", leave)

    with pytest.raises(_Left):
        debuglog.end_process(7)

    assert done == [7]


@pytest.mark.skipif(sys.platform != "win32", reason="the .NET runtime is Windows only")
def test_a_stop_does_not_wait_for_the_dotnet_runtime(tmp_path):
    pytest.importorskip("clr_loader")
    child = (
        "import time, clr\n"
        "from localm.inference import http_server as hs\n"
        "hs._shutdown_teardown = lambda **k: print(time.time(), flush=True)\n"
        "hs._do_shutdown()\n")
    done = subprocess.run([sys.executable, "-c", child], capture_output=True, text=True,
                          env=dict(os.environ, LOCALM_HOME=str(tmp_path)),
                          creationflags=subprocess.CREATE_NO_WINDOW, timeout=120)
    ended = time.time()
    assert done.returncode == 0, done.stderr
    assert ended - float(done.stdout.split()[0]) < 1.5
