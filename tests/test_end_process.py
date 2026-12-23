# SPDX-License-Identifier: AGPL-3.0-or-later
"""How localm ends its own process (localm.debuglog.end_process), as the Stop
button, the tray's Quit and the window's close do through _do_shutdown."""

from __future__ import annotations

import os
import subprocess
import sys
import time

import pytest

from localm import debuglog


class _Left(BaseException):
    pass


def test_the_log_is_written_out_right_before_the_exit(monkeypatch):
    done: list = []

    def leave(code):
        done.append(code)
        raise _Left

    monkeypatch.setattr("localm.debuglog.flush_log_handlers", lambda: done.append("log"))
    monkeypatch.setattr("os._exit", leave)
    monkeypatch.delitem(sys.modules, "clr", raising=False)

    with pytest.raises(_Left):
        debuglog.end_process(7)

    assert done == ["log", 7]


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
