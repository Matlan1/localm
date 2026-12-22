# SPDX-License-Identifier: AGPL-3.0-or-later
"""Helper subprocess for test_stall_server: the real `localm gui` server (no
window, no tray icon, no model) that freezes itself in three ways and prints
what its stall watch recorded, one JSON object per line. NOT a test module.

Usage: python _freeze_server.py <port>
"""
import ctypes
import json
import os
import sys
import threading
import time
from pathlib import Path

# Import localm from this worktree rather than the editable install.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def hold_gil_in_a_c_call(seconds):
    if sys.platform == "win32":
        ctypes.PyDLL("kernel32").Sleep(int(seconds * 1000))
    else:
        ctypes.PyDLL(None).usleep(int(seconds * 1_000_000))


def block_the_event_loop(seconds):
    time.sleep(seconds)


def loop_in_python(seconds):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        pass


def _say(**facts):
    print(json.dumps(facts), flush=True)


def _wait(pred, seconds):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if pred():
            return True
        time.sleep(0.05)
    return False


def _drive():
    from localm.inference import _stall_watch as sw
    from localm.inference import http_server as hs
    _wait(lambda: sw._WATCH is not None and sw._WATCH.helper_ready
          and hs._hang_dump_loop is not None, 90)
    watch = sw._WATCH
    _say(ready=bool(watch and watch.helper_ready),
         note=watch.helper_note if watch else "no stall watch runs",
         helper=watch._link.pid if watch else None)
    if not (watch and watch.helper_ready):
        os._exit(3)
    time.sleep(1.5)
    loop = hs._hang_dump_loop
    for name, start in (
            ("c", lambda: threading.Thread(target=hold_gil_in_a_c_call, args=(4,),
                                           name="freeze-thread").start()),
            ("loop", lambda: loop.call_soon_threadsafe(block_the_event_loop, 5)),
            ("python", lambda: loop.call_soon_threadsafe(loop_in_python, 5))):
        before = {r["id"] for r in watch.records()}

        def new(before=before):
            return [r for r in watch.records() if r["id"] not in before and not r["ongoing"]]
        start()
        _wait(new, 25)
        time.sleep(1.5)
        for rec in new():
            _say(freeze=name, **{k: rec[k] for k in (
                "id", "kind", "cause", "where", "brief", "source", "source_note", "seconds",
                "frames")})
    os._exit(0)


if __name__ == "__main__":
    from localm import appface
    from localm.cli import main
    appface.start_app_face = lambda *a, **k: None
    threading.Thread(target=_drive, name="freeze-driver", daemon=True).start()
    sys.argv = ["localm", "gui", "--no-model", "--no-browser", "--isolated", "--port", sys.argv[1]]
    main()
