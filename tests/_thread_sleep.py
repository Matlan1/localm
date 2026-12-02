"""A ``time.sleep`` stand-in that only answers the thread that installed it.

``monkeypatch.setattr(time, "sleep", ...)`` replaces the sleep of every thread in
the process. A daemon thread another test started and left running (the comgr
temp watcher sleeps 2 s between sweeps) then calls the stand-in too, and a test
that asserts on what was recorded sees a sleep its own code never made. Wrap the
stand-in with :func:`own_thread_only` at the point the test installs it: the
installing thread gets the stand-in, every other thread gets the real sleep.
"""

from __future__ import annotations

import threading
import time
from typing import Callable

_REAL_SLEEP = time.sleep


def own_thread_only(stand_in: Callable[..., object]) -> Callable[..., object]:
    owner = threading.current_thread()

    def sleep(*args, **kwargs):
        if threading.current_thread() is owner:
            return stand_in(*args, **kwargs)
        return _REAL_SLEEP(*args, **kwargs)

    return sleep
