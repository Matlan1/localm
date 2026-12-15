# SPDX-License-Identifier: AGPL-3.0-or-later
"""The one ACE-Step v1 worker of this process, shared by every caller.

``lock`` serialises use of ``runner``. The worker exits after ``IDLE_UNLOAD_SECONDS`` without
use (``arm_idle_timer``), when a job is cancelled (``after_job``), on ``free()``, or when
this process exits.
"""

from __future__ import annotations

import threading
from typing import Callable, Optional

from .runner import V1Runner

IDLE_UNLOAD_SECONDS = 600.0
WAIT_POLL_SECONDS = 0.25

runner = V1Runner()
lock = threading.Lock()
_idle_timer: Optional[threading.Timer] = None
_timer_lock = threading.Lock()


def cancel_idle_timer() -> None:
    global _idle_timer
    with _timer_lock:
        if _idle_timer is not None:
            _idle_timer.cancel()
            _idle_timer = None


def arm_idle_timer(seconds: Optional[float] = None) -> None:
    """(Re)start the countdown after which an unused worker is stopped."""
    global _idle_timer
    with _timer_lock:
        if _idle_timer is not None:
            _idle_timer.cancel()
        t = threading.Timer(IDLE_UNLOAD_SECONDS if seconds is None else seconds, _idle_unload)
        t.daemon = True
        t.name = "localm-acestep-v1-idle"
        _idle_timer = t
        t.start()


def after_job(cancelled: bool) -> None:
    """End a job's use of ``runner``: stop the worker when the job was *cancelled* (Stop frees
    the GPU), else (re)start the idle countdown while it runs. Caller must hold ``lock``."""
    if cancelled:
        cancel_idle_timer()
        runner.shutdown()
    elif runner.is_alive():
        arm_idle_timer()


def _idle_unload() -> None:
    if lock.acquire(blocking=False):
        try:
            runner.shutdown()
        finally:
            lock.release()


def free(cancel_check: Optional[Callable[[], bool]] = None) -> bool:
    """Stop the worker, waiting for a running job to finish first. True once no worker is
    running; False when *cancel_check* turned true while waiting."""
    while not lock.acquire(timeout=WAIT_POLL_SECONDS):
        if cancel_check is not None and cancel_check():
            return False
    try:
        cancel_idle_timer()
        runner.shutdown()
        return worker_pid() is None
    finally:
        lock.release()


def free_if_idle() -> Optional[bool]:
    """Stop the worker when no job holds ``lock``, without waiting. None when a job holds it;
    otherwise True once no worker is running."""
    if not lock.acquire(blocking=False):
        return None
    try:
        cancel_idle_timer()
        runner.shutdown()
        return worker_pid() is None
    finally:
        lock.release()


def is_busy() -> bool:
    """Whether a job holds ``lock``. Takes no lock."""
    return lock.locked()


def worker_pid() -> Optional[int]:
    """The live worker's process id; else the id of an earlier worker that kept running; else None."""
    pid = runner.pid
    if pid is not None and runner.is_alive():
        return pid
    return runner.survivor_pid()
