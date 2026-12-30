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
_probed: dict = {}


def cancel_idle_timer() -> None:
    global _idle_timer
    with _timer_lock:
        if _idle_timer is not None:
            _idle_timer.cancel()
            _idle_timer = None


def runtime_cpu_reason(choose_card: Optional[Callable] = None) -> Optional[str]:
    """Why PyTorch in the worker sees no GPU, or None when it sees one or cannot be asked
    (a warning is logged). *choose_card*: as for ``V1Runner.probe``. The first answer is kept for
    the life of this process. Never waits for a running job."""
    if "reason" in _probed:
        return _probed["reason"]
    if not lock.acquire(blocking=False):
        return None
    try:
        _probed["reason"] = runner.probe(choose_card=choose_card)
    except Exception as e:  # noqa: BLE001
        from localm.debuglog import logger
        logger.warning("ACE-Step v1: could not ask PyTorch for a GPU: %s: %s", type(e).__name__, e)
        return None
    finally:
        after_job(False)
        lock.release()
    return _probed["reason"]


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


def release_for_exit() -> None:
    """End the worker because this process ends, also in the middle of a job."""
    cancel_idle_timer()
    runner.shutdown(grace=0)


def is_busy() -> bool:
    """Whether a job holds ``lock``. Takes no lock."""
    return lock.locked()


def worker_pid() -> Optional[int]:
    """The live worker's process id; else the id of an earlier worker that kept running; else None."""
    pid = runner.pid
    if pid is not None and runner.is_alive():
        return pid
    return runner.survivor_pid()
