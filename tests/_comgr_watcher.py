"""Stop the comgr temp watcher thread a test started.

Code that spawns a GPU worker calls ``comgr_temp.watch()``, which starts a daemon
thread that sleeps ``_POLL_SECONDS`` between sweeps for up to ``_IDLE_POLLS``
idle polls (about five minutes). A test that reaches it and leaves the thread
running hands that thread to every later test in the same process, where its
``time.sleep`` calls are seen by any test that replaced ``time.sleep``.

``watching_stopped_at_teardown`` is the autouse fixture body a test file that
reaches ``watch()`` uses: the thread polls fast while the test runs and is gone
before the next test starts. The module has no stop function of its own; the loop
reads ``_IDLE_POLLS`` on every pass, so ending the idle budget ends the thread.
"""

from __future__ import annotations

import pytest

from localm import comgr_temp

_JOIN_SECONDS = 10.0


def stop_comgr_watcher() -> None:
    thread = comgr_temp._watcher
    if thread is None or not thread.is_alive():
        return
    saved = comgr_temp._IDLE_POLLS
    comgr_temp._IDLE_POLLS = 0
    try:
        thread.join(_JOIN_SECONDS)
    finally:
        comgr_temp._IDLE_POLLS = saved
    assert not thread.is_alive(), "the comgr temp watcher did not stop"


def watching_stopped_at_teardown(monkeypatch: pytest.MonkeyPatch):
    """Generator body for an autouse fixture: short poll while the test runs, the
    watcher stopped after it."""
    monkeypatch.setattr(comgr_temp, "_POLL_SECONDS", 0.05)
    # A background probe the test's own code started may call watch() after the
    # stop below; a short idle budget makes such a thread end by itself.
    monkeypatch.setattr(comgr_temp, "_IDLE_POLLS", 40)
    yield
    stop_comgr_watcher()
