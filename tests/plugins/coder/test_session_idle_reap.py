# SPDX-License-Identifier: AGPL-3.0-or-later
"""SessionManager.reap_idle() closes and removes a session that has gone idle (no
_push() activity) past a threshold, so a GUI coder session the user abandons
without an explicit DELETE - a closed tab, a killed browser - still writes the
"session ended" audit record a normally-ended session gets.

It is called opportunistically from list(), so no background thread or shutdown
hook is involved.
"""

from __future__ import annotations

from pathlib import Path

from localm.plugins.coder.sessions import CoderSession, SessionManager, _IDLE_REAP_SECONDS

import pytest


pytestmark = pytest.mark.usefixtures("close_coder_sessions")


@pytest.fixture(autouse=True)
def _first_party_plugins_available(monkeypatch):
    """Every first-party plugin counts as installed and enabled, so code that
    reaches one through ``localm.plugins.lookup`` runs in this file's tests."""
    monkeypatch.setattr("localm.plugins.lookup.is_available", lambda name: True)



class _StubBackend:
    model_id = "stub-model"
    native_tools = False

    def set_tools(self, defs):
        pass


def _session(tmp_path: Path) -> CoderSession:
    return CoderSession(tmp_path, _StubBackend(), mode="privacy", auto_verify=False)


def test_reap_idle_leaves_a_recently_active_session_alone(tmp_path):
    mgr = SessionManager()
    s = mgr.create(_session(tmp_path))
    now = s.last_activity_at + 10   # well under the threshold
    assert mgr.reap_idle(max_idle_s=_IDLE_REAP_SECONDS, now=now) == []
    assert mgr.get(s.id) is not None
    assert s.closed is False


def test_reap_idle_closes_and_removes_a_session_past_the_threshold(tmp_path):
    """An abandoned session is closed and removed from
    SessionManager._sessions."""
    mgr = SessionManager()
    s = mgr.create(_session(tmp_path))
    now = s.last_activity_at + _IDLE_REAP_SECONDS + 1
    assert mgr.reap_idle(max_idle_s=_IDLE_REAP_SECONDS, now=now) == [s.id]
    assert mgr.get(s.id) is None
    assert s.closed is True


def test_reap_idle_never_touches_a_busy_session(tmp_path):
    """A session running a long task (a slow model, a big verify) is not
    reaped, even when it has pushed no new event for longer than the
    threshold."""
    mgr = SessionManager()
    s = mgr.create(_session(tmp_path))
    s.busy = True
    now = s.last_activity_at + _IDLE_REAP_SECONDS + 1
    assert mgr.reap_idle(max_idle_s=_IDLE_REAP_SECONDS, now=now) == []
    assert mgr.get(s.id) is not None
    assert s.closed is False


def test_a_push_resets_the_idle_clock(tmp_path):
    s = _session(tmp_path)
    stale = s.last_activity_at
    s._push({"type": "info", "text": "still here"})
    assert s.last_activity_at > stale


def test_list_opportunistically_reaps_without_a_background_thread(tmp_path):
    """An ordinary list() call performs the sweep; there is no timer to start
    or stop."""
    mgr = SessionManager()
    s = mgr.create(_session(tmp_path))
    s.last_activity_at -= (_IDLE_REAP_SECONDS + 1)   # force idle, no real wait
    assert mgr.list() == []
    assert mgr.get(s.id) is None


def test_a_session_that_turns_busy_before_its_turn_to_be_reaped_is_kept(tmp_path):
    """The idle ids are taken once; a session that was used again while an
    earlier session's close() ran must not be closed under its user."""
    mgr = SessionManager()
    s = mgr.create(_session(tmp_path))
    s.last_activity_at -= (_IDLE_REAP_SECONDS + 1)
    real_ids = mgr._idle_ids

    def _ids_then_busy(max_idle_s, now=None):
        ids = real_ids(max_idle_s, now)
        s.busy = True
        return ids

    mgr._idle_ids = _ids_then_busy
    assert mgr.reap_idle() == []
    assert mgr.get(s.id) is s
    assert s.closed is False


def test_a_reaper_thread_that_cannot_start_does_not_wedge_later_reaps(
        tmp_path, monkeypatch):
    import threading
    mgr = SessionManager()
    s = mgr.create(_session(tmp_path))
    s.last_activity_at -= (_IDLE_REAP_SECONDS + 1)

    def _no_thread(*a, **k):
        raise RuntimeError("can't start new thread")

    monkeypatch.setattr(threading, "Thread", _no_thread)
    assert mgr.reap_idle_in_background() is False
    monkeypatch.undo()
    assert mgr._reaping is False
    assert mgr.reap_idle_in_background() is True
    deadline = __import__("time").monotonic() + 10
    while mgr.get(s.id) is not None and __import__("time").monotonic() < deadline:
        __import__("time").sleep(0.02)
    assert mgr.get(s.id) is None


def _wait_until_gone(mgr, session_id):
    import time
    deadline = time.monotonic() + 10
    while mgr.get(session_id) is not None and time.monotonic() < deadline:
        time.sleep(0.02)
    return mgr.get(session_id) is None


def test_the_browser_tab_listing_reaps_an_abandoned_session(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from localm.plugins.builtin.browser.plug import _viewable_agent_browsers

    mgr = SessionManager()
    s = mgr.create(_session(tmp_path))
    s.last_activity_at -= (_IDLE_REAP_SECONDS + 1)
    monkeypatch.setattr(
        "localm.plugins.builtin.coder.plug._principal_from_request",
        lambda request: (True, "owner"))
    request = SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(coder_sessions=mgr)))
    assert _viewable_agent_browsers(request) == []
    assert _wait_until_gone(mgr, s.id)
    assert s.closed is True


def test_the_unload_attribution_probe_reaps_an_abandoned_session(tmp_path, monkeypatch):
    from localm.inference import http_server as hs

    mgr = SessionManager()
    s = mgr.create(_session(tmp_path))
    s.last_activity_at -= (_IDLE_REAP_SECONDS + 1)
    monkeypatch.setattr(hs, "_coder_session_manager", mgr)
    assert hs._coder_sessions_using("m") == []
    assert _wait_until_gone(mgr, s.id)
    assert s.closed is True
