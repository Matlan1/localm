# SPDX-License-Identifier: AGPL-3.0-or-later
"""GUI coder approval cards wait for the user by default: an unanswered card
stays pending until it is answered, and a stop or a close of the session ends
the wait as a rejection, also for a card asked after the stop."""

from __future__ import annotations

import threading
import time

import pytest
from fastapi.testclient import TestClient

from localm.config import DEFAULT_CONFIG
from localm.plugins.coder.parser import ToolCall
from tests.plugins.coder.test_gui_session_matrix_fixes import (  # noqa: F401
    _close_sessions, _session)
from tests.test_coder_session_controls import _owner


pytestmark = pytest.mark.usefixtures("close_coder_sessions")


def _call():
    return ToolCall(name="write_file", raw="", start=0, end=0,
                    args={"path": "a.txt", "content": "x"})


def _ask_in_thread(s, agent=None):
    box: dict = {}

    def _run():
        box["approved"] = s._confirm(_call(), agent=agent)

    t = threading.Thread(target=_run, daemon=True)
    t.start()
    return t, box


def _wait_for_pending(s, timeout=5.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        with s._lock:
            ids = list(s._pending)
        if ids:
            return ids[0]
        time.sleep(0.01)
    raise AssertionError("the card was never registered")


@pytest.fixture
def default_config(monkeypatch):
    monkeypatch.setattr("localm.config.load_config", lambda: dict(DEFAULT_CONFIG))


def test_the_shipped_default_waits_for_the_user():
    assert DEFAULT_CONFIG["coder_confirm_timeout"] == 0


def test_an_unanswered_card_stays_pending_until_it_is_answered(
        tmp_path, monkeypatch, default_config):
    app, proj, owner = _owner(tmp_path, monkeypatch)
    with TestClient(app) as client:
        s = _session(app, client, owner, proj)
        t, box = _ask_in_thread(s)
        cid = _wait_for_pending(s)
        t.join(1.0)
        assert t.is_alive(), "the card stopped waiting without an answer"
        assert s.answer_confirm(cid, approved=True)
        t.join(5.0)
        assert not t.is_alive() and box["approved"] is True
        resolved = [e for e in s.history if e.get("type") == "confirm_resolved"]
        assert resolved[-1]["approved"] is True and resolved[-1]["timed_out"] is False


def test_stopping_the_session_ends_a_pending_card(tmp_path, monkeypatch, default_config):
    app, proj, owner = _owner(tmp_path, monkeypatch)
    with TestClient(app) as client:
        s = _session(app, client, owner, proj)
        t, box = _ask_in_thread(s)
        _wait_for_pending(s)
        s.stop()
        t.join(5.0)
        assert not t.is_alive() and box["approved"] is False
        resolved = [e for e in s.history if e.get("type") == "confirm_resolved"]
        assert resolved[-1]["approved"] is False and resolved[-1]["timed_out"] is False
        assert s._pending == {}


def test_closing_the_session_ends_a_pending_sub_agent_card(
        tmp_path, monkeypatch, default_config):
    app, proj, owner = _owner(tmp_path, monkeypatch)
    with TestClient(app) as client:
        s = _session(app, client, owner, proj)
        t, box = _ask_in_thread(s, agent="helper")
        _wait_for_pending(s)
        s.close()
        t.join(5.0)
        assert not t.is_alive() and box["approved"] is False


def test_a_card_asked_after_a_stop_does_not_wait(tmp_path, monkeypatch, default_config):
    app, proj, owner = _owner(tmp_path, monkeypatch)
    with TestClient(app) as client:
        s = _session(app, client, owner, proj)
        s.stop()
        t, box = _ask_in_thread(s)
        t.join(5.0)
        assert not t.is_alive(), "a card asked after the stop waits for an answer"
        assert box["approved"] is False


def test_a_card_asked_after_a_close_does_not_wait(tmp_path, monkeypatch, default_config):
    app, proj, owner = _owner(tmp_path, monkeypatch)
    with TestClient(app) as client:
        s = _session(app, client, owner, proj)
        s.close()
        t, box = _ask_in_thread(s, agent="helper")
        t.join(5.0)
        assert not t.is_alive(), "a card asked after the close waits for an answer"
        assert box["approved"] is False


def _ask_turns_in_thread(s):
    box: dict = {}
    t = threading.Thread(target=lambda: box.update(answer=s._ask_turn_limit(10, 10, 10)),
                         daemon=True)
    t.start()
    return t, box


def test_the_turn_limit_card_waits_until_it_is_answered(tmp_path, monkeypatch, default_config):
    app, proj, owner = _owner(tmp_path, monkeypatch)
    with TestClient(app) as client:
        s = _session(app, client, owner, proj)
        t, box = _ask_turns_in_thread(s)
        cid = _wait_for_pending(s)
        t.join(1.0)
        assert t.is_alive(), "the turn-limit card stopped waiting without an answer"
        assert s.answer_confirm(cid, approved=True, extend_by=5)
        t.join(5.0)
        assert box["answer"] == 5


def test_stopping_the_session_ends_a_pending_turn_limit_card(
        tmp_path, monkeypatch, default_config):
    from localm.plugins.coder.turn_limit import STOP
    app, proj, owner = _owner(tmp_path, monkeypatch)
    with TestClient(app) as client:
        s = _session(app, client, owner, proj)
        t, box = _ask_turns_in_thread(s)
        _wait_for_pending(s)
        s.stop()
        t.join(5.0)
        assert not t.is_alive() and box["answer"] == STOP

def test_a_sub_agent_card_asked_after_its_run_was_stopped_does_not_wait(
        tmp_path, monkeypatch, default_config):
    from localm.plugins.coder.confirm import invoke_confirm
    app, proj, owner = _owner(tmp_path, monkeypatch)
    with TestClient(app) as client:
        s = _session(app, client, owner, proj)

        class _Child:
            parent = s.agent

            @property
            def stop_pending(self):
                return self.parent.stop_pending

        s.stop()
        box: dict = {}
        t = threading.Thread(target=lambda: box.update(approved=invoke_confirm(
            s._confirm, _call(), agent="helper", asker=_Child())), daemon=True)
        t.start()
        t.join(5.0)
        assert not t.is_alive(), "a sub-agent card asked after the stop waits for an answer"
        assert box["approved"] is False


def test_a_turn_limit_card_asked_after_a_stop_does_not_wait(
        tmp_path, monkeypatch, default_config):
    from localm.plugins.coder.turn_limit import STOP
    app, proj, owner = _owner(tmp_path, monkeypatch)
    with TestClient(app) as client:
        s = _session(app, client, owner, proj)
        s.stop()
        t, box = _ask_turns_in_thread(s)
        t.join(5.0)
        assert not t.is_alive(), "a turn-limit card asked after the stop waits"
        assert box["answer"] == STOP


def _stop_just_before_the_card_is_registered(s, monkeypatch):
    """Stop the session at the exact point the asking thread has decided to ask
    and has not yet put its card where stop() finds it."""
    register = s._register_pending
    fired: list = []

    def late(pending):
        fired.append(pending.id)
        s.stop()
        register(pending)

    monkeypatch.setattr(s, "_register_pending", late)
    return fired


def test_a_stop_just_before_the_confirmation_card_is_registered_ends_the_wait(
        tmp_path, monkeypatch, default_config):
    app, proj, owner = _owner(tmp_path, monkeypatch)
    with TestClient(app) as client:
        s = _session(app, client, owner, proj)
        fired = _stop_just_before_the_card_is_registered(s, monkeypatch)
        t, box = _ask_in_thread(s)
        t.join(5.0)
        assert fired, "the stop was not injected"
        assert not t.is_alive(), "the card registered after the stop waits for an answer"
        assert box["approved"] is False


def test_a_stop_just_before_the_turn_limit_card_is_registered_ends_the_wait(
        tmp_path, monkeypatch, default_config):
    from localm.plugins.coder.turn_limit import STOP
    app, proj, owner = _owner(tmp_path, monkeypatch)
    with TestClient(app) as client:
        s = _session(app, client, owner, proj)
        fired = _stop_just_before_the_card_is_registered(s, monkeypatch)
        t, box = _ask_turns_in_thread(s)
        t.join(5.0)
        assert fired, "the stop was not injected"
        assert not t.is_alive(), "the turn-limit card registered after the stop waits"
        assert box["answer"] == STOP


@pytest.mark.parametrize("first", [True, False], ids=["yes", "no"])
def test_the_first_answer_stays(tmp_path, monkeypatch, default_config, first):
    from localm.plugins.coder.sessions import _PendingConfirm
    app, proj, owner = _owner(tmp_path, monkeypatch)
    with TestClient(app) as client:
        s = _session(app, client, owner, proj)
        pending = s._pending["c1"] = _PendingConfirm(id="c1", tool="run_shell", args={}, diff=None)
        assert s.answer_confirm("c1", first)
        r = client.post(f"/api/coder/sessions/{s.id}/confirm", headers=owner,
                        json={"confirm_id": "c1", "approved": not first, "always_allow": True})
        assert r.status_code == 409
        assert pending.approved is first
        assert s.allowed_tools == set()


def test_a_stop_wins_over_an_answer_not_yet_read(tmp_path, monkeypatch, default_config):
    from localm.plugins.coder.sessions import _PendingConfirm
    app, proj, owner = _owner(tmp_path, monkeypatch)
    with TestClient(app) as client:
        s = _session(app, client, owner, proj)
        plan = s._pending["p"] = _PendingConfirm(id="p", tool="exit_plan_mode", args={}, diff=None)
        checks = s._pending["c"] = _PendingConfirm(id="c", tool="project_checks", args={}, diff=None)
        assert s.answer_confirm("p", True, verdict="autorun")
        assert s.answer_confirm("c", True)
        s.stop()
        assert (plan.approved, plan.verdict) == (False, None)
        s.closed = True
        late = s._pending["l"] = _PendingConfirm(id="l", tool="project_checks", args={}, diff=None)
        assert s.answer_confirm("l", True)
        assert s._await_answer(late, own=True) is True
        assert (late.approved, late.run_checks) == (False, None)
        s.closed = False
        assert (checks.approved, checks.run_checks) == (False, None)
        assert not s.answer_confirm("p", True)


def test_an_answer_in_the_moment_the_time_runs_out_counts_whole(
        tmp_path, monkeypatch, default_config):
    from localm.plugins.coder.sessions import _PendingConfirm
    app, proj, owner = _owner(tmp_path, monkeypatch)
    with TestClient(app) as client:
        s = _session(app, client, owner, proj)
        pending = s._pending["c1"] = _PendingConfirm(id="c1", tool="run_shell", args={}, diff=None)

        def ran_out(timeout=None):
            assert s.answer_confirm("c1", True, always_allow=True)
            return False

        monkeypatch.setattr(pending.answered, "wait", ran_out)
        assert s._await_answer(pending, own=True) is True
        assert pending.approved is True and s.allowed_tools == {"run_shell"}
