# SPDX-License-Identifier: AGPL-3.0-or-later
"""Plan mode on the Coder page: the plan approval card's answer (approve,
approve with auto-run, send back with a note) reaches the agent through the
session's confirm handler, and the switch state is reported as an event."""

from __future__ import annotations

import json
import time

import pytest
from fastapi.testclient import TestClient

from localm.plugins.coder.tools.interact import tool_exit_plan_mode
from tests.test_coder_session_controls import _owner, _start


pytestmark = pytest.mark.usefixtures("close_coder_sessions")

PLAN = "1. write hello.txt\n2. run the tests"


class _Scripted:
    model_id = "stub-model"
    native_tools = False
    supports_native_tools = True
    supports_grammar = False

    def __init__(self, script):
        self.script = list(script)
        self.last_usage = {"prompt_tokens": 1, "total_tokens": 2}

    def set_tools(self, defs):
        pass

    def _next(self):
        return self.script.pop(0) if self.script else "Done."

    def chat(self, messages, **kw):
        return self._next()

    def chat_stream(self, messages, **kw):
        yield self._next()


def _call(name, **args):
    return "<tool_call>" + json.dumps({"name": name, "args": args}) + "</tool_call>"


@pytest.fixture(autouse=True)
def _close_sessions(monkeypatch):
    from localm.plugins.coder import sessions as sessions_mod
    made = []
    original = sessions_mod.CoderSession.__init__

    def recording(self, *a, **k):
        original(self, *a, **k)
        made.append(self)

    monkeypatch.setattr(sessions_mod.CoderSession, "__init__", recording)
    yield
    for s in made:
        if not s.closed:
            s.close()


def _wait(cond, timeout=20):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if cond():
            return True
        time.sleep(0.02)
    return False


def _plan_session(app, client, owner, proj, script):
    sid = _start(client, owner, proj, auto_approve=True)
    s = app.state.coder_sessions.get(sid)
    s.agent.backend = _Scripted(script)
    r = client.post(f"/api/coder/sessions/{sid}/settings", headers=owner,
                    json={"plan_mode": True})
    assert r.status_code == 200 and r.json()["plan_mode"] is True
    return sid, s


def _pending_plan(s):
    assert _wait(lambda: any(e.get("type") == "confirm_request"
                             and e.get("tool") == "exit_plan_mode" for e in s.history))
    return next(e for e in s.history if e.get("type") == "confirm_request")


def _answer(client, owner, sid, confirm_id, **body):
    return client.post(f"/api/coder/sessions/{sid}/confirm", headers=owner,
                       json={"confirm_id": confirm_id, **body})


def _tool_texts(s):
    return "\n".join(str(m.get("content", "")) for m in s.agent._messages
                     if m["role"] == "user")


def test_the_plan_arrives_as_a_confirm_request_with_the_whole_plan(tmp_path, monkeypatch):
    app, proj, owner = _owner(tmp_path, monkeypatch)
    with TestClient(app) as client:
        sid, s = _plan_session(app, client, owner, proj,
                               [_call("exit_plan_mode", plan=PLAN), "Done."])
        assert s.send_message("add hello.txt") == "started"
        req = _pending_plan(s)
        assert req["args"] == {"plan": PLAN}
        _answer(client, owner, sid, req["confirm_id"], approved=False)
        assert _wait(lambda: not s.busy)


def test_approving_the_plan_leaves_plan_mode_and_the_task_executes(tmp_path, monkeypatch):
    app, proj, owner = _owner(tmp_path, monkeypatch)
    with TestClient(app) as client:
        sid, s = _plan_session(app, client, owner, proj, [
            _call("exit_plan_mode", plan=PLAN),
            _call("write_file", path="hello.txt", content="hi"),
            "Done."])
        s.send_message("add hello.txt")
        req = _pending_plan(s)
        assert not (proj / "hello.txt").exists()
        r = _answer(client, owner, sid, req["confirm_id"], approved=True, verdict="approve")
        assert r.status_code == 200
        assert _wait(lambda: not s.busy)
        assert (proj / "hello.txt").read_text(encoding="utf-8") == "hi"
        assert s.agent.plan_mode is False
        resolved = [e for e in s.history if e.get("type") == "confirm_resolved"]
        assert resolved[-1]["approved"] is True and resolved[-1]["verdict"] is None
        flips = [e["on"] for e in s.history if e.get("type") == "plan_mode"]
        assert flips == [True, False]


def test_sending_the_plan_back_keeps_plan_mode_and_hands_the_agent_the_note(tmp_path, monkeypatch):
    app, proj, owner = _owner(tmp_path, monkeypatch)
    with TestClient(app) as client:
        sid, s = _plan_session(app, client, owner, proj, [
            _call("exit_plan_mode", plan=PLAN),
            _call("write_file", path="hello.txt", content="hi"),
            "Waiting for a better plan."])
        s.send_message("add hello.txt")
        req = _pending_plan(s)
        r = _answer(client, owner, sid, req["confirm_id"], approved=False,
                    verdict="revise", feedback="also cover the error path")
        assert r.status_code == 200
        assert _wait(lambda: not s.busy)
        assert not (proj / "hello.txt").exists()
        assert s.agent.plan_mode is True
        assert "also cover the error path" in _tool_texts(s)
        resolved = [e for e in s.history if e.get("type") == "confirm_resolved"]
        assert resolved[-1]["approved"] is False and resolved[-1]["verdict"] == "revise"
        [note] = [e for e in s.history if e["type"] == "user"][1:]
        assert note["text"] == "also cover the error path" and note["answer"] is True
        assert s.history.index(note) > s.history.index(resolved[-1])


def test_a_plain_rejection_still_tells_the_agent_to_revise(tmp_path, monkeypatch):
    app, proj, owner = _owner(tmp_path, monkeypatch)
    with TestClient(app) as client:
        sid, s = _plan_session(app, client, owner, proj,
                               [_call("exit_plan_mode", plan=PLAN), "ok"])
        s.send_message("add hello.txt")
        req = _pending_plan(s)
        _answer(client, owner, sid, req["confirm_id"], approved=False)
        assert _wait(lambda: not s.busy)
        assert "did not approve the plan" in _tool_texts(s)
        assert s.agent.plan_mode is True


def test_approve_and_auto_run_switches_auto_run_on_for_the_task(tmp_path, monkeypatch):
    app, proj, owner = _owner(tmp_path, monkeypatch)
    with TestClient(app) as client:
        sid, s = _plan_session(app, client, owner, proj,
                               [_call("exit_plan_mode", plan=PLAN), "Done."])
        s.send_message("add hello.txt")
        req = _pending_plan(s)
        _answer(client, owner, sid, req["confirm_id"], approved=True, verdict="autorun")
        assert _wait(lambda: not s.busy)
        assert "switched on auto-run" in _tool_texts(s)
        assert s.agent.plan_mode is False
        resolved = [e for e in s.history if e.get("type") == "confirm_resolved"]
        assert resolved[-1]["verdict"] == "autorun"


def test_a_verdict_that_contradicts_the_answer_is_ignored(tmp_path, monkeypatch):
    app, proj, owner = _owner(tmp_path, monkeypatch)
    with TestClient(app) as client:
        sid, s = _plan_session(app, client, owner, proj,
                               [_call("exit_plan_mode", plan=PLAN), "ok"])
        s.send_message("add hello.txt")
        req = _pending_plan(s)
        _answer(client, owner, sid, req["confirm_id"], approved=False, verdict="autorun")
        assert _wait(lambda: not s.busy)
        assert "switched on auto-run" not in _tool_texts(s)
        assert s.agent.plan_mode is True


def test_the_confirm_route_refuses_an_unknown_verdict(tmp_path, monkeypatch):
    app, proj, owner = _owner(tmp_path, monkeypatch)
    with TestClient(app) as client:
        sid = _start(client, owner, proj)
        r = _answer(client, owner, sid, "x", approved=True, verdict="yolo")
        assert r.status_code == 422


def test_a_verdict_on_another_tools_confirmation_changes_nothing(tmp_path, monkeypatch):
    app, proj, owner = _owner(tmp_path, monkeypatch)
    with TestClient(app) as client:
        sid = _start(client, owner, proj)
        s = app.state.coder_sessions.get(sid)
        s.agent.backend = _Scripted([_call("write_file", path="a.txt", content="x"), "ok"])
        s.send_message("write a.txt")
        assert _wait(lambda: any(e.get("type") == "confirm_request" for e in s.history))
        req = next(e for e in s.history if e.get("type") == "confirm_request")
        _answer(client, owner, sid, req["confirm_id"], approved=True, verdict="autorun")
        assert _wait(lambda: not s.busy)
        assert (proj / "a.txt").exists()
        resolved = [e for e in s.history if e.get("type") == "confirm_resolved"]
        assert resolved[-1]["verdict"] is None


def test_a_handler_that_answers_only_yes_or_no_still_approves(tmp_path):
    class _Agent:
        plan_mode = True
        parent = None
        confirm_handler = staticmethod(lambda call: True)

        def set_plan_mode(self, on):
            self.plan_mode = on

    agent = _Agent()
    res = tool_exit_plan_mode(tmp_path, plan=PLAN, _session=agent, _interactive=False)
    assert res.success and "approved the plan" in res.output
    assert agent.plan_mode is False


def test_the_first_answer_to_a_plan_stays(tmp_path, monkeypatch):
    from localm.plugins.coder.sessions import _PendingConfirm
    app, proj, owner = _owner(tmp_path, monkeypatch)
    with TestClient(app) as client:
        sid = _start(client, owner, proj)
        s = app.state.coder_sessions.get(sid)
        pending = _PendingConfirm(id="p1", tool="exit_plan_mode", args={"plan": PLAN}, diff=None)
        s._pending["p1"] = pending
        assert s.answer_confirm("p1", True, verdict="autorun")
        assert pending.verdict == "autorun"
        assert not s.answer_confirm("p1", False, verdict="revise", feedback="x")
        assert (pending.approved, pending.verdict, pending.feedback) == (True, "autorun", "")
