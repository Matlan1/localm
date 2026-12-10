# SPDX-License-Identifier: AGPL-3.0-or-later
"""The coder's turn limit: 0 is no limit, a run someone can answer asks for more
turns at the limit (more turns, no limit, or stop), and a run nobody can answer
ends there with how to raise the limit.

A real Agent runs against a scripted backend that answers each LLM call with
canned text: a ``read_file`` tool call or a final answer."""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

from localm.plugins.coder import turn_limit
from localm.plugins.coder.audit import SessionMode
from tests.conftest import final_answer as _final_answer


pytestmark = pytest.mark.usefixtures("close_coder_sessions")


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCALM_HOME", str(tmp_path / "home"))
    import localm.config as cfg
    monkeypatch.setattr(cfg, "HOME_DIR", tmp_path / "home")
    monkeypatch.setattr(cfg, "MODELS_DIR", tmp_path / "home" / "models")
    monkeypatch.setattr(cfg, "CONFIG_FILE", tmp_path / "home" / "config.json")
    monkeypatch.setattr(cfg, "REGISTRY_FILE", tmp_path / "home" / "registry.json")
    return tmp_path / "home"


class _Scripted:
    """One canned response per LLM call, in order; the last one repeats."""

    model_id = "test-model"
    native_tools = False
    supports_native_tools = True
    supports_grammar = False
    last_usage = {"total_tokens": 5}

    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = 0

    def context_capacity(self):
        return 32768

    def chat(self, messages, **kw):
        r = self.responses[min(self.calls, len(self.responses) - 1)]
        self.calls += 1
        return r

    def chat_stream(self, messages, **kw):
        yield self.chat(messages, **kw)

    def set_tools(self, tool_defs):
        pass


def _read(path: str) -> str:
    return "<tool_call>" + json.dumps(
        {"name": "read_file", "args": {"path": path}}) + "</tool_call>"


def _workspace(tmp_path, count):
    work = tmp_path / "work"
    work.mkdir()
    for i in range(max(count, 60)):
        (work / f"f{i}.txt").write_text(f"line {i}\n", encoding="utf-8")
    return work


def _agent(work, backend, max_turns, **kw):
    from localm.plugins.coder.agent import Agent
    return Agent(backend, cwd=work, auto_approve=True, self_verify=False,
                 max_turns=max_turns, mode=SessionMode.LOG, **kw)


def _reads_then_answer(n):
    """*n* replies that each read another file, then a final answer."""
    return [_read(f"f{i}.txt") for i in range(n)] + ["All read."]


class _Asker:
    """A turn-limit asker that gives the scripted answers in order."""

    def __init__(self, *answers):
        self.answers = list(answers)
        self.asked = []

    def __call__(self, used, limit, default):
        self.asked.append((used, limit, default))
        return self.answers.pop(0)


def _user_texts(agent):
    return [str(m.get("content", "")) for m in agent._messages if m["role"] == "user"]


# ---- 0 is no turn limit ---------------------------------------------------

def test_max_turns_0_runs_past_the_old_default_to_the_answer(home, tmp_path):
    work = _workspace(tmp_path, 5)
    backend = _Scripted(_reads_then_answer(45))
    agent = _agent(work, backend, max_turns=0)

    reply = agent.run_task("Read the files many times.")

    assert _final_answer(reply) == "All read."
    assert backend.calls == 46
    assert agent.turns == 46
    assert agent.last_run_ok is True
    assert agent.turn_budget is None
    assert not any(t.startswith("[turn budget]") for t in _user_texts(agent))


def test_max_turns_must_be_a_whole_number_of_0_or_more():
    for bad in (-1, True, 2.5, "x", "-3", "2.5", None):
        with pytest.raises(ValueError, match="0 for no turn limit"):
            turn_limit.validate_max_turns(bad)
    for good, n in ((0, 0), (7, 7), (7.0, 7), ("7", 7), (" 20 ", 20), ("20.0", 20)):
        assert turn_limit.validate_max_turns(good) == n


def test_an_agent_takes_a_whole_float_limit_as_an_int(home, tmp_path):
    agent = _agent(_workspace(tmp_path, 1), _Scripted(["x"]), max_turns=6.0)
    assert agent.max_turns == 6 and type(agent.max_turns) is int
    assert agent.turn_budget == 4


def test_an_agent_refuses_a_negative_max_turns(home, tmp_path):
    with pytest.raises(ValueError):
        _agent(_workspace(tmp_path, 1), _Scripted(["x"]), max_turns=-1)


# ---- the ask at the limit -------------------------------------------------

def test_more_turns_at_the_limit_lets_the_task_finish(home, tmp_path):
    work = _workspace(tmp_path, 5)
    backend = _Scripted(_reads_then_answer(4))
    agent = _agent(work, backend, max_turns=3)
    agent.turn_limit_asker = asker = _Asker(2)

    reply = agent.run_task("Read the files.")

    assert asker.asked == [(3, 3, 3)]
    assert _final_answer(reply) == "All read."
    assert backend.calls == 5
    assert agent.last_run_ok is True


def test_the_limit_is_asked_again_after_the_turns_given_run_out(home, tmp_path):
    work = _workspace(tmp_path, 5)
    backend = _Scripted(_reads_then_answer(6))
    agent = _agent(work, backend, max_turns=3)
    agent.turn_limit_asker = asker = _Asker(2, 2)

    reply = agent.run_task("Read the files.")

    assert asker.asked == [(3, 3, 3), (5, 5, 3)]
    assert _final_answer(reply) == "All read."
    assert backend.calls == 7


def test_no_limit_at_the_limit_lifts_it_for_the_rest_of_the_task(home, tmp_path):
    work = _workspace(tmp_path, 5)
    backend = _Scripted(_reads_then_answer(20))
    agent = _agent(work, backend, max_turns=3)
    agent.turn_limit_asker = asker = _Asker(0)

    reply = agent.run_task("Read the files.")

    assert asker.asked == [(3, 3, 3)]
    assert _final_answer(reply) == "All read."
    assert backend.calls == 21
    # The next task has the configured limit again.
    agent.turn_limit_asker = None
    backend.responses = _reads_then_answer(10)
    backend.calls = 0
    reply = agent.run_task("Again.")
    assert "[max_turns=3 reached]" in reply


def test_stop_at_the_limit_is_a_user_stop_not_a_failure(home, tmp_path):
    work = _workspace(tmp_path, 5)
    backend = _Scripted(_reads_then_answer(10))
    agent = _agent(work, backend, max_turns=3)
    agent.turn_limit_asker = _Asker(turn_limit.STOP)

    reply = agent.run_task("Read the files.")

    assert "[stopped by user at the turn limit (3 turns)]" in reply
    assert "max_turns=3 reached" not in reply
    assert agent.last_run_ok is False
    assert agent._user_stopped is True
    assert agent._had_any_failure is False
    assert backend.calls == 3 + 1      # the closing account, no tool run


def test_no_answer_at_the_limit_ends_as_a_run_nobody_could_ask(home, tmp_path):
    work = _workspace(tmp_path, 5)
    backend = _Scripted(_reads_then_answer(10))
    agent = _agent(work, backend, max_turns=3)
    agent.turn_limit_asker = _Asker(None)

    reply = agent.run_task("Read the files.")

    assert "[max_turns=3 reached]" in reply
    assert "0 means no turn limit" in reply
    assert agent._user_stopped is False
    assert agent._had_any_failure is True


def test_a_failing_asker_counts_as_no_answer(home, tmp_path):
    work = _workspace(tmp_path, 5)
    agent = _agent(work, _Scripted(_reads_then_answer(10)), max_turns=2)

    def broken(used, limit, default):
        raise RuntimeError("the question broke")

    agent.turn_limit_asker = broken
    reply = agent.run_task("Read the files.")
    assert "[max_turns=2 reached]" in reply


def test_a_run_nobody_can_ask_names_the_limit_and_how_to_raise_it(home, tmp_path):
    work = _workspace(tmp_path, 5)
    agent = _agent(work, _Scripted(_reads_then_answer(10)), max_turns=3)

    reply = agent.run_task("Read the files.")

    assert reply.index(turn_limit.raise_hint(3)) < reply.index("[max_turns=3 reached]")
    assert "--max-turns N" in reply and "max_turns in .localcoder/config.toml" in reply
    assert agent.last_run_ok is False


def test_a_sub_agent_never_asks(home, tmp_path):
    work = _workspace(tmp_path, 5)
    parent = _agent(work, _Scripted(["x"]), max_turns=3)
    child = _agent(work, _Scripted(_reads_then_answer(10)), max_turns=2, parent=parent)
    child.turn_limit_asker = asker = _Asker(5)

    reply = child.run_task("Read the files.")

    assert asker.asked == []
    assert "[max_turns=2 reached]" in reply
    assert turn_limit.raise_hint(2, turn_limit.FOR_PARENT) in reply
    assert "--max-turns" not in reply


def test_the_raise_note_fits_who_reads_it():
    user = turn_limit.raise_hint(5)
    parent = turn_limit.raise_hint(5, turn_limit.FOR_PARENT)
    mcp = turn_limit.raise_hint(5, turn_limit.FOR_MCP)
    assert "--max-turns N" in user and "0 means no turn limit" in user
    assert "spawn_agent" in parent and "--max-turns" not in parent
    assert "0 for no turn limit" not in parent
    assert "run_coder_task" in mcp and "--max-turns" not in mcp


def test_a_sub_agent_turn_limit_must_be_1_or_more():
    from localm.plugins.coder.tools.agents import child_turns_refusal
    for bad in (0, -3, True, 2.5, "x", "0", 0.0):
        refusal = child_turns_refusal(bad, "spawn_agent")
        assert refusal is not None and not refusal.ok
        assert "1 or more" in refusal.output
    for good in (1, 5, 5.0, "5"):
        assert child_turns_refusal(good, "spawn_agent") is None


# ---- the budget and the ask fit together -----------------------------------

def test_an_interactive_task_is_asked_once_at_the_limit_not_at_the_budget(
        home, tmp_path, monkeypatch):
    import localm.plugins.coder.agent as agent_pkg
    confirms = []
    monkeypatch.setattr(agent_pkg, "confirm",
                        lambda prompt: confirms.append(prompt) or True)
    asker = _Asker(3)
    monkeypatch.setattr(turn_limit, "ask_on_terminal", asker)
    work = _workspace(tmp_path, 5)
    backend = _Scripted(_reads_then_answer(8))
    agent = _agent(work, backend, max_turns=6, turn_budget=2)

    reply = agent.chat("Read the files.")

    assert confirms == []
    assert asker.asked == [(6, 6, 6)]
    assert _final_answer(reply) == "All read."
    budget = [t for t in _user_texts(agent) if t.startswith("[turn budget]")]
    assert len(budget) == 1, budget


def test_a_run_with_an_asker_gets_no_run_ends_reminders(home, tmp_path):
    work = _workspace(tmp_path, 5)
    agent = _agent(work, _Scripted(_reads_then_answer(12)), max_turns=10, turn_budget=2)
    agent.turn_limit_asker = _Asker(5)

    agent.run_task("Read the files.")

    assert not any("then this run ends" in t for t in _user_texts(agent))


def test_a_run_nobody_can_ask_still_gets_the_reminders(home, tmp_path):
    work = _workspace(tmp_path, 5)
    agent = _agent(work, _Scripted(_reads_then_answer(12)), max_turns=10, turn_budget=2)

    agent.run_task("Read the files.")

    assert any("then this run ends" in t for t in _user_texts(agent))


# ---- the terminal answer ---------------------------------------------------

@pytest.mark.parametrize("raw, answer", [
    ("", 40), ("  ", 40), ("12", 12), ("0", 0), ("no limit", 0), ("u", 0),
    ("n", turn_limit.STOP), ("STOP", turn_limit.STOP), ("q", turn_limit.STOP),
    ("-1", None), ("abc", None), ("100001", None), ("1.5", None)])
def test_parse_answer(raw, answer):
    assert turn_limit.parse_answer(raw, 40) == answer


def test_the_terminal_asks_again_after_a_wrong_answer(monkeypatch):
    from localm.plugins.coder import display
    answers = iter(["lots", "7"])
    monkeypatch.setattr(display.console, "input", lambda prompt="": next(answers))
    assert turn_limit.ask_on_terminal(40, 40, 40) == 7


def test_ctrl_c_at_the_terminal_stops_and_eof_is_no_answer(monkeypatch):
    from localm.plugins.coder import display

    def interrupt(prompt=""):
        raise KeyboardInterrupt

    def eof(prompt=""):
        raise EOFError

    monkeypatch.setattr(display.console, "input", interrupt)
    assert turn_limit.ask_on_terminal(4, 4, 4) == turn_limit.STOP
    monkeypatch.setattr(display.console, "input", eof)
    assert turn_limit.ask_on_terminal(4, 4, 4) is None


# ---- where the limit is set ------------------------------------------------

@pytest.mark.parametrize("value, expected", [
    ("0", 0), ("20", 20), ("20.0", 20), ('"20"', 20), ('"20.0"', 20)])
def test_project_config_takes_a_whole_number_max_turns(tmp_path, value, expected):
    from localm.plugins.coder.project_config import load_project_config
    cfg_dir = tmp_path / ".localcoder"
    cfg_dir.mkdir()
    (cfg_dir / "config.toml").write_text(f"max_turns = {value}\n", encoding="utf-8")
    got = load_project_config(tmp_path)["max_turns"]
    assert got == expected and type(got) is int


@pytest.mark.parametrize("value", ["-5", "2.5", '"abc"', "true"])
def test_project_config_drops_a_max_turns_that_is_not_a_whole_number(
        tmp_path, caplog, value):
    from localm.plugins.coder.project_config import load_project_config
    cfg_dir = tmp_path / ".localcoder"
    cfg_dir.mkdir()
    (cfg_dir / "config.toml").write_text(f"max_turns = {value}\n", encoding="utf-8")
    assert "max_turns" not in load_project_config(tmp_path)
    assert "max_turns must be a whole number" in caplog.text


def test_cli_max_turns_takes_0_and_refuses_a_negative():
    import click
    from localm.plugins.coder.cli._main import main
    opt = next(p for p in main.params if p.name == "max_turns")
    assert opt.type.convert(0, opt, None) == 0
    with pytest.raises(click.BadParameter):
        opt.type.convert(-1, opt, None)


def test_the_replay_runs_the_coder_with_no_turn_limit():
    from pathlib import Path
    src = (Path(__file__).resolve().parents[3] / "scripts" / "scenarios"
           / "replay.py").read_text(encoding="utf-8")
    assert '"--max-turns", "0"' in src


# ---- the GUI coder ---------------------------------------------------------

def _gui(tmp_path, monkeypatch):
    from tests.test_coder_session_controls import _owner
    return _owner(tmp_path, monkeypatch)


def _wait(cond, timeout=20):
    import time
    deadline = time.time() + timeout
    while time.time() < deadline:
        if cond():
            return True
        time.sleep(0.02)
    return False


def _gui_run(tmp_path, monkeypatch, script, answer):
    """A GUI session with a turn limit of 2 that reads files until it is asked
    at the limit, then *answer* (a /confirm body, or None to stop the session)."""
    from tests.test_coder_session_controls import _start
    app, proj, owner = _gui(tmp_path, monkeypatch)
    for i in range(12):
        (proj / f"f{i}.txt").write_text(f"line {i}\n", encoding="utf-8")
    with TestClient(app) as client:
        sid = _start(client, owner, proj, auto_approve=True, max_turns=2)
        s = app.state.coder_sessions.get(sid)
        s.agent.backend = _Scripted(script)
        try:
            assert s.send_message("Read the files.") == "started"
            assert _wait(lambda: any(e.get("type") == "confirm_request"
                                     and e.get("tool") == "turn_limit"
                                     for e in s.history))
            req = next(e for e in s.history if e.get("type") == "confirm_request")
            if answer is None:
                r = client.post(f"/api/coder/sessions/{sid}/stop", headers=owner)
            else:
                r = client.post(f"/api/coder/sessions/{sid}/confirm", headers=owner,
                                json={"confirm_id": req["confirm_id"], **answer})
            assert r.status_code == 200, r.text
            assert _wait(lambda: not s.busy)
            return s, req
        finally:
            s.close()


def test_gui_asks_on_a_card_and_more_turns_finish_the_task(tmp_path, monkeypatch):
    s, req = _gui_run(tmp_path, monkeypatch, _reads_then_answer(3),
                      {"approved": True, "extend_by": 5})
    assert req["args"] == {"turns": 2, "max_turns": 2, "extend_by": 2}
    resolved = [e for e in s.history if e.get("type") == "confirm_resolved"]
    assert resolved[-1]["approved"] is True and resolved[-1]["extend_by"] == 5
    final = [e for e in s.history if e.get("type") == "final"][-1]
    assert final["ok"] is True
    assert _final_answer(final["text"]) == "All read."


def test_gui_stop_on_the_card_is_a_user_stop(tmp_path, monkeypatch):
    s, _req = _gui_run(tmp_path, monkeypatch, _reads_then_answer(10),
                       {"approved": False})
    final = [e for e in s.history if e.get("type") == "final"][-1]
    assert "[stopped by user at the turn limit (2 turns)]" in final["text"]
    assert s.agent._user_stopped is True
    assert "turn_limit" not in s.allowed_tools


def test_gui_session_stop_while_asked_stops_the_task(tmp_path, monkeypatch):
    s, _req = _gui_run(tmp_path, monkeypatch, _reads_then_answer(10), None)
    final = [e for e in s.history if e.get("type") == "final"][-1]
    assert "max_turns=2 reached" not in final["text"]
    assert s.agent._user_stopped is True


def test_gui_turn_limit_card_unanswered_ends_like_a_headless_run(tmp_path, monkeypatch):
    from localm.plugins.coder import sessions as sessions_mod
    monkeypatch.setattr(sessions_mod, "_confirm_timeout", lambda: 0.05)
    from tests.test_coder_session_controls import _start
    app, proj, owner = _gui(tmp_path, monkeypatch)
    (proj / "f0.txt").write_text("x\n", encoding="utf-8")
    with TestClient(app) as client:
        sid = _start(client, owner, proj, auto_approve=True, max_turns=1)
        s = app.state.coder_sessions.get(sid)
        s.agent.backend = _Scripted([_read("f0.txt")])
        try:
            s.send_message("Read.")
            assert _wait(lambda: not s.busy and any(
                e.get("type") == "final" for e in s.history))
        finally:
            s.close()
    resolved = [e for e in s.history if e.get("type") == "confirm_resolved"]
    assert resolved[-1]["timed_out"] is True
    final = [e for e in s.history if e.get("type") == "final"][-1]
    assert "[max_turns=1 reached]" in final["text"]


def test_gui_session_route_takes_0_and_refuses_a_negative_limit(tmp_path, monkeypatch):
    from tests.test_coder_session_controls import _start
    app, proj, owner = _gui(tmp_path, monkeypatch)
    with TestClient(app) as client:
        sid = _start(client, owner, proj, max_turns=0)
        s = app.state.coder_sessions.get(sid)
        try:
            assert s.agent.max_turns == 0 and s.agent.turn_budget is None
            r = client.post(f"/api/coder/sessions/{sid}/confirm", headers=owner,
                            json={"confirm_id": "x", "approved": True, "extend_by": -2})
            assert r.status_code == 422
        finally:
            s.close()
        r = client.post("/api/coder/sessions", headers=owner,
                        json={"cwd": str(proj), "max_turns": -1})
        assert r.status_code == 422
