"""Approval prompts: what ends one, what counts as a rejection, and the audit trail."""
from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pytest

from localm.plugins.coder import display
from localm.plugins.coder.agent import Agent
from localm.plugins.coder.parser import ToolCall


class _Recording:
    model_id = "test-model"
    native_tools = False
    supports_grammar = False
    last_usage = {"total_tokens": 5}

    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = 0
        self.seen: list[list[dict]] = []

    def chat(self, messages, **kw):
        self.seen.append([dict(m) for m in messages])
        r = self.responses[min(self.calls, len(self.responses) - 1)]
        self.calls += 1
        return r

    def chat_stream(self, messages, **kw):
        yield self.chat(messages, **kw)


def _tc(name: str, **args) -> str:
    return "<tool_call>" + json.dumps({"name": name, "args": args}) + "</tool_call>"


def _agent(tmp_path: Path, responses, **kw):
    backend = _Recording(responses)
    with patch("localm.plugins.coder.agent.ProjectMap") as pm, \
         patch("localm.plugins.coder.agent.make_audit_log"), \
         patch("localm.plugins.coder.agent.load_memory", return_value=""):
        pm.build.return_value.file_count.return_value = 0
        kw.setdefault("auto_approve", False)
        agent = Agent(backend=backend, cwd=tmp_path, self_verify=False, **kw)
    return agent, backend


def _answers(monkeypatch, lines):
    """Answer the terminal prompts with *lines*, then end of input."""
    queue = list(lines)
    asked: list[str] = []

    def fake_input(prompt=""):
        asked.append(str(prompt))
        if not queue:
            raise EOFError
        return queue.pop(0)

    monkeypatch.setattr(display.console, "input", fake_input)
    return asked


def _write_call(name="a.py"):
    return ToolCall(name="write_file", args={"path": name, "content": "x = 1\n"},
                    raw="", start=0, end=0)


def _real_audit(agent, tmp_path, monkeypatch):
    from localm import audit as audit_mod
    monkeypatch.setattr(audit_mod, "_SESSIONS_DIR", tmp_path / "sessions")
    log = audit_mod.AuditLog("u4")
    agent._audit = log
    return log


def _events(log):
    log._fh.flush()
    return [json.loads(line) for line in Path(log.path).read_text(encoding="utf-8").splitlines()]


# --- the prompt itself -------------------------------------------------------

def test_a_slash_line_is_never_a_reject_reason(monkeypatch):
    _answers(monkeypatch, ["/history", "y"])
    assert display.confirm("  Allow x?") is True
    assert display.consume_reject_reason() == ""
    assert display.consume_prompt_ended() == ""


def test_exit_at_a_prompt_ends_it_without_an_answer(monkeypatch):
    _answers(monkeypatch, ["/exit"])
    assert display.confirm("  Allow x?") is False
    assert display.consume_reject_reason() == ""
    assert display.consume_prompt_ended() == display.PROMPT_EXIT


@pytest.mark.parametrize("exc", [EOFError, KeyboardInterrupt])
def test_eof_and_ctrl_c_end_a_prompt_without_an_answer(monkeypatch, exc):
    def boom(prompt=""):
        raise exc

    monkeypatch.setattr(display.console, "input", boom)
    assert display.confirm("  Allow x?") is False
    assert display.consume_prompt_ended() == display.PROMPT_NO_ANSWER
    assert display.confirm_diff("a.py") is False
    assert display.consume_prompt_ended() == display.PROMPT_NO_ANSWER


def test_confirm_diff_refuses_other_commands_and_asks_again(monkeypatch):
    asked = _answers(monkeypatch, ["/plan off", "n: use b.py instead"])
    assert display.confirm_diff("a.py") is False
    assert len(asked) == 2
    assert display.consume_reject_reason() == "use b.py instead"
    assert display.consume_prompt_ended() == ""


# --- the run -----------------------------------------------------------------

def test_exit_at_an_approval_ends_the_run_and_the_model_never_sees_it(tmp_path, monkeypatch):
    agent, backend = _agent(tmp_path, [_tc("write_file", path="a.py", content="x = 1\n"), "Done."])
    _answers(monkeypatch, ["/exit"])
    final = agent.chat("make a.py")
    assert "stopped: you typed /exit" in final
    assert not (tmp_path / "a.py").exists()
    assert backend.calls == 1
    assert all("/exit" not in str(m["content"]) for m in agent._messages
               if m["role"] != "assistant")
    assert all("Rejected by user" not in str(m["content"]) for m in agent._messages)


def test_eof_at_an_approval_stops_within_one_turn(tmp_path, monkeypatch):
    agent, backend = _agent(tmp_path, [
        _tc("write_file", path="a.py", content="x = 1\n"),
        _tc("write_file", path="b.py", content="x = 2\n"), "Done."])
    _answers(monkeypatch, [])
    final = agent.chat("make files")
    assert "stopped: no answer" in final
    assert backend.calls == 1
    assert not (tmp_path / "a.py").exists()
    assert agent._user_declines == 0


def test_four_rejections_across_tools_trip_the_breaker_and_name_the_user(tmp_path, monkeypatch):
    agent, backend = _agent(tmp_path, [
        _tc("write_file", path="a.py", content="1"),
        _tc("write_file", path="b.py", content="2"),
        _tc("run_shell", command="mkdir out"),
        _tc("write_file", path="c.py", content="3"),
        "Done."])
    _answers(monkeypatch, ["n"] * 8)
    final = agent.chat("make files")
    assert "you rejected the last 4 actions" in final
    assert backend.calls == 4


def test_a_rejection_is_not_a_tool_failure(tmp_path):
    agent, _ = _agent(tmp_path, ["Done."], confirm_handler=lambda call: False)
    for _ in range(3):
        result = agent._execute_tool(_write_call(), interactive=False)
        assert "Rejected by user" in result.output
        assert "Hint" not in result.output and "Warning" not in result.output
    assert agent._consecutive_errors == {}
    assert agent._abort_streak_tool is None and not agent._abort_no_progress
    agent._execute_tool(_write_call(), interactive=False)
    assert agent._abort_no_progress


def test_an_answered_call_ends_a_run_of_rejections(tmp_path):
    agent, _ = _agent(tmp_path, ["Done."])
    answers = iter([False, False, False, True, False])
    agent.confirm_handler = lambda call: next(answers)
    for _ in range(5):
        agent._execute_tool(_write_call(), interactive=False)
    assert not agent._abort_no_progress
    assert agent._reject_run == 1


def test_a_timed_out_approval_has_its_own_summary(tmp_path):
    from localm.plugins.coder.agent.execution import (
        APPROVAL_TIMEOUT_SUMMARY, REJECTED_SUMMARY)
    from localm.plugins.coder.confirm import mark_unanswered

    def timed_out(call):
        mark_unanswered()
        return False

    agent, _ = _agent(tmp_path, ["Done."], confirm_handler=timed_out)
    events: list[dict] = []
    agent.on_event = events.append
    result = agent._execute_tool(_write_call(), interactive=False)
    assert "nobody answered" in result.output
    summaries = [e["summary"] for e in events if e["type"] == "tool_result"]
    assert summaries == [APPROVAL_TIMEOUT_SUMMARY] == ["approval timed out"]
    agent.confirm_handler = lambda call: False
    events.clear()
    agent._execute_tool(_write_call(), interactive=False)
    assert [e["summary"] for e in events if e["type"] == "tool_result"] == [REJECTED_SUMMARY]
    assert agent._reject_run == 1


def test_the_gui_matches_the_rejected_literal_python_emits():
    from localm.plugins.coder.agent.execution import REJECTED_SUMMARY
    js = Path(display.__file__).parents[1].joinpath(
        "gui", "static", "app", "coder.js").read_text(encoding="utf-8")
    assert f'const REJECTED_SUMMARY = "{REJECTED_SUMMARY}";' in js
    assert js.count(f'"{REJECTED_SUMMARY}"') == 1
    assert "ev.summary === REJECTED_SUMMARY" in js


# --- the audit trail ---------------------------------------------------------

def _balanced(events):
    calls = [e["data"]["name"] for e in events if e["type"] == "tool_call"]
    results = [e["data"]["name"] for e in events if e["type"] == "tool_result"]
    return calls, results


def test_every_audited_tool_call_gets_exactly_one_result(tmp_path, monkeypatch):
    (tmp_path / "e.txt").write_text("hello\n", encoding="utf-8")
    agent, _ = _agent(tmp_path, ["Done."], confirm_handler=lambda call: False)
    log = _real_audit(agent, tmp_path, monkeypatch)
    calls = [
        ToolCall(name="edit_file", args={"path": "e.txt", "old": "nope", "new": "x"},
                 raw="", start=0, end=0),
        _write_call(),
        ToolCall(name="read_file", args={"path": "e.txt"}, raw="", start=0, end=0),
        ToolCall(name="read_file", args={"nosuch": 1}, raw="", start=0, end=0),
    ]
    for call in calls:
        agent._execute_tool(call, interactive=False)
    agent.scope = "src/**"
    agent._execute_tool(ToolCall(name="read_file", args={"path": "e.txt"},
                                 raw="", start=0, end=0), interactive=False)
    events = _events(log)
    called, resulted = _balanced(events)
    assert len(called) == 5
    assert called == resulted


def test_a_call_that_raises_still_gets_its_audit_result(tmp_path, monkeypatch):
    agent, _ = _agent(tmp_path, ["Done."], auto_approve=True)
    log = _real_audit(agent, tmp_path, monkeypatch)

    def interrupted(*a, **k):
        raise KeyboardInterrupt

    monkeypatch.setattr(agent, "_run_post_tool_hooks", interrupted)
    (tmp_path / "e.txt").write_text("hello\n", encoding="utf-8")
    with pytest.raises(KeyboardInterrupt):
        agent._execute_tool(ToolCall(name="read_file", args={"path": "e.txt"},
                                     raw="", start=0, end=0), interactive=False)
    called, resulted = _balanced(_events(log))
    assert called == resulted == ["read_file"]


def test_an_executed_call_is_audited_once(tmp_path, monkeypatch):
    (tmp_path / "e.txt").write_text("hello\n", encoding="utf-8")
    agent, _ = _agent(tmp_path, ["Done."], auto_approve=True)
    log = _real_audit(agent, tmp_path, monkeypatch)
    agent._execute_tool(ToolCall(name="read_file", args={"path": "e.txt"},
                                 raw="", start=0, end=0), interactive=False)
    called, resulted = _balanced(_events(log))
    assert called == resulted == ["read_file"]


def test_patch_mode_calls_are_audited_and_listed_as_changed(tmp_path, monkeypatch):
    agent, _ = _agent(tmp_path, ["Done."], auto_approve=True, patch_mode=True)
    log = _real_audit(agent, tmp_path, monkeypatch)
    result = agent._execute_tool(_write_call("new.py"), interactive=False)
    assert result.ok and "patch-mode" in result.output
    assert not (tmp_path / "new.py").exists()
    files = agent.changed_files()
    assert [f["path"] for f in files] == ["new.py"]
    assert files[0]["writes"] == 1 and files[0]["created"] is True
    called, resulted = _balanced(_events(log))
    assert called == resulted == ["write_file"]


# --- refusal before the prompt -----------------------------------------------

def test_a_background_agent_in_a_terminal_session_is_refused_with_no_prompt(tmp_path, monkeypatch):
    agent, _ = _agent(tmp_path, ["Done."])
    asked = _answers(monkeypatch, ["y"])
    call = ToolCall(name="spawn_agent_background",
                    args={"task": "do it", "name": "bg"}, raw="", start=0, end=0)
    result = agent._execute_tool(call, interactive=True)
    assert result.ok is False and "confirms tools at the terminal" in result.output
    assert asked == []


# --- compaction --------------------------------------------------------------

def test_a_compaction_step_writes_an_audit_notice(tmp_path, monkeypatch):
    agent, _ = _agent(tmp_path, ["Done."])
    log = _real_audit(agent, tmp_path, monkeypatch)
    agent._compaction_say("Compacting the session history to free context...")
    notices = [e["data"] for e in _events(log) if e["type"] == "notice"]
    assert {"kind": "compaction",
            "message": "Compacting the session history to free context..."} in notices


# --- quitting from a prompt --------------------------------------------------

def test_exit_at_an_approval_prompt_quits_the_repl(tmp_path, monkeypatch):
    from localm.plugins.coder.cli import repl as repl_mod
    agent, backend = _agent(tmp_path, [_tc("write_file", path="a.py", content="x = 1\n"), "Done."])
    asked = _answers(monkeypatch, ["Make a.py", "/exit", "a second task", "n"])
    printed: list[str] = []
    real_print = repl_mod.console.print

    def recording_print(*args, **kwargs):
        printed.append(str(args[0]) if args else "")
        return real_print(*args, **kwargs)

    monkeypatch.setattr(repl_mod.console, "print", recording_print)
    repl_mod._repl(agent)
    assert backend.calls == 1
    assert not any("a second task" in str(m["content"]) for m in agent._messages)
    assert len(asked) == 2
    assert any("Bye." in line for line in printed)
    assert not (tmp_path / "a.py").exists()


def test_eof_at_an_approval_prompt_does_not_set_quit(tmp_path, monkeypatch):
    agent, _ = _agent(tmp_path, [_tc("write_file", path="a.py", content="x = 1\n"), "Done."])
    _answers(monkeypatch, [])
    agent.chat("make a.py")
    assert agent.quit_requested is False
