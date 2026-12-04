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
    for i in range(5):
        agent._execute_tool(_write_call(f"a{i}.py"), interactive=False)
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
    assert files[0]["captured"] is True and files[0]["created"] is False
    assert agent._written_files() == []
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


# --- patch mode is not a write ---------------------------------------------

def test_a_captured_diff_is_not_a_write_for_the_verify_gate_or_the_record(tmp_path):
    import sys
    cmd = [sys.executable, "-c", "pass"]
    call = _tc("write_file", path="new.py", content="x = 1\n")
    patch_agent, _ = _agent(tmp_path, [call, "Done."], auto_approve=True,
                            patch_mode=True, verify_cmd=cmd)
    final = patch_agent.run_task("make new.py")
    assert "verify:" not in final and "verification" not in final.lower()
    assert "file(s) changed" not in final and "created" not in final
    assert "1 file(s) captured as a diff, not written: new.py" in final
    assert patch_agent._write_total() == 0

    real_dir = tmp_path / "real"
    real_dir.mkdir()
    real_agent, _ = _agent(real_dir, [call, "Done."], auto_approve=True, verify_cmd=cmd)
    real_final = real_agent.run_task("make new.py")
    assert "verify: passed" in real_final and "1 file(s) changed: new.py" in real_final


# --- the other terminal prompts ----------------------------------------------

def _plan_agent(tmp_path):
    agent, backend = _agent(tmp_path, ["Done."], interactive_tools=True)
    agent.set_plan_mode(True)
    return agent, backend


def _plan_call():
    return ToolCall(name="exit_plan_mode", args={"plan": "1. do it"}, raw="", start=0, end=0)


def _ask_call():
    return ToolCall(name="ask_user", args={"question": "Which file?"}, raw="", start=0, end=0)


@pytest.mark.parametrize("make_call", [_plan_call, _ask_call])
def test_eof_at_the_plan_and_question_prompts_stops_the_run(tmp_path, monkeypatch, make_call):
    agent, _ = _plan_agent(tmp_path)
    _answers(monkeypatch, [])
    result = agent._execute_tool(make_call(), interactive=True)
    assert result.ok is False and "stopping" in result.output
    assert agent.stop_pending and agent._stop_reason == display.PROMPT_NO_ANSWER
    assert agent.quit_requested is False
    assert agent.plan_mode is True


@pytest.mark.parametrize("make_call", [_plan_call, _ask_call])
def test_exit_at_the_plan_and_question_prompts_stops_and_quits(tmp_path, monkeypatch, make_call):
    agent, _ = _plan_agent(tmp_path)
    asked = _answers(monkeypatch, ["/plan off", "/exit"])
    result = agent._execute_tool(make_call(), interactive=True)
    assert result.ok is False and "/exit" not in result.output and "/plan" not in result.output
    assert len(asked) == 2
    assert agent.stop_pending and agent.quit_requested is True


@pytest.mark.parametrize("make_call", [_plan_call, _ask_call])
def test_ctrl_c_at_the_plan_and_question_prompts_stops_the_run(tmp_path, monkeypatch, make_call):
    agent, _ = _plan_agent(tmp_path)

    def interrupt(prompt=""):
        raise KeyboardInterrupt

    monkeypatch.setattr(display.console, "input", interrupt)
    result = agent._execute_tool(make_call(), interactive=True)
    assert result.ok is False and agent.stop_pending


# --- unattended denials stay recorded ----------------------------------------

@pytest.mark.parametrize("call", [
    ToolCall(name="edit_file", args={"path": "nosuch.py", "old": "a", "new": "b"},
             raw="", start=0, end=0),
    ToolCall(name="spawn_agent_background", args={"task": "t", "name": "bg"},
             raw="", start=0, end=0),
])
def test_a_refused_call_in_an_unattended_run_is_still_recorded_as_denied(tmp_path, monkeypatch, call):
    agent, _ = _agent(tmp_path, ["Done."])
    log = _real_audit(agent, tmp_path, monkeypatch)
    events: list[dict] = []
    agent.on_event = events.append
    result = agent._execute_tool(call, interactive=False)
    assert result.ok is False
    assert [d[0] for d in agent.denied_unconfirmed] == [call.name]
    assert any(e["type"] == "notice" and e["data"]["kind"] == "confirmation_denied"
               for e in _events(log))
    assert [e["summary"] for e in events if e["type"] == "tool_result"] == [
        "denied: confirmation required, none available"]


# --- the rejection run resets ------------------------------------------------

def test_the_rejection_run_resets_with_the_session_and_each_task(tmp_path):
    agent, _ = _agent(tmp_path, ["Done."], auto_approve=True)
    agent._reject_run = 3
    agent.reset()
    assert agent._reject_run == 0
    agent._reject_run = 3
    agent.run_task("say hi")
    assert agent._reject_run == 0


# --- every refused call is audited -------------------------------------------

def _arm_cancelled(agent):
    agent.cancel("test")


def _arm_stopped(agent):
    agent._stop_requested = True


def _arm_disabled(agent):
    agent.disabled_tools = {"read_file"}


def _arm_skill(agent):
    agent._activate_skill("demo", ["list_files"])


def _arm_plan(agent):
    agent.set_plan_mode(True)


def _arm_nothing(agent):
    return None


_REFUSALS = [
    ("cancelled", _arm_cancelled, "read_file", "was cancelled"),
    ("stopped", _arm_stopped, "read_file", "the run was stopped"),
    ("disabled", _arm_disabled, "read_file", "disabled for this session"),
    ("skill", _arm_skill, "read_file", "allowed-tools"),
    ("plan", _arm_plan, "write_file", "plan"),
    ("unknown", _arm_nothing, "no_such_tool", "Unknown tool"),
]


@pytest.mark.parametrize("arm,name,reason", [r[1:] for r in _REFUSALS],
                         ids=[r[0] for r in _REFUSALS])
def test_each_early_refusal_is_audited_as_one_call_and_one_result(
        tmp_path, monkeypatch, arm, name, reason):
    agent, _ = _agent(tmp_path, ["Done."], auto_approve=True)
    log = _real_audit(agent, tmp_path, monkeypatch)
    arm(agent)
    call = ToolCall(name=name, args={"path": "e.txt", "content": "x"},
                    raw="", start=0, end=0)
    result = agent._execute_tool(call, interactive=False)
    assert result.ok is False
    events = _events(log)
    calls = [e for e in events if e["type"] == "tool_call"]
    results = [e for e in events if e["type"] == "tool_result"]
    assert [e["data"]["name"] for e in calls] == [name]
    assert len(results) == 1
    assert results[0]["data"]["ok"] is False
    assert reason in results[0]["data"]["summary"]
    assert not (tmp_path / "e.txt").exists()


def test_every_refusal_kind_keeps_the_audit_balanced(tmp_path, monkeypatch):
    total = 0
    for _, arm, name, _reason in _REFUSALS:
        agent, _ = _agent(tmp_path, ["Done."], auto_approve=True)
        log = _real_audit(agent, tmp_path, monkeypatch)
        arm(agent)
        agent._execute_tool(ToolCall(name=name, args={"path": "e.txt"},
                                     raw="", start=0, end=0), interactive=False)
        called, resulted = _balanced(_events(log))
        assert len(called) == 1 and called == resulted
        total += 1
    assert total == len(_REFUSALS)


def test_a_refused_call_with_odd_args_is_still_audited(tmp_path, monkeypatch):
    agent, _ = _agent(tmp_path, ["Done."], auto_approve=True)
    log = _real_audit(agent, tmp_path, monkeypatch)
    agent.disabled_tools = {"read_file"}
    call = ToolCall(name="read_file", args=None, raw="", start=0, end=0)
    agent._execute_tool(call, interactive=False)
    called, resulted = _balanced(_events(log))
    assert called == resulted == ["read_file"]


def _run_two_calls_then_answer(tmp_path, monkeypatch, answers):
    reply = (_tc("write_file", path="a.py", content="x = 1\n")
             + _tc("write_file", path="b.py", content="x = 2\n"))
    agent, backend = _agent(tmp_path, [reply, "Done."])
    log = _real_audit(agent, tmp_path, monkeypatch)
    _answers(monkeypatch, answers)
    final = agent.chat("make files")
    return final, _events(log), backend


def test_exit_at_an_approval_audits_the_skipped_call_and_names_the_exit(
        tmp_path, monkeypatch):
    final, events, backend = _run_two_calls_then_answer(
        tmp_path, monkeypatch, ["/exit"])
    assert "stopped: you typed /exit" in final
    calls = [e for e in events if e["type"] == "tool_call"]
    results = [e["data"] for e in events if e["type"] == "tool_result"]
    assert len(calls) == 2 and len(results) == 2
    assert "stopped by the user (/exit)" in results[0]["summary"]
    assert "without an answer" not in results[0]["summary"]
    assert results[1]["summary"] == "not run: the run was stopped"
    assert not (tmp_path / "a.py").exists() and not (tmp_path / "b.py").exists()


def test_eof_at_an_approval_still_reads_as_no_answer_in_the_audit(
        tmp_path, monkeypatch):
    _, events, _ = _run_two_calls_then_answer(tmp_path, monkeypatch, [])
    results = [e["data"] for e in events if e["type"] == "tool_result"]
    assert len(results) == 2
    assert "ended without an answer" in results[0]["summary"]
    assert "/exit" not in results[0]["summary"]


# --- /exit at the plan and question prompts ----------------------------------

@pytest.mark.parametrize("make_call,name", [(_plan_call, "exit_plan_mode"),
                                            (_ask_call, "ask_user")])
def test_exit_at_the_plan_and_question_prompts_is_audited_as_a_user_stop(
        tmp_path, monkeypatch, make_call, name):
    agent, _ = _plan_agent(tmp_path)
    log = _real_audit(agent, tmp_path, monkeypatch)
    _answers(monkeypatch, ["/exit"])
    result = agent._execute_tool(make_call(), interactive=True)
    assert "/exit" not in result.output and "stopping" in result.output
    results = [e["data"] for e in _events(log) if e["type"] == "tool_result"]
    assert [r["name"] for r in results] == [name]
    assert "stopped by the user (/exit)" in results[0]["summary"]
    assert "without an answer" not in results[0]["summary"]


@pytest.mark.parametrize("make_call,name", [(_plan_call, "exit_plan_mode"),
                                            (_ask_call, "ask_user")])
def test_eof_at_the_plan_and_question_prompts_is_audited_as_no_answer(
        tmp_path, monkeypatch, make_call, name):
    agent, _ = _plan_agent(tmp_path)
    log = _real_audit(agent, tmp_path, monkeypatch)
    _answers(monkeypatch, [])
    agent._execute_tool(make_call(), interactive=True)
    results = [e["data"] for e in _events(log) if e["type"] == "tool_result"]
    assert len(results) == 1
    assert "ended without an answer" in results[0]["summary"]
    assert "/exit" not in results[0]["summary"]


# --- no early refusal skips the audit ----------------------------------------

def _early_returns_without_audit(source=None, name="_execute_tool_body") -> list[int]:
    import ast
    import inspect
    from localm.plugins.coder.agent import execution

    tree = ast.parse(source if source is not None else inspect.getsource(execution))
    func = next(n for n in ast.walk(tree)
                if isinstance(n, ast.FunctionDef) and n.name == name)

    def method_call(node, attr):
        return (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and node.func.attr == attr)

    def audits(stmt):
        return (isinstance(stmt, ast.Expr) and method_call(stmt.value, "_audit_refused"))

    first_audit = min(c.lineno for c in ast.walk(func)
                      if method_call(c, "_audit_tool_call"))
    missing: list[int] = []

    def visit(body):
        for i, stmt in enumerate(body):
            if isinstance(stmt, ast.Return) and stmt.lineno < first_audit:
                if not any(audits(prev) for prev in body[:i]):
                    missing.append(stmt.lineno)
            blocks = [getattr(stmt, f, None) for f in ("body", "orelse", "finalbody")]
            blocks += [h.body for h in getattr(stmt, "handlers", [])]
            blocks += [c.body for c in getattr(stmt, "cases", [])]
            for block in blocks:
                if isinstance(block, list) and block and isinstance(block[0], ast.stmt):
                    visit(block)

    visit(func.body)
    return missing


def test_every_return_before_the_audited_call_audits_the_refusal_first():
    assert _early_returns_without_audit() == []


def test_the_early_return_scan_sees_an_unaudited_return():
    import inspect
    from localm.plugins.coder.agent import execution

    real = inspect.getsource(execution)
    broken = real.replace(
        'self._audit_refused(call, "not run: disabled for this session")',
        "pass", 1)
    assert broken != real
    assert len(_early_returns_without_audit(broken)) == 1


_SYNTHETIC = """
def gate(self, a, c):
    if a:
        self._audit_refused(c, "x")
        return 1
    try:
        pass
    except Exception:
        return 2
    return 3
    self._audit_tool_call(c)
"""


def test_the_early_return_scan_rejects_returns_after_an_audited_branch():
    lines = {n: _SYNTHETIC.splitlines()[n - 1].strip()
             for n in _early_returns_without_audit(_SYNTHETIC, "gate")}
    assert sorted(lines.values()) == ["return 2", "return 3"]
