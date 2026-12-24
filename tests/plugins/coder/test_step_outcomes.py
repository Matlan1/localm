# SPDX-License-Identifier: AGPL-3.0-or-later
"""The page is told of every tool call once and of its end once, under one id, with
what became of it: whether it ran, why not, which files it changed. Nothing about
that has to be read out of an English sentence."""

import threading
import time
from types import SimpleNamespace
from unittest.mock import patch

import pytest

import localm.plugins.coder.agent as agent_pkg
from localm.audit import SessionMode
from localm.plugins.coder import run_end
from localm.plugins.coder.parser import ToolCall
from localm.plugins.coder.tools import ToolResult


class _Stub:
    model_id = "m"
    native_tools = False
    supports_grammar = False
    last_usage = {"total_tokens": 0}

    def chat(self, messages, **kw):
        return "Done."

    def chat_stream(self, messages, **kw):
        yield "Done."


def _call(name, **args):
    return ToolCall(name=name, args=args, raw="", start=0, end=0)


def _agent(cwd, events, **kw):
    (cwd / "a.txt").write_text("one\ntwo\n", encoding="utf-8")
    (cwd / "b.txt").write_text("one\n", encoding="utf-8")
    (cwd / "m.py").write_text("def f():\n    return 1\n\n\ndef g():\n    return 2\n",
                              encoding="utf-8")
    with patch("localm.plugins.coder.agent.ProjectMap") as PM, \
         patch("localm.plugins.coder.agent.make_audit_log"), \
         patch("localm.plugins.coder.agent.load_memory", return_value=""):
        PM.build.return_value.file_count.return_value = 0
        PM.build.return_value.truncated = False
        return agent_pkg.Agent(_Stub(), cwd=cwd, self_verify=False, mode=SessionMode.LOG,
                               **{"auto_approve": True, "on_event": events.append, **kw})


def _end(cwd, call, attrs=None, **kw):
    """The one end the page is told of *call*, after checking that the call itself
    was told once, before it and under the same id."""
    events = []
    agent = _agent(cwd, events, **kw)
    for name, value in (attrs or {}).items():
        setattr(agent, name, value)
    agent._execute_tools([call], interactive=False)
    steps = [e for e in events if e["type"] in ("tool_call", "tool_result")]
    assert [e["type"] for e in steps] == ["tool_call", "tool_result"]
    assert steps[0]["call_id"] == steps[1]["call_id"]
    assert steps[0]["args"] == call.args
    return steps[1]


_EDIT = {"path": "a.txt", "old": "two", "new": "2"}
_BOTH = [{"path": "a.txt", "old": "one", "new": "1"}, {"path": "b.txt", "old": "one", "new": "1"}]
_REFUSAL = SimpleNamespace(rule="stand-in", message=lambda: "refused by a stand-in")


@pytest.mark.parametrize("call, kw, outcome, code", [
    (_call("read_file", path="a.txt"), {}, "done", None),
    (_call("read_file", path="none.txt"), {}, "failed", "not_found"),
    (_call("grep", pattern="nowhere"), {}, "nothing", None),
    (_call("search_replace", pattern="nowhere", replacement="x"), {}, "nothing", None),
    (_call("run_shell", command="exit 3"), {}, "failed", "exit"),
    (_call("run_tests"), {}, "nothing", "no_tests"),
    (_call("edit_file", **_EDIT), {"patch_mode": True}, "captured", None),
    (_call("edit_file", **_EDIT), {"dry_run": True}, "not_run", "dry_run"),
    (_call("write_file", path="../x.txt", content="x\n"), {}, "not_run", "outside_folder"),
    (_call("read_file", path="a.txt"), {"scope": "src/**"}, "not_run", "outside_scope"),
    (_call("run_shell", command="echo hi"), {"disabled_tools": {"run_shell"}}, "not_run", "disabled"),
    (_call("no_such_tool", x=1), {}, "not_run", "unknown_tool"),
    (_call("read_file", nothing=1), {}, "not_run", "wrong_arguments"),
    (_call("edit_file", **_EDIT), {"attrs": {"_plan_mode": True}}, "not_run", "plan_mode"),
    (_call("read_file", path="a.txt"),
     {"attrs": {"_skill_gate_denial": lambda name: "not allowed by the skill"}}, "not_run", "skill"),
    (_call("run_shell", command="echo hi"),
     {"attrs": {"_shell_guard_verdict": lambda call: (_REFUSAL, False)}}, "not_run", "blocked"),
    (_call("run_shell", command="mkdir new"), {"auto_approve": False}, "not_run", "needs_approval"),
    (_call("run_shell", command="mkdir new"),
     {"auto_approve": False, "confirm_handler": lambda call: False}, "declined", "declined"),
], ids=lambda v: v.name if isinstance(v, ToolCall) else None)
def test_each_end_says_what_became_of_the_call(tmp_path, call, kw, outcome, code):
    end = _end(tmp_path, call, **kw)
    assert (end["outcome"], (end.get("why") or {}).get("code")) == (outcome, code)
    assert (tmp_path / "a.txt").read_text(encoding="utf-8") == "one\ntwo\n"
    assert not (tmp_path / "new").exists()


def test_a_cancelled_run_and_a_call_the_loop_refuses_are_told_with_their_arguments(tmp_path):
    events = []
    agent = _agent(tmp_path, events)
    agent._execute_tools([_call("read_file", path="a.txt"), refused := _call("run_shell", command="x")],
                         interactive=False)
    events.clear()
    refused.refused = "not read as a call"
    agent._execute_tools([refused], interactive=False)
    agent.cancel("test")
    agent._execute_tools([_call("read_file", path="b.txt")], interactive=False)
    assert [(e["type"], e.get("args") or e.get("outcome")) for e in events] == [
        ("tool_call", {"command": "x"}), ("tool_result", "not_run"),
        ("tool_call", {"path": "b.txt"}), ("tool_result", "not_run")]
    assert len({e["call_id"] for e in events}) == 2


def test_calls_behind_the_plan_are_told(tmp_path):
    events = []
    agent = _agent(tmp_path, events)
    with patch.object(agent, "_execute_tool", return_value=ToolResult.success("approved")):
        agent._execute_tools([_call("exit_plan_mode", plan="p"), _call("edit_file", **_EDIT)],
                             interactive=False)
    assert [(e["tool"], e.get("outcome"), (e.get("why") or {}).get("code")) for e in events] == [
        ("edit_file", None, None), ("edit_file", "not_run", "after_plan")]


def test_the_files_are_the_ones_that_really_changed(tmp_path):
    assert _end(tmp_path, _call("edit_file", **_EDIT))["files"] == ["a.txt"]
    end = _end(tmp_path, _call("search_replace", pattern="one", replacement="1", glob="*.txt"))
    assert sorted(end["files"]) == ["a.txt", "b.txt"]
    end = _end(tmp_path, _call("search_replace", pattern="one", replacement="1", glob="*.txt",
                               dry_run=True))
    assert (end["outcome"], end["files"]) == ("nothing", [])
    end = _end(tmp_path, _call("edit_file", path="a.txt", old="nowhere", new="x"))
    assert (end["outcome"], end["files"]) == ("failed", [])


@pytest.mark.parametrize("patch_mode", [False, True])
@pytest.mark.parametrize("call", [
    _call("edit_files", edits=_BOTH),
    _call("search_replace", pattern="one", replacement="1", glob="*.txt"),
], ids=lambda c: c.name)
def test_the_diff_of_several_files_stands_on_the_result(tmp_path, call, patch_mode):
    end = _end(tmp_path, call, patch_mode=patch_mode)
    assert end["outcome"] == ("captured" if patch_mode else "done")
    assert "files" not in end if patch_mode else sorted(end["files"]) == ["a.txt", "b.txt"]
    assert end["diff"].count("-one\n") == 2 and end["diff"].count("+1\n") == 2
    assert "a/a.txt" in end["diff"] and "b/b.txt" in end["diff"]


def test_a_refused_change_of_several_files_puts_no_file_text_on_the_page(tmp_path):
    events = []
    agent = _agent(tmp_path, events, scope="src/**")
    agent._execute_tools([_call("edit_files", edits=[{"path": "a.txt", "old": "on", "new": "x"}])],
                         interactive=False)
    assert events and not any("two" in str(e) for e in events)


def test_a_warning_after_a_change_has_a_code(tmp_path):
    end = _end(tmp_path, _call("write_file", path="new.py", content="def f(:\n"))
    assert (end["outcome"], [w["code"] for w in end["warnings"]]) == ("done", ["syntax_error"])
    gone = "def f():\n    return 1\n\n\n"
    end = _end(tmp_path, _call("edit_file", path="m.py", old=gone, new=""))
    assert [w["code"] for w in end["warnings"]] == ["definition_gone"]


def test_failed_tests_are_counted_when_the_output_names_them(tmp_path):
    from localm.plugins.coder.tools.shell import _test_facts
    red = "FAILED test_a.py::test_x - assert 1\nFAILED test_a.py::test_y - assert 2\n"
    assert _test_facts("failed (exit 1)", red, 1)["why"] == {"code": "tests_failed", "n": 2}
    assert _test_facts("failed (exit 1)", "boom", 1)["why"] == {"code": "exit", "n": 1}
    assert _test_facts("failed (2 failed)", "boom", 0) == {
        "outcome": "failed", "why": {"code": "tests_red"}}
    assert _test_facts("passed", "", 0) == {}


@pytest.mark.parametrize("ended, outcome, code", [
    (run_end.FINISHED, "", "agent_finished"),
    (run_end.TESTS_FAIL, "", "agent_tests_fail"),
    (run_end.STOPPED, "incomplete", "agent_stopped"),
    (run_end.NOT_FINISHED, "incomplete", "agent_not_finished"),
])
def test_a_sub_agent_that_did_not_finish_says_so(ended, outcome, code):
    from localm.plugins.coder.tools.agents import agent_facts
    assert agent_facts(ended, 7) == {"outcome": outcome, "why": {"code": code, "n": 7}}


def test_the_late_end_of_a_call_the_batch_gave_up_on_is_not_told(tmp_path, monkeypatch):
    release, finished = threading.Event(), threading.Event()

    def slow(cwd, **kw):
        release.wait(30)
        return ToolResult.success("late", summary="late")

    monkeypatch.setattr(agent_pkg.TOOL_REGISTRY["list_dir"], "fn", slow)
    events = []
    agent = _agent(tmp_path, events)
    agent._PARALLEL_BATCH_TIMEOUT_S = 0.5
    real = agent._execute_audited

    def audited(call, interactive):
        try:
            return real(call, interactive)
        finally:
            if call.name == "list_dir":
                finished.set()

    agent._execute_audited = audited
    agent._execute_tools([_call("list_dir", path="."), _call("read_file", path="a.txt")],
                         interactive=False)
    release.set()
    assert finished.wait(30)
    time.sleep(0.2)
    ends = {e["tool"]: e for e in events if e["type"] == "tool_result"}
    assert len([e for e in events if e["type"] == "tool_result"]) == 2
    assert (ends["list_dir"]["outcome"], ends["list_dir"]["why"]) == ("failed", {"code": "time_limit"})
    assert ends["read_file"]["outcome"] == "done"


def test_a_tool_that_breaks_off_leaves_no_open_step(tmp_path):
    events = []
    agent = _agent(tmp_path, events)
    with patch.object(agent, "_data_guard_verdict", side_effect=KeyboardInterrupt), \
            pytest.raises(KeyboardInterrupt):
        agent._execute_tool(_call("read_file", path="a.txt"), interactive=False)
    assert [(e["type"], e.get("outcome")) for e in events] == [
        ("tool_call", None), ("tool_result", "failed")]


def test_streamed_text_is_kept_in_joined_events():
    from localm.plugins.coder.sessions import _JOINED_MAX, _joined_text
    a, b = {"type": "token", "text": "Hel"}, {"type": "token", "text": "lo"}
    assert _joined_text(a, b) == {"type": "token", "text": "Hello"}
    assert (a["text"], b["text"]) == ("Hel", "lo")
    assert _joined_text(a, {"type": "reasoning", "text": "x"}) is None
    assert _joined_text(a, {"type": "token", "text": "x", "agent": "child"}) is None
    assert _joined_text({"type": "info", "text": "x"}, {"type": "info", "text": "y"}) is None
    full = {"type": "token", "text": "x" * _JOINED_MAX}
    assert _joined_text(full, b) is None
