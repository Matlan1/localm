# SPDX-License-Identifier: AGPL-3.0-or-later
"""The page is told of every tool call once and of its end once, under one id, with
what became of it: whether it ran, why not, which files it changed. Nothing about
that has to be read out of an English sentence."""

import json
import re
import subprocess
import sys
import threading
import time
from concurrent.futures import Future
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

import localm.plugins.coder.agent as agent_pkg
from localm.audit import SessionMode
from localm.plugins.coder import run_end
from localm.plugins.coder.confirm import mark_unanswered
from localm.plugins.coder.hooks import PostHookReport
from localm.plugins.coder.parser import ToolCall
from localm.plugins.coder.tools import ToolResult
from localm.plugins.coder.tools.browser import tool_browser_close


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
    (cwd / "m.py").write_text("def fun():\n    return 1\n\n\ndef g():\n    return 2\n",
                              encoding="utf-8")
    with patch("localm.plugins.coder.agent.ProjectMap") as PM, \
         patch("localm.plugins.coder.agent.make_audit_log"), \
         patch("localm.plugins.coder.agent.load_memory", return_value=""):
        PM.build.return_value.file_count.return_value = 0
        PM.build.return_value.truncated = False
        return agent_pkg.Agent(_Stub(), cwd=cwd, self_verify=False, mode=SessionMode.LOG,
                               **{"auto_approve": True, "on_event": events.append, **kw})


def _hook_block(agent):
    """The agent's own hook step with a project hook that blocks every call."""
    hooks = SimpleNamespace(trusted=False, untrusted_block_reason=lambda tool: "blocked")
    agent._hooks_for = lambda event, tool: hooks if event == "pre_tool_use" else None
    return type(agent)._run_pre_tool_hooks.__get__(agent)


def _end(cwd, call, attrs=None, **kw):
    """The one end the page is told of *call*, after checking that the call itself
    was told once, before it and under the same id."""
    events = []
    agent = _agent(cwd, events, **kw)
    for name, value in (attrs or {}).items():
        setattr(agent, name, value or _hook_block(agent))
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
    (_call("search_replace", pattern="one", replacement="1", glob="*.txt", dry_run=True), {},
     "done", "would_change"),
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
    (_call("run_shell", command="echo hi"),
     {"attrs": {"_run_pre_tool_hooks": None}}, "not_run", "hook"),
    (_call("write_file", path="m.py", content="x = 1\n"), {}, "not_run", "would_lose_text"),
    (_call("write_file", path=".localcoder/config.toml", content="x\n"),
     {"restricted": True}, "not_run", "protected"),
    (_call("edit_file", path="a.txt", old="nowhere", new="x"),
     {"auto_approve": False, "confirm_handler": lambda call: True}, "not_run", "cannot_succeed"),
    (_call("run_shell", command="mkdir new"), {"auto_approve": False}, "not_run", "needs_approval"),
    (_call("run_shell", command="mkdir new"),
     {"auto_approve": False, "confirm_handler": lambda call: mark_unanswered() or False},
     "not_run", "no_answer"),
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


def test_a_call_that_may_not_run_beside_a_hung_one_is_told(tmp_path):
    events = []
    agent = _agent(tmp_path, events)
    agent._abandoned_peers = [(Future(), "read_file")]
    agent._ABANDONED_PEER_GRACE_S = 0
    agent._execute_tools([_call("edit_file", **_EDIT)], interactive=False)
    assert [(e["type"], (e.get("why") or {}).get("code")) for e in events] == [
        ("tool_call", None), ("tool_result", "peer_running")]


@pytest.mark.parametrize("tool, times", [("run_shell", 3), ("run_tests", 2)])
def test_a_failure_that_repeats_keeps_its_facts(tmp_path, tool, times):
    events = []
    agent = _agent(tmp_path, events)
    call = {"run_shell": lambda: _call("run_shell", command="exit 3"),
            "run_tests": lambda: _call("run_tests", path="none")}[tool]
    for _ in range(times):
        agent._execute_tools([call()], interactive=False)
    ends = [e for e in events if e["type"] == "tool_result"]
    assert len(ends) == times and ends[0]["why"]
    assert {(e["outcome"], str(e["why"]), e["summary"]) for e in ends} == {
        (ends[0]["outcome"], str(ends[0]["why"]), ends[0]["summary"])}


def test_a_change_that_stopped_half_way_can_be_undone_after_an_earlier_failure(
        tmp_path, monkeypatch):
    from localm.plugins.coder.tools import files
    events = []
    agent = _agent(tmp_path, events)
    before = (tmp_path / "a.txt").read_bytes()
    real_write, real_replace = files._write_keeping_eol, files.replace_file

    def write(path, old, new):
        if path.name == "b.txt":
            raise OSError("disk full")
        real_write(path, old, new)

    def put_back(path, content):
        if content == before:
            raise OSError("disk full")
        real_replace(path, content)

    agent._execute_tools([_call("search_replace", pattern="(", replacement="x")], interactive=False)
    with monkeypatch.context() as broken:
        broken.setattr(files, "_write_keeping_eol", write)
        broken.setattr(files, "replace_file", put_back)
        agent._execute_tools([_call("search_replace", pattern="one", replacement="1", glob="*.txt")],
                             interactive=False)
    assert (tmp_path / "a.txt").read_text(encoding="utf-8") == "1\ntwo\n"
    ends = [e for e in events if e["type"] == "tool_result"]
    assert [(e["outcome"], e["files"]) for e in ends] == [("failed", []), ("failed", ["a.txt"])]
    assert agent.undo() is not None
    assert (tmp_path / "a.txt").read_bytes() == before


def test_one_place_tells_the_page_how_a_call_ended():
    folder = Path(agent_pkg.__file__).parent
    senders = [f"{f.name}: {line.strip()}" for f in folder.glob("*.py")
               for line in f.read_text(encoding="utf-8").splitlines()
               if re.search(r"_emit\(\s*[\"']tool_(call|result)", line)]
    assert len(senders) == 2, senders


@pytest.mark.parametrize("answer, outcome, code", [
    (lambda call: False, "declined", "declined"),
    (lambda call: mark_unanswered() or False, "not_run", "no_answer"),
    (lambda call: True, "done", None),
])
def test_a_plan_the_user_did_not_approve_is_not_done(tmp_path, answer, outcome, code):
    events = []
    agent = _agent(tmp_path, events, confirm_handler=answer, interactive_tools=True)
    agent.set_plan_mode(True)
    events.clear()
    agent._execute_tools([_call("exit_plan_mode", plan="1. do it")], interactive=False)
    [end] = [e for e in events if e["type"] == "tool_result"]
    assert (end["outcome"], (end.get("why") or {}).get("code")) == (outcome, code)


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
    assert (end["files"], end["why"]) == ([], {"code": "would_change", "n": 2, "files": 2})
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
    assert "-two" not in end["diff"]


def _many(folder, count, lines=1):
    for i in range(count):
        (folder / f"n{i:03}.md").write_text(
            "".join(f"line {j} old value\n" for j in range(lines)), encoding="utf-8")


@pytest.mark.parametrize("patch_mode", [False, True])
def test_a_large_diff_is_told_as_whole_files_up_to_a_limit(tmp_path, monkeypatch, patch_mode):
    _many(tmp_path, 12, lines=1500)
    from localm.plugins.coder.agent import execution
    diffed = []
    real = execution.unified_diff_lines
    monkeypatch.setattr(execution, "unified_diff_lines",
                        lambda *a: diffed.append(a[2]) or real(*a))
    end = _end(tmp_path, _call("search_replace", pattern="old", replacement="new", glob="*.md"),
               patch_mode=patch_mode)
    shown = end["diff"].count("\n+++ b/")
    assert 0 < shown < 12 and end["diff_left_out"] == 12 - shown
    assert end["diff"].count("\n+line") == shown * 1500
    assert len(json.dumps(end)) < 150_000
    assert len(diffed) == (12 if patch_mode else shown + 1)


def test_one_file_that_is_too_large_leaves_no_diff_and_says_so(tmp_path):
    _many(tmp_path, 1, lines=6000)
    end = _end(tmp_path, _call("search_replace", pattern="old", replacement="new", glob="*.md"))
    assert "diff" not in end and end["diff_left_out"] == 1 and end["files"] == ["n000.md"]


def test_the_list_of_files_stops_at_a_limit_and_says_how_many_changed(tmp_path):
    _many(tmp_path, 203)
    end = _end(tmp_path, _call("search_replace", pattern="old", replacement="new", glob="*.md"))
    assert len(end["files"]) == 200 and end["files_total"] == 203
    small = _end(tmp_path, _call("search_replace", pattern="one", replacement="1", glob="*.txt"))
    assert "files_total" not in small and "diff_left_out" not in small


@pytest.mark.parametrize("ending", [b"\r\n", b"\r"])
def test_line_endings_do_not_show_as_changes(tmp_path, ending):
    events = []
    agent = _agent(tmp_path, events)
    (tmp_path / "a.txt").write_bytes(b"one" + ending + b"two" + ending + b"three" + ending)
    agent._execute_tools([_call("search_replace", pattern="two", replacement="2", glob="a.txt")],
                         interactive=False)
    [end] = [e for e in events if e["type"] == "tool_result"]
    changed = [x for x in end["diff"].split("\n")[3:] if x[:1] in ("+", "-")]
    assert changed == ["-two", "+2"]


@pytest.fixture
def session(tmp_path):
    """A GUI coder session with a stub model, in a folder with the files of _agent."""
    from localm.plugins.coder.sessions import CoderSession
    _agent(tmp_path, [])
    made = []

    def make(**kw):
        made.append(CoderSession(tmp_path, _Stub(), auto_approve=True, auto_verify=False, **kw))
        return made[-1]

    yield make
    for one in made:
        one.close()


@pytest.mark.parametrize("call, kw", [
    (_call("edit_files", edits=[{"path": "a.txt", "old": "on", "new": "x"}]), {"scope": "src/**"}),
    (_call("search_replace", pattern="on", replacement="x", glob="a.txt"), {"scope": "src/**"}),
    (_call("write_file", path="a.txt", content="x\n"), {"disabled_tools": {"write_file"}}),
], ids=lambda v: v.name if isinstance(v, ToolCall) else None)
def test_a_refused_change_puts_no_file_text_on_the_page(session, call, kw):
    s = session(**kw)
    s.agent._execute_tools([call], interactive=False)
    steps = [e for e in s.history if e["type"] in ("tool_call", "tool_result")]
    assert [e.get("outcome") for e in steps] == [None, "not_run"]
    assert not any("two" in str(e) for e in s.history)


def test_a_late_page_gets_the_streamed_text_whole_and_an_open_one_piece_by_piece(session):
    s = session()
    s.history.clear()
    _, early = s.subscribe()
    s._push({"type": "token", "text": "Hel"})
    replayed, late = s.subscribe(replay=True)
    s._push({"type": "token", "text": "lo"})
    s._push({"type": "info", "text": "x"})
    assert [e["text"] for e in replayed] == ["Hel"]
    assert [early.get_nowait()["text"] for _ in range(3)] == ["Hel", "lo", "x"]
    assert [late.get_nowait()["text"] for _ in range(2)] == ["lo", "x"]
    assert [e["text"] for e in s.history] == ["Hello", "x"]


def test_a_refused_call_names_its_arguments_as_the_tool_does(tmp_path):
    events = []
    agent = _agent(tmp_path, events, disabled_tools=["write_file"])
    agent._execute_tools([_call("write_file", file_path="new.md", content="x")], interactive=False)
    [call] = [e for e in events if e["type"] == "tool_call"]
    assert call["refused"] and call["args"] == {"path": "new.md", "content": "x"}


def test_a_file_that_was_not_there_is_told_as_created(tmp_path):
    (tmp_path / "empty.md").write_bytes(b"")
    new = _end(tmp_path, _call("write_file", path="new.md", content="x\n"))
    assert (new["files"], new["created"]) == (["new.md"], ["new.md"])
    old = _end(tmp_path, _call("write_file", path="empty.md", content="x\n"))
    assert old["files"] == ["empty.md"] and "created" not in old


def test_nothing_to_do_says_what_there_was_not(tmp_path):
    for command in (["init", "-q"], ["config", "user.name", "x"], ["config", "user.email", "x@x"]):
        subprocess.run(["git", *command], cwd=tmp_path, check=True, capture_output=True)
    (tmp_path / ".gitignore").write_text("*\n", encoding="utf-8")
    commit = _end(tmp_path, _call("git_commit", message="x"))
    assert (commit["outcome"], commit["why"]) == ("nothing", {"code": "nothing_to_commit"}), commit
    closed = tool_browser_close(tmp_path, _session=SimpleNamespace(browser_enabled=True, job_owner="nobody"))
    assert (closed.outcome, closed.why) == ("nothing", {"code": "no_browser"})


def test_a_change_tool_that_reports_success_without_a_change_changed_nothing(tmp_path, monkeypatch):
    monkeypatch.setattr(agent_pkg.TOOL_REGISTRY["write_file"], "fn",
                        lambda cwd, path, content, **kw: ToolResult.success("Wrote a.txt"))
    end = _end(tmp_path, _call("write_file", path="a.txt", content="one\ntwo\nthree\n"))
    assert (end["ok"], end["outcome"], end["files"]) == (True, "nothing", [])


def test_a_warning_after_a_change_has_a_code(tmp_path):
    end = _end(tmp_path, _call("write_file", path="new.py", content="def f(:\n"))
    assert (end["outcome"], [w["code"] for w in end["warnings"]]) == ("done", ["syntax_error"])
    gone = "def fun():\n    return 1\n\n\n"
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


def test_a_queued_call_the_batch_never_began_is_not_run(tmp_path, monkeypatch):
    release = threading.Event()
    monkeypatch.setattr(agent_pkg.TOOL_REGISTRY["list_dir"], "fn",
                        lambda cwd, **kw: release.wait(30) and ToolResult.success("late"))
    events = []
    agent = _agent(tmp_path, events)
    agent._PARALLEL_BATCH_TIMEOUT_S = 0.5
    try:
        agent._execute_tools([_call("list_dir", path=".") for _ in range(9)], interactive=False)
    finally:
        release.set()
    ends = [e["outcome"] for e in events if e["type"] == "tool_result"]
    assert sorted(ends) == ["failed"] * 8 + ["not_run"]


_PRINT = f'"{sys.executable}" -c "import sys; print(\'hello\'); sys.exit(3)"'


def test_the_page_gets_what_a_person_reads_and_the_model_keeps_its_tags(tmp_path):
    (tmp_path / "pytest.ini").write_text("[pytest]\n", encoding="utf-8")
    (tmp_path / "test_red.py").write_text("def test_red():\n    assert 0\n", encoding="utf-8")
    (tmp_path / "n.ipynb").write_text(json.dumps({"cells": [
        {"cell_type": "code", "source": ["1 + 1"], "outputs": []}]}), encoding="utf-8")
    for call, part, tag in [
        (_call("run_shell", command=_PRINT), "hello", "<exit_code>3"),
        (_call("run_tests"), "test_red", "<runner>"),
        (_call("read_file", path="a.txt"), "one\ntwo\n", "<content>"),
        (_call("read_file", path="a.txt", offset=2), "two\n", "<lines>"),
        (_call("read_file", path="n.ipynb"), "1 + 1", "<cells>"),
        (_call("run_shell_background", command=_PRINT), "", "<job>"),
    ]:
        events = []
        agent = _agent(tmp_path, events)
        told = agent._execute_tools([call], interactive=False)
        end = next(e for e in events if e["type"] == "tool_result")
        assert part in end["output"], call
        assert not re.search(r"</?(exit_code|output|runner|status|path|lines|cells|content|job|pid|note)>",
                             end["output"]), call
        assert tag in str(told), call
        agent.close()


def test_a_change_that_was_made_repeats_nothing_below_its_diff(tmp_path):
    whole = [{"path": "a.txt", "old": "one", "new": "1"}]
    for call in (_call("edit_file", **_EDIT), _call("edit_files", edits=whole),
                 _call("write_file", path="b.txt", content="x\n"),
                 _call("search_replace", pattern="on", replacement="x", glob="b.txt")):
        for patch_mode in (False, True):
            assert _end(tmp_path, call, patch_mode=patch_mode)["output"] == "", call
    trial = _end(tmp_path, _call("search_replace", pattern="on", replacement="x", dry_run=True))
    assert "a.txt" in trial["output"] or "b.txt" in trial["output"]
    assert _end(tmp_path, _call("edit_file", path="a.txt", old="zz", new="y"))["output"]


def _shown(cwd, call, attrs=None):
    """What the opened step of *call* shows, and what the model is told."""
    events = []
    agent = _agent(cwd, events)
    for name, value in (attrs or {}).items():
        setattr(agent, name, value)
    told = agent._execute_tools([call], interactive=False)[0]
    return next(e for e in events if e["type"] == "tool_result")["output"], told


@pytest.mark.parametrize("call, part", [
    (_call("edit_file", path="m.py", old="def g():\n    return 2\n", new=""), "g"),
    (_call("write_file", path="bad.py", content="def f(:\n"), "does not parse"),
    (_call("edit_file", path="m.py", old="return 2", new="return missing_name"), "missing_name"),
], ids=["definition gone", "syntax error", "mistake"])
def test_what_is_wrong_with_a_change_is_shown_without_the_text_for_the_model(tmp_path, call, part):
    shown, told = _shown(tmp_path, call)
    assert part in shown and "copy `old`" not in shown and shown in told


def test_a_check_that_could_not_run_is_shown(tmp_path, monkeypatch):
    from localm.plugins.coder.tools import files
    monkeypatch.setattr(files, "run_diagnostics", lambda *a: "[mistakes] not looked for: the check gave no answer")
    shown, _ = _shown(tmp_path, _call("edit_file", path="m.py", old="return 2", new="return 3"))
    assert shown == "[mistakes] not looked for: the check gave no answer"


def test_a_file_written_in_place_is_shown_as_that(tmp_path, monkeypatch):
    from localm.plugins.coder.tools import files
    monkeypatch.setattr(files, "_storekit", SimpleNamespace(
        replace_file=lambda path, data: Path(path).write_bytes(data) and "a.txt was written in place"))
    shown, told = _shown(tmp_path, _call("edit_file", **_EDIT))
    assert shown == "[not atomic] a.txt was written in place" and shown in told


def test_files_a_replacement_left_out_are_shown(tmp_path, monkeypatch):
    from localm.plugins.coder.tools import files
    monkeypatch.setattr(files, "_grep_config", lambda: {"coder_grep_max_file_bytes": 6})
    shown, told = _shown(tmp_path, _call("search_replace", pattern="one", replacement="1", glob="*.txt"))
    assert "a.txt" in shown and "NOT replaced" in shown and "b.txt" not in shown
    assert "Replaced 1 match(es)" in told and "Replaced" not in shown


def test_what_a_hook_said_stands_below_what_the_tool_said(tmp_path):
    hooks = SimpleNamespace(trusted=True,
                            run_post=lambda *a, **kw: PostHookReport(feedback=["formatted it"]))
    attrs = {"_hooks_for": lambda event, tool: hooks if event == "post_tool_use" else None,
             "_hook_project_dir": lambda hooks: tmp_path}
    for call, before in (
            (_call("edit_file", **_EDIT), ""), (_call("grep", pattern="one"), "a.txt"),
            (_call("edit_file", path="a.txt", old="zz", new="y"), "zz"),
            (_call("search_replace", pattern="on", replacement="x", dry_run=True), "a.txt")):
        shown, _ = _shown(tmp_path, call, attrs)
        assert shown.endswith("formatted it") and before in shown, call
        assert (shown == "formatted it") is (before == ""), call


def test_advice_for_the_model_after_failures_is_not_shown(tmp_path):
    bad = _call("edit_file", path="a.txt", old="zz", new="y")
    events = []
    agent = _agent(tmp_path, events)
    told = [agent._execute_tools([bad], interactive=False)[0] for _ in range(3)]
    shown = [e["output"] for e in events if e["type"] == "tool_result"]
    assert "[Hint: this tool" in told[1] and "times consecutively" in told[2]
    assert len(shown) == 3 and all("zz" in o and "[Hint: this" not in o and "[Warning" not in o
                                   for o in shown)


def test_a_file_read_again_unchanged_says_only_that(tmp_path):
    (tmp_path / "big.txt").write_text("".join(f"line {i} of it\n" for i in range(400)),
                                      encoding="utf-8")
    events = []
    agent = _agent(tmp_path, events)
    call = _call("read_file", path="big.txt")
    first = agent._execute_tools([call], interactive=False)[0]
    agent._messages.append({"role": "user", "content": first})
    told = agent._execute_tools([call], interactive=False)[0]
    shown = [e["output"] for e in events if e["type"] == "tool_result"][1]
    assert "Next step:" in told
    assert shown == "big.txt is unchanged since it was read 0 turn(s) ago."


def test_a_command_started_twice_says_that_nothing_new_was_started(tmp_path, monkeypatch):
    command = f'"{sys.executable}" -c "import time; time.sleep(30)"'
    events = []
    agent = _agent(tmp_path, events)
    try:
        for _ in range(2):
            agent._execute_tools([_call("run_shell_background", command=command)], interactive=False)
        first, second = [e for e in events if e["type"] == "tool_result"]
        assert first["outcome"] == "done" and "why" not in first
        assert second["outcome"] == "nothing" and second["why"] == {"code": "already_running"}
        assert second["output"].endswith("nothing new was started.")
        assert "check_shell_job(" not in first["output"] + second["output"]
    finally:
        agent.close()


@pytest.mark.parametrize("ended, code, extra", [
    ({"returncode": 2, "stdout": "no rule"}, "build_failed", {}),
    ({"timed_out": True}, "time_limit", {"building": True}),
    ({"cancelled": True}, "stopped", {"building": True}),
])
def test_a_build_that_ends_before_the_tests_says_that_no_test_ran(
        tmp_path, monkeypatch, ended, code, extra):
    from localm.plugins.coder.testrunners import TestPlan as Plan
    from localm.plugins.coder.tools import shell
    plan = Plan("ctest", (("build", ("cmake", "--build", "b")), ("test", ("ctest",))))
    facts = {"returncode": 0, "stdout": "", "stderr": "", "not_found": False, "cancelled": False,
             "timed_out": False, "error": None}
    runs = []

    def run(cmd, *a, **kw):
        runs.append(cmd)
        return SimpleNamespace(**{**facts, **(ended if len(runs) == fails_at else {})})

    monkeypatch.setattr(shell, "run_subprocess", run)
    monkeypatch.setattr(shell, "_launch_form", lambda cmd: cmd)
    monkeypatch.setattr(shell, "_partial_on_timeout", lambda result: "")
    fails_at = 1
    result = shell._run_plan(tmp_path, plan, ".", "", None)
    assert len(runs) == 1 and result.why == {"code": code, **extra} and not result.ok
    runs.clear()
    fails_at = 2
    late = shell._run_plan(tmp_path, plan, ".", "", None)
    assert len(runs) == 2 and "building" not in late.why and late.why["code"] != "build_failed"


@pytest.mark.parametrize("command, state, code", [
    ("exit 3", "done", {"code": "exit", "n": 3}),
    ("exit 0", "done", {"code": "job_done"}),
    ("pytest -q", "done", {"code": "tests_failed", "n": 1}),
    ("x", "running", {"code": "job_running"}),
    ("x", "killed", {"code": "stopped"}),
    ("x", "failed", {"code": "job_failed"}),
])
def test_a_command_looked_up_later_tells_how_it_stands(tmp_path, monkeypatch, command, state, code):
    from localm.plugins.coder.tools import shell
    ended = {"exit 3": 3, "pytest -q": 1}.get(command, 0) if state == "done" else None
    status = {"id": "job_1", "state": state, "pid": 1, "elapsed": 2.0, "label": command,
              "result": {"exit_code": ended}, "warnings": [], "ports": [{"url": "http://x:1", "proven": True}],
              "error": "broke" if state == "failed" else None}
    job = SimpleNamespace(cwd=tmp_path, status=lambda: dict(status),
                          output=lambda: ("FAILED t.py::test_x - 1\n", "", 7))
    monkeypatch.setattr(shell, "_find_job", lambda *a, **kw: (job, None))
    result = shell.tool_check_shell_job(tmp_path, "job_1")
    assert result.why == code and result.outcome in ("", "done")
    assert result.ok is (state in ("running", "killed") or ended == 0)
    assert "<" not in result.shown and "7 characters not shown" in result.shown
    assert ("broke" in result.shown) is (state == "failed")
    assert "http://x:1" in result.shown
    assert ("stops when this run ends" in result.shown) is (state == "running")


@pytest.mark.parametrize("call, told", [
    (_call("run_shell", command=f'"{sys.executable}" -c "import sys; print(1); '
                                "sys.stderr.write('bad'); sys.exit(3)\""),
     '<tool_result name="run_shell" status="error">\n<exit_code>3</exit_code>\n<output>\n1\n\n'
     "STDERR:\nbad\n</output>\n</tool_result>"),
    (_call("edit_file", **_EDIT),
     '<tool_result name="edit_file" status="ok">\nReplaced 1 occurrence in a.txt\na.txt now reads '
     "(copy `old` for a next edit from these lines, not from an earlier read):\n   1: one\n   2: 2\n"
     "   3: \n</tool_result>"),
    (_call("read_file", path="a.txt"),
     '<tool_result name="read_file" status="ok">\n<path>a.txt</path>\n<lines>2</lines>\n<content>\n'
     "1\tone\n2\ttwo\n\n</content>\n[LocaLM put a number and a tab before each line; the file itself has neither.]\n</tool_result>"),
], ids=lambda v: v.name if isinstance(v, ToolCall) else None)
def test_the_model_is_told_all_of_it_word_for_word(tmp_path, call, told):
    assert _agent(tmp_path, [])._execute_tools([call], interactive=False) == [told]
