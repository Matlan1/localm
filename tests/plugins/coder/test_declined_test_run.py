# SPDX-License-Identifier: AGPL-3.0-or-later
"""What the model reads about a test run that got no yes, and that what it says about
LocaLM's own check is what then happens. Real agents; only the model's replies and the
person's answers are scripted."""
from __future__ import annotations

import sys

import pytest

from localm.plugins.coder import display
from localm.plugins.coder.confirm import mark_unanswered
from localm.plugins.coder.parser import ToolCall
from localm.plugins.coder.project_checks import settle
from localm.plugins.coder.tools import ToolResult
from tests.plugins.coder.test_loose_call_format import _agent, _Backend, _texts, _xml
from tests.plugins.coder.test_run_end import _PY, _RIGHT, _SCRIPT, _WRONG, _write

_CHECK = [sys.executable, "-c", "open('ran.txt', 'a').write('x')"]
_FAILS = [sys.executable, "-c", "open('ran.txt', 'a').write('x'); raise SystemExit(1)"]
_NAME, _FAILS_NAME = " ".join(_CHECK), " ".join(_FAILS)
_FIX, _TEST, _DONE = _write(_RIGHT), _xml("run_shell", command="make test"), "Fixed."
_NO = "Rejected by user."
_RUNS = f"This run did not start. LocaLM runs `{_NAME}` itself when you end your answer, and you get the result if it fails."
_LATER = _RUNS.replace("your answer,", "your answer, if you change a file first,")
_ASKS = f"This run did not start. LocaLM asks the person whether it may run `{_NAME}` itself when you end your answer."
_NOTHING = "This run did not start, and LocaLM does not run the tests either."
_SAY_SO = " End your answer and say that they did not run after your change."
_GO_ON = " Go on without it, and say in your answer that they did not run."
_JUST_THIS = "This run did not start, and LocaLM does not run it either."


def _start(folder, replies, said=None, act=lambda agent: None, allowed=("write_file", "run_hook"), **kwargs):
    """An agent whose check has the answer *said* (None: not asked yet) and whose person
    says no to every tool outside *allowed*, after *act*."""
    folder.mkdir(exist_ok=True)
    (folder / "calc.py").write_text(_WRONG, encoding="utf-8")

    def answer(call):
        if call.name in allowed or "tests.py" in str(call.args.get("command")):
            return True
        act(agent)
        return False
    kwargs = {"verify_cmd": _CHECK, "auto_approve": False, "confirm_handler": answer, **kwargs}
    agent = _agent(folder, _Backend([_xml("read_file", path="calc.py"), *replies]), **kwargs)
    agent.checks_asker = lambda names: (True, False)
    if said is not None:
        settle(agent, said, False)
    return agent


def _told(agent, tool="run_shell"):
    """The text of every result of *tool* that the model got as an error."""
    head = f'<tool_result name="{tool}" status="error">\n'
    return [part.split("\n</tool_result>")[0] for text in _texts(agent, "user") for part in text.split(head)[1:]]


def _ran(folder):
    log = folder / "ran.txt"
    return len(log.read_text(encoding="utf-8")) if log.exists() else 0


def test_the_check_that_is_announced_runs_afterwards(tmp_path):
    agent = _start(tmp_path, [_FIX, _TEST, _DONE], said=True)
    agent.run_task("Fix add in calc.py")
    assert _told(agent) == [f"{_NO}\n{_RUNS}"] and _ran(tmp_path) == 1


def test_run_tests_is_a_test_run_too(tmp_path):
    agent = _start(tmp_path, [_FIX, _xml("run_tests", runner="pytest"), _DONE], said=True)
    agent.run_task("Fix add in calc.py")
    assert _told(agent, "run_tests") == [f"{_NO}\n{_RUNS}"] and _ran(tmp_path) == 1


@pytest.mark.parametrize("replies, runs", [([_TEST, _FIX, _DONE], 1), ([_TEST, _DONE], 0)])
def test_before_a_change_the_check_is_announced_for_after_one(tmp_path, replies, runs):
    agent = _start(tmp_path, replies, said=True)
    agent.run_task("Fix add in calc.py")
    assert _told(agent) == [f"{_NO}\n{_LATER}"] and _ran(tmp_path) == runs


def test_a_check_that_failed_waits_for_a_change(tmp_path):
    agent = _start(tmp_path, [_FIX, _DONE, _TEST, "It still fails."], said=True, verify_cmd=_FAILS)
    agent.run_task("Fix add in calc.py")
    assert _told(agent) == [f"{_NO}\n{_LATER.replace(_NAME, _FAILS_NAME)}"] and _ran(tmp_path) == 1


def test_an_open_question_is_announced_and_then_asked(tmp_path):
    agent, asked = _start(tmp_path, [_FIX + "\n" + _TEST, _DONE]), []
    agent.checks_asker = lambda names: asked.append(names) or (True, False)
    agent.run_task("Fix add in calc.py")
    assert _told(agent) == [f"{_NO}\n{_ASKS}"] and len(asked) == 1 and _ran(tmp_path) == 1


def test_a_question_nobody_answered_is_not_announced_again(tmp_path):
    agent = _start(tmp_path, [_FIX, _TEST, _DONE])
    agent.checks_asker = lambda names: None
    agent.run_task("Fix add in calc.py")
    assert _told(agent) == [f"{_NO}\n{_NOTHING}{_SAY_SO}"] and _ran(tmp_path) == 0


def test_a_check_that_is_asked_about_every_time_is_announced_as_a_question(tmp_path):
    agent = _start(tmp_path, [_FIX, _TEST, _DONE], said=True, auto_approve=True, always_confirm={"run_shell"})
    agent.run_task("Fix add in calc.py")
    assert _told(agent) == [f"{_NO}\n{_ASKS}"] and _ran(tmp_path) == 1


@pytest.mark.parametrize("said, act, kwargs", [
    (False, lambda agent: None, {}),
    (None, lambda agent: None, {"verify_cmd": None}),
    (True, lambda agent: agent.set_run_nothing(True), {}),
    (True, lambda agent: agent.set_plan_mode(True), {}),
], ids=["declined", "none known", "run nothing", "plan mode"])
def test_when_nothing_runs_the_model_is_told_to_say_so(tmp_path, said, act, kwargs):
    agent = _start(tmp_path, [_FIX, _TEST, _DONE], said, act, **kwargs)
    agent.run_task("Fix add in calc.py")
    assert _told(agent) == [f"{_NO}\n{_NOTHING}{_SAY_SO}"] and _ran(tmp_path) == 0


def test_without_a_change_the_model_goes_on(tmp_path):
    agent = _start(tmp_path, [_TEST, _DONE], verify_cmd=None)
    agent.run_task("Fix add in calc.py")
    assert _told(agent) == [f"{_NO}\n{_NOTHING}{_GO_ON}"]


def test_changes_that_are_only_shown_bring_no_check(tmp_path):
    agent = _start(tmp_path, [_FIX, _TEST, _DONE], said=True)
    agent.patch_mode = True
    agent.run_task("Fix add in calc.py")
    assert _told(agent) == [f"{_NO}\n{_NOTHING}{_GO_ON}"] and _ran(tmp_path) == 0


@pytest.mark.parametrize("check, fact", [
    (_CHECK, _RUNS.replace("when you end your answer", "at the end")), (None, _NOTHING)])
def test_a_typed_reason_comes_first_and_only_the_fact_follows(tmp_path, check, fact):
    agent = _start(tmp_path, [_FIX, _TEST, _DONE], said=True, verify_cmd=check,
                   act=lambda agent: display._last_reject_reason.set("change b.py first"))
    agent.run_task("Fix add in calc.py")
    assert _told(agent) == [f"Rejected by user: change b.py first\n{fact}"]


def test_checks_switched_off_after_the_no(tmp_path):
    agent = _start(tmp_path, [_FIX, _TEST, _DONE], said=True)

    def switch_off(event):
        if event.get("outcome") == "declined":
            agent.verify_cmd, agent.verify_off = None, True
    agent.on_event = switch_off
    answer = agent.run_task("Fix add in calc.py")
    assert _told(agent) == [f"{_NO}\n{_RUNS}"] and _ran(tmp_path) == 0
    assert "[not tested: running tests was not allowed]" in answer and "tests pass" not in answer


def test_an_earlier_run_that_is_repeated_is_not_denied(tmp_path):
    script = "open('ran.txt', 'a').write('x')\n" + _SCRIPT
    agent = _start(tmp_path, [_xml("run_shell", command=f'"{_PY}" tests.py'), _FIX, _TEST, _DONE], verify_cmd=None)
    (tmp_path / "tests.py").write_text(script, encoding="utf-8")
    agent.run_task("Fix add in calc.py")
    assert _told(agent)[-1] == f"{_NO}\n{_JUST_THIS} End your answer and say that it did not run after your change."
    assert _ran(tmp_path) == 2


def test_a_sub_agent_speaks_only_of_this_run(tmp_path):
    parent = _start(tmp_path, [], said=True)
    child = _start(tmp_path, [_TEST, _DONE], parent=parent, verify_cmd=None)
    child.run_task("Fix add in calc.py")
    assert _told(child) == [f"{_NO}\n{_JUST_THIS} Go on without it, and say in your answer that it did not run."]


def test_where_nobody_can_be_asked_no_person_is_named(tmp_path):
    agent = _start(tmp_path, [_FIX, _TEST, _DONE], verify_cmd=None, confirm_handler=None,
                   auto_approve=True, always_confirm={"run_shell"})
    agent.checks_asker = None
    agent.run_task("Fix add in calc.py")
    [told] = _told(agent)
    assert told.endswith(f" {_NOTHING}") and "no approval handler" in told and "Rejected" not in told


def test_a_denied_test_run_says_nothing_where_the_tests_do_run(tmp_path):
    agent = _agent(tmp_path, _Backend([]))
    call = ToolCall("run_tests", {}, "", 0, 0)
    assert agent._deny_unconfirmed(call, ToolResult.error("denied"), "lenient").output == "denied"


def test_a_question_nobody_answered_reads_as_before(tmp_path):
    agent = _start(tmp_path, [_FIX, _TEST, _DONE], said=True, act=lambda agent: mark_unanswered())
    agent.run_task("Fix add in calc.py")
    [told] = _told(agent)
    assert "nobody answered" in told and "Rejected" not in told and "did not start" not in told


def test_a_stop_during_the_question_is_no_refusal(tmp_path):
    agent, events = _start(tmp_path, [_FIX, _TEST, _DONE], said=True, act=lambda agent: agent.request_stop()), []
    agent.on_event = events.append
    agent.run_task("Fix add in calc.py")
    assert _told(agent) == ["run_shell was not run: the run is stopping."] and _ran(tmp_path) == 0
    assert [e["outcome"] for e in events if e["type"] == "tool_result"][-1] == "not_run"


def test_a_declined_command_that_is_no_test_run_is_unchanged(tmp_path):
    agent = _start(tmp_path, [_FIX, _xml("run_shell", command="mkdir out"), _DONE], said=True)
    agent.run_task("Fix add in calc.py")
    assert _told(agent) == [_NO] and _ran(tmp_path) == 1


def test_the_terminal_shows_the_person_only_the_no(tmp_path, capsys):
    agent = _start(tmp_path, [], said=True)
    result = agent._execute_tool(ToolCall("run_shell", {"command": "make test"}, "", 0, 0), interactive=True)
    shown = capsys.readouterr().out
    assert "did not start" in result.output and _NO in shown and "did not start" not in shown
