# SPDX-License-Identifier: AGPL-3.0-or-later
"""What the model reads about a test run that got no yes, and that what it says about
LocaLM's own check is what then happens. Real agents; only the model's replies and the
person's answers are scripted."""
from __future__ import annotations

import sys
import threading
import time

import pytest

from localm.plugins.coder import display, predone_checks, verify
from localm.plugins.coder.cli import _run_goal_loop, repl
from localm.plugins.coder.confirm import mark_unanswered
from localm.plugins.coder.parser import ToolCall
from localm.plugins.coder.project_checks import settle
from tests.plugins.coder.test_goal_repl import _drive_repl_with_one_message
from tests.plugins.coder.test_loose_call_format import _agent, _Backend, _texts, _xml
from tests.plugins.coder.test_run_end import _PY, _RIGHT, _SCRIPT, _WRONG, _write

_CHECK = [sys.executable, "-c", "open('ran.txt', 'a').write('x')"]
_FAILS = [sys.executable, "-c", "open('ran.txt', 'a').write('x'); raise SystemExit(1)"]
_NAME, _FAILS_NAME = " ".join(_CHECK), " ".join(_FAILS)
_FIX, _TEST, _DONE = _write(_RIGHT), _xml("run_shell", command="make test"), "Fixed."
_NO = "Rejected by user."
_RUNS = f"This run did not start. LocaLM runs `{_NAME}` itself when you end your answer."
_LATER = _RUNS.replace("your answer.", "your answer, if you change a file first.")
_ASKS = f"This run did not start. LocaLM asks the person about `{_NAME}` itself."
_END = "This run did not start; do not start it again. When your change is done, end your answer and say what was not tested."
_AT_END = f"LocaLM runs `{_NAME}` itself at the end."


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
    assert _told(agent) == [f"{_NO}\n{_END}"] and _ran(tmp_path) == 0


def test_a_check_that_is_asked_about_every_time_is_announced_as_a_question(tmp_path):
    agent = _start(tmp_path, [_FIX, _TEST, _DONE], said=True, auto_approve=True, always_confirm={"run_shell"})
    agent.run_task("Fix add in calc.py")
    assert _told(agent) == [f"{_NO}\n{_ASKS}"] and _ran(tmp_path) == 1


@pytest.mark.parametrize("said, act, kwargs", [
    (False, lambda agent: None, {}),
    (None, lambda agent: None, {"verify_cmd": None}),
    (True, lambda agent: agent.set_run_nothing(True), {}),
    (True, lambda agent: agent.set_plan_mode(True), {}),
    (None, lambda agent: setattr(agent, "goal_cmd", _CHECK), {"verify_cmd": None}),
], ids=["declined", "none known", "run nothing", "plan mode", "a goal that does not run"])
def test_when_nothing_is_certain_nothing_is_promised(tmp_path, said, act, kwargs):
    agent = _start(tmp_path, [_FIX, _TEST, _DONE], said, act, **kwargs)
    agent.run_task("Fix add in calc.py")
    assert _told(agent) == [f"{_NO}\n{_END}"] and _ran(tmp_path) == 0


def test_an_open_question_before_a_change_is_announced_for_after_one(tmp_path):
    agent = _start(tmp_path, [_TEST, _DONE])
    agent.run_task("Fix add in calc.py")
    assert _told(agent) == [f"{_NO}\n{_ASKS[:-1]}, if you change a file first."] and _ran(tmp_path) == 0


def test_changes_that_are_only_shown_bring_no_check(tmp_path):
    agent = _start(tmp_path, [_FIX, _TEST, _DONE], said=True)
    agent.patch_mode = True
    agent.run_task("Fix add in calc.py")
    assert _told(agent) == [f"{_NO}\n{_END}"] and _ran(tmp_path) == 0


@pytest.mark.parametrize("replies, said, check, fact", [
    ([_FIX, _TEST, _DONE], True, _CHECK, f" {_AT_END}"), ([_FIX, _TEST, _DONE], True, None, ""),
    ([_FIX + "\n" + _TEST, _DONE], None, _CHECK, "")], ids=["runs", "none known", "open"])
def test_a_typed_reason_comes_first_and_only_the_fact_follows(tmp_path, replies, said, check, fact):
    agent = _start(tmp_path, replies, said=said, verify_cmd=check,
                   act=lambda agent: display._last_reject_reason.set("change b.py first"))
    agent.run_task("Fix add in calc.py")
    assert _told(agent) == [f"Rejected by user: change b.py first\nThis run did not start.{fact}"]


def test_checks_switched_off_after_the_no(tmp_path):
    agent = _start(tmp_path, [_FIX, _TEST, _DONE], said=True)
    chat = agent.backend.chat

    def switch_off_then_reply(messages, **kwargs):
        if _told(agent):
            agent.verify_cmd, agent.verify_off = None, True
        return chat(messages, **kwargs)
    agent.backend.chat = switch_off_then_reply
    answer = agent.run_task("Fix add in calc.py")
    assert _told(agent) == [f"{_NO}\n{_RUNS}"] and _ran(tmp_path) == 0
    assert "[not tested: running tests was not allowed]" in answer and "tests pass" not in answer


def test_a_no_after_a_run_that_passed_does_not_deny_it(tmp_path):
    agent = _start(tmp_path, [_FIX, _xml("run_shell", command=f'"{_PY}" tests.py'), _TEST, _DONE], verify_cmd=None)
    (tmp_path / "tests.py").write_text(_SCRIPT, encoding="utf-8")
    answer = agent.run_task("Fix add in calc.py")
    assert _told(agent) == [f"{_NO}\n{_END}"] and "[tests pass]" in answer


def test_the_command_of_a_goal_is_announced_to_a_single_task_and_runs(tmp_path):
    agent = _start(tmp_path, [_FIX, _TEST, _DONE], verify_cmd=None, confirm_handler=None,
                   auto_approve=True, always_confirm={"run_shell"})
    met, _answer = _run_goal_loop(agent, "Fix add in calc.py", _CHECK, 2, tmp_path)
    [told] = _told(agent)
    assert told.endswith(f" {_AT_END}") and "Rejected" not in told
    assert met and _ran(tmp_path) == 1


def test_the_command_of_a_goal_in_the_terminal_is_announced_only_while_it_holds(tmp_path, monkeypatch):
    agent = _start(tmp_path, [_FIX, _TEST, _DONE, _TEST, _DONE], verify_cmd=None)
    agent.goal_cmd = _CHECK
    _drive_repl_with_one_message(repl, agent, monkeypatch, "Fix add in calc.py")
    assert _told(agent) == [f"{_NO}\n{_RUNS}"] and _ran(tmp_path) == 1
    agent.run_task("Fix add in calc.py")
    assert _told(agent)[1:] == [f"{_NO}\n{_END}"]


def test_a_goal_that_was_stopped_is_not_promised_again(tmp_path, monkeypatch):
    outcome = verify.VerifyOutcome(124, "no output for 600s", stopped=True)
    monkeypatch.setattr("localm.plugins.coder.cli._run_verify", lambda *_a, **_k: outcome)
    agent = _start(tmp_path, [_FIX, _DONE, _TEST, _DONE], verify_cmd=None)
    assert _run_goal_loop(agent, "Fix add in calc.py", _CHECK, 3, tmp_path)[0] is False
    assert _told(agent) == [f"{_NO}\n{_END}"]


def test_after_a_no_the_model_is_not_sent_to_run_the_tests(tmp_path):
    agent = _start(tmp_path, [_FIX, _TEST, _DONE, _DONE], verify_cmd=None, self_verify=True)
    agent.run_task("Fix add in calc.py")
    [nudge] = [text for text in _texts(agent, "user") if text.startswith("[self-verification]")]
    assert "re-read the changed files" in nudge and "run_tests" not in nudge


def test_a_sub_agent_is_promised_nothing(tmp_path):
    parent = _start(tmp_path, [], said=True)
    child = _start(tmp_path, [_TEST, _DONE], parent=parent, verify_cmd=None)
    child.run_task("Fix add in calc.py")
    assert _told(child) == [f"{_NO}\n{_END}"]


def test_where_nobody_can_be_asked_the_denial_stays(tmp_path):
    agent = _start(tmp_path, [_FIX, _TEST, _DONE], verify_cmd=None, confirm_handler=None,
                   auto_approve=True, always_confirm={"run_shell"})
    agent.checks_asker = None
    agent.run_task("Fix add in calc.py")
    [told] = _told(agent)
    assert "no approval handler" in told and not any(word in told for word in ("Rejected", "did not start", "LocaLM"))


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


_STOP = "[circuit breaker: you rejected the last 4 actions"
_OTHER = [_xml("run_shell", command=f"mkdir out{n}") for n in range(4)]


@pytest.mark.parametrize("refused", [[_TEST] * 4, _OTHER], ids=["test runs", "other commands"])
@pytest.mark.parametrize("check, name, end", [(_CHECK, _NAME, "passed"), (_FAILS, _FAILS_NAME, "failed")])
def test_after_four_refusals_the_check_the_person_allowed_runs_once_and_the_model_gets_no_turn(tmp_path, refused, check, name, end):
    agent, said = _start(tmp_path, [_FIX, *refused, _DONE], True, verify_cmd=check), []
    emit = agent._emit
    agent._emit = lambda kind, **data: said.append(str(data.get("text", ""))) or emit(kind, **data)
    answer = agent.run_task("fix add in calc.py")
    assert answer.startswith(_STOP) and _ran(tmp_path) == 1 and agent._last_verify_state == end and not agent.last_run_ok
    assert len(agent.backend.calls) == 6 and f"verification: running `{name}`" in said
    assert (f'your check "{name}" fails (exit 1)' in answer) is (end == "failed")


def test_a_check_that_failed_before_the_refusals_is_not_sent_back_again(tmp_path):
    agent = _start(tmp_path, [_FIX, _DONE, _write(_RIGHT + "# more\n"), *[_TEST] * 4, _DONE], True, verify_cmd=_FAILS)
    answer = agent.run_task("fix add in calc.py")
    assert answer.startswith(_STOP) and _ran(tmp_path) == 2 and len(agent.backend.calls) == 8 and "fails (exit 1)" in answer


@pytest.mark.parametrize("replies, said, task", [
    ([_FIX, *_OTHER], False, ""), (_OTHER, True, ""), ([_FIX, *_OTHER], True, ". Do not run anything.")],
    ids=["the person said no", "nothing was changed", "an order to run nothing"])
def test_after_four_refusals_nothing_runs_that_would_not_run_at_a_normal_end(tmp_path, replies, said, task):
    agent, asked = _start(tmp_path, [*replies, _DONE], said), []
    agent.checks_asker = lambda names: asked.append(names) or (True, False)
    assert agent.run_task("fix add in calc.py" + task).startswith(_STOP) and not _ran(tmp_path) and not asked


def test_an_open_question_is_not_asked_again_after_four_refusals(tmp_path):
    agent, asked = _start(tmp_path, [_FIX, *_OTHER, _DONE]), []
    agent.checks_asker = lambda names: asked.append(len(agent.backend.calls))
    assert agent.run_task("fix add in calc.py").startswith(_STOP) and not _ran(tmp_path) and asked == [2]


def test_a_person_who_is_asked_before_every_run_is_not_asked_again_after_four_refusals(tmp_path):
    agent = _start(tmp_path, [_FIX, *_OTHER, _DONE], True, auto_approve=True, always_confirm={"run_shell"})
    assert agent.run_task("fix add in calc.py").startswith(_STOP) and not _ran(tmp_path)


def test_stop_ends_the_check_that_runs_after_four_refusals(tmp_path):
    waits = [sys.executable, "-c", "import time; open('ran.txt', 'a').write('x'); time.sleep(60)"]
    agent, began = _start(tmp_path, [_FIX, *[_TEST] * 4, _DONE], True, verify_cmd=waits), time.monotonic()

    def press():
        while not _ran(tmp_path) and time.monotonic() - began < 30:
            time.sleep(0.05)
        agent.request_stop()
    threading.Thread(target=press, daemon=True).start()
    answer = agent.run_task("fix add in calc.py")
    assert answer.startswith(_STOP) and time.monotonic() - began < 45 and agent._user_stopped and agent._last_verify_state == "inconclusive"


def test_after_four_refusals_the_linters_run_too_and_what_they_find_is_named(tmp_path, monkeypatch):
    ran = []

    def checks(cwd, files, **options):
        ran.append(files)
        return predone_checks.LintRun("failed", ["mypy"], frozenset({"calc.py:1: error: wrong"}))
    monkeypatch.setattr(predone_checks, "run_checks", checks)
    monkeypatch.setattr(predone_checks, "check_places", lambda *_args: [tmp_path])
    agent = _start(tmp_path, [_FIX, *[_TEST] * 4, _DONE], True)
    answer = agent.run_task("fix add in calc.py")
    assert answer.startswith(_STOP) and ran == [["calc.py"]] and _ran(tmp_path) == 1 and len(agent.backend.calls) == 6
    assert "[lint] mypy still reports 1 problem(s) after 0 fix attempt(s): calc.py:1: error: wrong" in answer


def test_a_declined_command_that_is_no_test_run_is_unchanged(tmp_path):
    agent = _start(tmp_path, [_FIX, _xml("run_shell", command="mkdir out"), _DONE], said=True)
    agent.run_task("Fix add in calc.py")
    assert _told(agent) == [_NO] and _ran(tmp_path) == 1


def test_the_terminal_shows_the_person_only_the_no(tmp_path, capsys):
    agent = _start(tmp_path, [], said=True)
    result = agent._execute_tool(ToolCall("run_shell", {"command": "make test"}, "", 0, 0), interactive=True)
    shown = capsys.readouterr().out
    assert "did not start" in result.output and _NO in shown and "did not start" not in shown
