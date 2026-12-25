# SPDX-License-Identifier: AGPL-3.0-or-later
"""How a run ends whose final answer broke off or is missing: not finished when nothing
else came of it, finished with a word about it when files were changed."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from localm.plugins.coder.backends.openai_responses import read_reply
from localm.plugins.coder.cli._main import _incomplete_summary
from localm.plugins.coder.run_end import (
    FINISHED, NO_CHANGE, NOT_FINISHED, STOPPED, TESTS_FAIL, Facts, RunEnd, Said, broken_answer, decide,
)
from localm.plugins.coder.runner import run_single_task
from tests.plugins.coder.test_cut_answer_grows import _FinishBackend
from tests.plugins.coder.test_loose_call_format import _agent, _xml

_PY = Path(sys.executable).as_posix()
_HALF = "The fault is in add: it subtracts. To make it right you have to change the"
_WRONG, _RIGHT = "def add(a, b):\n    return a - b\n", "def add(a, b):\n    return a + b\n"
_READ = _xml("read_file", path="calc.py")
_FIX = _xml("write_file", path="calc.py", content=_RIGHT)


def _shell(code: str) -> str:
    return _xml("run_shell", command=f'"{_PY}" -c "{code}"')


def _run(tmp_path, task, steps, reply, finish, **more):
    (tmp_path / "calc.py").write_text(_WRONG, encoding="utf-8")
    backend = _FinishBackend([*steps, *[reply] * 8], ["stop"] * len(steps) + [finish] * 8)
    agent = _agent(tmp_path, backend, max_tokens=100, max_turns=20, self_verify=False,
                   auto_approve=True, on_event=lambda e: None, **more)
    return agent, run_single_task(agent, task)


@pytest.mark.parametrize("text, finish, wrong", [
    ("Done.", "stop", ""), ("Done.", "", ""), ("Done.", "end_turn", ""), ("Done.", "eos", ""),
    ("Done", "length", "cut"), ("", "length", "cut"), ("Done", "model_context_window_exceeded", "cut"),
    ("Do", "content_filter", "held"), ("", "refusal", "held"), ("Do", "error", "error"),
    ("", "stop", "empty"), (" \n", "", "empty"),
])
def test_what_is_wrong_with_an_answer(text, finish, wrong):
    assert broken_answer(text, finish) == wrong


@pytest.mark.parametrize("reply, finish, words", [
    (_HALF, "length", "the answer is cut off"),
    (_HALF, "content_filter", "the answer was held back by a content filter"),
    (_HALF, "error", "the answer broke off with an error of the server"),
    ("", "stop", "there is no final answer"),
    ("[no tool needed]", "stop", "there is no final answer"),
])
def test_a_question_without_a_whole_answer_is_not_finished(tmp_path, reply, finish, words):
    agent, result = _run(tmp_path, "what is wrong with add in calc.py?", [_READ], reply, finish)
    assert (result.success, result.end) == (False, NOT_FINISHED)
    assert f"[not finished: {words}]" in result.response
    assert _incomplete_summary(result.response, (), result.end).startswith(f"Task not finished (exit 1): {words}.")


def test_a_file_a_build_left_behind_is_no_answer(tmp_path):
    steps = [_READ, _shell("open('out.py','w').write('x=1')")]
    agent, result = _run(tmp_path, "why does the build fail?", steps, _HALF, "length")
    assert (tmp_path / "out.py").is_file()
    assert (result.success, result.end) == (False, NOT_FINISHED)


@pytest.mark.parametrize("step", [_FIX, _shell("open('calc.py','w').write('def add(a, b): return a+b')")])
def test_a_change_that_was_made_stays_finished(tmp_path, step):
    agent, result = _run(tmp_path, "fix add in calc.py", [_READ, step], _HALF, "length")
    assert (result.success, result.end) == (True, FINISHED)
    assert "[the answer is cut off]" in result.response and "not finished" not in result.response
    assert agent._run_end.tests()["answer"] == "cut"


def test_an_earlier_whole_answer_is_taken_as_it_was(tmp_path):
    (tmp_path / "calc.py").write_text(_WRONG, encoding="utf-8")
    agent = _agent(tmp_path, _FinishBackend([], []), on_event=lambda e: None)
    st = SimpleNamespace(possible_write=False, faults={"Use pygame.": "", "": "empty", "Use py": "cut"})
    agent._finish_answer("Use pygame.", False, st)
    assert st.answer == ""
    agent._finish_answer("Use py", False, st)
    assert st.answer == "cut"


def test_a_dry_run_without_an_answer_is_not_finished(tmp_path):
    agent, result = _run(tmp_path, "what is wrong with add in calc.py?", [_READ], "", "stop", dry_run=True)
    assert result.end == NOT_FINISHED


def test_the_reason_named_is_the_change_that_is_owed():
    said = decide(Facts(change_owed=True, answer="empty")).notes()
    assert _incomplete_summary(said, (), NOT_FINISHED).startswith(
        "Task not finished (exit 1): no file changed, although the task asks for a change.")


def test_two_reasons_stand_in_one_line():
    ended = decide(Facts(denied="run_shell", never_written=("a.py",), answer="cut"))
    assert ended.notes() == ("\n\n[not finished: run_shell needed a yes and nobody could give it; a.py was cut off while it "
                             "was written and does not exist; the answer is cut off]")


def test_a_run_that_met_its_goal_names_them_without_calling_it_unfinished():
    ended = RunEnd(FINISHED, Facts(never_written=("a.py",), tests_pass=True, answer="cut"))
    assert ended.notes() == ("\n\n[tests pass]\n\n[a.py was cut off while it was written and does not exist]"
                             "\n\n[the answer is cut off]")


@pytest.mark.parametrize("command", ["make docs", "pytest"])
def test_a_met_goal_with_a_cut_answer_is_not_called_unfinished(tmp_path, command):
    agent = _agent(tmp_path, _FinishBackend([], []), on_event=lambda e: None)
    end = agent._run_end = decide(Facts(answer="cut"))
    assert "not finished" in end.notes()
    assert agent.goal_met("It is" + end.notes(), command) == "It is\n\n[the answer is cut off]"
    assert agent._run_end.end == FINISHED


def test_a_refusal_of_an_openai_model_is_an_answer_held_back():
    reply = read_reply({"status": "completed", "output": [{"type": "message", "content": [
        {"type": "refusal", "refusal": "I can't help with that."}]}]})
    assert reply.finish == "refusal"


def test_a_silent_end_after_a_change_is_not_mentioned(tmp_path):
    agent, result = _run(tmp_path, "fix add in calc.py", [_READ, _FIX], "", "stop")
    assert result.end == FINISHED and "no final answer" not in result.response
    assert agent._run_end.tests()["answer"] == ""


@pytest.mark.parametrize("task, step", [
    ("tag this version", _shell("print(1)")),
    ("commit this", _xml("git_commit", message="m")),
    ("Can you commit this?", _xml("git_commit", message="m")),
    ("Kannst du das committen?", _xml("git_commit", message="m")),
    ("fill in the form", _xml("browser_fill", selector="#a", text="x")),
    ("run the tests", _xml("run_tests")),
])
@pytest.mark.parametrize("reply, finish, words", [
    ("", "stop", "there is no final answer"), (_HALF, "length", "the answer is cut off")])
def test_work_that_changes_no_file_is_finished_and_told(tmp_path, task, step, reply, finish, words):
    (tmp_path / "test_ok.py").write_text("def test_ok():\n    pass\n", encoding="utf-8")
    agent, result = _run(tmp_path, task, [step], reply, finish)
    assert (result.success, result.end) == (True, FINISHED)
    assert f"[{words}]" in result.response


@pytest.mark.parametrize("said", [
    "add subtracts its numbers; it has to add them.\n" + _READ,
    "add subtracts its numbers; it has to add them.\n" + _xml("set_todos", todos=[]),
])
def test_an_answer_beside_a_call_and_then_silence_is_not_unfinished(tmp_path, said):
    agent, result = _run(tmp_path, "what is wrong with add in calc.py?", [said], "", "stop")
    assert result.end == FINISHED and "[there is no final answer]" in result.response


def test_an_announced_step_is_no_answer(tmp_path):
    said = "Let me read calc.py.\n" + _READ
    agent, result = _run(tmp_path, "what is wrong with add in calc.py?", [said], "", "stop")
    assert result.end == NOT_FINISHED


def test_a_cut_answer_after_words_beside_a_call_is_not_finished(tmp_path):
    agent, result = _run(tmp_path, "what is wrong with add in calc.py?", ["I look at it.\n" + _READ], _HALF, "length")
    assert result.end == NOT_FINISHED


@pytest.mark.parametrize("facts, end, told", [
    (Facts(stopped=True, answer="cut"), STOPPED, ""),
    (Facts(broke_off="the turn limit was reached", answer="empty"), NOT_FINISHED, ""),
    (Facts(red=(Said("test_add", tests=["test_add"], old=False, stale=False),), answer="cut"), TESTS_FAIL, "cut"),
    (Facts(change_owed=True, answer="empty"), NO_CHANGE, "empty"),
    (Facts(answer="cut", acted=True), FINISHED, "cut"),
    (Facts(answer="held"), NOT_FINISHED, "held"),
    (Facts(answer="empty", acted=True), FINISHED, "empty"),
])
def test_what_comes_before_a_broken_answer(facts, end, told):
    ended = decide(facts)
    assert (ended.end, ended.answer) == (end, told)
