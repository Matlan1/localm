# SPDX-License-Identifier: AGPL-3.0-or-later
"""How a run ends whose final answer broke off or is missing: not finished when nothing
else came of it, finished with a word about it when files were changed."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from localm.plugins.coder.cli._main import _incomplete_summary
from localm.plugins.coder.run_end import (
    FINISHED, NO_CHANGE, NOT_FINISHED, STOPPED, TESTS_FAIL, Facts, Said, broken_answer, decide,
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


def _run(tmp_path, task, steps, reply, finish):
    (tmp_path / "calc.py").write_text(_WRONG, encoding="utf-8")
    backend = _FinishBackend([*steps, *[reply] * 8], ["stop"] * len(steps) + [finish] * 8)
    agent = _agent(tmp_path, backend, max_tokens=100, max_turns=20, self_verify=False,
                   auto_approve=True, on_event=lambda e: None)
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
    ("", "stop", "there is no answer"),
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


def test_a_silent_end_after_a_change_is_not_mentioned(tmp_path):
    agent, result = _run(tmp_path, "fix add in calc.py", [_READ, _FIX], "", "stop")
    assert result.end == FINISHED and "no answer" not in result.response
    assert agent._run_end.tests()["answer"] == ""


def test_nothing_said_after_a_command_is_finished_and_told(tmp_path):
    agent, result = _run(tmp_path, "tag this version", [_shell("print(1)")], "", "stop")
    assert result.end == FINISHED and "[there is no answer]" in result.response


@pytest.mark.parametrize("facts, end, told", [
    (Facts(stopped=True, answer="cut"), STOPPED, ""),
    (Facts(broke_off="the turn limit was reached", answer="empty"), NOT_FINISHED, ""),
    (Facts(red=(Said("test_add", tests=["test_add"], old=False, stale=False),), answer="cut"), TESTS_FAIL, "cut"),
    (Facts(change_owed=True, answer="empty"), NO_CHANGE, "empty"),
    (Facts(answer="cut", acted=True), NOT_FINISHED, "cut"),
    (Facts(answer="empty", acted=True), FINISHED, "empty"),
])
def test_what_comes_before_a_broken_answer(facts, end, told):
    ended = decide(facts)
    assert (ended.end, ended.answer) == (end, told)
