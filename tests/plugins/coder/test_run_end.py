# SPDX-License-Identifier: AGPL-3.0-or-later
"""How a coder run ends is decided from what the run recorded: red tests that were
not green since, a run that broke off, a change that is owed. The words of the
answer decide nothing."""

from __future__ import annotations

import re
import sys
from pathlib import Path

import pytest

from localm.plugins.coder.agent import loop
from localm.plugins.coder.run_end import (
    FINISHED, NO_CHANGE, NOT_FINISHED, STOPPED, TESTS_FAIL, Facts, decide, no_run_order)
from localm.plugins.coder.session_tests import SessionTests, cut_short
from localm.plugins.coder.testcalls import not_begun, repeatable, runner_call
from tests.plugins.coder.test_loose_call_format import _agent, _Backend, _texts, _xml

_PY = Path(sys.executable).as_posix()
_PYTEST = f'"{_PY}" -m pytest -q -p no:cacheprovider'
_WRONG, _RIGHT = "def add(a, b):\n    return a - b\n", "def add(a, b):\n    return a + b\n"
_TEST = "from calc import add\n\n\ndef test_add():\n    assert add(1, 2) == 3\n"
_SCRIPT = ("import sys\nfrom calc import add\nif add(1, 2) != 3:\n    print('1 failed in 0.1s')\n"
           "    sys.exit(1)\nprint('1 passed in 0.1s')\n")


# --------------------------------------------------------------------------- #
#  The decision                                                                #
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("facts, end, notes", [
    (Facts(stopped=True, broke_off="x", red=("test_a",)), STOPPED, "[tests fail: test_a]"),
    (Facts(broke_off="the turn limit was reached", red=("test_a",)), NOT_FINISHED, "[tests fail: test_a]"),
    (Facts(denied="run_shell", tests_pass=True), NOT_FINISHED,
     "[not finished: run_shell needed a yes and nobody could give it]"),
    (Facts(red=("test_a", "test_b"), change_owed=True), TESTS_FAIL, "[tests fail: test_a; test_b]"),
    (Facts(cut="stopped after 300 s without output"), TESTS_FAIL,
     "[the tests did not finish: stopped after 300 s without output]"),
    (Facts(change_owed=True, tests_pass=True), NO_CHANGE,
     "[no file changed, although the task asks for a change]"),
    (Facts(tests_pass=True), FINISHED, "[tests pass]"),
    (Facts(not_tested="pytest is not installed"), FINISHED, "[not tested: pytest is not installed]"),
    (Facts(tests_pass=True, deleted="test_a.py"), FINISHED, "[failed and then deleted: test_a.py]"),
    (Facts(), FINISHED, ""),
])
def test_the_end_and_what_it_says(facts, end, notes):
    ended = decide(facts)
    assert (ended.end, ended.notes().strip(), ended.ok) == (end, notes, end == FINISHED)


def test_every_place_that_fails_a_run_names_its_reason():
    source = Path(loop.__file__).read_text(encoding="utf-8")
    assert len(re.findall(r"self\._last_run_ok = False", source)) == 1
    reasons = re.findall(r"self\._break_off\((.*?)\)", source)
    assert len(reasons) >= 14 and all(re.fullmatch(r'"[^"]+"', reason) for reason in reasons)


@pytest.mark.parametrize("request_text, words", [
    ("fix add. Do not run anything.", "Do not run anything."),
    ("Fix it without running the tests", "without running the tests"),
    ("fix x, and don't run any tests", "don't run any tests"),
    ("don't test it", "don't test it"),
    ("Do not run anything " + "at all " * 20, None),
    ("the tests don't run on Windows, fix calc.py", ""),
    ("Never run migrations twice: fix the guard.", ""),
    ("Fix the crash; we do not run tests in CI yet.", ""),
    ("Fix add without running the e2e suite.", ""),
    ("Do not run the migrations, fix the guard in db.py and run the tests.", ""),
    ("Error: do not run this script as root", ""), ("run the tests and fix them", ""),
])
def test_an_order_to_run_nothing(request_text, words):
    said = no_run_order(request_text)
    assert said == words if words is not None else (len(said) <= 80 and said.endswith("..."))


# --------------------------------------------------------------------------- #
#  Red test runs until they are green                                          #
# --------------------------------------------------------------------------- #

def _store(tmp_path):
    for name in ("test_a.py", "test_b.py"):
        (tmp_path / name).write_text("def test_x(): pass\n", encoding="utf-8")
    store = SessionTests(tmp_path, written=lambda: [])

    def ran(command, state, output="", runner="pytest"):
        store.record("run_shell", {"command": command}, {"state": state, "detail": "exit 1"},
                     output, runner=runner)
        return [red.label() for red in store.open_reds()]
    return store, ran


_BOTH = "FAILED test_a.py::test_x - x\nFAILED test_b.py::test_x - x\n2 failed in 0.1s"


@pytest.mark.parametrize("command, state, output, left", [
    ("pytest", "passed", "", []),
    ("pytest -q", "passed", "", []),
    ("pytest test_a.py", "passed", "", ["test_x in test_b.py"]),
    ("pytest test_a.py::test_x", "passed", "", ["test_x in test_b.py"]),
    ("pytest -k other", "passed", "", ["test_x in test_a.py, test_x in test_b.py"]),
    ("pytest -v", "failed", "FAILED test_a.py::test_x - x", ["test_x in test_a.py"]),
    ("pytest -x", "failed", "FAILED test_a.py::test_x - x",
     ["test_x in test_a.py, test_x in test_b.py", "test_x in test_a.py"]),
    ("pytest", "did not finish", "", ["test_x in test_a.py, test_x in test_b.py"]),
])
def test_what_a_later_run_clears(tmp_path, command, state, output, left):
    _store_, ran = _store(tmp_path)
    ran("pytest", "failed", _BOTH)
    assert ran(command, state, output) == left


def test_a_green_run_of_another_runner_clears_nothing(tmp_path):
    store, ran = _store(tmp_path)
    ran("cargo test", "failed", "no names", runner="cargo")
    assert ran("pytest", "passed") == ["cargo test (exit 1)"]
    assert ran("cargo test --all", "passed", runner="cargo") == []


def test_a_red_test_whose_file_is_gone_is_no_open_red(tmp_path):
    store, ran = _store(tmp_path)
    ran("pytest", "failed", "FAILED test_a.py::test_x - x")
    (tmp_path / "test_a.py").unlink()
    assert store.open_reds() == [] and store.deleted() == {"test_a.py"}


@pytest.mark.parametrize("command, once_more", [
    ("pytest -q", True), ("cd sub && pytest", True), ("uv run pytest", True),
    ("git stash && pytest", False), ("cd .. && pytest", False), ("pytest | tail", False),
    ("pytest a.py && pytest b.py", False), ("python app.py", False)])
def test_only_one_plain_run_is_repeated(tmp_path, command, once_more):
    assert repeatable(command, tmp_path) is once_more


@pytest.mark.parametrize("command, output, why", [
    ("python -m pytest", "python: No module named pytest", "pytest is not installed"),
    ("npx --no-install jest", "npm error npx canceled due to missing packages", "jest is not installed"),
    ("python -m unittest", "Ran 0 tests in 0.0s\n\nNO TESTS RAN", "no test was found"),
    ("npm test", 'npm error Missing script: "test"', "the project has no npm test"),
    ("pytest --covv", "error: unrecognized arguments", "the test command could not run as written")])
def test_why_a_run_began_no_test(command, output, why):
    assert not_begun(runner_call(command), output) == why


@pytest.mark.parametrize("last, said", [
    (("did not finish", "Test run timed out: no output for 300s. This is", "run_tests"),
     "stopped after 300 s without output"),
    (("unfinished", "['a']: stopped by the tool after 300s without output", None),
     "stopped after 300 s without output"),
    (("did not finish", "Command timed out after 30s", "run_shell"), "stopped after 30 s"),
    (("did not finish", "Command killed", "run_shell"), "stopped"),
    (("passed", "", "run_shell"), ""), (None, "")])
def test_how_a_run_was_cut_short(last, said):
    assert cut_short(last) == said


# --------------------------------------------------------------------------- #
#  The agent, with real tools                                                  #
# --------------------------------------------------------------------------- #

def _write(content, path="calc.py"):
    return _xml("write_file", path=path, content=content)


def _sh(command, **args):
    return _xml("run_shell", command=command, **args)


def _go(tmp_path, replies, task="fix add in calc.py", files=None, **kwargs):
    for name, text in (files or {"calc.py": _WRONG, "test_calc.py": _TEST}).items():
        (tmp_path / name).write_text(text, encoding="utf-8")
    backend = _Backend([_xml("read_file", path="calc.py"), *replies])
    agent = _agent(tmp_path, backend, **kwargs)
    return agent, agent.run_task(task), backend


_CHECK = {"calc.py": _WRONG, "tests.py": _SCRIPT}


def test_only_asked_to_run_the_tests_costs_no_extra_round(tmp_path):
    agent, answer, backend = _go(tmp_path, [_xml("run_tests", runner="pytest"), "Ein Test ist rot."],
                                 "run the tests and tell me the result")
    assert agent._run_end.end == TESTS_FAIL and "[tests fail: test_add in test_calc.py]" in answer
    assert len(backend.calls) == 3


def test_a_stale_red_is_run_once_more(tmp_path):
    agent, answer, backend = _go(
        tmp_path, [_sh(f'"{_PY}" tests.py'), _write(_RIGHT), "Fixed."], files=_CHECK)
    assert agent.last_run_ok and "[tests pass]" in answer and len(backend.calls) == 4


@pytest.mark.parametrize("mode, private", [("PRIVACY", True), ("FULL", False)])
def test_the_repeat_keeps_the_privacy_of_the_session(tmp_path, monkeypatch, mode, private):
    from localm.plugins.coder.audit import SessionMode
    from localm.plugins.coder.tools import shell
    monkeypatch.setenv("LOCALM_HOME", str(tmp_path / "home"))
    real, seen = shell.tool_run_shell, []

    def spy(cwd, command, **kwargs):
        seen.append(bool(kwargs.get("_privacy")))
        return real(cwd, command, **kwargs)
    monkeypatch.setattr(shell, "tool_run_shell", spy)
    agent, _, _ = _go(tmp_path, [_sh(f'"{_PY}" tests.py'), _write(_RIGHT), "Fixed."],
                      files=_CHECK, mode=getattr(SessionMode, mode))
    assert agent.last_run_ok and seen[-1] is private


def test_a_red_that_took_too_long_is_not_repeated(tmp_path, monkeypatch):
    monkeypatch.setattr(loop, "_REPEAT_MAX_S", -1)
    agent, answer, _ = _go(
        tmp_path, [_sh(f'"{_PY}" tests.py'), _write(_RIGHT), "Fixed."], files=_CHECK)
    assert not agent.last_run_ok
    assert ", last seen failing before the last change; not run again: it takes 0 minutes]" in answer


def test_a_document_makes_no_red_stale(tmp_path):
    agent, answer, _ = _go(
        tmp_path, [_sh(f'"{_PY}" tests.py'), _write("red\n", "README.md"), "Noted."],
        "note the red test in README.md", files=_CHECK)
    assert agent._run_end.end == TESTS_FAIL and "last seen" not in answer


def test_an_old_failure_is_named_to_the_model_and_the_person(tmp_path):
    old = "import calc\n\n\ndef test_old():\n    assert 0\n"
    agent, answer, backend = _go(
        tmp_path, [_sh(_PYTEST), _write(_RIGHT), "Fixed; test_old failed before.", "Not mine."],
        files={"calc.py": _WRONG, "test_calc.py": _TEST, "test_old.py": old})
    assert "[tests fail: test_old in test_old.py (was already failing before this task)" in answer
    asked = [t for t in _texts(agent, "user") if t.startswith("[tests] ")]
    assert len(asked) == 1 and "do not edit, skip or delete them" in asked[0]


def test_a_later_task_does_not_run_the_tests_of_an_earlier_one(tmp_path):
    agent, _, backend = _go(tmp_path, [_write(_WRONG + "\n"), "Fixed.", "Fixed.", "It adds."])
    assert not agent.last_run_ok
    before = len(backend.calls)
    answer = agent.run_task("what does calc.py do?")
    assert agent.last_run_ok and len(backend.calls) == before + 1
    assert "[tests fail" not in answer and "[not tested" not in answer


def test_an_order_to_run_nothing_is_obeyed_and_quoted(tmp_path):
    agent, answer, backend = _go(tmp_path, [_write(_RIGHT), "Fixed."],
                                 "fix add in calc.py. Do not run anything.")
    assert agent.last_run_ok and '[not tested: your task says "Do not run anything."]' in answer
    assert agent._session_tests.last_run is None and len(backend.calls) == 3


def test_a_cut_off_test_run_is_no_good_end_until_a_later_one_is_green(tmp_path):
    slow = {"calc.py": _WRONG, "test_calc.py": _TEST, "tests.py": "import time\ntime.sleep(30)\n"}
    cut = [_write(_RIGHT), _sh(f'"{_PY}" tests.py', timeout=1)]
    first, second = tmp_path / "a", tmp_path / "b"
    first.mkdir()
    second.mkdir()
    agent, answer, _ = _go(first, [*cut, "Fixed."], files={k: v for k, v in slow.items() if k != "test_calc.py"})
    assert agent._run_end.end == TESTS_FAIL and "[the tests did not finish: stopped after 1 s]" in answer
    agent, answer, _ = _go(second, [*cut, _sh(_PYTEST + " test_calc.py"), "Fixed."], files=slow)
    assert agent.last_run_ok and "[tests pass]" in answer


def test_a_denied_call_is_not_finished_unless_it_only_was_the_test(tmp_path):
    def deny(agent, call):
        agent._denied_unconfirmed.append((call, "{}", "unconfirmable"))
    from types import SimpleNamespace
    agent, _, _ = _go(tmp_path, [_write(_RIGHT), "Fixed."], files={"calc.py": _WRONG})
    st = SimpleNamespace(possible_write=False)
    deny(agent, "run_shell")
    assert decide(agent._run_facts(st)).end == NOT_FINISHED
    agent._denied_tests = {"{}"}
    ended = decide(agent._run_facts(st))
    assert ended.ok and "[not tested: running tests was not allowed]" in ended.notes()


@pytest.mark.parametrize("check, end, said", [
    (_PYTEST, TESTS_FAIL, "[tests fail: test_add in test_calc.py, after 1 attempt to fix it]"),
    (f'"{_PY}" -c "raise SystemExit(1)"', NOT_FINISHED, "[not finished: your check ")])
def test_a_red_check_of_the_person(tmp_path, check, end, said):
    agent, answer, backend = _go(tmp_path, [_write(_WRONG + "\n"), "Fixed.", "Fixed, really."],
                                 verify_cmd=check)
    assert agent._run_end.end == end and said in answer and len(backend.calls) == 4


def test_the_command_that_decides_the_run_wins(tmp_path):
    from localm.plugins.coder.cli.goal import _run_goal_loop
    for name, text in {"calc.py": _WRONG, "tests.py": _SCRIPT}.items():
        (tmp_path / name).write_text(text, encoding="utf-8")
    agent = _agent(tmp_path, _Backend([_sh(f'"{_PY}" tests.py'), "It is red."]))
    met, answer = _run_goal_loop(agent, "look at the tests", f'"{_PY}" -c "pass"', 1, tmp_path)
    assert met and agent.last_run_ok and "[tests fail: " in answer


def test_an_empty_reply_to_the_request_to_verify_keeps_the_answer(tmp_path):
    agent, answer, _ = _go(tmp_path, [_write(_RIGHT), "add adds now.", "[no tool needed]"],
                           files={"calc.py": _WRONG}, self_verify=True)
    assert agent.last_run_ok and answer.startswith("add adds now.")
    assert "[not tested: no test found for calc.py]" in answer
