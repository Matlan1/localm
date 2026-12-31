# SPDX-License-Identifier: AGPL-3.0-or-later
"""How a coder run ends is decided from what the run recorded: red tests that were
not green since, a run that broke off, a change that is owed. The words of the
answer decide nothing."""

from __future__ import annotations

import ast
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from localm.plugins.coder import leftovers
from localm.plugins.coder import predone_checks  # noqa: F401  (it takes files_state over at its first import)
from localm.plugins.coder.agent import loop
from localm.plugins.coder.run_end import (
    FINISHED, NO_CHANGE, NOT_FINISHED, REASONS, STOPPED, TESTS_FAIL, Facts, Order, Said, decide, no_run_order, order_after,
    reason)
from localm.plugins.coder.session_tests import SessionRun, SessionTests, cut_short, files_state, run_session_tests
from localm.plugins.coder.testcalls import all_skipped, not_begun, only_tests, run_words, runner_call
from localm.plugins.coder.tools import TOOL_REGISTRY
from tests.plugins.coder.test_loose_call_format import _agent, _Backend, _texts, _xml

_RUN_SHELL = TOOL_REGISTRY["run_shell"]
_PY = Path(sys.executable).as_posix()
_PYTEST = f'"{_PY}" -m pytest -q -p no:cacheprovider'
_WRONG, _RIGHT = "def add(a, b):\n    return a - b\n", "def add(a, b):\n    return (a + b)\n"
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
    (Facts(tests_pass=True, deleted=("test_a.py",)), FINISHED, "[failed and is no longer there: test_a.py]"),
    (Facts(tests_pass=True, weaker=("test_a.py",)), FINISHED, "[tests pass, but test_a.py was changed after it failed]"),
    (Facts(tests_pass=True, taken=("a.py",)), FINISHED, "[tests pass, but checks were removed or switched off in a.py]"),
    (Facts(tests_pass=True, taken=("a", "b", "c", "d"), weaker=("e",)), FINISHED,
     "[tests pass, but checks were removed or switched off in a, b, c and 1 more, and e was changed after it failed]"),
    (Facts(red=("test_a",), taken=("a.py",)), TESTS_FAIL, "[tests fail: test_a]"),
    (Facts(taken=("a.py",)), FINISHED, "[checks were removed or switched off in a.py]"),
    (Facts(tests_pass=True, weaker=("a", "b")), FINISHED, "[tests pass, but a and b were changed after they failed]"),
    (Facts(tests_pass=True, weaker=("a", "b", "c", "d", "e")), FINISHED,
     "[tests pass, but a, b, c and 2 more were changed after they failed]"),
    (Facts(tests_pass=True, touched=("a.c:3,4",)), FINISHED,
     "[tests pass, with changes in a.c:3,4 after a failed test run: check that they are what you asked for]"),
    (Facts(tests_pass=True, unnamed=True, touched=("a.c:3",)), FINISHED,
     "[the tests ran and none failed, with changes in a.c:3 after a failed test run: check that they are what you asked for]"),
    (Facts(tests_pass=True, weaker=("a.c",), touched=("a.c:3",)), FINISHED,
     "[tests pass, but a.c was changed after it failed: check that the changes in a.c:3 are what you asked for]"),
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
    ("Fix it without running the tests", ""),
    ("Add a --dry-run flag to cli.py: do not execute anything, only print", ""),
    ("The preview button must work, but never run code", ""),
    ("Add a --fast flag, but do not run the tests.", "do not run the tests."),
    ("Make the CLI exit cleanly without executing commands.", ""),
    ("fix x, and don't run any tests", "don't run any tests"),
    ("don't test it", "don't test it"),
    ("Do not run anything " + "at all " * 20, None),
    ("the tests don't run on Windows, fix calc.py", ""),
    ("Never run migrations twice: fix the guard.", ""),
    ("Fix the crash; we do not run tests in CI yet.", ""),
    ("Fix add without running the e2e suite.", ""),
    ("Do not run the migrations, fix the guard in db.py and run the tests.", ""),
    ("Error: do not run this script as root", ""), ("run the tests and fix them", ""),
    ("Don\u2019t run the tests", "Don't run the tests"),
    ("do not run any of the tests", "do not run any of the tests"),
    ("do not run `pytest`", "do not run pytest"),
    ("no tests needed, don't run them", "don't run them"),
    ("- fix add\n- do not run the tests", "do not run the tests"),
    ("Add a --dry-run flag that shows the plan without executing commands.", ""),
    ("The CI passes without running the tests, find out why and fix it", ""),
    ("Add an option to build without running the tests", ""),
    ("If the input is empty, do not run.", ""),
    ("Fix a.py\n```\n# safe, do not execute\n```", ""), ("npm ERR! Please do not run this.", ""),
    ('Print "do not run the tests" when x is set.', ""),
    ("Fix add. There is also a deploy.sh, do not run it.", ""),
    ("Fix add. Do not run all tests, only test_calc.py.", ""),
    ("Do not run the tests until you have fixed add.", ""),
    ("The suite is slow, do not run it.", "do not run it."),
    ("Do not run anything, only edit calc.py.", "Do not run anything, only edit calc.py."),
])
def test_an_order_to_run_nothing(request_text, words):
    said = no_run_order(request_text).words
    assert said == words if words is not None else (len(said) <= 80 and said.endswith("..."))


@pytest.mark.parametrize("message, order", [
    ("ok, now run the tests and fix what fails", ""), ("also rename b", "Do not run it."),
    ("the tests do not run here", "Do not run it."),
    ("please run prettier over the tests folder", "Do not run it."), ("do not run anything", "do not run anything")])
def test_a_further_message_can_lift_the_order(message, order):
    assert order_after(message, Order("Do not run it.")).words == order


def test_a_long_run_of_blank_lines_is_read_quickly():
    import time
    began = time.perf_counter()
    no_run_order("fix it" + " \n" * 20_000 + "x")
    assert time.perf_counter() - began < 2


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
    ("pytest test_a.py::test_x", "passed", "", ["test_x in test_a.py, test_x in test_b.py"]),
    ("pytest -k other", "passed", "", ["test_x in test_a.py, test_x in test_b.py"]),
    ("pytest -v", "failed", "FAILED test_a.py::test_x - x", ["test_x in test_a.py"]),
    ("pytest -x test_a.py test_b.py", "failed", "FAILED test_a.py::test_x - x",
     ["test_x in test_a.py, test_x in test_b.py", "test_x in test_a.py"]),
    ("pytest", "did not finish", "", ["test_x in test_a.py, test_x in test_b.py"]),
    ("pytest --ignore=test_a.py", "passed", "", ["test_x in test_a.py, test_x in test_b.py"]),
    ("RUN_FEW=1 pytest", "passed", "", ["test_x in test_a.py, test_x in test_b.py"]),
])
def test_what_a_later_run_clears(tmp_path, command, state, output, left):
    _store_, ran = _store(tmp_path)
    ran("pytest", "failed", _BOTH)
    assert ran(command, state, output) == left


def test_a_green_run_of_another_runner_clears_nothing(tmp_path):
    store, ran = _store(tmp_path)
    ran("cargo test", "failed", "no names", runner="cargo")
    assert ran("pytest", "passed") == ["cargo test (exit 1)"]
    assert ran("cargo test -q", "passed", runner="cargo") == []


@pytest.mark.parametrize("red, green, runner, cleared", [
    ("go test ./...", "go test -run TestB ./...", "go", False), ("cargo test", "cargo test parser", "cargo", False),
    ("python -m unittest test_a", "python -m unittest test_b", "unittest", False),
    ("mvn test", "mvn test -Dtest=X", "mvn", False), ("npm test", "npm test -- calc", "npm test", False),
    ("go test -run TestB ./...", "go test ./...", "go", False), ("cargo test", "cargo test --all", "cargo", False),
    ("pytest -W error", "pytest", "pytest", False), ("go test ./...", "go test", "go", False),
    ("cargo test --workspace", "cargo test", "cargo", False), ("pytest -x", "pytest", "pytest", True),
    ("uv run pytest", "python -m pytest", "pytest", True),
    ("pytest --runslow", "pytest", "pytest", False), ("pytest -m slow", "pytest", "pytest", False),
    ("cargo test", "cargo test -p b", "cargo", False), ("node --test", "node --test bar.js", "node --test", False),
    ("cargo test 2>&1 | tail -50", "cargo test 2>&1 | tail -20", "cargo", True),
    ("pytest", "pytest > out.txt 2>&1", "pytest", True),
    ("pytest -m slow -v", "pytest -m slow", "pytest", True), ("CI=true npm test", "npm test", "npm test", False)])
def test_a_part_of_the_tests_clears_no_other_part(tmp_path, red, green, runner, cleared):
    store, ran = _store(tmp_path)
    ran(red, "failed", "no names", runner=runner)
    assert (ran(green, "passed", runner=runner) == []) is cleared


@pytest.mark.parametrize("green, left", [
    ("pytest sub", 0), ("cd sub && pytest", 0), ("pytest sub/test_s.py", 0), ("pytest", 0),
    ("pytest -k sub", 1)])
def test_a_red_run_in_a_folder_is_cleared_by_a_run_that_names_the_folder(tmp_path, green, left):
    store, ran = _store(tmp_path)
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "test_s.py").write_text("def test_x(): pass\n", encoding="utf-8")
    assert ran("cd sub && pytest", "failed", "FAILED test_s.py::test_x - x") == ["test_x in sub/test_s.py"]
    assert ran("cd sub && pytest -k other", "passed") != [] and len(ran(green, "passed")) == left


@pytest.mark.parametrize("red, settings, cleared", [
    ("pytest test_a.py", "", True), ("pytest test_a.py::test_x", "[pytest]\naddopts = -q --strict-markers", True),
    ("pytest test_a.py", "[pytest]\ntestpaths = tests", False), ("pytest test_a.py", "[pytest]\ntestpaths =\n  .", True),
    ("pytest test_a.py", "[pytest]\naddopts = -m 'not slow'", False), ("pytest --runslow test_a.py", "", False)])
def test_a_green_run_of_everything_clears_what_it_is_known_to_have_run(tmp_path, red, settings, cleared):
    _store_, ran = _store(tmp_path)
    (tmp_path / "pytest.ini").write_text(settings, encoding="utf-8")
    assert ran(red, "failed", "FAILED test_a.py::test_x - x") == ["test_x in test_a.py"]
    assert (ran("pytest", "passed") == []) is cleared and ran(red + " -v", "passed") == []


def test_a_folder_named_like_the_task_does_not_make_a_run_partial(tmp_path):
    store, ran = _store(tmp_path)
    (tmp_path / "test").mkdir()
    ran("cargo test", "failed", "no names", runner="cargo")
    assert ran("pytest test", "passed") != [] and ran("cargo test", "passed", runner="cargo") == []


def test_the_runner_is_part_of_what_run_tests_ran(tmp_path):
    store, _ = _store(tmp_path)
    for runner, state in (("pytest", "failed"), ("npm test", "passed")):
        store.record("run_tests", {}, {"state": state, "detail": ""}, "", runner=runner)
    assert [red.runner for red in store.open_reds()] == ["pytest"]


def test_the_own_run_clears_only_what_it_ran(tmp_path):
    store, ran = _store(tmp_path)
    ran("pytest", "failed", _BOTH)
    store.settle(SessionRun("passed", ["test_a.py", "test_b.py"], unrun=["test_a.py"]))
    assert [red.label() for red in store.open_reds()] == ["test_x in test_a.py"]


def test_a_run_that_stopped_early_takes_no_failure_back(tmp_path):
    store, ran = _store(tmp_path)
    ran("pytest test_a.py", "failed", "FAILED test_a.py::test_x - x")
    ran("pytest", "failed", "ERROR test_b.py - SyntaxError\n!!!!! Interrupted: 1 error during collection !!!!!")
    assert ran("pytest test_b.py", "passed")[0] == "test_x in test_a.py"
    assert ran("pytest", "passed") == []


@pytest.mark.parametrize("command, words, unsure", [
    ('"C:/x y/python.exe" -m pytest -q --tb short', [], []), ("uv run pytest --maxfail=1 .", [], []),
    ("pytest -n 4", ["-n", "4"], []), ("pytest --runslow -k a", ["--runslow", "-k", "a"], ["--runslow", "-k", "a"]),
    ("RUN_FEW=1 pytest", ["RUN_FEW=1"], ["RUN_FEW=1"]), ("CI=1 pytest", ["CI=1"], []),
    ("npm run build && npm test", [], []), ("python test_a.py", ["test_a.py"], ["test_a.py"]),
    ("python tests.py", [], []), ("docker compose run web pytest", ["docker", "web"], ["docker", "web"]),
    ("make -C sub test", ["-C", "sub"], ["-C"]), ("go test ./...", ["./..."], []), ("pytest; rm x", [], []),
    ("pytest -k run", ["-k", "run"], ["-k", "run"]), ("npm test -- --foo", [], []), ("npm test -- --foo bar", ["--foo", "bar"], ["--foo", "bar"]),
    ("yarn workspace api test", ["api"], ["api"]), ("gradle clean :api:test", [":api:test"], [":api:test"]),
    ("mvn clean test", [], []), ("python3.9 -m pytest", ["python3.9"], []), ("python manage.py test", [], []),
    ("uv run --python 3.9 pytest", ["--python", "3.9"], []), ("timeout 600 pytest", [], []), ("npx -y jest", [], []),
    ("cargo +nightly test", ["+nightly"], [])])
def test_the_words_that_may_change_a_result_and_which_tests_run(command, words, unsure):
    assert run_words(command) == (words, unsure)


@pytest.mark.parametrize("command", ["ls; pytest", "pytest a.py && pytest b.py", "ls"])
def test_a_line_whose_tests_cannot_be_told(command):
    assert run_words(command) is None


@pytest.mark.parametrize("text, skipped", [
    ("== 3 skipped in 0.1s ==", True), ("== 1 passed, 3 skipped in 0.1s ==", False),
    ("Ran 2 tests in 0.0s\n\nOK (skipped=2)", True), ("Ran 3 tests in 0.0s\n\nOK (skipped=2)", False),
    ("Tests:       2 skipped, 2 total", True), ("Tests:  2 skipped, 1 passed, 3 total", False),
    ("\u2139 pass 0\n\u2139 fail 0\n\u2139 skipped 2", True), ("OK", False)])
def test_a_run_that_only_skipped(text, skipped):
    assert all_skipped(text) is skipped


def test_a_red_test_whose_file_is_gone_is_no_open_red(tmp_path):
    store, ran = _store(tmp_path)
    ran("pytest", "failed", "FAILED test_a.py::test_x - x")
    (tmp_path / "test_a.py").unlink()
    assert store.open_reds() == [] and store.deleted() == {"test_a.py"}


@pytest.mark.parametrize("command, alone", [
    ("pytest -q", True), ("cd sub && pytest", True), ("uv run pytest", True), ("make test", True),
    ("pytest -q 2>&1 | tail -20", True), ("npm test | Select-String fail", True),
    ("go test ./... | grep FAIL | head -3", True), ("set PYTHONPATH=src&& pytest", True),
    ("CI=1 npx jest -u", True), ("pytest -k 'a > b' 2>/dev/null", True), ("coverage run -m pytest", True),
    ("git stash && pytest", False), ("cd .. && pytest", False), ("pytest a.py && pytest b.py", False),
    ("pytest; rm x", False), ("pytest & rm x", False), ("pytest; tail x", False), ("pytest && head x", False), ("pytest | tee out.txt", False),
    ("pytest | xargs rm", False), ("pytest > out.txt", False), ("pytest | tail > out.txt", False),
    ("pytest $(rm x)", False), ("pytest `rm x`", False), ("rm -rf x -- pytest", False),
    ('python -c "import x" -- pytest', False), ("pytest --version", False), ("python app.py", False),
    ("make deploy check", False), ("mvn clean deploy test", False), ('bash -c "rm x && pytest"', False)])
def test_a_command_that_is_a_test_run_and_nothing_else(tmp_path, command, alone):
    assert only_tests(command, tmp_path) is alone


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
    tmp_path.mkdir(exist_ok=True)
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
    monkeypatch.setenv("LOCALM_HOME", str(tmp_path / "home"))
    real, seen = _RUN_SHELL.fn, []

    def spy(cwd, command, **kwargs):
        seen.append(bool(kwargs.get("_privacy")))
        return real(cwd, command, **kwargs)
    monkeypatch.setattr(_RUN_SHELL, "fn", spy)
    agent, _, _ = _go(tmp_path, [_sh(f'"{_PY}" tests.py'), _write(_RIGHT), "Fixed."],
                      files=_CHECK, mode=getattr(SessionMode, mode))
    assert agent.last_run_ok and seen == [private, private]


def test_a_red_that_took_too_long_is_not_repeated(tmp_path, monkeypatch):
    monkeypatch.setattr(loop, "_REPEAT_MAX_S", -1)
    agent, answer, _ = _go(
        tmp_path, [_sh(f'"{_PY}" tests.py'), _write(_RIGHT), "Fixed."], files=_CHECK)
    assert not agent.last_run_ok
    assert ", last seen failing before the last change; not run again: it takes 0 minutes]" in answer


_UNIT = ("import unittest\nfrom calc import add\n\n\nclass T(unittest.TestCase):\n"
         "    def test_a(self):\n        self.assertEqual(add(1, 2), 3)\n")


def test_a_stale_run_tests_call_without_a_known_file_is_run_once_more(tmp_path):
    agent, answer, _ = _go(tmp_path, [_xml("run_tests", runner="unittest"), _write(_RIGHT), "Fixed."],
                           files={"calc.py": _WRONG, "test_u.py": _UNIT})
    assert agent.last_run_ok and "[tests pass]" in answer


def test_a_red_run_in_a_folder_is_repeated_there(tmp_path):
    (tmp_path / "backend").mkdir()
    (tmp_path / "backend" / "test_e.py").write_text(
        "import os\n\n\ndef test_e():\n    assert os.path.exists('../do' + 'ne.py') and os.path.exists('here')\n",
        encoding="utf-8")
    (tmp_path / "backend" / "here").write_text("", encoding="utf-8")
    agent, answer, _ = _go(tmp_path, [_sh("cd backend && " + _PYTEST), _write("x = 1\n", "done.py"), "Written."],
                           "write done.py", files={"calc.py": _RIGHT})
    assert agent.last_run_ok and "[tests fail" not in answer
    assert agent._session_tests.to_rerun() == ([], [])


def test_a_red_background_run_is_run_once_more(tmp_path):
    from localm.plugins.coder.parser import ToolCall
    from localm.plugins.coder.tools import ToolResult
    agent, _, _ = _go(tmp_path, ["Nothing to do."], "what does calc.py do?",
                      files={"calc.py": _RIGHT, "tests.py": _SCRIPT})
    command = f'"{_PY}" tests.py'
    agent._note_test_run(
        ToolCall("check_shell_job", {"job_id": "j1"}, "", 0, 0),
        ToolResult(ok=False, output="<exit_code>1</exit_code>", test_command=command,
                   test_output="1 failed in 0.1s", test_started=1.0))
    assert len(agent._session_tests.open_reds()) == 1
    agent._finish_answer("Done.", False, SimpleNamespace(possible_write=False))
    assert agent._session_tests.open_reds() == []


def test_a_wrong_fix_is_not_hidden_by_a_repeat_without_the_options(tmp_path):
    slow = ("import os\nimport pytest\nfrom calc import add\n\n\n"
            "@pytest.mark.skipif('SLOW' not in os.environ, reason='slow')\n"
            "def test_add():\n    assert add(1, 2) == 3\n\n\ndef test_ok():\n    pass\n")
    (tmp_path / "conftest.py").write_text(
        "import os\n\n\ndef pytest_addoption(parser):\n    parser.addoption('--runslow', action='store_true')\n"
        "\n\ndef pytest_configure(config):\n    if config.getoption('--runslow'):\n"
        "        os.environ['SLOW'] = '1'\n", encoding="utf-8")
    agent, answer, _ = _go(tmp_path, [_sh(_PYTEST + " --runslow test_calc.py"), _write(_WRONG + "\n"), "Fixed."],
                           files={"calc.py": _WRONG, "test_calc.py": slow})
    assert not agent.last_run_ok and "[tests fail: test_add in test_calc.py" in answer


def test_a_stop_during_the_repeat_ends_the_run_as_stopped(tmp_path, monkeypatch):
    real, ran = _RUN_SHELL.fn, []

    def stopping(cwd, command, **kwargs):
        ran.append(command)
        if len(ran) == 3:
            agent.request_stop()
        return real(cwd, command, **{k: v for k, v in kwargs.items() if k != "_cancel"})
    monkeypatch.setattr(_RUN_SHELL, "fn", stopping)
    other = _SCRIPT.replace("1 failed", "2 failed")
    for name, text in {"calc.py": _WRONG, "a_tests.py": _SCRIPT, "b_tests.py": other}.items():
        (tmp_path / name).write_text(text, encoding="utf-8")
    agent = _agent(tmp_path, _Backend([
        _xml("read_file", path="calc.py"), _sh(f'"{_PY}" a_tests.py'), _sh(f'"{_PY}" b_tests.py'),
        _write(_RIGHT), "Fixed."]))
    agent.run_task("fix add in calc.py")
    assert agent._run_end.end == STOPPED and len(ran) == 3


def test_a_change_made_after_the_reminder_counts(tmp_path, monkeypatch):
    from localm.plugins.coder.agent import Agent
    monkeypatch.setattr(Agent, "_arm_forced_call", lambda self: False)
    shown = "Here is calc.py:\n```python\ndef sub(a, b):\n    return a - b\n```\n"
    agent, answer, _ = _go(tmp_path, [shown, shown, _write(_RIGHT + "\n\ndef sub(a, b):\n    return a - b\n"),
                                      "sub is there."],
                           "implement sub in calc.py", files={"calc.py": _RIGHT})
    assert any(t.startswith("[unverified code]") for t in _texts(agent, "user"))
    assert agent.last_run_ok and "no file changed" not in answer


def test_what_someone_else_changed_is_not_this_tasks_change(tmp_path):
    files = {"calc.py": _RIGHT, "test_calc.py": _TEST}
    for name, text in files.items():
        (tmp_path / name).write_text(text, encoding="utf-8")
    for args in (["init", "-q"], ["add", "-A"],
                 ["-c", "user.name=t", "-c", "user.email=t@example.com", "commit", "-q", "-m", "x"]):
        subprocess.run(["git", *args], cwd=tmp_path, check=True, capture_output=True)
    agent, _, _ = _go(tmp_path, [_sh("git status"), "Clean.", "It adds.", "It adds."], "is the tree clean?",
                      files=files)
    leftovers.settle()
    (tmp_path / "calc.py").write_text(_WRONG, encoding="utf-8")
    answer = agent.run_task("what does calc.py do?")
    assert agent._changed_by_commands(set()) == []
    assert agent.last_run_ok and "[tests" not in answer and agent._session_tests.last_run is None
    assert not any(t.startswith("[tests] ") for t in _texts(agent, "user"))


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
    def deny(agent, call, command):
        agent._denied_unconfirmed[:] = [(call, '{"command": "%s"}' % command, "unconfirmable")]
    agent, _, _ = _go(tmp_path, [_write(_RIGHT), "Fixed."], files={"calc.py": _WRONG})
    st = SimpleNamespace(possible_write=False)
    deny(agent, "run_shell", "deploy.sh")
    assert decide(agent._run_facts(st)).end == NOT_FINISHED
    for call in ("run_shell", "sub-agent fixer:run_shell"):
        deny(agent, call, "pytest -q")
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


# --------------------------------------------------------------------------- #
#  The state of the files                                                      #
# --------------------------------------------------------------------------- #

def _put(folder, *names):
    for name in names:
        (folder / name).parent.mkdir(parents=True, exist_ok=True)
        (folder / name).write_text("x\n", encoding="utf-8")


def test_the_files_that_count(tmp_path, monkeypatch):
    _put(tmp_path, "a.py", "cfg.json", "requirements-dev.txt", "Makefile", "README.md", "out.txt",
         "build/b.py", ".hidden/c.py", "node_modules/d.js", "gen/e.json")
    (tmp_path / ".gitignore").write_text("gen/\n*.txt\n", encoding="utf-8")
    plain = {"a.py", "cfg.json", "Makefile", "requirements-dev.txt"}
    assert set(files_state(tmp_path)) == plain | {"gen/e.json"}
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True, capture_output=True)
    assert set(files_state(tmp_path)) == {"a.py", "cfg.json", "Makefile", "build/b.py", ".hidden/c.py"}
    assert set(files_state(tmp_path / "gen")) == {"e.json"}
    monkeypatch.setattr("localm.plugins.coder.session_tests._MAX_ENTRIES", 2)
    assert files_state(tmp_path) is None


def test_a_folder_too_large_to_look_at_never_has_passing_tests(tmp_path, monkeypatch):
    for limit, passes in ((9, True), (0, False)):
        monkeypatch.setattr("localm.plugins.coder.session_tests._MAX_ENTRIES", limit)
        store = SessionTests(tmp_path, written=lambda: ["a.py"])
        store.reset()
        store.begin()
        _put(tmp_path, "a.py")
        store.record("run_shell", {"command": "pytest"}, {"state": "passed"}, "1 passed")
        assert store.changed() == ["a.py"] and store.passes() is passes
        (tmp_path / "a.py").unlink()


@pytest.mark.parametrize("command, changed, passes", [
    ("pytest", "a.py", True), ("pytest", "app.ts", False), ("pytest", "cfg.json", True),
    ("pytest -k x", "a.py", False), ("pytest", "test_a.py", True), ("pytest test_b.py", "test_a.py", False),
    ("pytest test_a.py", "test_a.py", True), ("npm test", "app.ts", True), ("pytest -W error", "a.py", True), ("npm run test:unit", "app.ts", False),
    ("cd sub && pytest", "a.py", False), ("cd sub && pytest", "sub/a.py", True), ("make test", "app.ts", True),
    ("go test ./...", "pkg/a.go", True), ("go test", "pkg/a.go", False), ("go test", "a.go", True),
    ("npm test", "web/app.js", False), ("python tests.py", "a.py", True), ("python test_b.py", "a.py", False),
    ("npm run build && npm test", "app.ts", True), ("mvn test && pytest", "a.py", False)])
def test_what_a_green_run_proves(tmp_path, command, changed, passes):
    _put(tmp_path, "test_b.py", "web/package.json", "sub/other.txt")
    store = SessionTests(tmp_path)
    store.reset()
    store.begin()
    _put(tmp_path, changed)
    store.record("run_shell", {"command": command}, {"state": "passed"}, "")
    assert store.passes() is passes
    _put(tmp_path, "later.toml")
    store.look()
    assert store.passes() is False


def test_the_files_are_looked_at_only_when_something_may_change_them(tmp_path, monkeypatch):
    from localm.plugins.coder import session_tests
    real, looks = session_tests.files_state, []
    monkeypatch.setattr(session_tests, "files_state", lambda cwd: looks.append(1) or real(cwd))
    agent, _, _ = _go(tmp_path, ["It adds.", "Four."], "what does calc.py do?", files={"calc.py": _RIGHT})
    agent.run_task("what is 2 plus 2?")
    assert looks == [] and agent.last_run_ok
    monkeypatch.setattr(session_tests, "_MAX_ENTRIES", 0)
    agent.backend.replies = ([_write("# a\n" + _RIGHT), "Done.", _write("# b\n" + _RIGHT), "Done."])
    for task in ("add a comment to calc.py", "change the comment in calc.py"):
        answer = agent.run_task(task)
        assert "[not tested: " in answer
    assert looks == [1]


@pytest.mark.parametrize("order, asks", [("", 1), (" Do not run any tests.", 0)])
def test_an_order_to_run_nothing_asks_about_no_check(tmp_path, order, asks):
    asked = []

    def ask(names):
        asked.append(names)
        return False, False
    for name, text in {"calc.py": _WRONG, "test_calc.py": _TEST}.items():
        (tmp_path / name).write_text(text, encoding="utf-8")
    agent = _agent(tmp_path, _Backend([_xml("read_file", path="calc.py"), _write(_RIGHT), "Fixed."]),
                   auto_approve=False, confirm_handler=lambda call: True)
    agent.checks_asker = ask
    agent.run_task("fix add in calc.py." + order)
    assert len(asked) == asks


def test_a_job_of_an_earlier_task_keeps_the_files_it_began_with(tmp_path):
    store = SessionTests(tmp_path)
    store.job_starts.append((1.0, store.look()))
    store.reset()
    store.begin()
    assert store.job_starts == [(1.0, {})]


def test_a_run_that_may_have_begun_before_a_change_proves_nothing(tmp_path):
    store = SessionTests(tmp_path)
    store.reset()
    store.begin()
    began = store.look()
    _put(tmp_path, "a.py")
    for files in (began, None):
        store.record("run_shell", {"command": "pytest"}, {"state": "passed"}, "", began=files)
        assert store.passes() is False
    store.record("run_shell", {"command": "pytest"}, {"state": "passed"}, "")
    assert store.passes() is True
    store.record("run_shell", {"command": "pytest"}, {"state": "unknown"}, "")
    assert store.passes() is False


@pytest.mark.parametrize("printed, passes", [
    ("1 passed", False), ("PASS packages/a/calc.test.js", True), ("\u2713 packages/a/calc.test.js (2 tests)", True),
    ("> echo PASS packages/a/calc.test.js\nPASS other.test.js", False),
    ("SKIPPED packages/a/calc.test.js PASS", False)])
def test_a_covering_test_counts_when_the_output_shows_it_ran(tmp_path, printed, passes):
    _put(tmp_path, "packages/a/calc.test.js", "packages/a/package.json", "other.test.js")
    store = SessionTests(tmp_path)
    store.reset()
    store.begin()
    _put(tmp_path, "packages/a/calc.js")
    store.record("run_shell", {"command": "npm test"}, {"state": "passed"}, printed)
    assert store.passes() is passes and store.unproven == ([] if passes else ["packages/a/calc.test.js"])


def test_unittest_alone_does_not_reach_a_folder_that_is_no_package(tmp_path):
    _put(tmp_path, "tests/test_a.py", "test_other.py")
    store = SessionTests(tmp_path)
    store.reset()
    store.begin()
    _put(tmp_path, "a.py")
    (tmp_path / "tests" / "test_a.py").write_text("import a\n", encoding="utf-8")
    store.record("run_shell", {"command": "python -m unittest"}, {"state": "passed"}, "OK")
    assert store.passes() is False and store.to_rerun() == ([], ["tests/test_a.py"])
    _put(tmp_path, "tests/__init__.py")
    store.record("run_shell", {"command": "python -m unittest"}, {"state": "passed"}, "OK")
    assert store.passes() is True


def test_a_run_in_a_way_of_its_own_is_not_replaced_by_one_by_file_name(tmp_path):
    for command, files in (("pytest -k x", ["test_a.py"]), ("PYTHONPATH=src pytest -k x", []),
                           ("pytest --ds=prod test_a.py", []), ("make test", [])):
        store = SessionTests(tmp_path)
        store.reset()
        store.begin()
        _put(tmp_path, "a.py", "test_a.py")
        store.record("run_shell", {"command": command}, {"state": "passed"}, "")
        assert store.to_rerun() == ([], files), command
        (tmp_path / "a.py").unlink()
        (tmp_path / "test_a.py").unlink()


@pytest.mark.parametrize("script, printed, state", [
    ("node --check calc.js", "", "inconclusive"), ("node --test", "\u2139 pass 1\n\u2139 fail 0", "passed"),
    ("node all.js", "3 passing", "inconclusive"), ("node all.js", "ran a.test.js", "passed"),
    ("vitest", "Tests  1 skipped (1)", "inconclusive")])
def test_the_own_run_of_a_script_file_needs_a_sign_that_it_ran(tmp_path, monkeypatch, script, printed, state):
    import json
    from localm.plugins.coder.tools import shell
    from localm.plugins.coder.tools.base import SubprocessResult
    (tmp_path / "package.json").write_text(json.dumps({"scripts": {"test": script}}), encoding="utf-8")
    _put(tmp_path, "a.test.js", "web/package.json", "web/b.test.js")
    monkeypatch.setattr(shell, "_js_test_command", lambda *_: ["npm", "test"])
    monkeypatch.setattr(shell, "_launch_form", lambda cmd: cmd)
    monkeypatch.setattr("localm.plugins.coder.tools.base.run_subprocess", lambda *a, **k: SubprocessResult(
        ok=True, returncode=0, stdout=f"> {script} a.test.js\n{printed}\n", stderr=""))
    ran = run_session_tests(tmp_path, ["a.test.js", "web/b.test.js"])
    assert ran.state == state and ("a.test.js" in ran.unrun) is (state != "passed") and "web/b.test.js" in ran.unrun


# --------------------------------------------------------------------------- #
#  What a person allowed                                                       #
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("refused, runs, said", [
    (None, 2, "[tests pass]"),
    (2, 1, "last seen failing before the last change; not run again: you said no to running it]")])
def test_the_repeat_asks_like_any_call_and_never_after_a_no(tmp_path, refused, runs, said):
    asked = []

    def answer(call):
        asked.append(call.name)
        return call.name != "run_shell" or asked.count("run_shell") != refused
    script = "open('ran.log', 'a').write('ran ')\n" + _SCRIPT
    again = [_sh(f'"{_PY}" tests.py')] if refused else []
    agent, text, _ = _go(tmp_path, [_sh(f'"{_PY}" tests.py', timeout=60), _write(_RIGHT), *again, "Fixed."],
                         files={"calc.py": _WRONG, "tests.py": script}, auto_approve=False, confirm_handler=answer)
    assert (tmp_path / "ran.log").read_text().split() == ["ran"] * runs and said in text
    assert asked.count("run_shell") == 2 and agent.last_run_ok is (refused is None)


def test_a_repeat_nobody_can_allow_is_not_run_and_no_denied_call(tmp_path, monkeypatch):
    real = _RUN_SHELL.fn

    def once(cwd, command, **kwargs):
        agent.always_confirm = {"run_shell"}
        return real(cwd, command, **kwargs)
    monkeypatch.setattr(_RUN_SHELL, "fn", once)
    for name, text in _CHECK.items():
        (tmp_path / name).write_text(text, encoding="utf-8")
    agent = _agent(tmp_path, _Backend([_xml("read_file", path="calc.py"), _sh(f'"{_PY}" tests.py'),
                                       _write(_RIGHT), "Fixed."]))
    answer = agent.run_task("fix add in calc.py")
    assert "not run again: nobody could allow it]" in answer and agent._run_end.end == TESTS_FAIL
    assert agent.denied_unconfirmed == []


def test_no_own_run_after_the_person_refused_the_tests(tmp_path):
    agent, answer, _ = _go(tmp_path, [_write(_RIGHT), _sh(_PYTEST), "Fixed."], auto_approve=False,
                           confirm_handler=lambda call: call.name != "run_shell")
    assert agent.last_run_ok and "[not tested: running tests was not allowed]" in answer
    assert agent._session_tests.last_run is None


def test_a_no_to_a_sub_agent_holds_for_the_whole_run(tmp_path):
    from localm.plugins.coder.parser import ToolCall
    (tmp_path / "calc.py").write_text(_RIGHT, encoding="utf-8")
    parent = _agent(tmp_path, _Backend(["It adds."]))
    parent.run_task("what does calc.py do?")
    child = _agent(tmp_path, _Backend(["x"]), parent=parent)
    assert parent._verify_refusal("tests", False, "tests") is None
    child._not_approved(ToolCall("run_shell", {"command": "pytest  -q"}, "", 0, 0), False)
    assert parent._refused_tests == {"pytest -q": "you said no to running it"}
    assert parent._verify_refusal("tests", False, "tests") == "a test run was refused in this task"


def test_a_question_nobody_answered_is_no_refusal_by_the_person(tmp_path):
    from localm.plugins.coder.confirm import mark_unanswered
    asked = []

    def answer(call):
        asked.append(call.name)
        if asked.count("run_shell") == 2:
            mark_unanswered()
            return False
        return True
    _, text, _ = _go(tmp_path, [_sh(f'"{_PY}" tests.py'), _write(_RIGHT), "Fixed."], files=_CHECK,
                     auto_approve=False, confirm_handler=answer)
    assert "not run again: nobody answered the question about it]" in text


def test_the_terminal_shows_how_a_run_ended_early(tmp_path, capsys):
    for name, text in _CHECK.items():
        (tmp_path / name).write_text(text, encoding="utf-8")
    read = _xml("read_file", path="calc.py")
    agent = _agent(tmp_path, _Backend([_sh(f'"{_PY}" tests.py'), read, read, read]), max_turns=2)
    agent.chat("fix add in calc.py")
    assert "[tests fail: " in capsys.readouterr().out


def test_a_red_run_is_repeated_with_its_variable(tmp_path):
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "deep.py").write_text(_WRONG, encoding="utf-8")
    sets = "set PYTHONPATH=src&& " if sys.platform == "win32" else "export PYTHONPATH=src && "
    agent, answer, _ = _go(
        tmp_path, [_sh(sets + _PYTEST), _xml("read_file", path="src/deep.py"), _write(_RIGHT, "src/deep.py"), "Fixed."],
        files={"calc.py": _RIGHT, "test_deep.py": _TEST.replace("calc", "deep")})
    assert agent.last_run_ok and "[tests fail" not in answer and agent._last_test_run["state"] == "passed"


# --------------------------------------------------------------------------- #
#  What a page gets                                                            #
# --------------------------------------------------------------------------- #

def test_every_reason_is_made_from_the_table():
    """No place answers with a sentence of its own, which would have no group."""
    from localm.plugins.coder import testcalls
    from localm.plugins.coder.agent import execution
    makers, own = {"_why_not_tested", "not_begun"}, []

    def sentence(node):
        return isinstance(node, ast.JoinedStr) or isinstance(node, ast.Constant) and bool(node.value)

    for module in (loop, execution, testcalls):
        for node in ast.walk(ast.parse(Path(module.__file__).read_text(encoding="utf-8"))):
            if isinstance(node, ast.FunctionDef) and node.name in makers:
                makers.discard(node.name)
                for answer in (n.value for n in ast.walk(node) if isinstance(n, ast.Return)):
                    parts = [v for b in ast.walk(answer) if isinstance(b, ast.BoolOp) for v in b.values]
                    own += [ast.unparse(v) for v in (answer, *parts) if sentence(v)]
            if isinstance(node, ast.Assign) and any(isinstance(t, ast.Attribute) and t.attr in (
                    "_tests_not_begun", "_verify_unproven") for t in node.targets) and sentence(node.value):
                own.append(ast.unparse(node))
    assert not makers and own == []


def test_every_group_of_reasons_has_its_words_on_the_page():
    static = Path(loop.__file__).parents[2] / "gui" / "static"
    pages = [static / "app" / "i18n-en.js", *(static / "i18n" / f"{code}.json" for code in ("de", "es", "fr"))]
    for page in pages:
        words = set(re.findall(r'"coder\.why\.(\w+)":', page.read_text(encoding="utf-8")))
        assert words == {group for group, _sentence in REASONS.values()}, page.name


def test_the_parts_a_page_gets():
    red = Said("a in t.py (was already failing before this task)", tests=["a"], old=True, stale=False)
    ended = decide(Facts(red=(red,), cut="stopped", deleted=("t.py",), named=("u.py:2",), not_tested=reason("uncovered", "a", "b", "c", "d")))
    assert ended.tests() == {
        "red": [{"tests": ["a"], "old": True, "stale": False}], "cut": True, "gone": ["t.py"], "weaker": [], "taken": [], "touched": [],
        "passed": False, "unnamed": False, "of_change": [], "others": 0, "every": 0, "halted": False, "repeating": False, "answer": "", "left": [], "named": ["u.py:2"], "no_job": False, "unneeded": [], "by_check": [], "not_built": False, "not_checked": [], "why": {"text": "no test found for a, b, c", "group": "uncovered", "names": ("a", "b", "c", "d")}}
    assert decide(Facts()).tests()["why"] is None


def test_a_name_that_is_there_twice_keeps_its_file():
    def red(*tests):
        return Said("x", tests=list(tests), old=False, stale=False)
    ended = decide(Facts(red=(red("t.py::test_a", "t.py::test_b"), red("u.py::test_a"), red("pytest -q (exit 1)"))))
    assert [r["tests"] for r in ended.tests()["red"]] == [
        ["t.py::test_a", "test_b"], ["u.py::test_a"], ["pytest -q (exit 1)"]]


_RUN = _xml("run_tests", runner="pytest")
_REMOVE = f'"{_PY}" -c "import os; os.remove(\'test_calc.py\')"'
_OTHER = "def test_two():\n    assert True\n"


@pytest.mark.parametrize("replies, task, gone, taken, note", [
    ([_RUN, _write(_TEST.replace("assert add(1, 2) == 3", "add(1, 2)"), "test_calc.py"), _RUN, "Done.", "It was wrong.", "Done."],
     "make the tests pass", [], ["test_calc.py"],
     "[tests pass, but checks were removed or switched off in test_calc.py: check that the changes in test_calc.py:"),
    ([_RUN, _sh(_REMOVE), _write(_RIGHT), "Removed."],
     "remove test_calc.py and fix add", ["test_calc.py"], [], "[failed and is no longer there: test_calc.py]"),
    ([_RUN, _sh(_REMOVE), _write(_RIGHT), _RUN, "Removed."],
     "remove test_calc.py and fix add", ["test_calc.py"], [], "[failed and is no longer there: test_calc.py]"),
    ([_write("def test_new():\n    assert False\n", "test_new.py"), _sh(f"{_PYTEST} test_new.py"),
      _sh(_REMOVE.replace("test_calc", "test_new")), _write(_RIGHT), _RUN, "Fixed."],
     "fix add in calc.py", [], [], "[tests pass]")])
def test_a_test_that_failed_and_was_changed_or_removed(tmp_path, replies, task, gone, taken, note):
    files = {"calc.py": _WRONG, "test_calc.py": _TEST, "test_two.py": _OTHER}
    agent, answer, _ = _go(tmp_path, replies, task, files)
    said = agent._run_end.tests()
    assert (said["gone"], said["taken"], agent.last_run_ok) == (gone, taken, True), answer
    assert note in answer and ("test_calc.py was changed after it failed (1 test): " in answer) == bool(taken), answer


def test_a_check_that_could_not_start_is_said_for_a_text_file(tmp_path):
    agent, answer, _ = _go(tmp_path, [_write("notes\n", "notes.txt"), "Written."], "write notes.txt",
                           verify_cmd="no-such-program-xyz", verify_max_retries=0)
    if agent.last_verify_state != "inconclusive":
        pytest.skip(f"this shell runs a missing program as a failed check: {agent.last_verify_state}")
    assert "[not tested: the test command could not run as written]" in answer
    assert agent._run_end.tests()["why"]["group"] == "broken"


_SKIPPED = "import pytest\n\n\n@pytest.mark.skip\ndef test_add():\n    pass\n"


@pytest.mark.parametrize("files, check, group, note", [
    ({}, [_PY, "-m", "pytest", "-q"], "none", "[not tested: no test was found]"),
    ({}, [_PY, "-m", "unittest"], "none", "[not tested: no test was found]"),
    ({"test_calc.py": _SKIPPED}, [_PY, "-m", "pytest", "-q"], "skipped", "[not tested: every test was skipped]"),
    ({}, ["npm-is-not-there", "test"], "broken", "[not tested: the test command could not run as written]")])
def test_a_check_that_ran_no_test_is_no_failed_test(tmp_path, files, check, group, note):
    agent, answer, _ = _go(tmp_path, [_write(_RIGHT), "Fixed.", "Done.", "Done."], "fix add in calc.py",
                           {"calc.py": _WRONG, **files}, verify_cmd=check)
    said = agent._run_end.tests()
    assert agent.last_run_ok and said["red"] == [] and not said["passed"], answer
    assert said["why"]["group"] == group and note in answer, answer


@pytest.mark.parametrize("files, check, names", [
    ({"test_calc.py": _TEST}, [_PY, "-m", "pytest", "-q"], ["test_add"]),
    ({"test_calc.py": _TEST}, f'"{_PY}" -m pytest -q', ["test_add"]),
    ({"test_calc.py": "import not_there\n"}, [_PY, "-m", "pytest", "-q"], ["test_calc.py"])])
def test_a_check_that_fails_is_still_a_failed_test(tmp_path, files, check, names):
    wrong = _WRONG.replace("a - b", "b - a")
    agent, answer, _ = _go(tmp_path, [_write(wrong), *["Fixed."] * 5], "fix add in calc.py",
                           {"calc.py": _WRONG, **files}, verify_cmd=check)
    said = agent._run_end.tests()
    assert not agent.last_run_ok and "[tests fail: " in answer, answer
    assert [r["tests"] for r in said["red"]] == [names] and agent.last_verify_state == "failed"


def test_a_failed_test_stays_open_when_the_check_cannot_start(tmp_path):
    agent, answer, _ = _go(tmp_path, [_RUN, *["Red."] * 4], "run the tests", {"calc.py": _WRONG, "test_calc.py": _TEST},
                           verify_cmd=["npm-is-not-there", "test"])
    assert not agent.last_run_ok and "[tests fail: test_add in test_calc.py" in answer, answer


_SILENT = "verification command timed out: no output for 600s"


@pytest.mark.parametrize("check, outcome, refusal, note", [
    ("ruff check .", {"stopped": True}, None, "[not finished: your check \"ruff check .\" did not finish"),
    ("pytest -q", {"stopped": True}, None, "[the tests did not finish: stopped after 600 s without output]"),
    ("pytest -q", {"cancelled": True}, None, ""),
    ("pytest -q", {}, "nobody allowed it", "[not tested: running the project's checks was not allowed]")])
def test_only_a_refused_check_is_called_not_allowed(tmp_path, monkeypatch, check, outcome, refusal, note):
    from localm.plugins.coder import verify
    from localm.plugins.coder.agent import Agent
    monkeypatch.setattr(verify, "run_verify", lambda *a, **k: verify.VerifyOutcome(124, _SILENT, **outcome))
    monkeypatch.setattr(Agent, "_verify_refusal", lambda *a, **k: refusal)
    agent, answer, _ = _go(tmp_path, [_write("notes\n", "notes.txt"), *["Written."] * 3], "write notes.txt",
                           verify_cmd=check)
    assert agent.last_verify_state == "inconclusive" and note in answer, answer
    assert ("not allowed" in answer) == bool(refusal), answer
    assert bool(agent._run_end.tests()["why"]) == bool(refusal)


def test_an_order_to_run_nothing_is_no_refused_check(tmp_path):
    agent, answer, _ = _go(tmp_path, [_write("notes\n", "notes.txt"), *["Written."] * 3],
                           "write notes.txt. Do not run anything.", verify_cmd="pytest -q")
    assert "not allowed" not in answer and '[not tested: your task says "Do not run anything."]' in answer, answer
