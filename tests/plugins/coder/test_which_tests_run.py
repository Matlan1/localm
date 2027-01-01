# SPDX-License-Identifier: AGPL-3.0-or-later
"""Which tests run after a change: those of the changed files in a project with many test files, all, or none, as the
person chose. Whole sessions over real pytest runs, only the replies of the model are scripted."""

import json
import shutil
import sys
from collections import Counter
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from localm import config
from localm.plugins.coder import change_tests, project_checks, testrunners, verify, which_tests
from localm.plugins.coder.agent import Agent
from localm.plugins.coder.agent.execution import no_test_ran
from localm.plugins.coder.cli import repl
from localm.plugins.coder.session_tests import SessionTests
from localm.plugins.coder.tools import ToolResult
from localm.plugins.coder.verify import detect_verify_command
from localm.plugins.coder.which_tests import AT_END, FEW_TEST_FILES, WORKING

MANY = FEW_TEST_FILES + 1


@pytest.fixture(autouse=True)
def _env(monkeypatch, tmp_path):
    monkeypatch.setenv("LOCALM_HOME", str(tmp_path / "home"))
    monkeypatch.setattr("localm.plugins.coder.hook_trust.project_trusted", lambda cwd: True)
    monkeypatch.setenv("PYTHONDONTWRITEBYTECODE", "1")


def _project(tmp_path, count=MANY):
    root = tmp_path / "p"
    (root / "tests").mkdir(parents=True)
    (root / "pytest.ini").write_text("[pytest]\npythonpath = .\n", encoding="utf-8")
    for n in range(count):
        (root / f"mod{n}.py").write_text(f"def value():\n    return {n}\n", encoding="utf-8")
        (root / f"tests/test_mod{n}.py").write_text(
            f"import mod{n}\nfrom pathlib import Path\n\n\ndef test_value():\n"
            f"    with open(Path(__file__).parent.parent / 'ran.txt', 'a') as f:\n        f.write('mod{n}\\n')\n"
            f"    assert mod{n}.value() == {n}\n", encoding="utf-8")
    return root


def _ran(root):
    kept = root / "ran.txt"
    return Counter(kept.read_text().split()) if kept.exists() else Counter()


def _call(name, **args):
    return "<tool_call>\n" + json.dumps({"name": name, "args": args}) + "\n</tool_call>\n"


def _change(rel="mod3.py", old="    return 3", new="    x = 3\n    return x"):
    return _call("read_file", path=rel) + _call("edit_file", path=rel, old=old, new=new)


def _agent(root, page=True, **kwargs):
    backend = MagicMock()
    backend.model_id, backend.native_tools = "test-model", False
    check = {"verify_cmd": detect_verify_command(root)} if page else {}
    return Agent(backend=backend, cwd=root, auto_approve=True, **{"self_verify": False, **check, **kwargs})


def _run(agent, *calls):
    replies, read = iter([*calls, "Done."]), []

    def reply(*_a, **_k):
        read.append(str(agent._messages[-1]["content"]))
        return next(replies, "Done.")
    with patch.object(agent, "_call_llm", side_effect=reply):
        return agent.run_task("make mod3 longer"), "\n".join(read)


ONE, ALL_OF_THEM = Counter({"mod3": 1}), Counter({f"mod{n}": 1 for n in range(MANY)})
PASS_ONE = f"[tests of the changed files pass: tests/test_mod3.py; {MANY - 1} other test files did not run]"


@pytest.mark.parametrize("args", [{}, {"path": "."}, {"path": "tests/"}, {"extra_args": "-x"}, {"runner": "pytest"}])
def test_after_a_change_the_tests_of_the_changed_files_run(tmp_path, args):
    root = _project(tmp_path)
    answer, read = _run(_agent(root, page=False), _change(), _call("run_tests", **args))
    assert _ran(root) == ONE
    assert f'Ran the tests of the changed files: tests/test_mod3.py (1 of {MANY} test files). tests="all" runs every test.' in read
    assert PASS_ONE in answer


@pytest.mark.parametrize("args, ran", [
    ({"tests": "all"}, ALL_OF_THEM), ({"tests": ["ALL "]}, ALL_OF_THEM), ({"path": "tests/", "tests": "all"}, ALL_OF_THEM),
    ({"path": "tests/test_mod7.py"}, Counter({"mod7": 1, "mod3": 1})), ({"extra_args": "tests/test_mod7.py"}, Counter({"mod7": 1, "mod3": 1})),
    ({"extra_args": "-k mod8"}, Counter({"mod8": 1, "mod3": 1}))])
def test_a_call_that_says_which_tests_gets_these(tmp_path, args, ran):
    root = _project(tmp_path)
    answer, _ = _run(_agent(root, page=False), _change(), _call("run_tests", **args))
    assert _ran(root) == ran
    assert ("[tests pass]" in answer) is (ran == ALL_OF_THEM)


def test_with_few_test_files_and_before_a_change_all_run(tmp_path):
    root = _project(tmp_path, FEW_TEST_FILES)
    answer, _ = _run(_agent(root), _change(), _call("run_tests"))
    assert set(_ran(root)) == {f"mod{n}" for n in range(FEW_TEST_FILES)}
    assert "[tests pass]" in answer
    many = _project(tmp_path / "b")
    _run(_agent(many, page=False), _call("run_tests"))
    assert _ran(many) == ALL_OF_THEM


def test_the_setting_all_tests_while_the_coder_works(tmp_path):
    root = _project(tmp_path)
    which_tests.choose(root, WORKING, "all")
    _run(_agent(root, page=False), _change(), _call("run_tests"))
    assert _ran(root) == ALL_OF_THEM


def test_a_red_test_of_the_change_goes_back_to_the_model(tmp_path):
    root = _project(tmp_path)
    answer, read = _run(_agent(root), _change(new="    return 4"), _call("run_tests"),
                        _call("edit_file", path="mod3.py", old="    return 4", new="    return 3"))
    assert "<status>failed" in read and "assert 4 == 3" in read
    assert _ran(root) == Counter({"mod3": 2})
    assert PASS_ONE in answer


def test_a_change_without_a_test_starts_nothing_and_says_so(tmp_path):
    root = _project(tmp_path)
    (root / "lonely.py").write_text("X = 1\n", encoding="utf-8")
    answer, read = _run(_agent(root), _change("lonely.py", "X = 1", "X = 2"), _call("run_tests"))
    assert not _ran(root)
    assert "No test file belongs to the changed files (lonely.py). Nothing ran." in read
    assert "[not tested: no test found for lonely.py]" in answer


@pytest.mark.parametrize("name, before, after, every", [
    ("conftest.py", "", "X = 1\n", True), ("pytest.ini", "[pytest]\npythonpath = .\n", "[pytest]\npythonpath = . tests\n", True),
    ("pyproject.toml", "[project]\nname = 'a'\n", "[project]\nname = 'b'\n", False),
    ("pyproject.toml", "[tool.pytest.ini_options]\naddopts = ''\n", "[tool.pytest.ini_options]\naddopts = '-q'\n", True),
    ("package.json", '{"scripts": {"test": "jest"}}', '{"scripts": {"test": "jest"}, "version": "2"}', False),
    ("package.json", '{"scripts": {"test": "jest"}}', '{"scripts": {"test": "vitest"}}', True)])
def test_a_file_that_every_test_may_depend_on(tmp_path, name, before, after, every):
    root = _project(tmp_path)
    (root / name).write_text(before, encoding="utf-8")
    tests = SessionTests(root)
    tests.begin()
    for rel in (name, "mod3.py"):
        tests.keep(rel)
    (root / name).write_text(after, encoding="utf-8")
    (root / "mod3.py").write_text("def value():\n    return 1 + 2\n", encoding="utf-8")
    tests.look()
    assert (change_tests.of_the_change(tests) is None) is every


@pytest.mark.parametrize("choice, page, ran, said", [
    (None, True, ONE, PASS_ONE), (None, False, ONE, PASS_ONE), ("all", True, ALL_OF_THEM, "[tests pass]"),
    ("all", False, ALL_OF_THEM, "[tests pass]"), ("none", True, Counter(), "[no tests ran]"),
    ("none", False, Counter(), "[no tests ran]")])
def test_the_choice_for_the_end_of_a_task(tmp_path, choice, page, ran, said):
    root = _project(tmp_path)
    which_tests.choose(root, AT_END, choice)
    answer, _ = _run(_agent(root, page), _change())
    assert _ran(root) == ran
    assert said in answer


@pytest.mark.parametrize("choice, rounds", [("none", 2), (None, 2)])
@pytest.mark.parametrize("count", [3 + 1, MANY])
def test_the_model_is_not_reminded_to_test(tmp_path, choice, rounds, count):
    root = _project(tmp_path, count)
    which_tests.choose(root, AT_END, choice)
    agent = _agent(root, self_verify=True)
    asked = []
    with patch.object(agent, "_call_llm", side_effect=lambda *_a, **_k: asked.append(1) or (_change() if len(asked) == 1 else "Done.")):
        answer = agent.run_task("make mod3 longer")
    assert len(asked) == rounds
    assert not any("[self-verification]" in str(m.get("content")) for m in agent._messages)
    assert ("[no tests ran]" in answer) is (choice == "none")


@pytest.mark.parametrize("calls, asked", [((_call("run_tests", tests="tests/test_mod3.py"),), False), ((_call("run_tests"),), False), ((), False),
                                          ((_call("run_tests", tests="tests/test_mod4.py"),), False)])
def test_a_change_whose_tests_passed_is_not_to_be_verified_again(tmp_path, calls, asked):
    root = _project(tmp_path)
    _answer, read = _run(_agent(root, self_verify=True), _change(), *calls)
    assert ("[self-verification]" in read) is asked and _ran(root)["mod3"] == 1


def test_a_change_after_the_run_is_tested_again(tmp_path):
    root = _project(tmp_path)
    answer, _ = _run(_agent(root, self_verify=True), _change(), _call("run_tests", tests="tests/test_mod3.py"), _change("mod3.py", "    x = 3", "    x = 2 + 1"))
    assert _ran(root)["mod3"] == 2 and PASS_ONE in answer


def test_a_test_of_the_change_the_model_left_out_runs_too(tmp_path):
    root = _project(tmp_path)
    more = (root / "tests/test_mod3.py").read_text(encoding="utf-8").replace("mod3\\n", "more\\n")
    (root / "tests/test_mod3_more.py").write_text(more, encoding="utf-8")
    answer, read = _run(_agent(root, self_verify=True), _change(), _call("run_tests", tests="tests/test_mod3.py"))
    assert _ran(root) == Counter({"mod3": 1, "more": 1}) and "[self-verification]" not in read
    assert "[tests of the changed files pass: tests/test_mod3.py, tests/test_mod3_more.py; " in answer


def test_a_change_without_a_test_is_still_to_be_verified(tmp_path):
    root = _project(tmp_path)
    (root / "lonely.py").write_text("def value():\n    return 3\n", encoding="utf-8")
    _answer, read = _run(_agent(root, self_verify=True), _change("lonely.py"))
    assert "[self-verification]" in read


def test_none_holds_in_a_small_project_and_a_run_of_the_coder_counts(tmp_path):
    root = _project(tmp_path, 3)
    config.update_config(lambda c: c.update(coder_tests_at_end="none"))
    answer, _ = _run(_agent(root), _change("mod2.py", "    return 2", "    return 1 + 1"))
    assert not _ran(root) and "[no tests ran]" in answer
    answer, _ = _run(_agent(root), _change("mod2.py", "    return 1 + 1", "    return 2 + 0"), _call("run_tests"))
    assert _ran(root) == Counter({"mod0": 1, "mod1": 1, "mod2": 1}) and "[tests pass]" in answer


@pytest.mark.parametrize("choice", [None, "none"])
def test_a_command_the_person_typed_always_runs(tmp_path, choice):
    root = _project(tmp_path)
    which_tests.choose(root, AT_END, choice)
    agent = _agent(root, verify_cmd="python -c pass")
    agent.typed_verify = "python -c pass"
    _run(agent, _change())
    assert agent._last_verify_state == "passed"
    assert project_checks.tests_said(agent) == ""


def test_all_tests_run_once_on_a_click(tmp_path):
    root = _project(tmp_path)
    agent = _agent(root)
    _run(agent, _change())
    assert agent.may_run_all_tests()
    answer = agent.run_all_tests_now()
    assert _ran(root) == ONE + ALL_OF_THEM
    assert f"[all tests pass ({MANY} test files)]" in answer and not agent.may_run_all_tests()
    assert agent.tests_at_end().value == "changed"


@pytest.mark.parametrize("choice, rel, offered", [("none", "mod3.py", True), (None, "lonely.py", True), ("all", "mod3.py", False)])
def test_all_tests_are_offered_where_none_ran(tmp_path, choice, rel, offered):
    root = _project(tmp_path)
    (root / "lonely.py").write_text("def value():\n    return 3\n", encoding="utf-8")
    which_tests.choose(root, AT_END, choice)
    agent = _agent(root)
    _run(agent, _change(rel))
    assert agent.may_run_all_tests() is offered


def _with_javascript(root, folder="web", ok=True):
    (root / folder / "test").mkdir(parents=True)
    (root / folder / "package.json").write_text('{"scripts": {"test": "node --test"}}', encoding="utf-8")
    (root / folder / "test/sum.test.js").write_text(
        'const { test } = require("node:test");\nconst fs = require("node:fs");\n'
        f'test("sum", () => {{ fs.appendFileSync("../ran.txt", "js\\n"); if (!{str(ok).lower()}) throw new Error("no"); }});\n', encoding="utf-8")
    return root


@pytest.mark.skipif(not shutil.which("npm"), reason="needs npm")
@pytest.mark.parametrize("ok", [True, False])
def test_all_tests_are_those_of_every_language(tmp_path, ok):
    root = _with_javascript(_project(tmp_path), ok=ok)
    agent = _agent(root)
    answer, _ = _run(agent, _change())
    assert f"{MANY} other test files did not run]" in answer
    answer = agent.run_all_tests_now()
    assert _ran(root) == ONE + ALL_OF_THEM + Counter({"js": 1})
    assert ("tests fail" in answer) is not ok
    assert (f"[all tests pass ({MANY + 1} test files)]" in answer or "[tests pass]" in answer) is ok


def test_all_tests_run_after_a_red_one_too(tmp_path):
    root = _with_javascript(_project(tmp_path))
    agent = _agent(root)
    _run(agent, _change())
    (root / "mod7.py").write_text("def value():\n    return 0\n", encoding="utf-8")
    answer = agent.run_all_tests_now()
    assert _ran(root) == ONE + ALL_OF_THEM + Counter({"js": 1}) and "test_value in tests/test_mod7.py" in answer


def test_all_tests_start_a_hanging_one_once(tmp_path, monkeypatch):
    root = _with_javascript(_project(tmp_path))
    agent = _agent(root)
    _run(agent, _change())
    (root / "tests/test_mod7.py").write_text(
        "import time\nfrom pathlib import Path\n\n\ndef test_value():\n"
        "    with (Path(__file__).parent.parent / 'ran.txt').open('a') as kept:\n        kept.write('hangs\\n')\n    time.sleep(60)\n", encoding="utf-8")
    monkeypatch.setattr(verify, "CHECK_IDLE_TIMEOUT_S", 10)
    monkeypatch.setattr(testrunners, "TEST_IDLE_TIMEOUT_S", 10)
    answer = agent.run_all_tests_now()
    assert _ran(root)["hangs"] == 1 and _ran(root)["js"] == 1
    assert "the tests did not finish" in answer


@pytest.mark.parametrize("result, why", [
    (ToolResult(ok=True, output="<runner>ctest</runner>\nConfigured (cmake -S . -B build)", tests_state="none",
                shown="No test ran: ctest found no tests.\n\nprinted"), "ctest found no tests."),
    (ToolResult(ok=False, output="<folder>svc/</folder>\ngo is not installed: it is not on PATH. Install it."), "go is not installed: it is not on PATH."),
    (ToolResult(ok=False, output="<runner>jest</runner>\n<status>failed (exit 1)</status>\n<output>\nNo tests found\n</output>"), "no test was found"),
])
def test_why_no_test_ran_is_one_plain_sentence(result, why):
    assert no_test_ran(result) == why


def test_a_language_whose_tests_cannot_start_is_named(tmp_path):
    root = _with_javascript(_project(tmp_path))
    (root / "web/package.json").write_text('{"name": "web"}', encoding="utf-8")
    agent, told = _agent(root), []
    _run(agent, _change())
    agent.on_event = told.append
    answer = agent.run_all_tests_now()
    said = [(event["name"], event["why"]) for event in told if event.get("code") == "tests_not_run"]
    assert said == [("npm (web/)", "package.json has no test script yet.")]
    assert "all tests pass" not in answer


def test_a_missing_tool_is_named_and_the_other_parts_run(tmp_path):
    root = _with_javascript(_project(tmp_path))
    for folder in ("a", "b"):
        (root / folder / "tests").mkdir(parents=True)
        (root / folder / "Makefile").write_text("test:\n\ttrue\n", encoding="utf-8")
        (root / folder / "tests/test_calc.c").write_text("int main(void) { return 0; }\n", encoding="utf-8")
    agent, told = _agent(root), []
    _run(agent, _change())
    agent.on_event = told.append
    with patch("localm.plugins.coder.testrunners._which", return_value=None):
        agent.run_all_tests_now()
    said = {event["name"]: event["why"] for event in told if event.get("code") == "tests_not_run"}
    assert set(said) == {"a/", "b/"} and all("make" in why for why in said.values())
    assert _ran(root)["js"] == 1


def test_run_nothing_said_at_the_last_moment_starts_no_test(tmp_path):
    root = _with_javascript(_project(tmp_path))
    agent = _agent(root)
    _run(agent, _change())
    agent.on_event = lambda event: event.get("code") == "tests_with" and agent.set_run_nothing(True)
    agent.run_all_tests_now()
    assert _ran(root) == ONE + ALL_OF_THEM


def test_no_number_stands_there_when_the_settings_leave_a_test_out(tmp_path):
    root = _project(tmp_path)
    (root / "pytest.ini").write_text("[pytest]\npythonpath = .\ntestpaths = tests\n", encoding="utf-8")
    (root / "examples").mkdir()
    (root / "examples/test_extra.py").write_text("def test_extra():\n    assert False\n", encoding="utf-8")
    agent = _agent(root)
    _run(agent, _change())
    assert "[tests pass]" in agent.run_all_tests_now()


def test_a_check_of_the_persons_own_does_not_make_it_all_tests(tmp_path):
    root = _project(tmp_path)
    agent = _agent(root, verify_cmd="python -c pass")
    agent.typed_verify = "python -c pass"
    answer, _ = _run(agent, _change(), _call("run_tests"))
    assert "[tests of the changed files pass: tests/test_mod3.py]" in answer
    assert agent.may_run_all_tests()


def test_none_does_not_say_that_no_test_ran_when_one_did(tmp_path):
    root = _project(tmp_path)
    which_tests.choose(root, AT_END, "none")
    answer, _ = _run(_agent(root), _change(), _call("run_tests"), _change("mod3.py", "    x = 3", "    x = 1 + 2"))
    assert _ran(root) == ONE
    assert "[not tested: mod3.py changed after the last test run began]" in answer


def test_the_choices_hold_after_the_session_moved_to_another_folder(tmp_path):
    first, second = _project(tmp_path), _project(tmp_path / "b")
    agent = _agent(first)
    _run(agent, _change())
    agent.set_cwd(second)
    answer, _ = _run(agent, _change())
    assert _ran(second) == ONE and PASS_ONE in answer
    which_tests.choose(second, AT_END, "none")
    answer, _ = _run(agent, _change("mod4.py", "    return 4", "    return 3 + 1"))
    assert _ran(second) == ONE and "[no tests ran]" in answer


def test_the_button_stays_after_a_stop(tmp_path):
    root = _project(tmp_path)
    agent = _agent(root)
    _run(agent, _change())
    with patch.object(agent, "_run_verify_gate", side_effect=lambda *_a: agent.request_stop() or None):
        agent.run_all_tests_now()
    assert agent._run_end.end == "stopped" and agent.may_run_all_tests()
    assert "[stopped before all tests had run]" in agent._run_end.notes() and agent._run_end.tests()["halted"]
    answer = agent.run_all_tests_now()
    assert f"[all tests pass ({MANY} test files)]" in answer


def test_a_stopped_click_offers_nothing_after_a_later_task(tmp_path):
    root = _project(tmp_path)
    agent = _agent(root)
    _run(agent, _change())
    with patch.object(agent, "_run_verify_gate", side_effect=lambda *_a: agent.request_stop() or None):
        agent.run_all_tests_now()
    with patch.object(agent, "_call_llm", side_effect=lambda *_a, **_k: agent.request_stop() or ""):
        agent.run_task("what is this")
    assert agent._run_end.end == "stopped" and not agent.may_run_all_tests()


def test_a_stop_at_the_question_about_the_next_language_is_a_stop(tmp_path):
    root = _with_javascript(_project(tmp_path))
    agent = _agent(root)
    _run(agent, _change())
    asked = agent._verify_refusal

    def refusal(label, interactive, check="verify"):
        return (agent.request_stop() or "you said no") if label.startswith("tests: npm") else asked(label, interactive, check)
    with patch.object(agent, "_verify_refusal", side_effect=refusal):
        agent.run_all_tests_now()
    assert agent._run_end.end == "stopped" and "[stopped before all tests had run]" in agent._run_end.notes()
    assert "js" not in _ran(root) and agent.may_run_all_tests()


def test_a_whole_run_the_model_typed_counts_as_all(tmp_path):
    root = _project(tmp_path)
    answer, _ = _run(_agent(root), _change(), _call("run_shell", command=f'"{Path(sys.executable).as_posix()}" -m pytest -q tests/'))
    assert _ran(root) == ALL_OF_THEM and "[tests pass]" in answer


def test_a_sub_agent_in_a_copy_keeps_to_the_choice_of_the_project(tmp_path):
    root = _project(tmp_path)
    which_tests.choose(root, AT_END, "none")
    child = _agent(_project(tmp_path / "copy"))
    child.parent = _agent(root)
    assert child.tests_at_end() == ("none", True)


def test_a_red_whole_run_from_before_the_change_is_repeated_whole(tmp_path):
    root = _project(tmp_path)
    (root / "mod9.py").write_text("def value():\n    return 0\n", encoding="utf-8")
    answer, _ = _run(_agent(root, page=False), _call("run_tests"), _change("mod9.py", "    return 0", "    return 9"))
    assert _ran(root) == ALL_OF_THEM + ALL_OF_THEM
    assert "tests fail" not in answer


def test_a_project_has_its_own_choice_and_loses_it_again(tmp_path):
    root = _project(tmp_path, 1)
    assert which_tests.choice(root, AT_END) == ("changed", False)
    config.update_config(lambda c: c.update(coder_tests_at_end="all"))
    assert which_tests.choice(root, AT_END) == ("all", False)
    which_tests.choose(root, AT_END, "none")
    which_tests.choose(root, WORKING, "all")
    assert which_tests.choice(root, AT_END) == ("none", True) and which_tests.choice(tmp_path, AT_END) == ("all", False)
    which_tests.choose(root, AT_END, None)
    assert which_tests.choice(root, AT_END) == ("all", False) and which_tests.choice(root, WORKING) == ("all", True)
    with pytest.raises(ValueError):
        which_tests.choose(root, WORKING, "none")


def test_a_damaged_file_of_choices_is_not_written_over(tmp_path):
    kept = tmp_path / "home" / "coder-test-choices.json"
    kept.parent.mkdir(exist_ok=True)
    kept.write_text("{damaged", encoding="utf-8")
    assert which_tests.choice(tmp_path, AT_END) == ("changed", False)
    with pytest.raises(OSError):
        which_tests.choose(tmp_path, AT_END, "all")
    assert kept.read_text(encoding="utf-8") == "{damaged"


def test_the_terminal_says_and_keeps_the_choice(tmp_path):
    root = _project(tmp_path)
    assert repl._choose_tests(root, "end", "none") == "Tests at the end of a task: none (set for this project)."
    assert project_checks.tests_said(_agent(root)) == "Tests at the end of a task: none (set for this project)."
    assert repl._choose_tests(root, "end", "default") == "Tests at the end of a task: those of the changed files (from the settings)."
    assert repl._choose_tests(root, "tests", "none").startswith("Not changed: ")
