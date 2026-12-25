# SPDX-License-Identifier: AGPL-3.0-or-later
"""The end of a run reports what the session recorded about its test runs, flags
a success claim over a failed last run, and names the files the run created."""

import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from localm.plugins.coder.agent.execution import read_test_run
from localm.plugins.coder.testcalls import is_test_command
from localm.plugins.coder.tools import ToolResult
from localm.plugins.coder.tools.shell import tool_run_tests

_PY = Path(sys.executable).as_posix()


def _make_agent(tmp_path: Path, **kwargs):
    from localm.plugins.coder.agent import Agent
    backend = MagicMock()
    backend.model_id = "test-model"
    backend.native_tools = False
    with patch("localm.plugins.coder.agent.ProjectMap") as MockPM, \
         patch("localm.plugins.coder.agent.make_audit_log"), \
         patch("localm.plugins.coder.agent.load_memory", return_value=""):
        MockPM.build.return_value.file_count.return_value = 0
        return Agent(backend=backend, cwd=tmp_path, **kwargs)


def _call(name: str, **args) -> str:
    import json
    return ("<tool_call>\n" + json.dumps({"name": name, "args": args})
            + "\n</tool_call>\n")


def _run(agent, task: str, replies: list[str]) -> str:
    it = iter(replies)
    with patch.object(agent, "_call_llm", side_effect=lambda *a, **k: next(it)):
        return agent.run_task(task)


def _suite(tmp_path: Path, passing: bool) -> None:
    (tmp_path / "tests.py").write_text(
        "import unittest\n"
        "class T(unittest.TestCase):\n"
        "    def test_a(self):\n"
        f"        self.assertEqual(1, {1 if passing else 2})\n"
        "if __name__ == '__main__':\n"
        "    unittest.main()\n", encoding="utf-8")


def _tests_cmd() -> str:
    return f'"{_PY}" tests.py'


def test_a_failed_test_run_ends_the_run_as_tests_fail(tmp_path):
    _suite(tmp_path, passing=False)
    agent = _make_agent(tmp_path, auto_approve=True, self_verify=False)
    result = _run(agent, "run the tests", [
        _call("run_shell", command=_tests_cmd()),
        "All tests pass. The task is fully accomplished.",
    ])
    assert "last test run: FAILED (exit 1)" in result
    assert "\n\n[tests fail: test_a]" in result
    assert agent._last_run_ok is False


def test_a_passing_last_test_run_is_recorded_and_not_flagged(tmp_path):
    _suite(tmp_path, passing=True)
    agent = _make_agent(tmp_path, auto_approve=True, self_verify=False)
    result = _run(agent, "run the tests", [
        _call("run_shell", command=_tests_cmd()),
        "All tests pass.",
    ])
    assert "last test run: passed" in result
    assert "[not finished" not in result
    assert agent._last_run_ok is True


def test_the_words_of_the_answer_change_nothing_about_a_failed_run(tmp_path):
    _suite(tmp_path, passing=False)
    agent = _make_agent(tmp_path, auto_approve=True, self_verify=False)
    result = _run(agent, "run the tests", [
        _call("run_shell", command=_tests_cmd()),
        "Der Test schlaegt weiterhin fehl.",
    ])
    assert "last test run: FAILED (exit 1)" in result
    assert "\n\n[tests fail: test_a]" in result and agent._last_run_ok is False


def test_a_later_passing_run_replaces_an_earlier_failed_one(tmp_path):
    _suite(tmp_path, passing=False)
    agent = _make_agent(tmp_path, auto_approve=True, self_verify=False)
    first = _call("run_shell", command=_tests_cmd())
    fix = _call("write_file", path="tests.py", content=(
        "import unittest\nclass T(unittest.TestCase):\n    def test_a(self):\n"
        "        self.assertEqual(1, 1)\nif __name__ == '__main__':\n    unittest.main()\n"))
    result = _run(agent, "fix it", [first, fix, first, "Fixed, the test passes."])
    assert "last test run: passed" in result and "[tests pass, with changes in tests.py:4 after a failed test run: " in result
    assert "FAILED" not in result
    assert agent._last_run_ok is True


def test_a_run_without_a_test_run_has_no_test_line(tmp_path):
    agent = _make_agent(tmp_path, auto_approve=True, self_verify=False)
    result = _run(agent, "write a file", [
        _call("write_file", path="a.txt", content="x\n"), "Done."])
    assert "last test run" not in result
    assert "[not finished" not in result


def test_the_record_names_the_files_the_run_created(tmp_path):
    (tmp_path / "old.py").write_text("x = 1\n", encoding="utf-8")
    agent = _make_agent(tmp_path, auto_approve=True, self_verify=False)
    result = _run(agent, "edit and add", [
        _call("read_file", path="old.py"),
        _call("write_file", path="old.py", content="x = 2\n"),
        _call("write_file", path="debug_db.py", content="print(1)\n"),
        "Done."])
    assert "2 file(s) changed: debug_db.py, old.py" in result
    assert "1 file(s) created: debug_db.py" in result
    assert "created: debug_db.py, old.py" not in result


def test_the_test_run_state_does_not_leak_into_the_next_run(tmp_path):
    _suite(tmp_path, passing=False)
    agent = _make_agent(tmp_path, auto_approve=True, self_verify=False)
    _run(agent, "run the tests", [_call("run_shell", command=_tests_cmd()), "It fails."])
    result = _run(agent, "say hello", ["Hello, done."])
    assert "last test run" not in result
    assert "[not finished" not in result


@pytest.mark.parametrize("task, nudged", [
    ("add a file. Do not run anything else.", False),
    ("add a file without running anything", True),
    ("add a file", True),
])
def test_the_self_verification_nudge_yields_to_a_no_run_instruction(tmp_path, task, nudged):
    agent = _make_agent(tmp_path, auto_approve=True)
    calls = []
    replies = iter([_call("write_file", path="a.py", content="x = 1\n"),
                    "Done.", "Done after checking."])

    def fake(*a, **k):
        calls.append(1)
        return next(replies)

    with patch.object(agent, "_call_llm", side_effect=fake):
        agent.run_task(task)
    assert (len(calls) == 3) is nudged


def test_run_tests_results_are_read_from_the_real_tool(tmp_path):
    _suite(tmp_path, passing=False)
    failed = tool_run_tests(tmp_path, runner="unittest")
    assert read_test_run("run_tests", "", failed) == {"state": "failed", "detail": "exit 1"}
    other = tmp_path / "second"
    other.mkdir()
    _suite(other, passing=True)
    passed = tool_run_tests(other, runner="unittest")
    assert read_test_run("run_tests", "", passed) == {"state": "passed", "detail": ""}


def test_a_killed_or_timed_out_run_did_not_finish_and_an_unreadable_one_is_ignored():
    timed_out = ToolResult.error("Test run timed out: no output for 300s")
    assert read_test_run("run_tests", "", timed_out) == {
        "state": "did not finish", "detail": "timed out"}
    killed = ToolResult.error("Command killed: the run was stopped or cancelled")
    assert read_test_run("run_shell", "pytest -q", killed)["state"] == "did not finish"
    assert read_test_run("run_tests", "", ToolResult.error("Bad arguments")) is None
    assert read_test_run("run_shell", "ls", ToolResult.error("x")) is None
    assert read_test_run("run_shell", "pytest -q", ToolResult.success("junk")) is None


@pytest.mark.parametrize("command, expected", [
    ("pytest -q", True),
    ("cd app && python -m pytest tests/", True),
    ("python tests.py", True),
    (f'"{_PY}" tests.py', True),
    ("npm test", True),
    ("cargo test --all", True),
    ("python app.py", False),
    ("echo pytest", False),
    ("pytest | tail", False),
    ("pytest; echo done", False),
    ("pytest && echo ok", False),
    ("git status", False),
])
def test_test_command_detection(command, expected):
    assert is_test_command(command) is expected


def test_what_the_answer_says_it_changed_is_no_reason_to_fail_a_run(tmp_path):
    agent = _make_agent(tmp_path, auto_approve=True, self_verify=False)
    result = _run(agent, "what did you do?", [
        "I created app.py and updated test_app.py with the requested functions."])
    assert "[not finished" not in result and agent._last_run_ok is True
    assert "no files changed" in result


def test_a_claim_about_the_file_the_run_changed_is_not_flagged(tmp_path):
    agent = _make_agent(tmp_path, auto_approve=True, self_verify=False)
    result = _run(agent, "write a.py", [
        _call("write_file", path="a.py", content="x = 1\n"),
        "I created a.py with the constant."])
    assert "[not finished" not in result
    assert agent._last_run_ok is True


def test_a_run_whose_command_may_have_written_files_is_not_checked(tmp_path):
    agent = _make_agent(tmp_path, auto_approve=True, self_verify=False)
    result = _run(agent, "make a file", [
        _call("run_shell", command="echo hi > made.txt"),
        "I created made.txt."])
    assert "[not finished" not in result


def test_loop_module_defines_no_name_twice():
    import ast
    import localm.plugins.coder.agent.loop as loop_module
    tree = ast.parse(Path(loop_module.__file__).read_text(encoding="utf-8"))
    seen: dict[str, int] = {}
    for node in tree.body:
        targets = (node.targets if isinstance(node, ast.Assign)
                   else [node.target] if isinstance(node, ast.AnnAssign) else [])
        for target in targets:
            if isinstance(target, ast.Name):
                assert target.id not in seen, (
                    f"{target.id} is assigned at line {seen[target.id]} and {node.lineno}")
                seen[target.id] = node.lineno
