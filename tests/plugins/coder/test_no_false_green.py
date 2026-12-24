# SPDX-License-Identifier: AGPL-3.0-or-later
"""When the coder must not say that tests pass: a command that is no test run, a red
run of a program it does not know, and a failure in another place of the project."""

from __future__ import annotations

import pytest

from localm.plugins.coder.failure_report import failing_ids
from localm.plugins.coder.parser import ToolCall
from localm.plugins.coder.testcalls import RED, may_run_tests, only_tests, runner_call, speaks_of_tests, unknown_run
from localm.plugins.coder.tools.base import ToolResult
from tests.plugins.coder.test_what_a_test_run_proves import _Project

_GREEN, _RED = "Tests:       3 passed, 3 total\n", "Tests:       1 failed, 2 passed, 3 total\n"
_PYTEST_RED = "FAILED test_a.py::test_x - assert 1\n==== 1 failed, 4 passed in 0.1s ====\n"
_RSPEC_RED = "  1) Sum adds\n     Failure/Error: x\n\n3 examples, 1 failure\n\nrspec ./spec/sum_spec.rb:3 # Sum adds\n"
_CARGO_RED = "test tests::adds ... FAILED\ntest result: FAILED. 1 passed; 1 failed; 0 ignored; 0 measured; 0 filtered out\n"


@pytest.fixture
def project(tmp_path, monkeypatch):
    return _Project(tmp_path, monkeypatch, "a.js")


def _says(project) -> str:
    return (project.agent._last_test_run or {}).get("state", "")


@pytest.mark.parametrize("command", [
    'schtasks /create /tn "D" /tr "cd shop && python -m pytest" /sc daily', 'foo "cd shop && pytest"', 'foo "cd shop; npm test"'])
def test_a_test_command_in_the_quotes_of_another_program_is_no_test_run(project, command):
    assert runner_call(command) is None and not may_run_tests(command)
    project.run("SUCCESS: the task was created\n", command=command)
    assert not _says(project) and not project.proven()


def test_a_later_part_with_a_test_command_in_quotes_does_not_give_its_exit_code():
    call = runner_call('pytest -q && foo "cd x && pytest"')
    assert call is not None and not call.own_exit


@pytest.mark.parametrize("command, output, name", [
    ("bundle exec rspec", _RSPEC_RED, "Sum adds"), ("cargo t", _CARGO_RED, "tests::adds"),
    ("cargo nextest run", "        FAIL [   0.005s] (1/1) x tests::adds\n     Summary [   0.006s] 1 test run: 0 passed, 1 failed\n",
     "x tests::adds"),
    ("php vendor/bin/phpunit", "There was 1 failure:\n\n1) ATest::testB\nno\n\nFAILURES!\nTests: 3, Assertions: 3, Failures: 1.\n",
     "ATest::testB"),
    ("python check_all.py", _PYTEST_RED, "test_a.py::test_x"), ("make test-integration", _PYTEST_RED, "test_a.py::test_x")])
def test_a_red_run_through_another_program_takes_the_green_one_back(project, command, output, name):
    project.run(_GREEN, command="npm test")
    assert project.proven()
    project.run(output, code=1, command=command)
    (red,) = project.tests.open_reds()
    assert red.names == {name} and _says(project) == "failed" and not project.proven()
    project.run("fine\n", command=command)
    assert not project.tests.open_reds() and not project.proven()


def test_the_failed_test_in_the_middle_of_a_long_output_is_seen(project):
    result = project.run("line\n" * 20_000 + _PYTEST_RED + "line\n" * 20_000, code=1, command="python check_all.py")
    assert "test_x" not in result.output and [red.names for red in project.tests.open_reds()] == [{"test_a.py::test_x"}]


@pytest.mark.parametrize("command, code, output", [
    ("make test-integration", 2, "boom\n"), ("sbt test", 1, "[error] x\n"), ("nx test api", 1, "x\n"), ("./runTests", 1, "x\n"),
    ("bash run_tests.sh", 0, _PYTEST_RED)])
def test_a_run_that_cannot_be_read_takes_tests_pass_back_and_says_why(project, command, code, output):
    project.run(_GREEN, command="npm test")
    project.run(output, code=code, command=command)
    assert _says(project) == "unknown" and not project.proven() and not project.tests.open_reds()
    assert f"`{command}` ended with an error or showed a failure" in project.agent._why_not_tested()


@pytest.mark.parametrize("command", [
    "Get-Content test.log", "gc test.log", "Select-String x test.log", "curl http://x/test.log", "gh run view 1 --log", "docker logs test",
    "kubectl logs test", "docker compose logs test", "cat test.log", 'powershell -Command "Get-Content test.log"',
    "python -c \"print(open('test.log').read())\"", "cat old.log && bash build.sh > test.log"])
@pytest.mark.parametrize("output", [_PYTEST_RED, "==== 4 passed in 0.1s ====\n"])
def test_an_old_log_on_the_screen_changes_nothing(project, command, output):
    project.run(_GREEN, command="npm test")
    project.run(output, command=command)
    assert _says(project) == "passed" and project.proven()


@pytest.mark.parametrize("command, code, output", [
    ("python build.py", 1, "x\n"), ("bash run_tests.sh", 0, "fine\n"), ("del run_tests.bat", 1, "x\n"), ("python spectrum.py", 1, "x\n"),
    ("python latest.py", 1, "x\n"), ("python contest.py", 1, "x\n"), ("localm job add --name \"Test Run\"", 1, "x\n"),
    ("gh run view 123 --exit-status", 1, _PYTEST_RED), ("python upload.py", 1, "2 passed, 1 failed in 2.3s\n"), ("webpack", 1, "ERROR in ./src/a.js\n1 error in 0.20s\n")])
def test_a_command_without_tests_changes_nothing(project, command, code, output):
    project.run(_GREEN, command="npm test")
    project.run(output, code=code, command=command)
    assert _says(project) == "passed" and project.proven()


def test_a_refused_command_says_nothing_and_a_stopped_one_is_not_known(project):
    project.run(_GREEN, command="npm test")
    call = ToolCall("run_shell", {"command": "bash run_tests.sh"}, "", 0, 0)
    project.agent._note_test_run(call, ToolResult.error("Rejected by user."))
    assert project.proven()
    project.agent._note_test_run(call, ToolResult.error("Command timed out after 30s"))
    assert _says(project) == "unknown" and not project.proven()


@pytest.mark.parametrize("red, green", [
    ("npm --prefix api test", "npm --prefix web test"), ("pnpm --filter api test", "pnpm --filter web test"),
    ("yarn --cwd api test", "yarn --cwd web test"), ("yarn workspace api test", "yarn workspace web test"),
    ("docker exec api npm test", "docker exec web npm test"), ("npm ci && cd api && npm test", "npm test"),
    ("(cd api && npm test)", "(cd web && npm test)"), ("pushd api && npm test", "pushd web && npm test"),
    ('bash -c "cd api && npm test"', 'bash -c "cd web && npm test"'), ("gradle :api:test", "gradle :web:test"),
    ("python3.9 -m pytest", "python3.12 -m pytest"), ("uv run --package api pytest", "uv run --package web pytest"),
    ("npm test -- --foo api", "npm test")])
def test_a_green_run_elsewhere_leaves_the_failure(project, red, green):
    project.run(_RED, code=1, command=red)
    project.run(_GREEN, command=green)
    assert project.tests.open_reds() and not project.proven()
    project.run(_GREEN, command=red)
    assert not project.tests.open_reds()


@pytest.mark.parametrize("red, green", [
    ("npm test -- --foo", "npm test"), ("npm test", "npm test -- --foo"), ("mvn clean test", "mvn test"),
    ("timeout 600 npm test", "npm test"), ("source env.sh && npm test", "npm test"), ("npx -y jest", "npx jest")])
def test_words_that_name_no_place_do_not_keep_a_failure(project, red, green):
    project.run(_RED, code=1, command=red)
    project.run(_GREEN, command=green)
    assert not project.tests.open_reds()


@pytest.mark.parametrize("command", ["yarn workspace api test", "docker exec api npm test", "npm ci && cd api && npm test"])
def test_the_tests_of_a_part_do_not_prove_a_change_elsewhere(project, command):
    project.run(_GREEN, command=command)
    assert not project.proven()


@pytest.mark.parametrize("command", ["bundle exec rspec", "php vendor/bin/phpunit", "cargo nextest run", "cargo t", "yarn workspace a test"])
def test_localm_can_repeat_these_runs_itself(tmp_path, command):
    assert only_tests(command, tmp_path)


def test_the_check_of_the_project_is_read_by_its_output(project):
    began = project.tests.look()
    assert project.agent._note_check_run("python check_all.py", (1, _PYTEST_RED), began)
    assert [red.names for red in project.tests.open_reds()] == [{"test_a.py::test_x"}]
    assert not project.agent._note_check_run("python check_all.py", (0, "fine"), began) and not project.tests.open_reds()
    assert not project.agent._note_check_run("python check_all.py", (1, "boom"), began)


def test_an_unknown_run_never_says_passed():
    assert {unknown_run("bash run_tests.sh", code, "==== 4 passed in 0.1s ====\n") for code in ("0", "1", "")} == {"", "unknown"}
    assert unknown_run("bash x.sh", "1", _PYTEST_RED) == RED and unknown_run("pytest", "1", _PYTEST_RED) == ""


def test_which_commands_speak_of_tests():
    for command in ("pytest -q", "make test-integration", "bash run_tests.sh", "sbt test", "./runTests", "pytest-3 -q", 'bash -c "make test-api"'):
        assert speaks_of_tests(command), command
    for command in ("python check_all.py", "del run_tests.bat", "cat test.log", "make > test.log", "python latest.py",
                    'schtasks /create /tr "pytest"', "pytest --version", ""):
        assert not speaks_of_tests(command), command


@pytest.mark.parametrize("line, names", [
    ("FAILED test_a.py::test_x[a b] - assert 1", {"test_a.py::test_x[a b]"}), ("FAILED test_a.py::test_x[a c]", {"test_a.py::test_x[a c]"}),
    ("ERROR test_b.py - SyntaxError", {"test_b.py"}), ("FAILED | 2 passed | 1 failed (5ms)", set()), ("ERROR in ./src/a.js", set())])
def test_the_name_in_a_line_of_pytest(line, names):
    assert failing_ids(f"{line}\n1 failed in 0.1s\n") == names
