# SPDX-License-Identifier: AGPL-3.0-or-later
"""When the coder must not say that tests pass: a command that is no test run, a red
run of a program it does not know, and a failure in another place of the project."""

from __future__ import annotations

import pytest

from localm.plugins.coder.failure_report import failing_ids
from localm.plugins.coder.parser import ToolCall
from localm.plugins.coder.run_end import NONE_FAILED, Facts, Said, decide
from localm.plugins.coder.testcalls import RED, may_run_tests, only_tests, runner_call, speaks_of_tests, unknown_run
from localm.plugins.coder.tools.base import ToolResult
from tests.plugins.coder.test_what_a_test_run_proves import _Project

_GREEN, _RED = "Tests:       3 passed, 3 total\n", "Tests:       1 failed, 2 passed, 3 total\n"
_PYTEST_RED = "FAILED test_a.py::test_x - assert 1\n==== 1 failed, 4 passed in 0.1s ====\n"
_JEST_RED = "FAIL ./a.test.js\n  \u25cf sum \u203a adds\n\n    x\n\nTests:       1 failed, 3 passed, 4 total\n"
# Command: a red output with its failed test, and a green one.
_KNOWN = {
    "bundle exec rspec": (
        "F.\n\nFailures:\n\n  1) Sum adds\n     Failure/Error: x\n\nFinished in 0.01 seconds\n3 examples, 1 failure\n\nFailed examples:\n\n"
        "rspec ./spec/sum_spec.rb:3 # Sum adds\n", "Sum adds", "..\n\nFinished in 0.01 seconds\n2 examples, 0 failures\n"),
    "cargo t": (
        "running 2 tests\ntest tests::adds ... FAILED\ntest result: FAILED. 1 passed; 1 failed; 0 ignored; 0 measured; 0 filtered out\n",
        "tests::adds", "running 2 tests\ntest result: ok. 2 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out\n"),
    "cargo nextest run": (
        "    Starting 1 test across 1 binary\n        FAIL [   0.005s] (1/1) x tests::adds\n"
        "     Summary [   0.006s] 1 test run: 0 passed, 1 failed\n", "x tests::adds",
        "    Starting 1 test across 1 binary\n        PASS [   0.005s] (1/1) x tests::adds\n     Summary [   0.006s] 1 test run: 1 passed\n"),
    "php vendor/bin/phpunit": (
        "F.  2 / 2 (100%)\n\nThere was 1 failure:\n\n1) ATest::testB\nno\n\nFAILURES!\nTests: 3, Assertions: 3, Failures: 1.\n",
        "ATest::testB", "...  3 / 3 (100%)\n\nOK (3 tests, 3 assertions)\n"),
}


@pytest.fixture
def project(tmp_path, monkeypatch):
    return _Project(tmp_path, monkeypatch, "a.js")


def _says(project) -> str:
    """The state of the last test run in the line at the end of an answer."""
    return project.agent._last_run_said().split(" ")[0].lower()


@pytest.mark.parametrize("command", [
    'schtasks /create /tn "D" /tr "cd shop && python -m pytest" /sc daily', 'foo "cd shop && pytest"', 'foo "cd shop; npm test"'])
def test_a_test_command_in_the_quotes_of_another_program_is_no_test_run(project, command):
    assert runner_call(command) is None and not may_run_tests(command)
    project.run("SUCCESS: the task was created\n", command=command)
    assert not _says(project) and not project.proven()


def test_a_later_part_with_a_test_command_in_quotes_does_not_give_its_exit_code():
    call = runner_call('pytest -q && foo "cd x && pytest"')
    assert call is not None and not call.own_exit


@pytest.mark.parametrize("command", _KNOWN)
def test_a_known_tool_behind_another_program_is_read(project, command):
    red, name, green = _KNOWN[command]
    project.run(_GREEN, command="npm test")
    assert project.proven()
    project.run(red, code=1, command=command)
    assert [run.names for run in project.tests.open_reds()] == [{name}] and _says(project) == "failed" and not project.proven()
    project.run(green, command=command)
    silent = command in ("bundle exec rspec", "php vendor/bin/phpunit")          # these do not name the tests that passed
    assert not project.tests.open_reds() and project.agent._last_run_said().startswith(NONE_FAILED if silent else "passed")


@pytest.mark.parametrize("command", ["python check_all.py", "make test-integration"])
def test_a_red_run_of_an_unknown_program_takes_the_green_one_back(project, command):
    project.run(_GREEN, command="npm test")
    project.run(_PYTEST_RED, code=1, command=command)
    project.run(_PYTEST_RED, code=1, command=command, timeout=120)
    assert {name for run in project.tests.open_reds() for name in run.names} == {"test_a.py::test_x"}
    assert _says(project) == "failed" and not project.proven()
    project.run(_PYTEST_RED, command=command)
    assert project.tests.open_reds()
    project.run("fine\n", command=command, timeout=120)
    assert not project.tests.open_reds() and _says(project) == "unknown" and not project.proven()


def test_a_green_run_of_its_file_takes_back_the_failure_of_an_unknown_program(tmp_path, monkeypatch):
    project = _Project(tmp_path, monkeypatch, "test_a.py")
    project.run(_PYTEST_RED, code=1, command="python check_all.py")
    project.run("==== 5 passed in 0.1s ====\n", command="pytest test_a.py")
    assert not project.tests.open_reds()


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
    assert f"`{command}` ended with an error or showed a failure" in project.agent._why_not_tested(project.tests.changed())
    project.run("fine\n", command=command)
    assert _says(project) == "passed" and project.proven()


@pytest.mark.parametrize("command", [
    "Get-Content test.log", "gc test.log", "Select-String x test.log", "curl http://x/test.log", "gh run view 1 --log", "docker logs test",
    "kubectl logs test", "docker compose logs test", "cat test.log", 'powershell -Command "Get-Content test.log"',
    "python -c \"print(open('test.log').read())\"", "cat old.log && bash build.sh > test.log"])
def test_an_old_log_on_the_screen_changes_nothing(project, command):
    project.run(_RED, code=1, command="npm test")
    project.run("test_a.py::test_x PASSED\n==== 4 passed in 0.1s ====\n", command=command)
    assert _says(project) == "failed" and project.tests.open_reds()
    project.run(_GREEN, command="npm test")
    project.run(_PYTEST_RED, command=command)
    assert _says(project) == "passed" and project.proven()


@pytest.mark.parametrize("command, code, output", [
    ("python build.py", 1, "x\n"), ("bash run_tests.sh", 0, "fine\n"), ("del run_tests.bat", 1, "x\n"), ("python spectrum.py", 1, "x\n"),
    ("python latest.py", 1, "x\n"), ("python contest.py", 1, "x\n"), ("localm job add --name \"Test Run\"", 1, "x\n"),
    ("gh run view 123 --exit-status", 1, _PYTEST_RED), ("python upload.py", 1, "2 passed, 1 failed in 2.3s\n"), ("test -f .env", 1, ""), ("ruff check src tests", 1, "x\n"),
    ("sort tests/a.txt", 1, "x\n"), ("docker compose -f test.yml up", 1, "x\n"), ("webpack", 1, "ERROR in ./src/a.js\n1 error in 0.20s\n")])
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
    ("npm test -- --foo api", "npm test"), ("api/node_modules/.bin/jest", "web/node_modules/.bin/jest"), ("pnpm -r test", "pnpm test"),
    ("cargo test", "cargo nextest run"), ("cargo test", "cargo test --lib"), ("cargo test", "cargo test --doc"), ("npx jest", "npx jest -o"), ("npm test --workspaces", "npm test"),
    ("mvn test", "mvn test -N"), ("ctest", "ctest --rerun-failed"), ("./gradlew test", "./gradlew integrationTest"),
    ("mvn -pl api test", "mvn -pl web test"), ("py -3.9 -m pytest", "py -3.12 -m pytest")])
def test_a_green_run_elsewhere_leaves_the_failure(project, red, green):
    project.run(_RED, code=1, command=red)
    project.run(_GREEN, command=green)
    assert project.tests.open_reds() and not project.proven()
    project.run(_GREEN, command=red)
    assert not project.tests.open_reds()


@pytest.mark.parametrize("red, green", [
    ("npm test -- --foo", "npm test"), ("npm test", "npm test -- --foo"), ("mvn clean test", "mvn test"),
    ("timeout 600 npm test", "npm test"), ("source env.sh && npm test", "npm test"), ("npx -y jest", "npx jest"),
    ("cmd /c npm test", "npm test"), ('bash -lc "npm test"', "npm test"), ('powershell -Command "npm test"', "npm test"),
    ("./gradlew --no-daemon clean test", "./gradlew test"), ("mvn -B -U clean test", "mvn -B -U test"), ("node_modules/.bin/jest", "npx jest")])
def test_words_that_name_no_place_do_not_keep_a_failure(project, red, green):
    project.run(_RED, code=1, command=red)
    project.run(_GREEN, command=green)
    assert not project.tests.open_reds()


@pytest.mark.parametrize("command", ["yarn workspace api test", "docker exec api npm test", "npm ci && cd api && npm test",
                                     "cargo test --doc", "npx jest -o", "api/node_modules/.bin/jest"])
def test_the_tests_of_a_part_do_not_prove_a_change_elsewhere(project, command):
    project.run(_GREEN, command=command)
    assert not project.proven()


@pytest.mark.parametrize("command", ["cmd /c npm test", 'bash -lc "npm test"', "npm test -- --foo", "npx jest --no-coverage"])
def test_a_shell_or_an_option_does_not_make_a_run_a_part(project, command):
    project.run(_GREEN, command=command)
    assert project.proven()


@pytest.mark.parametrize("command", ["dotnet test --list-tests", "ctest -N", "./gradlew test --dry-run", "phpunit --list-tests"])
def test_a_list_of_the_tests_is_no_run(project, command):
    project.run("a\nb\n", command=command)
    assert not _says(project) and not project.proven()


@pytest.mark.parametrize("command", [
    'docker run --rm -v "$PWD:/app" -w /app node:20 sh -c "npm ci && npm test"', 'docker-compose exec -T api sh -c "cd /app && npm test"',
    'podman exec api sh -c "cd /app && npm test"', 'sudo ssh host "cd /app && npm test"', 'eval "cd api && npm test"'])
def test_a_red_run_in_a_container_or_elsewhere_is_seen(project, command):
    project.run(_GREEN, command="npm test")
    project.run(_RED, code=1, command=command)
    assert project.tests.open_reds() and _says(project) == "failed" and not project.proven()


@pytest.mark.parametrize("command", ["bundle exec rspec", "php vendor/bin/phpunit", "cargo nextest run", "cargo t", "yarn workspace a test"])
def test_localm_can_repeat_these_runs_itself(tmp_path, command):
    assert only_tests(command, tmp_path)


def test_the_check_of_the_project_is_read_by_its_output(project):
    began = project.tests.look()
    assert project.agent._note_check_run("python check_all.py", (1, _PYTEST_RED), began)
    assert [red.names for red in project.tests.open_reds()] == [{"test_a.py::test_x"}] and _says(project) == "failed"
    assert not project.agent._note_check_run("python check_all.py", (0, "fine"), began) and not project.tests.open_reds()
    assert _says(project) == "unknown"
    assert not project.agent._note_check_run("python check_all.py", (1, "boom"), began)


def _job(project, command, code, output, started):
    result = ToolResult(ok=code == 0, output=f"<exit_code>{code}</exit_code>", test_command=command, test_output=output, test_started=started)
    project.agent._note_test_run(ToolCall("check_shell_job", {"job_id": f"job_{started}"}, "", 0, 0), result)


def test_a_background_job_counts_by_when_it_started(project):
    project.run(_GREEN, command="npm test")
    before, later = project.agent._last_test_run_at - 5, project.agent._last_test_run_at + 5
    _job(project, "make test-integration", 2, "boom", before)
    assert _says(project) == "passed" and project.proven()
    _job(project, "make test-integration", 2, "boom", later)
    assert _says(project) == "unknown" and not project.proven()
    project.run(_PYTEST_RED, code=1, command="python check_all.py")
    _job(project, "python check_all.py", 0, "fine", before - 1)
    assert project.tests.open_reds()


def test_a_background_job_of_an_unknown_program_goes_back_to_the_model(project):
    call = ToolCall("run_shell_background", {"command": "python check_all.py"}, "", 0, 0)
    assert project.agent._files_before_tests(call) is not None and project.tests.job_starts


def test_a_goal_that_is_met_takes_back_the_failure_of_its_command(project):
    project.run(_PYTEST_RED, code=1, command="python check_all.py")
    red = Said("test_x in test_a.py, last seen failing before the last change", tests=["test_a.py::test_x"], old=False, stale=True)
    end = project.agent._run_end = decide(Facts(red=(red,)))
    assert project.agent.goal_met("Fixed." + end.notes(), "python check_all.py") == "Fixed."
    assert not project.agent._run_end.facts.red and project.agent._last_run_ok


def test_several_tools_in_one_output_all_name_their_tests():
    assert failing_ids(_PYTEST_RED + _JEST_RED) == failing_ids(_JEST_RED + _PYTEST_RED) == {"test_a.py::test_x", "sum \u203a adds"}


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
