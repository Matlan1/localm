# SPDX-License-Identifier: AGPL-3.0-or-later
"""Every usual way to run a project's tests is seen as a test run, its result is
read from all it printed, and a red run seen through another program is recorded
without failing the task."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import pytest

from localm.plugins.coder.agent.execution import read_test_run
from localm.plugins.coder.failure_report import failing_ids, failure_report
from localm.plugins.coder.testcalls import (
    is_test_command, never_started, runner_call, runs_tests, verdict)
from localm.plugins.coder.testrunners import TEST_IDLE_TIMEOUT_S
from localm.plugins.coder.tools import shell
from localm.plugins.coder.tools.base import SubprocessResult
from tests.plugins.coder.test_loose_call_format import _agent, _Backend, _xml

_PY = Path(sys.executable).as_posix()


# --------------------------------------------------------------------------- #
#  Which commands run tests                                                    #
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("command, runner", [
    ("uv run pytest", "pytest"),
    ('uv run --no-project --python "C:/a b/python.exe" python -m pytest -q', "pytest"),
    ("poetry run pytest -x", "pytest"), ("pipenv run python -m unittest", "unittest"),
    ("conda run -n x pytest", "pytest"), ("PYTHONPATH=. pytest", "pytest"),
    ("py -m pytest", "pytest"), ("py -3.12 -m unittest", "unittest"),
    ("python -X dev -m pytest", "pytest"), ("coverage run -m pytest", "pytest"),
    ("python manage.py test", "manage.py test"),
    ("npx jest", "jest"), ("npx --yes vitest run", "vitest"), ("pnpm vitest run", "vitest"),
    ("yarn jest", "jest"), ("bun test", "bun test"), ("npx playwright test", "playwright"),
    ("node --test", "node --test"), ("node --import tsx --test tests/", "node --test"),
    ("npm run test:unit", "npm test:unit"), ("npm --prefix web test", "npm test"),
    ("npm run -s test", "npm test"), ("make test", "make test"),
    ("make -C sub check", "make test"),
])
def test_a_runner_started_by_another_program_is_seen(command, runner):
    call = runner_call(command)
    assert call is not None and (call.runner, call.own_exit, call.plain) == (runner, True, False)


@pytest.mark.parametrize("command", [
    "pytest -q", "cd api && python -m pytest", "npm test", "npm t", "go test ./...",
    "python tests.py", r"C:\x\.venv\Scripts\pytest.exe -q", 'pytest -k "a|b"'])
def test_a_known_runner_called_directly_is_plain(command):
    call = runner_call(command)
    assert call is not None and call.own_exit and call.plain


@pytest.mark.parametrize("command", [
    "pytest -q | tail -5", "pytest || true", "pytest -q; echo done", "npx jest && echo ok"])
def test_the_exit_code_of_a_longer_command_is_not_the_runners(command):
    assert runs_tests(command) and not is_test_command(command)


@pytest.mark.parametrize("command", [
    "echo pytest", "pip install pytest", "uv add pytest", "uv pip install pytest",
    "npm install jest", "npx jest --watch", "npx vitest watch", "npm run test:watch",
    "git commit -m 'pytest; done'", 'python -c "import pytest"', "cat tests.py",
    "node app.js --test", "make install", "docker build -t test .", "", "x" * 40_000])
def test_other_commands_are_no_test_run(command):
    assert not runs_tests(command)


# --------------------------------------------------------------------------- #
#  What a run printed                                                          #
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("red, green", [
    ("1 failed, 2 passed in 0.10s", "===== 3 passed, 1 warning in 1.20s ====="),
    ("2 errors in 0.30s", "3 passed in 65.00s (0:01:05)"),
    ("Ran 2 tests in 0.1s\n\nFAILED (failures=1)", "Ran 2 tests in 0.1s\n\nOK (skipped=1)"),
    ("Tests:       1 failed, 2 passed, 3 total", "Tests:       3 passed, 3 total"),
    ("      Tests  1 failed | 2 passed (3)", "      Tests  3 passed (3)"),
    ("\u2139 pass 1\n\u2139 fail 1", "\u2139 pass 2\n\u2139 fail 0"),
    ("# pass 1\n# fail 1", "\x1b[32m# pass 2\x1b[0m\n# fail 0"),
    ("  2 passing (5ms)\n  1 failing", "  2 passing (5ms)"),
    ("--- FAIL: TestA (0.00s)\nFAIL\tx/a\t0.02s", "ok  \tx/a\t0.02s"),
    ("test result: FAILED. 1 passed; 1 failed;", "test result: ok. 2 passed; 0 failed;"),
    ("FAILED test_a.py::test_b - assert 1 == 2", "1 passed in 0.01s"),
])
def test_the_result_lines_of_the_runners(red, green):
    assert (verdict("building\n" + red), verdict("building\n" + green)) == ("failed", "passed")


def test_a_text_without_a_result_line_has_no_verdict():
    for text in ("", "3 failed attempts to connect", "no tests ran in 0.01s", "5 skipped in 0.1s",
                 "Ran 0 tests in 0.0s\n\nOK", "OK"):
        assert verdict(text) == ""


def test_the_readers_take_long_lines_in_time():
    began = time.perf_counter()
    for piece in ("1 a, ", "=", "Tests: 1 a, ", '"a', "a=", "FAIL: a (", "==\n"):
        text = piece * (300_000 // len(piece))
        for read in (verdict, never_started, runner_call, failing_ids):
            read(text)
    assert time.perf_counter() - began < 20


@pytest.mark.parametrize("command, output", [
    ("pytest --covv", "python -m pytest: error: unrecognized arguments: --covv"),
    ("pytest tests/x.py", "ERROR: file or directory not found: tests/x.py\n\nno tests ran in 0.00s"),
    ("pytest", "no tests ran in 0.01s"),
    ("python -m pytest", "C:/py thon/python.exe: No module named pytest"),
    ("npm test", 'npm error Missing script: "test"'),
    ("uv run pytest", "error: Failed to spawn: `pytest`"),
    ("make test", "make: *** No rule to make target 'test'.  Stop."),
])
def test_a_run_that_started_no_test_is_no_red_run(tmp_path, monkeypatch, command, output):
    monkeypatch.setattr(shell, "run_subprocess", lambda *a, **k: SubprocessResult(
        ok=False, returncode=4, stdout="", stderr=output))
    result = shell.tool_run_shell(tmp_path, command)
    assert not result.ok and read_test_run("run_shell", command, result) is None


def test_a_missing_program_started_no_test_in_any_language(tmp_path):
    call = runner_call("nosetests -q")
    assert never_started('Der Befehl "nosetests" wurde nicht gefunden.', call, tmp_path)


@pytest.mark.parametrize("output", [
    "ModuleNotFoundError: No module named 'pytest'\n1 error in 0.20s",
    "ImportError while loading conftest 'conftest.py'.",
    "npm error code 1\nnpm error command failed"])
def test_a_run_the_project_broke_stays_red(tmp_path, monkeypatch, output):
    monkeypatch.setattr(shell, "run_subprocess", lambda *a, **k: SubprocessResult(
        ok=False, returncode=1, stdout=output, stderr=""))
    result = shell.tool_run_shell(tmp_path, f'"{_PY}" -m pytest')
    monkeypatch.setattr("localm.plugins.coder.verify._missing_program", lambda *a: None)
    assert read_test_run("run_shell", "python -m pytest", result, tmp_path) == {
        "state": "failed", "detail": "exit 1"}


def test_a_piped_run_is_read_from_its_result_line(tmp_path, monkeypatch):
    said = {"text": "1 failed in 0.10s"}
    monkeypatch.setattr(shell, "run_subprocess", lambda *a, **k: SubprocessResult(
        ok=True, returncode=0, stdout=said["text"], stderr=""))

    def run():
        return read_test_run("run_shell", "pytest | tail -1",
                             shell.tool_run_shell(tmp_path, "pytest | tail -1"))
    assert run() == {"state": "failed", "detail": "", "counts": False}
    said["text"] = "2 passed in 0.10s"
    assert run() == {"state": "passed", "detail": ""}
    said["text"] = "collected 2 items"
    assert run() is None


def test_a_run_through_another_program_has_the_limit_of_a_test_run(tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr(shell, "run_subprocess", lambda *a, **k: seen.append(
        (k["timeout"], k["idle_timeout"])) or SubprocessResult(ok=True, returncode=0, stdout=""))
    shell.tool_run_shell(tmp_path, "uv run pytest")
    shell.tool_run_shell(tmp_path, "pip install pytest")
    assert seen == [(None, TEST_IDLE_TIMEOUT_S), (shell.DEFAULT_SHELL_TIMEOUT_S, None)]


def _many_failures(tmp_path) -> None:
    (tmp_path / "tests.py").write_text(
        "import unittest\nclass T(unittest.TestCase):\n"
        + "".join(f"    def test_{i}(self):\n        self.assertEqual({i}, -1)\n" for i in range(60))
        + "if __name__ == '__main__':\n    unittest.main()\n", encoding="utf-8")


def test_every_failing_unittest_is_named_from_the_whole_output(tmp_path):
    _many_failures(tmp_path)
    result = shell.tool_run_shell(tmp_path, f'"{_PY}" tests.py')
    assert result.truncated and len(failing_ids(result.output)) < 60
    names = failing_ids(result.test_output)
    assert len(names) == 60 and "test_7 (__main__.T.test_7)" in names
    report = failure_report(result.test_output)
    assert report.startswith("failures=60") and "AssertionError: 0 != -1" in report


@pytest.mark.parametrize("text", [
    "\u2716 failing tests:\n\nnone listed", "  2 failing\n", "all good", "FAILED (failures=1)"])
def test_output_that_lists_no_failing_test_names_none(text):
    assert failing_ids(text) == frozenset()


# --------------------------------------------------------------------------- #
#  The agent                                                                   #
# --------------------------------------------------------------------------- #

def _run(tmp_path, monkeypatch, commands, answer="All done.", **kwargs):
    """A task that writes a.py, runs *commands* (command -> (exit code, text)) and
    answers *answer*."""
    def run(argv, cwd, **_):
        line = argv if isinstance(argv, str) else " ".join(map(str, argv))
        code, text = next(v for k, v in commands.items() if k in line.replace('"', ""))
        return SubprocessResult(ok=code == 0, returncode=code, stdout=text, stderr="")
    monkeypatch.setattr(shell, "run_subprocess", run)
    monkeypatch.setattr(shell, "_shell_argv", lambda command: command)
    monkeypatch.setattr("localm.plugins.coder.verify._missing_program", lambda *a: None)
    backend = _Backend([_xml("write_file", path="a.py", content="x = 1\n"),
                        *(_xml("run_shell", command=c) for c in commands), answer])
    agent = _agent(tmp_path, backend, **kwargs)
    return agent, agent.run_task("write a.py"), backend


RED_RUN, GREEN_RUN = (1, "1 failed in 0.10s"), (0, "2 passed in 0.10s")


def test_a_red_run_through_another_program_is_recorded_and_fails_no_task(tmp_path, monkeypatch):
    agent, answer, _ = _run(tmp_path, monkeypatch, {"uv run pytest": RED_RUN},
                            "Der Test schlaegt weiterhin fehl.")
    assert "last test run: FAILED (exit 1)" in answer
    assert agent.last_run_ok and "[not finished" not in answer


def test_it_does_not_hide_a_red_run_that_counts(tmp_path, monkeypatch):
    for name, second in (("a", {"npx jest": GREEN_RUN}), ("b", {"uv run pytest": RED_RUN})):
        folder = tmp_path / name
        folder.mkdir()
        agent, answer, _ = _run(folder, monkeypatch, {"pytest -q": RED_RUN, **second})
        assert not agent.last_run_ok and "[not finished: the last test run failed" in answer


def test_the_same_runner_green_through_another_program_replaces_it(tmp_path, monkeypatch):
    agent, answer, _ = _run(tmp_path, monkeypatch, {
        "pytest -q": RED_RUN, "uv run pytest": GREEN_RUN})
    assert agent.last_run_ok and "last test run: passed" in answer


def test_a_run_that_started_no_test_leaves_the_last_one(tmp_path, monkeypatch):
    agent, answer, _ = _run(tmp_path, monkeypatch, {
        "pytest -q": GREEN_RUN, "pytest --covv": (4, "pytest: error: unrecognized arguments: --covv")})
    assert agent.last_run_ok and "last test run: passed" in answer


@pytest.mark.parametrize("command, outcome, tested", [
    ("python tests.py", (0, "Ran 1 test in 0.0s\n\nOK"), True),
    ("uv run pytest", GREEN_RUN, True),
    ("pytest -q | tail -1", (0, "1 failed in 0.10s"), False),
    ("pip install pytest", (0, "Successfully installed pytest"), False),
])
def test_only_a_test_run_answers_the_request_to_verify(tmp_path, monkeypatch, command, outcome, tested):
    agent, _, backend = _run(tmp_path, monkeypatch, {command: outcome}, self_verify=True)
    asked = any("[self-verification]" in str(m["content"]) for m in agent._messages)
    assert (agent.untested_files() == []) is tested and asked is not tested


def test_a_finished_background_run_is_read_once(tmp_path):
    from localm.plugins.coder.background import get_registry
    _many_failures(tmp_path)
    agent = _agent(tmp_path, _Backend(["Done."]))
    started = shell.tool_run_shell_background(tmp_path, f'"{_PY}" tests.py', _owner=agent.job_owner)
    job = get_registry().get(get_registry().ids()[-1])
    assert started.ok
    for _ in range(100):
        if job.status()["state"] != "running":
            break
        time.sleep(0.1)
    from localm.plugins.coder.parser import ToolCall
    call = ToolCall(name="check_shell_job", args={"job_id": job.id}, raw="", start=0, end=0)
    result = shell.tool_check_shell_job(tmp_path, job.id, _owner=agent.job_owner)
    agent._note_test_run(call, result)
    assert agent._last_test_run == {"state": "failed", "detail": "exit 1", "counts": False}
    assert agent._session_tests.state == {}
    agent._last_test_run = None
    agent._note_test_run(call, result)
    assert agent._last_test_run is None
