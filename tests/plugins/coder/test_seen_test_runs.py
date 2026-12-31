# SPDX-License-Identifier: AGPL-3.0-or-later
"""Every usual way to run a project's tests is seen as a test run, its result is
read from all it printed, and a red run seen through another program is recorded
without failing the task."""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

import pytest

from localm.plugins.coder.agent.execution import read_test_run
from localm.plugins.coder.failure_report import failing_ids, failure_report
from localm.plugins.coder.testcalls import (
    is_test_command, may_run_tests, never_started, not_begun, runner_call, runs_tests, verdict)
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
    ("yarn jest", "jest"), ("npx playwright test", "playwright"),
    ("node --test", "node --test"), ("node --import tsx --test tests/", "node --test"),
    ("npm run test:unit", "npm test:unit"), ("npm --prefix web test", "npm test"),
    ("npm run -s test", "npm test"), ("just test", "just test"),
    ("uvx pytest -q", "pytest"), ("uv tool run pytest", "pytest"), ("pipx run pytest", "pytest"),
    ("coverage run --source pkg -m pytest", "pytest"), ("timeout -s KILL 60 pytest", "pytest"),
    ("docker compose exec web pytest -q", "pytest"), ("docker run --rm -e A=1 img pytest", "pytest"),
    ("CI=true npm test", "npm test"), ("timeout 120 pytest", "pytest"),
    ("python -X utf8 -m pytest", "pytest"), ("$env:CI='true'; npm test", "npm test"),
    ("$env:CI = 'true'; $env:A='1'; pytest -q", "pytest"), ("export CI=true; npm test", "npm test"),
    ("npx cross-env CI=1 jest", "jest"), ("doppler run -- pytest", "pytest"),
    ('pwsh -NoProfile -c "npm test"', "npm test"),
    ("powershell -Command \"$env:CI='true'; npm test\"", "npm test"),
    ("sudo pytest", "pytest"), ('bash -lc "cd a && npx jest"', "jest"),
    ("cmd /c pytest -q", "pytest"), (r"& .\.venv\Scripts\python.exe -m pytest", "pytest"),
    ("(pytest -q)", "pytest"), ('pytest -k "a|b"', "pytest"),
])
def test_a_runner_started_by_another_program_is_seen(command, runner):
    call = runner_call(command)
    assert call is not None and (call.runner, call.own_exit, call.plain) == (runner, True, False)


@pytest.mark.parametrize("command", [
    "pytest -q", "cd api && python -m pytest", "set CI=true && npm test", "npm test", "npm t", "go test ./...",
    "bun test", "make test", "make -C sub check", "make -k test", "python tests.py", r"C:\x\.venv\Scripts\pytest.exe -q"])
def test_a_known_runner_called_directly_is_plain(command):
    call = runner_call(command)
    assert call is not None and call.own_exit and call.plain


@pytest.mark.parametrize("command", [
    "pytest -q | tail -5", "pytest || true", "pytest -q; echo done", "npx jest && echo ok",
    "pytest a.py; pytest b.py", "pytest a.py\npytest b.py"])
def test_the_exit_code_of_a_longer_command_is_not_the_runners(command):
    assert runs_tests(command) and not is_test_command(command)


@pytest.mark.parametrize("command", [
    "echo pytest", "pip install pytest", "uv add pytest", "uv pip install pytest",
    "npm install jest", "npx jest --watch", "npx vitest watch", "npm run test:watch",
    "npm run test:server", "npm run test-server", "npm run test:dev", "npx vitest dev",
    "npx vitest -w", "npx jest --watchAll=true", "docker exec web ls tests", "bash run.sh",
    "git commit -m 'pytest; done'", 'python -c "import pytest"', "cat tests.py",
    "node app.js --test", "make install", "docker build -t test .", "", "x" * 40_000])
def test_other_commands_are_no_test_run(command):
    assert not runs_tests(command)


@pytest.mark.parametrize("command", [
    'bash -c "cd api && pytest -q"', 'cmd /c "cd api && pytest -q"', 'ssh host "cd a && pytest -q"',
    'cmd /c "set CI=true && npm test"', 'wsl bash -lc "cd a && pytest -q"', 'docker compose exec web sh -c "cd /app && pytest -q"',
    'mvn -Dargs="a>b" test', 'git bisect run sh -c "make && pytest -q"',
    'docker compose exec web sh -c "python --version && pytest -q"'])
def test_a_run_in_a_quoted_command_is_plain(command):
    call = runner_call(command)
    assert call is not None and call.own_exit and call.plain


@pytest.mark.parametrize("command", [
    'bash -c "pytest -q | tail -5"', 'cmd /c "pytest a.py || echo no"',
    'bash -c "pytest a.py; pytest b.py"'])
def test_the_exit_code_of_an_inner_command_is_not_the_runners(command):
    assert runs_tests(command) and not is_test_command(command)


@pytest.mark.parametrize("command", [
    "make -C tests all", "make -n test", "make --dry-run test", "make -f test install"])
def test_make_without_a_test_target_is_no_test_run(command):
    assert not runs_tests(command)


@pytest.mark.parametrize("command, seen, own_exit", [
    ("pip install -e . & pytest -q", True, True), ("git pull & npm test", True, True),
    ("npx jest & echo done", True, False), ("pytest -q 2>&1", True, True),
    ("uv run pytest > o.txt 2>&1", True, True), ("npx jest &> o.txt", True, True),
    ("mvn test & echo done", True, False), ("pytest -q <&-", True, True),
    ("echo it's && pytest -k 'a'", True, True),
    ("nohup pytest -q > log 2>&1 &", True, False), ("git pull & git status", False, False)])
def test_commands_joined_by_one_ampersand(command, seen, own_exit):
    call = runner_call(command)
    assert (call is not None, call is not None and call.own_exit) == (seen, own_exit)


def test_what_may_be_a_test_run():
    for command in ("mytool --fast pytest -q", "pytest-3 -q", "./run-pytest.sh", "make unittests",
                    "find . -name 'test_*.py' -exec python -m pytest {} +", "git bisect run pytest",
                    'npm test -- --testNamePattern "prints --help"',
                    'bash -c "pytest --version && pytest -q"'):
        assert may_run_tests(command), command
    for command in ("pip install pytest", "echo pytest", "git commit -m 'run pytest'", "ls",
                    "pytest --version", "uv run pytest --collect-only"):
        assert not may_run_tests(command), command


@pytest.mark.parametrize("command", ["pytest --version", "uv run pytest --collect-only -q",
                                     'bash -c "pytest --version"', "cargo test --no-run"])
def test_an_option_that_runs_no_test_says_nothing(tmp_path, monkeypatch, command):
    monkeypatch.setattr(shell, "run_subprocess", lambda *a, **k: SubprocessResult(
        ok=True, returncode=0, stdout="pytest 9.0", stderr=""))
    assert read_test_run("run_shell", command, shell.tool_run_shell(tmp_path, command)) is None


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
    for piece in ("1 a, ", "=", "Tests: 1 a, ", '"a', "a=", "FAIL: a (", "==\n", "\n", " \n"):
        text = piece * (300_000 // len(piece))
        for read in (verdict, runner_call, failing_ids,
                     lambda t: never_started(runner_call("pytest"), "4", t)):
            read(text)
    assert time.perf_counter() - began < 20


_USAGE = ("ERROR: usage: python -m pytest [options]\n"
          "python -m pytest: error: unrecognized arguments: --covv")


@pytest.mark.parametrize("command, code, output", [
    ("pytest --covv", 4, _USAGE),
    ("pytest tests/x.py", 4, "ERROR: file or directory not found: tests/x.py\n\nno tests ran in 0.00s"),
    ("pytest", 5, "no tests ran in 0.01s"),
    ("python -m pytest", 1, "C:/py thon/python.exe: No module named pytest"),
    ("npm test", 1, 'npm error Missing script: "test"'),
    ("uv run pytest", 2, "error: Failed to spawn: `pytest`"),
    ("make test", 2, "make: *** No rule to make target 'test'.  Stop."),
])
def test_a_run_that_started_no_test_is_no_red_run(tmp_path, monkeypatch, command, code, output):
    monkeypatch.setattr(shell, "run_subprocess", lambda *a, **k: SubprocessResult(
        ok=False, returncode=code, stdout="", stderr=output))
    result = shell.tool_run_shell(tmp_path, command)
    assert not result.ok and read_test_run("run_shell", command, result) is None


@pytest.mark.parametrize("option", [
    ["-k", "start.*wait"], ["-m", "a b"], ["-k", "a(b=1)"], ["-o", "xx"], ["-c", "nowhere.ini"],
    ["--rootdir", "nowhere"], ["--confcutdir", "nowhere"], ["--strict-markers", "-m", "nomark"]])
def test_an_option_pytest_cannot_use_is_no_red_run(tmp_path, option):
    """What the installed pytest really prints for it, with a test that passes and one that does not."""
    (tmp_path / "test_a.py").write_text("def test_a(): pass\ndef test_b(): assert 0\n", encoding="utf-8")
    command = "pytest " + " ".join(f'"{word}"' for word in option)
    ran = subprocess.run([sys.executable, "-m", "pytest", "-p", "no:cacheprovider", *option],
                         cwd=tmp_path, capture_output=True, text=True, encoding="utf-8")
    text, call = ran.stdout + ran.stderr, runner_call(command)
    assert ran.returncode == 4 and never_started(call, "4", text), text
    assert not_begun(call, text) == "the test command could not run as written"


def test_an_option_in_the_settings_that_pytest_cannot_use_stays_red(tmp_path):
    (tmp_path / "test_a.py").write_text("def test_a(): pass\n", encoding="utf-8")
    (tmp_path / "pytest.ini").write_text("[pytest]\naddopts = --maxfail=many\n", encoding="utf-8")
    ran = subprocess.run([sys.executable, "-m", "pytest", "-p", "no:cacheprovider"],
                         cwd=tmp_path, capture_output=True, text=True, encoding="utf-8")
    text = ran.stdout + ran.stderr
    assert ran.returncode == 4 and not never_started(runner_call("pytest"), "4", text), text


def test_a_settings_file_pytest_cannot_read_stays_red():
    assert not never_started(runner_call("pytest"), "4", "ERROR: a/pytest.ini:1: no section header defined")
    assert not never_started(runner_call("pytest"), "4", 'ERROR: Error importing plugin "x": No module named \'x\'')


@pytest.mark.parametrize("extra, words", [
    ('-k "a or b" -v', ["-k", "a or b", "-v"]), ("-m 'not slow'", ["-m", "not slow"]), ("-k a", ["-k", "a"]),
    ('-k="a or b"', ["-k=a or b"]), ("-k it's", ["-k", "it's"]), (r"-k a\.b", ["-k", r"a\.b"])])
def test_a_filter_of_several_words_reaches_the_tests_whole(tmp_path, monkeypatch, extra, words):
    (tmp_path / "test_a.py").write_text("def test_a(): pass\n", encoding="utf-8")
    started = []
    monkeypatch.setattr(shell, "run_subprocess", lambda cmd, *a, **k: started.append(cmd) or SubprocessResult(
        ok=True, returncode=0, stdout="1 passed in 0.10s", stderr=""))
    assert shell.tool_run_tests(tmp_path, runner="pytest", extra_args=extra).ok
    assert started[-1][-len(words):] == words


@pytest.mark.parametrize("extra", ['"../x"', '-x "../x"', "'../x y/test_a.py'", '-p="../x"', '"-p ../x"',
                                   '-k "a or -c" ../x', "-o cache_dir=../x", "--config=a ../x"])
def test_a_quoted_path_outside_the_project_is_refused(tmp_path, monkeypatch, extra):
    monkeypatch.setattr(shell, "run_subprocess", lambda *a, **k: pytest.fail("started"))
    (tmp_path / "in").mkdir()
    assert not shell.tool_run_tests(tmp_path / "in", runner="pytest", extra_args=extra).ok


def _only_python_is_installed(monkeypatch):
    monkeypatch.setattr("localm.plugins.coder.testcalls.shutil.which",
                        lambda name: "python.exe" if name == "python" else None)


@pytest.mark.parametrize("command, output, started", [
    ("nosetests -q", 'Der Befehl "nosetests" ist entweder falsch geschrieben oder unbekannt.', False),
    ("cd web && nosetests -q", "'nosetests' n'est pas reconnu en tant que commande interne", False),
    ("cd.. && python tests.py", "AssertionError: sum is wrong", True),
    ("@echo off && python tests.py", "AssertionError: 'p' is wrong", True),
    ("cd web && python tests.py", "'cd' and 'python' differ", True),
    ("pytest -q", "ERROR: a.toml: Cannot declare ('tool', 'pytest', 'ini_options') twice", True),
])
def test_cmd_names_the_program_it_did_not_find(tmp_path, monkeypatch, command, output, started):
    (tmp_path / "web").mkdir()
    _only_python_is_installed(monkeypatch)
    monkeypatch.setattr("localm.plugins.coder.testcalls.sys.platform", "win32")
    assert never_started(runner_call(command), "1", output, tmp_path) is not started


_NO_PROGRAM = "is not recognized as an internal or external command"


@pytest.mark.parametrize("command, output, windows, elsewhere", [
    ("$env:CI='true'; npm test", f"'$env:CI' {_NO_PROGRAM}", True, False),
    ("CI=true npm test", f"'CI' {_NO_PROGRAM}", True, False),
    ("export CI=true && npm test", f"'export' {_NO_PROGRAM}", True, False),
    (". venv/activate && pytest", f"'.' {_NO_PROGRAM}", True, False),
    ("cd web; npm test", "The system cannot find the path specified.", True, False),
    ("cd web && npm test", "npm error code 1", False, False),
    ("cd nowhere && npm test", "no such folder", True, True),
    ('cd "no where" && npm test', "no such folder", True, True),
    ("cd $HOME/x && npm test", "npm error code 1", False, False),
    ("cd `pwd` && npm test", "npm error code 1", False, False),
])
def test_what_stops_a_command_before_its_test_run(
        tmp_path, monkeypatch, command, output, windows, elsewhere):
    (tmp_path / "web").mkdir()
    _only_python_is_installed(monkeypatch)
    for platform, stopped in (("win32", windows), ("linux", elsewhere)):
        monkeypatch.setattr("localm.plugins.coder.testcalls.sys.platform", platform)
        assert never_started(runner_call(command), "1", output, tmp_path) is stopped
        assert not never_started(runner_call(command), "1", f"{output}\n1 failed in 0.1s", tmp_path)


def test_cmd_never_reaches_a_run_after_a_semicolon(tmp_path, monkeypatch):
    monkeypatch.setattr(shell, "run_subprocess", lambda *a, **k: SubprocessResult(
        ok=True, returncode=0, stdout="", stderr=""))
    states = []
    for platform in ("win32", "linux"):
        result = shell.tool_run_shell(tmp_path, "set CI=true; npm test")
        monkeypatch.setattr("localm.plugins.coder.testcalls.sys.platform", platform)
        states.append(read_test_run("run_shell", "set CI=true; npm test", result, tmp_path))
    assert states == [None, {"state": "passed", "detail": ""}]


@pytest.mark.parametrize("command, output", [
    ("cd web && npx jest", f"'npx' {_NO_PROGRAM},\noperable program or batch file."),
    ("cd web && npm test", "/bin/sh: 1: npm: not found"),
    ('powershell -c "npm test"', "npm : File C:\\n\\npm.ps1 cannot be loaded\n"
                                 "    + FullyQualifiedErrorId : UnauthorizedAccess, PSSecurityException"),
    ('pwsh -c "npx jest"', "npx: The term 'npx' is not recognized as a name of a cmdlet"),
])
def test_a_missing_starter_started_no_test(command, output):
    assert never_started(runner_call(command), "1", output)


@pytest.mark.parametrize("command, code, output", [
    ("pytest", 1, "ModuleNotFoundError: No module named 'pytest'\n1 error in 0.20s"),
    ("pytest", 4, "ImportError while loading conftest 'conftest.py'."),
    ("pytest", 3, "INTERNALERROR> ValueError\n\nno tests ran in 0.01s"),
    ("npm test", 1, "npm error code 1\nnpm error command failed"),
    ("npm test", 1, 'npm error Missing script: "unit"'),
    ("npm test", 1, '> root@1.0.0 test\n> npm --prefix web test\n\nnpm error Missing script: "test"'),
    ("npm test", 1, f"'cross-env' {_NO_PROGRAM}"), ("npm test", 127, "sh: 1: cross-env: not found"),
    ("python tests.py", 1, "/bin/sh: 1: timeout: not found\nAssertionError"),
    ("python tests.py --list", 1, "AssertionError"),
    ('ssh host "node --version && npm test"', 1, "v24.1.0\nnpm error code 1"),
    ("python tests.py", 2, "usage: tool [-h]\ntool: error: unrecognized arguments: --new"),
    ("python tests.py", 1, "'ffmpeg' is not recognized as an internal or external command\n"
                           "AssertionError"),
])
def test_a_run_the_project_broke_stays_red(tmp_path, monkeypatch, command, code, output):
    monkeypatch.setattr(shell, "run_subprocess", lambda *a, **k: SubprocessResult(
        ok=False, returncode=code, stdout=output, stderr=""))
    result = shell.tool_run_shell(tmp_path, command)
    assert read_test_run("run_shell", command, result) == {
        "state": "failed", "detail": f"exit {code}"}


@pytest.mark.parametrize("code, output, state", [
    (4, _USAGE, None), (3, "INTERNALERROR> ValueError\n\nno tests ran in 0.01s", "failed"),
    (1, "1 failed in 0.10s", "failed")])
def test_run_tests_is_read_the_same_way(tmp_path, monkeypatch, code, output, state):
    (tmp_path / "test_a.py").write_text("def test_a(): pass\n", encoding="utf-8")
    monkeypatch.setattr(shell, "run_subprocess", lambda *a, **k: SubprocessResult(
        ok=False, returncode=code, stdout=output, stderr=""))
    result = shell.tool_run_tests(tmp_path, runner="pytest")
    run = read_test_run("run_tests", "", result)
    assert (run and run["state"]) == state


def test_of_several_runs_only_a_failure_is_known(tmp_path, monkeypatch):
    said = {"text": "1 failed in 0.1s\n1 passed in 0.1s"}
    monkeypatch.setattr(shell, "run_subprocess", lambda *a, **k: SubprocessResult(
        ok=True, returncode=0, stdout=said["text"], stderr=""))
    command = "pytest a.py; pytest b.py"
    run = read_test_run("run_shell", command, shell.tool_run_shell(tmp_path, command))
    assert run == {"state": "failed", "detail": ""}
    said["text"] = "1 passed in 0.1s"
    assert read_test_run("run_shell", command, shell.tool_run_shell(tmp_path, command)) is None


@pytest.mark.parametrize("command, text, state", [
    ("pytest -q 2>&1", "", "passed"), ("mvn test & echo done", "[INFO] BUILD SUCCESS", None),
    ("pytest -q & echo done", "1 failed in 0.10s", "failed"), ("nohup pytest -q > log 2>&1 &", "", None)])
def test_a_green_exit_with_an_ampersand_in_the_command(tmp_path, monkeypatch, command, text, state):
    monkeypatch.setattr("localm.plugins.coder.testcalls.sys.platform", "linux")
    monkeypatch.setattr(shell, "run_subprocess", lambda *a, **k: SubprocessResult(
        ok=True, returncode=0, stdout=text, stderr=""))
    run = read_test_run("run_shell", command, shell.tool_run_shell(tmp_path, command))
    assert (run and run["state"]) == state


def test_a_piped_run_is_read_from_its_result_line(tmp_path, monkeypatch):
    said = {"text": "1 failed in 0.10s"}
    monkeypatch.setattr(shell, "run_subprocess", lambda *a, **k: SubprocessResult(
        ok=True, returncode=0, stdout=said["text"], stderr=""))

    def run():
        return read_test_run("run_shell", "pytest | tail -1",
                             shell.tool_run_shell(tmp_path, "pytest | tail -1"))
    assert run() == {"state": "failed", "detail": ""}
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


def test_failing_tests_of_go_and_named_subtests():
    go = "--- FAIL: TestA (0.00s)\n    --- FAIL: TestA/case_1 (0.00s)\nFAIL\nFAIL\tx/a\t0.02s"
    assert failing_ids(go) == {"TestA", "TestA/case_1", "x/a"}
    rule = "=" * 70
    sub = f"{rule}\nFAIL: test_s (m.T.test_s) [case 0]\n{'-' * 70}\nAssertionError: 1\n\nFAILED (failures=1)"
    assert failing_ids(sub) == {"test_s (m.T.test_s) [case 0]"}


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
        code, text = next(v for k, v in commands.items() if k.replace('"', "") in line.replace('"', ""))
        return SubprocessResult(ok=code == 0, returncode=code, stdout=text, stderr="")
    monkeypatch.setattr(shell, "run_subprocess", run)
    monkeypatch.setattr(shell, "_shell_argv", lambda command: command)
    monkeypatch.setattr("localm.plugins.coder.verify._missing_program", lambda *a: None)
    backend = _Backend([_xml("write_file", path="a.py", content="x = 1\n"),
                        *(_xml("run_shell", command=c) for c in commands), answer])
    agent = _agent(tmp_path, backend, **kwargs)
    return agent, agent.run_task("write a.py"), backend


RED_RUN, GREEN_RUN = (1, "1 failed in 0.10s"), (0, "2 passed in 0.10s")


def test_a_red_run_through_another_program_ends_as_tests_fail(tmp_path, monkeypatch):
    agent, answer, _ = _run(tmp_path, monkeypatch, {"uv run pytest": RED_RUN},
                            "Der Test schlaegt weiterhin fehl.")
    assert not agent.last_run_ok and "[tests fail: uv run pytest (exit 1)]" in answer


def test_another_run_does_not_hide_a_red_one(tmp_path, monkeypatch):
    for name, second in (("a", {"npx jest": GREEN_RUN}), ("b", {"uv run pytest": RED_RUN})):
        folder = tmp_path / name
        folder.mkdir()
        agent, answer, _ = _run(folder, monkeypatch, {"pytest -q": RED_RUN, **second})
        assert not agent.last_run_ok and "[tests fail: " in answer


def test_the_same_runner_green_through_another_program_replaces_it(tmp_path, monkeypatch):
    agent, answer, _ = _run(tmp_path, monkeypatch, {
        "pytest -q": RED_RUN, "uv run pytest": GREEN_RUN})
    assert agent.last_run_ok and "last test run: passed" in answer


def test_a_run_that_started_no_test_leaves_the_last_one(tmp_path, monkeypatch):
    agent, answer, _ = _run(tmp_path, monkeypatch, {
        "pytest -q": GREEN_RUN, "pytest --covv": (4, _USAGE)})
    assert agent.last_run_ok and "last test run: passed" in answer


@pytest.mark.parametrize("command, text, replaces", [
    ("npx --yes pytest", "2 passed in 0.10s", True), ("uv run pytest", "all went well", False),
    ("uv run pytest --version", "pytest 9.0", False),
    ('bash -c "pytest -q | tail -5"', "1 failed in 0.10s", False)])
def test_what_clears_a_red_run(tmp_path, monkeypatch, command, text, replaces):
    from localm.plugins.coder.parser import ToolCall
    agent = _agent(tmp_path, _Backend(["Done."]))
    (tmp_path / "test_a.py").write_text("def test_a(): pass\n", encoding="utf-8")

    def ran(line, code, output):
        monkeypatch.setattr(shell, "run_subprocess", lambda *a, **k: SubprocessResult(
            ok=code == 0, returncode=code, stdout=output, stderr=""))
        agent._note_test_run(ToolCall(name="run_shell", args={"command": line}, raw="", start=0, end=0),
                             shell.tool_run_shell(tmp_path, line))
        return bool(agent._session_tests.open_reds())
    assert ran("pytest -q", 1, "FAILED test_a.py::test_a - x\n1 failed in 0.1s") is True
    assert ran(command, 0, text) is not replaces


@pytest.mark.parametrize("command, text, ok", [
    ("pytest -q & echo done", "1 failed in 0.10s", False),
    ("mvn test && pytest -q & echo %ERRORLEVEL%", "1 failed in 0.10s\n1", False),
    ("pytest -rA & echo done", "1 failed in 0.02s\n5 passed in 0.10s\ndone", True)])
def test_a_result_read_from_the_output_counts(tmp_path, monkeypatch, command, text, ok):
    agent, answer, _ = _run(tmp_path, monkeypatch, {command: (0, text)}, "Fehlt noch.")
    assert agent.last_run_ok is ok and ("[tests fail: " in answer) is not ok


def test_a_failure_the_model_was_not_shown_is_named(tmp_path, monkeypatch):
    (tmp_path / "test_old.py").write_text("def test_old(): assert 0\n", encoding="utf-8")
    lines = [f"line {i} of a long run" for i in range(3000)]
    lines[1500] = "FAILED test_old.py::test_old - assert 0"
    agent, answer, backend = _run(
        tmp_path, monkeypatch, {"pytest -q": (1, "\n".join([*lines, "1 failed, 9 passed in 9.0s"]))},
        "One test still fails, it failed before my change too.")
    assert "[tests fail: test_old in test_old.py" in answer


def test_a_green_run_tests_clears_the_red_one_before(tmp_path, monkeypatch):
    (tmp_path / "test_a.py").write_text("def test_a(): assert 0\n", encoding="utf-8")
    outcomes = [RED_RUN, GREEN_RUN]

    def run(argv, cwd, **_):
        code, text = outcomes.pop(0)
        return SubprocessResult(ok=code == 0, returncode=code,
                                stdout=text + ("\nFAILED test_a.py::test_a" if code else ""))
    monkeypatch.setattr(shell, "run_subprocess", run)
    backend = _Backend([_xml("run_tests", runner="pytest"),
                        _xml("write_file", path="a.py", content="x = 1\n"),
                        _xml("run_tests", runner="pytest"), "All done."])
    agent = _agent(tmp_path, backend)
    answer = agent.run_task("write a.py")
    assert agent._session_tests.open_reds() == []
    assert agent.last_run_ok and not outcomes and "last test run: passed" in answer


@pytest.mark.parametrize("command, outcome, tested", [
    ("python tests.py", (0, "Ran 1 test in 0.0s\n\nOK"), True),
    ("uv run pytest", GREEN_RUN, True),
    ("mytool pytest -q", GREEN_RUN, True),
    ("pytest -rA", (0, "1 failed in 0.02s\n1 passed in 0.10s"), True),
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
    assert agent._last_test_run == {"state": "failed", "detail": "exit 1"}
    assert len(agent._session_tests.open_reds()[0].names) == 60
    agent._last_test_run = None
    agent._note_test_run(call, result)
    assert agent._last_test_run is None


def test_which_background_run_becomes_the_last_run(tmp_path):
    from localm.plugins.coder.parser import ToolCall
    from localm.plugins.coder.tools import ToolResult
    agent = _agent(tmp_path, _Backend(["Done."]))

    def finished(job_id, code, text, started=2.0):
        result = ToolResult(ok=code == 0, output=f"<exit_code>{code}</exit_code>",
                            test_command="pytest -q", test_output=text, test_started=started)
        agent._note_test_run(ToolCall(name="check_shell_job", args={"job_id": job_id}, raw="",
                                      start=0, end=0), result)
        return agent._last_test_run
    red = {"state": "failed", "detail": "exit 1"}
    green = {"state": "passed", "detail": ""}
    agent._last_test_run, agent._last_test_run_at = dict(red), 3.0
    assert finished("j1", *GREEN_RUN) == red
    assert finished("j2", *GREEN_RUN, started=4.0) == green
    agent._last_test_run_at = 5.0
    assert finished("j3", *RED_RUN, started=4.5) == green
    assert finished("j4", *RED_RUN, started=6.0) == red
    agent._last_test_run, agent._last_test_run_at = green, 8.0
    agent._session_tests.runs.clear()
    assert finished("j5", *RED_RUN, started=7.0) == red
