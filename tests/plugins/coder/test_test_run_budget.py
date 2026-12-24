# SPDX-License-Identifier: AGPL-3.0-or-later
"""A test run is not cut by the 30 s a quick command gets, and run_tests on a
file of one language runs that language's runner."""

import sys
import textwrap
from pathlib import Path

import pytest

from localm.plugins.coder.testrunners import TEST_IDLE_TIMEOUT_S, runs_tests
from localm.plugins.coder.tools import shell
from localm.plugins.coder.tools.base import SubprocessResult, run_subprocess


@pytest.fixture
def launches(monkeypatch):
    """Every call of run_subprocess made by the shell tools, answered with a
    finished empty run."""
    seen = []

    def fake(argv, cwd, **kwargs):
        seen.append(kwargs)
        return SubprocessResult(ok=True, returncode=0, stdout="ok\n")

    monkeypatch.setattr(shell, "run_subprocess", fake)
    return seen


@pytest.mark.parametrize("command", [
    "pytest -q",
    "cd tests && python -m pytest test_a.py",
    "python -m pytest tests/ 2>&1 | tail -20",
    "npm test",
    "cargo test --all",
    "pytest -x; echo done",
])
def test_a_shell_test_run_has_no_wall_clock_limit(launches, tmp_path, command):
    shell.tool_run_shell(tmp_path, command)
    assert launches[0]["timeout"] is None
    assert launches[0]["idle_timeout"] == TEST_IDLE_TIMEOUT_S


@pytest.mark.parametrize("command", ["ls -la", "echo pytest", "python app.py"])
def test_any_other_command_keeps_the_short_default(launches, tmp_path, command):
    shell.tool_run_shell(tmp_path, command)
    assert launches[0]["timeout"] == 30
    assert launches[0].get("idle_timeout") is None


def test_a_timeout_the_model_gave_is_honoured_for_a_test_run(launches, tmp_path):
    shell.tool_run_shell(tmp_path, "pytest -q", timeout=7)
    assert launches[0]["timeout"] == 7
    assert launches[0].get("idle_timeout") is None


def test_run_tests_has_no_wall_clock_limit(launches, tmp_path):
    (tmp_path / "test_a.py").write_text("def test_a():\n    pass\n", encoding="utf-8")
    shell.tool_run_tests(tmp_path, runner="pytest")
    assert launches[0]["timeout"] is None
    assert launches[0]["idle_timeout"] == TEST_IDLE_TIMEOUT_S


def test_a_silent_test_run_says_which_limit_stopped_it(monkeypatch, tmp_path):
    cut = SubprocessResult(ok=False, timed_out=True, idle_timed_out=True,
                           stdout="3 passed\n")
    monkeypatch.setattr(shell, "run_subprocess", lambda *a, **k: cut)
    result = shell.tool_run_shell(tmp_path, "pytest -q")
    assert result.ok is False
    assert result.output.startswith(
        f"Command timed out: no output for {TEST_IDLE_TIMEOUT_S}s")
    assert "3 passed" in result.output


def test_an_idle_cut_is_a_tool_limit_and_not_a_test_failure(monkeypatch, tmp_path):
    from localm.plugins.coder.agent.execution import read_test_run
    cut = SubprocessResult(ok=False, timed_out=True, idle_timed_out=True)
    monkeypatch.setattr(shell, "run_subprocess", lambda *a, **k: cut)
    for result in (shell.tool_run_shell(tmp_path, "pytest -q"),
                   shell.tool_run_tests(tmp_path, runner="pytest")):
        assert "not a test failure" in result.output
        assert "says nothing about your change" in result.output
    shell_run = shell.tool_run_shell(tmp_path, "pytest -q")
    assert read_test_run("run_shell", "pytest -q", shell_run)["state"] == "did not finish"


def test_the_default_cut_of_a_quick_command_names_the_default(monkeypatch, tmp_path):
    cut = SubprocessResult(ok=False, timed_out=True)
    monkeypatch.setattr(shell, "run_subprocess", lambda *a, **k: cut)
    result = shell.tool_run_shell(tmp_path, "sleep 99")
    assert result.output.startswith("Command timed out after 30s")
    assert "timeout" in result.output


@pytest.mark.parametrize("command, expected", [
    ("pytest -q", True),
    ("cd a && pytest", True),
    ("pytest | head", True),
    ("npm run test", True),
    ("echo pytest", False),
    ("ls | grep test", False),
    ("", False),
])
def test_runs_tests(command, expected):
    assert runs_tests(command) is expected


_PROGRESS = textwrap.dedent("""\
    import sys, time
    for i in range(6):
        print("tick", i, flush=True)
        time.sleep(0.4)
""")


def test_a_run_that_keeps_printing_is_not_cut_by_the_idle_limit(tmp_path):
    script = tmp_path / "progress.py"
    script.write_text(_PROGRESS, encoding="utf-8")
    result = run_subprocess([sys.executable, str(script)], tmp_path,
                            timeout=None, idle_timeout=1.5)
    assert result.timed_out is False
    assert result.returncode == 0
    assert "tick 5" in result.stdout


def test_a_run_that_goes_silent_is_cut_and_keeps_its_output(tmp_path):
    script = tmp_path / "silent.py"
    script.write_text("import time\nprint('first', flush=True)\ntime.sleep(60)\n",
                      encoding="utf-8")
    result = run_subprocess([sys.executable, str(script)], tmp_path,
                            timeout=None, idle_timeout=1.0)
    assert result.timed_out is True
    assert result.idle_timed_out is True
    assert "first" in result.stdout


def _mixed_project(tmp_path: Path) -> Path:
    (tmp_path / "package.json").write_text(
        '{"scripts": {"test": "node nothing.js"}}', encoding="utf-8")
    tests = tmp_path / "tests"
    tests.mkdir()
    (tests / "test_a.py").write_text("def test_a():\n    assert True\n",
                                     encoding="utf-8")
    return tests / "test_a.py"


def test_run_tests_on_a_python_file_uses_pytest_in_a_project_with_a_js_suite(tmp_path):
    _mixed_project(tmp_path)
    result = shell.tool_run_tests(tmp_path, path="tests/test_a.py")
    assert "<runner>" in result.output
    assert "npm" not in result.output.split("</runner>")[0]
    assert result.ok is True
    assert "1 passed" in result.output


def _python_project_with_a_js_suite(tmp_path: Path, monkeypatch) -> None:
    (tmp_path / "package.json").write_text(
        '{"scripts": {"test": "node nothing.js"}}', encoding="utf-8")
    (tmp_path / "mod.py").write_text("def value():\n    return 1\n", encoding="utf-8")
    (tmp_path / "test_mod.py").write_text(
        "import mod\ndef test_value():\n    assert mod.value() == 1\n", encoding="utf-8")
    js_first = ("js", [sys.executable, "-c", "raise SystemExit(7)"])
    monkeypatch.setattr(shell, "_detect_test", lambda cwd: js_first)


def test_run_tests_with_no_path_runs_the_language_of_the_changed_files(tmp_path, monkeypatch):
    _python_project_with_a_js_suite(tmp_path, monkeypatch)
    result = shell.tool_run_tests(tmp_path, _changed=["mod.py"])
    assert result.ok is True
    assert "1 passed" in result.output


@pytest.mark.parametrize("changed", [[], ["mod.py", "app.js"], ["notes.md"]])
def test_run_tests_with_no_path_keeps_the_projects_own_choice_otherwise(
        tmp_path, monkeypatch, changed):
    _python_project_with_a_js_suite(tmp_path, monkeypatch)
    result = shell.tool_run_tests(tmp_path, _changed=changed)
    assert result.ok is False
    assert "exit 7" in result.output


_BUSY_CHILD = textwrap.dedent("""
    import subprocess, sys
    burn = "import time\\nend = time.time() + 3\\nwhile time.time() < end:\\n    pass"
    subprocess.run([sys.executable, "-c", burn])
""")


def test_a_silent_run_whose_process_tree_is_using_cpu_is_not_cut(tmp_path, monkeypatch):
    from localm.plugins.coder.tools import base
    monkeypatch.setattr(base, "_CPU_SAMPLE_SECONDS", 0.25)
    script = tmp_path / "busy.py"
    script.write_text(_BUSY_CHILD, encoding="utf-8")
    result = run_subprocess([sys.executable, str(script)], tmp_path,
                            timeout=None, idle_timeout=1.0)
    assert result.timed_out is False
    assert result.returncode == 0
    assert result.stdout == ""


def test_a_piped_test_run_that_prints_nothing_until_the_end_is_not_cut(tmp_path, monkeypatch):
    from localm.plugins.coder.tools import base
    monkeypatch.setattr(base, "_CPU_SAMPLE_SECONDS", 0.25)
    script = tmp_path / "busy.py"
    script.write_text(_BUSY_CHILD + "print('done')\n", encoding="utf-8")
    command = f'"{Path(sys.executable).as_posix()}" "{script.as_posix()}" | "{Path(sys.executable).as_posix()}" -c "import sys; print(sys.stdin.read().upper())"'
    result = run_subprocess(command, tmp_path, timeout=None, shell_wrap=True, idle_timeout=1.0)
    assert result.timed_out is False
    assert "DONE" in result.stdout


def _cut_run(monkeypatch):
    from localm.plugins.coder.tools import base
    monkeypatch.setattr(base, "run_subprocess", lambda *a, **k: SubprocessResult(
        ok=False, timed_out=True, idle_timed_out=True, stdout="collecting\n"))


def test_a_cut_session_test_run_is_unfinished_and_not_failed(tmp_path, monkeypatch):
    from localm.plugins.coder.session_tests import run_session_tests, unfinished_feedback
    (tmp_path / "test_a.py").write_text("def test_a():\n    pass\n", encoding="utf-8")
    _cut_run(monkeypatch)
    outcome = run_session_tests(tmp_path, ["test_a.py"])
    assert outcome.state == "unfinished"
    text = unfinished_feedback(outcome)
    assert "limit of the tool and not a test failure" in text
    assert "they fail" not in text


def test_a_cut_pre_done_run_tells_the_model_it_is_a_tool_limit(tmp_path, monkeypatch):
    from tests.plugins.coder.test_session_test_gate import _call, _make_agent, _run
    (tmp_path / "test_a.py").write_text("def test_a():\n    pass\n", encoding="utf-8")
    monkeypatch.setattr("localm.plugins.coder.hook_trust.project_trusted", lambda cwd: True)
    _cut_run(monkeypatch)
    agent = _make_agent(tmp_path)
    result, used = _run(agent, "add a test", [
        _call("write_file", path="test_a.py", content="def test_a():\n    assert True\n"),
        "Done.",
    ], then="I could not verify it.")
    assert used == 3
    assert "[the tests did not finish: stopped after " in result and "[tests fail" not in result
    assert agent._last_run_ok is False
    assert "session tests did not finish" in result
    assert "limit of the tool and not a test failure" in str(agent._messages)
