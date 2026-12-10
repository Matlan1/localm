# SPDX-License-Identifier: AGPL-3.0-or-later
"""run_tests runs a unittest project, and "no tests found" next to test files is
a failure; a multi-line ``python -c`` runs instead of being refused.

Every run starts the real interpreter on a real project folder."""

from __future__ import annotations

import sys

import pytest

from localm.plugins.coder import pyenv
from localm.plugins.coder.tools import shell as shell_mod
from localm.plugins.coder.tools.shell import (
    _dash_c_words,
    _detect_test_runner,
    _python_dash_c_argv,
    tool_run_shell,
    tool_run_shell_background,
    tool_run_tests,
)

_WIN = sys.platform == "win32"

_UNITTEST_SRC = (
    "import unittest\n"
    "class T(unittest.TestCase):\n"
    "    def test_ok(self):\n"
    "        self.assertEqual(1 + 1, {sum})\n"
    "if __name__ == '__main__':\n"
    "    unittest.main()\n")


@pytest.fixture
def python_only(monkeypatch):
    """The project's python is this interpreter, with no pytest anywhere."""
    monkeypatch.setattr(pyenv, "_path_interpreters", lambda cwd: [sys.executable])
    monkeypatch.setattr(pyenv, "_probe_has_pytest", lambda exe: False)
    monkeypatch.setattr(pyenv, "_own_interpreter_has_pytest", lambda: False)


@pytest.fixture
def python_with_pytest(monkeypatch):
    monkeypatch.setattr(pyenv, "_path_interpreters", lambda cwd: [sys.executable])
    monkeypatch.setattr(pyenv, "_probe_has_pytest", lambda exe: True)


def test_a_unittest_project_runs_and_reports_pass(tmp_path, python_only):
    (tmp_path / "tests.py").write_text(_UNITTEST_SRC.format(sum=2))
    result = tool_run_tests(tmp_path)
    assert result.ok, result.output
    assert "<runner>unittest</runner>" in result.output
    assert "<status>passed</status>" in result.output
    assert "Ran 1 test" in result.output


def test_a_failing_unittest_project_reports_failure(tmp_path, python_only):
    (tmp_path / "tests.py").write_text(_UNITTEST_SRC.format(sum=3))
    result = tool_run_tests(tmp_path)
    assert not result.ok
    assert "failed (exit 1)" in result.output
    assert "AssertionError" in result.output


def test_tests_py_runs_under_unittest_even_when_pytest_is_installed(
        tmp_path, python_with_pytest):
    (tmp_path / "tests.py").write_text(_UNITTEST_SRC.format(sum=2))
    assert _detect_test_runner(tmp_path)[1:3] == ["-m", "unittest"]
    result = tool_run_tests(tmp_path)
    assert result.ok, result.output
    assert "Ran 1 test" in result.output


def test_unittest_runs_one_file_by_path(tmp_path, python_only):
    (tmp_path / "tests.py").write_text(_UNITTEST_SRC.format(sum=2))
    result = tool_run_tests(tmp_path, path="tests.py")
    assert result.ok, result.output
    assert "Ran 1 test" in result.output


def test_explicit_unittest_runner(tmp_path, python_only):
    (tmp_path / "test_a.py").write_text(_UNITTEST_SRC.format(sum=2))
    result = tool_run_tests(tmp_path, runner="unittest")
    assert result.ok, result.output
    assert "<runner>unittest</runner>" in result.output


def test_test_files_that_collect_nothing_are_not_ok(tmp_path, python_with_pytest):
    """A pytest project whose only test file has no test in it: exit 5."""
    (tmp_path / "pytest.ini").write_text("[pytest]\n")
    (tmp_path / "test_a.py").write_text("x = 1\n")
    result = tool_run_tests(tmp_path)
    assert not result.ok
    assert "<status>no tests found</status>" in result.output
    assert "test_a.py" in result.output


def test_a_project_with_no_test_files_keeps_no_tests_found_ok(
        tmp_path, python_with_pytest):
    (tmp_path / "pyproject.toml").write_text('[project]\nname = "x"\n')
    result = tool_run_tests(tmp_path)
    assert result.ok
    assert "<status>no tests found</status>" in result.output
    assert result.tests_ran is False
    assert "checked nothing" in result.output and "run_shell" in result.output


def test_test_underscore_files_keep_pytest(tmp_path, python_with_pytest):
    (tmp_path / "test_a.py").write_text(_UNITTEST_SRC.format(sum=2))
    cmd = _detect_test_runner(tmp_path)
    assert cmd[1:3] == ["-m", "pytest"]
    result = tool_run_tests(tmp_path)
    assert result.ok, result.output
    assert "<runner>pytest</runner>" in result.output


def test_pytest_import_keeps_pytest_for_tests_py(tmp_path, python_with_pytest):
    (tmp_path / "tests.py").write_text("import pytest\n\ndef test_a():\n    assert True\n")
    assert _detect_test_runner(tmp_path)[1:3] == ["-m", "pytest"]


def test_test_underscore_files_without_pytest_fall_back_to_unittest(
        tmp_path, python_only):
    (tmp_path / "test_a.py").write_text(_UNITTEST_SRC.format(sum=2))
    result = tool_run_tests(tmp_path)
    assert result.ok, result.output
    assert "<runner>unittest</runner>" in result.output


def test_no_python_for_unittest_says_so_and_runs_nothing(tmp_path, monkeypatch):
    monkeypatch.setattr(pyenv, "_path_interpreters", lambda cwd: [])
    monkeypatch.setattr(pyenv, "_own_interpreter_has_pytest", lambda: False)
    called = []
    monkeypatch.setattr(shell_mod, "run_subprocess",
                        lambda *a, **k: called.append(a))
    result = tool_run_tests(tmp_path, runner="unittest")
    assert not result.ok
    assert "No Python interpreter" in result.output
    assert called == []


# --------------------------------------------------------------------------- #
#  Multi-line python -c                                                       #
# --------------------------------------------------------------------------- #

_CODE = 'import sys\nprint("hi " + str(1 + 1))\nprint(sys.argv[1:])'


@pytest.mark.skipif(not _WIN, reason="the cmd.exe line-break refusal exists only on Windows")
@pytest.mark.parametrize("command", [
    'python -c "import sys\nprint(\\"hi\\")"',
    "python -c 'import sys\nprint(\"hi\")'",
    'python -c "import sys\nprint(\\"hi\\")" 2>&1',
    'python -c "import sys\r\nprint(\\"hi\\")"',
])
def test_a_multi_line_python_dash_c_runs_as_written(tmp_path, command):
    result = tool_run_shell(tmp_path, command, timeout=30)
    assert result.ok, result.output
    assert "hi" in result.output
    assert list(tmp_path.iterdir()) == []


@pytest.mark.skipif(not _WIN, reason="the cmd.exe line-break refusal exists only on Windows")
def test_multi_line_python_dash_c_passes_arguments_and_escaped_quotes(tmp_path):
    code = 'import sys\nprint(\\"a b\\", sys.argv[1:])'
    result = tool_run_shell(tmp_path, f'python -c "{code}" x "y z"', timeout=30)
    assert result.ok, result.output
    assert "a b ['x', 'y z']" in result.output


@pytest.mark.skipif(not _WIN, reason="the cmd.exe line-break refusal exists only on Windows")
def test_multi_line_python_dash_c_runs_in_the_background_too(tmp_path):
    from localm.plugins.coder.background import get_registry, reset_registry
    reset_registry()
    try:
        started = tool_run_shell_background(
            tmp_path, 'python -c "print(1)\nprint(\\"bg\\")"')
        assert started.ok, started.output
        job = get_registry().get(started.output.split("<job>")[1].split("</job>")[0])
        import time
        deadline = time.time() + 30
        while time.time() < deadline and "bg" not in job.output()[0]:
            time.sleep(0.1)
        assert "bg" in job.output()[0]
    finally:
        reset_registry()


@pytest.mark.skipif(not _WIN, reason="the cmd.exe line-break refusal exists only on Windows")
@pytest.mark.parametrize("command", [
    'python -c "import os\nprint(1)" > out.txt',
    'python -c "import os\nprint(1)" | more',
    'python -c "import os\nprint(1)" & echo x',
    'python -c "import os\nprint(\\"x\\")" ^& echo x',
    'python -c "import os\nprint(\\"1)',
])
def test_other_multi_line_quoted_commands_are_still_refused(tmp_path, command):
    result = tool_run_shell(tmp_path, command, timeout=30)
    assert not result.ok
    assert "line break inside quotes" in result.output
    assert list(tmp_path.iterdir()) == []


def test_dash_c_words_follow_the_windows_command_line_rules():
    assert _dash_c_words('a "b c" \'d e\' f\\"g') == [
        ("a", False), ("b c", True), ("d e", True), ('f"g', False)]
    assert _dash_c_words('"a\\\\" b') == [("a\\", True), ("b", False)]
    assert _dash_c_words('a & b') is None
    assert _dash_c_words('"open') is None


@pytest.mark.skipif(not _WIN, reason="the cmd.exe line-break refusal exists only on Windows")
def test_the_data_guard_still_judges_the_written_command(tmp_path, monkeypatch):
    """The rewritten launch changes only how the process starts: the guards and
    the confirmation read the text the model wrote."""
    from localm.plugins.coder.agent import Agent
    from localm.plugins.coder.parser import ToolCall

    class _Backend:
        model_id = "stub-model"
        native_tools = False

        def set_tools(self, defs):
            pass

    home = tmp_path / "home"
    home.mkdir()
    (home / "auth.key").write_text("SECRET-OWNER-KEY", encoding="utf-8")
    monkeypatch.setenv("LOCALM_HOME", str(home))
    import localm.config as cfg
    monkeypatch.setattr(cfg, "HOME_DIR", home)
    proj = tmp_path / "proj"
    proj.mkdir()
    key = str(home / "auth.key")
    command = ('python -c "import sys\nprint(open(sys.argv[1]).read())" '
               f'"{key}"')
    assert shell_mod.executed_forms(command) == [command]
    agent = Agent(_Backend(), cwd=proj, auto_approve=True, always_confirm=set())
    call = ToolCall(name="run_shell", args={"command": command}, raw="", start=0, end=0)
    assert agent._data_guard_verdict(call)
    result = agent._execute_tool(call, interactive=False)
    assert not result.ok
    assert "SECRET-OWNER-KEY" not in result.output


def test_python_dash_c_argv_shape(monkeypatch):
    monkeypatch.setattr(shell_mod.sys, "platform", "win32")
    monkeypatch.setattr(shell_mod, "resolve_runner", lambda n: "C:/py/" + n)
    assert _python_dash_c_argv('python -u -c "a\nb" x') == [
        "C:/py/python", "-u", "-c", "a\nb", "x"]
    assert _python_dash_c_argv('python -c "a\nb" 2>&1') == [
        "C:/py/python", "-c", "a\nb"]
    assert _python_dash_c_argv('git log "a\nb"') is None
    assert _python_dash_c_argv('python script.py "a\nb"') is None
    assert _python_dash_c_argv('python -c') is None
    monkeypatch.setattr(shell_mod, "resolve_runner", lambda n: None)
    assert _python_dash_c_argv('python -c "a\nb"') is None
    monkeypatch.setattr(shell_mod.sys, "platform", "linux")
    assert _python_dash_c_argv('python -c "a\nb"') is None


@pytest.mark.parametrize("command", ['"a"&echo X', '"x">out.txt', '"a"|b', '"a"^b'])
def test_syntax_after_a_quoted_segment_is_still_syntax(command):
    assert _dash_c_words(command) is None


@pytest.mark.skipif(not _WIN, reason="python.bat shims are a Windows thing")
def test_a_batch_python_shim_is_never_given_the_code(tmp_path, monkeypatch):
    shim = tmp_path / "python.bat"
    shim.write_text("@echo shim ran\r\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PATH", str(tmp_path))
    command = 'python -c "print(\\"&echo INJECTED&\\")\nprint(2)"'
    assert _python_dash_c_argv(command) is None
    result = tool_run_shell(tmp_path, command, timeout=30)
    assert not result.ok
    assert "INJECTED" not in result.output


def test_a_filter_that_deselects_everything_says_so(tmp_path, python_with_pytest):
    (tmp_path / "pytest.ini").write_text("[pytest]\n")
    (tmp_path / "test_a.py").write_text("def test_a():\n    assert True\n")
    result = tool_run_tests(tmp_path, extra_args="-k nomatch")
    assert not result.ok
    assert "deselected every test" in result.output
    assert "collected none" not in result.output


def test_pytest_style_tests_without_pytest_keep_the_install_hint(tmp_path, python_only):
    (tmp_path / "test_a.py").write_text("def test_a():\n    assert True\n")
    result = tool_run_tests(tmp_path, runner="unittest")
    assert not result.ok
    assert "pip install pytest" in result.output
    assert "runner=unittest" not in result.output


def test_unittest_path_is_resolved_against_the_project(tmp_path, python_only):
    sub = tmp_path / "sub"
    sub.mkdir()
    (sub / "tests.py").write_text(_UNITTEST_SRC.format(sum=2))
    for path in ("sub/tests.py", str(sub / "tests.py"), "sub/../sub/tests.py"):
        result = tool_run_tests(tmp_path, runner="unittest", path=path)
        assert result.ok, (path, result.output)
        assert "Ran 1 test" in result.output


def test_unittest_path_outside_the_project_is_refused(tmp_path, python_only):
    project = tmp_path / "proj"
    project.mkdir()
    (project / "tests.py").write_text(_UNITTEST_SRC.format(sum=2))
    (tmp_path / "other.py").write_text("x = 1\n")
    for path in (str(tmp_path / "other.py"), "../other.py"):
        result = tool_run_tests(project, runner="unittest", path=path)
        assert not result.ok
        assert "outside the project folder" in result.output
