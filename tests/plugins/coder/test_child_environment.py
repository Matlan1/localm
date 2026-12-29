# SPDX-License-Identifier: AGPL-3.0-or-later
"""No program the coder starts sees localm's own ``LOCALM_*`` variables, except
those named here."""

from __future__ import annotations

import ast
import os
import sys
from pathlib import Path

import pytest

from localm.plugins.coder import (
    predone_checks, pycheck, pyenv, syntaxcheck, toolchains, versioncheck)
from localm.plugins.coder.tools import base, diagnostics

CODER = Path(predone_checks.__file__).resolve().parent
PY = sys.executable

#: Starts that pass no environment of their own, by file and function.
INHERITS = {
    "background.py:_terminate_tree_windows": "taskkill of Windows",
    "server.py:start": "localm itself",
    "tools/base.py:_kill_tree": "taskkill of Windows",
}


def _starts():
    for path in sorted(CODER.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        functions = [n for n in ast.walk(tree)
                     if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
        for call in ast.walk(tree):
            if (isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute)
                    and isinstance(call.func.value, ast.Name)
                    and (call.func.value.id, call.func.attr) in {
                        ("subprocess", "run"), ("subprocess", "Popen"),
                        ("subprocess", "check_output"), ("subprocess", "call"),
                        ("subprocess", "check_call"), ("procs", "start")}):
                inside = [f for f in functions if f.lineno <= call.lineno <= (f.end_lineno or 0)]
                name = max(inside, key=lambda f: f.lineno).name if inside else "<module>"
                yield f"{path.relative_to(CODER).as_posix()}:{name}", call


def test_every_start_says_which_environment_it_passes():
    silent = set()
    for where, call in _starts():
        named = {k.arg for k in call.keywords}
        if "env" not in named and None not in named:
            silent.add(where)
    assert silent == set(INHERITS)


@pytest.fixture
def started(monkeypatch):
    """Whether each program started in the test could see the key."""
    monkeypatch.setenv("LOCALM_API_KEY", "made-up")
    monkeypatch.setenv("MY_TOKEN", "the user's own")
    seen: list[tuple[bool, bool]] = []
    active = [True]

    def watch(event, args):
        if active[0] and event == "subprocess.Popen":
            env = os.environ if args[3] is None else args[3]
            seen.append(("LOCALM_API_KEY" in env, "MY_TOKEN" in env))
    sys.addaudithook(watch)
    yield seen
    active[0] = False


def _checker(tmp_path):
    checker = pycheck._Checker(PY, 3)
    checker._start()
    checker.stop()


def _probe(tmp_path):
    pyenv._probe_cache.clear()
    pyenv._probe_has_pytest(PY)


@pytest.mark.parametrize("start", [
    pytest.param(lambda d: predone_checks._listed(d), id="left-over files"),
    pytest.param(lambda d: predone_checks._tool_command(d, "flake8", ["a.py"]), id="linter question"),
    pytest.param(_probe, id="pytest question"),
    pytest.param(_checker, id="python checker"),
    pytest.param(lambda d: (pycheck.stop_all(), diagnostics.run_diagnostics(d, [d / "a.py"]), pycheck.stop_all()), id="look for mistakes"),
    pytest.param(lambda d: syntaxcheck._run_formatter([PY, "-c", "pass"], ""), id="formatter"),
    pytest.param(lambda d: toolchains._run([PY, "--version"]), id="version question"),
    pytest.param(lambda d: versioncheck._run([PY, "--version"], cwd=str(d)), id="compiler"),
    pytest.param(lambda d: base.run_subprocess([PY, "--version"], d, timeout=30), id="tests and commands"),
])
def test_a_started_program_sees_the_users_variables_and_not_localms(tmp_path, monkeypatch, started, start):
    (tmp_path / "a.py").write_text("x = 1\n", encoding="utf-8")
    monkeypatch.setattr(diagnostics, "find_ruff", lambda: PY)
    monkeypatch.setattr(pyenv, "find_any_python", lambda cwd: pyenv.PythonLookup(PY))
    start(tmp_path)
    assert started and set(started) == {(False, True)}


def test_the_python_install_sees_the_users_variables_and_not_localms(tmp_path, monkeypatch, started):
    from localm import uv_tool
    monkeypatch.setattr(toolchains, "python_install_refusal", lambda: None)
    monkeypatch.setattr(toolchains, "toolchains_home", lambda: tmp_path)
    monkeypatch.setattr(uv_tool, "find_uv", lambda root: PY)
    with pytest.raises(toolchains.ToolchainError):
        toolchains.install_python("3.13")
    assert started and set(started) == {(False, True)}
