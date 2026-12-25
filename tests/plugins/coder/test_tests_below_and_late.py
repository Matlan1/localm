# SPDX-License-Identifier: AGPL-3.0-or-later
"""Tests of a package in a folder below, a slow background test run, and the files a repository
inside the project ignores."""
from __future__ import annotations

import json
import shutil
import subprocess
import time

import pytest

from localm.plugins.coder.parser import ToolCall
from localm.plugins.coder.project_checks import folder_checks
from localm.plugins.coder.session_tests import SessionTests, files_state, run_session_tests
from localm.plugins.coder.tools import shell
from localm.plugins.coder.tools.base import SubprocessResult, ToolResult
from tests.plugins.coder.test_run_end import _PY, _PYTEST, _RIGHT, _go, _put, _write, _xml


_NODE_RED = ("\u2716 adds (1.2ms)\n\u2139 tests 1\n\u2139 pass 0\n\u2139 fail 1\n\n\u2716 failing tests:\n\ntest at calc.test.js:4:1\n"
             "\u2716 adds (1.2ms)\n  AssertionError [ERR_ASSERTION]: 2 !== 3\n")


def _package(folder, script):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "package.json").write_text(json.dumps({"scripts": {"test": script}} if script else {}), encoding="utf-8")


# --------------------------------------------------------------------------- #
#  A package in a folder below                                                 #
# --------------------------------------------------------------------------- #

@pytest.fixture
def started(monkeypatch):
    """Every program run_session_tests starts, as (folder, command); each ends green."""
    seen = []

    def _run(cmd, cwd, **_kwargs):
        seen.append((cwd, cmd))
        return SubprocessResult(ok=True, returncode=0, stderr="", stdout="".join(
            f"\u2714 {word} (1.2ms)\n" for word in cmd if ".test." in word) + "\u2139 tests 1\n\u2139 pass 1\n\u2139 fail 0\n")
    monkeypatch.setattr(shell, "_launch_form", lambda cmd: cmd)
    monkeypatch.setattr("localm.plugins.coder.tools.base.run_subprocess", _run)
    return seen


def test_each_package_runs_its_own_tests_in_its_own_folder(tmp_path, started):
    for folder in (tmp_path, tmp_path / "packages/a", tmp_path / "packages/b"):
        _package(folder, "node --test")
    files = ["top.test.js", "packages/a/calc.test.js", "packages/a/deep/x.test.js", "packages/b/calc.test.js"]
    _put(tmp_path, *files)
    run = run_session_tests(tmp_path, files)
    assert run.state == "passed" and run.unrun == []
    named = [(folder.relative_to(tmp_path).as_posix(), word) for folder, cmd in started for word in cmd if ".test." in word]
    assert named == [(".", "top.test.js"), ("packages/a", "calc.test.js"), ("packages/a", "deep/x.test.js"), ("packages/b", "calc.test.js")]


def test_a_package_without_a_test_script_is_named_as_not_run(tmp_path, started):
    _package(tmp_path, "node --test")
    _package(tmp_path / "web", None)
    _put(tmp_path, "a.test.js", "web/b.test.js")
    run = run_session_tests(tmp_path, ["a.test.js", "web/b.test.js"])
    assert run.unrun == ["web/b.test.js"] and "the project has no npm test script" in run.output
    assert {folder for folder, _cmd in started} == {tmp_path}


@pytest.mark.parametrize("lock, manager", [(None, "npm"), (".", "yarn"), ("web", "yarn")])
def test_a_package_uses_the_package_manager_of_its_project(tmp_path, started, lock, manager):
    _package(tmp_path / "web", "node --test")
    _put(tmp_path, "web/b.test.js")
    if lock:
        _put(tmp_path / lock, "yarn.lock")
    run_session_tests(tmp_path, ["web/b.test.js"])
    assert manager in str(started[0][1][0])


@pytest.mark.skipif(not (shutil.which("node") and shutil.which("npm")), reason="needs node and npm")
@pytest.mark.parametrize("sign, end, note", [("+", "finished", "[tests pass]"), ("*", "tests fail", "[tests fail: ")])
def test_a_change_in_a_package_is_tested_there(tmp_path, sign, end, note):
    _package(tmp_path, "node -e \"require('fs').writeFileSync('top.txt', 'x')\"")
    _package(tmp_path / "packages/a", "node --test")
    (tmp_path / "packages/a/calc.test.js").write_text(
        "const { add } = require('./calc.js');\nconst test = require('node:test');\nconst assert = require('node:assert');\n"
        "test('adds', () => assert.equal(add(1, 2), 3));\n", encoding="utf-8")
    code = "exports.add = (a, b) => a {} b;\n"
    (tmp_path / "packages/a/calc.js").write_text(code.format("-"), encoding="utf-8")
    agent, answer, _backend = _go(tmp_path, [_xml("read_file", path="packages/a/calc.js"),
                                             _write(code.format(sign), "packages/a/calc.js"), *["Done."] * 6],
                                  "fix add in packages/a/calc.js", {"calc.py": _RIGHT})
    assert agent._run_end.end == end and note in answer
    assert not (tmp_path / "top.txt").exists(), "the script of the top folder is not the one of the package"


def test_a_package_that_passes_now_is_red_no_more(tmp_path, monkeypatch):
    files = ["packages/a/calc.test.js", "packages/b/calc.test.js"]
    for folder in ("packages/a", "packages/b"):
        _package(tmp_path / folder, "node --test")
    _put(tmp_path, *files)
    red = {"packages/a", "packages/b"}

    def _run(_cmd, cwd, **_kwargs):
        bad = cwd.relative_to(tmp_path).as_posix() in red
        return SubprocessResult(ok=not bad, returncode=int(bad), stderr="",
                                stdout=_NODE_RED if bad else "calc.test.js\n\u2139 pass 1\n\u2139 fail 0")
    monkeypatch.setattr(shell, "_launch_form", lambda cmd: cmd)
    monkeypatch.setattr("localm.plugins.coder.tools.base.run_subprocess", _run)
    store = SessionTests(tmp_path)
    store.reset()
    store.begin()
    store.settle(run_session_tests(tmp_path, files))
    assert sorted(run.label() for run in store.open_reds()) == [f"adds in {file}" for file in files]
    red.remove("packages/b")
    store.settle(run_session_tests(tmp_path, files))
    assert [run.label() for run in store.open_reds()] == ["adds in packages/a/calc.test.js"]


def test_the_question_about_the_checks_names_the_script_of_a_package(tmp_path):
    _put(tmp_path, "test_a.py", "web/b.test.js")
    assert not any("npm" in name for name in folder_checks(tmp_path, None))
    _package(tmp_path / "web", "node --test")
    _package(tmp_path / "app/ui", "node --test")
    _put(tmp_path, "app/ui/c.test.js")
    assert {"npm test in web", "npm test in app/ui"} <= set(folder_checks(tmp_path, None))


@pytest.mark.parametrize("needs, there, runs", [
    ({}, None, True), ({"vitest": "1"}, None, False), ({"vitest": "1"}, "vendor/x/node_modules", True),
    ({"vitest": "1"}, "node_modules", True)])
def test_a_package_whose_packages_are_not_installed_is_not_red(tmp_path, started, needs, there, runs):
    _put(tmp_path, "vendor/x/u.test.js")
    (tmp_path / "vendor/x/package.json").write_text(
        json.dumps({"scripts": {"test": "vitest"}, "devDependencies": needs}), encoding="utf-8")
    if there:
        (tmp_path / there).mkdir()
    run = run_session_tests(tmp_path, ["vendor/x/u.test.js"])
    assert bool(started) is runs and ("vitest is not installed" in run.output) is not runs
    assert run.state != "failed" and run.missing == ([] if runs else ["vitest"])


@pytest.mark.skipif(not (shutil.which("node") and shutil.which("npm")), reason="needs node and npm")
def test_the_last_line_names_what_a_package_misses(tmp_path):
    code = "exports.add = (a, b) => a {} b;\n"
    for name, script, needs in (("a", "node --test", {}), ("b", "vitest run", {"other": "1", "vitest": "1"})):
        _put(tmp_path, f"packages/{name}/calc.js")
        (tmp_path / f"packages/{name}/package.json").write_text(
            json.dumps({"scripts": {"test": script}, "devDependencies": needs}), encoding="utf-8")
        (tmp_path / f"packages/{name}/calc.test.js").write_text(
            "const { add } = require('./calc.js');\nrequire('node:test')('adds', () => require('node:assert').equal(add(1, 2), 3));\n",
            encoding="utf-8")
    both = [f"packages/{name}/calc.js" for name in "ab"]
    agent, answer, _backend = _go(tmp_path, [*(_xml("read_file", path=p) for p in both),
                                             *(_write(code.format("+"), p) for p in both), *["Done."] * 6],
                                  "fix add in packages/a and packages/b", {"calc.py": _RIGHT})
    assert agent.last_run_ok and "[not tested: vitest (packages/b) is not installed]" in answer


# --------------------------------------------------------------------------- #
#  A slow background run                                                       #
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("seconds, why", [(200.0, "it takes 3 minutes"), (5.0, "")])
def test_a_background_run_keeps_its_own_time(tmp_path, seconds, why):
    agent, _answer, _backend = _go(tmp_path, ["Done."], "what does calc.py do?")
    result = ToolResult(ok=False, output="<exit_code>1</exit_code>", test_output="FAILED test_calc.py::test_add\n1 failed in 0.1s",
                        test_command=_PYTEST, test_started=1.0, test_took=seconds)
    agent._note_test_run(ToolCall("check_shell_job", {"job_id": "j1"}, "", 0, 0), result, took=0.5)
    (run,) = agent._session_tests.runs.values()
    assert run.state == "failed" and run.took == seconds
    ran = []
    agent._execute_tool = lambda call, _interactive: ran.append(call.name)
    agent._repeat_test_run(run, False)
    assert run.why.startswith(why or "it gave no result") and ran == ([] if why else ["run_shell"])


def test_a_finished_job_tells_how_long_it_ran(tmp_path):
    from localm.plugins.coder.background import get_registry
    agent, _answer, _backend = _go(tmp_path, ["Done."], "what does calc.py do?")
    command = f'"{_PY}" -c "import time; time.sleep(1.5)"'
    started = agent._execute_tool(ToolCall("run_shell_background", {"command": command}, "", 0, 0), False)
    (job,) = [j["id"] for j in get_registry().list_status(owner=agent.job_owner)]
    try:
        assert started.ok
        for _ in range(300):
            if get_registry().get(job).state != "running":
                break
            time.sleep(0.1)
        checked = agent._execute_tool(ToolCall("check_shell_job", {"job_id": job}, "", 0, 0), False)
        assert 1.4 < checked.test_took < 30
    finally:
        get_registry().release(agent.job_owner)


# --------------------------------------------------------------------------- #
#  A repository inside the project                                             #
# --------------------------------------------------------------------------- #

def _repo(folder, ignored):
    folder.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init", "-q"], cwd=folder, check=True)
    (folder / ".gitignore").write_text(ignored, encoding="utf-8")


@pytest.mark.parametrize("outer", [True, False])
def test_what_an_inner_repository_ignores_is_no_change(tmp_path, outer):
    if outer:
        _repo(tmp_path, "top.json\n")
    _repo(tmp_path / "pkg", "out/\n")
    _put(tmp_path, "top.json", "pkg/out/r.json", "pkg/kept.json", "other/out/r.json")
    found = set(files_state(tmp_path))
    assert {"pkg/kept.json", "other/out/r.json"} <= found and "pkg/out/r.json" not in found
    assert ("top.json" in found) is not outer


def test_a_run_that_writes_an_ignored_file_there_still_passes(tmp_path):
    _repo(tmp_path, "nothing\n")
    _repo(tmp_path / "pkg", "out/\n")
    (tmp_path / "pkg/out").mkdir()
    test = ("import json\nfrom calc import add\n\n\ndef test_add():\n    json.dump(1, open('pkg/out/r.json', 'w'))\n"
            "    assert add(1, 2) == 3\n")
    agent, answer, _backend = _go(tmp_path, [_write(_RIGHT), _xml("run_tests", runner="pytest"), "Fixed."],
                                  files={"calc.py": "def add(a, b):\n    return a - b\n", "test_calc.py": test})
    assert "[tests pass]" in answer and agent.last_run_ok
