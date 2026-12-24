# SPDX-License-Identifier: AGPL-3.0-or-later
"""What a run of make, rspec, phpunit or npm proves about a changed file, which
checks a project gets, and how they are called in the question to the person."""

from __future__ import annotations

import itertools
import json

import pytest

from localm.plugins.coder import predone_checks, project_checks, review_guard, verify
from localm.plugins.coder.parser import ToolCall
from localm.plugins.coder.tools import shell
from localm.plugins.coder.tools.base import SubprocessResult
from tests.plugins.coder.test_loose_call_format import _agent, _Backend

_DONE = "cc -o t a.c\n./t\nall good\n"
_IDLE = "make: 'test' is up to date.\n"


class _Project:
    """An agent in a folder with one changed file, whose commands print what the
    test gives them."""

    def __init__(self, folder, monkeypatch, file, **files):
        self.folder, self.file, self.monkeypatch = folder, file, monkeypatch
        for name, text in {file: "old", **files}.items():
            (folder / name).write_text(text)
        monkeypatch.setattr(shell, "resolve_tool", lambda name, project=None: f"/bin/{name}")
        self.agent = _agent(folder, _Backend([]))
        self.tests = self.agent._session_tests
        self.tests.begin()
        self.texts = itertools.count()
        self.change()

    def change(self):
        (self.folder / self.file).write_text(f"changed for the {next(self.texts)}. time")

    def run(self, output, code=0, **args):
        """Run ``run_shell`` with a *command* or ``run_tests`` without one."""
        self.monkeypatch.setattr(shell, "run_subprocess", lambda argv, cwd, **kwargs: SubprocessResult(
            ok=code == 0, returncode=code, stdout=output, stderr=""))
        tool = "run_shell" if "command" in args else "run_tests"
        result = (shell.tool_run_shell if "command" in args else shell.tool_run_tests)(self.folder, **args)
        self.agent._note_test_run(ToolCall(tool, args, "", 0, 0), result)
        return result

    def proven(self) -> bool:
        self.tests.look()
        return self.tests.passes()


@pytest.fixture
def c_project(tmp_path, monkeypatch):
    return _Project(tmp_path, monkeypatch, "a.c", Makefile="test:\n\t./t\n")


_WAYS = [{}, {"command": "make test"}, {"command": "mingw32-make -s test"}, {"command": "make -j 4 test"},
         {"extra_args": "-s"}]


@pytest.mark.parametrize("args", _WAYS)
def test_a_green_make_run_proves_the_change(c_project, args):
    assert not c_project.proven()
    assert c_project.run(_DONE, **args).ok
    assert c_project.proven()
    c_project.change()
    assert not c_project.proven()


@pytest.mark.parametrize("red, green", [
    *itertools.product(_WAYS, repeat=2), *(({"command": c}, {}) for c in ("(make  test)", "make clean test 2>&1"))])
def test_a_green_make_run_takes_back_the_red_one(c_project, red, green):
    c_project.run("t: failed\nmake: *** [test] Error 1\n", code=2, **red)
    assert c_project.tests.open_reds()
    c_project.change()
    c_project.run(_DONE, **green)
    assert not c_project.tests.open_reds() and c_project.proven()


@pytest.mark.parametrize("args, output", [
    ({}, _IDLE), ({"command": "make test"}, _IDLE), ({"extra_args": "-n"}, "./t\n"),
    ({"extra_args": "-Bn"}, "./t\n"), ({"command": "make -n test"}, "./t\n"),
    ({"command": "make -Bn test"}, "./t\n"), ({"command": "make -s test"}, ""),
    ({"command": "make test"}, "./t\nmake: [Makefile:2: test] Error 1 (ignored)\n"),
    ({}, "./t\nmake: [Makefile:2: test] Error 1 (ignored)\n"),
    ({"command": "make test"}, "==== 1 failed, 2 passed in 0.10s ====\n"),
    ({}, "==== 1 failed, 2 passed in 0.10s ====\n"), ({"command": "make -i test"}, "./t\n"),
    ({"command": "make -v test"}, "GNU Make 4.4.1\n")])
def test_a_make_run_that_shows_no_passed_test_proves_nothing(c_project, args, output):
    c_project.run(output, **args)
    assert not c_project.proven()
    assert not c_project.tests.last_run or c_project.tests.last_run[0] != "passed"


@pytest.mark.parametrize("args", [{}, {"command": "make test"}, {"extra_args": "-n"}])
def test_a_doubtful_run_is_called_passed_nowhere(c_project, args):
    result = c_project.run("./t\nmake: [Makefile:2: test] Error 1 (ignored)\n", **args)
    assert result.ok and result.tests_state == "unsure" and not result.tests_ran
    assert result.why == {"code": "tests_unclear"} and not result.outcome
    assert "does not show that all tests passed: " in result.shown and "Read the output" not in result.shown
    assert "does not show that all tests passed" in result.output and "<status>passed" not in result.output
    assert c_project.agent._last_test_run["state"] == c_project.tests.last_run[0] == "unknown"


@pytest.mark.parametrize("command", [
    'make test ARGS="-q -v -s"', 'make test CFLAGS="-O2 -pipe -g"', "make test TESTS='-n -i'"])
def test_words_inside_a_quoted_value_are_no_options_of_make(c_project, command):
    c_project.run(_DONE, command=command)
    assert c_project.tests.last_run[0] == "passed"


@pytest.mark.parametrize("command", ["just test -v", "just test tests/test_a.py -v"])
def test_the_options_of_make_are_not_those_of_just(c_project, command):
    result = c_project.run("python -m pytest\n==== 3 passed in 0.10s ====\n", command=command)
    assert c_project.tests.last_run[0] == "passed" and not result.tests_state


def test_a_failure_behind_the_test_script_fails_run_tests(tmp_path, monkeypatch):
    project = _Project(tmp_path, monkeypatch, "a.js", **{"package.json": '{"scripts": {"test": "jest || true"}}'})
    result = project.run("Tests:       1 failed, 2 passed, 3 total\n")
    assert not result.ok and result.summary.startswith("tests failed") and project.tests.open_reds()


@pytest.mark.parametrize("red, green", [
    ("make test", "make check"), ("make -C a test", "make -C b test"), ("make -f a.mk test", "make test"),
    ('make -C "my app" test', 'make -C "my lib" test'), ("make test e2e", "make test"),
    ("docker exec app make test", "make test"), ("make test V=1", "make test"),
    ("export SUITE=integration && make test", "make test"), ("set X=1&& make test", "make test"),
    ("mkdir -p b && cd b && make test", "make test"), ("make deps && pushd b && make test", "make test"),
    ('export S="a" && make test', "make test"), ('export S="a" && make test', 'export S="b" && make test'),
    ("export S=a && make test", "export S=b && make test"), ('make test ARGS="-s a"', 'make test ARGS="a"')])
def test_another_target_or_folder_takes_no_red_run_back(c_project, red, green):
    c_project.run("t: failed\nmake: *** [test] Error 1\n", code=2, command=red)
    c_project.run(_DONE, command=green)
    assert c_project.tests.open_reds() and not c_project.proven()


def test_a_folder_of_make_is_the_same_however_it_is_written(c_project):
    ways = ["make -C a test", "make test -C a", "make -Ca test", "make -C ./a test", "make --directory=a test",
            "make --directory a -j4 test"]
    for red, green in zip(ways, ways[1:] + ways[:1], strict=True):
        c_project.run("t: failed\n", code=2, command=red)
        assert c_project.tests.open_reds()
        c_project.run(_DONE, command=green)
        assert not c_project.tests.open_reds(), (red, green)


def test_a_red_run_of_a_part_stays_until_that_part_is_green(c_project):
    for part in ("a", "b"):
        (c_project.folder / part).mkdir()
        (c_project.folder / part / "Makefile").write_text("check:\n\t./t\n")
    c_project.run("t: failed\n", code=2, path="a")
    for args, left in (({}, 1), ({"path": "b"}, 1), ({"path": "./a"}, 0)):
        c_project.run(_DONE, **args)
        assert len(c_project.tests.open_reds()) == left, args


def test_a_build_before_the_tests_changes_nothing(tmp_path, monkeypatch):
    project = _Project(tmp_path, monkeypatch, "a.py")
    project.run("==== 3 passed in 0.10s ====\n", command="make build && pytest")
    assert project.tests.last_run[0] == "passed" and project.proven()


@pytest.mark.parametrize("file, command, empty, green", [
    ("a.rb", "rspec", "0 examples, 0 failures\n", "1 example, 0 failures\n"),
    ("a.php", "vendor/bin/phpunit", "No tests executed!\n", "OK (1 test, 1 assertion)\n"),
    ("a.js", "npm test", "No tests found, exiting with code 0\n", "Tests:       1 passed, 1 total\n")])
def test_an_empty_run_proves_nothing_and_says_so(tmp_path, monkeypatch, file, command, empty, green):
    project = _Project(tmp_path, monkeypatch, file)
    result = project.run(empty, command=command)
    assert "No test ran" in result.output and not project.proven()
    project.run(green, command=command)
    assert project.proven()
    assert verify.unproven(command, 0, empty)[0] == "none"
    assert verify.unproven(command, 0, green) == ("", "")


@pytest.mark.parametrize("scripts, checked", [
    ({"test": 'echo "Error: no test specified" && exit 1'}, False), ({}, False), (None, False),
    ({"test": ""}, False), ({"test": 3}, False), ({"test": "jest"}, True)])
def test_the_stub_of_npm_init_is_no_check(tmp_path, monkeypatch, scripts, checked):
    monkeypatch.setattr(shell, "resolve_tool", lambda name, project=None: f"/bin/{name}")
    (tmp_path / "package.json").write_text(json.dumps({"scripts": scripts}))
    assert (verify.detect_verify_command(tmp_path) is not None) is checked


def test_no_check_for_a_package_file_that_is_no_json(tmp_path):
    (tmp_path / "package.json").write_text("{")
    assert verify.detect_verify_command(tmp_path) is None


@pytest.mark.parametrize("name", [f"eslint.config.{e}" for e in ("js", "mjs", "cjs", "ts", "mts", "cts")])
def test_every_settings_file_of_eslint_is_known(tmp_path, monkeypatch, name):
    (tmp_path / name).write_text("")
    (tmp_path / "a.js").write_text("")
    assert predone_checks.configured_linters(tmp_path) == ["eslint"]
    assert review_guard.classify_sensitive_changes([name])["ci_config"] == [name]
    program = tmp_path / "node_modules" / ".bin" / "eslint"
    program.parent.mkdir(parents=True)
    program.write_text("")
    assert project_checks.folder_checks(tmp_path, None, linters_only=True) == ["eslint"]


@pytest.mark.parametrize("command, name", [
    (["C:/m/mingw32-make.exe", "test"], "mingw32-make test"), (["/usr/bin/make", "check"], "make check"),
    (["make", "test"], "make test"), (["/x/mvnw", "test"], "mvn test"), (["yarn.cmd", "test"], "yarn test")])
def test_the_question_names_the_command(command, name):
    assert project_checks.check_name(command) == name


@pytest.mark.parametrize("command", ["make test", ["make", "test"], "make -i test"])
def test_the_check_of_a_session_sees_the_doubt_too(c_project, command):
    agent = c_project.agent
    began, shown = c_project.tests.look(), "./t\nmake: [Makefile:2: test] Error 1 (ignored)\n"
    assert agent._note_check_run(command, (0, shown), began)
    assert c_project.tests.last_run[0] == "unknown" and not c_project.tests.passes()
    state, why = verify.unproven(command, 0, shown)
    agent.verify_cmd = command
    agent._report_unproven("make test", state, why)
    assert "does not show that all tests passed: make" in str(agent._verify_unproven)
