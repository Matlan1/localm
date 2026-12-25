# SPDX-License-Identifier: AGPL-3.0-or-later
"""A failed test is taken back only by what shows that it passed: a run of all it ran with, not one that
skipped it, no longer has it, or ran it alone."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from localm.plugins.coder.session_tests import SessionTests
from localm.plugins.coder.shown_tests import shown_tests
from localm.plugins.coder.testcalls import only_checks, speaks_of_tests, unknown_run
from tests.plugins.coder.test_what_a_test_run_proves import _Project

_RED = "FAILED test_a.py::test_x - assert 1\n==== 1 failed, 4 passed in 0.1s ====\n"
_GREEN = "==== 5 passed in 0.1s ====\n"


def _cargo(*tests: str, note: str = "") -> str:
    """What cargo prints for *tests*, each with how it ended."""
    ends = [t.rsplit(" ", 1)[1] for t in tests]
    red = ends.count("FAILED")
    return (f"running {len(tests)} tests\n" + "".join(f"test {' ... '.join(t.rsplit(' ', 1))}\n" for t in tests) + note
            + f"test result: {'FAILED' if red else 'ok'}. {ends.count('ok')} passed; {red} failed; {ends.count('ignored')} ignored; "
              "0 measured; 0 filtered out\n")


_CARGO_RED = _cargo("tests::adds FAILED", "tests::subs ok")


@pytest.fixture
def rust(tmp_path, monkeypatch):
    project = _Project(tmp_path, monkeypatch, "a.rs")
    project.run(_CARGO_RED, code=101, command="cargo test")
    assert project.tests.open_reds() and not project.tests.not_again()
    return project


@pytest.fixture
def python(tmp_path, monkeypatch):
    project = _Project(tmp_path, monkeypatch, "a.py", **{"test_a.py": "x", "test_b.py": "x"})
    project.run(_RED, code=1, command="pytest")
    assert project.tests.open_reds()
    return project


def _why(project) -> str:
    project.tests.look()
    return project.agent._why_not_tested(project.tests.changed())


def test_a_test_that_passed_alone_is_no_failure_and_no_proof(rust):
    red = rust.tests.open_reds()[0]
    rust.run(_cargo("tests::adds ok"), command="cargo test adds")
    assert not rust.tests.open_reds() and not rust.proven()
    assert _why(rust) == "tests::adds failed and then passed, but the whole test run was not repeated"
    assert red in rust.tests.to_rerun()[0]
    rust.run(_cargo("tests::adds ok", "tests::subs ok"), command="cargo test")
    assert rust.proven() and not _why(rust).startswith("tests::adds")


def test_a_change_after_the_test_passed_alone_opens_the_failure_again(rust):
    rust.run(_cargo("tests::adds ok"), command="cargo test adds")
    rust.change()
    rust.tests.look()
    assert rust.tests.open_reds()


def test_the_test_that_failed_again_is_open_again(rust):
    rust.run(_cargo("tests::adds ok"), command="cargo test adds")
    rust.run(_cargo("tests::adds FAILED"), code=101, command="cargo test adds")
    assert rust.tests.open_reds()


@pytest.mark.parametrize("command, output", [
    ("cargo test -p api adds", _cargo("tests::adds ok")), ("cargo test subs", _cargo("tests::subs ok")),
    ("docker compose exec api cargo test adds", _cargo("tests::adds ok")), ("pytest -v", "tests::adds PASSED\n1 passed in 0.1s\n")])
def test_a_run_elsewhere_or_of_another_test_says_nothing_about_it(rust, command, output):
    rust.run(output, command=command)
    assert rust.tests.open_reds()


@pytest.mark.parametrize("command, output", [
    ("pytest test_a.py::test_x", "==== 1 passed in 0.1s ====\n"),
    ("pytest -v -k x", "test_a.py::test_x PASSED [100%]\n==== 1 passed, 4 deselected in 0.1s ====\n")])
def test_pytest_names_the_test_in_the_command_or_in_the_output(python, command, output):
    python.run(output, command=command)
    assert not python.tests.open_reds() and "whole test run was not repeated" in _why(python) and not python.proven()


@pytest.mark.parametrize("command, output", [
    ("pytest test_a.py::test_x", "==== 1 skipped in 0.1s ====\n"), ("pytest test_a.py::test_y", "==== 1 passed in 0.1s ====\n"),
    ("pytest -k x", "==== 1 passed, 4 deselected in 0.1s ====\n")])
def test_pytest_did_not_show_that_the_test_passed(python, command, output):
    python.run(output, command=command)
    assert python.tests.open_reds()


@pytest.mark.parametrize("file, red, command, green", [
    ("A.java", ("mvn test", "[ERROR] ATest.bad -- Time elapsed: 0.021 s <<< FAILURE!\nx\n[ERROR] Tests run: 2, Failures: 1, Errors: 0, Skipped: 0\n"),
     "mvn test -Dtest=ATest#bad", "[INFO] Tests run: 1, Failures: 0, Errors: 0, Skipped: 0\n[INFO] BUILD SUCCESS\n"),
    ("A.cs", ("dotnet test", "  Failed ATests.Bad [2 ms]\n  x\nFailed!  - Failed:     1, Passed:     1, Skipped:     0, Total:     2, Duration: 6 ms - x.dll (net10.0)\n"),
     "dotnet test --filter FullyQualifiedName~ATests.Bad",
     "Passed!  - Failed:     0, Passed:     1, Skipped:     0, Total:     1, Duration: 6 ms - x.dll (net10.0)\n")])
def test_maven_and_dotnet_name_the_test_in_the_command(tmp_path, monkeypatch, file, red, command, green):
    project = _Project(tmp_path, monkeypatch, file)
    project.run(red[1], code=1, command=red[0])
    assert project.tests.open_reds()
    project.run(green, command=command)
    assert not project.tests.open_reds() and "whole test run was not repeated" in _why(project)


def test_a_skipped_test_did_not_run_again(rust):
    rust.run(_cargo("tests::adds ignored", "tests::subs ok"), command="cargo test")
    assert not rust.tests.open_reds() and not rust.proven()
    assert _why(rust) == "tests::adds failed before and did not run again"
    rust.run(_cargo("tests::adds ok", "tests::subs ok"), command="cargo test")
    assert rust.proven()


def test_a_skipped_test_of_a_file_did_not_run_again(python):
    python.run("test_a.py::test_x SKIPPED (later) [ 50%]\ntest_a.py::test_y PASSED [100%]\n==== 1 passed, 1 skipped in 0.1s ====\n",
               command="pytest -v test_a.py")
    assert not python.tests.open_reds() and _why(python) == "test_x in test_a.py failed before and did not run again"


def test_a_test_that_is_gone_is_said(rust):
    rust.run(_cargo("tests::subs ok"), command="cargo test")
    assert not rust.proven() and _why(rust) == "tests::adds failed before and is not among the tests any more"
    rust.run(_cargo("tests::subs ok"), command="cargo test")
    assert not rust.proven()


@pytest.mark.parametrize("command, output", [
    ("cargo test | tail -5", _cargo("tests::subs ok")), ("cargo test", _cargo("tests::subs ok", note="test tests::adds ... it adds\nok\n")),
    ("cargo test", _cargo("tests::adds[2] ok", "tests::subs ok"))])
def test_a_list_that_is_not_whole_makes_no_test_gone(rust, command, output):
    rust.run(output, command=command)
    assert "any more" not in _why(rust)


def test_a_doc_test_that_moved_is_the_same_test(tmp_path, monkeypatch):
    project = _Project(tmp_path, monkeypatch, "a.rs")
    project.run(_cargo("src/lib.rs - add (line 5) FAILED"), code=101, command="cargo test")
    project.run(_cargo("src/lib.rs - add (line 7) ok"), command="cargo test")
    assert project.proven()


def test_more_failures_than_names_need_a_run_of_as_many_tests(tmp_path, monkeypatch):
    project = _Project(tmp_path, monkeypatch, "a.py", **{"test_a.py": "x"})
    project.run("FAILED test_a.py::test_x - assert 1\n==== 10 failed, 4 passed in 0.1s ====\n", code=1, command="pytest | tail -2")
    project.run(_GREEN, command="pytest test_a.py")
    assert project.tests.open_reds()
    project.run(_GREEN, command="pytest")
    assert not project.tests.open_reds() and not project.tests.not_again()


def test_a_test_that_failed_twice_is_no_second_failure(tmp_path, monkeypatch):
    project = _Project(tmp_path, monkeypatch, "a.py", **{"test_a.py": "x"})
    project.run("FAILED test_a.py::test_x - a\nERROR test_a.py::test_x - b\n==== 1 failed, 1 error in 0.1s ====\n", code=1, command="pytest")
    project.run(_GREEN, command="pytest test_a.py")
    assert not project.tests.open_reds()


def test_what_a_sub_agent_ran_counts_as_run_here(tmp_path, monkeypatch, python):
    child = SessionTests(python.folder)
    child.begin()
    child.record("run_shell", {"command": "pytest"}, {"state": "passed"}, _GREEN)
    python.agent._absorb_child_state(SimpleNamespace(_session_tests=child, _last_test_run={"state": "passed", "detail": ""},
                                                     _last_test_run_at=python.agent._last_test_run_at + 1))
    assert not python.tests.open_reds() and python.agent._last_run_said() == "passed"
    child.record("run_shell", {"command": "pytest test_b.py"}, {"state": "failed", "detail": "exit 1"}, _RED.replace("test_a", "test_b"))
    python.agent._absorb_child_state(SimpleNamespace(_session_tests=child, _last_test_run=None))
    assert [red.names for red in python.tests.open_reds()] == [{"test_b.py::test_x"}] and not python.proven()


def test_a_sub_agent_in_a_copy_of_the_project_changes_nothing(python, tmp_path_factory):
    child = SessionTests(tmp_path_factory.mktemp("copy"))
    child.record("run_shell", {"command": "pytest"}, {"state": "passed"}, _GREEN)
    python.agent._absorb_child_state(SimpleNamespace(_session_tests=child))
    assert python.tests.open_reds()


def _package(folder, **scripts):
    (folder / "package.json").write_text(json.dumps({"scripts": scripts}), encoding="utf-8")


def test_a_test_script_that_only_checks_the_code_proves_nothing(tmp_path, monkeypatch):
    project = _Project(tmp_path, monkeypatch, "a.js")
    _package(tmp_path, test="npm run lint", lint="eslint .")
    project.run("a.js 1:1 error\n", code=1, command="npm test")
    assert project.tests.open_reds()
    project.run("> eslint .\n", command="npm test")
    assert not project.tests.open_reds() and not project.proven()
    assert _why(project) == "`npm test` runs no tests, only checks of the code"
    _package(tmp_path, test="node all.js")
    project.run("> node all.js\n", command="npm test")
    assert "only checks" not in _why(project)


@pytest.mark.parametrize("scripts, only", [
    ({"test": "eslint . && tsc --noEmit"}, True), ({"test": "npx prettier --check ."}, True), ({"test": "eslint . && jest"}, False),
    ({"test": "eslint .", "posttest": "mocha"}, False), ({"test": "echo done"}, False), ({"test": "npm run all"}, False), ({}, False)])
def test_which_scripts_only_check_the_code(tmp_path, scripts, only):
    _package(tmp_path, **scripts)
    assert only_checks("npm test", tmp_path) is only and not only_checks("npm test -- a", tmp_path)


def test_an_editor_and_a_value_are_no_test_run():
    assert not [c for c in ("vim test.txt", "code tests/a.py", "python manage.py migrate --database test", "NODE_ENV=test node build.js",
                            "npm run build --mode=test") if speaks_of_tests(c)]
    assert all(map(speaks_of_tests, ("make test-integration", "task --silent test", "gulp --target test",
                                     "docker compose run --rm test", "bash -x run_tests.sh", "RAILS_ENV=test rake spec")))


def test_many_spaces_are_read_in_no_time(monkeypatch):
    from localm.plugins.coder import testcalls
    seen, split = [], testcalls._split
    monkeypatch.setattr(testcalls, "_split", lambda command: seen.append(command) or split(command))
    assert not unknown_run("foo" + " " * 30_000 + "x '  '", "1", "x")
    assert seen and all(len(command) < 20 for command in seen) and any("'  '" in command for command in seen)


@pytest.mark.parametrize("text, red, green, left, whole", [
    ("Tests:       1 failed, 1 skipped, 3 passed, 5 total", 1, 3, 1, False), ("      Tests  1 failed | 3 passed (4)", 1, 3, 0, False),
    ("  3 passing (5ms)\n  1 failing", 1, 3, 0, False), ("3 examples, 1 failure, 1 pending", 1, 1, 1, False),
    ("Tests: 3, Assertions: 3, Failures: 1, Skipped: 1.", 1, 1, 1, False),
    ("test_x (t.T.test_x) ... ok\ntest_y (t.T.test_y) ... skipped 'no'\nRan 2 tests in 0.001s\n\nOK (skipped=1)", 0, 1, 1, True),
    ("1/1 Test #1: good .......   Passed    0.01 sec\n\n100% tests passed out of 1", 0, 1, 0, True),
    ("1/2 x:good OK              0.01s\n2/2 x:bad  FAIL            0.01s\n\nOk:                1   \nFail:              1   \n", 1, 1, 0, True),
    (_cargo("a ok") + _cargo("b FAILED", "c FAILED"), 2, 1, 0, True)])
def test_the_total_lines_of_the_tools(text, red, green, left, whole):
    assert tuple(shown_tests(text))[2:] == (red, green, left, whole)
