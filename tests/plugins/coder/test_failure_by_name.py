# SPDX-License-Identifier: AGPL-3.0-or-later
"""A failed test is taken back only by what shows that it passed: a run of all it ran with, not one that
skipped it, no longer has it, or ran it alone."""

from __future__ import annotations

import json
from pathlib import Path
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
    assert _why(rust) == "tests::adds failed, then passed alone; the whole test run was not repeated"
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
    assert [red.command() for red in rust.tests.open_reds()] == ["cargo test", "cargo test adds"]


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
    assert not python.tests.open_reds() and "the whole test run was not repeated" in _why(python) and not python.proven()


@pytest.mark.parametrize("command, output", [
    ("pytest test_a.py::test_x", "==== 1 skipped in 0.1s ====\n"), ("pytest test_a.py::test_y", "==== 1 passed in 0.1s ====\n"),
    ("pytest -k x", "==== 1 passed, 4 deselected in 0.1s ====\n"),
    *((f"pytest {option}", "==== 4 passed, 1 deselected in 0.1s ====\n") for option in (
        "--deselect test_a.py::test_x", "--deselect=test_a.py::test_x", "--ignore test_a.py", "--ignore=test_a.py", "-k 'not test_x'",
        "test_b.py --deselect test_a.py::test_x", "--ignore-glob test_a.py", "-v --ignore test_a.py test_b.py"))])
def test_pytest_did_not_show_that_the_test_passed(python, command, output):
    python.run(output, command=command)
    assert python.tests.open_reds()


@pytest.mark.parametrize("file, red, command, green", [
    ("A.java", ("mvn test", "[ERROR] ATest.bad -- Time elapsed: 0.021 s <<< FAILURE!\nx\n[ERROR] Tests run: 2, Failures: 1, Errors: 0, Skipped: 0\n"),
     "mvn test -Dtest=ATest#bad", "[INFO] Tests run: 1, Failures: 0, Errors: 0, Skipped: 0\n[INFO] BUILD SUCCESS\n"),
    ("A.cs", ("dotnet test", "Determining projects to restore...\n  Failed ATests.Bad [2 ms]\n  x\nFailed!  - Failed:     1, Passed:     1, Skipped:     0, Total:     2, Duration: 6 ms - x.dll (net10.0)\n"),
     "dotnet test --filter FullyQualifiedName~ATests.Bad",
     "Passed!  - Failed:     0, Passed:     1, Skipped:     0, Total:     1, Duration: 6 ms - x.dll (net10.0)\n")])
def test_maven_and_dotnet_name_the_test_in_the_command(tmp_path, monkeypatch, file, red, command, green):
    project = _Project(tmp_path, monkeypatch, file)
    project.run(red[1], code=1, command=red[0])
    assert project.tests.open_reds()
    project.run(green, command=command)
    assert not project.tests.open_reds() and "the whole test run was not repeated" in _why(project)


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
    assert not rust.proven() and _why(rust) == "tests::adds failed before and could not be found again"
    rust.run(_cargo("tests::subs ok"), command="cargo test")
    assert not rust.proven()


@pytest.mark.parametrize("command, output", [
    ("cargo test | tail -5", _cargo("tests::subs ok")), ("cargo test", _cargo("tests::subs ok", note="test tests::adds ... it adds\nok\n").replace("1 passed", "2 passed")),
    ("cargo test", _cargo("tests::adds[2] ok", "tests::subs ok"))])
def test_a_list_that_is_not_whole_makes_no_test_gone(rust, command, output):
    rust.run(output, command=command)
    assert "found again" not in _why(rust)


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
    project.run("==== 14 passed in 0.1s ====\n", command="pytest")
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
    assert _why(project) == "npm test only checks the code and runs no tests"
    _package(tmp_path, test="node all.js")
    project.run("> node all.js\n", command="npm test")
    assert "only checks" not in _why(project)


@pytest.mark.parametrize("scripts, only", [
    ({"test": "eslint . && tsc --noEmit"}, True), ({"test": "npx prettier --check ."}, True), *(
        ({"test": script, "lint": "eslint ."}, True) for script in ("yarn lint", "npm run -s lint", "npm run lint -- --max-warnings=0", "next lint")),
    ({"test": "npm lint", "lint": "eslint ."}, False), ({"test": "yarn build", "lint": "eslint ."}, False), ({"test": "eslint . && jest"}, False),
    ({"test": "eslint .", "posttest": "mocha"}, False), ({"test": "echo done"}, False), ({"test": "npm run all"}, False), ({}, False)])
def test_which_scripts_only_check_the_code(tmp_path, scripts, only):
    _package(tmp_path, **scripts)
    assert only_checks("npm test", tmp_path) is only and only_checks("bun run test", tmp_path) is only
    assert not only_checks("npm test -- a", tmp_path) and not only_checks("bun test", tmp_path)


def test_an_editor_and_a_value_are_no_test_run():
    assert not [c for c in ("vim test.txt", "code tests/a.py", "python manage.py migrate --database test", "NODE_ENV=test node build.js",
                            "npm run build --mode=test",
                            "psql test", "gcc -o test main.c", "docker --context test ps") if speaks_of_tests(c)]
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
    shown = shown_tests(text)
    assert (shown.red, shown.green, shown.left, shown.whole) == (red, green, left, whole)


def test_every_way_to_name_a_test_is_read():
    shown = shown_tests("t/test_b.py::TestB::test_x <- base.py PASSED [ 50%]\n[gw0] [ 10%] FAILED t/test_c.py::test_y\nATest > c() SKIPPED\n")
    assert (shown.passed, shown.failed, shown.skipped) == ({"t/test_b.py::TestB::test_x"}, {"t/test_c.py::test_y"}, {"ATest > c()"})


_V = "==== {} in 0.1s ====\n"
_RED_V = "test_a.py::test_x FAILED\ntest_a.py::test_y PASSED\nFAILED test_a.py::test_x - a\n" + _V.format("1 failed, 1 passed")
_LOADER = "=" * 70 + "\nERROR: test_a (unittest.loader._FailedTest.test_a)\n" + "-" * 70 + "\nx\n\n" + "-" * 70 + "\nRan 1 test in 0.0s\n\nFAILED (errors=1)\n"
_MAVEN = "[ERROR] ATest.bad -- Time elapsed: 0.021 s <<< FAILURE!\nx\n[ERROR] Tests run: 2, Failures: 1, Errors: 0, Skipped: 0\n"
_SKIPPED_V = "test_a.py::test_x SKIPPED (l)\ntest_a.py::test_y PASSED\n" + _V.format("1 passed, 1 skipped")
_ANY = {   # a run that is good in the end, or the words of the reason
    "a file that did not load": ("a.py", "", ("pytest -v", 1, "ERROR test_a.py\n" + _V.format("1 error")),
                                 ("pytest -v", 0, "test_a.py::test_x PASSED\n" + _V.format("1 passed"))),
    "a file unittest did not load": (
        "a.py", "", ("python -m unittest -v", 1, "test_a (unittest.loader._FailedTest.test_a) ... ERROR\n\n" + _LOADER),
        ("python -m unittest -v", 0, "test_x (test_a.T.test_x) ... ok\n\n" + "-" * 70 + "\nRan 1 test in 0.0s\n\nOK\n")),
    "a group of mocha": ("a.js", "", ("npm test", 1, "  Math\n    1) adds\n    \u2714 subs\n\n  1 passing (5ms)\n  1 failing\n\n"
                                      "  1) Math\n       adds:\n     Error: x\n"),
                         ("npm test", 0, "  Math\n    \u2714 adds\n    \u2714 subs\n\n  2 passing (5ms)\n")),
    "a test expected to fail": ("a.py", "", ("pytest -v", 1, _RED_V),
                                ("pytest -v", 0, "test_a.py::test_x XFAIL (k)\ntest_a.py::test_y PASSED\n" + _V.format("1 passed, 1 xfailed"))),
    "an inherited test": ("a.py", "", ("pytest -vv", 1, "test_a.py::TestB::test_x <- b.py FAILED\nFAILED test_a.py::TestB::test_x - a\n"
                                       + _V.format("1 failed")),
                          ("pytest -vv", 0, "test_a.py::TestB::test_x <- b.py PASSED\n" + _V.format("1 passed"))),
    "skipped in one crate, repaired in the other": (
        "a.rs", "", ("cargo test --workspace", 101, _cargo("t::w ignored") + _cargo("t::w FAILED")),
        ("cargo test --workspace", 0, _cargo("t::w ignored") + _cargo("t::w ok"))),
    "a skip that was taken out": ("a.py", "", ("pytest -v", 1, _RED_V), ("pytest -v", 0, "test_a.py::test_x SKIPPED (l)\ntest_a.py::test_y PASSED\n"
                                                                    + _V.format("1 passed, 1 skipped")),
                                  ("pytest test_a.py", 0, _V.format("2 passed"))),
    "a file written to try something": ("a.py", "", ("pytest -v", 1, _RED_V.replace("test_a.py", "test_tried.py")),
                                        ("pytest -v", 0, "test_a.py::test_y PASSED\n" + _V.format("1 passed"))),
    "a test in a folder": ("a.py", "could not be found again", ("pytest -v", 1, _RED_V.replace("test_a.py", "t/test_c.py")),
                           ("pytest -v", 0, "t/test_c.py::test_y PASSED\n" + _V.format("1 passed"))),
    "a skipped test and then a short output": (
        "a.rs", "did not run again", ("cargo test", 101, _CARGO_RED), ("cargo test", 0, _cargo("tests::adds ignored", "tests::subs ok")),
        ("cargo test 2>&1 | tail -3", 0, _cargo("tests::adds ignored", "tests::subs ok").splitlines()[-1])),
    "a skipped test without a name": ("A.java", "not known whether ATest.bad ran again", ("mvn test", 1, _MAVEN),
                                      ("mvn test", 0, "[INFO] Tests run: 2, Failures: 0, Errors: 0, Skipped: 1\n[INFO] BUILD SUCCESS\n")),
    "renamed, short output": ("a.py", "not known whether test_x in test_a.py ran again", ("pytest", 1, _RED), "edit",
                              ("pytest", 0, _V.format("4 passed"))),
    "one skipped and another one added": ("A.java", "not known whether", ("mvn test", 1, _MAVEN),
                                          ("mvn test", 0, "[INFO] Tests run: 3, Failures: 0, Errors: 0, Skipped: 1\n[INFO] BUILD SUCCESS\n")),
    "a package without tests": ("a.go", "not known whether TestBad", ("go test ./...", 1, "--- FAIL: TestBad (0.00s)\nFAIL\nFAIL\tm/x\t0.016s\nFAIL\n"),
                                ("go test ./...", 0, "?   \tm/x\t[no test files]\nok  \tm/y\t(cached)\n")),
    "deleted in one of two crates": ("a.rs", "not known whether t::w", ("cargo test --workspace", 101, _cargo("t::w ok") + _cargo("t::w FAILED")),
                                     ("cargo test --workspace", 0, _cargo("t::w ok") + _cargo())),
    "test.only": ("a.js", "not known whether adds", ("npx jest", 1, "FAIL ./a.test.js\n  \u25cf adds\n\n    x (a.test.js:3:20)\n\n"
                                                     "Tests:       1 failed, 4 passed, 5 total\n"),
                  ("npx jest a.test.js", 0, "PASS ./a.test.js\nTests:       1 skipped, 1 passed, 2 total\n")),
    "a skipped test, then its file": ("a.py", "did not run again", ("pytest -v", 1, _RED_V), ("pytest -v", 0, _SKIPPED_V),
                                      ("pytest test_a.py", 0, _V.format("1 passed, 1 skipped"))),
    "a skipped test, then one more": ("a.py", "did not run again", ("pytest -v", 1, _RED_V), ("pytest -v", 0, _SKIPPED_V), "edit",
                                      ("pytest", 0, _V.format("2 passed, 1 skipped"))),
    "gone, then a short output": ("a.py", "could not be found again", ("pytest -v", 1, _RED_V),
                                  ("pytest -v", 0, "test_a.py::test_y PASSED\n" + _V.format("1 passed")), "edit", ("pytest", 0, _V.format("1 passed"))),
    "two failed, one skipped": ("a.py", "not known whether test_x in test_a.py, test_z in test_a.py ran again", (
        "pytest", 1, "FAILED test_a.py::test_x - a\nFAILED test_a.py::test_z - a\n" + _V.format("2 failed, 3 passed")),
        ("pytest", 0, _V.format("4 passed, 1 skipped"))),
    "a program that was not built": ("a.cpp", "", ("ctest", 8, "1/2 Test #1: Bar.One ....   Passed    0.01 sec\n2/2 Test #2: foo_NOT_BUILT ...***Not Run   0.00 sec\n\n"
                                                   "50% tests passed, 1 tests failed out of 2\n"),
                                     ("ctest", 0, "1/2 Test #1: Bar.One ....   Passed    0.01 sec\n2/2 Test #2: Foo.Adds ....   Passed    0.01 sec\n\n"
                                                  "100% tests passed, 0 tests failed out of 2\n")),
    "skipped once, then all ran": ("a.py", "", ("pytest", 1, _RED), ("pytest", 0, _V.format("4 passed, 1 skipped")), ("pytest", 0, _GREEN)),
    "restored, by another command": ("a.js", "", ("npx jest", 1, "  \u25cf adds\n\n    x (a.test.js:3:20)\n\nTests:       1 failed, 4 passed, 5 total\n"),
                                     ("npx jest", 0, "Tests:       1 skipped, 4 passed, 5 total\n"), "edit",
                                     ("npm test", 0, "Tests:       5 passed, 5 total\n")),
    "a file of cargo written to try something": ("a.rs", "", "try", ("cargo test", 101, _cargo("tries FAILED") + _cargo("t::a ok")), "drop",
                                                 ("cargo test", 0, _cargo("t::a ok"))),
    "a test written to try something beside a real failure": (
        "a.py", "", "try", ("pytest", 1, _RED + "FAILED tried.py::test_t - a\n"), "drop", ("pytest", 0, _V.format("4 passed"))),
    "the whole after a part": ("a.py", "", ("pytest -v -k x", 1, "test_a.py::test_x FAILED\nFAILED test_a.py::test_x - a\n" + _V.format("1 failed, 1 deselected")),
                               "edit", ("pytest -v", 0, "test_a.py::test_x PASSED\ntest_a.py::test_y PASSED\n" + _V.format("2 passed"))),
    "tests that are always skipped elsewhere": ("a.py", "", ("pytest test_a.py", 1, "FAILED test_a.py::test_x - a\n" + _V.format("1 failed, 1 passed")),
                                                "edit", ("pytest", 0, _V.format("8 passed, 3 skipped"))),
    "a module Maven did not reach": ("A.java", "", ("mvn test", 1, _MAVEN), ("mvn test", 0, (
        "[INFO] Tests run: 2, Failures: 0, Errors: 0, Skipped: 0\n[WARNING] Tests run: 9, Failures: 0, Errors: 0, Skipped: 3\n[INFO] BUILD SUCCESS\n"))),
    "a test that failed and broke in its end": ("a.py", "", ("pytest", 1, "FAILED test_a.py::test_x - a\nERROR test_a.py::test_x - b\n"
                                                             + _V.format("1 failed, 4 passed, 1 error")), "edit", ("pytest", 0, _GREEN)),
    "go alone": ("a.go", "passed alone", ("go test -v ./...", 1, "=== RUN   TestBad\n--- FAIL: TestBad (0.00s)\nFAIL\nFAIL\tx/pkg\t0.016s\nFAIL\n"),
                 ("go test -v -run TestBad ./...", 0, "=== RUN   TestBad\n--- PASS: TestBad (0.00s)\nPASS\nok  \tx/pkg\t0.01s\n")),
}


@pytest.mark.parametrize("case", _ANY)
def test_what_is_said_in_the_end(tmp_path, monkeypatch, case):
    file, words, *runs = _ANY[case]
    (tmp_path / "t").mkdir()
    project = _Project(tmp_path, monkeypatch, file, **{"test_a.py": "x", "a.test.js": "x", "t/test_c.py": "x"})
    tried = tmp_path / ("tried" + Path(file).suffix)
    steps = {"edit": project.change, "try": lambda: tried.write_text("x"), "drop": tried.unlink}
    for run in runs:
        if isinstance(run, str):
            steps[run]()
        else:
            project.run(run[2], code=run[1], command=run[0])
    project.tests.look()
    assert not project.tests.open_reds()
    assert words in project.tests.not_again() if words else not project.tests.not_again()


@pytest.mark.parametrize("command", ["cargo test -- --skip adds", "cargo test -- --skip tests::adds"])
def test_a_test_that_cargo_left_out_did_not_pass(rust, command):
    rust.run(_cargo("tests::subs ok"), command=command)
    assert rust.tests.open_reds()


@pytest.mark.parametrize("command", ["cargo build && cd b && cargo test", "cargo build; cd b; cargo test"])
def test_the_same_name_in_another_folder_is_another_test(rust, command):
    (rust.folder / "b").mkdir()
    rust.run(_cargo("tests::adds ok"), command=command)
    assert rust.tests.open_reds()


def test_a_test_that_passed_before_the_last_change_did_not_pass_after_it(tmp_path, monkeypatch):
    project = _Project(tmp_path, monkeypatch, "a.rs")
    project.run(_cargo("tests::adds FAILED", "tests::subs FAILED"), code=101, command="cargo test")
    project.run(_cargo("tests::adds ok"), command="cargo test adds")
    project.change()
    project.run(_cargo("tests::subs ok"), command="cargo test subs")
    assert project.tests.open_reds()


def test_a_green_run_in_a_folder_below_does_not_take_back_ten_failures(tmp_path, monkeypatch):
    (tmp_path / "api").mkdir()
    project = _Project(tmp_path, monkeypatch, "a.py", **{"api/test_a.py": "x"})
    project.run("FAILED api/test_a.py::test_x - a\n" + _V.format("10 failed, 4 passed"), code=1, command="pytest | tail -2")
    project.run(_GREEN, command="cd api && pytest")
    assert project.tests.open_reds()


def test_a_file_that_jest_names_as_failing_stays_open(tmp_path, monkeypatch):
    project = _Project(tmp_path, monkeypatch, "a.js", **{"a.test.js": "x", "b.test.js": "x"})
    project.run("FAIL ./b.test.js\n  \u25cf Test suite failed to run\n\n    must contain at least one test.\n\nFAIL ./a.test.js\n  \u25cf adds\n\n"
                "    x (a.test.js:3:20)\n\nTests:       1 failed, 1 passed, 2 total\n", code=1, command="npx jest")
    project.run("PASS ./a.test.js\nTests:       2 passed, 2 total\n", command="npx jest a.test.js")
    assert [red.failing for red in project.tests.open_reds()] == [{"b.test.js"}]


def test_other_values_of_a_test_say_nothing_about_the_one_that_failed(tmp_path, monkeypatch):
    project = _Project(tmp_path, monkeypatch, "a.py", **{"test_a.py": "x"})
    project.run("FAILED test_a.py::test_x[3] - a\n" + _V.format("1 failed, 4 passed"), code=1, command="pytest")
    project.run(_V.format("2 passed"), command="pytest test_a.py::test_x")
    assert project.tests.open_reds()


def test_a_script_that_became_a_check_does_not_take_back_a_failed_test(tmp_path, monkeypatch):
    project = _Project(tmp_path, monkeypatch, "a.js")
    project.run("  \u25cf adds\n\n    x\n\nTests:       1 failed, 4 passed, 5 total\n", code=1, command="npm test")
    _package(tmp_path, test="eslint .")
    project.run("> eslint .\n", command="npm test")
    assert [red.names for red in project.tests.open_reds()] == [{"adds"}]


def test_an_exact_filter_names_one_test_only(tmp_path, monkeypatch):
    project = _Project(tmp_path, monkeypatch, "A.cs")
    total = "{}  - Failed:     {}, Passed:     1, Skipped:     0, Total:     {}, Duration: 6 ms - x.dll (net10.0)\n"
    project.run("x\n  Failed A.BadInput [2 ms]\n  x\n" + total.format("Failed!", 1, 2), code=1, command="dotnet test")
    project.run(total.format("Passed!", 0, 1), command="dotnet test --filter FullyQualifiedName=A.Bad")
    assert project.tests.open_reds()


@pytest.mark.parametrize("changed", [False, True])
def test_the_whole_run_is_repeated_at_the_end_when_its_test_passed_alone(python, monkeypatch, changed):
    if changed:
        python.change()
    python.run("==== 1 passed in 0.1s ====\n", command="pytest test_a.py::test_x")
    repeated = []
    monkeypatch.setattr(python.agent, "_repeat_test_run", lambda run, interactive: repeated.append(run.command()))
    monkeypatch.setattr(python.agent, "_predone_checks_apply", lambda: True)
    python.agent._finish_answer("Done.", False, SimpleNamespace(possible_write=False))
    assert repeated == ["pytest"]


def _child(folder):
    child = SessionTests(folder)
    child.begin()
    child.record("run_shell", {"command": "pytest"}, {"state": "failed", "detail": "exit 1"}, _RED)
    return child


def test_a_test_a_sub_agent_deleted_or_loosened_is_said_here(tmp_path, monkeypatch):
    project = _Project(tmp_path, monkeypatch, "a.py", **{"test_a.py": "assert a.f() == 3\n", "test_b.py": "x"})
    child = _child(tmp_path)
    (tmp_path / "test_a.py").write_text("a.f()\n", encoding="utf-8")
    child.record("run_shell", {"command": "pytest"}, {"state": "passed"}, _GREEN)
    project.agent._absorb_child_state(SimpleNamespace(_session_tests=child))
    assert list(project.tests.weakened()) == ["test_a.py"]
    child = _child(tmp_path)
    (tmp_path / "test_a.py").unlink()
    child.record("run_shell", {"command": "pytest"}, {"state": "passed"}, _GREEN)
    project.agent._absorb_child_state(SimpleNamespace(_session_tests=child))
    assert project.tests.deleted() == {"test_a.py"}


def test_a_run_of_a_sub_agent_that_could_not_be_read_is_said_here(python):
    python.run(_GREEN, command="pytest")
    child = SessionTests(python.folder)
    child.unclear["make test-integration"] = "not known"
    python.agent._absorb_child_state(SimpleNamespace(_session_tests=child))
    assert not python.proven() and "make test-integration" in _why(python) and python.tests.last_run[0] == "passed"


@pytest.mark.parametrize("by_check", [False, True])
def test_a_script_that_only_checks_the_code_does_not_undo_a_green_test_run(python, by_check):
    _package(python.folder, test="eslint .")
    python.run(_GREEN, command="pytest")
    before = python.tests.last_run, python.agent._last_test_run
    if by_check:
        python.agent._note_check_run(["npm", "test"], (0, "> eslint .\n"), python.tests.look())
    else:
        python.run("> eslint .\n", command="npm test")
    assert (python.tests.last_run, python.agent._last_test_run) == before and not python.tests.unclear


def test_the_check_of_the_project_that_runs_no_tests_says_so(tmp_path, monkeypatch):
    project = _Project(tmp_path, monkeypatch, "a.js")
    _package(tmp_path, test="eslint .")
    project.agent._note_check_run(["npm", "test"], (0, "> eslint .\n"), project.tests.look())
    assert not project.proven() and _why(project) == "npm test only checks the code and runs no tests"
