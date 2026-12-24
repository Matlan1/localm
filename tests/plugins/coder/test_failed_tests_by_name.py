# SPDX-License-Identifier: AGPL-3.0-or-later
"""What the coder says about a failed run of each test tool: which tests failed, that
the code does not compile, or that no test ran.

``tests/fixtures/coder_failing_outputs.json`` holds outputs of the real cargo 1.9x,
Maven 3.9 with Surefire 3.5, Gradle 9, .NET 10 (English and German), Meson and Go on
small projects. The outputs typed in this file follow the tools' sources."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from localm.plugins.coder import testrunners, verify
from localm.plugins.coder.agent.execution import read_test_run
from localm.plugins.coder.failure_report import MAX_FIX_ROUNDS, FixRounds, failing_ids, failure_report
from localm.plugins.coder.testcalls import all_skipped
from localm.plugins.coder.testresults import (
    NONE, NOT_BUILT, UNREAD, UNSURE, english_env, read_failed, read_run, read_tests,
)
from localm.plugins.coder.tools import shell
from tests.plugins.coder.test_what_a_test_run_proves import _Project

REAL = json.loads((Path(__file__).parents[2] / "fixtures" / "coder_failing_outputs.json").read_text(encoding="utf-8"))
_CARGO = {"Cargo.toml": "[package]\nname = 'x'\n"}
_MAVEN, _GRADLE, _NET = {"pom.xml": "<project/>"}, {"build.gradle": ""}, {"x.csproj": "<Project/>"}
_GO = {"go.mod": "module x\n"}
# Real output: files of the project, the command, the failed tests, a part of their text.
_FAILED = {
    "cargo": (_CARGO, "cargo test", {"bad"}, "always fails"),
    "maven": (_MAVEN, "mvn test", {"ATest.bad"}, "AssertionFailedError: always fails"),
    "gradle": (_GRADLE, "gradle test", {"ATest > bad()"}, "AssertionFailedError at ATest.java:1"),
    "dotnet": (_NET, "dotnet test", {"ATests.Bad"}, "always fails"),
    "german_fail": (_NET, "dotnet test", {"ATests.Bad"}, "ATests.Bad"),
    "meson": ({}, "meson test -C build", {"x:bad"}, "exit status 1"),
    "go": (_GO, "go test ./...", {"TestBad", "example.com/x/pkg"}, "TestBad"),
}
_TYPED = {
    "cargo without output": (
        "running 3 tests\ntest db::refused ... FAILED\ntest db::ok ... ok\ntest late - should panic ... FAILED\n\n"
        "failures:\n\n---- late stdout ----\nnote: test did not panic as expected\n\nfailures:\n    db::refused\n    late\n\n"
        "test result: FAILED. 1 passed; 2 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s\n",
        {"db::refused", "late"}, "did not panic"),
    "nextest": (
        "    Starting 2 tests across 1 binary\n        PASS [   0.004s] (1/2) x::a good\n"
        "        FAIL [   0.005s] (2/2) x::a bad\n  stdout ---\n\n    running 1 test\n    test bad ... FAILED\n"
        "    always fails\n  Cancelling due to test failure\n------------\n"
        "     Summary [   0.006s] 2 tests run: 1 passed, 1 failed, 0 skipped\n        FAIL [   0.005s] (2/2) x::a bad\n",
        {"x::a bad"}, "always fails"),
    "surefire 2": (
        "[ERROR] Tests run: 2, Failures: 1, Errors: 1, Skipped: 0, Time elapsed: 0.05 s <<< FAILURE! - in ATest\n"
        "[ERROR] bad(ATest)  Time elapsed: 0.01 s  <<< FAILURE!\njava.lang.AssertionError: no\n"
        "[ERROR] worse(ATest)  Time elapsed: 0.01 s  <<< ERROR!\njava.lang.RuntimeException: oh\n[INFO] Results:\n",
        {"bad(ATest)", "worse(ATest)"}, "RuntimeException: oh"),
    "gradle, nested": (
        "> Task :lib:test FAILED\n\nATest > Inner > adds(int) > [1] 2 FAILED\n    java.lang.AssertionError at ATest.java:9\n\n"
        "3 tests completed, 1 failed\n", {"ATest > Inner > adds(int) > [1] 2"}, "ATest.java:9"),
    "ctest": (
        "    Start 1: good\n1/3 Test #1: good .............................   Passed    0.01 sec\n    Start 2: bad\n"
        "2/3 Test #2: bad ..............................***Failed    0.02 sec\nassertion a == b failed\n"
        "3/3 Test #3: slow .............................***Timeout   1.00 sec\n\n33% tests passed, 2 tests failed out of 3\n\n"
        "The following tests FAILED:\n\t  2 - bad (Failed)\n\t  3 - slow (Timeout)\n", {"bad", "slow"}, "assertion a == b"),
    "rspec": (
        "F.\n\nFailures:\n\n  1) Sum adds\n     Failure/Error: expect(1).to eq(2)\n\n       expected: 2\n            got: 1\n"
        "     # ./spec/a_spec.rb:3:in 'block'\n\nFinished in 0.01 seconds\n2 examples, 1 failure\n\nFailed examples:\n\n"
        "rspec ./spec/a_spec.rb:3 # Sum adds\n", {"Sum adds"}, "expected: 2"),
    "phpunit": (
        "F.  2 / 2 (100%)\n\nThere was 1 failure:\n\n1) ATest::testBad\nFailed asserting that false is true.\n\n"
        "/work/tests/ATest.php:5\n\nFAILURES!\nTests: 2, Assertions: 2, Failures: 1.\n",
        {"ATest::testBad"}, "Failed asserting"),
    "phpunit, other lists": (
        "There was 1 failure:\n\n1) ATest::testBad\nFailed asserting\n\n--\n\nThere was 1 risky test:\n\n1) ATest::testRisky\n"
        "no assertions\n\nThere were 2 skipped tests:\n\n1) ATest::testRedis\n2) ATest::testDb\n\nFAILURES!\n",
        {"ATest::testBad"}, "Failed asserting"),
    "spock": (
        "ASpec > adds FAILED\n    Condition not satisfied:\n\n    a + b == 5\n    1 3 2 false\n\n        at ASpec.adds(ASpec.groovy:12)\n\n"
        "        Caused by: java.io.FileNotFoundException: settings.json\n\nBSpec > ok PASSED\n\n2 tests completed, 1 failed\n",
        {"ASpec > adds"}, "settings.json"),
    "ctest -V": (
        "2: Test command: bad\n2: assertion a == b failed\n1/2 Test #2: bad ....***Failed  0.02 sec\n\n"
        "50% tests passed, 1 tests failed out of 2\n", {"bad"}, "assertion a == b"),
    "maven, one passed at the second try": (
        "[ERROR] ATest.flaky -- Time elapsed: 0.1 s <<< FAILURE!\nno\n[ERROR] ATest.bad -- Time elapsed: 0.1 s <<< FAILURE!\nno\n"
        "[WARNING] Flakes: \n[WARNING] ATest.flaky\n[ERROR]   Run 1: ATest.flaky:3 no\n[INFO]   Run 2: PASS\n", {"ATest.bad"}, "no"),
    "nextest, one passed at the second try": (
        "  TRY 1 FAIL [   0.005s] (1/2) x::a flaky\n  FLAKY 2/2 [   0.005s] (1/2) x::a flaky\n  TRY 1 FAIL [   0.005s] (2/2) x::a bad\n"
        "  TRY 2 FAIL [   0.005s] (2/2) x::a bad\n     Summary [   0.006s] 2 tests run: 1 passed (1 flaky), 1 failed\n",
        {"x::a bad"}, "x::a bad"),
    "cargo, a doc test": (
        "test src/lib.rs - f (line 3) - compile fail ... FAILED\n\nfailures:\n\n---- src/lib.rs - f (line 3) stdout ----\n"
        "test text goes on\n  left: 1\n right: 2\n\nfailures:\n    src/lib.rs - f (line 3)\n\ntest result: FAILED. 0 passed; 1 failed\n",
        {"src/lib.rs - f (line 3)"}, "right: 2"),
    "go, whose test prints a line of cargo": (
        "test foo ... FAILED\n--- FAIL: TestCLI (0.00s)\nFAIL\nFAIL\texample.com/x\t0.1s\n", {"TestCLI", "example.com/x"}, "foo"),
    "pytest, whose test prints a line of cargo": (
        "test foo ... FAILED\nFAILED test_a.py::test_x - assert 1\n==== 1 failed in 0.1s ====\n", {"test_a.py::test_x"}, "foo"),
    "ctest, whose test prints a line of gradle": (
        "1/2 Test #1: cmp_tests ....***Failed  0.02 sec\ncheck: size > limit FAILED\nsize.cc:12: expected 3 got 4\n"
        "2/2 Test #2: net_tests ....***Failed  0.02 sec\n\n0% tests passed, 2 tests failed out of 2\n",
        {"cmp_tests", "net_tests"}, "expected 3 got 4"),
    "meson, whose test prints a line of gradle": (
        "1/1 x:net FAIL            0.01s   exit status 1\nretry 3 > limit FAILED\n\nOk: 0\nFail: 1\n", {"x:net"}, "retry 3"),
    "nextest that shows the output of cargo": (
        "running 1 test\ntest tests::adds ... FAILED\ntest result: FAILED. 0 passed; 1 failed; 0 ignored; 1 filtered out\n"
        "        FAIL [   0.005s] (1/2) x tests::adds\n     SIGSEGV [   0.005s] (2/2) x tests::crash\n"
        "     Summary [   0.006s] 2 tests run: 0 passed, 2 failed, 0 skipped\n", {"x tests::adds", "x tests::crash"}, "2 tests run"),
    ".NET, from its first line": ("  Failed A.B [2 ms]\n  Error Message:\n   x\n  Failed A.C [2 ms]\n", {"A.B", "A.C"}, "x"),
    ".NET, a long and a named case": (
        "  Passed A.Good [1 ms]\n  Failed A.Adds(x: 1, y: 2) [< 1 ms]\n  Error Message:\n   Expected 3\n  Failed A.Slow [1 m 2 s]\n"
        "Failed!  - Failed:     2, Passed:     1, Skipped:     0, Total:     3, Duration: 1 m - x.dll (net10.0)\n",
        {"A.Adds(x: 1, y: 2)", "A.Slow"}, "Expected 3"),
}


@pytest.mark.parametrize("output, names, text", [
    *[pytest.param(REAL[key], *row[2:], id=key) for key, row in _FAILED.items()],
    *[pytest.param(*row, id=key) for key, row in _TYPED.items()]])
def test_the_failed_tests_are_named(output, names, text):
    assert failing_ids(output) == names
    assert text in failure_report(output)


def _nextest(*tests) -> str:
    """The output of ``cargo nextest run --no-capture``, where a test prints before its line."""
    shown = "".join(f"       START             (1/2) x tests::{name}\n\nrunning 1 test\nthread 'tests::{name}' panicked at src/lib.rs:3:5:\n"
                    f"{text}\ntest tests::{name} ... FAILED\n\n        FAIL [   0.005s] (1/2) x tests::{name}\n" for name, text in tests)
    return (f"    Starting 2 tests across 1 binary\n{shown}     Summary [   0.006s] 2 tests run: 0 passed, {len(tests)} failed\n"
            + "".join(f"        FAIL [   0.005s] (1/2) x tests::{name}\n" for name, _ in tests) + "error: test run failed\n")


@pytest.mark.parametrize("tests", [[("adds", "no 3")], [("adds", "no 3"), ("subs", "no 4")]])
def test_nextest_that_prints_a_test_before_its_line_loses_no_text(tests):
    output = _nextest(*tests)
    assert failing_ids(output) == {f"x tests::{name}" for name, _ in tests}
    assert all(text in failure_report(output) for _, text in tests)


def test_a_name_is_one_short_line_without_control_characters():
    (name,) = failing_ids("test \x1b[31mbad\x1b[0m\x07 " + "x" * 400 + " ... FAILED\n")
    assert name.startswith("bad ") and len(name) <= 200 and name.isprintable()
    assert not failing_ids("test " + "y" * 5000 + " ... FAILED\n")


@pytest.mark.parametrize("line", ["ApiTest > call({}) FAILED\n    x\n\n1 test completed, 1 failed\n", "  Failed Api.Call({}) [2 ms]\n"])
def test_a_test_with_long_arguments_is_named(line):
    (name,) = failing_ids(line.format("a" * 900))
    assert "all(aaa" in name and len(name) == 200


def test_a_long_line_is_read_quickly():
    from time import process_time
    began = process_time()
    assert not failing_ids("x\n" + " " * 10_000 + "x\n")
    assert read_failed("dotnet test", ": error CS1: " + "[proj " * 600 + "\n") == ("", "")
    assert process_time() - began < 0.5


@pytest.mark.parametrize("key", _FAILED)
def test_run_tests_and_the_record_know_the_failed_tests(tmp_path, monkeypatch, key):
    files, command, names, _text = _FAILED[key]
    project = _Project(tmp_path, monkeypatch, "a.txt", **files)
    for args in ({"command": command}, *([{}] if files else [])):
        result = project.run(REAL[key], code=1, **args)
        assert not result.ok and result.why == {"code": "tests_failed", "n": len(names)}
    (red,) = {frozenset(run.names) for run in project.tests.open_reds()}
    assert red == names


_BROKEN = {"cargo_broken": (_CARGO, "cargo test"), "maven_broken": (_MAVEN, "mvn test"), "go_broken": (_GO, "go test ./..."),
           "gradle_broken": (_GRADLE, "gradle test"), "dotnet_broken": (_NET, "dotnet test"),
           "german_broken": (_NET, "dotnet test")}


@pytest.mark.parametrize("key", _BROKEN)
def test_code_that_does_not_compile_is_no_failed_test(tmp_path, monkeypatch, key):
    files, command = _BROKEN[key]
    project = _Project(tmp_path, monkeypatch, "a.txt", **files)
    said = "the code does not compile"
    for args in ({}, {"command": command}):
        result = project.run(REAL[key], code=1, **args)
        assert not result.ok and result.tests_state == NOT_BUILT and result.why == {"code": "build_failed"}
        assert f"{said[1:]}, no test ran" in result.output and result.shown.startswith("The code does not compile")
        assert project.agent._last_test_run["state"] == "failed" and said in project.agent._last_test_run["detail"]
        assert project.tests.open_reds()


def test_a_part_that_does_not_compile_beside_a_failed_test_says_both(tmp_path, monkeypatch):
    project = _Project(tmp_path, monkeypatch, "a.txt", **_GO)
    both = "FAIL\texample.com/x/a [build failed]\n--- FAIL: TestBad (0.00s)\nFAIL\nFAIL\texample.com/x/b\t0.01s\nFAIL\n"
    for args in ({}, {"command": "go test ./..."}):
        result = project.run(both, code=1, **args)
        assert "part of the code does not compile, and other tests failed" in result.output
        assert "a part of the code does not compile" in read_test_run(
            "run_shell" if args else "run_tests", args.get("command", ""), result)["detail"]
    assert "TestBad" in failing_ids(both)


@pytest.mark.parametrize("command, output", [
    ("pytest", "error: could not compile `x`\nFAILED tests/test_a.py::test_x - assert 1\n1 failed in 0.1s\n"),
    ("cargo test", "running 1 test\nerror: could not compile `ui`\ntest ui ... FAILED\n\ntest result: FAILED. 0 passed; 1 failed; "
                   "0 ignored; 0 measured; 0 filtered out; finished in 0.1s\n"),
    ("dotnet test", "  Failed A.Fix [2 ms]\n  Error Message:\n   // /0/Test0.cs(7,13): error CS0246: The type\n"
                    "   Collection: [Generated.g.cs(3,13): error CS0103: x]\n"
                    "Failed!  - Failed:     1, Passed:    11, Skipped:     0, Total:    12, Duration: 1 s - x.dll (net10.0)\n"),
    ("cargo test", "running 1 test\ntest compile_fails ... FAILED\n\ntest result: FAILED. 0 passed; 1 failed; 0 ignored\n"),
    ("go test ./...", "--- FAIL: TestA (0.00s)\n    a_test.go:3: got [build failed]\nFAIL\nFAIL\tx\t0.1s\n")])
def test_words_about_a_build_in_a_failed_test_are_no_build_error(command, output):
    assert read_failed(command, output) == ("", "")


@pytest.mark.parametrize("key, files, args", [
    ("maven_typo", _MAVEN, "-Dtest=Typo"), ("gradle_typo", _GRADLE, "--tests Typo")])
def test_a_filter_that_matches_nothing_is_no_failed_test(tmp_path, monkeypatch, key, files, args):
    project = _Project(tmp_path, monkeypatch, "a.txt", **files)
    program = "mvn" if files is _MAVEN else "gradle"
    for call in ({"extra_args": args}, {"command": f"{program} test {args}"}):
        result = project.run(REAL[key], code=1, **call)
        assert not result.ok and result.tests_state == NONE and "No test ran: no test matches" in result.output
    assert not project.tests.open_reds()


@pytest.mark.parametrize("file, files, args, output", [
    ("test_a.py", {}, {"path": "test_a.py"}, "==== 3 skipped in 0.01s ====\n"), ("test_a.py", {}, {}, "==== 3 skipped in 0.01s ====\n"),
    ("test_a.py", {}, {}, "==== 2 skipped, 3 deselected, 1 warning in 0.01s ====\n"),
    ("test_a.py", {}, {"command": "python -m unittest"}, "\nRan 2 tests in 0.0s\n\nOK (skipped=2)\n")])
def test_a_run_with_every_test_skipped_ran_no_test(tmp_path, monkeypatch, file, files, args, output):
    project = _Project(tmp_path, monkeypatch, file, **files)
    result = project.run(output, **args)
    assert result.ok and result.tests_state == NONE and not result.tests_ran
    assert "every test was skipped" in result.output and "Nothing matched" not in result.output
    assert "every test was skipped" in str(project.agent._tests_not_begun) and not project.proven()


@pytest.mark.parametrize("file, files, output, state", [
    ("test_a.py", {}, "==== 2 skipped, 3 xfailed in 0.01s ====\n", ""),
    ("a.c", {"Makefile": "test:\n"}, "==== 3 skipped in 0.01s ====\n", UNSURE),
    ("a.c", {"Makefile": "test:\n"}, "DONE 5 tests, 1 skipped in 0.123s\n", ""),
    ("a.c", {"Makefile": "test:\n"}, "5 tests, 0 failures, 1 skipped\n", ""),
    ("a.c", {"Makefile": "test:\n"}, "2 ok, 1 skipped\n", ""),
    ("a.txt", _GRADLE, "SUCCESS: Executed 5 tests in 1.2s (1 skipped)\n", "")])
def test_a_run_with_a_skipped_test_is_not_taken_for_an_empty_one(tmp_path, monkeypatch, file, files, output, state):
    result = _Project(tmp_path, monkeypatch, file, **files).run(output)
    assert result.ok and result.tests_state == state and "No test ran" not in result.output


_PASSED, _ALL_SKIPPED = "==== 3 passed in 0.1s ====\n", "==== 1 skipped in 0.1s ====\n"
_TWO, _TWO_SKIPPED = "Ran 2 tests in 0.1s\n\nOK\n", "Ran 2 tests in 0.1s\n\nOK (skipped=2)\n"
_NET_PASSED = "Passed!  - Failed:     0, Passed:     1, Skipped:     0, Total:     1, Duration: 3 ms - x.dll (net10.0)\n"


@pytest.mark.parametrize("command, output", [
    ("pytest tests/a && pytest tests/b", _PASSED + _ALL_SKIPPED), ("tox", _ALL_SKIPPED + _PASSED),
    ("python -m unittest a && python -m unittest b", "Ran 5 tests in 0.1s\n\nOK\n\nRan 1 test in 0.1s\n\nOK (skipped=1)\n"),
    ("tox", _TWO + _TWO_SKIPPED), ("tox", _TWO_SKIPPED + _TWO), ("tox", "==== 2 xfailed in 0.1s ====\n" + _ALL_SKIPPED),
    ("tox", _ALL_SKIPPED + "==== 2 xpassed in 0.1s ====\n"),
    *[("pytest tests/b", ran + _ALL_SKIPPED) for ran in (
        "ok  \texample.com/p\t0.012s\n", _NET_PASSED, "[INFO] Tests run: 3, Failures: 0, Errors: 0, Skipped: 0\n",
        "OK (3 tests, 3 assertions)\n", "3 examples, 0 failures\n")]])
def test_one_skipped_part_does_not_hide_the_passed_tests_of_another(command, output):
    assert read_run(command, output)[0] == UNREAD
    assert verify.unproven(command, 0, output) == ("", "")


@pytest.mark.parametrize("output", [
    _ALL_SKIPPED, _TWO_SKIPPED, _TWO_SKIPPED + _TWO_SKIPPED, _TWO_SKIPPED.replace("\n", "\r\n"),
    "ok  \tx\t0.1s [no tests to run]\n" + _ALL_SKIPPED, "?   \tx\t[no test files]\n" + _ALL_SKIPPED])
def test_only_skipped_tests_are_still_seen(output):
    assert all_skipped(output) and read_run("tox", output) == (NONE, "every test was skipped")


_FOO = "> No tests found for given includes: [FooTest](--tests filter)\n"


@pytest.mark.parametrize("command, output", [
    ("gradle test --continue --tests FooTest", "> Task :a:test FAILED\n\nFooTest > bad() FAILED\n    java.lang.AssertionError\n\n"
                                               "1 test completed, 1 failed\n> Task :b:test FAILED\n" + _FOO),
    ("gradle test --tests FooTest", "> Task :a:test\n> Task :b:test FAILED\n" + _FOO),
    ("mvn test -fae -Dtest=FooTest", "[ERROR] Tests run: 1, Failures: 1, Errors: 0, Skipped: 0\n"
                                     '[ERROR] No tests matching pattern "FooTest" were executed!\n'),
    ("npm test --workspaces", "> api@1.0.0 test\nError: no test specified\n\n> web@1.0.0 test\nTests:       1 failed, 2 passed, 3 total\n"),
    ("dotnet test", "MSBUILD : error MSB1003: Specify a project or solution file.\n"),
    ("dotnet test", "x.targets(1,1): error MSB3027: Could not copy x.dll. The file is locked.\n"),
    ("cargo clippy -- -D warnings && cargo test", "error: unused\nerror: could not compile `x` (lib) due to 1 previous error\n")])
def test_another_part_or_program_does_not_hide_a_failure(tmp_path, monkeypatch, command, output):
    project = _Project(tmp_path, monkeypatch, "a.txt", **_GRADLE)
    result = project.run(output, code=1, command=command)
    assert not result.ok and result.tests_state == "" and project.tests.open_reds()


@pytest.mark.parametrize("line", [
    "CSC : error CS5001: no Main [/w/x.csproj::TargetFramework=net8.0]", "C:\\w\\A.fs(1,6): error FS0039: Wert [C:\\w\\x.fsproj]",
    "C:\\w\\[old]\\P.cs(1,1): error CS0103: no x [C:\\w\\[old]\\app.csproj]"])
def test_a_line_of_msbuild_is_a_build_error(line):
    assert read_failed("dotnet test", line + "\n")[0] == NOT_BUILT


def test_entering_a_folder_first_changes_no_reason():
    assert read_failed("cd app && cargo test", REAL["cargo_broken"])[0] == NOT_BUILT


_STUB = '{"scripts": {"test": "echo \\"Error: no test specified\\" && exit 1"}}'


@pytest.mark.parametrize("text", [
    '{"scripts": {"test": "jest",}', '{"scripts": {"test": "node t.js || echo no test specified"}}',
    '{"scripts": {"test": "node t.js || (echo no test specified && exit 1)"}}'])
def test_any_other_package_json_is_left_to_npm(tmp_path, monkeypatch, text):
    project = _Project(tmp_path, monkeypatch, "a.js", **{"package.json": text})
    result = project.run("a test failed\n", code=1, runner="npm")
    assert not result.ok and "a test failed" in result.output and project.tests.open_reds()


def test_a_package_json_with_a_byte_order_mark_is_read(tmp_path):
    (tmp_path / "package.json").write_text('{"scripts": {"test": "jest"}}', encoding="utf-8-sig")
    assert shell._has_js_test_script(tmp_path) and shell._script_runner_takes_no_tests_flag(tmp_path)


@pytest.mark.parametrize("text", [_STUB, "[]", '{"scripts": []}'])
def test_the_test_script_npm_init_writes_is_not_run(tmp_path, monkeypatch, text):
    monkeypatch.setattr(shell, "resolve_tool", lambda name, project=None: f"/bin/{name}")
    monkeypatch.setattr(shell, "run_subprocess", lambda *a, **k: pytest.fail("a program was started"))
    (tmp_path / "package.json").write_text(text)
    result = shell.tool_run_tests(tmp_path, runner="npm")
    assert result.ok and result.tests_state == NONE and "package.json has no test script yet" in result.output


@pytest.mark.parametrize("code", [0, 1])
def test_the_text_of_npms_placeholder_is_no_test(tmp_path, monkeypatch, code):
    project = _Project(tmp_path, monkeypatch, "a.js", **{"package.json": _STUB})
    result = project.run("\n> a@1.0.0 test\n> echo\n\nError: no test specified\n", code=code, command="npm test")
    assert result.tests_state == NONE and not project.proven() and not project.tests.open_reds()


def test_a_german_dotnet_never_gives_a_wrong_answer():
    assert read_tests("dotnet", REAL["german_ok"])[0] == "ran"
    assert read_tests("dotnet", REAL["german_none"])[0] == UNSURE
    without_xunit = "\n".join(ln for ln in REAL["german_fail"].split("\n") if "[FAIL]" not in ln)
    assert failing_ids(without_xunit) == frozenset()
    passed = "  Bestanden ATests.Good [1 ms]\n" + without_xunit
    assert failing_ids(passed) == frozenset()


@pytest.mark.parametrize("command, english", [
    ("dotnet test", True), ("make test", True), (["npm", "test"], True), ("cargo test", False), ("ls", False)])
def test_dotnet_is_asked_for_english_also_behind_another_program(command, english):
    env = english_env(command, {"A": "1"})
    assert env["A"] == "1" and (env.get("DOTNET_CLI_UI_LANGUAGE") == "en") is english


def _build_folder(root, types: str, **files) -> Path:
    build = root / "build"
    for name, age in files.items():
        file = build / name.replace("__", "/")
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text("")
        os.utime(file, (1_700_000_000 - age, 1_700_000_000 - age))
    build.mkdir(exist_ok=True)
    kinds = f"CMAKE_CONFIGURATION_TYPES:STRING={types}\n" if types else "CMAKE_BUILD_TYPE:STRING=\n"
    (build / "CMakeCache.txt").write_text(f"CMAKE_HOME_DIRECTORY:INTERNAL={root.as_posix()}\n{kinds}")
    return build


_ALL = "Debug;Release;MinSizeRel"


@pytest.mark.parametrize("types, files, extra, kind", [
    (_ALL, {}, "", "Debug"), ("Fast;Small", {}, "", "Fast"), ("", {"app__Release__a": 1}, "", None),
    (_ALL, {"Release__a.exe": 5}, "", "Release"), (_ALL, {"Debug__a.exe": 9, "a.dir__Release__a.obj": 5}, "", "Release"),
    (_ALL, {"Debug__a.exe": 1, "Release__a.exe": 5}, "", "Debug"), (_ALL, {"src__core__Release__a.obj": 5}, "", "Release"), (_ALL, {"Debug__a.exe": 1}, "-C Release", "Release"),
    (_ALL, {}, "-R good --build-config MinSizeRel", "MinSizeRel")])
def test_cmake_builds_and_tests_one_build_type(tmp_path, monkeypatch, types, files, extra, kind):
    monkeypatch.setattr(testrunners, "_which", lambda name, cwd: f"/bin/{name}")
    (tmp_path / "CMakeLists.txt").write_text("project(x C)\n")
    _build_folder(tmp_path, types, **files)
    plan = testrunners.with_build_type(testrunners.build_plan("cmake", tmp_path), extra)
    (_, build), (_, test) = plan.steps
    assert build == ("/bin/cmake", "--build", "build", *(("--config", kind) if kind else ()))
    ran = [*test, *extra.split()]
    asked = [ran[i + 1] for i, word in enumerate(ran) if word in ("-C", "--build-config")]
    assert asked[-1:] == ([kind] if kind else [])
    assert (f"Build type: {kind}." in plan.note) is bool(kind)


@pytest.mark.parametrize("build, config", [({"configuration": "Release"}, ()), ({}, ("--config", "Debug"))])
def test_the_tests_of_a_folder_use_the_build_type_of_the_preset(tmp_path, monkeypatch, build, config):
    monkeypatch.setattr(testrunners, "_which", lambda name, cwd: f"/bin/{name}")
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "CMakeLists.txt").write_text("")
    (tmp_path / "CMakeLists.txt").write_text("project(x C)\nadd_subdirectory(tests)\n")
    _build_folder(tmp_path, _ALL, Debug__a=1)
    (tmp_path / "CMakePresets.json").write_text(json.dumps({
        "configurePresets": [{"name": "c", "binaryDir": "${sourceDir}/build"}],
        "buildPresets": [{"name": "b", "configurePreset": "c", **build}], "testPresets": [{"name": "t", "configurePreset": "c"}]}))
    steps = testrunners.build_plan("cmake", tmp_path, subdir="tests").steps
    assert steps[1][1] == ("/bin/cmake", "--build", "--preset", "b", *config)
    assert steps[2][1][-2:] == ("-C", build.get("configuration", "Debug"))


def test_a_module_of_rust_is_no_file(tmp_path, monkeypatch):
    project = _Project(tmp_path, monkeypatch, "a.rs", **_CARGO)
    project.run(_TYPED["cargo without output"][0], code=101)
    (red,) = project.tests.open_reds()
    assert red.names == {"db::refused", "late"} and "db" not in red.failing
    assert "db::refused" in red.label()


@pytest.mark.parametrize("name, label", [
    ("test_a (__main__.T.test_a)", "test_a"), ("test_s (test_a.T.test_s) (i=1)", "test_s (i=1)"),
    ("test_s (test_a.T.test_s) [so far] (i=2)", "test_s [so far] (i=2)"), ("tests/test_a.py::test_x", "test_x in tests/test_a.py"),
    ("Sum adds (fast)", "Sum adds (fast)"), ("src/lib.rs - m::g (line 9)", "src/lib.rs - m::g (line 9)"),
    ("db::refused", "db::refused"), ("A.Adds(x: 1, y: 2)", "A.Adds(x: 1, y: 2)")])
def test_a_failed_test_is_shown_by_a_readable_name(tmp_path, name, label):
    from localm.plugins.coder.session_tests import TestRun
    assert TestRun("run_shell", {}, "", "failed", "key", tmp_path, names={name}).label() == label


def test_two_tests_that_fail_in_turn_end_the_fix_rounds():
    rounds, asked = FixRounds(), 0
    outputs = [f"test {name} ... FAILED\ntest result: FAILED. 1 passed; 1 failed\n" for name in ("a::one", "b::two")]
    while rounds.ask_again(failing_ids(outputs[asked % 2])):
        asked += 1
        assert asked <= MAX_FIX_ROUNDS
    assert asked == MAX_FIX_ROUNDS == 8
