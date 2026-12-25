# SPDX-License-Identifier: AGPL-3.0-or-later
"""What the coder knows about test files in each language: how they are named, when
one got weaker, which of them cover a changed file, how they are run before a task
ends, and what a run of all of them proves."""

from __future__ import annotations

from pathlib import Path

import pytest

from localm.plugins.coder import languages, project_checks
from localm.plugins.coder.review_guard import classify_sensitive_changes
from localm.plugins.coder.session_tests import (
    SessionTests, covering_tests, lines_only_in, run_session_tests, test_file_kind as kind_of)
from localm.plugins.coder.testrunners import picked
from localm.plugins.coder.tools import shell
from localm.plugins.coder.tools.base import SubprocessResult
from tests.plugins.coder.test_empty_test_runs import _session
from tests.plugins.coder.test_loose_call_format import _xml

_NAMED = {
    "python": ("test_a.py", "pkg/a_test.py"), "go": ("a_test.go", "pkg/a_test.go"),
    "js": ("a.test.js", "a.spec.mts", "a.test.cjs", "a_test.ts", "test.js", "src/a.test.tsx"),
    "rust": ("tests/a.rs", "crates/x/tests/big/main.rs", "src/tests.rs"),
    "jvm": ("ATest.java", "src/test/java/x/TestA.java", "AuditIT.java", "ASpec.kt", "ATests.kt"),
    "dotnet": ("UserTests.cs", "UnitTest1.cs", "A.Tests/ATests.fs"),
    "c": ("test_a.c", "a_test.cc", "foo_unittest.cpp", "tests/test-tokenizer-0.cpp", "FooTest.cxx"),
}
_NOT_NAMED = ("a.go", "latest.go", "src/lib.rs", "tests/common/mod.rs", "Contest.java", "EXIT.java", "A.kt", "build.gradle.kts",
              "Latest.cs", "Program.fs", "latest.c", "attest.cc", "test_a.h", "contest.js", "a.ts", "conftest.py", "a_spec.rb")


@pytest.mark.parametrize("family, path", [(family, path) for family, paths in _NAMED.items() for path in paths])
def test_a_test_file_is_known_by_its_name(family, path):
    assert kind_of(path) == family == kind_of(path.replace("/", "\\"))
    assert classify_sensitive_changes([path])["tests"] == [path]


@pytest.mark.parametrize("path", _NOT_NAMED)
def test_other_files_are_no_test_files(path):
    assert kind_of(path) is None


def test_a_file_of_rust_that_holds_tests_is_one(tmp_path):
    for name, text in {"a.rs": "fn f() {}\n// #[test]\n", "b.rs": "mod t {\n    #[test]\n    fn a() {}\n}\n",
                       "c.rs": "#[tokio::test]\nasync fn a() {}\n"}.items():
        (tmp_path / name).write_text(text, encoding="utf-8")
    assert [kind_of(name, tmp_path) for name in ("a.rs", "b.rs", "c.rs", "gone.rs")] == [None, "rust", "rust", None]


# Test file: lines that assert something, lines that switch a test off, lines that do neither.
_LINES = {
    "a_test.go": (['t.Fatal("x")', 't.Errorf("%d", x)', "if got != 5 {", "assert.Equal(t, 1, x)"],
                  ['t.Skip("later")', "t.SkipNow()", "//go:build ignore", "if false {"],
                  ["msg := err.Error()", 't.Run("a", f)', '// t.Fatal("x")', "// t.Skip()"]),
    "tests/a.rs": (["assert_eq!(1, x);", "prop_assert!(x);", 'panic!("x");'],
                   ["#[ignore]", '#[ignore = "slow"]', "#[should_panic]", "if false {"], ["let x = f();", "// assert!(x);", "// #[ignore]", "#[test]"]),
    "ATest.java": (["assertEquals(1, x);", 'fail("x");', "verify(m).run();"],
                   ["@Disabled", '@Ignore("x")', "@Test(enabled = false)", "assumeTrue(x);", "if (false) {"],
                   ["int x = f();", "void shouldThrowWhenEmpty() {", "// assertTrue(x);", "* assertTrue(x);", "@Test"]),
    "ATest.kt": (["assertEquals(1, x)", "x shouldBe 3"], ["@Disabled", 'xtest("a") {'], ["fun shouldBeFine() {", "val x = f()"]),
    "ATests.cs": (["Assert.Equal(1, x);", "CollectionAssert.AreEqual(a, b);", "x.Should().Be(1);"],
                  ['[Fact(Skip = "x")]', "[Ignore]", '[Test, Ignore("x")]', "#if false", "if (false) {"], ["var x = F();", "[Fact]", "// Assert.True(x);"]),
    "ATests.fs": (["Assert.Equal(1, x)", "x |> should equal 1", "x =! 1"], ['[<Fact(Skip = "x")>]', "[<Ignore>]", "if false then"],
                  ["let x = f ()", "[<Fact>]"]),
    "test_a.c": (["assert(x == 1);", "TEST_ASSERT_EQUAL(1, x);"], ["#if 0", "TEST_IGNORE();", "if (0) {"],
                 ["#include <assert.h>", "#if 1", "int x = f();", "// assert(x);"]),
    "a_test.cc": (["EXPECT_EQ(1, x);", "REQUIRE(x);"], ["GTEST_SKIP();", "TEST(A, DISABLED_b) {"], ["TEST(A, b) {", "/* EXPECT_EQ(1, x); */"]),
    "a.test.ts": (["expect(x).toBe(1);", "assert.equal(1, x);"],
                  ["it.skip('a', f);", "xit('a', f);", "test('a', { skip: true }, f);", "Deno.test.ignore('a', f);", "if (false) {"],
                  ["run(x);", "it('a', f);", "// expect(x).toBe(1);"]),
    "test_a.py": (["assert x == 1", "with pytest.raises(E):", "self.assertEqual(1, x)"], ["@pytest.mark.skip", "if False:", "self.skipTest('x')"],
                  ["run(x)", "# assert x", "# @pytest.mark.skip"]),
}


@pytest.mark.parametrize("path", _LINES)
def test_what_a_weaker_test_has_lost_is_seen(path):
    asserts, off, neither = _LINES[path]
    before, after = "\n".join([*neither, *asserts]), "\n".join([*neither, *off])
    assert lines_only_in(before, after, path, "asserts") == asserts
    assert lines_only_in(after, before, path, "switches_off") == off
    assert not lines_only_in(before, before, path, "asserts") and not lines_only_in(after, after, path, "switches_off")


def test_every_language_with_test_files_says_what_asserts_and_what_switches_off():
    told = {lang.name for lang in languages.ALL if lang.test_files}
    assert told == {lang.name for lang in languages.KNOWN} == {lang.name for lang in languages.ALL if lang.asserts and lang.switches_off}


# --- which tests cover a changed file --------------------------------------------------------------------- #

def _put(folder: Path, files: dict) -> Path:
    for name, text in files.items():
        (folder / name).parent.mkdir(parents=True, exist_ok=True)
        (folder / name).write_text(text, encoding="utf-8")
    return folder


_GO = {"go.mod": "module x\n", "a.go": "package x\n", "a_test.go": "package x\n\nfunc TestA(t *testing.T) {\n\tif f() != 1 {\n\t\tt.Fatal(1)\n\t}\n}\n",
       "pkg/b.go": "package pkg\n", "pkg/b_test.go": "package pkg\n\nfunc TestB(t *testing.T) {}\nfunc TestC(t *testing.T) {}\n"}
_JAVA = {"pom.xml": "<project/>", "src/main/java/A.java": "class A {}\n", "src/test/java/ATest.java": "class ATest {}\n"}
_RUST = {"Cargo.toml": "[package]\n", "src/lib.rs": "pub mod parse;\n", "src/parse.rs": "\n", "src/unit.rs": "#[test]\nfn u() {}\n",
         "tests/api.rs": "use x::f;\n", "tests/words.rs": "use x::parse::word;\n"}
_NET = {"App/User.cs": "class User {}\n", "App.Tests/App.Tests.csproj": "", "App.Tests/UserTests.cs": "public class UserTests {}\n",
        "App.Tests/OtherTests.cs": "public class OtherTests { User u; }\n"}
_C = {"src/a.c": "int a;\n", "src/a.h": "\n", "src/b.cc": "\n", "tests/test_all.c": '#include "../src/a.h"\n', "tests/b_test.cc": "\n"}


@pytest.mark.parametrize("files, changed, tests", [
    (_GO, "a.go", ["a_test.go"]), (_GO, "pkg/b.go", ["pkg/b_test.go"]), (_JAVA, "src/main/java/A.java", ["src/test/java/ATest.java"]),
    ({"A.kt": "", "ASpec.kt": "", "BTest.kt": "val a = A()\n", "CTest.kt": "val a = Ab()\n"}, "A.kt", ["ASpec.kt", "BTest.kt"]),
    (_RUST, "src/lib.rs", ["tests/api.rs", "tests/words.rs"]), (_RUST, "src/parse.rs", ["tests/words.rs"]), (_RUST, "src/unit.rs", ["src/unit.rs"]),
    (_NET, "App/User.cs", ["App.Tests/UserTests.cs", "App.Tests/OtherTests.cs"]), (_C, "src/a.c", ["tests/test_all.c"]),
    (_C, "src/b.cc", ["tests/b_test.cc"]), ({"a.mjs": "", "a.test.mjs": ""}, "a.mjs", ["a.test.mjs"]),
    ({"a.mts": "", "b.test.mts": "import {f} from './a.mts'\n"}, "a.mts", ["b.test.mts"]), ({"A.java": "", "BTest.java": ""}, "A.java", [])])
def test_the_tests_that_cover_a_changed_file(tmp_path, files, changed, tests):
    assert covering_tests(_put(tmp_path, files), [changed]) == (tests, [] if tests else [changed])


# --- how they are run ------------------------------------------------------------------------------------- #

@pytest.fixture
def programs(monkeypatch):
    """Every program is there; each run prints ``programs.text`` and ends with ``programs.code``."""
    class Programs:
        text, code = "", 0

        def __init__(self):
            self.ran = []

        def run(self, argv, cwd, **_):
            self.ran.append((" ".join(argv[1:]), Path(cwd).name))
            return SubprocessResult(ok=self.code == 0, returncode=self.code, stdout=self.text, stderr="")
    there = Programs()
    monkeypatch.setattr(shell, "run_subprocess", there.run)
    monkeypatch.setattr(shell, "resolve_tool", lambda name, project=None: f"/bin/{name}")
    return there


_CLASS_PICK = "-Dsurefire.failIfNoSpecifiedTests=false -Dtest="
_MAVEN_OK = "[INFO] Tests run: 1, Failures: 0, Errors: 0, Skipped: 0\n"
_NET_OK = "Passed!  - Failed:     0, Passed:     1, Skipped:     0, Total:     1, Duration: 3 ms - x.dll (net10.0)\n"
_CARGO_OK = "running 1 test\ntest result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out\n"
_RUNS = {   # files of the project, the test files, what is started and the folder below the project, its output
    "go": (_GO, ["a_test.go", "pkg/b_test.go"], [("test . -run ^(TestA)$", ""), ("test ./pkg -run ^(TestB|TestC)$", "")], "ok  \tx\t0.1s\n"),
    "maven": (_JAVA, ["src/test/java/ATest.java"], [(f"-B -ntp test {_CLASS_PICK}ATest", "")], _MAVEN_OK),
    "a module of maven": ({"pom.xml": "<project><module>core</module></project>", "core/pom.xml": "<project/>", "core/src/CTest.java": "class CTest {}\nclass Help {}\n"},
                          ["core/src/CTest.java"], [(f"-B -ntp -pl core -am -Dsurefire.failIfNoSpecifiedTests=false test {_CLASS_PICK}CTest,Help", "")], _MAVEN_OK),
    "gradle with a settings file alone": ({"settings.gradle.kts": 'include("app")\n', "app/build.gradle.kts": "", "app/ATest.kt": "class ATest\n"},
                                          ["app/ATest.kt"], [(":app:test --console=plain --tests ATest", "")], "> Task :app:test\n"),
    "dotnet": (_NET, ["App.Tests/UserTests.cs", "App.Tests/OtherTests.cs"],
               [("test --filter FullyQualifiedName~UserTests|FullyQualifiedName~OtherTests", "App.Tests")], _NET_OK),
    "fsharp": ({"T/T.fsproj": "", "T/ATests.fs": "module ATests\n"}, ["T/ATests.fs"], [("test --filter FullyQualifiedName~ATests", "T")], _NET_OK),
    "cargo": (_RUST, ["tests/api.rs", "tests/words.rs"], [("test --color=never --test api --test words", "")], _CARGO_OK),
    "cargo, tests inside": (_RUST, ["src/unit.rs", "tests/api.rs"], [("test --color=never", "")], _CARGO_OK),
    "make": ({**_C, "Makefile": "test:\n\t./t\n"}, ["tests/b_test.cc"], [("test", "")], "1 passed\n"),
}


@pytest.mark.parametrize("case", _RUNS)
def test_the_tests_of_changed_files_are_run_by_the_tool_of_the_project(tmp_path, programs, case):
    files, tests, started, programs.text = _RUNS[case]
    outcome = run_session_tests(_put(tmp_path, files), tests)
    assert programs.ran == [(command, folder or tmp_path.name) for command, folder in started]
    assert (outcome.state, outcome.unrun) == ("passed", [])


_RED = {
    "go": (_GO, "a_test.go", "--- FAIL: TestA (0.00s)\n    a_test.go:5: 1\nFAIL\nFAIL\tx\t0.1s\n"),
    "java": (_JAVA, "src/test/java/ATest.java", "[ERROR] ATest.bad -- Time elapsed: 0.02 s <<< FAILURE!\nx\n[ERROR] Tests run: 2, Failures: 1, Errors: 0, Skipped: 0\n"),
    "kotlin": ({"build.gradle.kts": "", "ATest.kt": ""}, "ATest.kt", "> Task :test FAILED\n\nATest > bad() FAILED\n    x at ATest.kt:1\n\n2 tests completed, 1 failed\n"),
    "csharp": (_NET, "App.Tests/UserTests.cs", "  Failed UserTests.Bad [2 ms]\n  Error Message:\n   x\n" + _NET_OK.replace("Passed!", "Failed!").replace("Failed:     0", "Failed:     1")),
    "rust": (_RUST, "src/unit.rs", "running 1 test\ntest u ... FAILED\n\ntest result: FAILED. 0 passed; 1 failed; 0 ignored; 0 measured; 0 filtered out\n"),
    "c": ({**_C, "Makefile": "test:\n\t./t\n"}, "tests/test_all.c", "make: *** [Makefile:2: test] Error 1\n"),
    "a build that fails": (_GO, "a_test.go", "# x\n./a.go:3:2: undefined: g\nFAIL\tx [build failed]\nFAIL\n"),
}


@pytest.mark.parametrize("case", _RED)
def test_a_failed_test_of_a_changed_file_is_handed_back(tmp_path, programs, case):
    files, test, programs.text = _RED[case]
    programs.code = 1
    outcome = run_session_tests(_put(tmp_path, files), [test])
    assert outcome.state == "failed" and [row[0] for row in outcome.failed_runs] == [[test]]
    assert programs.text.strip() in outcome.failed_runs[0][2]


@pytest.mark.parametrize("files, test, text, code", [
    (_JAVA, "src/test/java/ATest.java", _MAVEN_OK.replace("run: 1", "run: 0"), 0),
    (_JAVA, "src/test/java/ATest.java", "[ERROR] Failed to execute goal on project x: Could not resolve dependencies for project x\n", 1),
    (_RUST, "tests/api.rs", "error: failed to get `serde` as a dependency of package `x`\n", 101),
    (_NET, "App.Tests/UserTests.cs", "error NU1101: Unable to find package xunit.\n", 1),
    (_GO, "a_test.go", "ok  \tx\t0.1s [no tests to run]\n", 0)])
def test_a_run_that_tested_nothing_is_neither_passed_nor_failed(tmp_path, programs, files, test, text, code):
    programs.text, programs.code = text, code
    outcome = run_session_tests(_put(tmp_path, files), [test])
    assert programs.ran and (outcome.state, outcome.unrun, outcome.failed_runs) == ("inconclusive", [test], [])


@pytest.mark.parametrize("files, test, said", [
    ({"CMakeLists.txt": "project(x C)\n", "test_a.c": ""}, "test_a.c", "ctest needs a build folder first"),
    ({"ATest.java": ""}, "ATest.java", "no test tool for ATest.java")])
def test_what_cannot_be_run_says_why_and_starts_nothing(tmp_path, programs, files, test, said):
    outcome = run_session_tests(_put(tmp_path, files), [test])
    assert not programs.ran and outcome.state == "inconclusive" and said in outcome.output


def test_a_go_file_without_a_test_runs_the_tests_of_its_package(tmp_path, programs):
    programs.text = "ok  \tx\t0.1s\n"
    run_session_tests(_put(tmp_path, {**_GO, "pkg/help_test.go": "package pkg\n"}), ["pkg/help_test.go"])
    assert programs.ran == [("test ./pkg -run .", tmp_path.name)]


def test_a_filter_the_test_platform_does_not_know_is_not_given(tmp_path):
    _put(tmp_path, {"global.json": '{"test": {"runner": "Microsoft.Testing.Platform"}}', "T/ATests.cs": ""})
    assert picked("dotnet", tmp_path / "T", ["ATests.cs"]) == [(["ATests.cs"], ".", "")]


def test_too_many_classes_for_one_command_run_all_tests(tmp_path):
    names = [f"{'Long' * 20}{i}Test.java" for i in range(90)]
    assert picked("maven", tmp_path, names) == [(names, ".", "")]


def test_the_question_names_the_test_tool_of_each_part(tmp_path, monkeypatch):
    monkeypatch.setattr(shell, "resolve_tool", lambda name, project=None: f"/bin/{name}")
    _put(tmp_path, {**{f"g/{name}": text for name, text in _GO.items()}, **{f"j/{name}": text for name, text in _JAVA.items()},
                    "c/CMakeLists.txt": "project(x C)\n", "c/test_a.c": ""})
    assert project_checks.folder_checks(tmp_path, None) == ["go test", "mvn test"]


# --- what a run proves ------------------------------------------------------------------------------------ #

def _record(tmp_path, files, changed, command, output, code=0) -> SessionTests:
    tests = SessionTests(_put(tmp_path, files))
    tests.begin()
    _put(tmp_path, {name: files[name] + "\n// changed\n" for name in changed})
    tests.record("run_shell", {"command": command}, {"state": "failed" if code else "passed", "detail": ""}, output)
    return tests


@pytest.mark.parametrize("files, changed, command, passes", [
    (_GO, ["a.go", "pkg/b.go"], "go test ./...", True), (_GO, ["a.go", "pkg/b.go"], "go test ./pkg/...", False),
    (_GO, ["pkg/b.go"], "go test ./pkg/...", True), (_GO, ["pkg/b.go"], "go test ./pkg", True), (_GO, ["pkg/b.go"], "go test", False),
    (_JAVA, ["src/main/java/A.java"], "mvn test", True), (_JAVA, ["src/main/java/A.java"], "mvn test -Dtest=ATest", False),
    (_RUST, ["src/lib.rs", "src/unit.rs"], "cargo test", True), (_RUST, ["src/lib.rs"], "cargo test --test api", False),
    (_NET, ["App/User.cs"], "dotnet test", True), (_C, ["src/a.c", "src/b.cc"], "make test", True), (_C, ["src/a.c"], "ctest", True),
    (_C, ["src/a.c"], "pytest", False), (_GO, ["a.go"], "npm test", False)])
def test_what_a_green_run_proves_about_a_file_with_tests(tmp_path, files, changed, command, passes):
    tests = _record(tmp_path, files, changed, command, "")
    assert tests.passes() is passes and tests.uncovered == []


@pytest.mark.parametrize("files, changed, command, again", [
    (_JAVA, "src/main/java/A.java", "mvn test -Dtest=ATest", ["src/test/java/ATest.java"]),
    (_JAVA, "src/main/java/A.java", "gradle test --tests ATest", ["src/test/java/ATest.java"]),
    (_GO, "a.go", "go test -run TestA ./...", ["a_test.go"]), (_RUST, "src/parse.rs", "cargo test --test api", ["tests/words.rs"]),
    (_RUST, "src/parse.rs", "cargo test word", ["tests/words.rs"]),
    (_NET, "App/User.cs", "dotnet test --filter UserTests", ["App.Tests/OtherTests.cs", "App.Tests/UserTests.cs"]),
    (_GO, "a.go", "go test -tags slow ./...", [])])
def test_a_run_of_picked_tests_is_followed_by_one_of_the_covering_files(tmp_path, files, changed, command, again):
    tests = _record(tmp_path, files, [changed], command, "")
    assert not tests.passes() and tests.to_rerun() == ([], again)


def test_go_test_in_a_folder_says_nothing_about_the_folders_below(tmp_path):
    files = {**_GO, "pkg/deep/c.go": "package deep\n", "pkg/deep/c_test.go": "package deep\n"}
    tests = _record(tmp_path, files, ["pkg/deep/c.go"], "go test ./pkg", "")
    assert not tests.passes() and tests.to_rerun()[1] == ["pkg/deep/c_test.go"]


@pytest.mark.parametrize("files, test, command, output", [
    (_GO, "pkg/b_test.go", "go test ./...", "--- FAIL: TestB (0.00s)\n    b_test.go:3: 1\nFAIL\nFAIL\tx/pkg\t0.1s\n"),
    (_JAVA, "src/test/java/ATest.java", "gradle test", "ATest > bad() FAILED\n    x at ATest.java:1\n\n2 tests completed, 1 failed\n"),
    (_RUST, "src/unit.rs", "cargo test", "running 1 test\ntest u ... FAILED\n\nthread 'u' panicked at src/unit.rs:2:10:\nx\n\ntest result: FAILED. 0 passed; 1 failed\n"),
    (_NET, "App.Tests/UserTests.cs", "dotnet test", "  Failed UserTests.Bad [2 ms]\n     at UserTests.Bad() in {root}/App.Tests/UserTests.cs:line 1\n"),
    (_C, "tests/b_test.cc", "ctest", "/x/y/tests/b_test.cc:7: Failure\n1/1 Test #1: b ....***Failed  0.02 sec\n\n0% tests passed, 1 tests failed out of 1\n")])
def test_the_file_of_a_failed_test_is_known_and_watched(tmp_path, files, test, command, output):
    tests = _record(tmp_path, files, [], command, output.replace("{root}", tmp_path.as_posix()), code=1)
    assert [red.failing for red in tests.open_reds()] == [{test}] and test in tests.baseline


def test_a_whole_task_in_go_runs_the_covering_test_until_it_passes(tmp_path, monkeypatch):
    _put(tmp_path, _GO)
    edit = [_xml("write_file", path="a.go", content=f"package x\n\nfunc f() int {{ return {n} }}\n") for n in (2, 1)]
    red = "--- FAIL: TestA (0.00s)\n    a_test.go:5: 1\nFAIL\nFAIL\tx\t0.1s\nFAIL\n"
    agent, answer, backend, _events = _session(tmp_path, monkeypatch, [edit[0], "Done.", edit[1], "Done."], [(1, red), (0, "ok  \tx\t0.1s\n")])
    assert agent.last_run_ok and "[tests pass]" in answer and "session tests passed: a_test.go" in answer
    assert len(backend.calls) == 4 and "a_test.go:5: 1" in str(backend.calls[2])


def test_a_test_in_go_that_was_weakened_after_it_failed_is_asked_about(tmp_path, monkeypatch):
    _put(tmp_path, _GO)
    replies = [_xml("write_file", path="a.go", content="package x\n\nfunc f() int { return 2 }\n"), _xml("run_tests"),
               _xml("edit_file", path="a_test.go", old="\tif f() != 1 {\n\t\tt.Fatal(1)\n\t}\n", new="\tf()\n"), _xml("run_tests"), "Done.",
               "The assertion was wrong."]
    red = "--- FAIL: TestA (0.00s)\n    a_test.go:5: 1\nFAIL\nFAIL\tx\t0.1s\nFAIL\n"
    _agent, answer, backend, _events = _session(tmp_path, monkeypatch, replies, [(1, red), (0, "ok  \tx\t0.1s\n")])
    assert len(backend.calls) == 6 and "[tests weakened]" in str(backend.calls[5])
    assert "a_test.go was changed after it failed: if f() != 1 {; t.Fatal(1)" in answer
    assert "review these by hand" in answer
