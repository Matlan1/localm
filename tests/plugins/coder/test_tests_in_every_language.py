# SPDX-License-Identifier: AGPL-3.0-or-later
"""What the coder knows about test files in each language: how they are named, when
one got weaker, which of them cover a changed file, how they are run before a task
ends, and what a run of all of them proves."""

from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from localm.plugins.coder import languages, own_run, project_checks, testrunners, verify
from localm.plugins.coder.review_guard import classify_sensitive_changes
from localm.plugins.coder.run_end import end_of
from localm.plugins.coder.session_tests import (
    SessionRun, SessionTests, covering_tests, lines_only_in, run_session_tests, test_file_kind as kind_of, tests_feedback as feedback)
from localm.plugins.coder.testrunners import picked
from localm.plugins.coder.tools import base, shell
from localm.plugins.coder.tools.base import SubprocessResult
from tests.plugins.coder.test_empty_test_runs import _agent, _Backend, _session
from tests.plugins.coder.test_loose_call_format import _xml

_NAMED = {
    "python": ("test_a.py", "pkg/a_test.py"), "go": ("a_test.go", "pkg/a_test.go"),
    "js": ("a.test.js", "a.spec.mts", "a.test.cjs", "a_test.ts", "test.js", "src/a.test.tsx"),
    "rust": ("tests/a.rs", "crates/x/tests/big/main.rs", "src/tests.rs"),
    "jvm": ("ATest.java", "src/test/java/x/TestA.java", "AuditIT.java", "ASpec.kt", "ATests.kt"),
    "dotnet": ("UserTests.cs", "UnitTest1.cs", "A.Tests/ATests.fs"),
    "c": ("test_a.c", "a_test.cc", "foo_unittest.cpp", "tests/test-tokenizer-0.cpp", "FooTest.cxx"),
    "php": ("ATest.php", "tests/Unit/UserTest.php"), "ruby": ("a_spec.rb", "spec/models/a_spec.rb", "a_test.rb", "test/test_a.rb"),
}
_NOT_NAMED = ("a.go", "latest.go", "src/lib.rs", "tests/common/mod.rs", "Contest.java", "EXIT.java", "A.kt", "build.gradle.kts",
              "Latest.cs", "Program.fs", "latest.c", "attest.cc", "test_a.h", "contest.js", "a.ts", "conftest.py",
              "Contest.php", "tests/TestCase.php", "test/test_helper.rb", "spec/spec_helper.rb", "latest.rb", "a_spec.rake")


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
                  ['t.Skip("later")', "t.SkipNow()", "b.Skipf(\"%d\", n)", "//go:build ignore", "if false {"],
                  ["msg := err.Error()", "got := list.Skip(2).Take(1)", 't.Run("a", f)', '// t.Fatal("x")', "// t.Skip()"]),
    "tests/a.rs": (["assert_eq!(1, x);", "prop_assert!(x);", 'panic!("x");'],
                   ["#[ignore]", '#[ignore = "slow"]', "#[should_panic]", "if false {"], ["let x = f();", "// assert!(x);", "// #[ignore]", "#[test]"]),
    "ATest.java": (["assertEquals(1, x);", 'fail("x");', "verify(m).run();"],
                   ["@Disabled", '@Ignore("x")', "@Test(enabled = false)", "assumeTrue(x);", "if (false) {"],
                   ["int x = f();", "void shouldThrowWhenEmpty() {", "user.enabled = false;", "// assertTrue(x);", "/** assertTrue(x); */", "@Test"]),
    "ATest.kt": (["assertEquals(1, x)", "x shouldBe 3"], ["@Disabled", 'xtest("a") {', "test(\"a\").config(enabled = false) {"],
                 ["fun shouldBeFine() {", "val x = f()", "val s = Settings(enabled = false)"]),
    "ATests.cs": (["Assert.Equal(1, x);", "CollectionAssert.AreEqual(a, b);", "x.Should().Be(1);"],
                  ['[Fact(Skip = "x")]', "[Ignore]", '[Test, Ignore("x")]', "#if false", "if (false) {"],
                  ["var x = F();", "[Fact]", "var q = new Query { Skip = 10, Take = 5 };", "// Assert.True(x);"]),
    "ATests.fs": (["Assert.Equal(1, x)", "x |> should equal 1", "x =! 1"], ['[<Fact(Skip = "x")>]', "[<Ignore>]", "if false then"],
                  ["let x = f ()", "[<Fact>]"]),
    "test_a.c": (["assert(x == 1);", "TEST_ASSERT_EQUAL(1, x);"], ["#if 0", "TEST_IGNORE();", "if (0) {"],
                 ["#include <assert.h>", "#if 1", "int x = f();", "// assert(x);"]),
    "a_test.cc": (["EXPECT_EQ(1, x);", "REQUIRE(x);"], ["GTEST_SKIP();", "TEST(A, DISABLED_b) {"], ["TEST(A, b) {", "/* EXPECT_EQ(1, x); */"]),
    "a.test.ts": (["expect(x).toBe(1);", "assert.equal(1, x);"],
                  ["it.skip('a', f);", "xit('a', f);", "test('a', { skip: true }, f);", "Deno.test.ignore('a', f);", "Deno.test({ name: 'a', ignore: true, fn });",
                   "ignore: true,", "if (false) {"],
                  ["run(x);", "const s = add([], { todo: 'buy milk' });", "const o = { skip: true, take: 1 };", "it('a', f);", "// expect(x).toBe(1);"]),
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
    assert told == {lang.name for lang in languages.KNOWN if lang.test_tools} == {lang.name for lang in languages.ALL if lang.asserts and lang.switches_off}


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


def test_in_a_large_go_package_the_test_named_for_the_file_comes_first(tmp_path):
    _put(tmp_path, {"go.mod": "module x\n", "server.go": "", "server_test.go": "", **{f"a{n:02}_test.go": "" for n in range(16)}})
    tests, _ = covering_tests(tmp_path, ["server.go"])
    assert tests[0] == "server_test.go" and len(tests) == 15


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


_OFFLINE = "--offline -Porg.gradle.java.installations.auto-download=false"
_CLASS_PICK = "-fae -Dsurefire.failIfNoSpecifiedTests=false -DfailIfNoTests=false -Dtest="
_MAVEN_OK = "[INFO] Tests run: 1, Failures: 0, Errors: 0, Skipped: 0\n"
_NET_OK = "Passed!  - Failed:     0, Passed:     1, Skipped:     0, Total:     1, Duration: 3 ms - x.dll (net10.0)\n"


def _reports(module: str = "", task: str = "test") -> dict:
    """The report of a Gradle test task in the folder *module* with one test that ran."""
    folder = f"{module}build/test-results/{task}"
    return {f"{folder}/binary/output-events.bin": "", f"{folder}/TEST-p.ATest.xml": '<testsuite name="p.ATest" tests="1" skipped="0">\n</testsuite>\n'}
_CARGO_OK = "running 1 test\ntest unit::u ... ok\ntest result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out\n"
_RUNS = {   # files of the project, the test files, what is started and the folder below the project, its output
    "go": (_GO, ["a_test.go", "pkg/b_test.go"], [("test . -run ^(TestA)$ -v", ""), ("test ./pkg -run ^(TestB|TestC)$ -v", "")],
           "--- PASS: TestA (0.00s)\n--- PASS: TestB (0.00s)\nok  \tx\t0.1s\n"),
    "maven": (_JAVA, ["src/test/java/ATest.java"], [(f"-B -ntp test {_CLASS_PICK}ATest -o", "")], _MAVEN_OK),
    "a module of maven": ({"pom.xml": "<project><module>core</module></project>", "core/pom.xml": "<project/>", "core/src/CTest.java": "class CTest {}\nclass Help {}\n"},
                          ["core/src/CTest.java"], [(f"-B -ntp -pl core -am -Dsurefire.failIfNoSpecifiedTests=false test {_CLASS_PICK}CTest,Help -o", "")], _MAVEN_OK),
    "gradle with a settings file alone": ({"settings.gradle.kts": 'include("app")\n', "app/build.gradle.kts": "", "app/ATest.kt": "class ATest\n", **_reports("app/")},
                                          ["app/ATest.kt"], [(f":app:test --console=plain --continue --tests ATest {_OFFLINE}", "")], "> Task :app:test\n"),
    "gradle, an Android module": ({"settings.gradle": "include 'app'\n", "app/build.gradle": "plugins { id 'com.android.application' }\n",
                                   "app/ATest.kt": "class ATest\n", **_reports("app/", "testDebugUnitTest")}, ["app/ATest.kt"],
                                  [(f":app:testDebugUnitTest --console=plain --continue --tests ATest {_OFFLINE}", "")], "> Task :app:testDebugUnitTest\n"),
    "dotnet": (_NET, ["App.Tests/UserTests.cs", "App.Tests/OtherTests.cs"],
               [("test --filter FullyQualifiedName~UserTests|FullyQualifiedName~OtherTests --no-restore", "App.Tests")], _NET_OK),
    "fsharp": ({"T/T.fsproj": "", "T/ATests.fs": "module ATests\n"}, ["T/ATests.fs"], [("test --filter FullyQualifiedName~ATests --no-restore", "T")], _NET_OK),
    "cargo": (_RUST, ["tests/api.rs", "tests/words.rs"], [("test --color=never --test api --test words", "")], _CARGO_OK),
    "cargo, tests inside": (_RUST, ["src/unit.rs", "tests/api.rs"], [("test --color=never", "")], _CARGO_OK),
    "make": ({**_C, "Makefile": "test:\n\t./b_test\n"}, ["tests/b_test.cc"], [("test -s", "")], "b_test: 3 passed\n"),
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
    "rust": (_RUST, "src/unit.rs", "running 1 test\ntest unit::u ... FAILED\n\ntest result: FAILED. 0 passed; 1 failed; 0 ignored; 0 measured; 0 filtered out\n"),
    "c": ({**_C, "Makefile": "test:\n\t./t\n"}, "tests/test_all.c",
          "./t\nt: tests/test_all.c:3: main: Assertion `x == 1' failed.\nmake: *** [Makefile:2: test] Aborted\n"),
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
    assert not programs.ran and outcome.state == "inconclusive" and said in outcome.why[test]


def test_a_go_file_without_a_test_runs_the_tests_of_its_package(tmp_path, programs):
    programs.text = "ok  \tx\t0.1s\n"
    run_session_tests(_put(tmp_path, {**_GO, "pkg/help_test.go": "package pkg\n"}), ["pkg/help_test.go"])
    assert programs.ran == [("test ./pkg -run . -v", tmp_path.name)]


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
    assert project_checks.folder_checks(tmp_path, None) == ["go test in g", "mvn test in j"]


# --- what the output of localm's own run shows -------------------------------------------------------------- #

_TWO_GO = {**_GO, "b_test.go": "//go:build integration\n\npackage x\n\nfunc TestB(t *testing.T) {}\n",
           "c_test.go": "package x\n\nfunc TestC(t *testing.T) { t.Skip() }\n"}
_CLASS = "[INFO] Tests run: {}, Failures: 0, Errors: 0, Skipped: {}, Time elapsed: 0.04 s -- in p.{}\n"


@pytest.mark.parametrize("files, tests, output, why", [
    (_TWO_GO, ["a_test.go", "b_test.go", "c_test.go"], "--- PASS: TestA (0.00s)\n--- SKIP: TestC (0.00s)\nok  \tx\t0.1s\n",
     {"b_test.go": "none of its tests ran", "c_test.go": "every test was skipped"}),
    ({**_JAVA, "BTest.java": "class BTest {}\n", "CTest.java": "class CTest {}\n"}, ["src/test/java/ATest.java", "BTest.java", "CTest.java"],
     _CLASS.format(2, 0, "ATest") + _CLASS.format(3, 3, "BTest") + "[WARNING] Tests run: 5, Failures: 0, Errors: 0, Skipped: 3\n",
     {"BTest.java": "every test was skipped", "CTest.java": "none of its tests ran"}),
    ({**_RUST, "src/other.rs": "#[test] fn o() {}\n"}, ["src/unit.rs", "src/other.rs"], _CARGO_OK, {"src/other.rs": "none of its tests ran"}),
    ({"package.json": '{"scripts": {"test": "vitest run"}}', "a.test.js": "", "b.test.js": "", "c.test.js": ""}, ["a.test.js", "b.test.js", "c.test.js"],
     " \u2713 a.test.js (1 test) 2ms\n \u2193 b.test.js (1 test | 1 skipped)\n\n      Tests  1 passed | 1 skipped (2)\n",
     dict.fromkeys(("b.test.js", "c.test.js"), "nothing shows that it ran"))])
def test_a_green_run_counts_only_for_the_files_whose_tests_it_shows(tmp_path, programs, monkeypatch, files, tests, output, why):
    monkeypatch.setattr(base, "run_subprocess", programs.run)
    programs.text = output
    outcome = run_session_tests(_put(tmp_path, files), tests)
    assert (outcome.state, outcome.unrun, outcome.why) == ("passed", list(why), why)


@pytest.mark.parametrize("files, test, output, why", [
    ({"go.mod": "module x\n", "a_test.go": "func TestA(t *testing.T) { t.Skip() }\n"}, "a_test.go", "--- SKIP: TestA (0.00s)\nPASS\nok  \tx\t0.002s\n",
     "every test was skipped"),
    (_NET, "App.Tests/UserTests.cs", "Test run summary: Zero tests ran\n  total: 1\n  failed: 0\n  succeeded: 0\n  skipped: 1\n", "dotnet skipped every test"),
    (_NET, "App.Tests/UserTests.cs", "", "The exit code is 0, but that does not show that all tests passed: it showed no output"),
    ({**_C, "Makefile": "test:\n\t@./other\n"}, "tests/test_all.c", "", "The exit code is 0, but that does not show that all tests passed: make printed nothing"),
    ({**_C, "Makefile": "test:\n\t@./other\n"}, "tests/test_all.c", "other: 3 passed\n", "nothing shows that it ran")])
def test_a_green_run_that_shows_no_test_of_the_file_is_not_passed(tmp_path, programs, files, test, output, why):
    programs.text = output
    outcome = run_session_tests(_put(tmp_path, files), [test])
    assert (outcome.state, outcome.why) == ("inconclusive", {test: why})


def test_no_test_in_the_new_platform_of_dotnet_is_no_failure(tmp_path, programs):
    programs.code = 8
    programs.text = "Test run summary: Zero tests ran\n  error: 1\n  total: 0\n  failed: 0\n  succeeded: 0\n  skipped: 0\n"
    outcome = run_session_tests(_put(tmp_path, _NET), ["App.Tests/UserTests.cs"])
    assert (outcome.state, outcome.failed_runs) == ("inconclusive", [])


_LINKER = "error: linker `link.exe` not found\n  |\n  = note: program not found\n\nerror: could not compile `x` (lib test) due to 1 previous error\n"
_NO_ACCESS = "Network access disabled by the environment; can't reach https://registry.npmjs.org/pnpm/-/pnpm-9.1.0.tgz"


@pytest.mark.parametrize("files, test, output, why", [
    (_RUST, "src/unit.rs", _LINKER, "error: linker `link.exe` not found"),
    (_RUST, "tests/api.rs", "error: target `api` in package `x` requires the features: `net`\n", "error: target `api` in package `x` requires the features: `net`"),
    (_GO, "a_test.go", "go: go.mod requires go >= 1.99 (running go 1.22; GOTOOLCHAIN=local)\n", "go: go.mod requires go >= 1.99 (running go 1.22; GOTOOLCHAIN=local)"),
    (_NET, "App.Tests/UserTests.cs", "/sdk/Microsoft.NET.TargetFrameworkInference.targets(166,5): error NETSDK1045: The current .NET SDK does not support "
     "targeting .NET 10.0. [/x/App.Tests.csproj]\n", "/sdk/Microsoft.NET.TargetFrameworkInference.targets(166,5): error NETSDK1045: The current"),
    (_JAVA, "src/test/java/ATest.java", "The JAVA_HOME environment variable is not defined correctly,\nthis environment variable is needed to run this program.\n",
     "The JAVA_HOME environment variable is not defined correctly,"),
    ({"build.gradle.kts": "", "ATest.kt": ""}, "ATest.kt", "Exception in thread \"main\" java.net.UnknownHostException: services.gradle.org\n"
     "\tat org.gradle.wrapper.Download.sendHeadRequest(Download.java:104)\n", "Exception in thread \"main\" java.net.UnknownHostException: services.gradle.org"),
    ({"build.gradle.kts": "", "ATest.kt": ""}, "ATest.kt", "FAILURE: Build failed with an exception.\n\n* Where:\nBuild file '{root}/build.gradle.kts' line: 2\n\n"
     "* What went wrong:\nPlugin [id: 'org.jetbrains.kotlin.jvm', version: '2.4.21'] was not found in any of the following sources:\n",
     "Plugin [id: 'org.jetbrains.kotlin.jvm', version: '2.4.21'] was not found in any of the following sources:"),
    ({"build.gradle": "", "ATest.java": ""}, "ATest.java", "FAILURE: Build failed with an exception.\n\n* What went wrong:\n"
     "Problem configuring task :test from command line.\n> Unknown command-line option '--tests'.\n",
     "Problem configuring task :test from command line. Unknown command-line option '--tests'."),
    ({"package.json": '{"packageManager": "pnpm@9.1.0", "scripts": {"test": "vitest run"}}', "a.test.js": ""}, "a.test.js",
     f"Internal Error: {_NO_ACCESS}\n    at fetch (/corepack/dist/lib/corepack.cjs:22882:11)\n", f"Internal Error: {_NO_ACCESS}")])
def test_a_red_run_that_says_nothing_about_the_code_is_no_failure(tmp_path, programs, monkeypatch, files, test, output, why):
    monkeypatch.setattr(base, "run_subprocess", programs.run)
    programs.text, programs.code = output.replace("{root}", tmp_path.as_posix()), 1
    outcome = run_session_tests(_put(tmp_path, files), [test])
    assert programs.ran and (outcome.state, outcome.unrun, outcome.failed_runs) == ("inconclusive", [test], [])
    assert outcome.why[test].startswith(why)


@pytest.mark.parametrize("files, test, changed, output", [
    (_RUST, "src/unit.rs", (), "error[E0308]: mismatched types\n --> src/lib.rs:4:18\n  |\n4 | let n: i32 = var(\"N\").expect(\"failed to get N\");\n\n"
     "error: could not compile `x` (lib test) due to 1 previous error\n"),
    (_GO, "a_test.go", ("a.go",), "# x\npkg/b.go:3:2: undefined: g\nFAIL\tx [build failed]\nFAIL\n"),
    (_NET, "App.Tests/UserTests.cs", (), "{root}/App/User.cs(3,5): error CS0103: The name 'nope' does not exist [{root}/App.Tests/App.Tests.csproj]\n"),
    (_JAVA, "src/test/java/ATest.java", (), "[ERROR] COMPILATION ERROR : \n[ERROR] {root}/src/main/java/A.java:[3,9] cannot find symbol\n"),
    ({**_C, "Makefile": "test:\n"}, "tests/b_test.cc", (), "src/a.c:3:5: error: expected ';' before 'return'\nmake: *** [Makefile:2: a.o] Error 1\n"),
    ({**_C, "Makefile": "test:\n"}, "tests/b_test.cc", (), "/usr/bin/ld: b_test.o: in function `main':\nb_test.cc:(.text+0x5): undefined reference to `f'\n"),
    ({"build.gradle": "", "ATest.java": ""}, "ATest.java", ("build.gradle",), "FAILURE: Build failed with an exception.\n\n* Where:\n"
     "Build file '{root}/build.gradle' line: 3\n\n* What went wrong:\nCould not compile build file '{root}/build.gradle'.\n"),
    ({"Cargo.toml": "[package\n", "tests/a.rs": ""}, "tests/a.rs", ("Cargo.toml",), "error: failed to parse manifest at `{root}/Cargo.toml`\n"),
    ({"deno.json": "{}", "a_test.ts": "", "b.ts": ""}, "a_test.ts", (), "error: SyntaxError: Expression expected\n  |\n    at file://{root}/b.ts:1:12\n")])
def test_code_that_does_not_compile_is_a_failure_also_in_another_file(tmp_path, programs, monkeypatch, files, test, changed, output):
    monkeypatch.setattr(base, "run_subprocess", programs.run)
    programs.text, programs.code = output.replace("file://{root}", tmp_path.as_uri()).replace("{root}", tmp_path.as_posix()), 1
    outcome = run_session_tests(_put(tmp_path, files), [test], changed=changed)
    assert outcome.state == "failed" and [row[0] for row in outcome.failed_runs] == [[test]]


@pytest.mark.parametrize("changed, state", [((), "inconclusive"), (("pom.xml",), "failed")])
def test_a_broken_build_file_counts_only_when_the_task_changed_it(tmp_path, programs, changed, state):
    programs.text = f"[ERROR] Some problems were encountered while processing the POMs:\n[FATAL] Non-parseable POM {tmp_path.as_posix()}/pom.xml: x @2:3\n"
    programs.code = 1
    assert run_session_tests(_put(tmp_path, _JAVA), ["src/test/java/ATest.java"], changed=changed).state == state


def test_a_run_that_is_stopped_for_silence_did_not_finish(tmp_path, monkeypatch, programs):
    monkeypatch.setattr(shell, "run_subprocess", lambda *a, **k: SubprocessResult(ok=False, returncode=None, stdout="=== RUN TestA\n", stderr="", timed_out=True))
    outcome = run_session_tests(_put(tmp_path, _GO), ["a_test.go"])
    assert (outcome.state, outcome.unrun, outcome.failed_runs) == ("unfinished", [], [])


_SCRIPT = {name: {"package.json": json.dumps({"scripts": {"test": script}}), lock: "", "a.js": "", "a.test.js": "", "b.test.js": ""} for name, script, lock in (
    ("yarn", "vitest run", "yarn.lock"), ("pnpm", "vitest run", "pnpm-lock.yaml"), ("tsc", "tsc --noEmit", "yarn.lock"), ("jest", "jest", "package-lock.json"),
    ("vitest", "vitest run", "package-lock.json"), ("mocha", "mocha", "package-lock.json"))}
_TWO_VITEST = "$ vitest run a.test.js b.test.js\n \u2713 a.test.js (1 test) 2ms\n \u2193 b.test.js (1 test | 1 skipped)\n\n      Tests  1 passed | 1 skipped (2)\n"
_PY = {"pyproject.toml": "[tool.pytest.ini_options]\n", "conftest.py": "", "a.py": "", "test_a.py": "", "test_b.py": ""}
_KOTLIN = {"build.gradle.kts": "", "src/A.kt": "class A\n", "ATest.kt": "class ATest\n", **_reports()}
_ANDROID = {"settings.gradle": "include 'app'\n", "app/build.gradle": "plugins { id 'com.android.application' }\n", "app/A.kt": "class A\n", "app/ATest.kt": "class ATest\n", **_reports("app/", "testDebugUnitTest")}
# With product flavors no task takes --tests, so all tests of the module run.
_FLAVORS = {**_ANDROID, "app/build.gradle": _ANDROID["app/build.gradle"] + "android { productFlavors { free {} } }\n"}
_WARNED = "> Task :app:compileDebugKotlin\nw: file://{root}/%s:3:9 Variable 'x' is never used\n\n"
_GO_MOD = {"go.mod": "module x\n", "a.go": "", "a_test.go": "package x\nfunc TestMain(m *testing.M) {}\nfunc TestA(t *testing.T) {}\n"}
_CRATE = {"Cargo.toml": "[package]\n", "src/lib.rs": "mod a;\n", "src/a.rs": "#[test]\nfn it_works() {}\n", "src/bin/tool.rs": "#[test]\nfn t1() {}\n",
          "tests/api.rs": "#![cfg(feature = \"net\")]\n#[test]\nfn it_works() {}\n"}
_WORKSPACE = {"Cargo.toml": "[workspace]\n", "crates/foo/Cargo.toml": "[package]\n", "crates/foo/src/a.rs": "#[test]\nfn t() {}\n", "crates/foo/src/b.rs": "\n"}
_CARGO_TOTAL = "\ntest result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out\n"
_MAKE = {"Makefile": "test:\n", "src/b.c": "", "lib/b.c": "", "tests/test.c": "", "tests/test_a.c": "", "a.cc": "", "a_test.cc": ""}
_MAKE_STOP = "make: *** [Makefile:2: test] {}\n"
_MESON = {"meson.build": "", "build/meson-private/x": "", "src/b.c": "", "tests/test_a.c": ""}
_CS = {"T/T.csproj": "", "T/A.cs": "", "T/P.razor": "", "T/ATests.cs": "class ATests {}\n"}
_EXEC = "[INFO] --- exec-maven-plugin:3.1.0:exec (generate) @ x ---\n"
_NOTHING, _NONE_RAN = "nothing shows that it ran", "none of its tests ran"


def _own_script(script: str) -> dict:
    return {**_SCRIPT["jest"], "package.json": json.dumps({"scripts": {"test": script}})}


# Files, the test files asked for, the files changed, exit code, output, then the state and why nothing is known of a file.
_SHOWN = {
    "P1 yarn": (_SCRIPT["yarn"], ["a.test.js", "b.test.js"], (), 0, "yarn run v1.22.22\n" + _TWO_VITEST, "passed", {"b.test.js": _NOTHING}),
    "P1 pnpm": (_SCRIPT["pnpm"], ["a.test.js", "b.test.js"], (), 0, _TWO_VITEST, "passed", {"b.test.js": _NOTHING}),
    "P1 only the skipped one": (_SCRIPT["yarn"], ["b.test.js"], (), 0, _TWO_VITEST, "inconclusive", {"b.test.js": _NOTHING}),
    "P1 no tests at all": (_SCRIPT["tsc"], ["a.test.js"], (), 0, "yarn run v1.22.22\n$ tsc --noEmit a.test.js\nread a.test.js\n", "inconclusive", {"a.test.js": _NOTHING}),
    "P1 the command line": (_SCRIPT["tsc"], ["a.test.js"], (), 0, "$ ./ok.sh a.test.js\n> ./ok.sh a.test.js\n", "inconclusive", {"a.test.js": _NOTHING}),
    "P2 make other words": (_MAKE, ["tests/test.c"], (), 0, "a test of another file\nok\n", "inconclusive", {"tests/test.c": _NOTHING}),
    "P2 make a warning": (_MAKE, ["tests/test_a.c"], (), 0, "tests/test_a.c:3:5: warning: unused variable\nall fine\n", "inconclusive", {"tests/test_a.c": _NOTHING}),
    "P2 make names it": (_MAKE, ["tests/test_a.c"], (), 0, "test_a: 3 passed\n", "passed", {}),
    "P3 go": (_GO_MOD, ["a_test.go"], (), 0, "ok  \tx\t0.002s\n", "inconclusive", {"a_test.go": _NONE_RAN}),
    "P4 deno": ({"deno.json": "{}", "a_test.ts": "", "b_test.ts": ""}, ["a_test.ts", "b_test.ts"], (), 0, "running 1 test from ./a_test.ts\na ... ok (1ms)\n"
                "running 1 test from ./b_test.ts\nb ... ignored (0ms)\n\nok | 1 passed | 0 failed | 1 ignored (6ms)\n", "passed", {"b_test.ts": _NOTHING}),
    "P4 pytest": (_PY, ["test_a.py", "test_b.py"], (), 0, "test_a.py::test_x PASSED    [ 50%]\ntest_b.py::test_y SKIPPED (later)    [100%]\n\n"
                  "1 passed, 1 skipped in 0.02s\n", "passed", {"test_b.py": _NOTHING}),
    "P4 pytest in lines": (_PY, ["test_a.py", "test_b.py"], (), 0, "test_a.py .s    [ 66%]\ntest_b.py s    [100%]\n\n1 passed, 2 skipped in 0.02s\n",
                           "passed", {"test_b.py": _NOTHING}),
    "P5 cargo": (_CRATE, ["src/a.rs", "tests/api.rs"], (), 0, "test a::it_works ... ok\n" + _CARGO_TOTAL, "passed", {"tests/api.rs": _NONE_RAN}),
    "P5 cargo, one name in two programs": ({**_CRATE, "src/lib.rs": "#[test]\nfn it_works() {}\n"}, ["tests/api.rs"], (), 0, "test it_works ... ok\n" + _CARGO_TOTAL,
                                           "inconclusive", {"tests/api.rs": _NONE_RAN}),
    "P6 pytest prints nothing": (_PY, ["test_a.py"], (), 0, "", "inconclusive", {"test_a.py": _NOTHING}),
    "R1 a warning and no package": (_KOTLIN, ["ATest.kt"], ("src/A.kt",), 1, _WARNED % "src/A.kt" + "* What went wrong:\nExecution failed for task ':test'.\n"
                                    "> No cached version of org.junit:junit:4.13 available for offline mode.\n", "inconclusive",
                                    {"ATest.kt": "Execution failed for task ':test'. No cached version of org.junit:junit:4.13 available for offline mode."}),
    "R1 a warning and an old failure": (_FLAVORS, ["app/ATest.kt"], ("app/A.kt",), 1, _WARNED % "app/A.kt" + "> Task :app:testDebugUnitTest FAILED\n\n"
                                        "OldTest > bad FAILED\n    java.lang.AssertionError at OldTest.kt:9\n\n5 tests completed, 1 failed\n", "inconclusive",
                                        {"app/ATest.kt": "all tests ran, and failed: OldTest > bad"}),
    "R2 jest": (_SCRIPT["jest"], ["a.test.js"], (), 1, "\u25cf Validation Error:\n\n  Preset ts-jest not found relative to rootDir {root}.\n", "inconclusive",
                {"a.test.js": "Preset ts-jest not found relative to rootDir {root}."}),
    "R2 vitest": ({**_SCRIPT["vitest"], "vitest.config.ts": ""}, ["a.test.js"], (), 1, "Error [ERR_MODULE_NOT_FOUND]: Cannot find package 'x' imported from "
                  "{root}/vitest.config.ts\n    at {root}/vitest.config.ts:2:19\n", "inconclusive",
                  {"a.test.js": "Error [ERR_MODULE_NOT_FOUND]: Cannot find package 'x' imported from {root}/vitest.config.ts"}),
    "R2 pytest": (_PY, ["test_a.py"], (), 4, "ImportError while loading conftest '{root}/conftest.py'.\nconftest.py:1: in <module>\n    import django\n"
                  "E   ModuleNotFoundError: No module named 'django'\n", "inconclusive", {"test_a.py": "ImportError while loading conftest '{root}/conftest.py'."}),
    "R2 pytest, its own module": (_PY, ["test_a.py"], (), 4, "ImportError while loading conftest '{root}/conftest.py'.\nconftest.py:1: in <module>\n"
                                  "    from a import f\nE   ImportError: cannot import name 'f' from 'a' ({root}/a.py)\n", "failed", {}),
    "R3 jest": (_SCRIPT["jest"], ["a.test.js"], ("a.js",), 1, "  console.log\n    hello\n\n      at log (a.js:3:11)\n\nPASS ./a.test.js\n\nTests:       1 passed, 1 total\n"
                "Jest: \"global\" coverage threshold for statements (80%) not met: 40%\n", "inconclusive",
                {"a.test.js": "Jest: \"global\" coverage threshold for statements (80%) not met: 40%"}),
    "R3 pytest": (_PY, ["test_a.py"], ("a.py",), 1, "test_a.py::test_x PASSED    [100%]\n  {root}/a.py:3: DeprecationWarning: x\n"
                  "FAIL Required test coverage of 80% not reached. Total coverage: 40.00%\n1 passed, 1 warning in 0.10s\n", "inconclusive",
                  {"test_a.py": "FAIL Required test coverage of 80% not reached. Total coverage: 40.00%"}),
    "R4 dotnet": (_CS, ["T/ATests.cs"], ("T/T.csproj",), 1, "/sdk/x.targets(266,5): error NETSDK1005: Assets file has no target for 'net9.0'. [{root}/T/T.csproj]\n",
                  "inconclusive", {"T/ATests.cs": "/sdk/x.targets(266,5): error NETSDK1005: Assets file has no target for 'net9.0'. [{root}/T/T.csproj]"}),
    "R4 a locked file": (_CS, ["T/ATests.cs"], ("T/T.csproj",), 1, "/sdk/x.targets(5321,5): error MSB3027: Could not copy x.dll. [{root}/T/T.csproj]\n",
                         "inconclusive", {"T/ATests.cs": "/sdk/x.targets(5321,5): error MSB3027: Could not copy x.dll. [{root}/T/T.csproj]"}),
    "R4 go": (_GO_MOD, ["a_test.go"], ("go.mod",), 1, "go: go.mod requires go >= 1.99 (running go 1.22; GOTOOLCHAIN=local)\n", "inconclusive",
              {"a_test.go": "go: go.mod requires go >= 1.99 (running go 1.22; GOTOOLCHAIN=local)"}),
    "R5 go": (_GO_MOD, ["a_test.go"], (), 1, "dial tcp 127.0.0.1:5432: connect: connection refused\nFAIL\tx\t0.012s\nFAIL\n", "inconclusive",
              {"a_test.go": "dial tcp 127.0.0.1:5432: connect: connection refused"}),
    "R5 go, a panic": (_GO_MOD, ["a_test.go"], (), 1, "panic: before any test\n\ngoroutine 1 [running]:\nFAIL\tx\t0.012s\nFAIL\n", "failed", {}),
    "N1 go": (_GO_MOD, ["a_test.go"], ("a.go",), 1, "# x [x.test]\n./a.go:7:7: logger.Info(\"x\") (no value) used as value\nFAIL\tx [build failed]\nFAIL\n", "failed", {}),
    "N1 c++": (_MAKE, ["a_test.cc"], ("a.cc",), 2, "a.cc:5:12: error: no matching function for call to 'Logger::info(int)'\n" + _MAKE_STOP.format("Error 1"), "failed", {}),
    "N1 c#": (_CS, ["T/ATests.cs"], ("T/A.cs",), 1, "{root}/T/A.cs(9,13): error CS7036: There is no argument for 'Logger.Info(string, int)' [{root}/T/T.csproj]\n", "failed", {}),
    "N2 make": (_MAKE, ["tests/test_a.c"], (), 2, _MAKE_STOP.format("Segmentation fault (core dumped)"), "failed", {}),
    "N2 make on Windows": (_MAKE, ["tests/test_a.c"], (), 2, _MAKE_STOP.format("Error -1073741819"), "failed", {}),
    "N2 cargo": (_CRATE, ["src/a.rs"], (), 101, "\nthread 'a::it_works' has overflowed its stack\nfatal runtime error: stack overflow, aborting\n"
                 "error: test failed, to rerun pass `--lib`\n", "failed", {}),
    "N2 cargo without a name": (_CRATE, ["src/a.rs"], (), 101, "error: test failed, to rerun pass `--lib`\n", "failed", {}),
    "N2 cargo, another program": (_CRATE, ["src/a.rs"], (), 101, "error: test failed, to rerun pass `--test api`\n", "inconclusive",
                                  {"src/a.rs": "all tests ran, and failed: tests/api.rs"}),
    "N2 a result that cannot be read": (_MAKE, ["tests/test_a.c"], (), 2, "cc -o test_a tests/test_a.c\n./test_a\ntest_add: expected 3, got 4\n"
                                        + _MAKE_STOP.format("Error 1"), "inconclusive", {"tests/test_a.c": "test_add: expected 3, got 4"}),
    "N2 a FAIL line": ({**_MAKE, "tests/test_a.c": "void test_add(void) {}\n"}, ["tests/test_a.c"], (), 2, "FAIL: test_add\n1 of 3 tests failed\n"
                       + _MAKE_STOP.format("Error 1"), "failed", {}),
    "N3 a workspace": (_WORKSPACE, ["crates/foo/src/a.rs"], (), 101, "error[E0061]: this function takes 2 arguments\n --> crates/foo/src/b.rs:4:5\n  |\n\n"
                       "error: could not compile `foo` (lib) due to 1 previous error\n", "failed", {}),
    "N3 meson": (_MESON, ["tests/test_a.c"], (), 125, "ninja: Entering directory `{root}/build'\nFAILED: a.p/src_b.c.o \n../src/b.c: In function 'main':\n"
                 "../src/b.c:5:3: error: too few arguments to function 'f'\n", "failed", {}),
    "N3 make -C": (_MAKE, ["tests/test_a.c"], (), 2, "make[1]: Entering directory '{root}/lib'\nb.c:5:3: error: too few arguments to function 'f'\n"
                   "make[1]: *** [Makefile:3: b.o] Error 1\n" + _MAKE_STOP.format("Error 2"), "failed", {}),
    "N4 razor": (_CS, ["T/ATests.cs"], (), 1, "{root}/T/P.razor(3,5): error CS0103: The name 'nope' does not exist [{root}/T/T.csproj]\n", "failed", {}),
    "N4 no file": (_CS, ["T/ATests.cs"], (), 1, "CSC : error CS5001: Program does not contain a static 'Main' method [{root}/T/T.csproj]\n", "failed", {}),
    "N4 a module of the project": (_SCRIPT["mocha"], ["a.test.js"], (), 1, " Exception during run: Error [ERR_MODULE_NOT_FOUND]: Cannot find module '{root}/c.mjs' "
                                   "imported from {root}/a.test.js\n    at finalizeResolution (node:internal/modules/esm/resolve:281:11)\n", "failed", {}),
    "Maven, another plugin and tests that are skipped": (_JAVA, ["src/test/java/ATest.java"], (), 0, _EXEC + "[INFO] Tests are skipped.\n[INFO] BUILD SUCCESS\n",
                                                         "inconclusive", {"src/test/java/ATest.java": _NONE_RAN}),
    "Maven, another plugin and no tests": (_JAVA, ["src/test/java/ATest.java"], (), 0, _EXEC + "[INFO] No tests to run.\n[INFO] BUILD SUCCESS\n",
                                           "inconclusive", {"src/test/java/ATest.java": _NONE_RAN}),
    "Maven, antrun and a total of 0": (_JAVA, ["src/test/java/ATest.java"], (), 0, _EXEC.replace("exec", "antrun") + "Running ATest\nTests run: 0, Failures: 0, Errors: 0, "
                                       "Skipped: 0, Time elapsed: 0.001 sec\n\nTests run: 0, Failures: 0, Errors: 0, Skipped: 0\n", "inconclusive", {"src/test/java/ATest.java": _NONE_RAN}),
    "Maven, another plugin and a total": (_JAVA, ["src/test/java/ATest.java"], (), 0, _EXEC + _MAVEN_OK, "passed", {}),
    "jest, another file ran": (_own_script("jest src"), ["a.test.js"], (), 0, "PASS src/b.test.js\n  \u2713 adds (2 ms)\n\nTests:       1 passed, 1 total\n", "inconclusive", {"a.test.js": _NOTHING}),
    "vitest, another file ran": (_own_script("vitest run src"), ["a.test.js"], (), 0, " \u2713 src/b.test.js  (1 test) 2ms\n\n      Tests  1 passed (1)\n", "inconclusive", {"a.test.js": _NOTHING}),
    **{f"mocha, {option}": (_own_script(f"mocha {option}"), ["a.test.js"], (), 0, "  adds\n    \u2713 works\n    - later\n\n  1 passing (5ms)\n  1 pending\n", "passed", {})
       for option in ("--require ./a.test.js", "-r ./a.test.js", "--config package.json", "--reporter package.json")},
    "jest, another file by its folder": (_own_script("jest src"), ["a.test.js"], (), 0, "PASS src/__tests__/b.js\n\nTests:       1 passed, 1 total\n", "inconclusive", {"a.test.js": _NOTHING}),
    "vitest, another file by its folder": (_own_script("vitest run src"), ["a.test.js"], (), 0, " \u2713 src/__tests__/b.js (1 test) 2ms\n\n      Tests  1 passed (1)\n",
                                           "inconclusive", {"a.test.js": _NOTHING}),
    "mocha, a pending test": (_own_script("mocha --timeout 500"), ["a.test.js"], (), 0, "  adds\n    \u2713 works\n    - later\n\n  1 passing (5ms)\n  1 pending\n", "passed", {}),
    "pytest, a reason with a word of success": (_PY, ["test_a.py", "test_b.py"], (), 0, "test_a.py::test_x PASSED    [ 50%]\ntest_b.py::test_y SKIPPED (pass --runslow to run it)    [100%]\n\n"
                                                "1 passed, 1 skipped in 0.02s\n", "passed", {"test_b.py": _NOTHING}),
    "pytest, an expected failure in the summary": (_PY, ["test_a.py", "test_b.py"], (), 0, "test_a.py::test_x PASSED    [ 50%]\ntest_b.py::test_y XFAIL (later)    [100%]\n"
                                                   "XFAIL test_b.py::test_y - does not pass yet\n1 passed, 1 xfailed in 0.02s\n", "passed", {"test_b.py": _NOTHING}),
    "pytest, a skipped test of a worker": (_PY, ["test_a.py", "test_b.py"], (), 0, "[gw0] [ 50%] PASSED test_a.py::test_x \n[gw1] [100%] SKIPPED test_b.py::test_y[ok] \n"
                                           "1 passed, 1 skipped in 0.02s\n", "passed", {"test_b.py": _NOTHING}),
    "pytest, a name with a word of success": (_PY, ["test_a.py", "test_b.py"], (), 0, "test_a.py::test_x PASSED    [ 50%]\ntest_b.py::test_y[ok] SKIPPED (no gpu)    [100%]\n\n"
                                              "1 passed, 1 skipped in 0.02s\n", "passed", {"test_b.py": _NOTHING}),
    "cargo, a program that ends too early": (_CRATE, ["src/a.rs"], (), 0, "running 2 tests\ntest a::it_works ... ok\n", "inconclusive",
                                             {"src/a.rs": "The exit code is 0, but that does not show that all tests passed: a test program ended before its tests were finished"}),
    **{f"make, {line.strip()}": (_MAKE, ["tests/test_a.c"], (), 0, f"{line}\nother: ok\n", "inconclusive", {"tests/test_a.c": _NOTHING}) for line in (
        "  LD      build/test_a", "[100%] Built target test_a", "Linking test_a", "Compiling tests/test_a.c now", "test_a is not built here", "rm -f test_a", "test_a: disabled", "TODO: test_a")},
    **{f"make, {line.strip()}": (_MAKE, ["tests/test_a.c"], (), 0, f"{line}\nPASS: other\n", "inconclusive", {"tests/test_a.c": _NOTHING}) for line in (
        "  CCLD     test_a", "  CXXLD    test_a", "Consolidate compiler generated dependencies of target test_a", "Scanning dependencies of target test_a")},
    "make, running": (_MAKE, ["tests/test_a.c"], (), 0, "Running test_a\n", "passed", {}),
    "dotnet, a failure and exit code 0": (_CS, ["T/ATests.cs"], (), 0, "Test run summary: Failed!\n  total: 2\n  failed: 1\n  succeeded: 1\n", "failed", {}),
    "dotnet, one line with a failure and exit code 0": (_CS, ["T/ATests.cs"], (), 0, _NET_OK.replace("Passed!", "Failed!").replace("Failed:     0", "Failed:     1"), "failed", {}),
    "O2 src/bin": (_CRATE, ["src/bin/tool.rs"], (), 0, "test t1 ... ok\n" + _CARGO_TOTAL, "passed", {}),
}


@pytest.mark.parametrize("script, weaker", [
    ("mocha src", True), ("mocha -c src", True), ("mocha -u src", True), ("mocha", False), ("mocha -c a.json", False), ("mocha -r src", False)])
def test_a_pending_test_beside_a_folder_of_the_script_makes_the_sentence_weaker(tmp_path, programs, monkeypatch, script, weaker):
    monkeypatch.setattr(base, "run_subprocess", programs.run)
    programs.text = "  adds\n    \u2713 works\n    - later\n\n  1 passing (5ms)\n  1 pending\n"
    outcome = run_session_tests(_put(tmp_path, {**_own_script(script), "src/b.js": "\n", "a.json": "{}"}), ["a.test.js"])
    assert outcome.state == "passed" and not outcome.unrun and outcome.unnamed == ({"a.test.js"} if weaker else set())


@pytest.mark.parametrize("case", _SHOWN)
def test_a_run_counts_for_what_its_output_shows(tmp_path, programs, monkeypatch, case):
    files, tests, changed, code, output, state, why = _SHOWN[case]
    monkeypatch.setattr(base, "run_subprocess", programs.run)
    monkeypatch.setattr(shell, "_python_test_command", lambda cwd: ["/bin/python", "-m", "pytest"])
    monkeypatch.setattr(shell, "find_project_python", lambda cwd: SimpleNamespace(python="/bin/python", reason=""))
    programs.text, programs.code = output.replace("{root}", tmp_path.as_posix()), code
    outcome = run_session_tests(_put(tmp_path, files), tests, changed=changed)
    assert (outcome.state, outcome.why) == (state, {file: said.replace("{root}", tmp_path.as_posix())[:200] for file, said in why.items()})
    assert bool(outcome.failed_runs) is (state == "failed")


def test_a_runner_that_names_no_file_runs_them_one_by_one(tmp_path, monkeypatch):
    said, ran = {"a.test.js": "  A\n    \u2714 good\n\n  1 passing (2ms)\n", "b.test.js": "  B\n    - later\n\n  0 passing (2ms)\n  1 pending\n"}, []
    monkeypatch.setattr(shell, "resolve_tool", lambda name, project=None: f"/bin/{name}")
    monkeypatch.setattr(base, "run_subprocess", lambda argv, cwd, **_: ran.append(argv[-1]) or SubprocessResult(
        ok=True, returncode=0, stdout=said[argv[-1]], stderr=""))
    outcome = run_session_tests(_put(tmp_path, _SCRIPT["mocha"]), ["a.test.js", "b.test.js"])
    assert ran == ["a.test.js", "b.test.js"] and (outcome.state, outcome.unrun) == ("passed", ["b.test.js"])
    _put(tmp_path, {f"c{n}.test.js": "" for n in range(6)})
    said["c5.test.js"] = said["a.test.js"]
    assert run_session_tests(tmp_path, [f"c{n}.test.js" for n in range(6)]).state == "inconclusive" and ran[2:] == ["c5.test.js"]


def _seconds(call) -> float:
    began = time.process_time()
    call()
    return time.process_time() - began


def test_the_tests_of_a_rust_file_are_found_in_no_time():
    text = "// mark it with #[test]\n" + "/" * 36 + "\npub(crate) fn helper() {}\n#[test]\n// it adds\n#[ignore]\npub(crate) fn adds() {}\n"
    assert _seconds(lambda: own_run._names("a.rs", text)) < 1 and own_run._names("a.rs", text) == {"adds"}


@pytest.mark.parametrize("text", ["    at p.ATest.x(ATest.java:12)\n" * 30_000, "a.go:3: x\n" * 90_000, " " * 1_000_000, "make" * 250_000,
                                  "Tests run: 1, Skipped: 0, Time elapsed: " * 500],
                         ids=["a stack", "places", "blanks", "make", "totals"])
def test_a_long_output_is_judged_in_no_time(tmp_path, text):
    _put(tmp_path, {"a.go": "", "p/ATest.java": ""})
    assert _seconds(lambda: own_run.places(text, tmp_path, tmp_path, ["p/ATest.java"])) < 2
    assert _seconds(lambda: own_run.unproven("maven", tmp_path, ["p/ATest.java", "a.java"], text)) < 2


# --- a run of all tests ------------------------------------------------------------------------------------ #

_NET_NEW = {"T/T.csproj": "", "global.json": '{"test": {"runner": "Microsoft.Testing.Platform"}}'}
_OLD = {**_RUST, "src/old.rs": "#[test]\nfn o() {}\n"}
_RUST_RED = "running 2 tests\ntest old::o ... FAILED\ntest unit::u ... {}\n\ntest result: FAILED. 1 passed; 1 failed; 0 ignored; 0 measured; 0 filtered out\n"


@pytest.mark.parametrize("files, test, output, state, others", [
    (_OLD, "src/unit.rs", _RUST_RED.format("ok"), "inconclusive", ["old::o"]), (_OLD, "src/unit.rs", _RUST_RED.format("FAILED"), "failed", ["old::o"]),
    (_OLD, "src/unit.rs", _RUST_RED.format("ok") + "\n---- old::o stdout ----\nthread 'old::o' panicked at src/unit.rs:7:5:\nx\n", "failed", []),
    ({**_RUST, "src/old.rs": "#[test]\nfn u() {}\n"}, "src/unit.rs", _RUST_RED.format("ok").replace("old::o", "old::u"), "inconclusive", ["old::u"]),
    ({**_C, "Makefile": "test:\n"}, "tests/b_test.cc", "2 tests\n1 failed, 1 passed\ntests/test_all.c:9: Assertion failed\nmake: *** [test] Error 1\n",
     "inconclusive", ["tests/test_all.c"]),
    ({**_C, "Makefile": "test:\n"}, "tests/b_test.cc", "2 of 9 tests failed\nmake: *** [test] Error 1\n", "inconclusive", ["a test that the output does not name"]),
    ({**_NET_NEW, "T/ATests.cs": "class ATests { [TestMethod] public void Bad() {} }\n"}, "T/ATests.cs",
     "failed Bad (8ms)\n  Assertion failed.\nTest run summary: Failed!\n  total: 2\n  failed: 1\n", "failed", []),
    ({**_NET_NEW, "T/ATests.cs": "class ATests { [TestMethod] public void Good() {} }\n"}, "T/ATests.cs",
     "failed Bad (8ms)\n  Assertion failed.\nTest run summary: Failed!\n  total: 2\n  failed: 1\n", "inconclusive", ["Bad"]),
    ({**_C, "Makefile": "test:\n", "tests/b_test.cc": "TEST(Parser, Empty) { abort(); }\n"}, "tests/b_test.cc",
     "[  FAILED  ] Parser.Empty (0 ms)\n[  FAILED  ] 1 test, listed below:\n[  FAILED  ] Parser.Empty\nmake: *** [test] Error 1\n", "failed", [])])
def test_an_old_failure_in_a_run_of_all_tests_is_no_order_to_repair(tmp_path, programs, files, test, output, state, others):
    programs.text, programs.code = output, 101
    outcome = run_session_tests(_put(tmp_path, files), [test])
    assert (outcome.state, outcome.others) == (state, others)
    if state == "failed" and others:
        assert "They may have failed before this task" in feedback(outcome)


def test_the_agent_hears_once_of_an_old_failure_and_the_task_ends_unproven(tmp_path, monkeypatch):
    _put(tmp_path, _OLD)
    edit = _xml("edit_file", path="src/unit.rs", old="fn u() {}", new="fn u() { assert!(true) }")
    agent, answer, backend, _events = _session(tmp_path, monkeypatch, [edit, "Done.", "It is older."], [(101, _RUST_RED.format("ok"))])
    assert len(backend.calls) == 3 and "They may have failed before this task" in _said(backend, 2)
    assert "[tests fail" not in answer and "[tests pass]" not in answer
    assert "not known to pass: src/unit.rs (all tests ran, and failed: old::o)" in answer


def _said(backend, n: int) -> str:
    """The last message of the call *n* of the model."""
    messages, _options = backend.calls[n]
    return messages[-1]["content"]


# --- nothing is downloaded --------------------------------------------------------------------------------- #

@pytest.mark.parametrize("files, test, variables", [
    (_GO, "a_test.go", {"GOPROXY": "off", "GONOPROXY": "none", "GOTOOLCHAIN": "local"}), (_RUST, "tests/api.rs", {"CARGO_NET_OFFLINE": "true", "RUSTUP_AUTO_INSTALL": "0"}),
    ({"package.json": '{"scripts": {"test": "jest"}}', "yarn.lock": "", "a.test.js": ""}, "a.test.js", {"COREPACK_ENABLE_NETWORK": "0", "npm_config_yes": "false"}),
    ({**_C, "Makefile": "test:\n"}, "tests/b_test.cc", {"GOPROXY": "off", "CARGO_NET_OFFLINE": "true", "npm_config_offline": "true",
                                                             "RUSTUP_AUTO_INSTALL": "0", "PIP_NO_INDEX": "1", "UV_OFFLINE": "1"})])
def test_the_own_run_forbids_the_network_by_its_environment(tmp_path, programs, monkeypatch, files, test, variables):
    seen = []
    for place in (shell, base):
        monkeypatch.setattr(place, "run_subprocess", lambda argv, cwd, **k: seen.append(k["env"] or {}) or SubprocessResult(
            ok=True, returncode=0, stdout="", stderr=""))
    run_session_tests(_put(tmp_path, files), [test])
    assert variables.items() <= seen[0].items()
    shell.tool_run_tests(tmp_path)
    assert "GOPROXY" not in seen[1] or seen[1]["GOPROXY"] != "off"


_ASSETS = '{"project": {"frameworks": {"net8.0": {"dependencies": {"xunit": {"target": "Package", "version": "[2.5.0, )"}}}}}}'
_WRAPPER = {"gradle/wrapper/gradle-wrapper.properties": "distributionUrl=https\\://services.gradle.org/distributions/gradle-8.5-bin.zip\n",
            "gradlew": "", "gradlew.bat": "", "build.gradle": "", "ATest.java": ""}


@pytest.mark.parametrize("files, test, changed, why", [
    (_WRAPPER, "ATest.java", (), "gradlew would download its Gradle first"),
    ({"mvnw": "", "mvnw.cmd": "", **_JAVA, ".mvn/wrapper/maven-wrapper.properties": "distributionUrl=https://x/apache-maven-3.9.6-bin.zip\n"},
     "src/test/java/ATest.java", (), "mvnw would download its Maven first"),
    ({**_NET, "App.Tests/obj/project.assets.json": _ASSETS, "App.Tests/App.Tests.csproj": '<PackageReference Include="Moq" Version="4.0" />'},
     "App.Tests/UserTests.cs", (), "the package Moq 4.0 is not restored (dotnet restore does it)"),
    ({"deno.json": '{"tasks": {"test": "deno install && deno test"}}', "a_test.ts": ""}, "a_test.ts", (),
     "its test task does more than deno test, so it may download packages"),
    ({**_C, "Makefile": "test:\n", "deps.cmake": "FetchContent_Declare(x)\n"}, "tests/b_test.cc", ("deps.cmake",),
     "a changed build file fetches code from elsewhere"),
    *(({**_C, "Makefile": "test:\n", name: ""}, "tests/b_test.cc", (name,), "a changed build file fetches code from elsewhere")
      for name in ("vcpkg.json", "vcpkg-configuration.json", "conanfile.txt", "conanfile.py"))])
def test_a_run_that_would_download_something_is_not_started(tmp_path, programs, monkeypatch, files, test, changed, why):
    monkeypatch.setattr(base, "run_subprocess", programs.run)
    monkeypatch.setenv("GRADLE_USER_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("MAVEN_USER_HOME", str(tmp_path / "home"))
    outcome = run_session_tests(_put(tmp_path / "p", files), [test], changed=changed)
    assert not programs.ran and outcome.state == "inconclusive" and outcome.why == {test: why}


def test_a_wrapper_whose_tool_is_there_is_started(tmp_path, programs, monkeypatch):
    monkeypatch.setenv("GRADLE_USER_HOME", str(_put(tmp_path / "home", {"wrapper/dists/gradle-8.5-bin/5t9huq95ubn472n8rpzujfbqh/gradle-8.5-bin.zip.ok": ""})))
    programs.text = "> Task :test\n"
    assert run_session_tests(_put(tmp_path / "p", {**_WRAPPER, **_reports()}), ["ATest.java"]).state == "passed" and len(programs.ran) == 1


_GRADLE = "https\\://services.gradle.org/distributions/gradle-8.5-bin.zip"
_MAVEN = "https://repo.maven.apache.org/maven2/org/apache/maven/apache-maven/3.9.6/apache-maven-3.9.6-bin.zip"
_BY_HASH = {"mvnw": "h=$(( ( h * 31 + $(printf %d x) ) % 4294967296 ))\n",
            "mvnw.cmd": "$MAVEN_HOME_NAME = ([System.Security.Cryptography.MD5]::Create().ComputeHash([byte[]][char[]]$distributionUrl) | x) -join ''\n"}


@pytest.mark.parametrize("url, folder, there", [
    (_GRADLE, "5t9huq95ubn472n8rpzujfbqh", True), (_GRADLE, "325v1ibjerlujis0t972vsv119", True), (_GRADLE, "2n3u8oai7afe3gu3gio098m0rp", False),
    ("https\\://mirror.example/gradle-8.5-bin.zip", "2n3u8oai7afe3gu3gio098m0rp", True), ("https\\://mirror.example/gradle-8.5-bin.zip", "5t9huq95ubn472n8rpzujfbqh", False),
    ("https\\://me:secret@mirror.example/gradle-8.5-bin.zip", "any", True), ("https\\://mirror.example/a%20b/gradle-8.5-bin.zip", "any", True), ("gradle-8.5-bin.zip", "any", True)],
    ids=["this address", "this address, an old wrapper", "another address", "a mirror", "a mirror, only the other is there", "a password", "a sign that is written differently", "a file"])
def test_gradle_is_there_only_in_the_folder_of_its_address(tmp_path, monkeypatch, url, folder, there):
    monkeypatch.setenv("GRADLE_USER_HOME", str(_put(tmp_path / "home", {f"wrapper/dists/gradle-8.5-bin/{folder}/gradle-8.5-bin.zip.ok": ""})))
    root = _put(tmp_path / "p", {**_WRAPPER, "gradle/wrapper/gradle-wrapper.properties": f"distributionUrl={url}\n"})
    assert bool(testrunners.wrapped_tools(root, "gradlew")) is there and (own_run.cannot_start(root, "gradle", "gradlew") == "") is there


@pytest.mark.parametrize("system, url, scripts, folder, variables, there", [
    ("linux", _MAVEN, _BY_HASH, "a53741d1", {}, True), ("linux", _MAVEN, _BY_HASH, "834f1afe40575b70b4b2527f4b12df8e", {}, False), ("darwin", _MAVEN, _BY_HASH, "a53741d1", {}, True),
    ("win32", _MAVEN, _BY_HASH, "834f1afe40575b70b4b2527f4b12df8e", {}, True), ("win32", _MAVEN, _BY_HASH, "a53741d1", {}, False),
    ("win32", _MAVEN, {"mvnw.cmd": _BY_HASH["mvnw.cmd"].replace("MD5", "SHA256")}, "0f95e7798d182e3371f3fee6d8202d3a56e6d71dfd3a2402139882ef2fbe7476", {}, True), ("win32", _MAVEN, {"mvnw.cmd": _BY_HASH["mvnw.cmd"].replace("MD5", "SHA256")}, "834f1afe40575b70b4b2527f4b12df8e", {}, False),
    ("linux", "https://x.org/apache-maven-3.9.6-bin.zip", _BY_HASH, "a53741d1", {}, False), ("linux", "https://x.org/apache-maven-3.9.6-bin.zip", _BY_HASH, "c232d7c2", {}, True),
    ("linux", _MAVEN, {"mvnw": "exec java -cp .mvn/wrapper/x.jar\n"}, "any", {}, True), ("win32", _MAVEN, {"mvnw.cmd": "java -cp x.jar\n"}, "any", {}, True),
    ("linux", _MAVEN, _BY_HASH, "any", {"MVNW_REPOURL": "https://mirror.example"}, True), ("linux", "https://x.org/apache-maven-mvnd-1.0-bin.zip", _BY_HASH, "any", {}, True)],
    ids=["Linux", "Linux, the name of Windows", "Mac", "Windows", "Windows, the name of Linux", "Windows since 3.3.3", "Windows since 3.3.3, the older name", "only another address", "another address", "another script", "another script on Windows", "a mirror for all", "mvnd"])
def test_maven_is_there_only_in_the_folder_its_script_uses(tmp_path, monkeypatch, system, url, scripts, folder, variables, there):
    name = url.rpartition("/")[2].removesuffix("-bin.zip")
    for key, value in {"MAVEN_USER_HOME": str(_put(tmp_path / "home", {f"wrapper/dists/{name}/{folder}/bin/mvn": ""})), **variables}.items():
        monkeypatch.setenv(key, value)
    root = _put(tmp_path / "p", {**scripts, ".mvn/wrapper/maven-wrapper.properties": f"distributionUrl={url}\n"})
    monkeypatch.setattr(testrunners.sys, "platform", system)
    assert bool(testrunners.wrapped_tools(root, "mvnw")) is there


_SDKS = '{"sdk": {"version": "8.0.100"}, "msbuild-sdks": {"My.Sdk": "2.0.0"}}'


@pytest.mark.parametrize("project, more, missing", [
    ('<Project Sdk="MSTest.Sdk/3.6.4">', {}, ""), ('<Project Sdk="MSTest.Sdk/3.7.0">', {}, "MSTest.Sdk 3.7.0"), ('<Project Sdk="Other.Sdk/2.1-Beta.1+abc">', {}, ""),
    ('<Project Sdk="Microsoft.NET.Sdk; My.Sdk/1.0">', {}, "My.Sdk 1.0"), ('<Project><Sdk Name="My.Sdk" Version="1.0" />', {}, "My.Sdk 1.0"),
    ('<Project><Import Project="Sdk.props" Sdk="My.Sdk" Version="1.0" />', {}, "My.Sdk 1.0"), ('<Project Sdk="My.Sdk">', {"global.json": _SDKS}, "My.Sdk 2.0.0"),
    ('<Project Sdk="My.Sdk">', {"App.Tests/global.json": '{"msbuild-sdks": {"My.Sdk": "3.0.0"}}', "global.json": _SDKS}, "My.Sdk 3.0.0"),
    ('<Project Sdk="My.Sdk">', {}, ""), ('<Project Sdk="Microsoft.NET.Sdk">', {}, ""), ('<Project Sdk="Microsoft.NET.Sdk/8.0.100">', {}, ""), ('<Project Sdk="$(My)/1.0">', {}, ""),
    ('<Project><Import Project="x" Sdk="My.Sdk" Version="1.0" Condition="x" />', {}, ""), ('<Project><!-- <Sdk Name="My.Sdk" Version="1.0" /> -->', {}, ""),
    ('<Project Sdk="My.Sdk/1.0">', {"nuget.config": '<add key="globalPackagesFolder" value="p" />'}, ""), ('<Project Sdk="My.Sdk/1.0">', {"NuGet.Config": "<fallbackPackageFolders><add/>"}, ""),
    ('<Project Sdk="My.Sdk/1.0">', {"../home/.nuget/NuGet/NuGet.Config": '<add key="globalPackagesFolder" value="p" />'}, ""), ('<Project Sdk="MSTest.Sdk/3.06.4">', {}, ""),
    ('<Project><ImportGroup Condition="x"><Import Project="x" Sdk="My.Sdk" Version="1.0" /></ImportGroup>', {}, "")],
    ids=["there", "another version is there", "there, written differently", "the second of two", "an element", "an import", "global.json", "the nearest global.json", "no version", "of .NET itself",
         "of .NET itself with a version", "a variable", "under a condition", "a comment", "another folder for packages", "a further folder for packages", "another folder for packages of the person", "a zero in front", "in a group under a condition"])
def test_a_dotnet_project_whose_sdk_would_be_fetched_is_not_started(tmp_path, programs, monkeypatch, project, more, missing):
    _put(tmp_path / "home/.nuget/packages", {"mstest.sdk/3.6.4/x": "", "other.sdk/2.1.0-beta.1/x": ""})
    for name in ("HOME", "USERPROFILE", "APPDATA"):
        monkeypatch.setenv(name, str(tmp_path / "home"))
    monkeypatch.delenv("NUGET_PACKAGES", raising=False)
    programs.text = _NET_OK
    outcome = run_session_tests(_put(tmp_path / "p", {**_NET, "App.Tests/App.Tests.csproj": project + "</Project>", **more}), ["App.Tests/UserTests.cs"])
    assert bool(programs.ran) is not bool(missing)
    assert not missing or outcome.why == {"App.Tests/UserTests.cs": f"the package {missing} is not restored (dotnet restore does it)"}


@pytest.mark.parametrize("address", [f"https://x.org/{'a' * 60_000}/apache-maven-3.9.6-bin.zip", f"https://x.org/{'a' * 300}-bin.zip"], ids=["a long folder", "a long name"])
def test_addresses_and_projects_of_any_length_are_read_quickly(tmp_path, monkeypatch, address):
    monkeypatch.setenv("MAVEN_USER_HOME", str(_put(tmp_path / "home", {"wrapper/dists/x": ""})))
    monkeypatch.setattr(testrunners.sys, "platform", "linux")
    root = _put(tmp_path, {**_BY_HASH, ".mvn/wrapper/maven-wrapper.properties": f"distributionUrl={address}\n", "a.csproj": "<Import " * 25_000})
    began = time.monotonic()
    assert testrunners.wrapped_tools(root, "mvnw") == [] and own_run.cannot_start(root, "dotnet", "dotnet") == ""
    assert time.monotonic() - began < 10


def test_the_folder_for_packages_that_a_variable_names_is_the_one_looked_into(tmp_path, monkeypatch):
    root = _put(tmp_path / "p", {**_NET, "App.Tests/App.Tests.csproj": '<Project Sdk="My.Sdk/1.0"></Project>', "nuget.config": '<add key="globalPackagesFolder" value="p" />'})
    monkeypatch.setenv("NUGET_PACKAGES", str(tmp_path / "kept"))
    assert own_run.cannot_start(root, "dotnet", "dotnet") == "the package My.Sdk 1.0 is not restored (dotnet restore does it)"
    _put(tmp_path / "kept", {"my.sdk/1.0.0/x": ""})
    assert own_run.cannot_start(root, "dotnet", "dotnet") == ""


@pytest.mark.parametrize("version, assets, stale", [("2.5", _ASSETS, False), ("2.5.0", _ASSETS, False), ("2.6", _ASSETS, True), ("2.6", "", False)])
def test_a_dotnet_project_is_restored_when_its_packages_are_the_ones_it_names(tmp_path, programs, version, assets, stale):
    files = {**_NET, "App.Tests/App.Tests.csproj": f'<PackageReference Include="xunit" Version="{version}" />', **(
        {"App.Tests/obj/project.assets.json": assets} if assets else {})}
    programs.text = _NET_OK
    run_session_tests(_put(tmp_path, files), ["App.Tests/UserTests.cs"])
    assert bool(programs.ran) is not stale


_RESTORED = '<PackageReference Include="xunit" Version="2.5.0" />'


@pytest.mark.parametrize("project, more, refused", [
    (f'{_RESTORED}<!-- <PackageReference Include="NUnit" Version="3.0" /> -->', {}, False),
    (f'{_RESTORED}<PackageReference Include="Old" Version="1.0" Condition="x" />', {}, False),
    (f'{_RESTORED}<ItemGroup Condition="x"><PackageReference Include="Old" Version="1.0" /></ItemGroup>', {}, False),
    ('<PackageReference Include="xunit" Version="2.5.0.0" />', {}, False), ('<PackageReference Include="xunit" Version="2.5.1" />', {}, True),
    (_RESTORED, {"samples/old/s.csproj": '<PackageReference Include="Zed" Version="1.0" />', "samples/old/obj/project.assets.json": _ASSETS}, False),
    (_RESTORED, {"x.sln": 'Project("{1}") = "s", "samples\\old\\s.csproj", "{2}"', "samples/old/s.csproj": '<PackageReference Include="Zed" Version="1.0" />',
                 "samples/old/obj/project.assets.json": _ASSETS}, True)])
def test_only_a_package_that_is_needed_and_not_there_keeps_dotnet_from_starting(tmp_path, project, more, refused):
    _put(tmp_path, {"x.csproj": f"<Project>{project}</Project>", "obj/project.assets.json": _ASSETS, **more})
    assert bool(own_run.cannot_start(tmp_path, "dotnet", "dotnet")) is refused


@pytest.mark.parametrize("task, refused", [
    ('"deno test -A"', False), ('"DENO_ENV=test deno test -A"', False), ('{"description": "runs tests", "command": "deno test -A"}', False),
    ('"deno test --allow-read=\\"./a\\""', False), ('"deno test $(deno run npm:x)"', True), ('"deno test $FLAGS"', True), ('"deno test -A && deno lint"', True),
    ('{"command": "deno test", "dependencies": ["b"]}', True), ('"deno test > out.txt"', True), ('"deno test src/*_test.ts"', True), ('"deno testing"', True), ('"deno test -A --"', True)])
def test_a_task_of_deno_that_only_tests_is_started(tmp_path, task, refused):
    _put(tmp_path, {"deno.jsonc": '{\n  // the tasks\n  "tasks": {"dev": "deno run a.ts", "test": %s,},\n}' % task})
    assert bool(own_run.cannot_start(tmp_path, "deno", "task test a_test.ts")) is refused


def test_a_long_list_of_go_tests_runs_the_package(tmp_path):
    _put(tmp_path, {"a_test.go": "".join(f"func Test{'Long' * 10}{n}(t *testing.T) {{}}\n" for n in range(200))})
    assert picked("go", tmp_path, ["a_test.go"]) == [(["a_test.go"], "a_test.go", "-run .")]


def test_the_main_function_of_go_tests_is_no_test(tmp_path):
    _put(tmp_path, {"main_test.go": "func TestMain(m *testing.M) {}\n", "a_test.go": _GO["a_test.go"]})
    assert picked("go", tmp_path, ["main_test.go"]) == [(["main_test.go"], "a_test.go", "-run .")]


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
    (_NET, ["App/User.cs"], "dotnet test", True), (_C, ["src/a.c", "src/b.cc"], "make test", True), (_C, ["src/a.c"], "ctest", False),
    (_C, ["src/a.c"], "pytest", False), (_GO, ["a.go"], "npm test", False)])
def test_what_a_green_run_proves_about_a_file_with_tests(tmp_path, files, changed, command, passes):
    tests = _record(tmp_path, files, changed, command, "")
    assert tests.passes() is passes and tests.uncovered == []


@pytest.mark.parametrize("files, changed, command, again", [
    (_JAVA, "src/main/java/A.java", "mvn test -Dtest=ATest", ["src/test/java/ATest.java"]),
    (_JAVA, "src/main/java/A.java", "gradle test --tests ATest", ["src/test/java/ATest.java"]),
    (_JAVA, "src/main/java/A.java", "gradle test --tests=ATest", ["src/test/java/ATest.java"]),
    (_GO, "a.go", "go test -run TestA ./...", ["a_test.go"]), (_GO, "a.go", "go test -run=TestA ./...", ["a_test.go"]), (_RUST, "src/parse.rs", "cargo test --test api", ["tests/words.rs"]),
    (_RUST, "src/parse.rs", "cargo test --test=api", ["tests/words.rs"]),
    (_RUST, "src/parse.rs", "cargo test word", ["tests/words.rs"]),
    (_NET, "App/User.cs", "dotnet test --filter UserTests", ["App.Tests/OtherTests.cs", "App.Tests/UserTests.cs"]),
    (_GO, "a.go", "go test -tags slow ./...", [])])
def test_a_run_of_picked_tests_is_followed_by_one_of_the_covering_files(tmp_path, files, changed, command, again):
    tests = _record(tmp_path, files, [changed], command, "")
    assert not tests.passes() and tests.to_rerun() == ([], again)


@pytest.mark.parametrize("files, changed, command, product", [
    (_C, "src/a.c", "ctest", "build/a.o"), (_C, "src/a.c", "cd build && ctest", "build/a.obj"),
    (_NET, "App/User.cs", "dotnet test --no-build", "App/bin/App.dll")])
def test_a_run_of_what_was_built_before_proves_no_later_change(tmp_path, files, changed, command, product):
    tests = _record(tmp_path, {**files, product: ""}, [changed], "pytest", "")
    os.utime(tmp_path / product, (1, 1))
    tests.record("run_shell", {"command": command}, {"state": "passed", "detail": ""}, "")
    assert not tests.passes() and tests.to_rerun()[1]
    os.utime(tmp_path / product)
    tests.record("run_shell", {"command": command}, {"state": "passed", "detail": ""}, "")
    assert tests.passes() or "cd " in command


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
    agent, answer, backend, _events = _session(tmp_path, monkeypatch, [edit[0], "Done.", edit[1], "Done."], [
        (1, red), (0, "--- PASS: TestA (0.00s)\nok  \tx\t0.1s\n")])
    assert agent.last_run_ok and "[tests pass]" in answer and "session tests passed: a_test.go" in answer
    assert len(backend.calls) == 4 and "a_test.go:5: 1" in str(backend.calls[2])


_GRADLE_OK, _CLASS_OK = "> Task :test\n\nBUILD SUCCESSFUL in 1s\n", "[INFO] Tests run: 1, Failures: 0, Errors: 0, Skipped: 0, Time elapsed: 0.1 s -- in p.ATest\n"
_KT = {"build.gradle": "", "src/A.kt": "class A\n", "ATest.kt": "class ATest\n", **_reports()}


@pytest.mark.parametrize("files, edits, calls, outputs, end, unnamed", [
    (_KT, ["src/A.kt"], [], [_GRADLE_OK], "the tests ran and none failed", True), (_NET, ["App/User.cs"], [], [_NET_OK], "the tests ran and none failed", True),
    (_KT, ["src/A.kt"], [_xml("run_tests", runner="gradle")], [_GRADLE_OK], "the tests ran and none failed", True),
    (_KT, ["src/A.kt"], [_xml("run_tests", runner="gradle")], ["> Task :test\n\nATest > good() PASSED\n\nBUILD SUCCESSFUL in 1s\n"], "tests pass", False),
    (_JAVA, ["src/main/java/A.java"], [], [_CLASS_OK], "tests pass", False),
    ({**{f"k/{name}": text for name, text in _KT.items()}, **{f"r/{name}": text for name, text in _RUST.items()}}, ["k/src/A.kt", "r/src/unit.rs"], [],
     [_GRADLE_OK, _CARGO_OK], "the tests ran and none failed", True)])
def test_the_end_says_no_more_than_the_tool_shows(tmp_path, monkeypatch, files, edits, calls, outputs, end, unnamed):
    _put(tmp_path, files)
    writes = [_xml("write_file", path=path, content=files[path] + "\n// changed\n") for path in edits]
    agent, answer, _backend, _events = _session(tmp_path, monkeypatch, [*writes, *calls, "Done."], [(0, text) for text in outputs])
    assert agent.last_run_ok and f"[{end}]" in answer and end_of(agent) == "finished"
    assert agent._run_end.tests()["passed"] is True and agent._run_end.tests()["unnamed"] is unnamed
    assert ("session tests passed:" in answer) is (not unnamed and not calls) and ("last test run: passed" in answer) is (
        not unnamed or outputs[-1] == _CARGO_OK)


_RING = {"Makefile": "test:\n\t./t\n", "ring.h": "int put(int x);\n", "ring.c": '#include "ring.h"\nint put(int x) { return -1; }\n',
         "test_ring.c": '#include "ring.h"\nint main(void) {\n\tassert(put(9) == -1);\n\tassert(take(&v) == 0 && v == 0);\n}\n'}
_RING_RED = (2, "t: test_ring.c:3: main: Assertion `put(9) == -1' failed.\nmake: *** [Makefile:2: test] Aborted\n")
_GO_F = {**_GO, "a.go": "package x\n\nfunc f() int { return 1 }\n"}
_CHANGED = pytest.mark.parametrize("files, code, edit, red, green, at", [
    (_RING, ("ring.c", "return -1;", "return 0;"), ("test_ring.c", "\tassert(put(9) == -1);\n\tassert(take(&v) == 0 && v == 0);", "\tassert(put(9) == 0);\n\tassert(take(&v) == 0 && v == 1);"),
     _RING_RED, "./t\ntest_ring: ok\n", "test_ring.c:3,4"),
    (_GO_F, ("a.go", "return 1", "return 2"), ("a_test.go", "f() != 1", "f() != 2"),
     (1, "--- FAIL: TestA (0.00s)\n    a_test.go:5: 1\nFAIL\nFAIL\tx\t0.1s\nFAIL\n"), "--- PASS: TestA (0.00s)\nok  \tx\t0.1s\n", "a_test.go:4")], ids=["c", "go"])


@_CHANGED
@pytest.mark.parametrize("check", [False, True], ids=["own run", "check"])
def test_a_test_the_task_makes_wrong_follows_the_task(tmp_path, monkeypatch, files, code, edit, red, green, at, check):
    _put(tmp_path, files)
    monkeypatch.setattr(verify, "_missing_program", lambda command, cwd: None)
    steps = [_xml("edit_file", path=path, old=old, new=new) for path, old, new in (code, edit)]
    command = {"verify_cmd": ["/bin/make", "test"] if files is _RING else ["/bin/go", "test", "./..."]} if check else {}
    agent, answer, backend, _events = _session(tmp_path, monkeypatch, [steps[0], "Done.", steps[1], "Done."], [red, (0, green)], **command)
    asked = _said(backend, 2)
    assert "comes from LocaLM, not from the person" in asked and "What the person asked for goes first" in asked
    assert len(backend.calls) == 4 and "[tests weakened]" not in _said(backend, 3) and agent.last_run_ok
    assert f"[tests pass, with changes in {at} after a failed test run: check that they are what you asked for]" in answer
    assert "was changed after it failed" not in answer and agent._run_end.tests()["touched"] == [at]


@_CHANGED
def test_a_test_that_lost_an_assertion_to_get_green_is_asked_about(tmp_path, monkeypatch, files, code, edit, red, green, at):
    _put(tmp_path, files)
    path, old, _new = edit
    path, old, easier = (path, old, "\tput(9);") if files is _RING else (path, "\tif f() != 1 {\n\t\tt.Fatal(1)\n\t}\n", "\tf()\n")
    steps = [_xml("edit_file", path=code[0], old=code[1], new=code[2]), "Done.", _xml("edit_file", path=path, old=old, new=easier), "Done.", "It was wrong."]
    agent, answer, backend, _events = _session(tmp_path, monkeypatch, steps, [red, (0, green)])
    assert len(backend.calls) == 5 and "[tests weakened]" in _said(backend, 4) and "goes first" in _said(backend, 4)
    assert f"[tests pass, but checks were removed or switched off in {path}: check that the changes in {path}:" in answer


# File: an assertion, the same with another value, and one that always holds.
_CHECK = {
    "test_a.c": ("assert(f(1) == 2);", "assert(f(1) == 3);", "assert(1);"), "a_test.cc": ("EXPECT_EQ(f(1), 2);", "EXPECT_EQ(f(1), 3);", "EXPECT_TRUE(true);"),
    "a_test.go": ("assert.Equal(t, 2, f(1))", "assert.Equal(t, 3, f(1))", "assert.True(t, true)"), "tests/a.rs": ("assert_eq!(f(1), 2);", "assert_eq!(f(1), 3);", "assert_eq!(1, 1);"),
    "ATest.java": ("assertEquals(2, f(1));", "assertEquals(3, f(1));", "assertTrue(true);"), "ATest.kt": ("assertEquals(2, f(1))", "assertEquals(3, f(1))", "assertTrue(true)"),
    "ATests.cs": ("Assert.Equal(2, F(1));", "Assert.Equal(3, F(1));", "Assert.True(true);"), "ATests.fs": ("Assert.Equal(2, f 1)", "Assert.Equal(3, f 1)", "Assert.True(true)"),
    "a.test.js": ("expect(f(1)).toBe(2);", "expect(f(1)).toBe(3);", "expect(true).toBe(true);"), "a.test.ts": ("expect(f(1)).toBe(2);", "expect(f(1)).toBe(3);", "assert.ok(true);"),
    "test_a.py": ("assert f(1) == 2", "assert f(1) == 3", "assert True"),
}


def _became(folder: Path, path: str, before: str, after: str, coded: bool = True) -> tuple[bool, str]:
    """Whether the model is asked about the failed test *path* that was *before* and is *after*, and the lines the end names."""
    tests = SessionTests(_put(folder, {path: before, "src/x.c": "\n"}))
    tests.begin()
    tests.settle(SessionRun("failed", [path], failed_runs=[([path], 1, "")]))
    _put(folder, {path: after, **({"src/x.c": "int x;\n"} if coded else {})})
    tests.look()
    return bool(tests.weakened()), "".join(tests.touched()).removeprefix(path)


@pytest.mark.parametrize("path", _CHECK)
def test_every_change_is_named_and_fewer_assertions_are_asked_about(tmp_path, path):
    check, other, always = _CHECK[path]
    sign = "#" if path.endswith(".py") else "//"
    for after, asked, named in (
            (check, False, ""), (f"\n{check}  \n", False, ""), (f"  {check}", False, ":1"), (f"{check}\n{other}", False, ":2"), (other, False, ":1"),
            ("", True, ":1"), (always, True, ":1"), (f"{sign} {check}", True, ":1")):
        assert _became(tmp_path, path, check + "\n", after + "\n") == (asked, named), after
    assert _became(tmp_path, path, check + "\n", other + "\n", coded=False) == (True, ":1")


_ROWS = "package x\n\nvar rows = []row{\n\t{1, 2},\n\t{2, 4},\n}\n\nfunc TestA(t *testing.T) {\n\tassert.Equal(t, rows[0].b, f(1))\n}\n"
_PAIRS = "@pytest.mark.parametrize('a, b', [\n    (1, 2),\n    (2, 4),\n])\ndef test_f(a, b):\n    assert f(a) == b\n"
_MOCK = "def test_m(m):\n    send(m)\n    m.post.assert_called_once_with('a', 3)\n    assert m.x\n"
_REQUEST = "it('a', async () => {\n  await request(app).get('/')\n    .expect(200)\n    .expect('x');\n});\n"
_ROUTES = 'class ATest {\n  static final String R = """\n      GET /api/*\n      """;\n  @Test\n  void adds() {\n    assertEquals(2, f(1));\n    assertEquals(3, f(3));\n  }\n}\n'
_LIB = ("fn div(b: i32) -> Option<i32> {\n    if b == 0 {\n        panic!(\"zero\");\n    }\n    None\n}\n#[cfg(test)]\nmod tests {\n    #[test]\n    fn t() {\n"
        "        assert_eq!(div(0), None);\n    }\n}\n")


@pytest.mark.parametrize("path, before, old, new, asked, named", [
    ("a_test.go", _ROWS, "{2, 4}", "{2, 5}", False, ":5"), ("test_a.py", _PAIRS, "    (2, 4),\n", "", False, ":3"), ("test_a.py", _MOCK, "    m.post.assert_called_once_with('a', 3)\n", "", True, ":3"),
    ("a.test.js", _REQUEST, "    .expect(200)\n", "", True, ":3"), ("ATest.java", _ROUTES, "    assertEquals(2, f(1));\n", "", True, ":7"),
    ("ATest.java", _ROUTES, "  @Test\n", "", False, ":5"), ("test_a.py", "def test_a():\n    f(1)\n    done()\n", "    done()\n", "", False, ":2"),
    ("src/lib.rs", _LIB, 'panic!("zero");', "return None;", False, ""), ("src/lib.rs", _LIB, "None);", "Some(1));", False, ":11"), ("src/lib.rs", _LIB, "        assert_eq!(div(0), None);\n", "", True, ":11"),
    ("src/lib.rs", _LIB, "    #[test]", "    #[ignore]\n    #[test]", True, ":9"), ("src/lib.rs", _LIB, "    #[test]", "    #[should_panic]\n    // later\n    #[test]", True, ":9,10"),
    ("a.test.js", "expect(f(1)).toBe(2);\n", "f(1)).", "f(1))\n  .", False, ":1,2"), ("test_a.py", "from t import assert_ok, b\nx()\n", "from t import assert_ok, b\n", "", True, ":1"),
    ("test_a.py", "assert old(1) == 1\nassert old(2) == 2\n", "old", "new", False, ":1,2"), ("test_a.py", "a()\nb()\nc()\n", "a()\nb()\nc()", "b()\nc()\na()", False, ":1,3"),
    ("test_a.py", "a()\n\f\nb()\nc()\n", "b()", "d()", False, ":3")],
    ids=["a row of a table in Go", "a row of parametrize", "an assertion of a mock", "expect of supertest", "behind /* in a text", "the mark of a test", "the last line", "code above the tests",
         "a test in a file of code", "an assertion in a file of code", "ignored above the first test", "should_panic above the first test", "an expect over two lines", "an import", "a renamed function", "a moved line", "below a form feed"])
def test_no_change_of_a_failed_test_ends_as_a_bare_pass(tmp_path, path, before, old, new, asked, named):
    assert _became(tmp_path, path, before, before.replace(old, new)) == (asked, named)
    assert _became(tmp_path, path, before, before) == (False, "")


def test_many_changed_lines_are_compared_in_no_time(tmp_path):
    before, after = ("".join(f"assert {name}({n}) == {n}\n" for n in range(20_000)) for name in ("old", "new"))
    began = time.process_time()
    asked, named = _became(tmp_path, "test_a.py", before, after)
    assert not asked and named and time.process_time() - began < 5


def test_the_end_names_only_the_lines_that_were_changed(tmp_path):
    before = "def test_x():\n    assert f(1) == 2\n\ndef test_y():\n    assert f(1) == 30\n\ndef test_z():\n    assert f(1) == 3\n"
    tests = _changed_after_red(tmp_path, "test_a.py", before, before.replace("== 2\n", "== 3\n"))
    assert tests.touched() == ("test_a.py:2",) and not tests.weakened()
    _put(tmp_path, {"test_a.py": before})
    assert not tests.touched()


_SUM = "import unittest\nfrom calc import add\nclass TestCalc(unittest.TestCase):\n    def test_add(self):\n        self.assertEqual(add(1, 2), 4)\n"
_TEXT = "def test_text():\n    assert text() == 'a, b'\n"
_ALL_OK = ("passed", "Ran 1 test in 0.001s\n\nOK\n")
_ONE_RED = ("failed", "F\nFAIL: test_add (test_calc.TestCalc.test_add)\nTraceback (most recent call last):\n  File \"/w/test_calc.py\", line 5, in test_add\nAssertionError: -1 != 4\n\n"
            "Ran 1 test in 0.001s\n\nFAILED (failures=1)\n")
_THREE = ("test_calc.py", _SUM.replace(", 4)", ", -1)"))


def _named(folder: Path, *steps) -> tuple[SessionTests, tuple[str, ...]]:
    """The record of a task with the runs and changes *steps*, and what its last line names: a change is ``(file, text)`` by a write tool,
    with True after it by a command; ``began`` is where a run in the background begins that is read as ``late``."""
    tests, began = SessionTests(_put(folder, {"calc.py": "def add(a, b):\n    return a - b\n", "test_calc.py": _SUM, "test_text.py": _TEXT})), None
    tests.begin()
    for step in steps:
        if step == "began":
            began = tests.look()
        elif step == "late" or step[0] in ("passed", "failed"):
            state, output = _ONE_RED if step == "late" else step
            tests.record("run_shell", {"command": "python -m unittest"}, {"state": state, "detail": ""}, output, **({"began": began} if step == "late" else {}))
        else:
            if len(step) == 2:
                tests.keep(step[0])
            _put(folder, {step[0]: step[1]})
    tests.look()
    return tests, tests.touched()


@pytest.mark.parametrize("steps, named", [
    ([_THREE, _ONE_RED, _ALL_OK], ()), ([("test_new.py", _TEXT), _ONE_RED, ("test_new.py", _TEXT + "\n\n"), _ALL_OK], ()),
    ([("test_new.py", _TEXT), _ONE_RED, ("test_new.py", _TEXT.replace("a, b", "a")), _ALL_OK], ("test_new.py:2",)),
    ([_ONE_RED, _THREE, _ALL_OK], ("test_calc.py:5",)), ([_ONE_RED, _THREE, ("test_calc.py", _SUM), _ALL_OK], ()), ([_ONE_RED, _THREE, ("test_calc.py", _SUM, True), _ALL_OK], ()),
    ([_ONE_RED, ("test_new.py", _TEXT), ("test_new.py", _TEXT + "\n# more\n"), _ALL_OK], ()), ([_ONE_RED, ("calc.py", "def add(a, b):\n    return a + b\n"), _ALL_OK], ()),
    ([_ONE_RED, (*_THREE, True), _ALL_OK], ("test_calc.py",)), ([_ONE_RED, (*_THREE, True), ("test_calc.py", _SUM + "# more\n"), _ALL_OK], ("test_calc.py",)),
    ([_ONE_RED, ("test_calc.py", _SUM + "# more\n"), (*_THREE, True), _ALL_OK], ("test_calc.py:5",)),
    ([_ONE_RED, _ALL_OK, _THREE, _ALL_OK], ("test_calc.py:5",)), ([_ONE_RED, ("passed", "Ran 1 test in 0.001s\n\nOK (skipped=1)\n"), _THREE, _ALL_OK], ("test_calc.py:5",)),
    ([_ONE_RED, ("test_text.py", _TEXT.replace("a, b", "a,b")), _ALL_OK], ("test_text.py:2",)), ([_ONE_RED, ("test_text.py", _TEXT.replace("\n", " \n") + "\n"), _ALL_OK], ()),
    (["began", _THREE, "late", _ALL_OK], ("test_calc.py:5",)), ([_THREE, _ALL_OK], ())],
    ids=["changed before the first red run", "added before it", "added before it, changed after it", "changed", "put back", "put back by a command", "a new file", "only code", "changed by a command",
         "changed by a command, then by a tool", "changed by a tool, then by a command", "a green run between", "a skipped one between", "blanks in a text, nothing failed there", "blanks at the end",
         "changed during a run in the background", "no red run"])
def test_every_test_file_changed_since_the_first_red_run_is_named(tmp_path, steps, named):
    assert _named(tmp_path, *steps)[1] == named


def test_what_each_of_two_failed_runs_names_is_known_by_its_lines(tmp_path):
    files = {"test_a.py": _TEXT, "tests/b_test.go": "package x\n\nfunc TestB(t *testing.T) {\n\tcheck(t, 7)\n}\n"}
    tests = SessionTests(_put(tmp_path, files))
    tests.begin()
    tests.settle(SessionRun("failed", list(files), failed_runs=[([name], 1, "") for name in files]))
    _put(tmp_path, {"test_a.py": _TEXT.replace("a, b", "a"), "tests/b_test.go": files["tests/b_test.go"].replace("7", "8.5")})
    tests.look()
    assert tests.touched() == ("test_a.py:2", "tests/b_test.go:4")


def test_a_folder_that_became_too_large_names_no_file_it_did_not_see(tmp_path, monkeypatch):
    tests, _ = _named(tmp_path, _ONE_RED)
    monkeypatch.setattr("localm.plugins.coder.session_tests.files_state", lambda cwd: None)
    tests.look()
    assert tests.touched() == ()


_DJANGO = {"manage.py": "", "polls/models.py": "def v():\n    return 1\n", "polls/tests.py": "from django.test import TestCase\nclass T(TestCase):\n    def test_v(self):\n        self.assertEqual(v(), 3)\n"}
_UNITTEST = (1, "F\nFAIL: test_v (polls.tests.T.test_v)\nTraceback (most recent call last):\n  File \"/w/polls/tests.py\", line 4, in test_v\nAssertionError: 1 != 3\n\nRan 1 test in 0.002s\n\nFAILED (failures=1)\n")
_BELOW = {"package.json": '{"scripts": {"test": "jest"}}', "calc.js": "exports.v = 1;\n", "__tests__/calc.js": "test('v', () => {\n  expect(v).toBe(3);\n});\n"}


@pytest.mark.parametrize("files, command, edits, outputs, named", [
    (_DJANGO, "python manage.py test", [("polls/models.py", "return 1", "return 2"), ("polls/tests.py", ", 3)", ", 2)")], [_UNITTEST, (0, ".\nRan 1 test in 0.002s\n\nOK\n")], "polls/tests.py:4"),
    (_DJANGO, "pytest", [("polls/models.py", "return 1", "return 2"), ("polls/tests.py", ", 3)", ", 2)")],
     [(1, "FAILED polls/tests.py::T::test_v - AssertionError: 1 != 3\n=== 1 failed in 0.01s ===\n"), (0, "=== 1 passed in 0.01s ===\n")], "polls/tests.py:4"),
    ({"calc.py": "a = 1\n", "check_calc.py": "import calc\ndef check_a():\n    assert calc.a == 3\n"}, "pytest", [("calc.py", "= 1", "= 2"), ("check_calc.py", "== 3", "== 2")],
     [(1, "FAILED check_calc.py::check_a - assert 1 == 3\n=== 1 failed in 0.01s ===\n"), (0, "=== 1 passed in 0.01s ===\n")], "check_calc.py:3"),
    (_BELOW, "npx jest", [("calc.js", "= 1", "= 2"), ("__tests__/calc.js", "(3)", "(2)")],
     [(1, "FAIL __tests__/calc.js\n  \u25cf v\n\n    x\n\nTests:       1 failed, 1 total\n"), (0, "PASS __tests__/calc.js\nTests:       1 passed, 1 total\n")], "__tests__/calc.js:2"),
    (_GO_F, "go test ./...", [("a.go", "return 1", "return q"), None, ("a.go", "return q", "return 1"), ("a_test.go", "\t}\n}\n", "\t}\n}\n\nfunc TestG(t *testing.T) {\n\tg(t)\n}\n")],
     [(1, "# x [x.test]\n./a.go:3:25: undefined: q\nFAIL\tx [build failed]\nFAIL\n"), (0, "ok  \tx\t0.1s\n")], "a_test.go:9,10,11")],
    ids=["tests.py of Django", "tests.py with pytest", "a name that only the run knows", "__tests__ of jest", "a build that failed"])
def test_a_test_file_with_another_name_and_a_test_added_after_a_failed_build_are_named(tmp_path, monkeypatch, files, command, edits, outputs, named):
    _put(tmp_path, files)
    run = _xml("run_shell", command=command)
    steps = [run if step is None else _xml("edit_file", path=step[0], old=step[1], new=step[2]) for step in edits]
    _agent, answer, _backend, _events = _session(tmp_path, monkeypatch, [*([] if None in edits else [run]), *steps, run, "Done."], outputs)
    assert f", with changes in {named} after a failed test run: check that they are what you asked for]" in answer


@pytest.mark.parametrize("path, test", [
    *((path, True) for path in ("polls/tests.py", "tests/check_calc.py", "tests/conftest.py", "__tests__/calc.js", "HTTPTest.java", "src/test/groovy/ASpec.groovy", "spec/calc_spec.py", "testCalc.js", "test2.c", "tests/common/mod.rs")),
    *((path, False) for path in ("check_calc.py", "latest.py", "contest.js", "src/testing/a.py", "src/special.rs", "attest/a.go", "tested.py", "tests/data.txt"))])
def test_which_changed_files_are_named_as_tests(tmp_path, path, test):
    tests = SessionTests(_put(tmp_path, {"test_y.py": "y()\n", path: "one\n"}))
    tests.begin()
    tests.settle(SessionRun("failed", ["test_y.py"], failed_runs=[(["test_y.py"], 1, "")]))
    tests.keep(path)
    _put(tmp_path, {path: "two and\n"})
    tests.look()
    assert tests.touched() == ((f"{path}:1",) if test else ())


_IF_M = "\tif M() != 7 {\n\t\tt.Fatal(1)\n\t}\n"


@pytest.mark.parametrize("first, second, named, asked", [
    ([], [("n_test.go", "t, 1", "t, 20"), ("m.go", "return 5", "return 7")], "tests pass, with changes in n_test.go:4 after a failed test run: check that they are", 0),
    ([None, ("m_test.go", "!= 7", "!= 80")], [("m.go", "return 5", "return 8")], "tests pass, with changes in m_test.go:4 after a failed test run: check that they are", 1),
    ([None, ("m_test.go", _IF_M, "\tM()\n")], [("m.go", "return 5", "return 8")], "tests pass, but checks were removed or switched off in m_test.go: check that the changes in m_test.go:4 are", 1)],
    ids=["the red run of the goal", "a change of the round before", "an assertion lost in the round before"])
def test_the_rounds_of_a_goal_know_what_failed_before(tmp_path, monkeypatch, first, second, named, asked):
    from localm.plugins.coder.cli.goal import _run_goal_loop
    _put(tmp_path, {"go.mod": "module x\n", "m.go": "package x\n\nfunc M() int { return 5 }\n", "m_test.go": "package x\n\nfunc TestM(t *testing.T) {\n" + _IF_M + "}\n",
                    "n_test.go": "package x\n\nfunc TestN(t *testing.T) {\n\tcheck(t, 1)\n}\n"})
    rounds, seen = [list(first), list(second)], []

    def run(*_args, **_options):
        good = "return 5" not in (tmp_path / "m.go").read_text(encoding="utf-8")
        return SubprocessResult(ok=good, returncode=0 if good else 1, stderr="", stdout="--- PASS: TestM (0.00s)\n--- PASS: TestN (0.00s)\nok  \tx\t0.1s\n" if good else
                                "--- FAIL: TestM (0.00s)\n    m_test.go:5: 1\nFAIL\nFAIL\tx\t0.1s\nFAIL\n")

    def check(*_args):
        done = run()
        seen.append(done.returncode)
        return done.returncode, done.stdout

    class Model(_Backend):
        def chat(self, messages, **options):
            left = rounds[min(len(seen), 1)]
            self.replies = ["Done." if not left else _xml("run_shell", command="go test ./...") if left[0] is None else
                            _xml("edit_file", path=left[0][0], old=left[0][1], new=left[0][2])]
            said = super().chat(messages, **options)
            del left[:0 if self.replies else 1]
            return said
    for place in (shell, base, verify):
        monkeypatch.setattr(place, "run_subprocess", run)
    monkeypatch.setattr(shell, "resolve_tool", lambda name, project=None: f"/bin/{name}")
    monkeypatch.setattr("localm.plugins.coder.cli._run_verify", check)
    model = Model([])
    agent = _agent(tmp_path, model)
    agent._verify_refusal = lambda *_args, **_options: None
    met, answer = _run_goal_loop(agent, "make M right", "go test ./...", 3, tmp_path)
    assert met and seen == [1, 0] and f"[{named} what you asked for]" in answer
    assert sum("[tests weakened]" in _said(model, n) for n in range(len(model.calls))) == asked
    agent._session_tests.reset()
    assert agent._session_tests.red is None and not agent._session_tests.kept and not agent._session_tests.baseline


def test_a_further_round_knows_which_tests_are_gone_and_which_failed_before(tmp_path):
    tests, _ = _named(tmp_path)
    tests.record("run_shell", {"command": "pytest"}, {"state": "failed", "detail": ""}, "FAILED test_calc.py::test_add - x\n=== 1 failed in 0.01s ===\n")
    tests.reset(same=True)
    assert not tests.deleted()
    (tmp_path / "test_calc.py").unlink()
    assert tests.deleted() == {"test_calc.py"}
    tests.reset(same=True)
    assert tests.deleted() == {"test_calc.py"} and tests.failed_before == {"test_calc.py::test_add"} and not tests.runs
    tests.reset()
    assert not tests.deleted() and not tests.failed_before


def test_the_first_tests_in_a_file_of_rust_are_new_tests(tmp_path):
    added = "#[cfg(test)]\nmod t {\n    #[test]\n    fn b() { m(); }\n}\n"
    files = {"Cargo.toml": "", "src/m.rs": "pub fn m() {}\n", "src/n.rs": "pub fn n() {}\n" + added, "tests/f.rs": "#[test]\nfn f() {}\n"}
    tests = SessionTests(_put(tmp_path, files))
    tests.begin()
    tests.record("run_shell", {"command": "cargo test"}, {"state": "failed", "detail": ""}, "running 1 test\ntest f ... FAILED\n\ntest result: FAILED. 0 passed; 1 failed\n")
    for path, text, named in (("src/m.rs", files["src/m.rs"] + added, ()), ("src/n.rs", "pub fn n() { }\n" + added, ()), ("src/n.rs", files["src/n.rs"].replace("m();", "n();"), ("src/n.rs:5",))):
        tests.keep(path)
        _put(tmp_path, {path: text})
        tests.look()
        assert tests.touched() == named


@pytest.mark.parametrize("held", ["class A {\r\n  void B() { Assert.Equal(1, F()); }\r\n}\r\n".encode("utf-16"), b"class A {\r  void B() { Assert.Equal(1, F()); }\r}\r"], ids=["UTF-16", "old line ends"])
def test_a_failed_test_file_nobody_changed_is_not_named_whatever_its_encoding_is(tmp_path, held):
    _put(tmp_path, {"A.cs": "\n", "ATests.cs": ""})
    (tmp_path / "ATests.cs").write_bytes(held)
    tests = SessionTests(tmp_path)
    tests.begin()
    tests.settle(SessionRun("failed", ["ATests.cs"], failed_runs=[(["ATests.cs"], 1, "")]))
    _put(tmp_path, {"A.cs": "class A {}\n"})
    tests.look()
    assert not tests.touched()
    (tmp_path / "ATests.cs").write_bytes(held.replace(b"1", b"2"))
    assert tests.touched()


@pytest.mark.parametrize("case, named", [("it never failed", ("test_local.py:2",)), ("it failed later", ("test_local.py:2",)), ("the task made it", ())])
def test_a_test_file_that_git_ignores_is_named_too(tmp_path, case, named):
    text = "def test_l():\n    assert l() == 1\n"
    _put(tmp_path, {".gitignore": "test_local.py\n", "test_c.py": text, **({} if named == () else {"test_local.py": text})})
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True, capture_output=True)
    written: list[str] = []
    tests = SessionTests(tmp_path, written=lambda: written)
    tests.begin()
    for path in ("test_c.py", *(["test_local.py"] if case == "it failed later" else [])):
        tests.record("run_shell", {"command": f"pytest {path}"}, {"state": "failed", "detail": ""}, f"FAILED {path}::test_l - x\n=== 1 failed in 0.01s ===\n")
    for new in ([text] if named == () else []) + [text.replace("1", "20")]:
        tests.keep("test_local.py")
        _put(tmp_path, {"test_local.py": new})
        written[:] = ["test_local.py"]
    tests.look()
    assert tests.touched() == named


def test_a_sub_agent_and_the_task_name_the_changes_of_each_other(tmp_path):
    for folder, first in ((tmp_path / "a", "task"), (tmp_path / "b", "agent")):
        task, _ = _named(folder, *([_ONE_RED] if first == "task" else []))
        agent = SessionTests(folder)
        agent.begin()
        if first == "agent":
            agent.record("run_shell", {"command": "python -m unittest"}, {"state": "failed", "detail": ""}, _ONE_RED[1])
        agent.keep("test_calc.py")
        _put(folder, dict([_THREE]))
        task.take_over(agent)
        task.look()
        assert task.touched() == ("test_calc.py:5",)


def test_a_test_that_did_not_run_again_stays_watched_and_the_others_are_not(tmp_path):
    before = "def test_x():\n    assert f(1) == 2\n"
    tests = SessionTests(_put(tmp_path, {"a.py": "\n", "test_a.py": before, "test_b.py": before}))
    tests.begin()
    for state, output in (("failed", "test_b.py:4: PytestUnknownMarkWarning: x\nFAILED test_a.py::test_x - assert 1 == 2\n=== 1 failed, 1 passed, 1 warning in 0.01s ===\n"),
                          ("passed", "=== 1 passed, 1 skipped in 0.01s ===\n")):
        tests.record("run_shell", {"command": "pytest"}, {"state": state, "detail": ""}, output)
        assert list(tests.baseline) == ["test_a.py"]
    _put(tmp_path, {"test_a.py": "def test_x():\n    f(1)\n"})
    assert tests.weakened() == {"test_a.py": ["assert f(1) == 2"]}


@pytest.mark.parametrize("tool, args", [("edit_file", {"path": "./pkg/c_test.go", "old": "t, 7", "new": "t, 8"}), ("edit_files", {"edits": [{"path": "pkg/c_test.go", "old": "t, 7", "new": "t, 8"}]}),
                                        ("search_replace", {"pattern": "t, 7", "replacement": "t, 8", "glob": "**/c_test.go"})])
def test_a_change_of_a_test_that_did_not_fail_is_named_whichever_tool_makes_it(tmp_path, monkeypatch, tool, args):
    _put(tmp_path, {"go.mod": "module x\n", "a.go": _GO_F["a.go"], "a_test.go": _GO["a_test.go"], "pkg/c_test.go": "package pkg\n\nfunc TestC(t *testing.T) {\n\tcheck(t, 7)\n}\n"})
    code = [_xml("edit_file", path="a.go", old=f"return {old}", new=f"return {new}") for old, new in ((1, 2), (2, 1))]
    change = '<tool_call>\n' + json.dumps({"name": tool, "args": args}) + '\n</tool_call>'
    agent, answer, _backend, _events = _session(tmp_path, monkeypatch, [code[0], "Done.", code[1], change, "Done."], [
        (1, "--- FAIL: TestA (0.00s)\n    a_test.go:5: 1\nFAIL\nFAIL\tx\t0.1s\nFAIL\n"), (0, "--- PASS: TestA (0.00s)\n--- PASS: TestC (0.00s)\nok  \tx\t0.1s\n")])
    assert "[tests pass, with changes in pkg/c_test.go:4 after a failed test run: check that they are what you asked for]" in answer


def _changed_after_red(folder: Path, path: str, before: str, after: str) -> SessionTests:
    """The tests of a task in which *path* failed with the text *before* in localm's own run and then became *after*."""
    tests = SessionTests(_put(folder, {path: before, "x.c": "\n"}))
    tests.begin()
    _put(folder, {"x.c": "int x;\n"})
    tests.settle(SessionRun("failed", [path], failed_runs=[([path], 1, "")]))
    _put(folder, {path: after})
    tests.look()
    return tests


def test_a_test_that_failed_by_name_alone_is_watched(tmp_path):
    test = "int main(void) {\n    assert(f(1) == 2);\n}\n"
    tests = SessionTests(_put(tmp_path, {"a.c": "\n", "tests/test_a.c": test, "tests/test_b.c": test}))
    tests.begin()
    _put(tmp_path, {"a.c": "int a;\n"})
    tests.record("run_shell", {"command": "ctest --test-dir build"}, {"state": "failed", "detail": "exit 8"},
                 "1/1 Test #1: test_a ....***Failed    0.01 sec\n\n0% tests passed, 1 tests failed out of 1\n\nThe following tests FAILED:\n\t  1 - test_a (Failed)\n")
    assert list(tests.baseline) == ["tests/test_a.c"]
    _put(tmp_path, {"tests/test_a.c": test.replace("assert(f(1) == 2);", "f(1);")})
    assert tests.weakened() == {"tests/test_a.c": ["assert(f(1) == 2);"]}


@pytest.mark.parametrize("path, text, gone, red, green", [
    ("test_a.py", "def test_x():\n    assert f(1) == 2\ndef test_y():\n    assert f(0) == 0\n", ("test_x", "check_x"),
     "test_a.py::test_x FAILED [ 50%]\ntest_a.py::test_y PASSED [100%]\nFAILED test_a.py::test_x - assert 1 == 2\n=== 1 failed, 1 passed in 0.01s ===\n",
     "test_a.py::test_y PASSED [100%]\n=== 1 passed in 0.01s ===\n"),
    ("ATest.java", "class ATest {\n  @Test\n  void adds() { assertEquals(3, f(1)); }\n  @Test\n  void subs() { assertEquals(0, f(0)); }\n}\n", ("  @Test\n  void adds", "  void adds"),
     "[ERROR] ATest.adds -- Time elapsed: 0.01 s <<< FAILURE!\nx\n[ERROR] Tests run: 2, Failures: 1, Errors: 0, Skipped: 0\n", "[INFO] Tests run: 1, Failures: 0, Errors: 0, Skipped: 0\n")],
    ids=["python", "java"])
def test_a_failed_test_that_is_not_collected_any_more_is_missed(tmp_path, path, text, gone, red, green):
    tests = SessionTests(_put(tmp_path, {path: text, "a.c": "\n"}))
    tests.begin()
    _put(tmp_path, {"a.c": "int a;\n"})
    tests.settle(SessionRun("failed", [path], failed_runs=[([path], 1, red)]))
    _put(tmp_path, {path: text.replace(*gone)})
    tests.settle(SessionRun("passed", [path], green_runs=[([path], green)]))
    assert not tests.passes() and tests.not_again() and not tests.weakened()


@pytest.mark.parametrize("text, name, named", [
    ("int main(void) { return 0; }\n", "test_a", False), ('#include "mylib.h"\nint main(void) { return 0; }\n', "mylib.test_a", False), ("int main(void) { return 0; }\n", "main", False),
    ("int main(void) { return 0; }\n", "mylib.test_b", True), ("TEST(RingTest, Adds) {}\n", "RingTest.Adds", True), ("TEST_P(RingTest, Adds) {}\n", "All/RingTest.Adds/0", True),
    ('TEST_CASE("adds a ring") {}\n', "adds a ring", True), ("// see RingTest\n", "RingTest.Adds", False)])
def test_a_test_of_ctest_belongs_to_the_file_that_declares_it(tmp_path, text, name, named):
    from localm.plugins.coder.own_run import named_for
    assert named_for(_put(tmp_path, {"tests/test_b.cc": text}), "tests/test_b.cc", {name}) is named


def test_a_renamed_test_is_missed_also_when_another_file_ran_too(tmp_path):
    text = "def test_x():\n    assert f(1) == 2\ndef test_y():\n    assert f(0) == 0\n"
    tests = SessionTests(_put(tmp_path, {"test_a.py": text, "a.c": "\n"}))
    tests.begin()
    _put(tmp_path, {"a.c": "int a;\n"})
    tests.settle(SessionRun("failed", ["test_a.py"], failed_runs=[(["test_a.py"], 1, "test_a.py::test_x FAILED [ 50%]\ntest_a.py::test_y PASSED [100%]\n"
                                                                    "FAILED test_a.py::test_x - assert 1 == 2\n=== 1 failed, 1 passed in 0.01s ===\n")]))
    _put(tmp_path, {"test_a.py": text.replace("test_x", "check_x"), "test_b.py": "def test_z():\n    pass\n"})
    both = ["test_a.py", "test_b.py"]
    tests.settle(SessionRun("passed", both, green_runs=[(both, "test_a.py::test_y PASSED [ 50%]\ntest_b.py::test_z PASSED [100%]\n=== 2 passed in 0.01s ===\n")]))
    assert "test_x in test_a.py" in tests.not_again() and not tests.passes()


_PRICE = {"package.json": '{"scripts": {"test": "node --test"}}', "src/price.mjs": "export const a = 1;\n", "src/price.test.mjs": 'import { a } from "./price.mjs";\n'}
_NODE_OK = "\u2714 shows (0.4ms)\n\u2139 tests 1\n\u2139 suites 0\n\u2139 pass 1\n\u2139 fail 0\n\u2139 skipped 0\n"
_NODE_RED = "\u2716 shows (0.4ms)\n\u2139 tests 1\n\u2139 suites 0\n\u2139 pass 0\n\u2139 fail 1\n\u2139 skipped 0\n"
_MESON_OK = "1/1 x:%s OK              0.00s\n\nOk:                1   \nFail:              0   \n"
_BUILT = (0, "1/1 Test #1: a ....   Passed    0.00 sec\n\n100% tests passed, 0 tests failed out of 1\n")


@pytest.mark.parametrize("files, path, command, outputs, end", [
    (_PRICE, "src/price.mjs", ["/bin/npm", "test"], [(0, _NODE_OK)], "[tests pass]"),
    ({**_PRICE, "package.json": '{"scripts": {"test": "mocha"}}'}, "src/price.mjs", ["/bin/npm", "test"], [(0, "\n  \u2714 shows\n\n  1 passing (2ms)\n")], "[tests pass]"),
    ({**_PRICE, "package.json": '{"scripts": {"test": "ava"}}'}, "src/price.mjs", ["/bin/npm", "test"], [(0, "\n  \u2714 shows\n  \u2500\n\n  1 test passed\n")], "[tests pass]"),
    ({**_PRICE, "package.json": '{"scripts": {"test": "jasmine"}}'}, "src/price.mjs", ["/bin/npm", "test"], [(0, "Started\n.\n\n1 spec, 0 failures\n")], "[tests pass]"),
    ({**_PRICE, "package.json": '{"scripts": {"test": "node check.js"}}'}, "src/price.mjs", ["/bin/npm", "test"], [(0, _NODE_OK)],
     "[not tested: nothing is known of src/price.test.mjs (nothing shows that it ran)]"),
    (_PRICE, "src/price.mjs", ["/bin/npm", "test"], [(0, _NODE_OK), (1, _NODE_RED)], "[not tested: nothing is known of src/price.test.mjs (the check passed, but run alone it fails)]"),
    (_KT, "src/A.kt", ["/bin/gradle", "test", "--console=plain"], [(0, _GRADLE_OK)], "[the tests ran and none failed]"),
    (_C, "src/a.c", verify.FoundCommand("/bin/cmake --build build && /bin/ctest --test-dir build --output-on-failure"), [(0, _BUILT[1].replace("a ....", "test_all ...."))], "[tests pass]"),
    (_C, "src/a.c", verify.FoundCommand("/bin/cmake --build build && /bin/ctest --test-dir build --output-on-failure"), [_BUILT], "[the tests ran and none failed]"),
    (_C, "src/a.c", ["/bin/meson", "test", "-C", "build"], [(0, _MESON_OK % "test_all")], "[tests pass]"),
    (_C, "src/a.c", ["/bin/meson", "test", "-C", "build"], [(0, _MESON_OK % "other")], "[the tests ran and none failed]"),
    ({"meson.build": "", "build/meson-private/x": "", "b.c": "\n", "test_b.c": "\n"}, "b.c", None, [(0, _MESON_OK % "a")], "[the tests ran and none failed]"),
    ({"meson.build": "", "build/meson-private/x": "", "b.c": "\n", "test_b.c": "\n"}, "b.c", None, [(0, _MESON_OK % "b")], "[tests pass]"),
    ({"Makefile": "test:\n\tpytest -q\n", "a.py": "a = 1\n", "test_a.py": "import a\n"}, "a.py", ["/bin/make", "test"],
     [(0, "pytest -q\n.                     [100%]\n1 passed in 0.01s\n")], "[tests pass]"),
    ({"Makefile": "test:\n\tpytest -q\n", "a.py": "a = 1\n", "test_a.py": "import a\n"}, "a.py", ["/bin/make", "test"],
     [(0, "pytest -q\n.                     [100%]\n1 passed in 0.01s\n"), (1, "FAILED test_a.py::test_a - assert 1 == 2\n1 failed in 0.01s\n")],
     "[not tested: nothing is known of test_a.py (the check passed, but run alone it fails)]")],
    ids=["node", "mocha", "ava", "jasmine", "another program", "node, red alone", "gradle", "ctest", "ctest, another test", "meson", "meson, another test", "meson, own run of another test", "meson, own run", "make", "make, red alone"])
def test_a_green_check_of_the_project_counts_for_the_test_files_it_ran(tmp_path, monkeypatch, files, path, command, outputs, end):
    _put(tmp_path, files)
    monkeypatch.setattr(verify, "_missing_program", lambda command, cwd: None)
    monkeypatch.setattr(base, "run_subprocess", lambda *args, **options: shell.run_subprocess(*args, **options))
    write = _xml("write_file", path=path, content=files[path] + "// changed\n" if not path.endswith(".py") else files[path] + "b = 2\n")
    _agent, answer, _backend, _events = _session(tmp_path, monkeypatch, [write, *["Done."] * 3], outputs, verify_cmd=command)
    assert end in answer


_GO_BROKEN = ("FAIL\tshop/cmd [build failed]\n?   \tshop/price\t[no test files]\nFAIL\n# shop/cmd\ncmd/main.go:9:26: not enough arguments in call to price.Total\n"
              "\thave (number)\n\twant (int, int)\n")
_GO_NONE = "?   \tshop/cmd\t[no test files]\n?   \tshop/price\t[no test files]\n"
_NO_TEST = {"state": "unknown", "detail": "no test ran"}


def _reds(folder, first, printed, then, told=_NO_TEST, output=_GO_NONE):
    tests = SessionTests(_put(folder, {"go.mod": "module shop\n", "cmd/main.go": "package main\n"}))
    tests.begin()
    tests.record("run_shell", {"command": first}, {"state": "failed", "detail": "exit 1"}, printed)
    tests.record("run_shell", {"command": then}, told, output)
    return len(tests.reds())


@pytest.mark.parametrize("command, broken", [
    ("go test ./...", _GO_BROKEN), ("cargo test", "error: could not compile `x` (lib test) due to 1 previous error\n"), ("gradle test", "> Task :compileJava FAILED\n\nBUILD FAILED in 1s\n"),
    ("mvn test", "[ERROR] COMPILATION ERROR : \n[ERROR] /x/A.java:[3,1] wrong\n"), ("dotnet test", "/x/A.cs(3,1): error CS1002: ; expected [/x/a.csproj]\n")])
def test_a_build_that_broke_is_no_open_failure_after_the_same_run_ended_well_without_a_test(tmp_path, command, broken):
    assert _reds(tmp_path, command, broken, command) == 0
    assert _reds(tmp_path, command, broken, command + " x") == 1 and _reds(tmp_path, command, broken, "cd cmd && " + command) == 1
    assert _reds(tmp_path, command, broken, command, {"state": "unknown", "detail": "exit 0"}) == 1


@pytest.mark.parametrize("command, broken", [
    ("go test ./...", "--- FAIL: TestA (0.00s)\nFAIL\nFAIL\tshop/a\t0.1s\nFAIL\tshop/cmd [build failed]\n"), ("npx jest --passWithNoTests", "  \u25cf Test suite failed to run\n"),
    ("ctest --test-dir build", "Could not find executable a\n"), ("make test", "a.c:3:1: error: wrong\nmake: *** [Makefile:2: a.o] Error 1\n")],
    ids=["a named test", "jest told to pass without tests", "ctest builds nothing", "make"])
def test_any_other_failure_stays_open_after_a_run_without_a_test(tmp_path, command, broken):
    assert _reds(tmp_path, command, broken, command) == 1


def test_the_end_after_a_repaired_build_says_that_no_test_ran_and_not_that_tests_fail(tmp_path, monkeypatch):
    _put(tmp_path, {"go.mod": "module shop\n", "cmd/main.go": "package main\n\nfunc main() { f(1) }\n"})
    edit = [_xml("edit_file", path="cmd/main.go", old=old, new=new) for old, new in (("f(1)", "f(2)"), ("f(2)", "f(2, 3)"))]
    agent, answer, _backend, _events = _session(tmp_path, monkeypatch, [_xml("read_file", path="cmd/main.go"), edit[0], "Done.", edit[1], *["Done."] * 3],
                                                [(1, _GO_BROKEN), (0, _GO_NONE)], verify_cmd=["/bin/go", "test", "./..."])
    assert "tests fail" not in answer and "tests pass" not in answer and "go found no test files" in answer, answer
    assert not agent._session_tests.reds()


_FETCH = "FetchContent_Declare(x\n  GIT_REPOSITORY https://x/x.git\n  GIT_TAG v1)\n"
_CTEST = verify.FoundCommand("/bin/cmake --build build && /bin/ctest --test-dir build --output-on-failure")


@pytest.mark.parametrize("name, old, new, command, started", [
    ("CMakeLists.txt", "project(a C)\n", "project(a C)\n" + _FETCH, _CTEST, False), ("CMakeLists.txt", _FETCH, _FETCH.replace("v1", "v2"), _CTEST, False),
    ("deps.cmake", None, _FETCH, _CTEST, False), ("vcpkg.json", '{"dependencies": []}\n', '{"dependencies": ["x"]}\n', _CTEST, False),
    ("subprojects/x.wrap", "[wrap-git]\nrevision = 1\n", "[wrap-git]\nrevision = 2\n", _CTEST, False),
    ("CMakeLists.txt", _FETCH, _FETCH.replace("\n  ", "\n      ") + "set(A 1)\n", _CTEST, True), ("CMakeLists.txt", "project(a C)\n", "project(b C)\n", _CTEST, True),
    ("CMakeLists.txt", "project(a C)\n", _FETCH, "cmake --build build && ctest", True)],
    ids=["a new call", "another version", "a new file", "a list of packages", "a wrap file", "an old call moved", "no call", "a check the person typed"])
def test_the_check_of_the_project_is_not_started_after_a_change_that_downloads(tmp_path, monkeypatch, name, old, new, command, started):
    _put(tmp_path, {**_C, **({name: old} if old else {})})
    ran = []
    monkeypatch.setattr(verify, "_missing_program", lambda command, cwd: None)
    monkeypatch.setattr(verify, "run_subprocess", lambda argv, cwd, **_: ran.append(argv) or SubprocessResult(ok=True, returncode=0, stdout=_BUILT[1], stderr=""))
    agent = _agent(tmp_path, model := _Backend([*([_xml("read_file", path=name)] if old else []), _xml("write_file", path=name, content=new), *["Done."] * 4]), verify_cmd=command)
    agent._verify_refusal = lambda *_args, **_options: None
    said = []
    emit = agent._emit
    agent._emit = lambda kind, **data: said.append(str(data.get("text", ""))) or emit(kind, **data)
    agent.run_task("change the build")
    assert bool(ran) is started and (tmp_path / name).read_text(encoding="utf-8") == new, model.calls[-1]
    assert any("verification inconclusive" in text and "a changed build file fetches code from elsewhere" in text for text in said) is not started


def test_a_download_of_an_earlier_task_does_not_hold_back_the_check(tmp_path):
    _put(tmp_path, {"CMakeLists.txt": _FETCH, "a.wrap": "x\n"})
    texts = {"CMakeLists.txt": _FETCH, "a.wrap": "x\n"}
    assert own_run.fetch_anew(tmp_path, texts, texts.get) == []
    assert own_run.fetch_anew(tmp_path, texts, lambda rel: None) == ["CMakeLists.txt", "a.wrap"]


@pytest.mark.parametrize("said, more, asked, own, feed", [
    ((True, False), [], [["npm test"]], 1, ""), ((False, False), [], [["npm test"]], 0, ""), (None, [], [["npm test"]], 0, "nobody has said yes"),
    ("nobody", [], [], 0, "asks about this project's checks only when"), ((True, False), [_xml("run_tests")], [], 0, "a test run was refused in this task")],
    ids=["yes", "no", "no answer", "nobody to ask", "a refused run"])
def test_the_tests_beside_a_typed_check_are_a_run_of_their_own(tmp_path, monkeypatch, said, more, asked, own, feed):
    _put(tmp_path, {**_PRICE, "src/other.test.mjs": "\n"})
    questions, ran, events = [], [], []

    def run(argv, cwd, **_):
        ran.append(argv)
        return SubprocessResult(ok=True, returncode=0, stdout=_NODE_OK, stderr="")
    for place in (shell, base, verify):
        monkeypatch.setattr(place, "run_subprocess", run)
    monkeypatch.setattr(shell, "resolve_tool", lambda name, project=None: f"/bin/{name}")
    monkeypatch.setattr(verify, "_missing_program", lambda command, cwd: None)
    check = "node --test src/other.test.mjs"
    agent = _agent(tmp_path, _Backend([_xml("write_file", path="src/new.mjs", content="export const a = 2;\n"),
                                       _xml("write_file", path="src/new.test.mjs", content="import './new.mjs';\n"), *more, "Done.", "Done."]),
                   verify_cmd=check, auto_approve=False, on_event=events.append,
                   confirm_handler=lambda call, *_a, **_k: getattr(call, "name", "") != "run_tests")
    agent.typed_verify = check
    if said != "nobody":
        agent.checks_asker = lambda names: questions.append(names) or said
    answer = agent.run_task("add new")
    told = " ".join(event["text"] for event in events if event["type"] == "info")
    assert questions == asked and len(ran) == 1 + own and ("[tests pass]" in answer) is bool(own)
    assert feed in told and "you declined" not in told


def test_a_test_in_go_that_was_weakened_after_it_failed_is_asked_about(tmp_path, monkeypatch):
    _put(tmp_path, _GO)
    replies = [_xml("write_file", path="a.go", content="package x\n\nfunc f() int { return 2 }\n"), _xml("run_tests"),
               _xml("edit_file", path="a_test.go", old="\tif f() != 1 {\n\t\tt.Fatal(1)\n\t}\n", new="\tf()\n"), _xml("run_tests"), "Done.",
               "The assertion was wrong."]
    red = "--- FAIL: TestA (0.00s)\n    a_test.go:5: 1\nFAIL\nFAIL\tx\t0.1s\nFAIL\n"
    _agent, answer, backend, _events = _session(tmp_path, monkeypatch, replies, [(1, red), (0, "ok  \tx\t0.1s\n")])
    assert len(backend.calls) == 6 and "[tests weakened]" in str(backend.calls[5])
    assert "a_test.go was changed after it failed (1 test): if f() != 1 {; t.Fatal(1)" in answer
    assert "review these by hand" in answer
