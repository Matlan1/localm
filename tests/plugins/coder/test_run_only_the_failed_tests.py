# SPDX-License-Identifier: AGPL-3.0-or-later
"""``run_tests(tests=...)``: only the tests that failed, or one by its name, in every language, and never a green
answer for a name that matches nothing.

``tests/fixtures/coder_tests_by_name.json`` holds what real test tools printed, with their exit code and command."""
from __future__ import annotations

import fnmatch
import contextlib
import json
import os
import time
from pathlib import Path

import shutil
import subprocess
import pytest

from localm.plugins.coder.failure_report import failing_ids
from localm.plugins.coder.languages import testpicks
from localm.plugins.coder.parser import ToolCall
from localm.plugins.coder.session_tests import _without_picks
from localm.plugins.coder.testresults import NONE, RAN, UNSURE, not_shown, not_there, read_failed, read_run
from localm.plugins.coder.testrunners import build_plan, picked
from localm.plugins.coder.tools import shell
from localm.plugins.coder.tools.base import SubprocessResult, ToolResult
from tests.plugins.coder.test_what_a_test_run_proves import _Project

REAL = json.loads((Path(__file__).parents[2] / "fixtures" / "coder_tests_by_name.json").read_text(encoding="utf-8"))


def _put(folder: Path, files: dict) -> Path:
    for name, text in files.items():
        (folder / name).parent.mkdir(parents=True, exist_ok=True)
        (folder / name).write_text(text, encoding="utf-8")
    return folder


@pytest.fixture
def programs(monkeypatch):
    """Every program is there; each run prints the next of ``programs.said`` and ends with its exit code."""
    class Programs:
        def __init__(self):
            self.said, self.ran = [("", 0)], []

        def run(self, argv, cwd, **_):
            self.ran.append((list(argv[1:]) if isinstance(argv, list) else str(argv), Path(cwd).name))
            text, code = self.said[min(len(self.ran), len(self.said)) - 1]
            return SubprocessResult(ok=code == 0, returncode=code, stdout=text, stderr="")
    there = Programs()
    monkeypatch.setattr(shell, "run_subprocess", there.run)
    monkeypatch.setattr(shell, "resolve_tool", lambda name, project=None: f"/bin/{name}")
    return there


# --------------------------------------------------------------------------- #
#  The names a tool prints become its own arguments                            #
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("case, form, expected", [
    ("pytest_fail", "pytest", ["sub/test_b.py::test_bad", "test_a.py::test_param[with blank]"]),
    ("unittest_fail", "unittest", ["-k", "[t*]ests.sub.test_a.Bad.test_bad", "-k", "[t*]ests.test_a.Bad.test_sub"]),
    ("cargo_fail_no_fail_fast", "cargo", ["--no-fail-fast", "--", "src/lib.rs", "tests::inner::nested"]),
    ("go_fail", "go", ["-v", "-run", r"^TestTable$/^br\[ack\]et_\(p\)$", r"^TestTable$/^outer$/^inner$"]),
    ("maven_fail", "maven", ["p.ATest$Inner#deep", "p.ATest#shown", "p.ATest$*#shown"]),
    ("maven_sf2_kotlin_all", "maven", ["#a name with blanks", "#deep one"]),
    ("gradle_fail", "gradle", ["ATest$Inner.deep", "ATest.param", "ATest.bad"]),
    ("gradle_kotlin_fail", "gradle", ["ATest$Inner.deep one"]),
    ("multiplatform_jvm_failing", "gradle", ["ATest.adds"]),
    ("android_app_test_all_failing", "gradle", ["ATest.wrong"]),
    ("dotnet_fail", "dotnet", ["FullyQualifiedName=N.ATests.Param", r"DisplayName=a shown name, with \(brackets\)"]),
    ("dotnet_fail_nunit", "dotnet", ["Name=Param"]),
    ("dotnet_fsharp_fail", "dotnet", ["DisplayName=N.Tests.a name with blanks"]),
    ("ctest_fail", "ctest", [r"a\|b\^c\$d", "with blanks"]),
    ("meson_fail", "meson", ["x:br[[]ack[]]et (p)", "other:bad"]),
    ("jest_fail", "jest", ["group inner deep", r"group br\[ack\]et \(p\)"]),
    ("vitest_fail", "vitest", ["a.test.mjs", "sub/b.test.mjs", "group(?: >)? inner(?: >)? deep"]),
    ("mocha_fail", "mocha", ["group inner deep", "group with blanks"]),
    ("node_fail_spec", "node", ["--test-name-pattern=^(", "with blanks"]),
    ("deno_test_twofail", "deno", ["--filter", "/^(bad|worse)$/"]),
    ("bun_test_twofail", "bun", ["-t", "^(bad|worse)$"]),
])
def test_the_names_of_a_real_red_run_become_the_tools_arguments(case, form, expected):
    args = getattr(testpicks, form)(sorted(failing_ids(REAL[case]["output"])))
    said = " ".join(args)
    for word in expected:
        assert word in said, (word, args)


def test_mocha_names_a_test_with_its_groups():
    names = failing_ids(REAL["mocha_fail"]["output"])
    assert {"group bad", "group inner deep", "group a > b"} <= set(names) and "group" not in names


def test_a_hook_that_failed_runs_its_group():
    assert testpicks.mocha(['group "before all" hook for "a"']) == ["-g", "^(group.*)$"]


@pytest.mark.parametrize("form, name", [("go", "TestA/50%_done"), ("jest", 'a "quoted" test'), ("gradle", 'ATest.say "x" 5%')])
def test_no_argument_holds_what_cmd_cannot_be_given(form, name):
    assert not any('"' in word or "%" in word for word in getattr(testpicks, form)([name]))


# --------------------------------------------------------------------------- #
#  A name that matches nothing, and a run in which nothing ran                 #
# --------------------------------------------------------------------------- #

def _read(case: str, cwd: Path) -> str:
    real = REAL[case]
    argv = real["argv"]
    if argv[0].endswith("node"):        # run_tests starts node's runner through the test script
        argv = ["npm", "test", "--", *argv[2:]]
    return (read_failed if real["exit"] else read_run)(argv, real["output"], cwd)[0]


@pytest.mark.parametrize("case", [
    "pytest_no_match", "pytest_one_good_one_missing", "meson_no_match", "meson_one_match_one_missing",
    "maven_sf2_allowed_typo", "maven_sf3_allowed_typo", "gradle_no_match", "cargo_path_pass_missing",
    "go_two_subtests_none", "xunit3_filter_vstest_no_match", "node_no_match", "bun_pick_none", "deno_regex_none",
    "ctest_no_match", "jest_no_match", "vitest_no_match", "android_unit_debug_no_match_good",
    "multiplatform_jvm_no_match_good"])
def test_a_real_run_in_which_the_name_matched_nothing_is_not_read_as_passed(tmp_path, case):
    assert _read(case, tmp_path) == NONE


@pytest.mark.parametrize("case", ["mocha_no_match", "gradle_all_skipped", "gradleonly_lenient_root_nowhere"])
def test_a_green_run_without_a_sign_of_a_test_is_not_read_as_passed(tmp_path, case):
    assert _read(case, tmp_path) != RAN


@pytest.mark.parametrize("case", [
    "cargo_path_pass", "go_two_subtests_one_missing", "maven_sf3_both_top", "node_order_file_before",
    "deno_regex_two", "bun_pick_two", "xunit3_filter_vstest_two"])
def test_a_real_run_by_name_that_ran_tests_is_read_as_passed(tmp_path, case):
    assert _read(case, tmp_path) == RAN


_SUITE = '<?xml version="1.0" encoding="UTF-8"?>\n<testsuite name="p.ATest" tests="2" skipped="{}" failures="0">\n</testsuite>\n'
_TASK = "> Task :testClasses\n> Task :test\n\nBUILD SUCCESSFUL in 6s\n"


def _reports(folder: Path, skipped: int = None, age: float = 0, build: str = "build/test-results/test") -> Path:
    """The report folder of a Gradle test task, with a report when *skipped* is given, written *age* seconds before the run."""
    _put(folder, {f"{build}/binary/output-events.bin": ""})
    if skipped is not None:
        _put(folder, {f"{build}/TEST-p.ATest.xml": _SUITE.format(skipped)})
        then = time.time() - age
        os.utime(folder / build / "TEST-p.ATest.xml", (then, then))
    return folder


@pytest.mark.parametrize("skipped, age, named, state", [
    (0, 0, False, RAN), (1, 0, False, RAN), (2, 0, False, NONE),
    (None, 0, True, NONE),      # nothing matched: Gradle writes no report
    (None, 0, False, UNSURE),
    (0, 600, True, NONE),       # the report of an earlier run is not read
])
def test_gradle_is_judged_by_the_reports_of_its_test_task(tmp_path, skipped, age, named, state):
    _reports(tmp_path, skipped, age)
    command = ["gradle", "test", *(["--tests", "ATest"] if named else [])]
    assert read_run(command, _TASK, tmp_path)[0] == state


def test_gradle_reports_in_a_build_folder_with_another_name_are_read(tmp_path):
    assert read_run(["gradle", "test"], _TASK, _reports(tmp_path, 2, build="out/test-results/test"))[0] == NONE


def test_gradle_without_any_report_folder_is_unclear_not_passed(tmp_path):
    assert read_run(["gradle", "test"], _TASK, tmp_path)[0] == UNSURE


def test_gradle_in_which_the_asked_test_passed_and_another_module_has_none_passed(tmp_path):
    _put(tmp_path, {"settings.gradle": "include 'one', 'two'\n"})
    _reports(tmp_path / "one", 0)
    real = REAL["gradle_modules_name_in_one"]
    assert read_failed(real["argv"], real["output"], tmp_path)[0] == RAN


def test_gradle_in_which_a_test_failed_beside_a_module_without_it_failed(tmp_path):
    real = REAL["gradle_modules_name_in_one"]
    text = real["output"] + "Execution failed for task ':one:test'.\n> There were failing tests.\n"
    assert read_failed(real["argv"], text, tmp_path) == ("", "")


# --------------------------------------------------------------------------- #
#  run_tests(tests=...)                                                        #
# --------------------------------------------------------------------------- #

_PACKAGE = {"package.json": '{{"scripts": {{"test": "{}"}}}}'}
_CARGO_OK = "running 1 test\ntest tests::adds ... ok\ntest result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 3 filtered out\n"


def _js(runner: str) -> dict:
    return {"package.json": _PACKAGE["package.json"].format(runner), "a.test.js": "x"}


@pytest.mark.parametrize("files, name, started", [
    ({"Cargo.toml": "[package]\n"}, "tests::adds", ["test", "--color=never", "--no-fail-fast", "--", "--exact", "tests::adds"]),
    ({"go.mod": "module x\n"}, "TestA/b c", ["test", "./...", "-v", "-run", "^TestA$/^b c$"]),
    (_js("jest"), "group \u203a bad", ["test", "--", "--passWithNoTests", "-t", "^(group bad)$"]),
    (_js("vitest run"), "a.test.js > bad", ["test", "--", "--passWithNoTests", "a.test.js", "-t", "^(bad)$"]),
    (_js("mocha"), "group bad", ["test", "--", "-g", "^(group bad)$"]),
    (_js("node --test"), "a > b", ["test", "--", "--test-name-pattern=^(a > b)$"]),
    ({"deno.json": "{}"}, "bad", ["test", "--filter", "/^(bad)$/"]),
    ({"pom.xml": "<project/>"}, "p.ATest.deep",
     ["-B", "-ntp", "test", "-fae", "-Dsurefire.failIfNoSpecifiedTests=false", "-DfailIfNoTests=false", "-Dtest=p.ATest#deep,p.ATest$*#deep"]),
    ({"build.gradle": "", "src/A.java": ""}, "ATest > bad()", ["--console=plain", "test", "--continue", "--tests", "ATest.bad"]),
    ({"T.csproj": ""}, "N.ATests.Bad", ["test", "--filter", "FullyQualifiedName=N.ATests.Bad"]),
])
def test_one_name_is_run_with_the_tool_of_the_project(tmp_path, programs, files, name, started):
    shell.tool_run_tests(_put(tmp_path, files), tests=name)
    assert programs.ran[0][0] == started


def test_a_name_that_holds_blanks_stays_one_argument(tmp_path, programs):
    shell.tool_run_tests(_put(tmp_path, _js("mocha")), tests="group with  blanks")
    assert programs.ran[0][0][-1] == "^(group with  blanks)$"


_FILES = {"app/[id]/a.test.ts": "", "tests/test_add.py": "", "tests/test_mean.py": "", "a.test.js": "", "back/test_b.py": ""}


@pytest.mark.parametrize("tests, names", [
    ("tests/test_add.py tests/test_mean.py", ["tests/test_add.py", "tests/test_mean.py"]),
    ("tests/test_add.py, tests/test_mean.py", ["tests/test_add.py", "tests/test_mean.py"]),
    ("tests/test_add.py,a.test.js\ntest_x", ["tests/test_add.py", "a.test.js", "test_x"]),
    ("tests/test_add.py::test_add tests/test_mean.py::T::test_m[1-2]", ["tests/test_add.py::test_add", "tests/test_mean.py::T::test_m[1-2]"]),
    ("test_b.py tests/test_add.py", ["test_b.py", "tests/test_add.py"]),
    ("app/[id]/a.test.ts a.test.js", ["app/[id]/a.test.ts", "a.test.js"]),
    ("tests::adds parse::tests::reads", ["tests::adds", "parse::tests::reads"]),
    ("TestAdd TestMean/of_nothing", ["TestAdd", "TestMean/of_nothing"]),
    ("tests.test_a.T.test_x shop.CartTest.adds", ["tests.test_a.T.test_x", "shop.CartTest.adds"]),
])
def test_names_on_one_line_that_can_be_nothing_else_are_taken_apart(tmp_path, tests, names):
    assert shell._test_names(tests, (_put(tmp_path, _FILES), tmp_path / "back")) == names


@pytest.mark.parametrize("name", [
    "adds two numbers", "tests/test_add.py::test_x[a b]", "tests/test_add.py::test_x[a tests/test_mean.py]",
    "tests/test_add.py::test_x[a tests/test_mean.py::b]", "tests/test_add.py adds",
    "tests/test_add.py tests/test_gone.py", "a.test.js > adds", "group \u203a TestAdd", "Test Example", "Math.max Math.min", "1.2.3 2.0.0",
    "test_x (tests.test_a.T.test_x)", "src/lib.rs - adds (line 3)", "N.T.Adds(a: 1, b: 2)", "tests",
])
def test_every_other_line_stays_one_name(tmp_path, name):
    assert shell._test_names(name, (_put(tmp_path, _FILES),)) == [name]


def test_no_network_path_is_looked_up_for_a_name(tmp_path, programs):
    looked = []

    class Folder:
        def __truediv__(self, word):
            looked.append(word)
            return tmp_path / "none"
    assert shell._test_names(r"//host/share/a.py \\host\share\b.py", (Folder(),)) == [r"//host/share/a.py \\host\share\b.py"] and not looked
    result = shell.tool_run_tests(_put(tmp_path, _FILES), path="//host/share", tests="a.py b.py")
    assert not result.ok and not programs.ran and "outside the project" in result.output


@pytest.fixture
def calc(tmp_path, monkeypatch):
    """A project with real pytest in which one test of each of two files has failed, and what runs its tests again."""
    if (python := shell.find_project_python(tmp_path)).python is None:
        pytest.skip(python.reason)
    real = shell.run_subprocess
    red = "from calc import add\n\ndef test_{}():\n    assert add(1, 2) == 3\n"
    project = _Project(tmp_path, monkeypatch, "calc.py", **{"pytest.ini": "[pytest]\npythonpath = .\n", "test_one.py": red.format("one"),
                                                          "test_two.py": red.format("two"), "test_not_asked.py": "def test_not_asked():\n    pass\n"})
    project.agent.auto_approve = True
    monkeypatch.setattr(shell, "run_subprocess", real)

    def run(**args):
        return project.agent._execute_tool(ToolCall("run_tests", args, "", 0, 0), interactive=False)
    (tmp_path / "calc.py").write_text("def add(a, b):\n    return a - b\n")
    assert "2 failed, 1 passed" in run().output and project.tests.open_reds()
    (tmp_path / "calc.py").write_text("def add(a, b):\n    return a  +  b\n")
    return project, run


def test_two_test_files_on_one_line_run_and_close_what_failed_in_them(calc):
    project, run = calc
    result = run(tests="test_one.py test_two.py")
    assert result.ok and result.tests_ran and "not_asked" not in result.output, result.output
    assert {name for ran, _ in result.runs for name in ran["tests"].splitlines()} == {"test_one.py", "test_two.py"}
    assert not project.tests.open_reds()
    assert {file for ran in project.tests.runs.values() for file in ran.files} == {"test_one.py", "test_two.py"}


def test_a_file_given_by_name_closes_only_what_failed_in_it(calc):
    project, run = calc
    assert run(tests="test_one.py").ok
    assert [red.names for red in project.tests.open_reds()] == [{"test_two.py::test_two"}] and not project.proven()


@pytest.mark.parametrize("ways", [[{"tests": "test_one.py test_two.py"}], [{"path": "test_one.py"}, {"path": "test_two.py"}]])
def test_a_failed_test_that_was_taken_out_of_its_file_is_named_as_with_a_path(calc, ways):
    project, run = calc
    (project.folder / "test_one.py").write_text("def test_other():\n    pass\n")
    assert all(run(**way).ok for way in ways)
    assert not project.tests.open_reds() and project.tests.weakened() == {"test_one.py": ["assert add(1, 2) == 3"]}


@pytest.mark.parametrize("args, files", [
    ({"tests": "test_one.py"}, {"test_one.py"}), ({"tests": "test_one.py::test_one"}, set()), ({"tests": "test_gone.py"}, set()),
    ({"tests": "test_one.py", "path": "test_two.py"}, {"test_two.py"}), ({"tests": "a.test.js"}, set()),
])
def test_only_a_whole_python_file_counts_as_a_file_that_ran(tmp_path, monkeypatch, args, files):
    project = _Project(tmp_path, monkeypatch, "calc.py", **{"pytest.ini": "[pytest]\n", "test_one.py": "def test_one(): pass\n",
                                                          "test_two.py": "def test_two(): pass\n", "a.test.js": ""})
    project.tests.record("run_tests", args, {"state": "passed"}, "<runner>pytest</runner>\n1 passed in 0.1s\n")
    [run] = project.tests.runs.values()
    assert run.files == files and run.part == (args["tests"] != "test_one.py" or "path" in args)


def test_the_model_reads_that_each_name_has_its_own_line(tmp_path, programs):
    from localm.plugins.coder.tools.registry import TOOL_REGISTRY
    assert "one name per line" in TOOL_REGISTRY["run_tests"].params["tests"]["description"]
    programs.said = [(_CARGO_OK.replace("test tests::adds ... ok\n", "").replace("1 passed", "0 passed"), 0)]
    assert "one name per line" in shell.tool_run_tests(_put(tmp_path, {"Cargo.toml": ""}), tests="tests::gone").output


def test_a_name_that_passed_is_green(tmp_path, programs):
    programs.said = [(_CARGO_OK, 0)]
    result = shell.tool_run_tests(_put(tmp_path, {"Cargo.toml": ""}), tests="tests::adds")
    assert result.ok and result.tests_ran and [run["tests"] for run, _ in result.runs] == ["tests::adds"]


@pytest.mark.parametrize("files, name, text, code", [
    ({"Cargo.toml": ""}, "tests::nothing", _CARGO_OK.replace("test tests::adds ... ok\n", "").replace("1 passed", "0 passed"), 0),
    ({"go.mod": "module x\n"}, "TestNothing", "testing: warning: no tests to run\nok  \tx\t0.1s [no tests to run]\n", 0),
    ({"pom.xml": "<project/>"}, "ATest.nothing", "[INFO] Tests run: 0, Failures: 0, Errors: 0, Skipped: 0\n[INFO] BUILD SUCCESS\n", 0),
    (_js("mocha"), "nothing", "\n  0 passing (1ms)\n", 0),
    (_js("node --test"), "nothing", "\u2714 a.test.js (31ms)\n\u2139 tests 1\n\u2139 pass 1\n\u2139 fail 0\n", 0),
    ({"pytest.ini": "[pytest]\n", "test_a.py": "def test_a(): pass\n"}, "test_a.py::test_nothing",
     "ERROR: not found: /w/test_a.py::test_nothing\n\nno tests ran in 0.00s\n", 4),
])
def test_a_name_that_matches_nothing_is_never_green(tmp_path, programs, files, name, text, code):
    programs.said = [(text, code)]
    result = shell.tool_run_tests(_put(tmp_path, files), tests=name)
    assert programs.ran and not result.ok and not result.tests_ran
    assert f"No test found with the name: {name}." in result.output


def test_a_name_that_is_gone_beside_others_is_said_and_the_others_run(tmp_path, programs):
    programs.said = [("ERROR: not found: /w/test_a.py::test_gone\n\nno tests ran in 0.00s\n", 4),
                     ("test_a.py::test_a PASSED\n\n==== 1 passed in 0.1s ====\n", 0)]
    result = shell.tool_run_tests(_put(tmp_path, {"pytest.ini": "[pytest]\n", "test_a.py": "def test_a(): pass\n"}),
                                  runner="pytest", tests="test_a.py::test_a\ntest_a.py::test_gone")
    assert programs.ran[1][0][-1] == "test_a.py::test_a" and "test_a.py::test_gone" not in programs.ran[1][0]
    assert not result.ok and "No test found with the name: test_a.py::test_gone." in result.output


def test_a_name_that_the_green_output_does_not_show_is_said(tmp_path, programs):
    programs.said = [(_CARGO_OK, 0)]
    result = shell.tool_run_tests(_put(tmp_path, {"Cargo.toml": ""}), tests="tests::adds\ntests::gone")
    assert not result.ok and "No test found with the name: tests::gone." in result.output
    assert result.runs[0][0]["tests"] == "tests::adds"


@pytest.mark.parametrize("files, args, said", [
    ({"Makefile": "test:\n\t./t\n"}, {"tests": "x"}, "cannot be told to run x alone"),
    (_js("ava"), {"tests": "x"}, "ava cannot be told to run x alone"),
    ({"Cargo.toml": ""}, {"tests": "--lib"}, "Give options with extra_args"),
    ({"Cargo.toml": ""}, {"tests": "../out/test_a.py::test_x"}, "outside the project"),
])
def test_what_cannot_be_run_by_name_starts_nothing(tmp_path, programs, files, args, said):
    result = shell.tool_run_tests(_put(tmp_path, files), **args)
    assert not programs.ran and not result.ok and said in result.output


def test_the_path_of_a_test_file_runs_its_classes_with_maven(tmp_path, programs):
    _put(tmp_path, {"pom.xml": "<project/>", "src/test/java/ATest.java": "class ATest {}\n"})
    shell.tool_run_tests(tmp_path, path="src/test/java/ATest.java")
    assert programs.ran[0][0][-1] == "-Dtest=ATest" and "test" in programs.ran[0][0]


@pytest.mark.parametrize("files, tasks", [
    ({"build.gradle.kts": 'kotlin("multiplatform")\nkotlin { jvm() }\n', "src/A.kt": ""}, [":jvmTest"]),
    ({"build.gradle.kts": 'kotlin("multiplatform")\nkotlin { jvm("desktop") { } }\n', "src/A.kt": ""}, [":desktopTest"]),
    ({"settings.gradle": "include 'app'\n", "build.gradle": "plugins { id 'com.android.application' apply false }\n",
      "app/build.gradle": "plugins { id 'com.android.application' }\n", "app/src/A.kt": ""}, [":app:testDebugUnitTest"]),
    ({"build.gradle": "", "src/A.java": ""}, ["test"]),
])
def test_gradle_takes_the_task_that_knows_the_tests_option(tmp_path, programs, files, tasks):
    _put(tmp_path, files)
    plan = build_plan("gradle", tmp_path, picks=["--tests", "ATest"])
    assert list(plan.steps[-1][1][1:]) == ["--console=plain", *(word for task in tasks for word in (task, "--tests", "ATest"))]


def test_kotlin_multiplatform_without_a_jvm_target_runs_all_tests(tmp_path, programs):
    _put(tmp_path, {"build.gradle.kts": 'kotlin("multiplatform")\nkotlin { linuxX64() }\n', "src/A.kt": ""})
    assert list(build_plan("gradle", tmp_path).steps[-1][1][1:]) == ["allTests", "--console=plain"]
    assert picked("gradle", tmp_path, ["src/A.kt"]) == [(["src/A.kt"], ".", "")]


# --------------------------------------------------------------------------- #
#  tests="failed"                                                              #
# --------------------------------------------------------------------------- #

def _cargo(*tests: str) -> str:
    ends = [t.rsplit(" ", 1)[1] for t in tests]
    red = ends.count("FAILED")
    return (f"running {len(tests)} tests\n" + "".join(f"test {' ... '.join(t.rsplit(' ', 1))}\n" for t in tests)
            + f"test result: {'FAILED' if red else 'ok'}. {ends.count('ok')} passed; {red} failed; 0 ignored; "
              "0 measured; 0 filtered out\n")


@pytest.fixture
def rust(tmp_path, monkeypatch):
    return _Project(tmp_path, monkeypatch, "a.rs", **{"Cargo.toml": ""})


def _again(project, *said, **args):
    """``run_tests(tests="failed")`` as the agent runs it; each program run prints the next of *said*."""
    ran = []

    def run(argv, cwd, **_):
        ran.append(list(argv[1:]))
        text, code = said[len(ran) - 1]
        return SubprocessResult(ok=code == 0, returncode=code, stdout=text, stderr="")
    project.monkeypatch.setattr(shell, "run_subprocess", run)
    call = ToolCall("run_tests", {"tests": "failed", **args}, "", 0, 0)
    return project.agent._execute_tool(call, interactive=False), ran


def test_failed_runs_only_the_failed_tests_and_the_whole_run_is_still_owed(rust):
    rust.agent.auto_approve = True
    rust.run(_cargo("tests::adds FAILED", "tests::subs ok"), code=101, command="cargo test")
    result, ran = _again(rust, (_cargo("tests::adds ok"), 0))
    assert result.ok and ran == [["test", "--color=never", "--no-fail-fast", "--", "--exact", "tests::adds"]]
    assert not rust.tests.open_reds() and not rust.proven()
    rust.run(_cargo("tests::adds ok", "tests::subs ok"), command="cargo test")
    assert rust.proven()


def test_a_test_that_fails_again_stays_open(rust):
    rust.agent.auto_approve = True
    rust.run(_cargo("tests::adds FAILED", "tests::subs FAILED"), code=101, command="cargo test")
    result, ran = _again(rust, (_cargo("tests::adds ok", "tests::subs FAILED"), 101))
    assert not result.ok and ran[0][-2:] == ["tests::adds", "tests::subs"]
    result, ran = _again(rust, (_cargo("tests::subs ok"), 0))
    assert ran[0][-1] == "tests::subs" and "tests::adds" not in ran[0]


def test_failed_tests_of_two_tools_get_a_run_each(tmp_path, monkeypatch):
    project = _Project(tmp_path, monkeypatch, "a.rs", **{"Cargo.toml": "", "go.mod": "module x\n", "a_test.go": "x"})
    project.agent.auto_approve = True
    project.run(_cargo("tests::adds FAILED"), code=101, command="cargo test")
    project.run("--- FAIL: TestA (0.00s)\nFAIL\nFAIL\tx\t0.1s\n", code=1, command="go test ./...")
    result, ran = _again(project, (_cargo("tests::adds ok"), 0), ("--- PASS: TestA (0.00s)\nok  \tx\t0.1s\n", 0))
    assert result.ok and [argv[-1] for argv in ran] == ["tests::adds", "^TestA$"]
    assert not project.tests.open_reds()


def test_a_failed_command_whose_tests_cannot_be_picked_is_named_not_run(tmp_path, monkeypatch):
    project = _Project(tmp_path, monkeypatch, "a.c", Makefile="test:\n\t./t\n")
    project.agent.auto_approve = True
    project.run("./t\nmake: *** [Makefile:2: test] Error 1\n", code=2, command="make test")
    result, ran = _again(project)
    assert not ran and not result.ok and "`make test`" in result.output


def test_failed_with_nothing_open_starts_nothing_and_says_so(rust):
    rust.agent.auto_approve = True
    result, ran = _again(rust)
    assert not ran and result.ok and "still open" in result.output and not rust.proven()


# --------------------------------------------------------------------------- #
#  Several names, and a tool whose output does not show which of them ran      #
# --------------------------------------------------------------------------- #

_MVN_RED = ("[ERROR] p.ATest.old -- Time elapsed: 0.01 s <<< FAILURE!\n[ERROR] p.ATest.param -- Time elapsed: 0.01 s <<< FAILURE!\n"
            "[ERROR] Tests run: 4, Failures: 2, Errors: 0, Skipped: 0\n")
_MVN_NONE = "[INFO] Tests run: 0, Failures: 0, Errors: 0, Skipped: 0\n[INFO] BUILD SUCCESS\n"
_MVN_THREE = "[INFO] Tests run: 3, Failures: 0, Errors: 0, Skipped: 0\n[INFO] BUILD SUCCESS\n"


def test_a_failed_test_that_is_gone_is_not_passed_by_the_cases_of_another(tmp_path, monkeypatch):
    project = _Project(tmp_path, monkeypatch, "A.java", **{"pom.xml": "<project/>"})
    project.agent.auto_approve = True
    project.run(_MVN_RED, code=1, command="mvn test")
    result, ran = _again(project, (_MVN_THREE, 0), (_MVN_NONE, 0), (_MVN_THREE, 0))
    assert [argv[-1].split("=")[1].split(",")[0] for argv in ran[1:]] == ["p.ATest#old", "p.ATest#param"]
    assert not result.ok and "No test found with the name: p.ATest.old." in result.output
    assert [run.names - run.again for run in project.tests.open_reds()] == [{"p.ATest.old"}]


@pytest.mark.parametrize("files, green, none", [
    ({"build.gradle": "", "src/A.java": ""}, "> Task :test\n\nBUILD SUCCESSFUL in 1s\n",
     ("> Task :test FAILED\n\nExecution failed for task ':test'.\n> No tests found for given includes: [ATest.typo](--tests filter)\n", 1)),
    ({"pom.xml": "<project/>"}, _MVN_THREE, (_MVN_NONE, 0)),
])
def test_a_typo_beside_a_name_that_ran_is_said(tmp_path, programs, files, green, none):
    _put(tmp_path, {**files, "build/test-results/test/binary/o": "", "build/test-results/test/TEST-a.xml": _SUITE.format(0)})
    programs.said = [(green, 0), (green, 0), none]
    result = shell.tool_run_tests(tmp_path, tests="ATest.real\nATest.typo")
    assert len(programs.ran) == 3 and not result.ok and not result.tests_ran and "ATest.typo" in result.output


def test_two_subtests_of_one_unittest_method_that_pass_are_green(tmp_path, programs):
    programs.said = [("Ran 1 test in 0.000s\n\nOK\n", 0)]
    files = {"test_a.py": "import unittest\n"}
    result = shell.tool_run_tests(_put(tmp_path, files), runner="unittest",
                                  tests="test_sub (test_a.Bad.test_sub) (value=1)\ntest_sub (test_a.Bad.test_sub) (value=2)")
    assert result.ok and len(programs.ran) == 3


def test_node_is_not_given_a_name_behind_a_script_that_ignores_it(tmp_path, programs):
    result = shell.tool_run_tests(_put(tmp_path, _js("node test.js")), tests="a")
    assert not programs.ran and not result.ok


@pytest.mark.parametrize("build", [
    'dependencies { implementation("com.russhwolf:multiplatform-settings:1.0") }\n',
    "// kotlin multiplatform is not used here\n",
])
def test_the_word_multiplatform_alone_is_no_multiplatform_build(tmp_path, programs, build):
    _put(tmp_path, {"build.gradle.kts": build, "src/A.kt": ""})
    assert list(build_plan("gradle", tmp_path).steps[-1][1][1:]) == ["test", "--console=plain"]


@pytest.mark.parametrize("build, folder", [("build/app/test-results/test", "."), ("app/build/test-results/test", "app")])
def test_gradle_reports_are_found_in_a_build_folder_elsewhere(tmp_path, build, folder):
    _reports(tmp_path, 0, build=build)
    assert read_run(["gradle", "test"], "> Task :app:test\n", tmp_path / folder)[0] == RAN


def test_a_test_file_as_path_only_says_the_language_of_the_names(tmp_path, programs):
    _put(tmp_path, {"Cargo.toml": "", "src/lib.rs": "#[test]\nfn a() {}\n", "package.json": '{"scripts": {"test": "jest"}}'})
    shell.tool_run_tests(tmp_path, path="src/lib.rs", tests="tests::a")
    assert programs.ran[0][0] == ["test", "--color=never", "--no-fail-fast", "--", "--exact", "tests::a"]


@pytest.mark.parametrize("extra", ["--features strict", "--features strict other_test"])
def test_the_rerun_keeps_the_options_of_the_failed_run_unless_they_pick_tests(rust, extra):
    rust.agent.auto_approve = True
    rust.run(_cargo("tests::adds FAILED"), code=101, runner="cargo", extra_args=extra)
    _result, ran = _again(rust, (_cargo("tests::adds ok"), 0))
    assert ran[0][2:4] == ["--features", "strict"] and "other_test" not in ran[0]


def test_the_rerun_uses_the_tool_that_ran_not_the_first_of_the_project(tmp_path, monkeypatch):
    project = _Project(tmp_path, monkeypatch, "a.test.js", **{"Cargo.toml": "", "package.json": '{"scripts": {"test": "jest"}}'})
    project.agent.auto_approve = True
    project.run("  \u25cf calc \u203a adds\n\nTests:       1 failed, 1 total\n", code=1, command="npm test")
    _result, ran = _again(project, ("Tests:       1 passed, 1 total\n", 0))
    assert ran[0][0] == "test" and "^(calc adds)$" in ran[0]


def test_an_id_outside_the_project_starts_nothing(tmp_path, programs):
    _put(tmp_path, {"other/test_x.py": "", "project/pytest.ini": "[pytest]\n"})
    result = shell.tool_run_tests(tmp_path / "project", tests=f"{(tmp_path / 'other' / 'test_x.py').as_posix()}::test_a")
    assert not programs.ran and not result.ok and "outside the project" in result.output


def test_a_meson_name_is_never_an_option():
    assert testpicks.meson(["a - --wrapper=calc", "p:s - one"]) == ["one"]


def test_a_command_left_to_repeat_is_not_a_green_answer(tmp_path, monkeypatch):
    project = _Project(tmp_path, monkeypatch, "a.rs", **{"Cargo.toml": "", "Makefile": "test:\n\t./t\n"})
    project.agent.auto_approve = True
    project.run(_cargo("tests::adds FAILED"), code=101, command="cargo test")
    project.run("make: *** [Makefile:2: test] Error 1\n", code=2, command="make test")
    result, _ran = _again(project, (_cargo("tests::adds ok"), 0))
    assert not result.ok and not result.tests_ran and "passed" not in result.summary


@pytest.mark.parametrize("program, extra, kept", [
    (None, "-k add -W error", "-W error"), ("go", "-tags=integration -run TestA", "-tags=integration"),
    ("maven", "-Pintegration -Dtest=ATest", "-Pintegration"), ("cargo", "--features strict parse", "--features strict"),
    (None, '-k "add or sub" -v', "-v"), (None, "-m 'not slow' --rootdir \"a b\"", "--rootdir 'a b'"),
    ("cargo", '--features "a b" parse', "--features 'a b'"),
])
def test_only_what_picks_tests_leaves_the_options(program, extra, kept):
    assert _without_picks(program, extra) == kept


def test_a_name_inside_another_name_that_ran_is_not_shown(tmp_path, programs):
    programs.said = [("--- PASS: TestParseURL (0.00s)\nok  \tx\t0.1s\n", 0)]
    result = shell.tool_run_tests(_put(tmp_path, {"go.mod": "module x\n"}), tests="TestParse\nTestParseURL")
    assert not result.ok and "No test found with the name: TestParse." in result.output
    assert result.runs[0][0]["tests"] == "TestParseURL"


def test_a_name_is_shown_with_its_values_its_file_or_its_group():
    output = "test_a.py::test_p[1] PASSED\ntest_a.py::test_q PASSED\n"
    assert not_shown(output, ["test_a.py::test_p", "test_p", "test_a.py", "test_q"]) == []
    mocha = "> mocha\n\n  group\n    inner\n      \u2714 bad (1ms)\nprinted\n    \u2714 good\n\n  2 passing (3ms)\n"
    assert not_shown(mocha, ["group inner bad", "group good", "bad", "a.test.js"]) == []
    assert not_shown(mocha, ["inner bad", "group bad", "other good", "ba"]) == ["inner bad", "group bad", "other good", "ba"]
    assert not_shown("--- PASS: TestA/with_blanks (0.00s)\n", ["TestA/with blanks"]) == []


def test_cargo_gets_one_double_dash_beside_options_of_the_test_program(tmp_path, programs):
    shell.tool_run_tests(_put(tmp_path, {"Cargo.toml": ""}), tests="tests::a", extra_args="-- --nocapture")
    assert programs.ran[0][0] == ["test", "--color=never", "--no-fail-fast", "--", "--nocapture", "--exact", "tests::a"]


def test_another_modules_old_report_does_not_count(tmp_path):
    _put(tmp_path, {"settings.gradle": "include 'app', 'lib'\n"})
    _reports(tmp_path, 2, build="build/app/test-results/test")
    _reports(tmp_path, 0, build="build/lib/test-results/test")
    then = time.time() - 3600
    for name in ("binary/output-events.bin", "TEST-p.ATest.xml"):
        os.utime(tmp_path / "build/lib/test-results/test" / name, (then, then))
    assert read_run(["gradle", "test"], "> Task :app:test\n", tmp_path)[0] == NONE


def test_a_gradle_test_with_a_display_name_is_not_passed_by_the_rest_of_its_class(tmp_path, programs):
    programs.said = [(_TASK, 0)]
    files = {"build.gradle": "", "src/A.java": "", "build/test-results/test/binary/o": "", "build/test-results/test/TEST-a.xml": _SUITE.format(0)}
    result = shell.tool_run_tests(_put(tmp_path, files), tests="ATest > adds two numbers")
    assert not result.ok and not result.tests_ran and "display name" in result.output


def test_an_unclear_run_is_not_hidden_by_a_green_one():
    unclear = ToolResult(ok=True, output="u", summary="tests finished, result unclear")
    green = ToolResult(ok=True, output="g", summary="tests passed", tests_ran=True)
    assert shell._joined([unclear, green], [], left=False).summary == "tests finished, result unclear"


def test_jests_entry_for_a_file_that_does_not_load_runs_everything(tmp_path, monkeypatch):
    project = _Project(tmp_path, monkeypatch, "a.test.js", **{"package.json": '{"scripts": {"test": "jest"}}'})
    project.run("  \u25cf Test suite failed to run\n\n  \u25cf calc \u203a adds\n\nTests:       1 failed, 1 total\n", code=1, command="npm test")
    project.tests.look()
    assert [group["names"] for group in project.tests.failed_again()] == [[]]


# --------------------------------------------------------------------------- #
#  A name is compared as a whole                                               #
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("output, gone", [
    ("--- PASS: TestParseURL (0.00s)\n--- PASS: TestT/TestParse (0.00s)\n", "TestParse"),
    ("test_a.py::test_x_long PASSED\n", "test_a.py::test_x"),
    ("test tests::adds_all ... ok\n", "tests::adds"),
    ("test_bad (m.Bad.test_bad) ... ok\n", "m.Bad.test_b"),
    ("  Passed N.ATests.BadlyNamed [1 ms]\n", "Bad"),
    ("1/1 Test #1: parse_url ....   Passed    0.01 sec\n", "parse"),
    ("\u2714 adds all (1ms)\n", "adds"),
], ids=["go", "pytest", "cargo", "unittest", "dotnet", "ctest", "node"])
def test_a_longer_name_that_ran_does_not_show_a_shorter_one(output, gone):
    assert not_shown(output, [gone]) == [gone]


def test_a_test_that_is_said_to_be_missing_is_matched_by_its_whole_name():
    said = "ERROR: not found: /w/test_a.py::test_gone\n"
    assert not_there(said, ["test_a.py::test_gone", "a.py::test_gone"]) == ["test_a.py::test_gone"]
    said = "ERROR: *:bad test name does not match any test\n"
    assert not_there(said, ["p - x:bad", "bad", "my_bad"]) == ["p - x:bad", "bad"]


def test_unittest_is_given_patterns_of_whole_names():
    patterns = testpicks.unittest(["test_b (tests.test_a.Bad.test_b)"])[1::2]

    def picked_by(test: str) -> bool:
        return any(fnmatch.fnmatchcase(test, pattern) for pattern in patterns)
    assert picked_by("tests.test_a.Bad.test_b") and not picked_by("tests.test_a.Bad.test_bad")
    assert not picked_by("tests.sub.tests.test_a.Bad.test_b") and not picked_by("my_tests.test_a.Bad.test_b")
    assert all("*" in pattern for pattern in patterns)


def test_pytest_names_what_ran_when_it_picks_by_a_word():
    assert testpicks.pytest(["test_b"]) == ["-vv", "-k", "test_b"]


def test_dotnet_takes_a_bare_name_whole():
    assert testpicks.dotnet(["Bad"]) == ["--filter", "Name=Bad"]


def test_a_gradle_name_that_needs_a_wildcard_is_not_shown_to_have_run(tmp_path, programs):
    programs.said = [(_TASK, 0)]
    files = {"build.gradle": "", "src/A.java": "", "build/test-results/test/binary/o": "", "build/test-results/test/TEST-a.xml": _SUITE.format(0)}
    result = shell.tool_run_tests(_put(tmp_path, files), tests='ATest.says "x"')
    assert not result.ok and not result.tests_ran


def test_a_run_by_name_is_not_quiet(tmp_path, programs):
    shell.tool_run_tests(_put(tmp_path, {"Cargo.toml": ""}), tests="adds", extra_args="-q")
    assert "-q" not in programs.ran[0][0]


@pytest.mark.parametrize("output, name", [
    ("test_a.py::test_p[plain] PASSED\n", "test_p[plain]"), ("ATest > adds() PASSED\n", "ATest"),
    ("test_b (m.Bad.test_b) ... ok\n", "m.Bad"), ("test_b (m.Bad.test_b) ... ok\n", "m.Bad.test_b"), ("test_b (m.Bad) ... ok\n", "m.Bad.test_b"),
])
def test_a_name_is_shown_by_its_values_or_its_class(output, name):
    assert not_shown(output, [name]) == []


def test_a_gradle_test_with_a_display_name_that_is_printed_has_passed(tmp_path, programs):
    programs.said = [(_TASK + "ATest > adds two numbers PASSED\n", 0)]
    files = {"build.gradle": "", "src/A.java": "", "build/test-results/test/binary/o": "", "build/test-results/test/TEST-a.xml": _SUITE.format(0)}
    result = shell.tool_run_tests(_put(tmp_path, files), tests="ATest > adds two numbers")
    assert result.ok and result.tests_ran, result.output


def test_cargo_gets_one_exact(tmp_path, programs):
    shell.tool_run_tests(_put(tmp_path, {"Cargo.toml": ""}), tests="tests::a", extra_args="-- --exact")
    assert programs.ran[0][0].count("--exact") == 1


def test_the_time_limit_of_meson_picks_no_test():
    assert _without_picks("meson", "-t 3 --suite x") == "-t 3"


_SIX = [f"p.ATest.t{n}" for n in range(6)]


@pytest.mark.parametrize("ran, ok, said", [
    (6, True, "does not show which of them ran"), (9, True, "does not show which of them ran"), (1, False, "Only 1 of the 6 named tests ran.")])
def test_more_than_five_names_are_not_repeated_one_by_one(tmp_path, programs, ran, ok, said):
    programs.said = [(f"[INFO] Tests run: {ran}, Failures: 0, Errors: 0, Skipped: 0\n\n[INFO] BUILD SUCCESS\n", 0)]
    result = shell.tool_run_tests(_put(tmp_path, {"pom.xml": "<project/>"}), tests="\n".join(_SIX))
    assert len(programs.ran) == 1 and result.ok is ok and said in result.output, result.output
    assert result.summary != "tests passed"


@pytest.mark.parametrize("ran", [6, 1])
def test_the_failed_tests_of_a_run_that_does_not_show_them_stay_open(tmp_path, monkeypatch, ran):
    project = _Project(tmp_path, monkeypatch, "A.java", **{"pom.xml": "<project/>"})
    project.agent.auto_approve = True
    project.run("".join(f"[ERROR] {name} -- Time elapsed: 0.01 s <<< FAILURE!\n" for name in _SIX)
                + "[ERROR] Tests run: 6, Failures: 6, Errors: 0, Skipped: 0\n", code=1, command="mvn test")
    before = [run.names - run.again for run in project.tests.open_reds()]
    assert len(before[0]) == 6
    _again(project, (f"[INFO] Tests run: {ran}, Failures: 0, Errors: 0, Skipped: 0\n\n[INFO] BUILD SUCCESS\n", 0))
    assert [run.names - run.again for run in project.tests.open_reds()] == before


def test_six_files_and_names_of_pytest_need_no_further_word(tmp_path, programs):
    programs.said = [("......\n6 passed in 0.01s\n", 0)]
    result = shell.tool_run_tests(_put(tmp_path, {"test_a.py": ""}), runner="pytest", tests="\n".join(f"test_a.py::test_{n}" for n in range(6)))
    assert len(programs.ran) == 1 and result.ok and "does not show" not in result.output


@pytest.mark.parametrize("error", [PermissionError, FileNotFoundError])
def test_a_gradle_report_that_cannot_be_opened_is_unclear(tmp_path, monkeypatch, error):
    _put(tmp_path, {"build.gradle": ""})
    _reports(tmp_path, 0)
    real = Path.open

    def shut(self, *args, **kwargs):
        if self.suffix == ".xml":
            raise error(str(self))
        return real(self, *args, **kwargs)
    assert read_run(["gradle", "test"], _TASK, tmp_path)[0] == RAN
    monkeypatch.setattr(Path, "open", shut)
    assert read_run(["gradle", "test"], _TASK, tmp_path) == (UNSURE, "Gradle shows no report of the tests")


# --------------------------------------------------------------------------- #
#  jest with a configuration outside the project                               #
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("extra, kept", [
    ("--config ../jest.config.js", True), ("-c ../jest.config.js", True), ("--config=../jest.config.js", True),
    ("--config ../jest.config.js -- sum", True), ("--config ../jest.config.js -t sum", True),
    ("", False), ("sum", False), ("--config jest.config.js", False), ("--config ../jest.config.js --filter=./own.js", False),
])
def test_jest_keeps_to_the_project_with_a_configuration_outside_it(tmp_path, programs, extra, kept):
    shell.tool_run_tests(_put(tmp_path / "app", _js("jest")), extra_args=extra)
    assert programs.ran[0][0] == ["test", "--", "--passWithNoTests", *([f"--filter={shell._JEST_FILTER}"] if kept else []), *extra.split()]


def test_a_filter_of_the_project_stays(tmp_path, programs):
    app = _put(tmp_path / "app", _js("jest --filter=./own.js"))
    shell.tool_run_tests(app, extra_args="--config ../jest.config.js")
    _put(app, _js("jest"))
    _put(tmp_path, {"jest.config.js": "module.exports = {filter: './own.js'}", "plain.config.js": "module.exports = {rootDir: '.'}"})
    for file in ("jest.config.js", "plain.config.js"):
        shell.tool_run_tests(app, extra_args=f"--config ../{file}")
    assert [f"--filter={shell._JEST_FILTER}" in ran[0] for ran in programs.ran] == [False, False, True]


def test_the_filter_is_told_the_project(tmp_path, monkeypatch):
    from localm.plugins.coder.tools.base import command_env
    told = []
    monkeypatch.setattr(shell, "resolve_tool", lambda name, project=None: f"/bin/{name}")
    monkeypatch.setattr(shell, "run_subprocess", lambda argv, cwd, env=None, **_: told.append(command_env(env)) or SubprocessResult(
        ok=True, returncode=0, stdout="", stderr=""))
    app = _put(tmp_path / "app", _js("jest"))
    shell.tool_run_tests(app, extra_args="--config ../jest.config.js")
    assert told[0]["JEST_KEPT_TO_FOLDER"] == str(app.resolve())


def test_other_test_tools_get_no_filter(tmp_path, programs):
    shell.tool_run_tests(_put(tmp_path / "app", _js("vitest run")), extra_args="--config ../vitest.config.js")
    assert not [word for word in programs.ran[0][0] if word.startswith("--filter")]


def test_a_filter_that_windows_cannot_pass_on_does_not_stop_the_run(tmp_path, monkeypatch):
    words = ["--config", "../jest.config.js"]
    monkeypatch.setattr(shell, "_JEST_FILTER", "/100%/jest_filter.cjs")
    monkeypatch.setattr(shell.sys, "platform", "win32")
    assert shell._jest_stays(tmp_path, words) == []
    monkeypatch.setattr(shell.sys, "platform", "linux")
    assert shell._jest_stays(tmp_path, words) == ["--filter=/100%/jest_filter.cjs"]


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_the_filter_keeps_the_tests_of_the_folder_jest_runs_in(tmp_path):
    app = _put(tmp_path / "app", {"..x/deep.test.js": "", "a.test.js": ""})
    _put(tmp_path, {"beside.test.js": "", "app2/b.test.js": ""})
    inside, outside = [app / "a.test.js", app / "..x" / "deep.test.js"], [tmp_path / "beside.test.js", tmp_path / "app2" / "b.test.js"]
    with contextlib.suppress(OSError):          # Windows may refuse to make a link
        (tmp_path / "linked").symlink_to(app, target_is_directory=True)
        inside.append(tmp_path / "linked" / "a.test.js")
    ask = "const f = require(process.argv[1]); console.log(JSON.stringify(f(process.argv.slice(2)).filtered))"
    done = subprocess.run([shutil.which("node"), "-e", ask, shell._JEST_FILTER, *map(str, inside + outside)],
                          cwd=tmp_path, env={**os.environ, "JEST_KEPT_TO_FOLDER": str(app)}, capture_output=True, text=True, timeout=60, check=True)
    kept = [str(file) for file in inside]
    assert json.loads(done.stdout) == [*kept, *({"test": path} for path in kept)]
