"""What the output of bats and Pester says about a test run. The outputs are shortened from runs of the real programs."""
import re
from pathlib import Path
from types import SimpleNamespace

import pytest

from localm.plugins.coder import doctor, languages, session_tests, testrunners
from localm.plugins.coder.failure_report import failing_ids, failure_report
from localm.plugins.coder.languages import testpicks
from localm.plugins.coder.shown_tests import shown_tests
from localm.plugins.coder.testresults import FAILED, NONE, RAN, SKIPPED, STOPPED, UNREAD, UNSURE, read_failed, read_run, test_program

BATS_GOOD = "1..2\nok 1 adds\nok 2 adds zero\n"
BATS_FAIL = ("1..3\nok 1 other\nnot ok 2 is wrong\n# (in test file test/wrong.bats, line 3)\n#   `[ 1 -eq 2 ]' failed\n"
             "not ok 3 run fails\n# (in test file test/wrong.bats, line 8)\n#   `[ \"$status\" -eq 0 ]' failed\n")
BATS_SKIPPED = "1..2\nok 1 later # skip later\nok 2 off # skip\n"
BATS_BROKEN = "1..1\nnot ok 1 bats-gather-tests\n# /work/test/broken.bats: line 3: syntax error near unexpected token `}'\n"
BATS_EMPTY = "ERROR: Found no tests. (Try `--allow-empty-suite`?)1..0\n"


def _totals(passed: int, failed: int, skipped: int = 0) -> str:
    return (f"Tests completed in 340ms\nTests Passed: {passed}, Failed: {failed}, Skipped: {skipped}, "
            "Inconclusive: 0, NotRun: 0\n")


PESTER_GOOD = "Running tests.\n[+] /work/Calc.Tests.ps1 342ms (50ms|194ms)\n" + _totals(2, 0)
PESTER_FAIL = ("Running tests.\n[-] Calc.is wrong 80ms (65ms|14ms)\n Expected 4, but got 3.\n"
               " at Add-Number 1 2 | Should -Be 4, /work/Calc.Tests.ps1:7\n" + _totals(1, 1))
PESTER_HOOK = ("Running tests.\n[-] Describe Hook failed\n RuntimeException: setup failed\n"
               " at <ScriptBlock>, /work/Hook.Tests.ps1:2\n" + _totals(1, 1) + "BeforeAll \\ AfterAll failed: 1\n  - Hook\n")
PESTER_BROKEN = ("Running tests.\n[-] Discovery in /work/Calc.Tests.ps1 failed with:\nParseException: Missing closing '}'\n"
                 + _totals(0, 0) + "Container failed: 1\n  - /work/Calc.Tests.ps1\n")
PESTER_DETAILED = ("Describing Calc\n  [+] adds 60ms (40ms|20ms)\n  [-] is wrong 2ms (1ms|1ms)\n"
                   "  [!] later 15ms (0ms|15ms)\n" + _totals(1, 1, 1))
# Pester 3, as Windows brings it: no comma between the fields of the totals.
PESTER3_GOOD = "Describing Calc\n [+] adds 318ms\n [+] adds zero 3ms\nPassed: 2 Failed: 0 Skipped: 0 Pending: 0 Inconclusive: 0\n"
PESTER3_FAIL = ("Describing Calc\n [+] adds 318ms\n [-] is wrong 89ms\n   Expected: {4}\n   But was:  {3}\n"
                "Tests completed in 408ms\nPassed: 1 Failed: 1 Skipped: 0 Pending: 0 Inconclusive: 0\n")


@pytest.mark.parametrize("command, program", [
    ("bats test", "bats"),
    ("./test/bats/bin/bats test", "bats"),
    (["bats", "test"], "bats"),
    ("Invoke-Pester", "pester"),
    ("Invoke-Pester -Path calc.Tests.ps1", "pester"),
    ('pwsh -c "Invoke-Pester"', "pester"),
    ('pwsh -Command "Import-Module Pester -MinimumVersion 5.0; Invoke-Pester -Path ."', "pester"),
    (["pwsh", "-NoProfile", "-Command", "Invoke-Pester"], "pester"),
    ("Import-Module Pester; Invoke-Pester", "pester"),
    ("cd sub && Import-Module Pester; Invoke-Pester", "pester"),
    ("echo Invoke-Pester", None),
    ("echo a; echo Invoke-Pester", None),
    ("grep bats notes.txt", None),
    ("pwsh build.ps1", None),
    ('pwsh -c "npm test"', None),
    ('pwsh -c "Invoke-Pester; exit $LASTEXITCODE"', "pester"),
])
def test_a_command_that_runs_bats_or_pester_is_known(command, program):
    assert test_program(command) == program


@pytest.mark.parametrize("command, output, state", [
    ("bats test", BATS_GOOD, (RAN, "")),
    ("bats test", BATS_FAIL, (FAILED, "the project's build lets failing tests pass")),
    ("bats test", BATS_SKIPPED, (NONE, SKIPPED)),
    ("bats --allow-empty-suite test", "1..0\n", (NONE, "bats found no tests")),
    ("bats --count test", "3\n", (NONE, "with these options no test runs")),
    ("bats --version", "Bats 1.11.0\n", (UNSURE, "it shows no count of tests")),
    ("Invoke-Pester", PESTER_GOOD, (RAN, "")),
    ("Invoke-Pester", PESTER_FAIL, (FAILED, "the project's build lets failing tests pass")),
    ("Invoke-Pester", PESTER_HOOK, (FAILED, "the project's build lets failing tests pass")),
    ("Invoke-Pester", PESTER_BROKEN, (FAILED, "the project's build lets failing tests pass")),
    ("Invoke-Pester", PESTER3_GOOD, (RAN, "")),
    ("Invoke-Pester", PESTER3_FAIL, (FAILED, "the project's build lets failing tests pass")),
    ("Invoke-Pester", _totals(0, 0, 2), (NONE, SKIPPED)),
    ("Invoke-Pester -FullNameFilter x", "Filters selected 0 tests to run.\n" + _totals(0, 0), (NONE, "Pester found no test that matches")),
    ("Invoke-Pester", "System.Management.Automation.RuntimeException: No test files were found and no scriptblocks were provided.\n",
     (NONE, "Pester found no test files")),
    ("Invoke-Pester", "", (UNSURE, "it showed no output")),
    ("Import-Module Pester; Invoke-Pester", PESTER_FAIL, (FAILED, "the project's build lets failing tests pass")),
])
def test_a_run_that_ends_with_exit_code_0(command, output, state):
    assert read_run(command, output) == state


@pytest.mark.parametrize("command, output, state", [
    ("bats test", BATS_BROKEN, (STOPPED, "an error stopped it before a test ran")),
    ("bats test", BATS_EMPTY, (NONE, "bats found no tests")),
    ("bats test", "bash: bats: command not found\n", (NONE, "bats was not found")),
    ("bats test", BATS_FAIL, ("", "")),
    ("Invoke-Pester", "Import-Module: The specified module 'Pester' with version '5.0' was not loaded because no valid module file was "
                      "found in any module directory.\n", (NONE, "Pester was not found")),
    ("Invoke-Pester", PESTER_BROKEN, (STOPPED, "an error stopped it before a test ran")),
    ("Invoke-Pester", PESTER_FAIL, ("", "")),
])
def test_a_run_that_ends_with_another_exit_code(command, output, state):
    assert read_failed(command, output) == state


@pytest.mark.parametrize("output", ["[-] step 2 skipped\nbuilt\n", "see versions 1..0\nbuilt\n"])
def test_the_output_of_another_program_behind_make_is_not_taken_for_theirs(output):
    assert read_run("make build", output) == (UNREAD, "")


@pytest.mark.parametrize("output, passed, failed, left", [
    (BATS_GOOD, 2, 0, 0), (BATS_FAIL, 1, 2, 0), (BATS_SKIPPED, 0, 0, 2),
    (PESTER_GOOD, 2, 0, 0), (PESTER_DETAILED, 1, 1, 1), (PESTER3_GOOD, 2, 0, 0), (PESTER3_FAIL, 1, 1, 0),
])
def test_the_numbers_of_a_run(output, passed, failed, left):
    shown = shown_tests(output)
    assert (shown.green, shown.red, shown.left) == (passed, failed, left)


def test_each_test_is_named_with_how_it_ended():
    bats = shown_tests(BATS_FAIL)
    assert (bats.passed, bats.failed) == ({"other"}, {"is wrong", "run fails"})
    assert shown_tests(BATS_SKIPPED).skipped == {"later", "off"}
    pester = shown_tests(PESTER_DETAILED)
    assert (pester.passed, pester.failed, pester.skipped) == ({"adds"}, {"is wrong"}, {"later"})
    assert shown_tests(PESTER_GOOD).passed == set(), "the line of a file is no test"


@pytest.mark.parametrize("output, names", [
    (BATS_FAIL, {"is wrong", "run fails"}), (PESTER_FAIL, {"Calc.is wrong"}), (PESTER_HOOK, {"Describe Hook"}),
    (PESTER_BROKEN, {"/work/Calc.Tests.ps1"}), (PESTER3_FAIL, {"is wrong"}), (BATS_GOOD, set()), (PESTER_GOOD, set()),
])
def test_the_failing_tests_are_named(output, names):
    assert failing_ids(output) == names


def test_the_report_of_a_failed_run_keeps_what_failed_and_why():
    assert "`[ 1 -eq 2 ]' failed" in failure_report(BATS_FAIL)
    assert "Expected 4, but got 3." in failure_report(PESTER_FAIL)


def test_bats_picks_the_named_tests_as_whole_names():
    option, pattern = testpicks.bats(["adds (two)", "is $1"])
    assert option == "-f"
    assert [bool(re.search(pattern, name)) for name in ("adds (two)", "is $1", "adds (two) more", "adds two")] == [True, True, False, False]
    assert testpicks.pester(["Calc.adds"]) == ["-FullNameFilter", "Calc.adds"]


def test_only_a_test_file_of_pester_belongs_to_pester():
    assert testrunners.tool_of_file("Calc.Tests.ps1") == testrunners.tool_of_file("sub/calc.tests.ps1") == "pester"
    assert testrunners.tool_of_file("Calc.ps1") == testrunners.tool_of_file("calc.bats") == ""


def test_the_coder_starts_neither_yet():
    known = {lang.name: lang for lang in languages.KNOWN}
    assert [testrunners.starts(known[name]) for name in ("shell", "powershell", "ruby", "python")] == [False, False, True, True]


def test_the_doctor_names_no_test_tool_and_no_lack_for_scripts(tmp_path):
    entries = [SimpleNamespace(name=name, label=lambda name=name: name) for name in ("shell", "powershell")]
    ctx = SimpleNamespace(languages=lambda: entries, parts=list)
    checks = doctor.check_languages(tmp_path, ctx)
    assert [(c.status, "tests:" in c.detail) for c in checks] == [(doctor.OK, False)] * 2


@pytest.mark.parametrize("runner, path, reaches", [
    ("bats", "calc.sh", True), ("bats", "calc.bats", True), ("bats", "calc.py", False),
    ("pester", "Calc.ps1", True), ("pytest", "tools/build.ps1", True), ("pytest", "tools/build.sh", True),
])
def test_which_files_a_run_takes_in(tmp_path, runner, path, reaches):
    run = session_tests.TestRun("", {}, runner, "passed", "", Path(tmp_path))
    assert run.reaches(tmp_path.resolve() / path) is reaches
