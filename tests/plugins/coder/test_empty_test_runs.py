# SPDX-License-Identifier: AGPL-3.0-or-later
"""A test run in which no test ran is never reported as passed.

The outputs are what go 1.27, cargo 1.100, Maven 3.9 with Surefire 3.5, Gradle
9.9, the .NET 10 SDK, meson 1.13 and ctest print, shortened to the lines around
the result."""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import MagicMock


import pytest

from localm.plugins.coder import testresults, verify
from localm.plugins.coder.agent.execution import read_test_run
from localm.plugins.coder.testresults import FAILED, NONE, RAN, UNREAD, UNSURE, read_tests
from localm.plugins.coder.tools import shell
from localm.plugins.coder.tools.base import SubprocessResult
from tests.plugins.coder.test_loose_call_format import _agent, _Backend, _xml

_BLOCK = "\nrunning {n} tests\n\ntest result: ok. {p} passed; 0 failed; {i} ignored; " \
         "0 measured; {f} filtered out; finished in 0.00s\n"


def _cargo(*blocks, started=None) -> str:
    text = "".join(_BLOCK.format(n=p + i, p=p, i=i, f=f) for p, i, f in blocks)
    count = len(blocks) if started is None else started
    return text + "\n".join(["   Compiling x v0.1.0"] + [
        rf"     Running tests\t{i}.rs (target\debug\deps\t{i}.exe)" for i in range(count)])


_NET = ("  Determining projects to restore...\n  All projects are up-to-date for restore.\n"
        "  x -> D:\\x\\bin\\x.dll\nTest run for D:\\x\\bin\\x.dll (.NETCoreApp,Version=v10.0)\n"
        "A total of 1 test files matched the specified pattern.\n")
_MVN = "[INFO] --- surefire:3.5.2:test (default-test) @ x ---\n"
_GRADLE = "> Task :compileJava UP-TO-DATE\n> Task :compileTestJava{t}\n> Task :test{s}\n\n" \
          "BUILD SUCCESSFUL in 1s\n"
_CTEST = "Test project D:/x/build\n    Start 1: good\n"

CASES = [
    ("go", NONE, "?   \texample.com/x\t[no test files]\n"),
    ("go", NONE, "ok  \texample.com/x/pkg\t0.024s [no tests to run]\n"
                 "?   \texample.com/x/b\t[no test files]\n"),
    ("go", RAN, "ok  \texample.com/x/a\t0.020s\n?   \texample.com/x/b\t[no test files]\n"),
    ("go", RAN, "ok  \texample.com/x/a\t(cached)\n"),
    ("go", NONE, "\texample.com/x\t\tcoverage: 0.0% of statements\n"),
    ("cargo", NONE, _cargo((0, 0, 0), (0, 0, 0))),
    ("cargo", NONE, _cargo((0, 0, 0), (0, 0, 2))),
    ("cargo", NONE, _cargo((0, 3, 0))),
    ("cargo", RAN, _cargo((0, 0, 0), (1, 0, 0), (0, 0, 0))),
    ("cargo", UNREAD, _cargo((0, 0, 0), started=2)),
    ("cargo", UNREAD, _cargo((0, 0, 0), started=0) + "3 scenarios (3 passed)\n"),
    ("cargo", NONE, "  Executable tests/a.rs (target/debug/deps/a.exe)\n"),
    ("maven", NONE, _MVN + "[INFO] No tests to run.\n[INFO] BUILD SUCCESS\n"),
    ("maven", NONE, "[INFO] --- kotlin:2.0.0:test-compile (default) @ x ---\n" + _MVN
     + "[INFO] No tests to run.\n"),
    ("maven", NONE, _MVN + "[INFO] Tests are skipped.\n[INFO] BUILD SUCCESS\n"),
    ("maven", NONE, _MVN + "[INFO] Tests run: 0, Failures: 0, Errors: 0, Skipped: 0\n"),
    ("maven", NONE, _MVN + "[WARNING] Tests run: 2, Failures: 0, Errors: 0, Skipped: 2\n"),
    ("maven", RAN, _MVN + "[INFO] No tests to run.\n" + _MVN +
     "[INFO] Tests run: 1, Failures: 0, Errors: 0, Skipped: 0, Time elapsed: 0.04 s -- in ATest\n"
     "[INFO] Tests run: 1, Failures: 0, Errors: 0, Skipped: 0\n[INFO] BUILD SUCCESS\n"),
    ("maven", RAN, _MVN + "[WARNING] Tests run: 5, Failures: 0, Errors: 0, Skipped: 0, Flakes: 1\n"
     + _MVN + "[INFO] No tests to run.\n"),
    ("maven", UNREAD, _MVN + "[INFO] Tests are skipped.\n"
     "[INFO] --- scalatest:2.2.0:test (test) @ x ---\nTests: succeeded 5, failed 0\n"),
    *(("maven", UNREAD, f"[INFO] --- {step} @ web ---\n" + _MVN + "[INFO] No tests to run.\n")
      for step in ("frontend:1.15.1:npm (npm test)", "exec:3.1.0:exec (python-tests)",
                   "exec-maven-plugin:3.1.0:exec (checks)", "karma:2.2:start (unit-test)")),
    ("maven", UNREAD, "[INFO] --- frontend:1.15.1:npm (web) @ web ---\n"
     "[INFO] Running 'npm run test' in D:\\web\n" + _MVN + "[INFO] No tests to run.\n"),
    *(("maven", NONE, f"[INFO] --- {step} @ web ---\n" + _MVN + "[INFO] No tests to run.\n")
      for step in ("resources:3.4.0:testResources (default-testResources)",
                   "compiler:3.15.0:testCompile (default-testCompile)",
                   "frontend:1.15.1:npm (npm run build)", "jar:3.4.1:test-jar (default)",
                   "build-helper:3.6.0:add-test-source (add-test-source)")),
    ("maven", FAILED, _MVN + "[ERROR] Tests run: 2, Failures: 1, Errors: 0, Skipped: 0\n"
     "[INFO] BUILD SUCCESS\n"),
    ("gradle", NONE, _GRADLE.format(t=" NO-SOURCE", s=" NO-SOURCE")),
    ("gradle", RAN, _GRADLE.format(t="", s="")),
    ("gradle", RAN, _GRADLE.format(t=" UP-TO-DATE", s=" UP-TO-DATE")),
    ("gradle", RAN, "> Task :app:test NO-SOURCE\n> Task :core:test\n"),
    ("gradle", RAN, "> Task :shared:compileTestKotlinJvm\n> Task :shared:jvmTest\n"),
    ("gradle", RAN, "> Task :my app:test\n> Task :core:test NO-SOURCE\n"),
    ("gradle", NONE, "> Task :app:testDebugUnitTest NO-SOURCE\n> Task :app:test UP-TO-DATE\n"),
    ("gradle", RAN, "> Task :app:testDebugUnitTest NO-SOURCE\n> Task :app:test UP-TO-DATE\n"
     "> Task :core:test\n"),
    ("gradle", NONE, "> Task :testFixturesJar\n> Task :packageDebugUnitTestForUnitTest\n"
     "> Task :test NO-SOURCE\n"),
    *(("gradle", RAN, f"> Task :{name}\n> Task :test NO-SOURCE\n") for name in (
        "java17Test", "mapperTest", "previewTest", "linkageTest", "packageTest", "jvmTest")),
    ("gradle", RAN, "> Task :app:validateDebugScreenshotTest\n"
     "> Task :app:testDebugUnitTest NO-SOURCE\n"),
    ("gradle", NONE, "> Task :pmdTest\n> Task :spotbugsTest\n> Task :test NO-SOURCE\n"),
    ("gradle", NONE, "> Task :app:hiltAggregateDepsDebugUnitTest\n"
     "> Task :app:kspDebugUnitTestKotlin\n> Task :app:testDebugUnitTest NO-SOURCE\n"),
    ("gradle", UNREAD, "> Task :testIntegration\n> Task :test NO-SOURCE\n"),
    ("gradle", UNREAD, "> Task :testClasses UP-TO-DATE\nBUILD SUCCESSFUL in 1s\n"),
    ("gradle", FAILED, "> Task :test\nThere were failing tests. See the report at: x\n"
     "BUILD SUCCESSFUL in 1s\n"),
    ("dotnet", NONE, _NET + "No test is available in D:\\x\\bin\\x.dll. Make sure\n"),
    ("dotnet", NONE, _NET + "No test matches the given testcase filter `Typo` in x.dll\n"),
    ("dotnet", NONE, "  Determining projects to restore...\n  Restored D:\\x\\x.csproj.\n"),
    ("dotnet", NONE, "  Determining projects to restore...\n"
     "  Restored D:\\x\\A.Tests\\A.Tests.csproj (in 90 ms).\n  A.Tests -> D:\\x\\A.Tests.dll\n"),
    ("dotnet", UNREAD, "  Determining projects to restore...\n  A.Tests -> D:\\x\\A.Tests.dll\n"
     "  Run tests: 'D:\\x\\A.Tests.dll' [net9.0|x64]\n"
     "  Tests succeeded: 'D:\\x\\A.Tests.dll' [net9.0|x64]\n"),
    ("dotnet", NONE, _NET + "Skipped! - Failed: 0, Passed: 0, Skipped: 2, Total: 2\n"),
    ("dotnet", RAN, _NET + "No test matches the given testcase filter `One` in b.dll\n"
     "Total tests: 1\n     Passed: 1\n Total time: 0.5 Seconds\n"),
    ("dotnet", RAN, "Test run summary: Passed!\n  total: 1\n  failed: 0\n  succeeded: 1\n"),
    ("dotnet", RAN, _NET + "Passed!  - Failed:     0, Passed:     1, Skipped:     0, "
     "Total:     1, Duration: 4 ms - x.dll (net10.0)\n"),
    ("meson", NONE, "ninja: no work to do.\nNo tests defined.\n"),
    ("meson", NONE, "ninja: no work to do.\nNo suitable tests defined.\n"),
    ("meson", RAN, "1/1 x:good OK   0.01s\n\nOk:                1   \nFail:              0   \n"),
    ("ctest", NONE, "Test project D:/x/build\nNo tests were found!!!\n"),
    ("ctest", RAN, _CTEST + "\n100% tests passed out of 1\n"),
    ("ctest", RAN, _CTEST + "\n100% tests passed, 0 tests failed out of 1\n"),
    ("ctest", NONE, _CTEST + "\n100% tests passed out of 1\n\n"
     "The following tests did not run:\n\t  1 - good (Skipped)\n"),
    ("js", NONE, "> a@1.0.0 test\n> jest --passWithNoTests\n\n\x1b[1mNo tests found, exiting with code 0\x1b[22m\n"),
    ("js", NONE, "No tests found related to files changed since last commit.\n"),
    ("js", NONE, "\n RUN  v4.0.0 D:/x\n\nNo test files found, exiting with code 0\n"),
    ("js", NONE, "\n\n  0 passing (1ms)\n  2 pending\n"),
    ("js", NONE, "\u2139 tests 0\n\u2139 suites 0\n\u2139 pass 0\n\u2139 fail 0\n\u2139 skipped 0\n"),
    ("js", NONE, "TAP version 13\n1..0\n# tests 0\n# pass 0\n# fail 0\n"),
    ("js", NONE, "Test Suites: 1 skipped, 0 of 1 total\nTests:       2 skipped, 2 total\n"),
    ("js", NONE, " Test Files  1 skipped (1)\n      Tests  2 skipped | 1 todo (3)\n"),
    ("js", RAN, "Test Suites: 1 passed, 1 total\nTests:       1 skipped, 2 passed, 3 total\n"),
    ("js", RAN, "      Tests  2 passed | 1 skipped (3)\n"),
    ("js", RAN, "\u2139 tests 1\n\u2139 pass 1\n\u2139 fail 0\n"),
    ("js", RAN, "No tests found, exiting with code 0\n\n  4 passing (3ms)\n"),
    ("js", RAN, "  0 passing (1ms)\n# tests 2\n# pass 2\n# fail 0\n"),
    ("js", RAN, "  12 tests passed\nNo tests found, exiting with code 0\n"),
    ("js", NONE, "TAP version 13\n# Subtest: a\nok 1 - a # SKIP\n1..1\n# tests 1\n# pass 0\n# skipped 1\n"),
    ("js", RAN, "TAP version 13\nok 1 - a\n1..1\n"),
    ("js", RAN, "No tests found, exiting with code 0\nChrome 130 (Linux): Executed 5 of 5 SUCCESS\n"),
    ("js", RAN, "No tests found, exiting with code 0\n  Total:     14\n  Passed:    14\n"),
    ("js", RAN, "No tests found, exiting with code 0\nok  \tx/pkg\t0.01s\n"),
    ("js", UNREAD, "3 skipped\nall good\n"),
    ("js", UNREAD, "Total: 12\nskipped every one\n"),
    ("js", RAN, "Total: 12\nSucceeded: 10\nSkipped: 2\n"),
    ("js", NONE, " Test Files  1 skipped (1)\n      Tests  1 skipped (1)\n"),
    ("js", UNSURE, "\u2713 built in 1.20s\nNo test files found, exiting with code 0\n"),
    ("js", UNSURE, "TAP version 13\n# tests 0\n# pass 0\n1..1\nok 1 a\n"),
    ("make", UNSURE, "./t\nmake: [Makefile:2: test] Error 1 (ignored)\n"),
    ("make", UNSURE, "./t\nmake: [Makefile:2: unit] Segmentation fault (core dumped) (ignored)\n"),
    ("make", RAN, "rm old.log\nmake: [Makefile:2: test] Error 1 (ignored)\n"
     "100% tests passed, 0 tests failed out of 5\n"),
    ("make", RAN, "?   \tx/cmd\t[no test files]\n[==========] 3 tests ran.\n[  PASSED  ] 3 tests.\n"),
    ("make", UNREAD, "dotnet build\n  Determining projects to restore...\n./check.sh\nall good\n"),
    ("make", UNSURE, "dotnet test\n  Determining projects to restore...\n"),
    ("make", NONE, "cc -o app a.c\nmake: 'test' is up to date.\n"),
    ("make", NONE, "rm -rf build\nmake: Nothing to be done for 'test'.\n"),
    ("make", UNREAD, "make -C lib all\nmake[1]: Entering directory '/x/lib'\nmake[1]: Nothing to be done for 'all'.\n"
     "make[1]: Leaving directory '/x/lib'\n"),
    ("make", UNREAD, "make[1]: 'libfoo.a' is up to date.\nchecks that we make progress\n"),
    ("make", UNREAD, "rm *.o\nmake: [Makefile:9: clean] Error 1 (ignored)\n./t\nall good\n"),
    ("make", RAN, "mkdir out\nmake: [Makefile:2: test] Error 1 (ignored)\nok: locks after 3 failed logins\n"
     "3 tests passed\n"),
    ("make", UNSURE, "==== 3 passed in 0.10s ====\n./e2e.sh\nFAIL: login\nmake: [Makefile:3: test] Error 1 (ignored)\n"),
    ("make", RAN, "go test ./...\n?   \tx/cmd\t[no test files]\nbats test\n1..2\nok 1 add works\nok 2 remove works\n"),
    ("js", RAN, "No tests found, exiting with code 0\n1..2\nok 1 starts\nok 2 stops\n"),
    ("js", RAN, "> mocha\n\n  not ok responses\n    \u2714 throws on 404\n\n  2 passing (8ms)\n"),
    ("make", RAN, "running 3 tests\nERROR my_crate::db: connection refused\ntest db::refused ... ok\n"
     "test result: ok. 3 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s\n"),
    ("make", FAILED, "ERROR tests/test_a.py::test_x - KeyError\n"),
    ("make", UNSURE, "./t\nassertion failed: 1 == 2\nmake: [Makefile:2: test] Error 1 (ignored)\n"),
    ("phpunit", FAILED, "FAILURES!\nTests: 3, Assertions: 3, Failures: 1.\n"),
    *[("make", FAILED, line) for line in (
        "[  PASSED  ] 2 tests.\n[  FAILED  ] 1 test, listed below:\n", "Tests: 3, Assertions: 3, Failures: 1.\n",
        "test cases: 3 | 2 passed | 1 failed\n", "[doctest] test cases: 3 | 2 passed | 1 failed |\n",
        "66%: Checks: 3, Failures: 1, Errors: 0\n", "Ok:                 2\nFail:               1\n",
        "Failed!  - Failed:     1, Passed:     2, Skipped:     0, Total:     3\n", "# PASS:  2\n# FAIL:  1\n",
        "5 Tests 1 Failures 0 Ignored\nFAIL\n")],
    *[("js", FAILED, line) for line in (
        "  1 failed\n    a.spec.ts\n  2 passed (3.1s)\n", "3 specs, 1 failure\n",
        "Chrome 120: Executed 3 of 3 (1 FAILED) (0.1 secs)\n", "  1 test failed\n",
        "Test Suites: 1 failed, 1 passed, 2 total\nTests:       3 passed, 3 total\n",
        " Test Files  1 failed | 1 passed (2)\n", "# tests 3\n# pass  2\n# fail  1\n")],
    *[("make", RAN, line + "5 passed in 0.12s\n") for line in (
        "Timeout: 30\n", "Fail: 1\n", "Failed: 2\nretry\n", "FAIL\n", "# ERROR: 5\n", "Ok: 3\nuploading\nTimeout: 30\n")],
    *[("js", RAN, line + "Tests:       5 passed, 5 total\n") for line in (
        "Timeout: 30\n", "3 failed\nretrying\n", "3 tests failed\nretrying\n", "2 failing\n", "max fail 3\n")],
    ("make", UNREAD, "Timeout: 30\nall good\n"), ("make", UNREAD, "3 failed\nretrying\nall good\n"),
    *[("js", FAILED, line) for line in (
        "  2 failed\n  5 passed (3.1s)\n", "  1 failed\n    a.spec.ts:3:1 \u203a x\n",
        "  1 failed\n    [chromium] \u203a a.spec.ts:3:1 \u203a x\n  1 flaky\n    b.spec.ts\n  2 passed (1.2m)\n",
        "  2 passing (8ms)\n  1 pending\n  1 failing\n", "\u2139 pass 2\n\u2139 fail 1\n")],
    *[("make", FAILED, line) for line in (
        "Ok:                 2\nExpected Fail:      0\nFail:               0\nTimeout:            1\n",
        "Total tests: 3\n     Passed: 2\n     Failed: 1\n",
        "# TOTAL: 3\n# PASS:  2\n# SKIP:  0\n# XFAIL: 0\n# FAIL:  1\n",
        "--- FAIL: TestA (0.00s)\nFAIL\nFAIL\tx/pkg\t0.01s\nok  \ty/pkg\t0.02s\nFAIL\n")],
    *[("make", RAN, line) for line in (
        "test cases: 3 | 3 passed | 0 failed\n", "100%: Checks: 3, Failures: 0, Errors: 0\n3 tests passed\n",
        "Ok:                 2\nFail:               0\n", "# PASS:  2\n# FAIL:  0\n",
        "Failed:     0, Passed:     2, Skipped:     0, Total:     2\n", "3 specs, 0 failures\n")],
    *[("make", UNSURE, line) for line in (
        "[==========] 0 tests from 0 test suites ran. (0 ms total)\n[  PASSED  ] 0 tests.\n",
        "==== no tests ran in 0.01s ====\n", "0 Tests 0 Failures 0 Ignored\nOK\n")],
    ("js", UNSURE, "1..0\n# tests 0\n# pass  0\n"),
    ("make", NONE, "for d in a b; do make -C $d test; done\nmake[1]: Nothing to be done for 'test'.\n"),
    ("make", UNSURE, "Making check in src\n# TOTAL: 1\n# PASS:  0\n# SKIP:  1\n"),
    ("make", RAN, "# TOTAL: 1\n# PASS:  1\n# SKIP:  0\n"),
    ("make", UNSURE, "./t\nFAILED 1\nmake: [Makefile:3: test-unit] Error 1 (ignored)\n"),
    ("make", UNSURE, "==== 3 passed in 0.10s ====\n./t2\n"
     "make: [Makefile:3: test] Segmentation fault (core dumped) (ignored)\n"),
    ("make", UNSURE, "==== 3 passed in 0.10s ====\n./t2\nmake: [Makefile:3: test] Error 139 (ignored)\n"),
    ("make", RAN, "mkdir out\nmake: [Makefile:2: test] Error 1 (ignored)\nok: handles a failure\n3 tests passed\n"),
    ("make", UNREAD, "All checks done, no tests failed.\n"), ("make", UNREAD, "OK - no test failures\n"),
    ("make", UNREAD, "make[1]: Entering directory '/x/doc'\nmake[1]: Nothing to be done for 'check'.\n"
     "make[1]: Leaving directory '/x/doc'\nmake[1]: Entering directory '/x/src'\ncc -o t t.c\n./t\nall good\n"
     "make[1]: Leaving directory '/x/src'\n"),
    ("make", FAILED, "1..2\nok 1 a\nnot ok 2 b\n"), ("js", FAILED, "1..2\nok 1 a\nnot ok 2 b\n"),
    ("make", RAN, "1..2\nok 1 a\nnot ok 2 b # TODO later\n"),
    ("make", UNSURE, "python -m unittest\n\nRan 0 tests in 0.000s\n\nOK\n"),
    ("js", RAN, "No tests found, exiting with code 0\nt/a.t .. ok\nAll tests successful.\n"),
    ("js", RAN, "5 specs, 0 failures\n"), ("js", UNREAD, "3 specs, 0 failures, 3 pending specs\n"),
    ("make", FAILED, "FF.\n2 failed, 1 passed in 0.10s\nmake[1]: [check] Error 1 (ignored)\n"),
    ("make", RAN, "mkdir a\nmake: [Makefile:2: test] Error 1 (ignored)\n==== 3 passed in 0.10s ====\n"),
    ("make", UNREAD, "cc -o t a.c\n./t\nall good\n"),
    ("make", UNSURE, "Running tests...\nTest project /x\nNo tests were found!!!\n"),
    ("make", NONE, "make -C sub test\nmake[1]: Entering directory '/x/sub'\n"
     "make[1]: 'test' is up to date.\nmake[1]: Leaving directory '/x/sub'\n"),
    ("make", RAN, "go test ./...\nok  \tx/pkg\t0.01s\n?   \tx/cmd\t[no test files]\n"),
    ("js", UNSURE, "> a@1.0.0 test\n> jest --passWithNoTests\n\nNo tests found, exiting with code 0\n"
     "> b@1.0.0 test\n> node test.js\n\nall good\n"),
    ("js", UNSURE, "> a@1.0.0 test\n> jest --passWithNoTests && node t.js\n\nNo tests found, exiting with code 0\n"),
    ("js", FAILED, "Tests:       1 failed, 2 passed, 3 total\n"),
    ("make", FAILED, "==== 1 failed, 2 passed in 0.10s ====\n"),
    ("make", FAILED, "67% tests passed, 1 tests failed out of 3\n"),
    ("make", UNSURE, "npx jest --passWithNoTests\nNo tests found, exiting with code 0\n./t\n"),
    ("make", NONE, "Making check in src\nmake[1]: Nothing to be done for 'check'.\n"),
    ("make", NONE, "make.EXE: Nothing to be done for 'test'.\n"),
    ("make", UNSURE, "./t\nC:/m/mingw32-make.EXE: [Makefile:2: test] Error 1 (ignored)\n"),
    ("make", NONE, "make: 'test' is up to date.\n"),
    ("make", NONE, "make[1]: Entering directory '/x'\nmake[1]: Nothing to be done for 'test'.\n"
     "make[1]: Leaving directory '/x'\n"),
    ("make", UNREAD, "make[1]: Nothing to be done for 'all'.\n./run-tests\nall good\n"),
    ("rspec", NONE, "No examples found.\n\n\nFinished in 0.0002 seconds\n0 examples, 0 failures\n"),
    ("rspec", NONE, "**\n\nFinished in 0.002 seconds\n2 examples, 0 failures, 2 pending\n"),
    ("rspec", RAN, ".*\n\n2 examples, 0 failures, 1 pending\n"),
    ("rspec", RAN, "0 examples, 0 failures\n.\n1 example, 0 failures\n"),
    ("rspec", FAILED, "F\n\n1 example, 1 failure\n"),
    ("phpunit", NONE, "PHPUnit 11.5.0 by Sebastian Bergmann and contributors.\n\nNo tests executed!\n"),
    ("phpunit", NONE, "OK, but some tests were skipped!\nTests: 3, Assertions: 0, Skipped: 2, Incomplete: 1.\n"),
    ("phpunit", RAN, ".  1 / 1 (100%)\n\nOK (1 test, 1 assertion)\n"),
    ("phpunit", RAN, "OK, but some tests were skipped!\nTests: 3, Assertions: 1, Skipped: 2.\n"),
    ("phpunit", RAN, "OK (5 tests, 5 assertions)\nNo tests executed!\n"),
]


def _output(program: str, state: str, nth: int = 0) -> str:
    return [text for name, found, text in CASES if (name, found) == (program, state)][nth]


@pytest.mark.parametrize("program, state, output", CASES)
def test_the_output_tells_whether_a_test_ran(program, state, output):
    found, why = read_tests(program, output)
    assert found == state
    assert bool(why) == (state in (NONE, FAILED, UNSURE))


@pytest.mark.parametrize("program", sorted(testresults._READERS))
def test_an_output_nobody_can_read_is_unread_and_none_at_all_is_unsure(program):
    for text in ("BUILD OK\n", "Alles erfolgreich, 3 Tests\n"):
        assert read_tests(program, text) == ((UNSURE, "it shows no count of tests") if testresults._BY_NAME[program].counts else (UNREAD, ""))
    for text in ("", "(no output)", " \n"):
        assert read_tests(program, text) == ((UNREAD, "") if program in ("js", "make") else (UNSURE, "it showed no output"))


@pytest.mark.parametrize("command, program", [
    (["C:/go/bin/go.EXE", "test", "./..."], "go"),
    (["D:/a b/mvn.CMD", "-B", "-ntp", "test"], "maven"),
    (["/x/gradlew.bat", ":app:test"], "gradle"),
    ('set "JAVA_HOME=C:\\x y" && "C:\\a b\\mvn.cmd" -B test', "maven"),
    ("cd x && ./gradlew :app:test", "gradle"),
    ("cmake --build build && ctest --test-dir build", "ctest"),
    ("mvn surefire:test", "maven"), ("mvn -pl test package", None),
    ("./gradlew build -x test", None), ("gradle assemble --exclude-task test", None),
    ("gradle testClasses", None), ("./gradlew assembleAndroidTest", None),
    ("gradle installDebugAndroidTest", None), ("gradle testJar", None),
    ("gradle pmdTest", None), ("gradle java17Test", "gradle"),
    ("gradle connectedDebugAndroidTest", "gradle"), ("gradle integrationTest", "gradle"), ("gradle :app:testDebugUnitTest", "gradle"),
    ("go run ./cmd test", None), ("dotnet run test", None), ("cargo +nightly test", "cargo"),
    ("go vet ./...", None), ("cargo build", None), ("gradle assemble", None),
    ("make test", "make"), (["C:/m/mingw32-make.exe", "check"], "make"), ("make -j 4 tests", "make"),
    ("make -n test", None), ("make -s test", "make"),
    ("make -k -B test", "make"), ("bun test", "js"), ("pnpm -r test", None), ("npm t", "js"), ("make -C test", None), ("make", None), ("just test", None),
    ("npm test", "js"), (["C:/n/npm.CMD", "test", "--", "--passWithNoTests"], "js"),
    ("yarn run test", "js"), ("npm run test:unit", None), ("npm run build", None), ("npm install", None),
    ("vendor/bin/phpunit --filter a", "phpunit"), ("cd x && rspec a_spec.rb", "rspec"),
    ("", None), ([], None),
])
def test_the_program_of_a_command(command, program):
    assert testresults.test_program(command) == program


def test_a_large_output_is_read_quickly_and_a_cut_one_is_not_called_empty():
    from time import perf_counter
    for program in testresults._READERS:
        began = perf_counter()
        read_tests(program, "\n" * 300_000 + " " * 300_000)
        read_tests(program, _output("ctest", RAN) + "\n" * 300_000)
        for piece in ("x", "a.", "-> ", "'", "--- a:", "Running '", "> Task :aTest"):
            read_tests(program, "up-to-date for restore\n" + piece * 50_000)
        assert perf_counter() - began < 2, program
    cut = "[INFO] No tests to run.\n... [5 bytes not kept] ...\n"
    assert read_tests("maven", cut) == (UNREAD, "")


def test_a_build_without_its_tests_is_no_test_run():
    from localm.plugins.coder.testrunners import is_test_command, runs_tests
    for command in ("./gradlew build -x test", "gradlew.bat clean build -x test"):
        assert not is_test_command(command) and not runs_tests(command)
    for command in ("./gradlew test", "mvnw -B test", "mvn surefire:test", "meson test -C build"):
        assert is_test_command(command) and runs_tests(command)


def _tools(monkeypatch, stdout, returncode=0):
    """Every program is found, and each start answers *stdout*; the list
    returned collects the argument lists started and their environments."""
    started = []

    def run(argv, cwd, **kwargs):
        started.append((argv, kwargs.get("env")))
        return SubprocessResult(ok=returncode == 0, returncode=returncode, stdout=stdout, stderr="")
    monkeypatch.setattr(shell, "run_subprocess", run)
    monkeypatch.setattr(shell, "resolve_tool", lambda name, project=None: f"/bin/{name}")
    return started


_EMPTY = [("go.mod", "module x\n", _output("go", NONE), "go found no test files"),
          ("Cargo.toml", "[package]\n", _output("cargo", NONE), "cargo found no tests"),
          ("pom.xml", "<project/>", _output("maven", NONE), "Maven found no tests"),
          ("build.gradle", "", _output("gradle", NONE), "Gradle found no test sources"),
          ("x.csproj", "<Project/>", _output("dotnet", NONE), "dotnet found no tests"),
          ("meson.build", "project('x')\n", _output("meson", NONE), "meson found no tests"),
          ("CMakeLists.txt", "project(x)\n", _output("ctest", NONE), "ctest found no tests"),
          ("package.json", '{"scripts": {"test": "jest"}}', _output("js", NONE), "the test script found no tests")]


@pytest.mark.parametrize("name, content, output, why", _EMPTY)
def test_run_tests_never_calls_an_empty_run_passed(tmp_path, monkeypatch, name, content,
                                                   output, why):
    (tmp_path / name).write_text(content)
    _tools(monkeypatch, output)
    whole = shell.tool_run_tests(tmp_path)
    assert whole.ok and not whole.tests_ran and "passed" not in whole.summary
    assert "<status>no tests found</status>" in whole.output and why in whole.output
    assert read_test_run("run_tests", "", whole) is None
    extra = {"go.mod": "-run Typo", "pom.xml": "-Dtest=Typo", "build.gradle": "--tests Typo",
             "x.csproj": "--filter Typo", "CMakeLists.txt": "-R Typo",
             "package.json": "-t Typo"}.get(name, "Typo")
    narrowed = shell.tool_run_tests(tmp_path, extra_args=extra)
    assert not narrowed.ok and f"Nothing matched '{extra}'" in narrowed.output


def test_run_tests_still_passes_a_run_with_tests_and_one_it_cannot_read(tmp_path, monkeypatch):
    (tmp_path / "go.mod").write_text("module x\n")
    for output in (_output("go", RAN), _output("go", RAN, 1), "something new\n"):
        _tools(monkeypatch, output)
        result = shell.tool_run_tests(tmp_path)
        assert result.ok and result.tests_ran and "<status>passed</status>" in result.output


def test_a_result_far_down_a_long_output_is_read(tmp_path, monkeypatch):
    (tmp_path / "Cargo.toml").write_text("[package]\n")
    filler = "warning: unused\n" * 20_000
    _tools(monkeypatch, filler + _cargo((1, 0, 0)) + filler + _cargo((0, 0, 0)))
    result = shell.tool_run_tests(tmp_path)
    assert result.truncated and result.tests_ran


def test_failures_the_build_lets_pass_are_failures(tmp_path, monkeypatch):
    (tmp_path / "pom.xml").write_text("<project/>")
    _tools(monkeypatch, _output("maven", FAILED))
    result = shell.tool_run_tests(tmp_path)
    assert not result.ok and result.summary.startswith("tests failed")
    assert read_test_run("run_tests", "", result)["state"] == "failed"


def test_dotnet_is_asked_for_english(tmp_path, monkeypatch):
    (tmp_path / "x.csproj").write_text("<Project/>")
    started = _tools(monkeypatch, "")
    monkeypatch.setattr(verify, "run_subprocess", shell.run_subprocess)
    monkeypatch.setattr(verify, "_missing_program", lambda command, cwd: None)
    shell.tool_run_tests(tmp_path)
    shell.tool_run_shell(tmp_path, "dotnet test")
    verify.run_verify(["/bin/dotnet", "test"], tmp_path)
    assert [env["DOTNET_CLI_UI_LANGUAGE"] for _, env in started] == ["en"] * 3
    shell.tool_run_shell(tmp_path, "dotnet build")
    assert started[-1][1] is None


def test_an_option_that_picks_no_tests_is_no_mistyped_name(tmp_path, monkeypatch):
    (tmp_path / "go.mod").write_text("module x\n")
    _tools(monkeypatch, _output("go", NONE))
    result = shell.tool_run_tests(tmp_path, extra_args="-v -count 1")
    assert result.ok and "Nothing matched" not in result.output


@pytest.mark.parametrize("program, extra, expected", [
    ("go", "./pkg -run Typo", True), ("go", "-v -count 1 -race", False),
    ("cargo", "--release typo", True), ("cargo", "-- typo", True), ("cargo", "--release", False),
    ("cargo", "-p core --features x", False), ("maven", "-Dtest=Typo", True),
    ("gradle", "--info", False), ("gradle", "--tests Typo", True),
    ("dotnet", "--filter-method X", True), ("dotnet", "-c Release", False),
    ("dotnet", "-v n --results-directory out", False), ("ctest", "--timeout 60", False),
    ("maven", "-P dev -T 4", False), ("gradle", "--max-workers 4 -x lint", False),
    ("cargo", "--tests", False), ("cargo", "--test a", True), ("meson", "-C build -j 2", False),
    ("cargo", "-- --logfile out.txt --shuffle-seed 5", False), ("meson", "--max-lines 5", False),
    ("meson", "good", True), ("ctest", "-C Debug", False), ("ctest", "-C Debug -R x", True),
])
def test_which_arguments_pick_some_of_the_tests(program, extra, expected):
    assert testresults.narrows(program, extra) is expected


def _started(tmp_path, monkeypatch, **kwargs):
    started = _tools(monkeypatch, "")
    result = shell.tool_run_tests(tmp_path, **kwargs)
    return (list(started[-1][0][1:]) if started else None), result


def test_a_go_path_runs_what_it_names(tmp_path, monkeypatch):
    tmp_path = tmp_path / "project"
    tmp_path.mkdir()
    (tmp_path / "go.mod").write_text("module x\n")
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    (pkg / "a_test.go").write_text("package pkg\nfunc TestA(t *testing.T) {}\n"
                                   "func helper() {}\nfunc ExampleB() {}\n")
    (pkg / "a.go").write_text("package pkg\n")
    assert _started(tmp_path, monkeypatch, path="pkg")[0] == ["test", "./pkg/..."]
    assert _started(tmp_path, monkeypatch, path="pkg/a_test.go")[0] == [
        "test", "./pkg", "-run", "^(TestA|ExampleB)$"]
    assert _started(tmp_path, monkeypatch, path="pkg/a_test.go", extra_args="-run TestA")[0] == [
        "test", "./pkg", "-run", "TestA"]
    assert _started(tmp_path, monkeypatch, path=str(pkg))[0] == ["test", "./pkg/..."]
    assert _started(tmp_path, monkeypatch, path="pkg/..")[0] == ["test", "./..."]
    argv, outside = _started(tmp_path, monkeypatch, path=str(tmp_path.parent))
    assert argv is None and "outside the project folder" in outside.output
    argv, refused = _started(tmp_path, monkeypatch, path="pkg/a.go")
    assert argv is None and not refused.ok and "holds no Go test" in refused.output


def _beside(tmp_path):
    """A Go project with Python tests in the folder above it and in one beside it."""
    project = tmp_path / "project"
    for folder in (project / "frontend", project / "shared", tmp_path / "other"):
        folder.mkdir(parents=True)
    (project / "go.mod").write_text("module x\n")
    for file in (tmp_path / "test_above.py", tmp_path / "other" / "test_other.py"):
        file.write_text("def test_a():\n    assert True\n")
    (tmp_path / "pytest.ini").write_text("[pytest]\n")
    return project


def _link(link, target):
    """A folder link: a junction on Windows, which needs no special right."""
    if sys.platform == "win32":
        import _winapi
        _winapi.CreateJunction(str(target), str(link))
    else:
        link.symlink_to(target)


@pytest.mark.parametrize("runner", ["auto", "pytest", "unittest", "cargo", "go", "npm", "yarn", "maven",
                                    "gradle", "dotnet", "ctest", "meson", "make"])
def test_no_runner_runs_tests_outside_the_project(tmp_path, monkeypatch, runner):
    project, looked_up, resolve = _beside(tmp_path), [], Path.resolve
    monkeypatch.setattr(Path, "resolve", lambda self, *a, **k: looked_up.append(str(self)) or resolve(self, *a, **k))
    for given in ({"path": ".."}, {"path": "../other"}, {"path": "../test_above.py::test_a"},
                  {"path": str(tmp_path)}, {"path": "../missing"}, {"path": "../..."},
                  {"path": "//host.invalid/share/test_a.py"}, {"extra_args": "-x ../other"},
                  {"extra_args": "-k a ../test_above.py::test_a"}, {"extra_args": "//host.invalid/share"},
                  {"extra_args": "--tb=short ../other"}, {"extra_args": "--coverage ../other"},
                  {"extra_args": "--test-dir=../other"}):
        argv, refused = _started(project, monkeypatch, runner=runner, **given)
        assert argv is None and not refused.ok, given
        assert ("is outside the project folder. To run those tests, use run_shell with the test command."
                in refused.output), (given, refused.output)
    assert looked_up and not [name for name in looked_up if "host.invalid" in name]


def test_what_lies_in_the_project_still_runs(tmp_path, monkeypatch):
    project = _beside(tmp_path)
    _link(project / "link", tmp_path / "other")
    (project / "frontend" / "package.json").write_text('{"scripts": {"test": "jest"}}')
    (project / "frontend" / "a.test.js").write_text("")
    (tmp_path / "shared").mkdir()
    for folder in (project, tmp_path):
        (folder / "shared" / "b.test.js").write_text("")
    for given, last in (
            ({"runner": "pytest", "path": "link"}, ["link"]),
            ({"runner": "unittest", "path": "link"}, ["discover", "-s", "link"]),
            ({"runner": "go", "path": "link"}, ["./link/..."]),
            ({"runner": "pytest", "path": "link/test_other.py::test_a"}, ["link/test_other.py::test_a"]),
            ({"runner": "pytest", "path": str(project / "shared")}, [str(project / "shared")]),
            ({"runner": "pytest", "extra_args": "-c ../pytest.ini"}, ["-c", "../pytest.ini"]),
            ({"runner": "pytest", "extra_args": "--rootdir .."}, ["--rootdir", ".."]),
            ({"runner": "pytest", "extra_args": "--junitxml=../other"}, ["--junitxml=../other"]),
            ({"runner": "npm", "path": "frontend/a.test.js", "extra_args": "../shared/b.test.js"},
             ["a.test.js", "../shared/b.test.js"]),
            *(({"runner": "npm", "path": name}, [name]) for name in ("src/.*spec", r"\.test\.js$", "/components/"))):
        argv, result = _started(project, monkeypatch, **given)
        assert argv is not None and argv[-len(last):] == last, (given, argv, result.output)


def test_a_project_opened_through_a_link_runs_its_tests(tmp_path, monkeypatch):
    project = _beside(tmp_path)
    for link, target in ((tmp_path / "alias", project), (project / "link", tmp_path / "other")):
        _link(link, target)
    alias = tmp_path / "alias"
    for path in (alias / "shared", alias / "link", project / "link"):
        assert _started(alias, monkeypatch, runner="pytest", path=str(path))[0][-1] == str(path)
    assert _started(alias, monkeypatch, runner="go", path=str(alias / "shared"))[0] == ["test", "./shared/..."]
    assert _started(alias, monkeypatch, runner="pytest", path=str(tmp_path / "other"))[0] is None


def test_no_argument_of_a_call_turns_the_check_off():
    import inspect
    assert set(inspect.signature(shell.tool_run_tests).parameters) == {
        "cwd", "runner", "path", "extra_args", "tests", "_cancel", "_changed", "_failed"}


def test_a_cargo_path_runs_what_it_names(tmp_path, monkeypatch):
    (tmp_path / "Cargo.toml").write_text("[package]\n")
    for rel in ("src/lib.rs", "tests/a.rs", "tests/big/main.rs", "tests/big/helper.rs"):
        file = tmp_path / rel
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text("")
    base = ["test", "--color=never"]
    assert _started(tmp_path, monkeypatch, path="tests/a.rs")[0] == [*base, "--test", "a"]
    assert _started(tmp_path, monkeypatch, path="tests/big/main.rs")[0] == [*base, "--test", "big"]
    assert _started(tmp_path, monkeypatch, path="tests")[0] == [*base, "--test", "*"]
    assert _started(tmp_path, monkeypatch, path="parser::adds")[0] == [*base, "parser::adds"]
    assert _started(tmp_path, monkeypatch, path=str(tmp_path))[0] == base
    for rel in ("src/lib.rs", "src", "tests/big/helper.rs"):
        argv, refused = _started(tmp_path, monkeypatch, path=rel)
        assert argv is None and not refused.ok and "by its path" in refused.output


@pytest.mark.parametrize("command, output, state", [
    ("go test ./...", _output("go", NONE), None), ("cargo test tests/a.rs", _output("cargo", NONE, 1), None),
    ("mvn -B test", _output("maven", NONE), None), ("mvn test", _output("maven", FAILED), "failed"),
    ("./gradlew test", _output("gradle", RAN), "passed"), ("go test ./...", _output("go", RAN), "passed"),
])
def test_a_typed_test_command_is_read_the_same_way(tmp_path, monkeypatch, command, output, state):
    _tools(monkeypatch, output)
    reports = tmp_path / "build" / "test-results" / "test"            # what Gradle leaves beside its output
    (reports / "binary").mkdir(parents=True)
    (reports / "binary" / "output-events.bin").write_text("")
    (reports / "TEST-p.ATest.xml").write_text('<testsuite name="p.ATest" tests="1" skipped="0">')
    result = shell.tool_run_shell(tmp_path, command)
    run = read_test_run("run_shell", command, result)
    assert result.ok and (run["state"] if run else None) == state
    assert ("<note>" in result.output) == (state != "passed")


# --------------------------------------------------------------------------- #
#  The agent: the record of a run and the check before "done"                   #
# --------------------------------------------------------------------------- #

def _write(name="a.go"):
    return _xml("write_file", path=name, content="package x\n")


def _session(tmp_path, monkeypatch, replies, outputs, typed_verify=None, **kwargs):
    """Run a task whose test commands answer *outputs*, ``(exit code, text)``
    in turn, the last one repeating."""
    (tmp_path / "go.mod").write_text("module x\n")
    left = list(outputs)

    def run(argv, cwd, **_):
        code, text = left.pop(0) if len(left) > 1 else left[0]
        return SubprocessResult(ok=code == 0, returncode=code, stdout=text, stderr="")
    monkeypatch.setattr(shell, "run_subprocess", run)
    monkeypatch.setattr(verify, "run_subprocess", run)
    monkeypatch.setattr(shell, "resolve_tool", lambda name, project=None: f"/bin/{name}")
    events: list = []
    backend = _Backend(replies)
    agent = _agent(tmp_path, backend, on_event=events.append, **kwargs)
    agent._verify_refusal = lambda *a, **k: None
    agent.typed_verify = typed_verify
    return agent, agent.run_task("write a.go"), backend, events


_NO_GO_TESTS, _GO_PASSED = (0, _output("go", NONE)), (0, _output("go", RAN))


@pytest.fixture
def go_command(monkeypatch):
    """The check before "done" is ``go test ./...`` for a program that exists."""
    monkeypatch.setattr(verify, "_missing_program", lambda command, cwd: None)
    return ["/bin/go", "test", "./..."]


def test_an_empty_check_ends_the_task_well_and_says_nothing_was_tested(
        tmp_path, monkeypatch, go_command):
    agent, answer, backend, events = _session(
        tmp_path, monkeypatch, [_write(), "Done."], [_NO_GO_TESTS], verify_cmd=go_command,
        self_verify=True)
    assert agent.last_run_ok and len(backend.calls) == 2
    assert agent.last_verify_state == "inconclusive"
    assert agent.untested_files() == ["a.go"]
    assert answer.count("[not tested:") == 1 and "go found no test files" in answer
    assert not any("verification passed" in str(e) for e in events)


def test_a_check_with_tests_still_passes(tmp_path, monkeypatch, go_command):
    agent, answer, _, events = _session(
        tmp_path, monkeypatch, [_write(), "Done."], [_GO_PASSED], verify_cmd=go_command)
    assert agent.last_verify_state == "passed" and agent.untested_files() == []
    assert "[not tested:" not in answer
    assert any("verification passed" in str(e) for e in events)


def test_the_check_after_an_empty_one_counts_again(tmp_path, monkeypatch, go_command):
    agent, _, _, _ = _session(
        tmp_path, monkeypatch, [_write(), "Done."], [_NO_GO_TESTS, _GO_PASSED],
        verify_cmd=go_command)
    agent.backend = _Backend([_write("b.go"), "Done."])
    agent.run_task("write b.go")
    assert agent.last_verify_state == "passed" and agent.untested_files() == []


def test_a_later_check_that_passes_takes_the_sentence_back(tmp_path, monkeypatch, go_command):
    agent, answer, _, _ = _session(
        tmp_path, monkeypatch,
        [_write(), _write("a_test.go"), "Done."], [_NO_GO_TESTS, _GO_PASSED],
        verify_cmd=go_command)
    assert "[not tested:" in answer
    agent.backend = _Backend([_write("c.go"), "Done."])
    later = agent.run_task("write c.go")
    assert "[not tested:" not in later and "verify: passed" in later


def test_the_next_task_is_not_asked_about_files_an_empty_check_saw(
        tmp_path, monkeypatch, go_command):
    agent, _, _, _ = _session(
        tmp_path, monkeypatch, [_write(), "Done."], [_NO_GO_TESTS], verify_cmd=go_command,
        self_verify=True)
    agent.backend = _Backend(["It is an empty Go file."])
    agent.run_task("what does a.go do?")
    assert "[self-verification]" not in str(agent.backend.calls)
    assert agent.untested_files() == ["a.go"]


def test_failures_the_build_lets_pass_are_named_after_the_check(tmp_path, monkeypatch, go_command):
    failing = _output("maven", FAILED)
    agent, answer, _, _ = _session(
        tmp_path, monkeypatch, [_write(), "All tests pass."], [(0, failing)],
        verify_cmd=["/bin/mvn", "-B", "test"])
    assert not agent.last_run_ok and "[tests fail: /bin/mvn -B test (the project's build lets" in answer


def test_a_check_the_person_typed_keeps_its_exit_code(tmp_path, monkeypatch, go_command):
    agent, answer, _, _ = _session(
        tmp_path, monkeypatch, [_write(), "Done."], [_NO_GO_TESTS], verify_cmd=go_command,
        typed_verify=go_command)
    assert agent.last_verify_state == "passed" and agent.last_run_ok
    assert agent.untested_files() == ["a.go"] and "[not tested:" in answer


def test_an_empty_run_does_not_wipe_out_a_failure(tmp_path, monkeypatch):
    agent, answer, _, _ = _session(
        tmp_path, monkeypatch,
        [_write(), _xml("run_tests"), _xml("run_tests", extra_args="-run Typo"),
         "All tests pass."],
        [(1, "--- FAIL: TestA\nFAIL\tx\t0.1s\nFAIL\n"), (0, _output("go", NONE, 1))])
    assert not agent.last_run_ok and "[tests fail: " in answer


def test_an_empty_run_does_not_wipe_out_a_pass(tmp_path, monkeypatch):
    agent, answer, _, _ = _session(
        tmp_path, monkeypatch,
        [_write(), _xml("run_tests"), _xml("run_tests", extra_args="-run Typo"), "Done."],
        [_GO_PASSED, (0, _output("go", NONE, 1))])
    assert agent.last_run_ok and "last test run: passed" in answer
    assert agent.untested_files() == []


def test_an_empty_typed_command_leaves_the_file_untested(tmp_path, monkeypatch):
    agent, answer, _, _ = _session(
        tmp_path, monkeypatch,
        [_write(), _xml("run_shell", command="go test ./..."), "Done."], [_NO_GO_TESTS])
    assert agent.untested_files() == ["a.go"] and "last test run" not in answer


def test_a_goal_command_without_tests_is_met_and_says_so(tmp_path, monkeypatch):
    from localm.plugins.coder.cli import goal
    monkeypatch.setattr("localm.plugins.coder.cli._run_verify",
                        lambda *a: verify.VerifyOutcome(0, _output("go", NONE)))

    said = []
    monkeypatch.setattr(goal, "print_warning", said.append)
    met, _ = goal._run_goal_loop(MagicMock(), "x", "go test ./...", 1, tmp_path)
    assert met and any("no test ran: go found no test files" in s for s in said)
