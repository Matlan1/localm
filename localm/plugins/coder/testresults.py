# SPDX-License-Identifier: AGPL-3.0-or-later
"""What the output of a test program that ended with exit code 0 says about the
tests: whether any ran.

:func:`test_program` names the program of a command, :func:`read_tests` reads
its output. A reader answers ``none`` only when the output states it; anything
it cannot follow is ``unread``.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path, PurePath
from typing import Optional, Union

from .data_guard import near_path, walk_near
from . import languages

RAN = "ran"          # at least one test ran, now or in an unchanged earlier run
NONE = "none"        # no test ran
FAILED = "failed"    # tests failed although the program ended with exit code 0
UNREAD = "unread"    # the output does not tell
UNSURE = "unsure"    # the output casts doubt on the exit code 0
STOPPED = "stopped"    # an error ended the run before a test ran
NOT_BUILT = "not built"    # the code does not compile
SKIPPED = "every test was skipped"
NO_SCRIPT = "package.json has no test script yet"

_ALLOWED = "the project's build lets failing tests pass"
# What a state says about a run with exit code 0, before its reason.
SAID = {NONE: "no test ran", FAILED: "tests failed", UNSURE: "that does not show that all tests passed"}

# Environment variables that make dotnet print its test summary in English.
ENGLISH_OUTPUT = {"DOTNET_CLI_UI_LANGUAGE": "en", "VSLANG": "1033"}

_ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
# Program -> the test tool it starts, for the tools whose commands are known here.
_PROGRAMS = {program: tool for tool in languages.TEST_TOOLS if tool.asks for program in tool.programs}
_TYPED = re.compile(
    r"^(?:\"[^\"]*[/\\]|'[^']*[/\\]|[\"']?(?:[^\s\"']*[/\\])?)(?P<name>" + "|".join(_PROGRAMS) + ")"
    r"(?:\.exe|\.cmd|\.bat|\.phar)?[\"']?(?=\s|$)(?P<rest>.*)$", re.IGNORECASE)


def test_program(command: Union[list, tuple, str, None]) -> Optional[str]:
    """The test tool (``TestTool.called`` in ``languages/testtools.py``: ``go``,
    ``maven``, ``ctest``, ``js`` for npm and yarn ...) whose tests *command*, an
    argument list or a typed command line, runs; None for any other command. Of
    a line joined with ``&&`` the last part counts. What php, ruby and ``bundle exec`` start counts as the program."""
    from .testcalls import INTERPRETERS, _name, started
    if isinstance(command, (list, tuple)) and len(command) > 1:      # the start lines of LocaLM itself
        program = _name(str(command[0]))
        if program == "bash" and _name(str(command[1])) == "bats":
            return "bats"
        if program in ("pwsh", "powershell") and any(str(word).startswith("& { [CmdletBinding()] param(") and "Invoke-Pester" in str(word) for word in command):
            return "pester"
    last = command if isinstance(command, (list, tuple)) else str(command or "").split("&&")[-1].split()
    return called(started(command or "", INTERPRETERS) if last and _name(str(last[0])) in INTERPRETERS else command)


def judged_by(command: Union[list, tuple, str, None]) -> Optional[str]:
    """:func:`test_program`, and ``pester`` for a typed line in which Pester runs anywhere, also behind other commands, a
    shell or a pipe: its exit code says nothing about its tests, so its output is read."""
    from .testcalls import _name, runs_pester
    program = test_program(command)
    if program is None and command and (isinstance(command, str) or _name(str(command[0])) in ("powershell", "pwsh")):
        return "pester" if runs_pester(command if isinstance(command, str) else " ".join(map(str, command))) else None
    return program


def called(command: Union[list, tuple, str, None]) -> Optional[str]:
    """:func:`test_program` for the program *command* itself starts with."""
    if isinstance(command, (list, tuple)):
        if not command:
            return None
        name = PurePath(str(command[0]).replace("\\", "/")).name.lower()
        name, words = re.sub(r"\.(?:exe|cmd|bat|phar)$", "", name), [str(a) for a in command[1:]]
    else:
        match = _TYPED.match(str(command or "").split("&&")[-1].strip())
        if match is None:
            return None
        name, words = match.group("name").lower(), match.group("rest").split()
    tool = _PROGRAMS.get(name)
    if tool is None:
        return None
    if tool.asks == "own":
        asked = _OWN[tool.name](name, words)
    else:
        named = [w for w in words if w[:1] not in "-+"]
        asked = tool.asks == "name" or named[:1] == ["test"] or tool.name == "cargo" and (
            named[:1] == ["t"] or named[:2] == ["nextest", "run"])
    return tool.called if asked else None


# Options of Maven and Gradle whose next word is a name, not a goal or task to run.
_TAKES_A_NAME = frozenset({"-x", "--exclude-task", "--task", "-pl", "--projects", "-f",
                           "--file", "-P", "-p", "--project-dir"})
_MAVEN_TEST = re.compile(r"^(?:[\w.:-]+:)?test$")
# Gradle tasks with "test" in their name that only build, package, install or analyse:
# a verb with more behind it than "Test", a code analyser, or a build product.
_GRADLE_BUILDS = (r"(?:compile|javaPreCompile|process|assemble|install|uninstall|package|generate|"
                  r"merge|bundle|pre|check|link|strip|dex|map|write|validate|create|sign|transform)"
                  r"(?!Test$|\w*ScreenshotTest$)[A-Z]\w*"
                  r"|(?:pmd|checkstyle|spotbugs|detekt|lint|ktlint|hilt|kapt|ksp)[A-Z]\w*"
                  r"|test(?:Classes|Fixtures\w*)|\w*(?:Classes|Jar|Resources|Metadata)")
_GRADLE_NAME = rf"(?!(?:{_GRADLE_BUILDS})$)(?:test|allTests|test[A-Z]\w*UnitTest|\w*[a-z0-9]Test)"
_GRADLE_TEST = re.compile(rf"^(?:[\w.:-]*:)?{_GRADLE_NAME}$")


def _asks_maven(name: str, words: list[str]) -> bool:
    return any(map(_MAVEN_TEST.search, _goals(words)))


def _asks_gradle(name: str, words: list[str]) -> bool:
    return any(map(_GRADLE_TEST.search, _goals(words)))


def _goals(words: list[str]) -> list[str]:
    """*words* without the names that belong to an option."""
    return [w for i, w in enumerate(words) if not i or words[i - 1] not in _TAKES_A_NAME]


def _asks_js(name: str, words: list[str]) -> bool:
    """The project's ``test`` script, or bun's own test runner."""
    return words[:1] == ["test"] or words[:2] == ["run", "test"] or name == "npm" and words[:1] in (["t"], ["tst"])


def _asks_make(name: str, words: list[str]) -> bool:
    from .testcalls import _make_runner
    return _make_runner(name, words) is not None


def _asks_ruby(name: str, words: list[str]) -> bool:
    """A test task of rake or Rails, or a program that runs nothing but tests."""
    return name not in ("rake", "rails") or any(re.fullmatch(r"(?:tests?|specs?)(?::(?!prepare|load)[\w:-]+)?|t", word) for word in (
        words[:1] if name == "rails" else words)) and not any(
            name == "rake" and re.match(r"-A?[nTDWP]|--(?:dry-run|tasks|describe|where|prereqs)", word) for word in words)


def _asks_pest(name: str, words: list[str]) -> bool:
    """Pest itself, or the test command of Laravel, also through Sail."""
    return name == "pest" or words[:1] == ["test"]


def _asks_composer(name: str, words: list[str]) -> bool:
    """The ``test`` script of composer.json, or one named like it."""
    named = [word for at, word in enumerate(words) if not word.startswith("-") and (not at or words[at - 1] not in ("-d", "--working-dir"))]
    return bool(re.match(r"tests?(?:$|[:._-])", next(iter(named[1:] if named[:1] in (["run"], ["run-script"]) else named), "")))


_OWN = {"minitest": _asks_ruby, "pest": _asks_pest, "composer": _asks_composer, "maven": _asks_maven, "gradle": _asks_gradle, "js": _asks_js, "make": _asks_make,
        "deno": lambda name, words: words[:1] == ["test"] or words[:2] == ["task", "test"]}
_BY_NAME = {tool.called: tool for tool in languages.TEST_TOOLS}
# The tools whose output can be that of any other.
ANY_TOOL = ("js", "make", "composer")


def narrows(program: Optional[str], extra_args: str) -> bool:
    """True when *extra_args* limits a run of *program* to some of its tests: a
    filter option, or for cargo and meson a test's name."""
    from .tools.shell import extra_words
    tool, words = _BY_NAME.get(program or ""), extra_words(extra_args)
    values = tool.value_options if tool else None
    option = re.compile(rf"(?:{tool.picks if tool and tool.picks else '(?!)'})(?:=|$)")
    return any(option.match(w) or (values is not None and not w.startswith("-")
                                   and (not i or words[i - 1] not in values))
               for i, w in enumerate(words))


def _go(text: str) -> tuple[str, str]:
    if text.startswith('{"'):                                                      # go test -json: the lines it holds
        try:
            text = "".join(json.loads(said) for said in re.findall(
                r'"Output":("(?:[^"\\\x00-\x1f]|\\(?:["\\/bfnrt]|u[0-9A-Fa-f]{4}))*")\}$', text, re.M))
        except (ValueError, RecursionError):
            return UNREAD, ""
    if re.search(r"^\s*--- SKIP: ", text, re.M) and not re.search(r"^\s*--- (?:PASS|FAIL): ", text, re.M):
        return NONE, SKIPPED
    lines = re.findall(r"^(?:ok[ \t]|\?[ \t]).*$", text, re.M)
    if any(ln.startswith("ok") and "[no tests to run]" not in ln for ln in lines):
        return RAN, ""
    if any("[no tests to run]" in ln for ln in lines):
        return NONE, "go found no test that matches"
    if lines or re.search(r"^[ \t]+\S+[ \t]+coverage: 0\.0% of statements[ \t]*$", text, re.M):
        return NONE, "go found no test files"
    return UNREAD, ""


def _cargo(text: str) -> tuple[str, str]:
    results = re.findall(r"^test result: \w+\. (\d+) passed; (\d+) failed; (\d+) ignored; "
                         r"\d+ measured; (\d+) filtered out", text, re.M)
    if len(re.findall(r"^running \d+ tests?$", text, re.M)) > len(re.findall(r"^test result: ", text, re.M)) and "bytes not kept" not in text:
        return UNSURE, "a test program ended before its tests were finished"
    if sum(int(r[0]) for r in results):
        return RAN, ""
    if not results and re.search(r"^[ \t]+Executable[ \t]", text, re.M):
        return NONE, "cargo only built the tests"
    started = len(re.findall(r"^[ \t]+(?:Running|Doc-tests)[ \t]", text, re.M))
    if not results or not started or started > len(results):
        return UNREAD, ""
    if sum(int(r[3]) for r in results):
        return NONE, "cargo found no test with that name"
    return NONE, ("all tests are marked as ignored" if sum(int(r[2]) for r in results)
                  else "cargo found no tests")


# Maven's line for a plugin that runs: --- plugin:version:goal (id) @ project ---
_MAVEN_STEP = re.compile(r"--- ([\w.-]+):[\w.-]+:([\w.-]+) \(((?:(?!--- )[^)\n])*)\) @ ")
# Goals with "test" in their name or id that only prepare or package.
_MAVEN_BUILDS = re.compile(r"compile|resource|source|jar|generate|stubs|javadoc|report|check|prepare",
                           re.IGNORECASE)


def _maven_other_tests(text: str) -> bool:
    """True when a plugin other than Surefire and Failsafe may have run tests:
    its goal or id speaks of tests, or it starts a program."""
    for plugin, goal, name in _MAVEN_STEP.findall(text):
        if re.search(r"surefire|failsafe", plugin) or _MAVEN_BUILDS.search(goal):
            continue
        if "test" in f"{goal} {name}".lower() or re.search(r"exec|antrun", plugin):
            return True
    return re.search(r"Running '[^'\n]*test", text) is not None


def _maven(text: str) -> tuple[str, str]:
    totals = [tuple(map(int, m)) for m in re.findall(
        r"Tests run: (\d+), Failures: (\d+), Errors: (\d+), Skipped: (\d+)"
        r"(?:, Flakes: \d+)?[ \t]*$", text, re.M)]
    if any(failures or errors for _, failures, errors, _ in totals):
        return FAILED, _ALLOWED
    if any(run > skipped for run, _, _, skipped in totals):
        return RAN, ""
    if _maven_other_tests(text):
        return UNREAD, ""
    if totals:
        return NONE, "Maven found no test that matches, or skipped them all"
    if "Tests are skipped." in text:
        return NONE, "the project's build skips the tests"
    if "No tests to run." in text or "BUILD SUCCESS" in text and re.search(r"--- \S*surefire\S*:test \(", text):
        return NONE, "Maven found no tests"
    return UNREAD, ""


def _gradle(text: str) -> tuple[str, str]:
    if "There were failing tests" in text:
        return FAILED, _ALLOWED
    tasks = re.findall(r"^> Task (:(?:[^\n]*:)?)(\w+)"
                       r"(?: (UP-TO-DATE|FROM-CACHE|NO-SOURCE|SKIPPED|FAILED))?[ \t]*$", text, re.M)
    # Android's plain "test" task only starts the test<Variant>UnitTest tasks of its project.
    android = {project for project, name, _ in tasks if re.fullmatch(r"test\w+UnitTest", name)}
    tasks = [t for t in tasks if "test" in t[1].lower() and not re.fullmatch(_GRADLE_BUILDS, t[1])
             and not (t[1] == "test" and t[0] in android) and t[1] != "allTests"]
    busy = [name for _, name, state in tasks if state not in ("NO-SOURCE", "SKIPPED")]
    if any(re.fullmatch(_GRADLE_NAME, name) for name in busy):
        return RAN, ""
    if tasks and not busy:
        return NONE, "Gradle found no test sources, or its test task is switched off"
    return UNREAD, ""


_GRADLE_SUITE = re.compile(r'<testsuite [^<>]*?\btests="(\d+)" skipped="(\d+)"')


def _result_folders(cwd: Path, task: str) -> list[Path]:
    """The ``test-results/<task>/binary`` folders up to six folders below *cwd*."""
    found = []
    for top, folders, _ in walk_near(cwd):
        if os.path.basename(top) == "test-results" and task in folders and near_path(os.path.join(top, task, "binary")).is_dir():
            found.append(Path(top, task, "binary"))
        deep = len(Path(top).relative_to(cwd).parts) >= 6
        folders[:] = [] if deep else [name for name in folders if name not in (".git", "node_modules", "src")]
    return found


def _gradle_reports(text: str, cwd: Path, named: bool) -> tuple[str, str]:
    """:func:`_read_reports`, and ``unsure`` when a report is gone or cannot be opened."""
    try:
        return _read_reports(text, cwd, named)
    except OSError:
        return UNSURE, "Gradle shows no report of the tests"


def _read_reports(text: str, cwd: Path, named: bool) -> tuple[str, str]:
    """What the reports of the test tasks in *text* say, which Gradle itself does not print: ``ran``, ``none`` when no
    test ran, ``unsure`` without reports. A report older than the last run of its task is not read. *named* is True when
    the run was limited to some tests."""
    from .testrunners import gradle_projects
    folders = {project: folder for folder, project in (gradle_projects(cwd) or {}).items()}
    counts, there = [], False
    for project, name in re.findall(r"^> Task (:(?:[^\n:]*:)*)(\w+)(?: UP-TO-DATE| FROM-CACHE)?[ \t]*$", text, re.M):
        if not re.fullmatch(_GRADLE_NAME, name) or name == "allTests":
            continue
        module = cwd / (folders.get(project[:-1]) or project.strip(":").replace(":", "/"))
        runs = [run for deep in ("*", "*/*") for run in module.glob(f"{deep}/test-results/{name}/binary") if any(run.iterdir())]
        runs = runs or [run for run in _result_folders(cwd, name) if any(run.iterdir()) and (       # a build folder elsewhere
            module == cwd or module.name in (cwd.name, *run.relative_to(cwd).parts))]
        if not runs and not re.fullmatch(r"test|jvmTest|test\w+UnitTest", name):        # its reports lie elsewhere
            return RAN, ""
        there = there or bool(runs)
        for run in runs:
            began = min(file.stat().st_mtime for file in run.iterdir())
            for file in run.parent.glob("*.xml"):
                if file.stat().st_mtime >= began - 2:
                    with file.open(encoding="utf-8", errors="replace") as report:
                        counts += [tuple(map(int, found)) for found in _GRADLE_SUITE.findall(report.read(4000))[:1]]
    if any(tests > skipped for tests, skipped in counts):
        return RAN, ""
    if counts:
        return NONE, SKIPPED
    return (NONE, "Gradle found no test that matches") if there and named else (UNSURE, "Gradle shows no report of the tests")


# "Failed!  - Failed: 1, Passed: 1, Skipped: 0, Total: 2, Duration: 6 ms - x.dll", in the language of the tool.
_DOTNET_TOTAL = re.compile(r"^[ \t]*\S+![ \t]+[-:] [^:,\n]+: +(\d+), [^:,\n]+: +(\d+), [^:,\n]+: +\d+, [^:,\n]+: +\d+\b", re.M)


def _dotnet(text: str) -> tuple[str, str]:
    counts = [tuple(map(int, m)) for m in _DOTNET_TOTAL.findall(text)]
    if any(failed for failed, _ in counts) or re.search(r"^(?:Test run summary:|Total tests:).*\n(?:.*\n){0,6}? *(?i:failed): *[1-9]", text, re.M):
        return FAILED, _ALLOWED
    if any(passed for _, passed in counts) or re.search(
            r"^[ \t]*(?:Passed|Failed|succeeded|failed): *[1-9]\d*[ \t]*$", text, re.M):
        return RAN, ""
    if counts or re.search(r"^Test run summary: Zero tests ran\n(?:.*\n){1,4}? *skipped: [1-9]", text, re.M):
        return NONE, "dotnet skipped every test"
    if "Test run summary: Zero tests ran" in text:
        return NONE, "dotnet found no test that matches"
    if "No test matches the given testcase filter" in text:
        return NONE, "dotnet found no test that matches the filter"
    if "No test is available in" in text:
        return NONE, "dotnet found no tests"
    # The words of the output, without paths, file names, "project -> file" lines and the command.
    said = {word.strip(":'\"(),").lower() for line in text.split("\n") if " -> " not in line and "dotnet test" not in line
            for word in line.split() if not any(c in word for c in "\\/.")}
    if not said & {"test", "tests"} and re.search(
            r"Determining projects to restore|up-to-date for restore", text):
        return NONE, "the project has no test library"
    # A started run ends with its counts, in every language: "Total tests: 2" and "  Passed: 2", or one line.
    if ".NETCoreApp,Version=" in text and not re.search(r"^\S[^:\n]*: \d+[ \t]*\n +\S[^:\n]*: \d+", text, re.M):
        return UNSURE, "dotnet shows no count of tests"
    return UNREAD, ""


def _meson(text: str) -> tuple[str, str]:
    if any(int(n) for n in re.findall(r"^(?:Ok|Expected Fail):\s+(\d+)", text, re.M)):
        return RAN, ""
    if re.search(r"No (?:suitable )?tests defined\.", text):
        return NONE, "meson found no tests"
    if re.search(r"^Skipped:\s+[1-9]", text, re.M):
        return NONE, "meson skipped every test"
    return UNREAD, ""


# "ok | 2 passed (1 step) | 0 failed | 1 ignored | 3 filtered out (5ms)"
_DENO_TOTAL = re.compile(r"^(?:ok|FAILED) \| (\d+) passed(?: \([^)]*\))? \| (\d+) failed(.*)$", re.M)


def _deno(text: str) -> tuple[str, str]:
    totals = _DENO_TOTAL.findall(text)
    passed, failed = (sum(int(total[i]) for total in totals) for i in (0, 1))
    if failed:
        return FAILED, _ALLOWED
    if passed or not totals:
        return RAN if passed else UNREAD, ""
    return NONE, SKIPPED if any(" ignored" in rest for *_, rest in totals) else "deno found no test that matches"


def _ctest(text: str) -> tuple[str, str]:
    if "No tests were found" in text:
        return NONE, "ctest found no tests"
    total = re.search(r"tests passed(?:, \d+ tests failed)? out of (\d+)", text)
    if total is None:
        return UNREAD, ""
    skipped = len(re.findall(r"^[ \t]*\d+ - .* \(Skipped\)[ \t]*$", text, re.M))
    return (RAN, "") if int(total.group(1)) > skipped else (NONE, "ctest skipped every test")


# Signs that a test ran and passed, whichever tool ran it: a count before the word, and a word before the count.
# Each alternative begins with fixed characters, so that a long output is searched quickly.
_RAN_COUNT = re.compile(
    r"[1-9](?<!\w.)\d* (?i:pass(?:ed|ing|es)?|succeeded|specs?(?!.*pending)|assertions?"
    r"|tests? (?:passed|ran|run|completed?))\b")
_RAN_WORD = re.compile(
    r"[pPsSeE](?<!\w.)(?i:(?<=p)ass(?:ed)?(?:[ \t]*\]|:)?[ \t]+[1-9]|(?<=e)xecuted [1-9]"
    r"|(?<=s)ucc(?:eeded|ess|essful)(?:[ \t]*\]|:)?[ \t]+[1-9])")
_RAN_LINE = re.compile(r"^(?:[ \t]*(?:PASS\b|Ran [1-9](?!\d* tests? across ))|All tests (?:passed|successful)\b)", re.M | re.IGNORECASE)
# A result line of the Test Anything Protocol, and one of a test that ran.
_TAP_LINE = re.compile(r"^[ \t]*(?:not )?ok \d+\b.*$", re.M)
_TAP_RAN = re.compile(r"^[ \t]*(?:not )?ok [1-9]\d*\b(?!.*#[ \t]*(?:SKIP|TODO))", re.M | re.IGNORECASE)
_PASS_0 = re.compile(r"^\S{1,4} pass[ \t]+0[ \t]*$", re.M)
# Result lines that count failed tests and name their tool, or stand in its own summary.
_FAILED_LINE = re.compile(
    r"^[ \t]*(?:not ok \d+\b(?!.*#[ \t]*(?:SKIP|TODO))|\[  FAILED  \] [1-9]\d* tests?, listed below"
    r"|\d+ specs?, [1-9]\d* failure|\d+ Tests [1-9]\d* Failures|(?:Test Suites:|Test Files|Tests:?)[ \t]+[1-9]\d* failed)"
    r"|^Ok: +\d+ *\n(?:[A-Z][a-zA-Z ]*: +\d+ *\n){0,5}(?:Fail|Unexpected Pass|Timeout): +[1-9]"
    r"|^Total tests: \d+\s*\n(?: *(?:Passed|Skipped): +\d+ *\n){0,2} *Failed: +[1-9]"
    r"|^# PASS: +\d+ *\n(?:# [A-Z]+: +\d+ *\n){0,4}# (?:FAIL|XPASS|ERROR): +[1-9]"
    r"|^(\S{1,4}) pass[ \t]+\d+[ \t]*\n\1 fail[ \t]+[1-9]"
    r"|^[ \t]*\d+ pass\n(?:[ \t]*\d+ (?:skip|todo)\n)*[ \t]*[1-9]\d* fail$"
    r"|^[ \t]*\d+ passing\b.*\n(?:[ \t]*\d+ pending[ \t]*\n)?[ \t]*[1-9]\d* failing\b"
    r"|^[ \t]*[1-9]\d* failed[ \t]*\n(?: {4}\S.*\u203a |(?:(?: {4}|[ \t]*\d+ (?:flaky|skipped|interrupted|did not run)).*\n)"
    r"{0,50}[ \t]*\d+ passed \([\d.]+(?:ms|[smh])\))", re.M)
_FAILED_COUNT = re.compile(
    r"test cases: +\d+ \| +(?:\d+ passed \| +)?[1-9]\d* failed"
    r"|%: Checks: \d+, (?:Failures: [1-9]|Failures: 0, Errors: [1-9])"
    r"|Failed: +[1-9]\d*, Passed:"
    r"|Executed \d+ of \d+ \([1-9]\d* FAILED\)"
    r"|tests passed, [1-9]\d* tests failed out of|\"(?:numFailedTests|failures)\": ?[1-9]")
# Lines about a failure that any program may print: they count only without a total line of passed tests.
_LOOSE_LINE = re.compile(r"^[ \t]*(?:[1-9]\d* (?:tests? failed|failing)|\S{1,4} fail[ \t]+[1-9]\d*|FAIL)[ \t]*$", re.M)
# Total lines that count no test at all.
_ZERO_LINE = re.compile(
    r"^(?:\[=+\] 0 tests from 0 test|=* ?no tests ran in |0 Tests 0 Failures|# tests[ \t]+0[ \t]*$"
    r"|# PASS:[ \t]+0[ \t]*$|Ran 0 tests in )", re.M)
# The total lines of pytest and unittest for a run in which every test was skipped.
_ALL_SKIPPED = re.compile(
    r"^=* ?(?:\d+ (?:deselected|warnings?), )*[1-9]\d* skipped(?:, \d+ (?:deselected|warnings?))* in [\d.]+s"
    r"|^Ran (\d+) tests? in .*\n+OK \(skipped=\1\)", re.M)
# A line of a program's log that begins like pytest's line for a failed test.
_LOG_LINE = re.compile(r"^ERROR (?!\S*\.py::)\S+::.*$", re.M)
_CHECK_MARK = re.compile(r"^[ \t]*[\u2713\u2714\u221a\u2715\u2716\u00d7]", re.M)
# The words of jest, vitest, mocha, node --test and bun for a run without tests, without a test file, and for skipped tests.
_JS_NONE = re.compile(
    r"^No tests? (?:files? )?found\b|^[ \t]*0 pass(?:ing\b|$)|^\S{1,4} pass 0[ \t]*$"
    r"|^[ \t]*Tests:?[ \t]+(?:[1-9]\d* (?:skipped|todo)(?:, | \| |[ \t]+))+(?:\d+ total|\(\d+\))", re.M)
# What the test script prints that npm init writes.
_NPM_STUB = re.compile(r"^Error: no test specified[ \t]*$", re.M)
_JS_NO_FILES = re.compile(r"^(?:Error: )?No tests? (?:files? )?found\b|^error: regex \".*\" matched 0 tests|\ACould not find '[^'\n]*'\s*\Z", re.M)
_JS_SKIPPED = re.compile(r"^[ \t]*[1-9]\d* (?:pending\b|skip$)|^\S{1,4} (?:skipped|todo) [1-9]|^[ \t]*Tests:?[ \t]", re.M)


def _by_any_tool(text: str) -> tuple[str, str]:
    """What the output of a program that starts other test tools says, by the
    readers of all of them. ``unsure`` when a tool says that it ran nothing and
    no other shows a test that ran."""
    from .testcalls import PASSED, RED, verdict
    others = _TAP_LINE.sub("", text)
    found = [reader(others) for name, reader in _READERS.items()
             if name not in ANY_TOOL and (name != "dotnet" or "dotnet test" in text)]
    said = verdict(_LOOSE_LINE.sub("", _LOG_LINE.sub("", text)))
    ran = any(state == RAN for state, _ in found)
    if any(state == FAILED for state, _ in found) or _FAILED_LINE.search(text) or _FAILED_COUNT.search(text) or said == RED or (
            _LOOSE_LINE.search(text) and said != PASSED and not ran):
        return FAILED, _ALLOWED
    if ran or any(sign.search(text) for sign in (_RAN_COUNT, _RAN_WORD, _RAN_LINE)) or (
            _TAP_RAN.search(text) and not _PASS_0.search(text)):
        return RAN, ""
    if _JS_NONE.search(text) or _ZERO_LINE.search(text) or _ALL_SKIPPED.search(text) or any(state in (NONE, UNSURE) for state, _ in found):
        return UNSURE, "a tool in the output says that it ran no tests"
    return UNREAD, ""


def _js(text: str) -> tuple[str, str]:
    said = _by_any_tool(text)
    if said[0] == UNREAD and _NPM_STUB.search(text):
        return NONE, NO_SCRIPT
    # The lines with which npm, pnpm and yarn show the script they start.
    scripts = re.findall(r"^[>$] .*$", text, re.M)
    if said[0] != UNSURE or not _JS_NONE.search(text) or _CHECK_MARK.search(text) or _TAP_RAN.search(
            text) or len(scripts) > 2 or any(re.search(r"&&|[;|]", script) for script in scripts):
        return said
    return NONE, (SKIPPED if _JS_SKIPPED.search(text) else "the test script found no tests")


# make's line for a command that failed and is allowed to, but for the target clean, and what shows a failed test beside it.
_MAKE_IGNORED = re.compile(
    r"^\S*make(?:\.exe)?(?:\[\d+\])?: (?!.*clean\]).*\(ignored\)[ \t]*$", re.M | re.IGNORECASE)
_MAKE_FAILED = re.compile(
    r"^(?>\S*?make)(?>.*?(?:Error 13[2-9]|core dumped|Segmentation fault|Aborted|Bus error|Illegal instruction|Floating point))"
    r".*\(ignored\)|^[ \t]*FAIL(?:ED)?\b", re.M)
# make's lines for a target that needed no work, the second for the target of the tests.
_MAKE_IDLE = re.compile(
    r"\S*make(?:\.exe)?(?:\[\d+\])?: (?:Nothing to be done for [`']|[`'][^'\n]*' is up to date\.)", re.IGNORECASE)
_MAKE_NO_TESTS = re.compile(
    r"^\S*make(?:\.exe)?(\[\d+\])?: (?:Nothing to be done for )?[`'](?:tests?|check)'(?:\.$| is up to date\.)",
    re.M | re.IGNORECASE)
# Lines of make about itself: the folder it is in, and the command that starts another make.
_MAKE_ITSELF = re.compile(
    r"\S*make(?:\.exe)?(?:\[\d+\])?: (?:Entering|Leaving) directory |Making \S+ in \S+$"
    r"|(?:(?:for|cd) .*[\s;&(])?(?:\S*[/\\])?(?:g|mingw32-)?make(?:\.exe)?(?: |$)", re.IGNORECASE)
# Options of make, alone or joined (-Bn): it runs nothing, ends with 0 whatever happens, or says nothing.
_MAKE_RUNS_NOTHING = re.compile(
    r"-[bBdekpirRsSwL]*[nqtvh]\w*|--(?:dry-run|just-print|recon|question|touch|version|help)")
_MAKE_IGNORES = re.compile(r"-[bBdekprRsSwL]*i\w*|--ignore-errors")
_MAKE_SILENT = re.compile(r"-[bBdekpirRSwL]*s\w*|--silent|--quiet")


def _make(text: str) -> tuple[str, str]:
    said, ignored = _by_any_tool(text), _MAKE_IGNORED.search(text)
    if ignored and (said[0] == UNREAD or said[0] == RAN and _MAKE_FAILED.search(text)):
        return UNSURE, "make ignored a command that failed"
    idle = _MAKE_NO_TESTS.findall(text) if said[0] == UNREAD else []
    if "" in idle or idle and all(_MAKE_IDLE.match(ln) or _MAKE_ITSELF.match(ln)
                                  for ln in text.split("\n") if ln.strip()):
        return NONE, "make had nothing to do"
    return said


# node's line for a test that passed; a file in which no test matched has one too.
_NODE_PASSED = re.compile(r"^\s*(?:\u2714|ok \d+ -) (.+?)(?: \([\d.]+ms\))?$", re.M)


def read_run(command: Union[list, tuple, str], output: str, cwd: Optional[Path] = None) -> tuple[str, str]:
    """:func:`read_tests` for *command*, an argument list or a typed command line
    that ended with exit code 0 in the folder *cwd*; ``unsure`` too when an option of
    make takes the meaning from its exit code."""
    from .testcalls import RED, _MAKES, _WORD, _name, _split, all_skipped, runs_pester, started, verdict
    typed, command = command, started(command)
    program = test_program(command) or judged_by(typed)         # typed: what a starter such as timeout runs stays seen
    if why := _only_lists(program, command, cwd):
        return NONE, why
    state, why = read_tests(program, output)
    text = _ANSI.sub("", (output or "").replace("\r\n", "\n"))
    if program != "pester" and isinstance(typed, str) and runs_pester(typed) and verdict(text, "pester") == RED:
        return FAILED, _ALLOWED                     # Pester in front of another test run
    if program is None and (_JS_NONE.search(text) and _js(text)[0] == NONE or _ALL_SKIPPED.search(text) and all_skipped(text)):
        return NONE, SKIPPED if all_skipped(text) else _js(text)[1]
    if state in (RAN, UNREAD) and "--test-name-pattern" in str(command) and (names := _NODE_PASSED.findall(text)) and all(
            re.fullmatch(r"\S+\.[mc]?[jt]sx?", name) for name in names):
        return NONE, "node found no test that matches"
    if state == RAN and program == "gradle" and cwd is not None:
        return _gradle_reports(text, cwd, "--tests" in str(command))
    words = ([str(a) for a in command] if isinstance(command, (list, tuple))
             else _WORD.findall(_split(command)[0][-1]))
    if state not in (RAN, UNREAD) or not words or _name(words[0]) not in _MAKES - {"just"}:
        return state, why
    if any(map(_MAKE_RUNS_NOTHING.fullmatch, words)):
        return UNSURE, "with these options make runs nothing"
    if any(map(_MAKE_IGNORES.fullmatch, words)) and (state == UNREAD or _MAKE_IGNORED.search(output)):
        return UNSURE, "make was told to ignore errors"
    if any(map(_MAKE_SILENT.fullmatch, words)) and output.strip() in ("", "(no output)"):
        return UNSURE, "make printed nothing"
    return state, why


# For each build tool the line that says that the code does not compile, those of tests that ran, and of failed ones.
_NOT_BUILT = {
    "cargo": (re.compile(r"^error: could not compile `", re.M), re.compile(r"^test result: ", re.M), None),
    "go": (re.compile(r"^FAIL\t\S+ \[(?:build|setup) failed\]", re.M),
           re.compile(r"^(?:--- (?:FAIL|PASS): |ok[ \t]+\S+[ \t]+(?:[\d.]+s|\(cached\)))", re.M),
           re.compile(r"^--- FAIL: ", re.M)),
    "maven": (re.compile(r"^\[ERROR\] COMPILATION ERROR", re.M), re.compile(r"^\[\w+\] Tests run: [1-9]", re.M),
              re.compile(r"^\[ERROR\] Tests run: [1-9]", re.M)),
    "gradle": (re.compile(r"^> Task :(?=\S* FAILED$)\S*[cC]ompile", re.M),
               re.compile(r"^(?:> Task :\S*[tT]est|\d+ tests? completed, .*)$", re.M),
               re.compile(r"^\d+ tests? completed, [1-9]\d* failed", re.M)),
    # A line of MSBuild ends in the project file, unlike a compiler message that a test quotes.
    "dotnet": (re.compile(r": error (?:CS|FS|BC)\d+: (?:(?!: error (?:CS|FS|BC)\d)[^\n])*\.\w*proj(?:::(?:(?!\.\w*proj::)[^\]\n])*)?\][ \t]*$", re.M), _DOTNET_TOTAL,
               re.compile(r"^[ \t]*\S+![ \t]+[-:] [^:,\n]+: +[1-9]", re.M)),
}
# A part of a command line that only enters a folder or sets a variable.
_ENTERS_ONLY = re.compile(r"[\s(]*(?:cd|pushd|export|set)\s")
_GRADLE_NO_MATCH = re.compile(r"^(Execution failed for task .*)\n> No tests found for given includes", re.M)
_NO_MATCH = re.compile(r"No tests matching pattern (?:(?!No tests matching pattern ).)* were executed|^> No tests found for given includes"
                       r"|^> There are test sources present and .* did not discover any tests|^Test run summary: Zero tests ran", re.M)


# An option with which RSpec, Pest or PHPUnit name tests and run none.
_LISTS = re.compile(r"(?<!\S)--(?:dry-run|list-tests|list-tests-xml|list-suites|list-groups)\b")


def _only_lists(program: Optional[str], command: Union[list, tuple, str], cwd: Optional[Path]) -> str:
    """Why a run of the PHP or Ruby tests *program* by *command* in *cwd* runs no test, "" when nothing says so: an option of
    the command, of RSpec's own files and variable, of the options a Rakefile gives RSpec, or of the script composer starts."""
    from .testrunners import _read
    words = command.split() if isinstance(command, str) else list(map(str, command))
    if program == "bats" and ("--count" in words or "-c" in words):
        return "with these options no test runs"
    if not program or _BY_NAME[program].covers not in ((".php",), (".rb",)):
        return ""
    if _LISTS.search(" ".join(words)) or program in ("rspec", "minitest") and _LISTS.search(os.environ.get("SPEC_OPTS", "")):
        return "with these options no test runs"
    if cwd is None:
        return ""
    held = {name: _read(near_path(cwd) / name) for name in {"composer": ("composer.json",), "minitest": ("Rakefile", ".rspec", ".rspec-local"),
                                                              "rspec": (".rspec", ".rspec-local")}.get(program, ())}
    held = {name: "\n".join(line for line in text.splitlines() if not line.lstrip().startswith("#")) for name, text in held.items()}
    if "Rakefile" in held:
        held["Rakefile"] = " ".join(re.findall(r"rspec_opts\b([^\n]*)", held["Rakefile"])).replace('"', " ").replace("'", " ")
    if "composer.json" in held:
        held["composer.json"] = _composer_script(held["composer.json"], words)
    found = next((name for name, text in held.items() if (lines := [line for line in text.splitlines() if name != "composer.json" or re.search(
        r"\b(?:phpunit|pest|paratest|artisan test)\b", line)]) and all(map(_LISTS.search, lines) if name == "composer.json" else [_LISTS.search(text)])), "")
    return f"{found} has the tests only listed" if found else ""


def _composer_script(text: str, words: list[str]) -> str:
    """The commands of the script that composer runs with *words*, by the *text* of composer.json; with those it names by ``@``."""
    try:
        scripts = json.loads(text)["scripts"]
        todo, said = [next(word for word in words if word in scripts)], []
        while todo and len(said) < 50:
            each = scripts.get(todo.pop(), [])
            for line in [each] if isinstance(each, str) else each:
                said.append(line)
                todo += [line[1:].split()[0]] if line[:1] == "@" and line[1:].split() else []
        return "\n".join(said)
    except (ValueError, KeyError, TypeError, AttributeError, StopIteration, RecursionError):
        return ""


# How pytest and Meson say that a test they were asked for is not there; they then run none.
_NOT_THERE = re.compile(r"^ERROR: (?:not found:|file or directory not found:|found no collectors for) (.+)$|^ERROR: (.+) test name does not match any test$", re.M)


def not_there(output: str, names: list[str]) -> list[str]:
    """Those of the tests *names* the *output* says are not there, each compared as a whole name."""
    said = [re.sub(r"\[([][*?])\]", r"\1", (one or two).replace("\\", "/").removeprefix("*:")) for one, two in _NOT_THERE.findall(output)]
    def is_it(text: str, name: str) -> bool:         # with its folder, or without the suite meson prints before it
        return name == text or text.endswith(f"/{name}") or name.endswith((f" - {text}", f":{text}"))
    return [name for name in names if any(is_it(text, name.replace("\\", "/")) for text in said)]


def _asked_as(shown: str) -> set[str]:
    """The whole names by which the test that a run shows as *shown* can be asked for."""
    if re.match(r"[^:]*\.py::", shown):                        # pytest: without its values, its file, its class
        parts = re.sub(r"^([^\[]*+)\[.*\]$", r"\1", shown).split("::")
        return {shown, parts[-1], shown.split("::")[-1], *("::".join(parts[:end]) for end in range(1, len(parts) + 1))}
    if "::" in shown:                                          # cargo: without its modules
        return {shown, shown.rpartition("::")[2]}
    if inside := re.match(r"(\w+) \(([\w.]+)\)", shown):        # unittest
        test, owner = inside.groups()
        return {shown, test, owner.removesuffix(f".{test}"), f"{owner.removesuffix(f'.{test}')}.{test}"}
    valued = re.match(r"([\w.+`<>]+) ?\(|([A-Z]\w*) > ", shown)             # .NET: without its values, Gradle: its class
    return {shown, valued.group(1) or valued.group(2)} if valued else {shown}


def _in_groups(output: str) -> set[str]:
    """The names of the tests with a check mark in *output*, behind the indented names of the groups (mocha) they stand below."""
    above, names = [], set()
    for line in _ANSI.sub("", output).splitlines():
        if found := re.match(r"( +)(\u2714 )?(\S.*?)(?: \([\d.]+ms\))?$", line):
            above = [one for one in above if one[0] < len(found[1])] + [(len(found[1]), found[3])]
            names |= {" ".join(text for _, text in above)} if found[2] else set()
    return names


def not_shown(output: str, names: list[str]) -> list[str]:
    """Those of the tests *names* that the *output* of a green run, which names each test that passed, does not name."""
    from .shown_tests import shown_tests
    listed = shown_tests(output)
    said = {form for one in (*listed.passed, *listed.skipped) for form in _asked_as(one)} | _in_groups(output) if listed.passed else set()
    return [name for name in names if said and not {name, re.sub(r"\s", "_", name)} & said and not re.fullmatch(r"\S+\.[mc]?[jt]sx?", name)]


def read_failed(command: Union[list, tuple, str], output: str, cwd: Optional[Path] = None, project: Optional[Path] = None) -> tuple[str, str]:
    """``(state, reason)`` of the *output* of *command*, which ended with an exit
    code other than 0 in the folder *cwd*: ``stopped`` when an error ended a run of PHP or Ruby tests before a test ran, ``not built`` when the code or a part of it does not
    compile, ``none`` when no test ran, ``ran`` when the chosen tests of a Gradle build passed and only its other modules
    have none of them, ``("", "")`` for any other failure, and
    when another program stands before the test run in a command line. What a run of Ruby tests lacks is looked up in *project*,
    the folder it ran in."""
    from .testcalls import _split, started
    if isinstance(command, str) and not all(map(_ENTERS_ONLY.match, _split(command)[0][:-1])):
        return "", ""
    program, text = test_program(started(command)) or judged_by(command), _ANSI.sub("", (output or "").replace("\r\n", "\n"))
    if program == "js" and _NPM_STUB.search(text) and _by_any_tool(text)[0] == UNREAD:
        return NONE, NO_SCRIPT
    if program in (None, "js") and _JS_NO_FILES.search(text) and _by_any_tool(text)[0] in (UNREAD, UNSURE):
        return NONE, "the test script found no tests"
    if program == "deno" and re.search(r"^error: No test modules found", text, re.M):
        return NONE, "deno found no test files"
    if program in (None, "meson") and _NOT_THERE.search(text):
        return NONE, "no test matches"
    if program == "gradle" and cwd is not None and _GRADLE_NO_MATCH.findall(text) == re.findall(r"^Execution failed for task .*$", text, re.M) != []:
        return NONE if (state := _gradle_reports(text, cwd, True)[0]) != RAN else state, "no test matches" if state != RAN else ""
    if program and _BY_NAME[program].covers in ((".php",), (".rb",)):
        return _stopped(program, text, project or cwd, command)
    if program in ("bats", "pester"):
        return _script_failed(program, text)
    if program not in _NOT_BUILT:
        return "", ""
    broken, tested, failed = _NOT_BUILT[program]
    ran = tested.search(text)
    if not ran and _NO_MATCH.search(text):
        return NONE, "no test matches"
    if not broken.search(text) or ran and failed is None:
        return "", ""
    return NOT_BUILT, ("the code does not compile, no test ran" if not ran else "a part of the code does not compile, "
                       + ("and other tests failed" if failed and failed.search(text) else "its tests did not run"))


# What PHP and Ruby say when a package or a program of one is not there.
_LACKING = re.compile(r"Could not find gem '(?P<gem>[^']+)'|Could not find (?P<gems>(?>[\w.-]+))(?=[^\n]{0,200}? in (?:locally installed gems|any of the sources))"
                      r"|can't find (?:gem|executable) (?P<named>\S+)|No such file or directory -- (?P<searched>[\w-]+) \(LoadError\)|^Could not open input file: (?:\S*[/\\])?(?P<file>[\w-]+)$", re.M)


# How a shell, Windows and Bundler say that a program is not there.
_NO_PROGRAM = re.compile(r"^(?:.*: )?'?(?P<shell>[\w./\\-]+)'?: (?:(?:command )?not found|No such file or directory)$|^bundler: command not found: (?P<bundler>\S+)"
                        r"|^'\"?(?P<cmd>[^'\"\n]+)\"?' is not recognized as an internal or external command", re.M)
# What stands in an output when an error came before the first test, and what shows that tests had begun.
_NOT_BEGUN = re.compile(r"\(\w*(?:Error|Exception)\)$|SyntaxError\b|^An error occurred (?:while loading|inside PHPUnit)|^rake aborted!|^invalid option"
                        r"|^Cannot open bootstrap|^Usage:|Could not read XML|^Premature end|^Test file \".*\" not found|^ +[\w\\]*(?:Error|Exception) *$"
                        r"|There was an error parsing `|you must first set `config|^(?:PHP )?(?:Parse|Fatal) error:", re.M)
_BEGUN = re.compile(r"^# Running:$|^Started$|^ +[\u2713\u2a2f\u2714\u2718] |^[.FEWSRIDN*]+(?: +\d+ / \d+ \(|PHP |Fatal |$)", re.M)


def _stopped(program: str, text: str, cwd: Optional[Path], command: Union[list, tuple, str]) -> tuple[str, str]:
    """:func:`read_failed` for the test programs of PHP and Ruby."""
    from .own_run import not_in_project
    from .testcalls import _name
    state, why = _READERS[program](text)
    if state in (FAILED, RAN):
        return "", ""
    if state == NONE:
        return NONE, why
    if len(lines := [line for line in text.splitlines() if line.strip()]) <= 5 and (absent := _NO_PROGRAM.search("\n".join(line.strip() for line in lines))):
        lost, words = next(filter(None, absent.groups())), command.split() if isinstance(command, str) else list(map(str, command))
        starts = re.findall(r"^(?:> |Script )@?(\S+)", text, re.M) if program == "composer" else []
        if _name(lost) in map(_name, (*words, *starts)) or re.search(r"\benv: '?" + re.escape(lost), absent.group()) or absent.group("cmd") and any(
                word.strip("\"'").replace("\\", "/").startswith(f"{lost}/") for word in words):
            return NONE, f"{lost} was not found"
    if lacks := _LACKING.search(text):
        return NONE, f"{next(filter(None, lacks.groups()))} is not installed"
    if cwd is not None and (lacks := not_in_project(text, cwd)):
        return NONE, f"{lacks} is not installed"
    return (STOPPED, "an error stopped it before a test ran") if _NOT_BEGUN.search(text) and not _BEGUN.search(text) else ("", "")


# The totals of RSpec as text and as JSON, of minitest and of test-unit: how many tests, then those that failed and those left out.
_RSPEC_TOTAL = re.compile(r"^(\d+) examples?, (\d+) failures?(?:, (\d+) pending)?(?:, (\d+) errors? occurred outside of examples)?"
                          r"|\"example_count\":(\d+),\"failure_count\":(\d+),\"pending_count\":(\d+),\"errors_outside_of_examples_count\":(\d+)", re.M)
_MINITEST_TOTAL = re.compile(r"^(\d+) (?:runs|tests), \d+ assertions, (\d+) failures, (\d+) errors, (\d+) (?:skips|pendings)(?:, (\d+) omissions)?\b", re.M)


def _ruby(text: str) -> tuple[str, str]:
    """RSpec, minitest and test-unit; rake can run each of them, and several times."""
    totals = [tuple(int(n or 0) for n in found) for found in _RSPEC_TOTAL.findall(text)]
    totals = [tuple(a + b for a, b in zip(found[:4], found[4:], strict=True)) for found in totals]
    counted = [(ran, failed, pending) for ran, failed, pending, _ in totals]
    counted += [(int(ran), int(failed) + int(errors), int(left) + int(more or 0)) for ran, failed, errors, left, more in _MINITEST_TOTAL.findall(text)]
    if any(failed for _, failed, _ in counted) or any(ran and outside for ran, _, _, outside in totals):
        return FAILED, _ALLOWED
    if any(ran > left for ran, _, left in counted):
        return RAN, ""
    if not counted or any(outside for *_, outside in totals):
        return UNREAD, ""
    if any(ran for ran, _, _ in counted):
        return NONE, "every example is pending" if totals else SKIPPED
    return NONE, "rspec found no examples" if totals else "no test matches" if "Nothing ran for filter: " in text else "the test files hold no tests"


# "  Tests:    2 failed, 1 skipped, 3 passed (4 assertions)", in older versions the time below it instead of the assertions.
_PEST_TOTAL = re.compile(r"^[ \t]*Tests:[ \t]+((?:\d++ [a-z]++(?:, )?)++)(?: \(\d+ assertions?\)|[ \t]*\n[ \t]*Time:)", re.M)


def _php(text: str) -> tuple[str, str]:
    """PHPUnit, Pest and what prints like them; of several totals in one output each counts."""
    ran = failed = False
    none = ""
    for found in _PEST_TOTAL.findall(text):
        counts = {word: int(n) for n, word in re.findall(r"(?<!\d)(\d++) ([a-z]+)", found)}
        left = sum(counts.pop(word, 0) for word in ("skipped", "todo", "todos", "incomplete", "notes"))
        failed, ran = failed or bool(counts.get("failed")), ran or any(counts.values())
        none = SKIPPED if left else "Pest found no tests"
    for total, rest in re.findall(r"^Tests: (\d+), (.*)$", text, re.M):
        failed = failed or re.search(r"\b(?:Failures|Errors): [1-9]", rest) is not None
        ran = ran or int(total) > sum(map(int, re.findall(r"\b(?:Skipped|Incomplete): (\d+)", rest)))
        none = none or "phpunit skipped every test"
    if failed:
        return FAILED, _ALLOWED
    if ran or re.search(r"^OK \([1-9]\d* tests?, ", text, re.M):
        return RAN, ""
    if re.search(r"^[ \t]*INFO[ \t]+No tests found\.", text, re.M):
        none = none or "Pest found no tests"
    none = none or ("phpunit found no tests" if "No tests executed!" in text else "")
    if lacks := re.search(r"^Class '?([\w\\]+)'? (?:cannot|could not) be found in ", text, re.M):
        none = none or f"phpunit found no test class {lacks.group(1)}"
    return (NONE, none) if none else (UNREAD, "")


# The result lines of bats, which has no dash behind the number, and its summary as a terminal shows it.
_BATS_TEST = re.compile(r"^(not ok|ok) \d+ (?!- )(.*)$", re.M)
_BATS_TOTAL = re.compile(r"^(\d+) tests?, (\d+) failures?(?:, (\d+) skipped)?", re.M)
_TAP_LEFT_OUT = re.compile(r" # (?:skip|todo)\b", re.I)
# The totals of Pester 5 and newer and of Pester 3, and what it counts beside its tests.
_PESTER_TOTAL = re.compile(r"^(?:Tests )?Passed: (\d+),? Failed: (\d+),? Skipped: (\d+)", re.M)
_PESTER_BROKEN = re.compile(r"^(?:Container failed|BeforeAll \\ AfterAll failed|BeforeAll/AfterAll failed): [1-9]"
                            r"|^ *\[-\] .*\.[Tt]ests\.ps1 failed with:", re.M)
# What a shell and PowerShell say when bats or Pester is not there.
_NO_BATS = re.compile(r"(?:^|: )bats: (?:command )?not found$|^'bats' is not recognized", re.M)
_NO_PESTER = re.compile(r"module 'Pester'[^\n]{0,200}? was not loaded because no valid module file|The term 'Invoke-Pester' is not recognized"
                        r"|^Pester was not found\r?$", re.M)
# What LocaLM's own line says when no Pester can run its tests.
_OLD_PESTER = re.compile(r"^(?:Pester [\d.]+ is too old for LocaLM to start; Pester 5 or newer is needed|PowerShell could not load Pester: [^\r\n]*)", re.M)


def _bats(text: str) -> tuple[str, str]:
    """bats, as TAP or as a terminal shows its summary."""
    tests = _BATS_TEST.findall(text)
    if any(end == "not ok" and not _TAP_LEFT_OUT.search(name) for end, name in tests):
        return FAILED, _ALLOWED
    if any(end == "ok" and not _TAP_LEFT_OUT.search(name) for end, name in tests):
        return RAN, ""
    totals = [(int(ran), int(failed), int(left or 0)) for ran, failed, left in _BATS_TOTAL.findall(text)]
    if any(failed for _, failed, _ in totals):
        return FAILED, _ALLOWED
    if any(ran > left for ran, _, left in totals):
        return RAN, ""
    if tests or any(left for *_, left in totals):
        return NONE, SKIPPED
    if totals or re.search(r"(?:^|\?\))1\.\.0\s*$", text, re.M):      # bats puts its error in front of the plan
        return NONE, "bats found no tests"
    return UNREAD, ""


def _pester(text: str) -> tuple[str, str]:
    """Pester, by the totals it prints; without them nothing says that a test ran."""
    totals = [tuple(map(int, found)) for found in _PESTER_TOTAL.findall(text)]
    if any(failed for _, failed, _ in totals) or _PESTER_BROKEN.search(text):
        return FAILED, _ALLOWED
    if any(passed for passed, _, _ in totals):
        return RAN, ""
    if any(skipped for _, _, skipped in totals):
        return NONE, SKIPPED
    if "No test files were found" in text:
        return NONE, "Pester found no test files"
    if totals:
        return NONE, "Pester found no test that matches" if re.search(r"Filters selected 0 tests|^Filter '", text, re.M) else "Pester found no tests"
    return UNREAD, ""


def _script_failed(program: str, text: str) -> tuple[str, str]:
    """:func:`read_failed` for bats and Pester."""
    ran = (_BATS_TEST if program == "bats" else _PESTER_TOTAL).search(text)      # with results a test printed the rest
    if not ran and program == "pester" and (old := _OLD_PESTER.search(text)):
        return NONE, old.group()
    if not ran and (_NO_BATS if program == "bats" else _NO_PESTER).search(text):
        return NONE, f"{'bats' if program == 'bats' else 'Pester'} was not found"
    state, why = _READERS[program](text)
    if state == NONE:
        return NONE, why
    if program == "bats":
        stopped = re.search(r"^not ok \d+ bats-gather-tests$", text, re.M) and not any(end == "ok" for end, _ in _BATS_TEST.findall(text))
    else:
        stopped = _PESTER_BROKEN.search(text) and not any(passed or failed for passed, failed, _ in (
            tuple(map(int, found)) for found in _PESTER_TOTAL.findall(text)))
    return (STOPPED, "an error stopped it before a test ran") if stopped else ("", "")


def _composer(text: str) -> tuple[str, str]:
    """What PHPUnit or Pest says, and any other tool where these ran nothing. Pint's line of files is no test."""
    said, other = _php(text), _by_any_tool(re.sub(r"(?m)^[ \t]*PASS[ \t][^\n]*\b\d+ files?\b[^\n]*$", "", text))
    return other if said[0] == UNREAD or said[0] == NONE and other[0] in (RAN, FAILED) else said


_READERS = {"go": _go, "cargo": _cargo, "maven": _maven, "gradle": _gradle,
            "dotnet": _dotnet, "meson": _meson, "ctest": _ctest, "js": _js, "deno": _deno, "make": _make,
            "rspec": _ruby, "minitest": _ruby, "phpunit": _php, "pest": _php, "composer": _composer, "bats": _bats, "pester": _pester}


def read_tests(program: Optional[str], output: str) -> tuple[str, str]:
    """``(state, reason)`` of the complete *output* of *program*
    (:func:`test_program`), which ended with exit code 0. *state* is ``ran``,
    ``none``, ``failed``, ``unread`` or ``unsure``; *reason* is a clause for
    ``none``, ``failed`` and ``unsure``, else "". A program without a reader is ``unread``."""
    reader = _READERS.get(program or "")
    if reader is None:
        return UNREAD, ""
    text = re.sub(r"\n{3,}", "\n\n", _ANSI.sub("", (output or "").replace("\r\n", "\n")))
    if program not in ("js", "make") and text.strip() in ("", "(no output)"):
        return UNSURE, "it showed no output"
    state, why = reader(text)
    if state == UNREAD and _BY_NAME[program or ""].counts:
        return UNSURE, "it shows no count of tests"
    if state == NONE and "bytes not kept" in text:
        return UNREAD, ""
    return state, why


def english_env(command: Union[list, tuple, str, None],
                base: Optional[dict] = None) -> Optional[dict]:
    """The environment for *command*: *base* (None for the inherited one), with
    :data:`ENGLISH_OUTPUT` added when it runs dotnet's tests or may start them."""
    if test_program(command) not in ("dotnet", "make", "js"):
        return base
    return {**(os.environ if base is None else base), **ENGLISH_OUTPUT}


# Keeps pnpm from installing packages, or another version of itself, before it runs a script.
_NO_INSTALL = {f"{prefix}_{name}": value for prefix in ("npm_config", "pnpm_config") for name, value in (
    ("verify_deps_before_run", "false"), ("pm_on_fail", "ignore"), ("manage_package_manager_versions", "false"))}


def test_env(command: Union[list, tuple, str], more: Optional[dict] = None) -> Optional[dict]:
    """:func:`english_env` for *command*, for the argument list of a pnpm also one in which it installs nothing, with
    the variables *more*."""
    from .testcalls import _name
    env, more = english_env(command), dict(more or {})
    if not isinstance(command, str) and command and _name(str(command[0])) == "pnpm":
        more |= {**_NO_INSTALL, "COREPACK_ENABLE_NETWORK": "0"}
    return {**(os.environ if env is None else env), **more} if more else env
