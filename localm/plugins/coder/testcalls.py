# SPDX-License-Identifier: AGPL-3.0-or-later
"""Shell commands that run a project's tests, and what such a run printed.

:func:`runner_call` finds the test run in a typed command line: a runner called
directly (``pytest``), through another program (``uv run pytest``, ``npx jest``),
by a script of the project (``npm run test:unit``, ``make test``) or in a pipe.
:func:`verdict` reads "passed" or "failed" from the result lines a runner
prints, and :func:`never_started` tells a run that began no test.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from .testresults import _ANSI, test_program

PASSED = "passed"
RED = "failed"

# A known runner called directly, or a python call of a script named like a test file.
_PREFIX = r"[\"']?(?:[^\s\"']*[/\\])?"
_PLAIN_RUNNER = re.compile(
    r"^" + _PREFIX + r"(?:"
    r"pytest|py\.test|tox|nosetests|ctest|rspec|phpunit"
    r"|python[\d.]*(?:\.exe)?[\"']?\s+-m\s+(?:pytest|unittest|tox)"
    r"|(?:npm|yarn|pnpm)(?:\.cmd)?\s+(?:run\s+)?test|npm\s+t"
    r"|cargo\s+test|go\s+test|dotnet\s+test|mvn\s+test|gradle\s+test"
    r")(?:\.exe)?(?=$|[\s\"'])", re.IGNORECASE)
_PLAIN_SCRIPT = re.compile(
    r"^" + _PREFIX + r"python[\d.]*(?:\.exe)?[\"']?\s+(?:-\w+\s+)*"
    r"(?:[^\s\"']*[/\\])?(?:tests?|test_[^\s\"'/\\]*|[^\s\"'/\\]*_tests?)\.py"
    r"(?=$|[\s\"'])", re.IGNORECASE)

_PIECE = re.compile(r"\"[^\"]*\"|'[^']*'|&&|\|\||[|;\r\n]|[^\"'|;&\r\n]+|[\"'&]")
_WORD = re.compile(r"(?:[^\s\"']|\"[^\"]*\"|'[^']*'|[\"'])+")
_ASSIGNMENT = re.compile(r"^[A-Za-z_]\w*=")
_TEST_SCRIPT = re.compile(r"^(?:tests?|test_.*|.*_tests?)\.py$", re.IGNORECASE)
_TEST_TASK = re.compile(r"^test(?:$|[:._-])", re.IGNORECASE)
_STAYS_OPEN = re.compile(r"watch|(?:^|[:._-])(?:ui|serve|debug|open)$", re.IGNORECASE)

# Programs that start the program named after them, with the word that must come
# first (none when they start it straight away).
_STARTERS: dict[str, frozenset] = {
    **{n: frozenset({"run"}) for n in ("uv", "poetry", "pipenv", "pdm", "hatch", "rye",
                                       "conda", "mamba", "micromamba", "coverage")},
    **{n: frozenset() for n in ("npx", "bunx", "pnpx", "env", "cross-env", "time", "nice",
                                "winpty", "xvfb-run", "timeout")},
    "npm": frozenset({"exec", "x"}), "pnpm": frozenset({"exec", "dlx"}),
    "yarn": frozenset({"exec", "dlx"}), "bun": frozenset({"x"}),
}
_JS_MANAGERS = frozenset({"npm", "yarn", "pnpm", "bun", "deno"})
_JS_RUNNERS = frozenset({"jest", "vitest", "mocha", "ava", "jasmine"})
_RUNNERS = _JS_RUNNERS | {"pytest", "py.test", "tox", "nox", "nosetests", "nose2",
                          "ctest", "rspec", "phpunit"}
_MODULES = frozenset({"pytest", "unittest", "tox", "nox", "nose2"})
_MAKES = frozenset({"make", "gmake", "mingw32-make", "just"})
# Options whose next word is their value.
_VALUE_OPTIONS = frozenset({
    "--python", "--with", "--with-requirements", "--with-editable", "--group", "--extra",
    "--only-group", "--no-group", "--package", "--project", "--directory", "--env-file",
    "--index-url", "-p", "-n", "--name", "--prefix", "--filter", "--cwd", "--dir",
    "--workspace", "-F", "-C", "-f", "-j", "-W", "-X", "--rcfile", "--source", "--omit",
    "--include", "-k", "-u", "--import", "--require", "--loader"})


_COMMAND_MAX = 32_768


@dataclass(frozen=True)
class RunnerCall:
    """The test run in a command line. *runner* names what runs the tests
    (``pytest``, ``jest``, ``npm test``, ``script tests.py``), *part* is the
    piece of the command that starts it. *own_exit* is True when the exit code
    of the command is the runner's, *plain* when the command is nothing but a
    known runner called directly, after ``&&`` parts at most."""
    runner: str
    part: str
    own_exit: bool
    plain: bool


def _split(command: str) -> tuple[list[str], list[str]]:
    """``(parts, separators)`` of *command*, split at ``&&``, ``||``, ``|``,
    ``;`` and line breaks outside quotes."""
    parts, separators = [""], []
    for piece in _PIECE.findall(command):
        if piece in ("&&", "||", "|", ";", "\r", "\n"):
            separators.append(piece)
            parts.append("")
        else:
            parts[-1] += piece
    return [p.strip() for p in parts], separators


def _name(word: str) -> str:
    """The program *word* names: its file name in lower case, without quotes
    and without the suffix of a Windows program."""
    bare = word.strip("\"'").replace("\\", "/").rsplit("/", 1)[-1].lower()
    return re.sub(r"\.(?:exe|cmd|bat|ps1)$", "", bare)


def _skip_options(words: list[str]) -> list[str]:
    """*words* from the first one that is no option and no option's value."""
    i = 0
    while i < len(words) and words[i].startswith("-"):
        if words[i] == "--":
            return words[i + 1:]
        i += 2 if words[i] in _VALUE_OPTIONS else 1
    return words[i:]


def _python_runner(words: list[str]) -> Optional[str]:
    """The runner of a python call with the arguments *words*."""
    i = 0
    while i < len(words) and words[i].startswith("-"):
        if words[i] == "-m":
            module = words[i + 1] if i + 1 < len(words) else ""
            if module == "coverage":
                return _runner(["coverage", *words[i + 2:]])
            return module if module in _MODULES else None
        if words[i] == "-c":
            return None
        i += 2 if words[i] in ("-W", "-X") else 1
    if i >= len(words):
        return None
    script = _name(words[i])
    if script == "manage.py":
        return "manage.py test" if words[i + 1:i + 2] == ["test"] else None
    return f"script {script}" if _TEST_SCRIPT.match(script) else None


def _task_runner(manager: str, words: list[str]) -> Optional[str]:
    """The test script a JavaScript package *manager* runs with *words*."""
    words = _skip_options(words)
    if words[:1] in (["run"], ["run-script"]):
        words = _skip_options(words[1:])
    task = words[0].strip("\"'") if words else ""
    if manager == "npm" and task in ("t", "tst"):
        task = "test"
    return f"{manager} {task}" if _TEST_TASK.match(task) and not _STAYS_OPEN.search(task) else None


def _runner(words: list[str]) -> Optional[str]:
    """What runs the tests in the single command *words*, None when it is no
    test run or one that stays open and watches."""
    while words and _ASSIGNMENT.match(words[0]):
        words = words[1:]
    if not words:
        return None
    name, rest = _name(words[0]), words[1:]
    if any(w.lower() in ("--watch", "--watchall", "--ui") for w in rest):
        return None
    if name in _STARTERS:
        first = _STARTERS[name]
        after = _skip_options(rest)
        if not first or (after and after[0] in first):
            after = _skip_options(after[1:]) if first else after
            if name == "timeout" and after:
                after = after[1:]
            if name == "coverage":
                return _python_runner(rest[rest.index("run") + 1:])
            return _runner(after)
    if re.fullmatch(r"(?:python|pypy)[\d.]*|py", name):
        return _python_runner(rest)
    if name in _JS_MANAGERS:
        after = _skip_options(rest)
        if name in ("yarn", "pnpm") and after and _name(after[0]) in _JS_RUNNERS:
            return _runner(after)
        return _task_runner(name, rest)
    if name in _RUNNERS:
        return None if rest[:1] == ["watch"] else name
    if name == "node":
        options = rest[:len(rest) - len(_skip_options(rest))]
        return "node --test" if "--test" in options else None
    if name == "playwright" and rest[:1] == ["test"] or name == "cypress" and rest[:1] == ["run"]:
        return name
    if name in _MAKES:
        return f"{name} test" if _skip_options(rest)[:1] in (["test"], ["tests"], ["check"]) else None
    return test_program(" ".join(words))


def _is_plain(parts: list[str], separators: list[str]) -> bool:
    last = parts[-1]
    return set(separators) <= {"&&"} and bool(
        _PLAIN_RUNNER.match(last) or _PLAIN_SCRIPT.match(last) or test_program(last))


def runner_call(command: str) -> Optional[RunnerCall]:
    """The last test run in the shell *command*, None when it has none or is
    longer than a shell takes."""
    command = str(command or "").strip()
    if len(command) > _COMMAND_MAX:
        return None
    parts, separators = _split(command)
    for i in range(len(parts) - 1, -1, -1):
        part = parts[i]
        runner = _runner(_WORD.findall(part))
        if runner is None and (_PLAIN_RUNNER.match(part) or _PLAIN_SCRIPT.match(part)):
            runner = " ".join(_name(w) for w in _WORD.findall(part)[:2])
        if runner is None:
            continue
        last = i == len(parts) - 1
        return RunnerCall({"py.test": "pytest"}.get(runner, runner), part,
                        own_exit=last and "||" not in separators,
                        plain=last and _is_plain(parts, separators))
    return None


def is_test_command(command: str) -> bool:
    """True when *command* runs tests and its exit code is the runner's: the
    test run is its last part and no ``||`` stands in it."""
    call = runner_call(command)
    return call is not None and call.own_exit


def runs_tests(command: str) -> bool:
    """True when any part of the shell *command* runs tests, also when its exit
    code need not be the runner's (``pytest | tail``)."""
    return runner_call(command) is not None


# Result lines of pytest, unittest, jest, vitest, node:test, mocha, go and cargo.
_RED_LINE = re.compile(
    r"^(?:=*\s*(?:\d+ [a-z]+, ){0,8}[1-9]\d* (?:failed|errors?)\b.* in [\d.]+s\b.*"
    r"|(?:FAILED|ERROR) \S+::\S.*|FAILED \((?:failures|errors)=.*\)"
    r"|\s*Tests:?\s+(?:\d+ [a-z]+(?:, | \| )){0,8}[1-9]\d* failed\b.*"
    r"|\S{1,4} fail [1-9]\d*|\s*[1-9]\d* failing|--- FAIL: .*|FAIL(?:\t.*)?"
    r"|test result: FAILED\..*)\s*$")
_GREEN_LINE = re.compile(
    r"^(?:=*\s*(?:\d+ [a-z]+, ){0,8}[1-9]\d* passed\b.* in [\d.]+s\b.*"
    r"|\s*Tests:?\s+(?:\d+ [a-z]+(?:, | \| )){0,8}[1-9]\d* passed\b.*"
    r"|\S{1,4} pass [1-9]\d*|\s*[1-9]\d* passing\b.*|ok[ \t]+\S+[ \t]+(?:[\d.]+s|\(cached\)).*"
    r"|test result: ok\. [1-9]\d* passed.*)\s*$")
_UNITTEST_RAN = re.compile(r"^Ran [1-9]\d* tests? in ")
_UNITTEST_OK = re.compile(r"^OK(?: \([^)]*\))?\s*$")
_LINE_MAX = 500


def verdict(text: str) -> str:
    """``failed`` when a result line of a test runner in *text* reports a
    failure, ``passed`` when one reports passed tests and none a failure, ""
    when *text* has no such line."""
    green = ran = False
    for line in _ANSI.sub("", text or "").splitlines():
        if len(line) > _LINE_MAX:
            continue
        if _RED_LINE.match(line):
            return RED
        ran = ran or bool(_UNITTEST_RAN.match(line))
        green = green or bool(_GREEN_LINE.match(line)) or (ran and bool(_UNITTEST_OK.match(line)))
    return PASSED if green else ""


# What a runner, a package manager or the shell prints when no test was started.
_NEVER_STARTED = re.compile(
    r"^[^\n]{0,300}: error: unrecognized arguments: |^ERROR: file or directory not found: "
    r"|^=*\s*no tests ran in |\bMissing script: |could not determine executable to run"
    r"|\bFailed to spawn: |^Command not found: |: command not found\s*$"
    r"|is not recognized as an internal or external command|\bNo rule to make target ", re.MULTILINE)


def never_started(text: str, call: Optional[RunnerCall] = None, cwd: Optional[Path] = None) -> bool:
    """True when a test run that did not end well began no test: its runner or
    script does not exist, an option or a path is wrong, or nothing was
    collected. Only for a run :func:`verdict` finds no result line in."""
    text = _ANSI.sub("", text or "")
    if _NEVER_STARTED.search(text):
        return True
    if call is None:
        return False
    if re.search(rf": No module named {re.escape(call.runner)}\s*$", text, re.MULTILINE):
        return True
    from .verify import _missing_program
    return cwd is not None and _missing_program(call.part, Path(cwd)) is not None
