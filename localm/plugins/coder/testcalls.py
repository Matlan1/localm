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
import sys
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
_STAYS_OPEN = re.compile(r"watch|(?:^|[:._-])(?:ui|servers?|serve|dev|start|debug|open)$",
                         re.IGNORECASE)
_WATCHES = re.compile(r"^--(?:watch|watchall|ui)(?:=(?!false).*)?$", re.IGNORECASE)

# Programs that start the program named after them, with the word that must come
# first (none when they start it straight away).
_STARTERS: dict[str, frozenset] = {
    **{n: frozenset({"run"}) for n in ("uv", "poetry", "pipenv", "pdm", "hatch", "rye",
                                       "conda", "mamba", "micromamba", "pipx", "coverage")},
    **{n: frozenset() for n in ("npx", "bunx", "pnpx", "uvx", "env", "cross-env", "time", "nice",
                                "sudo", "winpty", "xvfb-run", "timeout", "nohup", "stdbuf",
                                "ionice")},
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
    "--workspace", "-F", "-C", "-f", "-W", "-X", "--rcfile", "--source", "--omit",
    "--include", "-u", "--import", "--require", "--loader", "--signal", "--kill-after",
    "--spec", "--user", "--workdir", "--env"})
# The same for one program, where the option takes no value elsewhere.
_OWN_VALUE_OPTIONS = {"timeout": frozenset({"-s", "-k"}), "npm": frozenset({"-w"}),
                      "docker": frozenset({"-e", "-w", "-u"})}
_SHELLS = {"bash": "-c", "sh": "-c", "zsh": "-c", "cmd": "/c", "powershell": "-command",
           "pwsh": "-command"}
# Programs that only name, print, fetch or install the words after them.
_NAMES_ONLY = re.compile(
    r"^\W*(?:echo|printf|cat|type|head|tail|less|grep|rg|findstr|find|ls|dir|which|where|git|sed|awk"
    r"|pip3?|pipx\s+install|uv\s+(?:pip|add|remove|sync|lock)|(?:poetry|pdm|rye|hatch)\s+(?:add|remove|install)"
    r"|conda\s+install|python[\d.]*\s+-m\s+pip|py\s+-m\s+pip|(?:npm|pnpm|yarn|bun)\s+(?:i|install|add|ci))"
    r"(?:\.exe)?(?=\s|$)", re.IGNORECASE)
_RUNNER_WORD = re.compile(r"(?<![\w-])(?:pytest|unittest|npm test|cargo test|go test)(?![\w-])",
                          re.IGNORECASE)


_COMMAND_MAX = 32_768


@dataclass(frozen=True)
class RunnerCall:
    """The test run in a command line. *runner* names what runs the tests
    (``pytest``, ``jest``, ``npm test``, ``script tests.py``), *part* is the
    piece of the command that starts it. *own_exit* is True when the exit code
    of the command is the runner's, *plain* when the command is nothing but a
    known runner called directly, after ``&&`` parts at most. *several* is True
    when another part of the command runs tests too, *alone* when the command
    has no other part. *lead* is the first part of the command and *before* the
    separators between it and the run."""
    runner: str
    part: str
    own_exit: bool
    plain: bool
    several: bool = False
    alone: bool = False
    lead: str = ""
    before: tuple[str, ...] = ()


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


def _skip_options(words: list[str], program: str = "") -> list[str]:
    """*words*, the arguments of *program*, from the first one that is no option
    and no option's value."""
    own = _OWN_VALUE_OPTIONS.get(program, frozenset())
    i = 0
    while i < len(words) and words[i].startswith("-"):
        if words[i] == "--":
            return words[i + 1:]
        i += 2 if words[i] in _VALUE_OPTIONS or words[i] in own else 1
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
        i += 2 if words[i] in _VALUE_OPTIONS else 1
    if i >= len(words):
        return None
    script = _name(words[i])
    if script == "manage.py":
        return "manage.py test" if words[i + 1:i + 2] == ["test"] else None
    return f"script {script}" if _TEST_SCRIPT.match(script) else None


def _task_runner(manager: str, words: list[str]) -> Optional[str]:
    """The test script a JavaScript package *manager* runs with *words*."""
    words = _skip_options(words, manager)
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
    if any(_WATCHES.match(w) for w in rest):
        return None
    if name in _SHELLS:
        for i, word in enumerate(rest[:-1]):
            flag = word.lower()
            if (flag == _SHELLS[name] or (_SHELLS[name] == "-c" and re.fullmatch(r"-\w*c", flag))
                    or (_SHELLS[name] == "-command" and re.fullmatch(r"-c[a-z]*", flag)
                        and "-command".startswith(flag))):
                inner = rest[i + 1] if rest[i + 1][:1] in "\"'" else " ".join(rest[i + 1:])
                call = runner_call(inner.strip("\"'"))
                return call.runner if call else None
        return None
    if name == "docker":
        after = _skip_options(rest, name)
        after = _skip_options(after[1:], name) if after[:1] == ["compose"] else after
        return _runner(_skip_options(after[1:], name)[1:]) if after[:1] in (["exec"], ["run"]) else None
    if name == "uv" and _skip_options(rest)[:2] == ["tool", "run"]:
        return _runner(_skip_options(_skip_options(rest)[2:]))
    if name in _STARTERS:
        first = _STARTERS[name]
        after = _skip_options(rest, name)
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
        stays = rest[:1] in (["watch"], ["dev"]) or (name in _JS_RUNNERS and "-w" in rest)
        return None if stays else name
    if name == "node":
        options = rest[:len(rest) - len(_skip_options(rest))]
        return "node --test" if "--test" in options else None
    if name == "playwright" and rest[:1] == ["test"] or name == "cypress" and rest[:1] == ["run"]:
        return name
    if name in _MAKES:
        targets = [w for w in rest if not w.startswith("-") and not w.isdigit()]
        return f"{name} test" if {"test", "tests", "check"} & set(targets) else None
    if "--" in rest and not _NAMES_ONLY.match(name):
        return _runner(rest[rest.index("--") + 1:])
    return test_program(" ".join(words))


def _is_plain(parts: list[str], separators: list[str]) -> bool:
    last = parts[-1]
    if set(separators) - {"&&"} or any(c in part for part in parts for c in "|;\r\n"):
        return False
    return bool(
        _PLAIN_RUNNER.match(last) or _PLAIN_SCRIPT.match(last) or test_program(last))


def _part_runner(part: str) -> Optional[str]:
    """What runs the tests in one part of a command line."""
    bare = re.sub(r"^(?:&\s*|[({]\s*)+|\s*[)}]\s*$", "", part)
    bare = re.sub(r"\s*(?:\d|&)?>.*$", "", bare)
    runner = _runner(_WORD.findall(bare))
    if runner is None and (_PLAIN_RUNNER.match(bare) or _PLAIN_SCRIPT.match(bare)):
        runner = " ".join(_name(w) for w in _WORD.findall(bare)[:2])
    return runner


def runner_call(command: str) -> Optional[RunnerCall]:
    """The last test run in the shell *command*, None when it has none or is
    longer than a shell takes."""
    command = str(command or "").strip()
    if len(command) > _COMMAND_MAX:
        return None
    parts, separators = _split(command)
    found = [(i, runner) for i, part in enumerate(parts) if (runner := _part_runner(part))]
    if not found:
        return None
    at, runner = found[-1]
    last = at == len(parts) - 1
    several = len(found) > 1
    own_exit = last and "||" not in separators and (not several or set(separators) == {"&&"})
    return RunnerCall({"py.test": "pytest"}.get(runner, runner), parts[at], own_exit=own_exit,
                      plain=last and _is_plain(parts, separators), several=several,
                      alone=len(parts) == 1, lead=parts[0], before=tuple(separators[:at]))


def is_test_command(command: str) -> bool:
    """True when *command* runs tests and its exit code is the runner's: the
    test run is its last part and no ``||`` stands in it."""
    call = runner_call(command)
    return call is not None and call.own_exit


def runs_tests(command: str) -> bool:
    """True when any part of the shell *command* runs tests, also when its exit
    code need not be the runner's (``pytest | tail``)."""
    return runner_call(command) is not None


def may_run_tests(command: str) -> bool:
    """True when *command* runs tests, or a part of it names a runner after a
    program that does more than print, fetch or install it."""
    return runs_tests(command) or any(
        _RUNNER_WORD.search(part) and not _NAMES_ONLY.match(part)
        for part in _split(str(command or "")[:_COMMAND_MAX])[0])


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


def _said_not_started(call: RunnerCall, code: str, text: str) -> bool:
    """True when *text* holds the message with which *call*'s own runner, the
    program that starts it or the shell reports that no test was started."""
    if call.runner == "pytest" and (code == "5" or code == "4" and re.search(
            r"^ERROR: (?:usage: |file or directory not found: )", text, re.MULTILINE)):
        return "INTERNALERROR" not in text
    program = re.escape(call.runner.split()[0])
    named = "(?:" + "|".join([program, *(re.escape(n) for n in _STARTERS)]) + ")"
    return any(re.search(pattern, text, re.MULTILINE) for pattern in (
        rf"^(?!\w*Error\b).*: No module named {program}\s*$",
        rf"^(?:error: )?Failed to spawn: `{program}`", rf"^Command not found: {program}\s*$",
        rf"^(?:\S+: )?(?:line \d+: )?{named}: (?:command )?not found\s*$",
        rf"^'\"?{named}\"?' is not recognized as an internal or external command",
        rf"^{named} ?: [\s\S]{{0,2000}}?(?:PSSecurityException|CommandNotFoundException)",
        rf"^{named}: (?:The term '{named}' is not recognized|File .* cannot be loaded)",
        r"^npm (?:error|ERR!) (?:Missing script: |could not determine executable to run)"
        if program in ("npm", *_JS_RUNNERS) else r"(?!)",
        r"No rule to make target ['`]?(?:tests?|check)\b" if program in _MAKES else r"(?!)"))


def _folder_missing(call: RunnerCall, cwd: Path) -> bool:
    """True when the command starts with ``cd`` into a folder that does not
    exist and only ``&&`` joins it to the test run."""
    if not call.before or set(call.before) != {"&&"}:
        return False
    words = [w for w in _WORD.findall(call.lead) if w.lower() != "/d"]
    if len(words) != 2 or words[0].lower() not in ("cd", "chdir", "pushd"):
        return False
    folder = words[1].strip("\"'")
    return not re.search(r"[~$%*?]|^-$", folder) and not (cwd / folder).is_dir()


def _cmd_stops_before(call: RunnerCall, cwd: Path) -> bool:
    """True when cmd.exe ends the command before it reaches the test run *call*:
    a ``;`` stands before the run, which cmd.exe takes for an argument of the
    first part, or the first part and all up to the run are joined by ``&&`` and
    it starts with a word cmd.exe runs no program for (``CI=true``, ``$env:CI``,
    ``export``)."""
    if not set(call.before) <= {"&&", ";"}:
        return False
    words = _WORD.findall(call.lead)
    if ";" in call.before or not words:
        return True
    if _ASSIGNMENT.match(words[0]) or words[0][:1] == "$" or words[0] in ("export", "source", "."):
        return True
    from .verify import _missing_program
    return _missing_program(call.lead, cwd) is not None


def never_started(call: RunnerCall, code: str, text: str, cwd: Optional[Path] = None) -> bool:
    """True when the test run *call*, which ended with exit *code* and printed
    *text*, began no test: its runner or script does not exist, an option or a
    path is wrong, or nothing was collected. False when *text* has a result
    line (:func:`verdict`). With *cwd*, a command that is nothing but the run is
    also looked up on the PATH, and on Windows the part a command starts with;
    a ``cd`` before the run into a missing folder counts too."""
    text = _ANSI.sub("", text or "")
    if verdict(text):
        return False
    if _said_not_started(call, code, text):
        return True
    if cwd is None:
        return False
    if _folder_missing(call, Path(cwd)):
        return True
    if sys.platform == "win32":
        return _cmd_stops_before(call, Path(cwd))
    from .verify import _missing_program
    return call.alone and _missing_program(call.part, Path(cwd)) is not None
