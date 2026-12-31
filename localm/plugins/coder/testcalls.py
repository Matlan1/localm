# SPDX-License-Identifier: AGPL-3.0-or-later
"""Shell commands that run a project's tests, and what such a run printed.

:func:`runner_call` finds the test run in a typed command line: a runner called
directly (``pytest``), through another program (``uv run pytest``, ``npx jest``),
by a script of the project (``npm run test:unit``, ``make test``) or in a pipe.
:func:`verdict` reads "passed" or "failed" from the result lines a runner
prints, and :func:`never_started` tells a run that began no test.
"""

from __future__ import annotations

import json
import re
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple, Optional, Union

from .run_end import reason
from .testresults import _ANSI, called, test_program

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

_QUOTED = r"\"[^\"]*\"|(?<!\w)'[^']*'"
_PIECE = re.compile(
    _QUOTED + r"|&&|\|\||[|;\r\n]|(?:[^\"'|;&\r\n]|(?<=[<>])&|&(?=>))+|[\"'&]")
_WORD = re.compile(r"(?:[^\s\"']|" + _QUOTED + r"|[\"'])+")
_ASSIGNMENT = re.compile(r"^[A-Za-z_]\w*=")
_TEST_SCRIPT = re.compile(r"^(?:tests?|test_.*|.*_tests?)\.py$", re.IGNORECASE)
_TEST_TASK = re.compile(r"^test(?:$|[:._-])", re.IGNORECASE)
_STAYS_OPEN = re.compile(r"watch|(?:^|[:._-])(?:ui|servers?|serve|dev|start|debug|open)$",
                         re.IGNORECASE)
_WATCHES = re.compile(r"^--(?:watch|watchall|ui)(?:=(?!false).*)?$", re.IGNORECASE)

# Programs that start the program named after them, with the word that must come
# first (none when they start it straight away).
_STARTERS: dict[str, frozenset] = {
    **{n: frozenset({"run"}) for n in ("conda", "coverage", "hatch", "mamba", "micromamba",
                                       "pdm", "pipenv", "pipx", "poetry", "rye", "uv")},
    "bundle": frozenset({"exec"}),
    **{n: frozenset() for n in ("npx", "bunx", "pnpx", "uvx", "env", "cross-env", "time", "nice",
                                "sudo", "winpty", "xvfb-run", "timeout", "nohup", "stdbuf",
                                "ionice", "wsl", "php", "ruby", "sail")},
    "composer": frozenset({"exec"}),
    "npm": frozenset({"exec", "x"}), "pnpm": frozenset({"exec", "dlx"}),
    "yarn": frozenset({"exec", "dlx"}), "bun": frozenset({"x"}),
}
_JS_MANAGERS = frozenset({"npm", "yarn", "pnpm", "bun", "deno"})
_JS_RUNNERS = frozenset({"jest", "vitest", "mocha", "ava", "jasmine"})
_RUNNERS = _JS_RUNNERS | {"pytest", "py.test", "tox", "nox", "nosetests", "nose2",
                          "ctest", "rspec", "phpunit", "pest", "minitest"}
_MODULES = frozenset({"pytest", "unittest", "tox", "nox", "nose2"})
# The programs that run the script or program named after them.
INTERPRETERS = frozenset({"php", "ruby", "bundle", "composer", "sail"})
# Programs of PHP and Ruby whose first word names the task they run.
_TASKS = frozenset({"composer", "rake", "rails", "artisan", "sail"})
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
_OWN_VALUE_OPTIONS = {"timeout": frozenset({"-s", "-k"}), "npm": frozenset({"-w"}), "php": frozenset({"-d", "-c"}),
                      "wsl": frozenset({"-d", "--distribution", "--cd"}),
                      "docker": frozenset({"-e", "-w", "-u", "-v", "--volume", "--mount", "--network", "--entrypoint",
                                           "--platform", "-l", "--label", "--add-host", "--hostname"})}
_SHELLS = {"bash": "-c", "sh": "-c", "zsh": "-c", "cmd": "/c", "powershell": "-command",
           "pwsh": "-command"}
# Programs that run the command they are given in quotes, and those that run one in a container.
_HANDS_ON = frozenset({"ssh", "sshpass", "plink", "vagrant", "su", "runuser", "eval", "iex", "invoke-expression", "nix-shell",
                       "concurrently", "powershell", "pwsh"})
_CONTAINERS = frozenset({"docker", "podman", "docker-compose", "podman-compose"})
# Programs that only name, print, fetch, install, move or schedule the words after them.
_NAMES_ONLY = re.compile(
    r"^\W*(?:echo|printf|cat|type|head|tail|less|more|bat|grep|rg|findstr|find|ls|dir|which|where|git|gh|sed|awk"
    r"|rm|del|erase|rmdir|rd|mkdir|md|cp|copy|xcopy|mv|move|ren|touch|chmod|(?:remove|new|copy|move|rename)-item"
    r"|schtasks|crontab|at|get-content|gc|select-string|sls|curl|wget|(?:docker|podman|kubectl)(?:[\s-]compose)?\s+logs"
    r"|pip3?|pipx\s+install|uv\s+(?:pip|add|remove|sync|lock)|(?:poetry|pdm|rye|hatch)\s+(?:add|remove|install)"
    r"|conda\s+install|python[\d.]*\s+-m\s+pip|py\s+-m\s+pip|(?:npm|pnpm|yarn|bun)\s+(?:i|install|add|ci))"
    r"(?:\.exe)?(?=\s|$)", re.IGNORECASE)
_RUNS_ITS_ARGUMENTS = re.compile(
    r"\s(?:-exec|-execdir|--exec|-x)[\s=]|\bbisect\s+run\s|\bforeach\s", re.IGNORECASE)
_RUNNER_WORD = re.compile(r"pytest|unittest|npm test|cargo test|go test", re.IGNORECASE)
_MAKE_VALUE_OPTIONS = frozenset({"-C", "--directory", "-f", "--file", "-I", "-o", "-W"})
_MAKE_RUNS_NOTHING = frozenset({"-n", "--dry-run", "--just-print", "--recon", "-q", "--question",
                                "-t", "--touch"})
# Options with which a runner prints something and runs no test.
_ASKS_ONLY = re.compile(
    r"--(?:version|help|collect-only|co|fixtures|markers|setup-plan|listTests|list"
    r"|showConfig|show-config|no-run|list-tests|list-suites|list-groups|dry-run|show-only)(?:=.*)?")
_ASKS_SHORT = re.compile(r"ctest -N|gradlew? -m|dotnet -t")


_COMMAND_MAX = 32_768
_PYTHON = re.compile(r"(?:python|pypy)[\d.]*|py")
_ANY_SEPARATOR = re.compile(r"&&|\|\||[|;\r\n]")


@dataclass(frozen=True)
class RunnerCall:
    """The test run in a command line. *runner* names what runs the tests
    (``pytest``, ``jest``, ``npm test``, ``script tests.py``), *part* is the
    piece of the command that starts it. *own_exit* is True when the exit code
    of the command is the runner's, *plain* when the command is nothing but a
    known runner called directly, after ``&&`` parts at most. *several* is True
    when another part of the command runs tests too, *last* when no part follows
    the run, *asks_only* when an option makes the runner print
    something and run no test (``--version``, ``--collect-only``). *lead* is the first part of the command and *before* the
    separators between it and the run."""
    runner: str
    part: str
    own_exit: bool
    plain: bool
    several: bool = False
    last: bool = True
    asks_only: bool = False
    lead: str = ""
    before: tuple[str, ...] = ()


_SPACES = re.compile(r"\"[^\"]*\"|'[^']*'|[ \t]{2,}")


def _closer(command: str) -> str:
    """*command* with each run of spaces outside quotes as one."""
    return _SPACES.sub(lambda found: found.group(0) if found.group(0)[0] in "\"'" else " ", command)


def _split(command: str) -> tuple[list[str], list[str]]:
    """``(parts, separators)`` of *command*, split at ``&&``, ``||``, ``|``,
    ``;``, line breaks and a single ``&`` outside quotes. An ``&`` of a
    redirect (``2>&1``) or at the start of a part stays in it."""
    parts, separators = [""], []
    for piece in _PIECE.findall(command):
        if piece in ("&&", "||", "|", ";", "\r", "\n") or (piece == "&" and parts[-1].strip()):
            separators.append(piece)
            parts.append("")
        else:
            parts[-1] += piece
    return [p.strip() for p in parts], separators


def _name(word: str) -> str:
    """The program *word* names: its file name in lower case, without quotes
    and without the suffix of a Windows program."""
    bare = word.strip("\"'").replace("\\", "/").rsplit("/", 1)[-1].lower()
    return re.sub(r"\.(?:exe|cmd|bat|ps1|phar)$", "", bare)


def _skip_options(words: list[str], program: str = "") -> list[str]:
    """*words*, the arguments of *program*, from the first one that is no option
    and no option's value."""
    own = _OWN_VALUE_OPTIONS.get(program, frozenset())
    i = 0
    while i < len(words) and words[i].startswith("-"):
        if words[i] == "--":
            return words[i + 1:]
        takes = words[i] in own or (words[i] in _VALUE_OPTIONS and program != "time")
        i += 2 if takes else 1
    return words[i:]


def _python_runner(words: list[str]) -> Optional[str]:
    """The runner of a python call with the arguments *words*."""
    i = 0
    while i < len(words) and words[i].startswith("-"):
        if words[i] == "-m":
            module = words[i + 1] if i + 1 < len(words) else ""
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
    if manager == "yarn" and words[:1] == ["workspace"]:
        words = _skip_options(words[2:])
    if words[:1] in (["run"], ["run-script"]) or manager == "deno" and words[:1] == ["task"]:
        words = _skip_options(words[1:])
    task = words[0].strip("\"'") if words else ""
    if manager == "npm" and task in ("t", "tst"):
        task = "test"
    return f"{manager} {task}" if _TEST_TASK.match(task) and not _STAYS_OPEN.search(task) else None


def _make_runner(name: str, words: list[str]) -> Optional[str]:
    """The test target the make program *name* builds with *words*."""
    if _MAKE_RUNS_NOTHING & set(words):
        return None
    targets, skip = [], False
    for word in words:
        if not skip and not word.startswith("-"):
            targets.append(word)
        skip = not skip and word in _MAKE_VALUE_OPTIONS
    return f"{name} test" if {"test", "tests", "check"} & set(targets) else None


def _direct_runner(words: list[str]) -> Optional[str]:
    """What runs the tests when the program *words* starts with is the runner
    itself, None when it is no test run or one that stays open and watches."""
    if not words:
        return None
    name, rest = _name(words[0]), words[1:]
    if any(_WATCHES.match(w) for w in rest):
        return None
    if _PYTHON.fullmatch(name):
        return _python_runner(rest)
    if name in _JS_MANAGERS:
        after = _skip_options(rest)
        if name in ("yarn", "pnpm") and after and _name(after[0]) in _JS_RUNNERS:
            return _direct_runner(after)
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
        return _make_runner(name, rest)
    program = called(" ".join(words))
    task = next((word for word in rest if re.match(r"(?:tests?|specs?|t)(?:$|[:._-])", word)), "test")
    return f"{name} {task}" if program and name in _TASKS else program


def _shell_text(name: str, words: list[str]) -> str:
    """The command line the shell *name* is given in *words*, "" for none."""
    for i, word in enumerate(words[:-1]):
        flag = word.lower()
        if _SHELLS[name] == "-c":
            gives = re.fullmatch(r"-\w*c", flag)
        elif _SHELLS[name] == "-command":
            gives = re.fullmatch(r"-c[a-z]*", flag) and "-command".startswith(flag)
        else:
            gives = flag == _SHELLS[name]
        if gives:
            text = words[i + 1] if words[i + 1][:1] in "\"'" else " ".join(words[i + 1:])
            return text.strip("\"'")
    return ""


# A test file of Ruby.
_RUBY_TEST = re.compile(r"(?:^|[/\\])(?:tests?|test_[^/\\]*|[^/\\]*_(?:test|spec))\.rb$", re.IGNORECASE)


def _ruby_script(words: list[str]) -> Optional[list[str]]:
    """The command that ruby runs with the arguments *words*: the program behind ``-S`` or behind ``bundled.rb`` and its gem,
    the script, or ``ruby_test_file`` in front of a test file. None for other code."""
    at = 0
    while at < len(words) and words[at].startswith("-") and words[at] != "--":
        if words[at] == "-S":
            return words[at + 1:]
        if re.fullmatch(r"-[wW]?c[wW]?|-h|--(?:help|version|syntax.*)", words[at]):
            return None
        if words[at] == "-e":
            return ["ruby_test_file", *words[at + 2:]] if re.search(
                r"\b(?:require|load)\b", code := " ".join(words[at + 1:at + 2])) and re.search("test|spec", code) else None
        at += 2 if words[at] in ("-I", "-r", "-C", "-E") else 1
    script = words[at + (words[at:at + 1] == ["--"]):]
    if script and _name(script[0]) == "bundled.rb":
        return script[2:]
    return ["ruby_test_file", *script] if script and _RUBY_TEST.search(script[0].strip("\"'")) else script or None


def _started_program(words: list[str]) -> Optional[list[str]]:
    """The command that the program *words* starts with runs in its turn, None
    when it runs none (``uv run pytest`` runs ``pytest``)."""
    name, rest = _name(words[0]), words[1:]
    after = _skip_options(rest, name)
    if name in _CONTAINERS:
        after = _skip_options(after[1:], "docker") if after[:1] == ["compose"] else after
        if after[:1] not in (["exec"], ["run"]):
            return None
        shell = next((i for i, w in enumerate(after) if _name(w) in _SHELLS and _shell_text(_name(w), after[i + 1:])), 0)
        return after[shell:] if shell else _skip_options(after[1:], "docker")[1:]
    if name == "uv" and after[:2] == ["tool", "run"]:
        return _skip_options(after[2:])
    if _PYTHON.fullmatch(name) and "-m" in rest[:-1] and rest[rest.index("-m") + 1] == "coverage":
        return ["coverage", *rest[rest.index("-m") + 2:]]
    if name == "ruby":
        return _ruby_script(rest)
    if name in _STARTERS:
        if not _STARTERS[name]:
            return after[1:] if name == "timeout" else after
        if after and after[0] in _STARTERS[name]:
            return ["python", *after[1:]] if name == "coverage" else _skip_options(after[1:])
    if "--" in rest and _direct_runner(words) is None and not _NAMES_ONLY.match(name) \
            and name not in _JS_MANAGERS and name not in _MAKES:
        return rest[rest.index("--") + 1:]
    return None


def started(command: Union[list, tuple, str], through: frozenset = INTERPRETERS) -> Union[list, tuple, str]:
    """*command*, or the argument list of the program that the last part of a typed one starts through others
    (``timeout 60 go test``, ``php vendor/bin/phpunit``, ``CI=1 npx jest``), and an argument list only when it starts with
    one of the programs *through*."""
    if not isinstance(command, str) and (not command or _name(str(command[0])) not in through):
        return command
    words = typed = [str(word) for word in command] if not isinstance(command, str) else _WORD.findall(_without_redirect(_split(command)[0][-1]))
    while words and not called(" ".join(words)) and _name(words[0]) not in _SHELLS:
        inner = words[1:] if _ASSIGNMENT.match(words[0]) else _started_program(words)
        if not inner:
            return command
        words = inner
    return command if words is typed else [word.strip("\"'") for word in words]


def _known_runner(part: str) -> bool:
    """True when *part* starts with a known runner or a test script."""
    return bool(_PLAIN_RUNNER.match(part) or _PLAIN_SCRIPT.match(part) or test_program(part))


class _Found(NamedTuple):
    """A test run in one part of a command line (the fields of RunnerCall)."""
    runner: str
    own_exit: bool = False
    several: bool = False
    asks_only: bool = False


def _without_redirect(part: str) -> str:
    """*part* of a command line up to the redirection of its output."""
    last_line = part.rstrip("\r\n").rfind("\n")
    return next((part[:found.start()] for found in re.finditer(rf"{_QUOTED}|(?<!\s)\s*(?:\d|&)?(>)", part)
                 if found[1] and found.end() > last_line), part)


def _part_call(part: str) -> Optional[_Found]:
    """The test run in one part of a command line, also one inside the command a
    shell is given there."""
    bare = re.sub(r"^(?:&\s*|[({]\s*)+|(?<!\s)\s+[)}]\s*$|[)}]\s*$", "", part)
    words: Optional[list[str]] = _WORD.findall(_without_redirect(bare))
    given: list[str] = []
    while words:
        if _ASSIGNMENT.match(words[0]):
            words = words[1:]
            continue
        if _name(words[0]) in _SHELLS:
            inner = runner_call(_shell_text(_name(words[0]), words[1:]))
            if inner is not None:
                return _Found(inner.runner, inner.own_exit, inner.several, inner.asks_only)
        if _name(words[0]) in _HANDS_ON:
            given = [w.strip("\"'") for w in words[1:] if w[:1] in "\"'"]
            break
        if _name(words[0]) in _SHELLS:
            break
        runner = _direct_runner(words)
        if runner is not None:
            asks = not runner.startswith("script ") and any(
                _ASKS_ONLY.fullmatch(w) or _ASKS_SHORT.fullmatch(f"{_name(words[0])} {w}") for w in words)
            return _Found(runner, own_exit=True, asks_only=asks)
        words = _started_program(words)
    runs_arguments = _RUNS_ITS_ARGUMENTS.search(part)
    if _NAMES_ONLY.match(part) and not runs_arguments:
        return None
    pieces = [p for text in given for p in _ANY_SEPARATOR.split(text)] or (
        _ANY_SEPARATOR.split(part) if runs_arguments else [part])
    for piece in pieces:
        if _known_runner(piece.strip()):
            return _Found(_name(_WORD.findall(piece)[0]))
    return None


def _is_plain(command: str) -> bool:
    """True when *command* has no pipe, ``;`` or line break, in quotes or not,
    what follows its last ``&&`` starts with a known runner, also in the quotes of a
    program that runs what stands there, and no single ``&``
    joins another command to it or, at its end, sends it to the background."""
    return not any(c in command for c in "|;\r\n") and "&" not in _split(command.rstrip("&"))[1] and not (
        command.endswith("&") and sys.platform != "win32") and _known_runner(
        command.split("&&")[-1].strip()) and _part_call(_split(command.rstrip("&"))[0][-1]) is not None


def runner_call(command: str) -> Optional[RunnerCall]:
    """The last test run in the shell *command*, None when it has none or is
    longer than a shell takes."""
    command = str(command or "").strip()
    if len(command) > _COMMAND_MAX:
        return None
    command = _closer(command)
    parts, separators = _split(command)
    found = [(i, call) for i, part in enumerate(parts) if (call := _part_call(part))]
    if not found:
        return None
    at, (runner, own_exit, several, _asks) = found[-1]
    last = at == len(parts) - 1
    several = several or len(found) > 1
    plain = _is_plain(command)
    own_exit = plain or (own_exit and last and "||" not in separators
                         and (not several or set(separators) <= {"&&"}))
    return RunnerCall({"py.test": "pytest"}.get(runner, runner), parts[at], own_exit=own_exit,
                      plain=plain, several=several, last=last,
                      asks_only=all(call.asks_only for _i, call in found),
                      lead=parts[0], before=tuple(separators[:at]))


# Options that change what a run prints or when it stops, not its result.
_SHOWS_ONLY = re.compile(
    r"-[qvslxB]+|-r(?!un)\w+|--|--?(?:verbose|quiet|silent|showlocals|no-header|no-summary|disable-warnings"
    r"|nologo|nocapture|exitfirst|batch-mode)|--(?:tb|color|durations|capture|reporter|maxfail|console)(?:=.*)?")
# Options of bats that only change what it prints.
_BATS_SHOWS = frozenset({"-t", "--tap", "-p", "--pretty", "-T", "--timing", "--print-output-on-failure",
                         "--show-output-of-passing-tests", "--verbose-run"})
# Options of bats whose next word is how it runs or prints, never which tests; and those that take in the folders below.
_BATS_SHOWS_VALUE = frozenset({"-j", "--jobs", "-F", "--formatter", "--report-formatter", "-o", "--output"})
_BATS_RECURSES = re.compile(r"--recursive|-[A-Za-z]*r[A-Za-z]*")
# Options that can change the result, not which tests run.
_SAME_TESTS = re.compile(
    r"-[nW]\S*|--?(?:race|cover|all|workspace|all-features|release|no-fail-fast|ci|coverage|runInBand|no-cache"
    r"|cache-clear|no-cov|passWithNoTests|strict-markers|strict-config)|--?(?:timeout|cov|cov-report|basetemp"
    r"|dist|count|numprocesses|processes|bail|junitxml|junit-xml|watch|watchAll)(?:=.*)?")
_TAKES_WORD = frozenset({"--tb", "--color", "--durations", "--capture", "--reporter", "--maxfail",
                         "--timeout", "--cov-report", "--basetemp", "--dist", "-n", "-W",
                         "--numprocesses"})
# Words before the runner that move the run elsewhere, and variables that pick no tests.
_ELSEWHERE = re.compile(r"-[Cfpw]|--(?:directory|working-dir|prefix|cwd|dir|file|project|workspace|filter|workdir|projects|project-dir|tests)(?:=.*)?|-pl|-D(?:it\.)?test=.*")
# Options of Maven and Gradle with a value in the next word.
_BUILD_VALUES = frozenset({"-pl", "--projects", "-P", "-x", "-T", "--tests", "--exclude-task", "--activate-profiles", "--project-dir"})
_SAME_VARIABLES = re.compile(r"(?:CI|PYTHONPATH|PYTHONDONTWRITEBYTECODE|NO_COLOR|FORCE_COLOR)=.*")
_BUILDS = _MAKES | {"mvn", "mvnw", "gradle", "gradlew"}
# Words before the runner that say how it is started, not where or on what.
_STARTS_IT = _BUILDS | _JS_MANAGERS | _MODULES | set(_STARTERS) | set(_SHELLS) | {
    "run", "run-script", "exec", "x", "dlx", "tool", "compose", "docker", "podman", "cargo", "go", "dotnet", "node",
    "workspace", "manage.py"} | _TASKS
# Options without a value that pick tests, by what they are called.
_PICKS_BARE = re.compile(
    r"--(?!no-(?:build|restore|daemon|transfer-progress|coverage|color|cache|install|parallel|bail|cov|interaction|ansi)$|allow-all$)"
    r"(?:lf|last-failed|dirty|retry|todos|nf|new-first|sw|stepwise|changed|related|ignored|lib|bins?|doc|tests|examples|benches|workspaces"
    r"|recursive|non-recursive|testmon|picked|lastCommit|next-failure|test-only|todo|[a-z][\w-]*-(?:only|failed)"
    r"|(?:run|with|without|include|exclude|only|skip|no|all|slow|fast|unit|integration|e2e|smoke)(?:-?[a-zA-Z][\w-]*)?)")
# The same with one letter, behind the program that gives it this meaning.
_PICKS_SHORT = re.compile(r"(?:jest|npm|yarn|pnpm) -[of]|pnpm -r|mvnw? -N")
# What may stand before a test run: entering a folder, setting a variable.
_ENTERS = re.compile(r"\s*cd\s+(?:/d\s+)?(\"[^\"]*\"|'[^']*'|[^\s;&|]+)\s*(?:&&|;)\s*")
_SETS = re.compile(r"\s*(?:set|export)\s+\"?([A-Za-z_]\w*=[^&;|\"\r\n]*+)\"?\s*&&\s*")
# Programs that pass on or shorten what a test run prints.
_SHORTENS = re.compile(r"(?:tail|head|grep|findstr|Select-(?:Object|String))(?:\.exe)?(?=\s|$)", re.IGNORECASE)


def _split_at_runner(words: list[str]) -> tuple[list[str], list[str]]:
    """*words* before the word that names the test run, and after it (from it on
    when it is a test file); all of them before when none does."""
    for i, word in enumerate(words):
        name = _name(word)
        if name in ("bats", "invoke-pester"):       # every word behind them is theirs, a folder ``test`` too
            return words[:i], words[i + 1:]
        if (name in _RUNNERS or name in _MODULES or name in ("test", "tests", "check", "t", "--test", "nextest") or name == "spec" and {"rake", "rails"} & set(map(_name, words[:i]))
                or _TEST_SCRIPT.match(name) or _TEST_TASK.match(name)):
            one_file = name.startswith("test_") or name.endswith("_test.py")
            return words[:i], words[i if one_file else i + 1:]
    return words, []


def _picks(names: set, word: str) -> bool:
    """Whether the option *word* without a value picks tests for one of the programs *names*."""
    return bool(_PICKS_BARE.fullmatch(word)) or any(_PICKS_SHORT.fullmatch(f"{name} {word}") for name in names)


def _has_value(words: list[str], at: int, before: bool = False) -> bool:
    """Whether the option at *at* of *words* has a value: behind ``=``, joined to one
    letter (``-Dx``, ``-j4``), or in a next word that is no option. In words that stand
    *before* the test runner a goal of a build tool or the start of a program is no value."""
    word, rest = words[at], words[at + 1:at + 2]
    if "=" in word or re.match(r"-[A-Za-z].", word) and word not in _BUILD_VALUES:
        return True
    if not rest or rest[0].startswith("-"):
        return False
    if not before or word in _VALUE_OPTIONS or word in _BUILD_VALUES:
        return True
    first = _name(rest[0])
    return not _BUILDS & set(map(_name, words[:at])) and first not in _STARTS_IT and not _PYTHON.fullmatch(first)


def _own_folder(word: str) -> str:
    """The folder of the project in which the program *word* stands (``api`` for
    ``api/node_modules/.bin/jest``), "" for one of the project's top folder or elsewhere."""
    path = word.strip("\"'").replace("\\", "/").removeprefix("./")
    folder = re.sub(r"(?:^|/)(?:\.?venv/(?:bin|scripts)|node_modules/\.bin|vendor/bin|bin)$", "",
                    path.rpartition("/")[0], flags=re.IGNORECASE)
    return "" if not folder or re.match(r"/|[A-Za-z]:|~", folder) else folder


def _place(before: list[str]) -> tuple[list[str], list[str]]:
    """``(all, unsure)`` of the words *before* a test runner that tell its run from one
    elsewhere: variables, options with their values, a container, a package, a task of
    Gradle with its project, a version of Python. *unsure* are those with which it may
    run only a part of the project's tests."""
    kept, unsure, value = [], [], False
    builds = any(_name(word) in _BUILDS for word in before)
    for at, word in enumerate(before):
        name, bare = _name(word), word.strip("\"'") if word[:1] in "\"'" else word
        if value and not word.startswith("-"):
            kept.append(bare)
            unsure += [bare] if re.search(r"\bcd\s", bare) else []
            value = False
        elif word.startswith("-"):
            value = _has_value(before, at, before=True) and not (_SHOWS_ONLY.fullmatch(word) or word in ("-m", "-u", "-B"))
            kept += [bare] if value else []
            folder = word.startswith("-d") and "composer" in map(_name, before[:at])
            kept += [bare] if folder and not value else []
            unsure += [bare] if folder or value and _ELSEWHERE.fullmatch(word) else []
            value = value and "=" not in word and (word in _BUILD_VALUES or not re.match(r"-[A-Za-z].", word))
            if re.fullmatch(r"-\d(?:\.\d+)?(?:-\d+)?|-V:\S+", word):
                kept.append(bare)
            elif not value and bare not in kept and _picks(set(map(_name, before)), word):
                kept.append(bare)
                unsure.append(bare)
        elif _ASSIGNMENT.match(word):
            kept.append(bare)
            unsure += [] if _SAME_VARIABLES.match(word) else [bare]
        elif re.fullmatch(r"python\d\.\d+|\+\S+", name):
            kept.append(bare)
        elif name in ("docker", "wsl") or at and name not in _STARTS_IT and not _PYTHON.fullmatch(name) and (
                re.search(r":|test", name) if builds else not re.fullmatch(r"\d+[smh]?", name)):
            kept.append(bare)
            unsure.append(bare)
    return kept, unsure


def run_words(command: str) -> Optional[tuple[list[str], list[str]]]:
    """``(all, unsure)`` of the test run in *command*: its words but for the program
    names, those that only change what it prints and unknown options without a value,
    equal for runs in the same place with the same result; and those of them that may
    change which tests run, such as a test file, a
    folder or an option with a value. ``([], [])`` when its runner is called alone, None
    when *command* has no test run, more than one, or one after more than ``&&``."""
    call = runner_call(command)
    if call is None or call.several or not set(call.before) <= {"&&"}:
        return None
    words, entered = _WORD.findall(_without_redirect(call.part)), []
    while (at := next((i for i, w in enumerate(words) if _name(w) in _SHELLS), None)) is not None:
        given = _shell_text(_name(words[at]), words[at + 1:])
        inner = runner_call(given)
        if inner is None:
            break
        entered += [p for p in _split(given)[0] if re.match(r"[\s(]*(?:cd|pushd)\s", p)]
        words = words[:at] + _WORD.findall(_without_redirect(inner.part))
    before, after = _split_at_runner(words)
    if call.runner == "pester":          # a path is a target like any other, several with commas; -Output only changes what is printed
        after = [piece for at, w in enumerate(after) if w.lower() not in ("-path", "-output") and not (at and after[at - 1].lower() == "-output")
                 for piece in re.sub(r"(?i)^-path:", "", w).split(",") if piece]
    elif call.runner == "bats":
        after = [w for at, w in enumerate(after) if w not in _BATS_SHOWS | _BATS_SHOWS_VALUE and not (at and after[at - 1] in _BATS_SHOWS_VALUE)]
    kept, unsure = _place(before)
    programs = [w for w in words[:len(before) + 1] if _name(w) in _STARTS_IT | _RUNNERS or _PYTHON.fullmatch(_name(w))]
    entered += [folder for w in programs if (folder := _own_folder(w))]
    kept, unsure = [*entered, *kept], [*entered, *unsure]
    # A task such as test:unit runs some of the tests.
    if call.runner.split()[0] in _TASKS and re.search("[:._-](?!all$)", task := call.runner.partition(" ")[2]):
        kept, unsure = [*kept, task], [*unsure, task]
    # nextest leaves out the doc tests that cargo test runs.
    kept += ["nextest"] if call.runner == "cargo" and "nextest" in words else []
    skip = 0          # 1: the next word belongs to an option that shows, 2: to one that is kept
    for at, word in enumerate(after):
        if not skip and word.startswith("-") and not _has_value(after, at) and not (
                _picks({call.runner.split()[0], *map(_name, before)}, word) or _SAME_TESTS.fullmatch(word)):
            continue
        shows = skip == 1 or not skip and (_SHOWS_ONLY.fullmatch(word) or word in (".", "./") or (
            word in ("run", "discover") and not (at and after[at - 1].startswith("-"))))
        same = shows or skip or word in ("./...", "no:cacheprovider") or _SAME_TESTS.fullmatch(word) or (
            word == "-p" and call.runner == "pytest" and "no:cacheprovider" in after)
        kept += [] if shows else [word.strip("\"'")]
        unsure += [] if same else [word.strip("\"'")]
        skip = 0 if skip or word not in _TAKES_WORD else 1 if shows else 2
    if call.runner == "bats":
        unsure = [w for w in unsure if not _BATS_RECURSES.fullmatch(w)]
    return kept, unsure


def entered_folder(command: str, cwd: Path) -> tuple[Optional[Path], str]:
    """The folder that ``cd <folder> &&`` at the start of *command* enters and the
    command after it, with variables set there written before it: *cwd* when there
    is no ``cd``, None for a folder outside it."""
    folder, variables, command = Path(cwd), "", _closer(command)
    while found := _ENTERS.match(command) or _SETS.match(command):
        if found.re is _SETS:
            variables += found.group(1).strip() + " "
        else:
            folder = (folder / found.group(1).strip("\"'")).resolve()
        command = command[found.end():]
    inside = folder.resolve().is_relative_to(Path(cwd).resolve())
    return folder if inside else None, variables + command


def _starts_tests(words: list[str]) -> bool:
    """True when the program *words* starts with is a test runner, or starts one
    through programs known to start the one named after them."""
    while words:
        if _direct_runner(words) is not None:
            return True
        if not _ASSIGNMENT.match(words[0]) and ("--" in words or _name(words[0]) not in {
                *_STARTERS, "docker"} and words[1:3] != ["-m", "coverage"]):
            return False
        words = words[1:] if _ASSIGNMENT.match(words[0]) else _started_program(words) or []
    return False


def only_tests(command: str, cwd: Path) -> bool:
    """True when *command* is one test run and nothing else: at most after a ``cd``
    into a folder of *cwd* or a variable, and with its output shortened. One that
    writes its output to a file, hands a line to a shell, runs another command
    inside its words or builds another target than tests is not."""
    folder, rest = entered_folder(command, cwd)
    call = runner_call(rest)
    parts, separators = _split(rest.strip())
    if (folder is None or call is None or call.several or call.before or call.asks_only
            or set(separators) - {"|"} or not all(map(_SHORTENS.match, parts[1:]))
            or re.search(r"`|[$<>]\(", command)
            or re.search(r">(?!\s*(?:&\d|/dev/null|nul)(?=\s|$))", re.sub(_QUOTED, "", rest), re.IGNORECASE)):
        return False
    words = _WORD.findall(_without_redirect(parts[0]))
    names = [_name(w) for w in words if not w.startswith("-") and not _ASSIGNMENT.match(w)]
    if call.runner in ("tox", "nox") and not all(
            re.match(r"-|py|tests?\b", w) for w in (run_words(rest) or ([], []))[1]):
        return False
    return _starts_tests(words) and (
        not _BUILDS & set(names) or set(names) <= _BUILDS | {"test", "tests", "check"})


# A run of unittest in which not every test was skipped, and the words of others for a test that ran.
_UNITTEST_SOME_RAN = re.compile(r"^Ran ([1-9]\d*) tests? in .*\n+(?!\n|OK \(skipped=\1\))", re.MULTILINE)
_SOME_RAN = re.compile(
    r"\b[1-9]\d* (?:passed|passing|failed|failing|errors?|xfailed|xpassed)\b|\b(?:pass|fail) [1-9]")


def all_skipped(text: str) -> bool:
    """Whether the result lines in *text* tell of skipped tests and of none that ran."""
    from .testresults import ANY_TOOL, RAN, _READERS
    lines = [ln for ln in _ANSI.sub("", text or "").splitlines() if len(ln) <= _LINE_MAX]
    if not any(re.search(r"\b[1-9]\d* skipped\b|\bskipped [1-9]|\(skipped=[1-9]", ln) for ln in lines):
        return False
    printed = "\n".join(lines) + "\n"
    return not (any(map(_SOME_RAN.search, lines)) or _UNITTEST_SOME_RAN.search(printed) or any(
        reader(printed)[0] == RAN for name, reader in _READERS.items() if name not in ANY_TOOL))


def is_test_command(command: str) -> bool:
    """True when *command* runs tests and its exit code is the runner's: the
    test run is its last part and no ``||`` stands in it."""
    call = runner_call(command)
    return call is not None and call.own_exit


def runs_tests(command: str) -> bool:
    """True when any part of the shell *command* runs tests, also when its exit
    code need not be the runner's (``pytest | tail``)."""
    return runner_call(command) is not None


def runs_pester(command: str) -> bool:
    """True when any part of the shell *command* runs Pester: also a part of the command that a shell or ``ssh`` is given."""
    if len(command) > _COMMAND_MAX:
        return False
    for part in _split(_closer(command.strip()))[0]:
        words = _WORD.findall(part)
        given = next((text for i, w in enumerate(words) if _name(w) in _SHELLS and (text := _shell_text(_name(w), words[i + 1:]))), "")
        if given and len(given) < len(command):
            if runs_pester(given):
                return True
        elif (call := _part_call(part)) and call.runner in ("pester", "invoke-pester") and not call.asks_only:
            return True
    return False


def may_run_tests(command: str) -> bool:
    """True when *command* runs tests, or a part of it holds the name of a runner outside
    its quotes and does more than print, fetch or install it or ask for its version."""
    call = runner_call(command)
    if call is not None and not call.asks_only:
        return True
    return any(_RUNNER_WORD.search(part) and not ((found := _part_call(part)) and found.asks_only)
               for part in _working_parts(command))


def _working_parts(command: str) -> list[str]:
    """The parts of the shell *command* that do more than print, fetch, install or enter
    a folder, without the text in their quotes and the file their output goes to. For a
    shell the parts of the command it is given."""
    found = []
    for part in _split(_closer(str(command or "")[:_COMMAND_MAX]))[0]:
        words = _WORD.findall(_without_redirect(part))
        while words and _ASSIGNMENT.match(words[0]):
            words = words[1:]
        given = _shell_text(_name(words[0]), words[1:]) if words and _name(words[0]) in _SHELLS else ""
        texts = [w.strip("\"'") for w in words[1:] if w[:1] in "\"'"] if any(_name(w) in _HANDS_ON for w in words[:4]) else []
        if given or texts:
            found += [p for text in ([given] if given else texts) for p in _working_parts(text)]
        elif words and not re.match(r"[\s(]*(?:cd|pushd|export|set)\s", part) and (
                not _NAMES_ONLY.match(part) or _RUNS_ITS_ARGUMENTS.search(part)):
            found.append(" ".join([words[0].strip("\"'"), *(re.sub(_QUOTED, "", w) for w in words[1:])]))
    return found


# "test" or "spec" as a word of its own, also in run_tests.sh, test-api and runTests.
_TEST_WORD = re.compile(r"(?<![A-Za-z])(?:[Tt]ests?|TESTS?|[Ss]pecs?)(?![a-z])|(?<=[a-z])(?:Tests?|Specs?)(?![a-z])")


# A value that may be called "test": of a variable and of an option for a database, a profile and the like.
_A_VALUE = re.compile(
    r"(?<!\S)(?:--(?:database|db|env|environment|name|schema|branch|tag|user|host|profile|mode|namespace|message|title|label"
    r"|output|out|context|settings|env-file)(?: |=)|\w+=)\S+")


# Programs that look at a folder of tests, build it or clear it, and run none.
_RUNS_NONE = re.compile(
    r"(?:(?:if|then|while|!)\s+)*(?:(?:npx|bunx|uvx|uv run|poetry run|pipenv run|pnpm exec|yarn|python[\d.]*(?:\.exe)? -m|py -m)\s+(?:-\S+\s+)*)?"
    r"(?:\S*[/\\])?(?:test|\[\[?|test-(?:path|connection|json)|ruff|black|isort|mypy|pyright|flake8|pylint|bandit|eslint|prettier|stylelint|biome"
    r"|tsc|py_compile|compileall|cargo (?:clippy|fmt|check|build)|diff|cmp|fc|wc|sort|stat|file|du|tar|zip|unzip|rimraf|createdb|dropdb|psql|mysql|sqlite3|gcc|javac|dotnet build|json\.tool"
    r"|code|cursor|subl|vim?|nvim|nano|emacs|notepad(?:\+\+)?|open|xdg-open|explorer"
    r"|(?:docker|podman)(?:[\s-]compose)?(?:\s+-\S+(?:\s+(?!-)\S+\.ya?ml)?)*\s+(?:up|down|build|pull|push|ps|stop|rm|images))(?:\.exe|\.cmd)?(?=\s|$)",
    re.IGNORECASE)


def speaks_of_tests(command: str) -> bool:
    """True when *command* runs tests or may do so (:func:`may_run_tests`), or a part of
    it that does more than print, fetch or move something has "test" or "spec" as a word
    of its own (``make test-integration``, ``bash run_tests.sh``)."""
    return may_run_tests(command) or any(
        _TEST_WORD.search(_A_VALUE.sub(" ", part)) and not _RUNS_NONE.match(part) for part in _working_parts(command))


# The programs of a package script that check the code and run no tests.
_CHECKS = frozenset({"eslint", "oxlint", "tslint", "jshint", "standard", "xo", "prettier", "biome", "stylelint", "tsc",
                     "vue-tsc", "svelte-check", "publint", "knip", "madge", "echo"})
_PACKAGE_TEST = re.compile(r"(?:(?:npm|pnpm|yarn)(?: run)?|bun run) (?:test|t)")


def only_checks(command: str, cwd: Path) -> bool:
    """Whether *command* starts the test script of the package in its folder and every
    program of that script, of the ones it calls and of ``pretest`` and ``posttest``
    is known to check code and to run no tests."""
    folder, rest = entered_folder(command, cwd)
    found = _PACKAGE_TEST.fullmatch(_closer(rest.strip()))
    if folder is None or not found:
        return False
    try:
        scripts = json.loads((folder / "package.json").read_text(encoding="utf-8-sig")).get("scripts")
    except (OSError, ValueError, RecursionError, AttributeError):
        return False
    todo, seen, checks = ["pretest", "test", "posttest"], set(), False
    while todo:
        name = todo.pop()
        script = scripts.get(name) if isinstance(scripts, dict) else None
        if name in seen or script is None and name != "test":
            continue
        seen.add(name)
        for part in _split(script)[0] if isinstance(script, str) else [""]:
            words = [w for w in part.split() if not _ASSIGNMENT.match(w)]
            words = words[1:] if words[:1] in (["npx"], ["cross-env"]) else words
            named = [w for w in words[1:words.index("--") if "--" in words else None] if not w.startswith("-")]
            if words[:1] and words[0] in ("npm", "pnpm", "yarn", "bun") and (
                    named[:1] == ["run"] and named[1:2] or words[0] in ("yarn", "pnpm") and named[:1]) and (
                    called := named[1] if named[0] == "run" else named[0]) in scripts:
                todo.append(called)
            elif words[:2] == ["next", "lint"]:
                checks = True
            elif words and _name(words[0]) in _CHECKS:
                checks = checks or words[0] != "echo"
            else:
                return False
    return checks


def shows_failure(text: str) -> bool:
    """Whether the output *text* of any program shows a failed test."""
    from .failure_report import counted_failures
    from .testresults import FAILED, _by_any_tool
    text = _ANSI.sub("", (text or "").replace("\r\n", "\n"))
    return bool(counted_failures(text)) or _by_any_tool(text)[0] == FAILED


def unknown_run(command: str, code: str, text: str) -> str:
    """What the output *text* of *command*, in which :func:`runner_call` finds no test
    run, says about tests: ``failed`` when it ended with an error (*code*, "" when it
    was stopped) and a total line stands beside a failed test it names, ``unknown``
    when the command speaks of tests and ended with an error or shows a failure, ""
    otherwise. It never says ``passed``: an old log on the screen looks the same."""
    from .failure_report import counted_failures
    if not _working_parts(command) or runner_call(command) is not None:
        return ""
    if code not in ("0", "") and counted_failures(text):
        return RED
    return "unknown" if speaks_of_tests(command) and (code != "0" or shows_failure(text)) else ""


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
# The result lines of Pester, which count only for a run of Pester: other programs print such words too.
_PESTER_RED = re.compile(r"^(?:(?:Tests )?Passed: \d+,? Failed: [1-9]|(?:Container failed|BeforeAll . AfterAll failed): [1-9]"
                         r"| *\[-\] .*\.[Tt]ests\.ps1 failed with:)")
_PESTER_GREEN = re.compile(r"^(?:Tests )?Passed: [1-9]\d*,? Failed: 0\b")
_UNITTEST_RAN = re.compile(r"^Ran [1-9]\d* tests? in ")
_UNITTEST_OK = re.compile(r"^OK(?: \([^)]*\))?\s*$")
_LINE_MAX = 500


_PYTEST_TOTAL = re.compile(r"^=*\s*\d+ [a-z]+\b.* in [\d.]+s\b.*$")


def verdict(text: str, runner: str = "") -> str:
    """``failed`` when a result line of a test runner in *text* reports a
    failure, ``passed`` when one reports passed tests and none a failure, ""
    when *text* has no such line. For one run of the *runner* ``pytest`` the
    last line with its totals decides, when there is one; for ``pester`` the lines of Pester are read."""
    if runner == "pytest":
        totals = [line for line in _ANSI.sub("", text or "").splitlines()
                  if len(line) <= _LINE_MAX and _PYTEST_TOTAL.match(line)]
        text = totals[-1] if totals else text
    fails, passes = (_PESTER_RED, _PESTER_GREEN) if runner == "pester" else (_RED_LINE, _GREEN_LINE)
    green = ran = False
    for line in _ANSI.sub("", text or "").splitlines():
        if len(line) > _LINE_MAX:
            continue
        if fails.match(line):
            return RED
        ran = ran or bool(_UNITTEST_RAN.match(line))
        green = green or bool(passes.match(line)) or (ran and bool(_UNITTEST_OK.match(line)))
    return PASSED if green else ""


# A message that a program does not exist is all that was printed when the output
# has at most this many lines.
_ONLY_A_MESSAGE = 5


def _printed_lines(text: str) -> list[str]:
    return [line.strip() for line in text.splitlines()
            if line.strip() and line.strip() != "STDERR:"]


# What pytest prints at exit 4 when one of its own options cannot be used as written,
# and the line it adds when the option stands in the project's settings.
_PYTEST_OPTION = re.compile(
    r"^ERROR: (?:usage: |Wrong expression passed to |Keyword expressions do not |Unknown marker\(s\) in '-m' "
    r"|-o/--override-ini expects |--?[\w-]+ must be a (?:filename|directory), given: |.*\. Check your '-)", re.MULTILINE)
_IN_SETTINGS = re.compile(r"^  config source: ", re.MULTILINE)


def _said_not_started(call: RunnerCall, code: str, text: str) -> bool:
    """True when *text* holds the message with which *call*'s own runner, the
    program that starts it in ``call.part`` or the shell reports that no test was
    started."""
    if call.runner == "pytest" and (code == "5" or code == "4" and not _IN_SETTINGS.search(text) and (
            _PYTEST_OPTION.search(text) or re.search(r"^ERROR: (?:file or directory )?not found: ", text, re.MULTILINE))):
        return "INTERNALERROR" not in text
    if call.runner in ("unittest", "pytest") and code == "5":
        return True
    program = re.escape(call.runner.split()[0])
    names = {_name(w) for w in re.split(r"[\s\"']+", call.part) if w}
    starters = names & set(_STARTERS)
    named = "(?:" + "|".join(
        [program, *(re.escape(n) for n in sorted(starters | {_name(call.part.split()[0])}))]) + ")"
    patterns = [
        rf"^{named} ?: [\s\S]{{0,2000}}?(?:PSSecurityException|CommandNotFoundException)",
        rf"^{named}: (?:The term '{named}' is not recognized|File .* cannot be loaded)"]
    if call.runner.startswith("npm ") and not re.search(r"^> ", text, re.MULTILINE):
        patterns.append(
            rf"^npm (?:error|ERR!) Missing script: \"?{re.escape(call.runner[4:])}\"?\s*$")
    if "npx" in names or re.search(r"\bnpm\s+(?:exec|x)\b", call.part):
        patterns.append(r"^npm (?:error|ERR!) (?:could not determine executable to run|npx canceled)")
    if len(_printed_lines(text)) <= _ONLY_A_MESSAGE:
        patterns += [
            rf"^(?!\w*Error\b).*: No module named {program}\s*$",
            rf"^(?:error: )?Failed to spawn: `{program}`", rf"^Command not found: {named}\s*$",
            rf"^(?:\S+: )?(?:(?:line )?\d+: )?{named}: (?:command )?not found\s*$",
            rf"^'\"?{named}\"?' is not recognized as an internal or external command",
            rf"^{program}: .*No rule to make target ['`]?(?:tests?|check)\b"]
    return any(re.search(pattern, text, re.MULTILINE) for pattern in patterns)


def _folder_missing(call: RunnerCall, cwd: Path) -> bool:
    """True when the command starts with ``cd`` into a folder that does not
    exist and only ``&&`` joins it to the test run."""
    words = [w for w in _WORD.findall(call.lead) if w.lower() != "/d"]
    if not call.before or len(words) != 2 or words[0].lower() not in ("cd", "chdir", "pushd"):
        return False
    folder = words[1].strip("\"'")
    return not re.search(r"[~$%*?`\[{]|^-$", folder) and not (cwd / folder).is_dir()


def _cmd_named_a_word(call: RunnerCall, code: str, line: str) -> bool:
    """True when the command ended with cmd.exe's code for a program it does not
    find and *line* quotes the word the command or the test run in it starts
    with, which is no program on the PATH and no cmd.exe command, as cmd.exe does for a program it does not find (``CI`` for
    ``CI=true npm test``)."""
    if code not in ("1", "9009") or line.startswith("ERROR:"):
        return False
    words = [(_WORD.findall(part) or [""])[0].strip("\"'").lower()
             for part in (call.lead, call.part)]
    from .verify import _SHELL_BUILTINS
    quoted = [q.lower() for q in re.findall(r"[\"']([^\"']+)[\"']", line)]
    return any(word.startswith(q) and word[len(q):len(q) + 1] in ("", "=", "/", "\\", ";")
               and q not in _SHELL_BUILTINS - {"export", "source", "."} and shutil.which(q) is None
               for word in words if word for q in quoted)


def cut_off_before(call: RunnerCall) -> bool:
    """True when a ``;`` stands before the test run *call* and the shell is
    cmd.exe, which takes it and all after it for arguments of the first part."""
    return sys.platform == "win32" and ";" in call.before


def not_begun(call: RunnerCall, text: str) -> str:
    """Why the test run *call*, which began no test (:func:`never_started`) and
    printed *text*, began none, in a few words."""
    text = _ANSI.sub("", text or "")
    if all_skipped(text):
        return reason("skipped")
    if call.runner == "pytest" and _PYTEST_OPTION.search(text):
        return reason("command")
    if re.search(r"^(?:=*\s*no tests ran in |NO TESTS RAN)", text, re.MULTILINE):
        return reason("none")
    if re.search(r"No module named |not found|not recognized|Failed to spawn|"
                 r"could not determine executable|npx canceled|CommandNotFoundException", text):
        return reason("missing", call.runner)
    if re.search(r"Missing script|No rule to make target", text):
        return reason("script", call.runner)
    return reason("command")


def never_started(call: RunnerCall, code: str, text: str, cwd: Optional[Path] = None) -> bool:
    """True when the test run *call*, which ended with exit *code* and printed
    *text*, began no test: its runner or script does not exist, an option or a
    path is wrong, nothing was collected, or the shell ended the command before
    it. False when *text* has a result line (:func:`verdict`). *cwd* is the
    folder a ``cd`` at the start of the command is looked up in."""
    text = _ANSI.sub("", text or "")
    if verdict(text, "pester" if call.runner == "pester" else ""):
        return False
    if cut_off_before(call) or _said_not_started(call, code, text):
        return True
    lines = _printed_lines(text)
    if not set(call.before) <= {"&&"} or not 0 < len(lines) <= _ONLY_A_MESSAGE:
        return False
    if sys.platform == "win32" and _cmd_named_a_word(call, code, lines[0]):
        return True
    return cwd is not None and _folder_missing(call, Path(cwd))
