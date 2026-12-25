# SPDX-License-Identifier: AGPL-3.0-or-later
"""The tests of one coder run: which of them failed, which the run wrote, and
whether a test that failed lost assertions afterwards.

:class:`SessionTests` is the run's record. The agent feeds it every test run
(``record``) and asks it for the assertions a failing test lost (``weakened``), the
runs that failed and were not green since (``open_reds``), what is to run again
(``to_rerun``) and whether the tests pass (``passes``). What changed is read from the files (:func:`files_state`).
:func:`run_session_tests` runs test files with each language's own runner.
"""

from __future__ import annotations

import contextlib
import json
import os
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, NamedTuple, Optional

from . import languages
from .testrunners import TEST_IDLE_TIMEOUT_S

# A line that asserts something, in the test styles of Python and JavaScript.
_ASSERTION = re.compile(
    r"\bassert\w*\b|\bexpect\s*\(|\bpytest\.raises\b|\.should\b|\bassertThat\b"
    r"|\.to(?:Be|Equal|Throw|Match|Contain|Have)\w*\(")
_COMMENT = re.compile(r"^\s*(?:#|//|\*|/\*)")
_FILE_NAME = re.compile(
    r"(?<![\w/.\\-])((?:[\w.-]+[/\\])*[\w.-]+\.(?:py|mjs|cjs|jsx|tsx|js|ts))\b")
# A line of a runner's output that reports a failure or shows where one happened.
_FAILURE_LINE = re.compile(
    r"\bFAILED\b|\bERROR\b|^\s*FAIL\s|Error\b|Traceback|\.(?:py|js|ts|mjs|cjs|jsx|tsx):\d+|^E ")
# A line that switches a test off: a skip or expected-failure marker, a skipped
# JavaScript test, or a block that can never run.
_DISABLER = re.compile(
    r"@pytest\.mark\.(?:skip|skipif|xfail)\b|\bpytest\.(?:skip|xfail)\s*\("
    r"|@(?:unittest\.)?(?:skip|skipIf|skipUnless|expectedFailure)\b|\.skipTest\s*\("
    r"|\b(?:it|test|describe)\.(?:skip|todo)\b|\b(?:xit|xtest|xdescribe)\s*\("
    r"|^\s*if\s+(?:False|0|not\s+True)\s*:|^\s*if\s*\(\s*(?:false|0)\s*\)")
# An option that picks some of the tests; the word after it is its value.
_PICKS = re.compile(r"-[kmt]|--(?:lf|last-failed|ff|failed-first|sw|stepwise|deselect|grep|filter"
                    r"|testNamePattern|test-name-pattern)(?:=.*)?")
_JS_TEST_NAME = re.compile(
    r"\.(?:test|spec)(?:" + "|".join(map(re.escape, languages.endings("tests", "js"))) + ")$")

_MAX_SHOWN = 5
_MAX_COVERING_PER_FILE = 15
_MAX_TEST_FILES_SCANNED = 5000
_MAX_TEST_BYTES = 400_000
_SKIPPED_DIRS = languages.folders("session_tests", ".localcoder")
_CODE_SUFFIXES = {ending: family for family in ("python", "js")
                  for ending in languages.endings("tests", family)}
# The code, test and configuration files whose change outdates a test run.
_COUNTED = re.compile(
    r"\.(?:pyi?|[mc]?[jt]sx?|vue|svelte|go|rs|java|kts?|scala|groovy|gradle|cs|fs|vb|cc?|cpp|hh?|hpp|rb|php"
    r"|swift|sh|toml|json|ya?ml|ini|cfg|sql|html?|css)$|(?:^|/)(?:g?makefile|justfile|dockerfile"
    r"|cmakelists\.txt|requirements[\w-]*\.txt|go\.(?:mod|sum)|pom\.xml|\.env)$", re.IGNORECASE)
_NO_DOCUMENT = re.compile(r"^(?!.*\.(?:md|rst|adoc|log)$)", re.IGNORECASE)
_MAX_ENTRIES = 200_000

# A flag that ends a run at its first failures.
_STOPS_EARLY = re.compile(r"(?:^|\s)(?:-x|--exitfirst|--maxfail|--bail|-f|--failfast|--fail-fast)(?:[\s=]|$)")
_NAMES_SHOWN = 3
# The name of a test that begins with its file ("tests/test_a.py::test_x"), unlike "module::test".
_IN_FILE = re.compile(r"[^:]*\.\w+::")
# The class unittest adds to the name of a test: "test_x (test_a.TestX.test_x)", also before
# the values of a subtest: "test_x (test_a.TestX.test_x) (i=1)".
_CLASS = re.compile(r" \((?:\w+\.)+\w+\)(?=$| [\[(])")
# Options of make that change neither what it runs nor whether it fails.
_MAKE_SAME = re.compile(r"-[jl]\d*|--jobs(?:=\d+)?|-[bBdkrRsSw]+|-O\w*"
                        r"|--(?:keep-going|silent|quiet|always-make|no-print-directory|output-sync(?:=\w+)?)")

# A part of a command line after which the next one runs in another folder or environment.
_MOVES = re.compile(r"[\s(]*(?:cd|pushd|source|\.|export|set)\s")


@dataclass
class TestRun:
    """A finished test run: the call that ran it (*tool* is "" for localm's own run
    by file), its *runner*, *state* (``passed`` or ``failed``) and *key*, equal for
    calls that run the same tests. *base* is the folder it ran in, *files* and
    *folders* are what it names, *shown* the test files its output shows as run. *part*
    is True when it may have left out tests of these, *exact* when only the same
    command can take a failure back, *own_way* when its command sets how tests run,
    which a run by file name would miss. *names* are the failing tests and *failing*
    their files. *began* and *ended* are the project's files (``look``) before and
    after it, None when not known, *took* is its time in seconds and *why* the reason
    it was not repeated. *early* is True when it stopped at its first failures, *more* when
    its output counts more failures than it names, *whole* when it lists every test.
    *passed* and *skipped* are tests it names, a name that did both in both, *single* the
    failing names that are one test, *counted*, *left_out* and *ran* how many tests it counts
    in all, as skipped and as run, over *parts* total lines, *empty* the Go packages without
    a test. *place* are the words that say where it ran, None when they do not
    tell, and *picked* those that pick tests. *again* are the failing tests that passed in later
    runs of a part, the newest of which began with the files *again_at*."""
    __test__ = False
    tool: str
    args: dict
    runner: str
    state: str
    key: str
    base: Path
    files: set = field(default_factory=set)
    folders: list = field(default_factory=list)
    shown: set = field(default_factory=set)
    part: bool = False
    exact: bool = False
    own_way: bool = False
    names: set = field(default_factory=set)
    failing: set = field(default_factory=set)
    detail: str = ""
    text: str = ""
    began: Optional[dict] = None
    ended: Optional[dict] = None
    took: float = 0.0
    why: str = ""
    early: bool = False
    more: bool = False
    whole: bool = False
    passed: set = field(default_factory=set)
    skipped: set = field(default_factory=set)
    single: set = field(default_factory=set)
    counted: int = 0
    left_out: int = 0
    ran: int = 0
    parts: int = 0
    empty: frozenset = frozenset()
    place: Optional[tuple] = None
    picked: set = field(default_factory=set)
    again: set = field(default_factory=set)
    again_at: Optional[dict] = None

    def languages(self) -> list[str]:
        """The suffixes of the code files its runner runs the tests of."""
        return [ending for tool in languages.TEST_TOOLS if re.match(tool.labels, self.runner)
                for ending in tool.covers]

    def label(self) -> str:
        """The failing tests by name, at most three, else the files or the
        command. Names without a file, of a run in a folder below, get its folder or file."""
        shown = list(map(_said, sorted(self.names)))
        if not shown:
            what = self.command()[:80]
            return f"{what} ({self.detail})" if self.detail else what
        more = len(shown) - _NAMES_SHOWN
        below = "" if self.tool or any("::" in name for name in self.names) or not self.failing else (
            os.path.commonpath(self.failing).replace("\\", "/"))
        return ", ".join(shown[:_NAMES_SHOWN]) + (f" and {more} more" if more > 0 else "") + (
            f" in {below}" if "/" in below or below and len(self.failing) > 1 else "")

    def command(self) -> str:
        """The command line that ran it, else its runner, else the files that failed."""
        return " ".join(str(self.args.get("command") or self.runner or self.tool
                            or ", ".join(sorted(self.failing or self.files))).split())


class NotAgain(NamedTuple):
    """A failed test that the run *key*, green or red without it, is not known to have run
    again: *why* is a kind of ``run_end.REASONS``, *began* are the files before that run
    and *red* is the run in which the test failed."""
    why: str
    key: str
    began: Optional[dict]
    red: TestRun


# Failing names that are no test: a file that does not load and the set-up of a class or module
# in unittest, a program that is not built in CTest.
_NO_TEST = re.compile(r"_FailedTest|^(?:setUp|tearDown)(?:Class|Module) |_NOT_BUILT(?:-\w+)?$")
_GO_TEST = re.compile(r"(?:Test|Fuzz|Example)\w*")
# Options whose value names tests that do not run.
_LEAVES_OUT = re.compile(r"--(?:deselect|ignore|ignore-glob|skip|exclude|exclude-task|testPathIgnorePatterns|test-skip-pattern)"
                         r"|-(?:skip|E|LE|x)")
# The options in _PICKS and those of go test and CTest that pick tests by name.
_PICKS_BY_NAME = re.compile(_PICKS.pattern + "|-run|-R")


def _said(name: str) -> str:
    """The *name* of a test as a sentence says it."""
    return " in ".join(reversed(name.split("::", 1))) if _IN_FILE.match(name) else _CLASS.sub("", name)


def _stem(name: str) -> str:
    """The *name* of a test without the values it ran with and the line of a doc test."""
    if inside := _CLASS.search(name):
        return name[:inside.end()]
    if go := re.match(_GO_TEST.pattern + "(?=/)", name):
        return go.group(0)
    name = re.sub(r" \(line \d+\)$", "", name)
    return name.split("[")[0] if "::" in name else re.split(r"(?<=[\w>])\(|\[", name)[0]


def _is_picked(word: str, name: str) -> bool:
    """Whether *word* of a command picks exactly the test *name*, for the runners whose
    commands name one: a file with ``::``, a dotted name, ``-Dtest=Class#test`` or the
    value of a .NET filter."""
    word = word.strip("\"'")
    if "::" in word:
        return name == word
    if inside := _CLASS.search(name):                                  # unittest
        full = inside.group(0).strip(" ()")
        return word in (full, f"{full}.{name.split(' ')[0]}") and word.endswith("." + name.split(" ")[0])
    if found := re.fullmatch(r"-Dtest=([\w.$]+)#(\w+)", word):         # Maven
        return name in (".".join(found.groups()), ".".join(found.groups()).rsplit(".", 2)[-2] + "." + found.group(2))
    found = re.fullmatch(r"FullyQualifiedName([~=])([\w.]+)", word)
    return bool(found) and "." in found.group(2) and (
        found.group(2) in name if found.group(1) == "~" else found.group(2) == name.split("(")[0])


def _without_neutral(command: str) -> list[str]:
    """The words of the *command* of make without the options in ``_MAKE_SAME``."""
    from .testcalls import _WORD
    kept, before = [], ""
    for word in _WORD.findall(command.strip("() ")):
        if not _MAKE_SAME.fullmatch(word) and not (word.isdigit() and before in ("-j", "-l", "--jobs")):
            kept.append(word)
        before = word
    return kept


def _make_key(command: str) -> str:
    """What the *command* of make asks for, equal for commands that do the same: its
    targets but ``clean``, the folder and the Makefile it names, its variables and
    other options, and the container it runs in."""
    from .testcalls import _MAKES, _name
    words = _without_neutral(command)
    at = next((i for i, word in enumerate(words) if _name(word) in _MAKES), 0)
    inside = any(_name(word) in ("docker", "podman", "wsl") for word in words[:at])
    found, option = [w for w in words[:at] if inside or "=" in w], ""
    for word in words[at + 1:]:
        named = re.fullmatch(r"-([Cf])(.*)|--(directory|file)(?:=(.*))?", word)
        if named:
            option = "f" if "f" in (named.group(1) or named.group(3))[:1] else "C"
            word = named.group(2) or named.group(4) or ""
        if option and word:
            found.append(f"-{option} {os.path.normpath(word.strip(chr(34) + chr(39)))}")
            option = ""
        elif word and word != "clean" and not re.match(r"\d?&?>", word):
            found.append(word)
    return " ".join(sorted(found))


def _squash(line: str) -> str:
    return " ".join(line.split())


def removed_assertions(before: str, after: str) -> list[str]:
    """The assertion lines of *before* that *after* no longer has, each as the
    stripped line, in order. A line counts once per occurrence, whitespace
    differences do not matter, and comment lines are not assertions."""
    remaining = Counter(_squash(ln) for ln in after.splitlines())
    removed = []
    for line in before.splitlines():
        if _COMMENT.match(line) or not _ASSERTION.search(line):
            continue
        key = _squash(line)
        if remaining[key] > 0:
            remaining[key] -= 1
        else:
            removed.append(line.strip())
    return removed


def disabled_lines(before: str, after: str) -> list[str]:
    """The lines of *after* that switch a test off (a skip or expected-failure
    marker, a skipped JavaScript test, an ``if False:`` block) and that *before*
    did not have, each as the stripped line, in order."""
    remaining = Counter(_squash(ln) for ln in before.splitlines())
    added = []
    for line in after.splitlines():
        if _COMMENT.match(line) or not _DISABLER.search(line):
            continue
        key = _squash(line)
        if remaining[key] > 0:
            remaining[key] -= 1
        else:
            added.append(line.strip())
    return added


def test_file_kind(path: str) -> Optional[str]:
    """``python`` or ``js`` for a file name a runner collects as a test file
    (``test_*.py``, ``*_test.py``, ``*.test.js``, ``*.spec.ts`` ...), else None."""
    name = path.replace("\\", "/").rsplit("/", 1)[-1]
    if name.endswith(".py") and (name.startswith("test_") or name.endswith("_test.py")):
        return "python"
    if _JS_TEST_NAME.search(name):
        return "js"
    return None


def _ignored(folder: Path) -> tuple[bool, set[str]]:
    """Whether git can tell what it ignores below *folder*, and the paths of that."""
    from .tools.git import run_git
    listed = run_git(("ls-files", "-z", "-o", "-i", "--exclude-standard", "--directory"), folder, timeout=10)
    paths = {path.rstrip("/") for path in str(listed.stdout or "").split("\0")} - {""}
    told = listed.returncode == 0 and not listed.timed_out and "." not in paths
    return told, paths if told else set()


def files_state(cwd: Path) -> Optional[dict]:
    """``{path: (size, time of the last change)}`` of the code, test and
    configuration files under *cwd* without what git ignores, a repository inside
    asked for itself, or without tool,
    build and dot folders where git cannot tell. None for a folder with more than
    ``_MAX_ENTRIES`` entries."""
    by_git, ignored = _ignored(cwd)
    skipped = _SKIPPED_DIRS - ({"env", "build", "dist", "target"} if by_git else set())
    found: dict = {}
    seen, folders = 0, [""]
    while folders:
        folder = folders.pop()
        try:
            entries = list(os.scandir(cwd / folder))
        except OSError:
            continue
        seen += len(entries)
        if seen > _MAX_ENTRIES:
            return None
        if folder and any(entry.name == ".git" for entry in entries):
            ignored |= {folder + path for path in _ignored(cwd / folder)[1]}
        for entry in entries:
            rel = folder + entry.name
            if rel in ignored:
                continue
            if not entry.is_dir(follow_symlinks=False):
                _add_file(found, cwd, rel, _COUNTED)
            elif entry.name not in skipped and not entry.is_junction() and (
                    by_git or not entry.name.startswith(".")):
                folders.append(rel + "/")
    return found


def _add_file(found: dict, cwd: Path, rel: str, wanted: re.Pattern) -> None:
    """Put the size and time of the file *rel* into *found* when its name matches
    *wanted* and it is there."""
    try:
        if wanted.search(rel):
            stat = (cwd / rel).stat()
            found[Path(rel).as_posix()] = (stat.st_size, stat.st_mtime_ns)
    except OSError:
        found.pop(Path(rel).as_posix(), None)


def _may_skip(folder: Path, rel: str) -> bool:
    """Whether pytest called alone in *folder* may leave out tests of the file *rel*
    there, by the settings of the project."""
    text = ""
    for name in ("pytest.ini", ".pytest.ini", "pyproject.toml", "tox.ini", "setup.cfg", "conftest.py"):
        with contextlib.suppress(OSError):   # a file that is not there has no settings
            text += (folder / name).read_text(encoding="utf-8", errors="replace") + "\n"
    paths = re.search(r"^testpaths[ \t]*=[ \t]*(\[[^\]]*\]|.*(?:\n[ \t]+\S.*)*)", text, re.MULTILINE)
    return bool(re.search(r"^(?:norecursedirs|python_(?:files|classes|functions)|collect_ignore\w*)[ \t]*="
                          r"|(?:^|[\s\"'=])(?:-[km]|--ignore|--ignore-glob|--deselect)(?=[\s\"'=])", text, re.MULTILINE)
                or paths and not rel.startswith(tuple(
                    p.strip("./") for p in re.findall(r"[^\s\"',\[\]]+", paths.group(1)))))


# Stands for the files as they are when a test run is recorded.
_NOW: dict = {"": ()}


class SessionTests:
    """What one run did with its tests; see the module docstring."""

    def __init__(self, cwd: Path, written: Optional[Callable[[], list]] = None):
        """*written* names the files the write tools wrote. ``last_run`` is
        ``(state, output, tool)`` of the newest test run this record took in:
        *tool* names the tool that ran it (``record``), or is None for the
        pre-done run (``settle``). None before any."""
        self.cwd = Path(cwd)
        self.written = written or (lambda: [])
        self.now: dict = {}
        self.start: Optional[dict] = None
        self.whole = True          # the folder is small enough to look at all of it
        self.runs: dict[str, TestRun] = {}       # the newest of each key, oldest first
        self.job_starts: list[tuple[float, dict]] = []
        self.baseline: dict[str, str] = {}
        self.result: Optional[dict] = None
        self.uncovered: list[str] = []
        self.unproven: list[str] = []      # what the green runs are not known to cover
        self.last_run: Optional[tuple[str, str, Optional[str]]] = None
        self.last_began: Optional[dict] = None
        # The commands that ended so that it is not known whether tests failed, with why
        # (run_end.REASONS), until they end well or another run is taken in.
        self.unclear: dict[str, str] = {}
        self.cut: Optional[TestRun] = None     # the newest run that was stopped, until its tests ran to an end
        self.cut_told = False              # the model was asked to run a smaller part of it
        # The tests (or test files) that failed before the run changed any code.
        self.failed_before: set[str] = set()
        self.lost: set[str] = set()        # files of failed tests that were gone at a later run
        # Failed tests that a later run skipped or no longer has.
        self.left: dict[str, NotAgain] = {}
        self.fixing = False                # the person asked to fix the failing tests

    def reset(self) -> None:
        """Start the record of a new task."""
        jobs, whole = self.job_starts, self.whole
        self.__init__(self.cwd, self.written)
        self.job_starts, self.whole = jobs, whole

    def begin(self) -> None:
        """Keep the files as they are before the first call of the task that may write
        or run something. Does nothing after the first time."""
        if self.start is None:
            found = self.look()
            self.start = found if self.start is None else self.start

    def look(self) -> dict:
        """The files as they are now (``files_state``), with every file but a
        document the write tools wrote; only these when the folder is too large."""
        found = files_state(self.cwd) if self.whole else None
        self.whole, found = found is not None, found or {}
        for rel in self.written():
            _add_file(found, self.cwd, rel, _NO_DOCUMENT)
        self.now = found
        return found

    def moved(self, since: Optional[dict], code: bool = False) -> list[str]:
        """The files that differ between *since* and the last ``look``, with
        *code* only code, test and configuration files; ``["?"]`` when *since* is
        not known."""
        if since is None:
            return ["?"]
        return sorted(p for p in since.keys() | self.now.keys()
                      if since.get(p) != self.now.get(p) and (not code or _COUNTED.search(p)))

    def changed(self) -> list[str]:
        """The files that changed since ``begin``, whoever changed them."""
        return [] if self.start is None else self.moved(self.start)

    def old_failures_note(self) -> str:
        """What a request to fix failing tests adds: the tests that failed before
        the run changed any code, and what to do when one is meant to fail."""
        old = "" if self.fixing else ", ".join(sorted(self.failed_before)[:_MAX_SHOWN])
        return ((f"\n\nAlready failing before you changed anything: {old}. Leave these alone "
                 "unless the task is about them; do not edit, skip or delete them."
                 if old else "")
                + "\n\nIf the test is meant to fail, answer again and change nothing.")

    def deleted(self) -> set[str]:
        """The test files of the runs that failed and were not green since that are
        gone."""
        failing = self.lost.union(*(red.failing for red in self.runs.values()))
        return {f for f in failing if not (self.cwd / f).is_file()}

    def open_reds(self) -> list[TestRun]:
        """The runs that failed and were not green since, without those whose test
        files are all gone and those whose failed tests all passed again."""
        return [red for red in self.reds() if not self.passed_again(red)]

    def passed_again(self, red: TestRun) -> bool:
        """Whether every failing test of *red* passed in a later run of a part of its
        tests and no code changed since that run began."""
        return bool(red.names) and not red.more and self._tests_of(red) <= red.again and not self.moved(red.again_at, code=True)

    @staticmethod
    def _tests_of(red: TestRun) -> set[str]:
        """The failing names of *red* without the packages go names beside its tests."""
        return {n for n in red.names if ".go" in red.languages() and _GO_TEST.match(n)} or red.names

    def not_again(self) -> str:
        """Why the tests are not known to pass although no failure is open, "" when
        none failed before: a test that passed again alone, was skipped or is gone."""
        from .run_end import reason
        alone = {name for red in self.reds() if self.passed_again(red) for name in self._tests_of(red)}
        for kind in ("not again", "gone", "unsure again"):
            if names := sorted(name for name, entry in self.left.items() if entry.why == kind):
                return reason(kind, *map(_said, names))
        return reason("passed again", *map(_said, sorted(alone))) if alone else ""

    def reds(self) -> list[TestRun]:
        """The runs that failed and were not green since, without those whose test
        files are all gone."""
        return [red for red in self.runs.values() if red.state == "failed" and (
            not red.failing or any((self.cwd / f).is_file() for f in red.failing))]

    def _text(self, rel: str) -> str:
        try:
            return (self.cwd / rel).read_text(encoding="utf-8", errors="replace")
        except OSError:
            return ""

    def _shown(self, printed: str, base: Path) -> set[str]:
        """The test files that the output *printed* shows as run: named in a line that
        is no echoed command and tells of no skipped or missing test."""
        return self._test_files_in("\n".join(
            ln for ln in printed.splitlines()
            if not re.match(r"\s*(?:>|\$|\+)\s", ln) and not re.search(r"skip|deselect|warn|no tests|not found", ln, re.I)
            and re.search(r"\.py(?:::\S+)?\s+(?:PASSED|FAILED|[.FEsxX]+(?:\s|$))|\b(?:PASS|FAIL)\b|[\u2713\u2714\u221a\u276f\u00d7]",
                          ln)), base)

    def _test_files_in(self, text: str, base: Path) -> set[str]:
        """The test files in the project that *text*, printed in *base*, names."""
        root = self.cwd.resolve()
        found = {(base / name).resolve() for name in set(_FILE_NAME.findall(text)) if test_file_kind(name)}
        return {f.relative_to(root).as_posix() for f in found if f.is_file() and f.is_relative_to(root)}

    def _covers(self, run: TestRun, rel: str) -> bool:
        """Whether *run* is known to have run the test file *rel*, or some of its tests
        when it ran a ``part``: it names the file or a folder of it, its output shows
        it, or pytest or unittest, called alone, collect it."""
        path, base = (self.cwd / rel).resolve(), run.base.resolve()
        if rel in run.files or rel in run.shown:
            return True
        if run.files or run.folders:
            return any(f in path.parents for f in run.folders) and path.suffix.lower() in run.languages()
        if base not in path.parents or path.suffix != ".py" or run.runner not in ("pytest", "unittest"):
            return False
        inside = path.relative_to(base)
        if run.runner == "pytest":
            return not _may_skip(base, inside.as_posix())
        return path.name.startswith("test") and all(
            (base / folder / "__init__.py").is_file() for folder in list(inside.parents)[:-1])

    def record(self, tool: str, args: dict, run: dict, output: str,
               complete: str = "", runner: str = "", took: float = 0.0,
               began: Optional[dict] = _NOW) -> None:
        """Take in one test run (*run* is ``agent.execution.read_test_run``'s
        answer, or has the state ``unknown`` when its result could not be read).

        *output* is what the model was shown; the run's state and *complete*, all
        it printed, become ``last_run`` (*output* when *complete* is empty).
        *runner* names what ran the tests, *took* is its time in seconds and
        *began* the files (``look``) before it, None when not known."""
        from .failure_report import failing_ids, named_failures
        from .testcalls import _ASSIGNMENT, _split, entered_folder, run_words, runner_call
        from .shown_tests import shown_tests
        from .testrunners import _makefile_target
        text, printed = complete or output or "", f"{output or ''}\n{complete}"
        ended = self.look()
        began = ended if began is _NOW else began
        self.last_run, self.last_began = (run["state"], text, tool), began
        self.unclear.clear()
        if run["state"] not in ("passed", "failed", "did not finish"):
            return
        command, label = str(args.get("command") or ""), re.search(r"<runner>([^<]*)</runner>", printed)
        if tool == "run_tests":
            runner = runner or (label.group(1) if label else "")
            everything = "./..." if runner.startswith("go") else ""
            command = f"pytest {args.get('path') or everything} {args.get('extra_args') or ''}"
        base, command = entered_folder(command, self.cwd)
        call = runner_call(command)
        moved = [part.strip() for part in _split(command)[0] if _MOVES.match(part)]
        runner, base = runner or (call.runner if call else ""), base or self.cwd
        by_make = re.fullmatch(r"make|(?:g?make|mingw32-make) test", runner)
        if by_make:
            runner, command = "make test", " ".join(_without_neutral(command))
        words = run_words(command)
        entered = [part.strip("( ") for part in moved if re.match(r"[\s(]*(?:cd|pushd)\s", part)]
        what = " ".join([*entered, *words[0]]) if words else str(args)
        if by_make and words:
            folder = args.get("path") or "."
            what = " ".join(moved) + _make_key(call.part if call and tool != "run_tests" else f"make {_makefile_target(self.cwd / folder) or 'test'} "
                             + (f'-C "{folder}" ' if os.path.normpath(folder) != "." else "")
                             + str(args.get("extra_args") or ""))
        new = TestRun(tool, dict(args), runner, run["state"], f"{runner} {base} {what}", base,
                      shown=self._shown(printed, base),
                      detail=run.get("detail", ""), text=text, began=began,
                      ended=None if began is None else ended, took=took, part=words is None or bool(entered))
        kept, unsure = words or ([], [])
        new.own_way = (new.part or base.resolve() != self.cwd.resolve() or any(map(_ASSIGNMENT.match, kept))
                       or bool(re.match(r"tox|nox|\w*make |just ", runner)))
        picks, by_name, left_out, place = False, False, False, list(kept)
        for word in unsure:
            if left_out:                    # stays in *place*: another run than one without it
                new.part = new.own_way = True
                left_out = picks = by_name = False
                continue
            left_out = bool(_LEAVES_OUT.fullmatch(word))
            target = base / word.split("::")[0]
            if by_name or "::" in word or target.exists() or _PICKS_BY_NAME.fullmatch(word) or word.startswith("-Dtest=") or (
                    not word.startswith("-") and runner.split(" ")[0] in ("cargo", "meson", "unittest")):
                new.picked.add(word)
                place = [w for w in place if w != word]
            by_name = bool(_PICKS_BY_NAME.fullmatch(word)) and "=" not in word
            if target.is_dir():
                new.folders.append(target.resolve())
                continue
            new.files |= self._test_files_in(word.split("::")[0], base)
            named = target.is_file() and bool(test_file_kind(target.name))
            new.part = new.part or "::" in word or not named
            new.own_way = new.own_way or not (named or picks or _PICKS.fullmatch(word))
            picks = bool(_PICKS.fullmatch(word)) and "=" not in word
        new.place = None if words is None or moved else tuple(sorted(place))
        if new.state == "did not finish":
            self.cut = new
            return
        within, listed = base.resolve().relative_to(self.cwd.resolve()), shown_tests(text)

        def here(names) -> set[str]:
            return {(within / n).as_posix() if _IN_FILE.match(n) else n for n in names}
        new.passed, new.skipped = here(listed.passed), here(listed.skipped)
        new.counted, new.left_out, new.parts, new.empty = listed.all, listed.left, listed.parts, listed.empty
        new.ran = listed.all - listed.left
        new.whole = listed.whole and "|" not in command
        early = new.state == "failed" and (_STOPS_EARLY.search(command) or re.search(
            r"!+ (?:Interrupted|stopping after)|INTERNALERROR", text))
        new.exact = bool(early) or words is None and bool(runner) or any(w.startswith("-") or _ASSIGNMENT.match(w) for w in kept)
        if new.state == "failed":
            shown = self._test_files_in("\n".join(
                ln for ln in printed.splitlines() if _FAILURE_LINE.search(ln) and "PASSED" not in ln), base)
            names = failing_ids(text)
            new.names = here(names)
            new.single = {n for n in new.names if ("::" in n or n in here(listed.failed)) and not _NO_TEST.search(n)}
            new.more = listed.red > max(len(names), named_failures(text))
            new.ran -= 0 if new.more else max(0, listed.red - len(names))         # one that failed twice
            in_names = {n.split("::", 1)[0] for n in new.names if _IN_FILE.match(n)}
            new.failing = {f for f in in_names if (self.cwd / f).is_file()} or shown or set(new.files)
            if not any(map(is_code, self.changed())):
                self.failed_before |= new.names or new.failing
            for rel in sorted(new.files | shown):
                self.baseline.setdefault(rel, self._text(rel))
        new.early = bool(early)
        self._take(new)
        for rel in list(self.baseline) if new.state == "passed" and not new.part else ():
            if self._covers(new, rel) and not self._removed(rel):
                self.baseline.pop(rel)

    def ended_well(self, command: str) -> bool:
        """Forget the failure of *command*, in which no test run is known, after it ended
        without an error. Whether tests pass is not known then. True when it had one."""
        ended = [key for key, red in self.runs.items()
                 if red.state == "failed" and not red.runner and red.args.get("command") == command]
        for key in ended:
            self.last_run, self.last_began = ("unknown", "", self.runs.pop(key).tool), None
        self.unclear.pop(command, None)
        return bool(ended)

    def take_over(self, other: SessionTests) -> None:
        """Take in the test runs of *other*, the record of a sub-agent that worked in the
        same folder, as if they had run here just now."""
        if other.cwd.resolve() != self.cwd.resolve() or not (other.last_run or other.unclear):
            return
        self.look()
        for run in list(other.runs.values()):
            self._take(run)
        self.left.update(other.left)
        self.lost |= other.lost
        for rel, text in other.baseline.items():
            self.baseline.setdefault(rel, text)
        self.cut = other.cut or self.cut
        self.unclear = dict(other.unclear)
        if other.last_run:
            self.last_run, self.last_began = other.last_run, other.last_began

    def _tried(self, red: TestRun) -> bool:
        """Whether a code file that was made after the task began and was there when *red*
        ended is gone now, such as a test written only to try something."""
        return any(f not in self.now and f not in (self.start or {}) and Path(f).suffix in red.languages() for f in red.ended or ())

    def _by_numbers(self, new: TestRun, red: TestRun) -> str:
        """What the totals of the green run *new* say about the tests of *red*: ``all`` when
        it ran no fewer and skipped no more, ``doubt`` when it did, "" when they do not tell:
        without totals, with more or fewer parts (cargo and Maven stop at the first that
        fails), or when *new* also ran tests that *red* did not."""
        if new.state != "passed":
            return ""
        if red.names & new.empty and not self._tried(red):
            return "doubt"
        if not (new.counted and red.counted) or new.parts < red.parts:
            return ""
        more, fewer = new.left_out > red.left_out, new.ran < red.ran
        if not (more or fewer):
            return "all"
        same = new.key == red.key
        inside = red.place is not None and red.place == new.place and red.picked <= new.picked
        return "doubt" if new.parts == red.parts and (
            more and (same or inside) or fewer and same and not self._tried(red)) else ""

    def _prove(self, names: set[str], new: TestRun, red: Optional[TestRun] = None) -> None:
        """Forget which of the failed tests *names* did not run again as far as *new*, a
        run of the same tests, shows them, and keep those it skipped, no longer has or may
        have left out. *red* is the run they failed in, None for tests kept from an earlier one."""
        stems, passed = set(map(_stem, new.passed | new.skipped | new.names)), self._passed_in(new)
        for name in names:
            before = self.left.pop(name, None)
            run = red or (before.red if before else None)
            if run is None:
                continue
            numbers, entry = self._by_numbers(new, run), NotAgain("not again", new.key, new.began, run)
            if name in new.skipped:
                # In two places at once, and skipped in one of them before: the other one failed and passes.
                if not (name in run.skipped and name in passed):
                    self.left[name] = entry
            elif name in passed and not (name in run.passed and numbers == "doubt") or _IN_FILE.match(name) and not (
                    self.cwd / name.split("::", 1)[0]).is_file():
                continue
            elif new.whole and _stem(name) not in stems:
                if name in run.single and (".go" not in new.languages() or _GO_TEST.match(name)) and not self._tried(run):
                    self.left[name] = entry._replace(why="gone") if new.state == "passed" else entry
            elif numbers == "doubt":
                self.left[name] = before or entry._replace(why="unsure again")
            elif not numbers and before and not self.moved(before.began, code=True):
                self.left[name] = before

    def _passed_in(self, new: TestRun) -> set[str]:
        """The tests that passed in *new*: those its output names, and a failed one that
        its command picks when it was the only one that ran."""
        found = set(new.passed)
        if new.state == "passed" and new.counted and not new.left_out and new.place is not None:
            within = new.base.resolve().relative_to(self.cwd.resolve())
            found |= {name for red in self.reds() for name in red.names if (new.counted == 1 or "::" in name) and any(
                _is_picked(word, name) or _is_picked((within / word).as_posix(), name) for word in new.picked)}
        return found

    def _runs_a_part_of(self, new: TestRun, red: TestRun, name: str) -> bool:
        """Whether the test *name* of *new* is the one that failed in *red*: the same
        runner in the same place, and no word but a part of its name picks the tests."""
        more = {word for word in new.picked - red.picked if not word.startswith("-")}
        return (None not in (red.place, new.place) and red.languages() == new.languages() != [] and red.base == new.base and red.place == new.place
                and (bool(_IN_FILE.match(name)) or red.picked <= new.picked and all(
                    word in name or _is_picked(word, name) for word in more)))

    def standing(self) -> tuple:
        """What ``ran_only_checks`` puts back."""
        return self.last_run, self.last_began, dict(self.unclear), dict(self.runs)

    def ran_only_checks(self, command: str, before: tuple) -> bool:
        """Say of the newest run, which passed, that its *command* runs no tests; a failed
        test the same command had is open again. When the newest run before it (*before*:
        ``standing``) had passed, that one stays the newest instead; True then."""
        key, _run = self.runs.popitem()
        if (red := before[3].get(key)) and red.state == "failed" and red.names:
            self.runs[key] = red
        if before[0] and before[0][0] == "passed":
            self.last_run, self.last_began, self.unclear = before[:3]
            return True
        self.unclear[command] = "only checks"
        return False

    def _take(self, new: TestRun) -> None:
        """Keep *new* as the newest run and forget the failures it ran again: those of
        the same command, and, unless it stopped early, of the test files it is known
        to have run whole when their failure is not bound to another command. A failure
        whose run counted more than it named stays unless *new* chose no fewer tests. A
        failed test that passed in a run of a part is only marked (``TestRun.again``)."""
        early = new.early
        self.lost = self.deleted()
        known, cut = self.runs.pop(new.key, None), self.cut
        if cut and (cut.key == new.key or not early and (
                all(self._covers(new, f) for f in cut.files) if cut.files
                else self.cut_told and new.tool and not known
                or not (cut.part or cut.folders or new.part or new.files or new.folders)
                and (cut.runner, cut.base) == (new.runner, new.base))):
            self.cut = None
        above, whole = new.base.resolve(), new.state == "passed" and not (new.part or early)
        for name, entry in list(self.left.items()):
            red, file = entry.red, name.split("::", 1)[0] if _IN_FILE.match(name) else ""
            numbers, over = self._by_numbers(new, red), above in (red.base.resolve(), *red.base.resolve().parents)
            if name in new.names or name in new.passed - new.skipped and (file or over) or (
                    whole and entry.key != new.key and name not in new.skipped and (
                        numbers == "all" and over and red.place == new.place and red.languages() == new.languages() != []
                        and (not (new.files or new.folders) or bool(red.failing) and all(self._covers(new, f) for f in red.failing))
                        or file and self._covers(new, file) and numbers != "doubt" and (
                            new.left_out <= red.left_out or bool(self.moved(entry.began, code=True))))):
                del self.left[name]
        self._prove({name for name, entry in self.left.items() if entry.key == new.key}, new)
        if known and known.state == "failed":
            self._prove(self._tests_of(known) - new.names, new, known)
        for red in self.reds():
            found = {name for name in red.names & self._passed_in(new) - new.skipped if self._runs_a_part_of(new, red, name)}
            if found and self.moved(red.again_at, code=True):
                red.again = set()
            red.again = (red.again | found) - new.names
            red.again_at = new.began if found else red.again_at
            if found and found >= self._tests_of(red) and red.picked > new.picked and not (early or red.more):       # *new* ran more
                del self.runs[red.key]
        for key, red in list(self.runs.items()) if not (new.part or early) else ():
            wide = not red.more or bool(red.files) and red.files <= new.files or not (
                new.files or new.folders) and above in (red.base.resolve(), *red.base.resolve().parents)
            gone = {f for f in red.failing if wide and not red.exact and self._covers(new, f)}
            if red.state == "failed":
                shown = red.names if self._by_numbers(new, red) == "doubt" else red.names & new.skipped
                self._prove({n for n in shown if gone and gone == red.failing or n.split("::", 1)[0] in gone}, new, red)
            red.failing -= gone
            red.names = {n for n in red.names if n.split("::", 1)[0] not in gone}
            if gone and not red.failing:
                del self.runs[key]
        self.runs[new.key] = new

    def _removed(self, rel: str) -> list[str]:
        before = self.baseline.get(rel)
        if before is None:
            return []
        text = self._text(rel)
        return removed_assertions(before, text) + [
            f"switched off by: {line}" for line in disabled_lines(before, text)]

    def weakened(self) -> dict[str, list[str]]:
        """``{file: lines}`` for every test that failed in this run and now lacks
        an assertion it had when it failed (the removed lines) or was switched
        off since (``switched off by: <line>``)."""
        found = {}
        for rel in sorted(self.baseline):
            removed = self._removed(rel)
            if removed:
                found[rel] = removed
        return found

    def _green(self, rel: str) -> bool:
        """Whether a run of the whole test file *rel* passed and no code changed
        since it began."""
        return any(run.state == "passed" and not run.part and self._covers(run, rel)
                   and not self.moved(run.began, code=True) for run in self.runs.values())

    def _needed(self, changed: list[str]) -> list[str]:
        """The test files among *changed* and the ones that cover the code files in
        it (``covering_tests``); the code files without one become ``uncovered``."""
        covering, self.uncovered = covering_tests(self.cwd, changed)
        return sorted(f for f in {*covering, *filter(test_file_kind, changed)}
                      if (self.cwd / f).is_file())

    def to_rerun(self) -> tuple[list[TestRun], list[str]]:
        """``(runs, files)`` to run before the task is done: the runs that failed and
        the newest one of each test file the task's changes need, when a file changed
        since, and the needed test files that no call of a tool is known to have run
        and none ran in a way of its own."""
        runs, files = [red for red in self.reds() if red.tool], []
        alone = [id(red) for red in runs if self.passed_again(red)]
        for rel in self._needed(self.changed()):
            if self._green(rel):
                continue
            ran = [run for run in self.runs.values() if run.tool]
            sure = [run for run in ran if not run.part and self._covers(run, rel)]
            runs += [run for run in sure[-1:] if run not in runs]
            if not sure and not any(run.own_way and run.base.resolve() in (self.cwd / rel).resolve().parents
                                    for run in ran):
                files.append(rel)
        files += sorted({f for red in self.open_reds() if not red.tool and self.moved(red.ended) for f in red.failing
                         if f not in files and (self.cwd / f).is_file() and not any(self._covers(run, f) for run in runs)})
        return [run for run in runs if (self.moved(run.ended) or id(run) in alone) and not run.why], files

    def passes(self) -> bool:
        """Whether the tests are proven to pass: the newest run passed, no code, test
        or configuration file changed since it began, no failure is open, and every
        changed file has test files that are all green or was tested ``_in_full``."""
        if (not self.whole or self.unclear or not self.last_run or self.last_run[0] != "passed"
                or self.reds() or self.left or self.moved(self.last_began, code=True)):
            return False
        changed = [p for p in self.changed() if _COUNTED.search(p)]
        needed = self._needed(changed)
        tested = {p for p in changed if test_file_kind(p)} | set(_code_files(changed)) - set(self.uncovered)
        self.unproven = [f for f in needed if not self._green(f)] + [
            p for p in changed if p not in tested and not self._in_full(p)]
        return not self.unproven

    def _in_full(self, rel: str) -> bool:
        """Whether a runner of the language of *rel*, of any for a file of none,
        passed when called alone in a folder above it and no code changed since. One
        in the folder of another package does not count, nor ``go test`` without
        ``./...`` for a file in a folder below."""
        above, suffix = (self.cwd / rel).resolve().parents, Path(rel).suffix.lower()
        known = {ending for tool in languages.TEST_TOOLS for ending in tool.covers}
        for run in self.runs.values():
            base, covered = run.base.resolve(), run.languages()
            if (run.state == "passed" and not (run.part or run.files or run.folders) and base in above
                    and covered and (suffix in covered or suffix not in known)
                    and not self.moved(run.began, code=True)):
                below = above[:list(above).index(base)]
                if not any((folder / name).is_file() for folder in below
                           for name in ("package.json", "go.mod", "Cargo.toml")) and not (
                        below and run.runner == "go" and "./..." not in run.key):
                    return True
        return False

    def settle(self, outcome: SessionRun, began: Optional[dict] = _NOW) -> None:
        """Remember the outcome of the pre-done run of *outcome.files*, which began
        with the files *began*. A run that passed, failed or did not finish becomes
        ``last_run``, with the output of its failing runs when it failed."""
        ended = self.look()
        began = ended if began is _NOW else began
        ran = {f for f in outcome.files if f not in outcome.unrun}
        self.result = {"state": outcome.state, "files": sorted(ran) or list(outcome.files),
                       "unrun": list(outcome.unrun), "missing": list(outcome.missing)}
        if outcome.state in ("passed", "failed", "unfinished"):
            failed = "\n\n".join(text for _members, _code, text in outcome.failed_runs)
            self.last_run = (outcome.state, failed or outcome.output or "", None)
            self.last_began = began
            if outcome.state == "passed":
                self.unclear = {command: why for command, why in self.unclear.items() if why != "only checks"}
        if outcome.state == "unfinished":
            self.cut = TestRun("", {}, "", outcome.state, f"own {outcome.files}", self.cwd, set(outcome.files),
                               text=outcome.output or "")
        from .failure_report import failing_ids
        runs = [(members, 0, "") for members in outcome.passed_runs or [sorted(ran)] * (outcome.state == "passed")]
        runs += outcome.failed_runs if outcome.state == "failed" else []
        for members, code, text in runs:
            names = set(failing_ids(text)) if code else set()
            hit = {n.split("::", 1)[0] for n in names} & set(members) or set(members)
            self._take(TestRun(
                "", {}, "", "failed" if code else "passed", f"own {members}", self.cwd, set(members), names=names,
                failing=hit if code else set(), detail=f"exit {code}", text=text, began=began, ended=ended))


def cut_short(last_run: Optional[tuple]) -> str:
    """How the newest test run (``SessionTests.last_run``) was stopped before its
    end, "" when it was not."""
    if not last_run or last_run[0] not in ("did not finish", "unfinished"):
        return ""
    text = last_run[1] or ""
    idle = re.search(r"no output for (\d+)s|after (\d+)s\s+without output", text)
    if idle:
        return f"stopped after {idle.group(1) or idle.group(2)} s without output"
    limit = re.search(r"timed out after (\d+)", text)
    return f"stopped after {limit.group(1)} s" if limit else "stopped"


def is_code(rel: str) -> bool:
    from .agent.constants import _CODE_EXTS
    return Path(rel).suffix.lower() in _CODE_EXTS


def _code_files(written: list[str]) -> list[str]:
    """The written Python and JavaScript/TypeScript files that are not test files."""
    return sorted({Path(p).as_posix() for p in written
                   if Path(p).suffix in _CODE_SUFFIXES and not test_file_kind(p)
                   and Path(p).name != "conftest.py"})


def _test_files(cwd: Path) -> list[str]:
    """Every test file under *cwd* (``test_file_kind``), skipping tool and
    dependency folders, at most ``_MAX_TEST_FILES_SCANNED`` of them."""
    found: list[str] = []
    for root, dirs, names in os.walk(cwd):
        dirs[:] = sorted(d for d in dirs if d not in _SKIPPED_DIRS)
        for name in sorted(names):
            if test_file_kind(name):
                found.append((Path(root) / name).relative_to(cwd).as_posix())
                if len(found) >= _MAX_TEST_FILES_SCANNED:
                    return found
    return found


def _python_patterns(rel: str) -> tuple[re.Pattern, re.Pattern]:
    """``(name, import)`` patterns of the test files that cover the Python file
    *rel*: a test named for it, and one that imports or names its module."""
    path = Path(rel)
    parts = list(path.with_suffix("").parts)
    stem = parts[-1]
    if stem == "__init__" and len(parts) > 1:
        parts = parts[:-1]
        stem = parts[-1]
    dotted = re.escape(".".join(parts))
    name = re.compile(
        rf"(?:^|/)(?:test_{re.escape(stem)}(?:_\w+)?|{re.escape(stem)}_test)\.py$")
    imports = [rf"(?<![\w.]){dotted}\b"]
    if len(parts) > 1:
        package = re.escape(".".join(parts[:-1]))
        imports.append(
            rf"from\s+{package}\s+import\s+(?:\([^)]*|[^\n(]*)\b{re.escape(stem)}\b")
    return name, re.compile("|".join(imports))


def _js_patterns(rel: str) -> tuple[re.Pattern, re.Pattern]:
    """The ``(name, import)`` patterns of the test files that cover the
    JavaScript or TypeScript file *rel*."""
    stem = re.escape(Path(rel).stem)
    name = re.compile(rf"(?:^|/){stem}\.(?:test|spec)\.\w+$")
    imports = re.compile(rf"""(?:from|require\()\s*['"][^'"]*[/.]{stem}(?:\.\w+)?['"]""")
    return name, imports


def covering_tests(cwd: Path, written: list[str]) -> tuple[list[str], list[str]]:
    """``(tests, uncovered)``: the test files that cover the code files in
    *written* (a test named for the file, or one that imports its module), at most
    ``_MAX_COVERING_PER_FILE`` per file with the named ones first, and the written
    code files no test was found for."""
    code = _code_files(written)
    if not code:
        return [], []
    candidates = _test_files(cwd)
    texts: dict[str, str] = {}

    def text_of(rel: str) -> str:
        if rel not in texts:
            try:
                with open(cwd / rel, encoding="utf-8", errors="replace") as handle:
                    texts[rel] = handle.read(_MAX_TEST_BYTES)
            except OSError:
                texts[rel] = ""
        return texts[rel]

    tests: list[str] = []
    uncovered: list[str] = []
    for rel in code:
        kind = _CODE_SUFFIXES[Path(rel).suffix]
        name, imports = _python_patterns(rel) if kind == "python" else _js_patterns(rel)
        same_kind = [t for t in candidates if test_file_kind(t) == kind]
        named = [t for t in same_kind if name.search(t)]
        imported = [t for t in same_kind if t not in named and imports.search(text_of(t))]
        mine = (named + imported)[:_MAX_COVERING_PER_FILE]
        if mine:
            tests += [t for t in mine if t not in tests]
        else:
            uncovered.append(rel)
    return tests, uncovered


@dataclass
class SessionRun:
    """The result of :func:`run_session_tests`: *state* is ``passed``, ``failed``,
    ``unfinished`` (the tool stopped a run that printed nothing, which is no
    verdict on the tests) or ``inconclusive`` (nothing ran or nothing was
    collected)."""
    state: str
    files: list = field(default_factory=list)
    unrun: list = field(default_factory=list)
    output: str = ""
    detail: str = ""
    failed_runs: list = field(default_factory=list)
    passed_runs: list = field(default_factory=list)
    missing: list = field(default_factory=list)      # what a package needs and does not have


def _group(files: list[str]) -> tuple[dict[str, list[str]], list[str]]:
    groups: dict[str, list[str]] = {}
    other = []
    for rel in files:
        kind = test_file_kind(rel)
        if kind is None:
            other.append(rel)
        else:
            groups.setdefault(kind, []).append(rel)
    return groups, other


def _runs(cwd: Path, files: list[str]) -> tuple[dict[tuple[str, str], list[str]], list[str]]:
    """The test *files* by their kind and the folder below *cwd* they run in, that of the
    nearest package.json for JavaScript and "" for *cwd*; and the ones of no kind."""
    groups, other = _group(files)
    runs: dict[tuple[str, str], list[str]] = {}
    for kind, found in groups.items():
        for rel in found:
            own = next((str(folder) for folder in list(Path(rel).parents)[:-1]
                        if kind == "js" and (cwd / folder / "package.json").is_file()), "")
            runs.setdefault((kind, own), []).append(rel)
    return runs, other


def _not_installed(folder: Path) -> str:
    """A package the one in *folder* needs, the one its test script starts if it names one,
    when none are installed there or in a folder above; else ""."""
    try:
        package = json.loads((folder / "package.json").read_text(encoding="utf-8"))
        needs = [*package.get("devDependencies", {}), *package.get("dependencies", {})]
        script = str(package["scripts"]["test"]).split()
    except (OSError, ValueError, AttributeError, LookupError, TypeError, RecursionError):
        return ""
    if any((above / "node_modules").is_dir() or (above / ".pnp.cjs").is_file() for above in (folder, *folder.parents)):
        return ""
    return next((name for name in needs if name in script), needs[0] if needs else "")


def _command(cwd: Path, kind: str, files: list[str], top: Optional[Path] = None):
    """``(argv, None)`` that runs *files* with the runner of *kind* of the project or
    package in *cwd*, or ``(None, reason)``. *top* is the project a package is part of."""
    from .tools import shell
    if kind == "python":
        cmd = shell._python_test_command(cwd)
        if shell._is_python_pytest(cmd):
            found = shell.find_project_python(cwd)
            if found.python is None:
                return None, found.reason
        args: list[str] = []
        if shell._is_python_unittest(cmd):
            for rel in files:
                args += shell._unittest_target(cwd, rel)
        else:
            args = list(files)
        return shell._append_caller_args(cmd, args), None
    if not (cwd / "package.json").exists() or not shell._has_js_test_script(cwd):
        return None, "the project has no npm test script"
    if top not in (None, cwd) and (needed := _not_installed(cwd)):
        return None, f"{needed} is not installed"
    from .testrunners import NotRunnable
    try:
        cmd = shell._js_test_command(cwd, "yarn" if "yarn" in map(shell._package_manager, (cwd, top or cwd)) else "npm")
    except NotRunnable as e:
        return None, str(e)
    return shell._append_caller_args(cmd, list(files)), None


def _takes_files(cwd: Path) -> bool:
    """Whether the ``test`` script of the package in *cwd* ends in a runner that runs
    the test files it is given."""
    from .tools.shell import _last_command_of
    try:
        script = json.loads((cwd / "package.json").read_text(encoding="utf-8"))["scripts"]["test"]
    except (OSError, ValueError, KeyError, TypeError, RecursionError):
        return False
    return bool(re.search(r"\b(?:jest|vitest|mocha|ava)\b|\bnode\s.*--test\b", _last_command_of(str(script))))


def runners_of(cwd: Path) -> list[tuple[list[str], str]]:
    """The command that runs each kind of test file found under *cwd*, and each package
    below, with the folder it runs in ("" for *cwd*)."""
    found = ((_command(Path(cwd) / own, kind, [], Path(cwd))[0], own.replace("\\", "/"))
             for kind, own in _runs(Path(cwd), _test_files(Path(cwd)))[0])
    return [(command, own) for command, own in found if command]


def run_session_tests(cwd: Path, files: list[str],
                      cancel: Optional[Callable[[], bool]] = None) -> SessionRun:
    """Run the test *files* (relative to *cwd*), each language with the
    project's own runner and JavaScript in the folder of its own package.json, stopping a run only when it prints nothing and uses no CPU for
    ``TEST_IDLE_TIMEOUT_S`` seconds. A file no runner here collects, or that a
    green script of the project does not seem to have run, is listed in ``unrun``."""
    from .testcalls import PASSED, all_skipped, verdict
    from .tools import shell
    from .tools.base import _partial_on_timeout, run_subprocess
    runs, other = _runs(cwd, files)
    outcome = SessionRun(state="inconclusive", files=list(files), unrun=list(other))
    states, outputs = [], []
    for (kind, own), members in runs.items():
        at = cwd / own
        cmd, reason = _command(at, kind, [Path(rel).relative_to(own).as_posix() for rel in members], cwd)
        if cmd is None:
            outcome.unrun += members
            if own and (needed := _not_installed(at)):
                outcome.missing.append(f"{needed} ({own})".replace("\\", "/") if len(runs) > 1 else needed)
            outputs.append(f"not run ({kind}): {reason}")
            continue
        try:
            launch = shell._launch_form(cmd)
        except shell.CommandNotRunnable as e:
            outcome.unrun += members
            outputs.append(f"not run ({kind}): {e}")
            continue
        result = run_subprocess(launch, at, timeout=None, cancel=cancel,
                                idle_timeout=TEST_IDLE_TIMEOUT_S)
        text = f"{result.stdout or ''}{result.stderr or ''}".strip()
        if result.not_found or result.error is not None:
            outcome.unrun += members
            outputs.append(f"not run ({kind}): {result.error or cmd[0] + ' not found'}")
        elif result.cancelled:
            outcome.unrun += members
            outputs.append("stopped before the tests finished")
        elif result.timed_out:
            states.append("unfinished")
            outputs.append(f"{members}: stopped by the tool after {TEST_IDLE_TIMEOUT_S}s "
                           f"without output{_partial_on_timeout(result)}")
        elif shell._collected_nothing(cmd, result.returncode, text):
            outcome.unrun += members
            outputs.append(f"{members}: collected no tests")
        elif result.returncode == 0:
            said = "\n".join(ln for ln in text.splitlines() if not ln.startswith(">"))
            if all_skipped(text) or kind == "js" and not (
                    any(Path(m).name in said for m in members) or _takes_files(at) and verdict(said) == PASSED):
                outcome.unrun += members
                outputs.append(f"{members}: nothing shows that they ran")
            else:
                states.append("passed")
                outcome.passed_runs.append(list(members))
        else:
            states.append("failed")
            outputs.append(f"{members} (exit {result.returncode}):\n{text}")
            outcome.failed_runs.append((list(members), result.returncode, text))
    outcome.output = "\n\n".join(outputs)
    if "failed" in states:
        outcome.state = "failed"
    elif "unfinished" in states:
        outcome.state = "unfinished"
    elif "passed" in states:
        outcome.state = "passed"
    return outcome


def weakened_feedback(weakened: dict[str, list[str]]) -> str:
    """The message that hands the model the assertions its failing tests lost."""
    lines = []
    for rel, removed in weakened.items():
        lines.append(f"- {rel}:")
        lines += [f"    {line}" for line in removed[:_MAX_SHOWN]]
        if len(removed) > _MAX_SHOWN:
            lines.append(f"    ... and {len(removed) - _MAX_SHOWN} more")
    return (
        "[tests weakened] A test of yours failed earlier in this task, and it now "
        "checks less (assertions removed, or the test switched off):\n"
        + "\n".join(lines) + "\n"
        "A failing assertion shows what the code does wrong. Fix the code so the "
        "assertion holds. Keep the assertion unless it was wrong; if it was, say "
        "in your answer why it was wrong and what the right one is.")


def unfinished_feedback(outcome: SessionRun) -> str:
    """The message that tells the model its tests were stopped by the tool."""
    tail = (outcome.output or "").strip()[-1500:] or "(no output)"
    return (
        f"[tests] Before finishing, the tests of this task ({', '.join(outcome.files)}) "
        f"were started and the tool stopped them before they finished:\n{tail}\n\n"
        "This is a limit of the tool and not a test failure: the run did not finish and "
        "says nothing about your change. Run the tests yourself with a smaller selection "
        "and answer from their result.")


KEEP_FIXING = "[keep fixing]"      # how the message of keep_fixing_request starts


def keep_fixing_request(task: str) -> str:
    """The message of a person who asks to go on with *task* until its tests pass."""
    return (f"{KEEP_FIXING} The person asks you to go on with this task until the tests that fail pass. If the task "
            "said to wait, or only to run or report something, that is over now. What it told you to leave alone or "
            "not to use, by name (a file, a folder, a test, a package, a command), still holds. If the tests cannot "
            f"pass without that, say so and change nothing. The task was:\n{task}")


def tests_feedback(outcome: SessionRun) -> str:
    """The message that hands the model the red result of the pre-done run: for
    each failing run its summary line and every failing test with its own
    assertion and traceback (:func:`failure_report`)."""
    from .failure_report import TOTAL_BUDGET, failure_report
    runs = outcome.failed_runs
    if runs:
        share = TOTAL_BUDGET // len(runs)
        report = "\n\n".join(
            f"{', '.join(members)} (exit {code}):\n{failure_report(text, share)}"
            for members, code, text in runs)
    else:
        report = failure_report(outcome.output, TOTAL_BUDGET)
    return (
        f"[tests] Before finishing, the tests of this task ({', '.join(outcome.files)}) "
        f"were run and they fail:\n{report}\n\n"
        "Diagnose the real cause and fix the code. Do not remove or loosen an "
        "assertion to make a test pass.")
