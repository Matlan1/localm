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
import os
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable, NamedTuple, Optional

from . import languages
from .shown_tests import Shown, shown_tests
from .testrunners import TEST_IDLE_TIMEOUT_S

# The code whose covering tests are looked up: ending -> test family.
_CODE_SUFFIXES = {ending: lang.test_family for lang in languages.ALL if lang.test_files for ending in lang.used_in("reminded")}
_SUFFIX = "(?:" + "|".join(ending[1:] for ending in _CODE_SUFFIXES) + ")"
_FILE_NAME = re.compile(rf"(?<![\w/.\\-])((?:[A-Za-z]:)?[/\\]?(?:[\w.-]+[/\\])*[\w.-]+\.{_SUFFIX})\b")
# A line of a runner's output that reports a failure or shows where one happened.
_FAILURE_LINE = re.compile(
    rf"\bFAILED\b|\bERROR\b|^\s*FAIL\s|Error\b|Traceback|\.{_SUFFIX}:(?:line )?\d+|^E ")
# The test families whose runners name a file with its folder and run the files they are given.
_BY_FILE = ("python", "js")
_TESTED = frozenset(ending for tool in languages.TEST_TOOLS for ending in tool.covers)
# An option that picks some of the tests; the word after it is its value.
_PICKS = re.compile(r"-[kmt]|--(?:lf|last-failed|ff|failed-first|sw|stepwise|deselect|grep|filter"
                    r"|testNamePattern|test-name-pattern)(?:=.*)?")

_MAX_SHOWN = 5
_MAX_COVERING_PER_FILE = 15
_MAX_TEST_FILES_SCANNED = 5000
_MAX_TEST_BYTES = 400_000
_SKIPPED_DIRS = languages.folders("session_tests", ".localcoder")
# The code, test and configuration files whose change outdates a test run.
_COUNTED = re.compile(
    r"\.(?:pyi?|[mc]?[jt]sx?|vue|svelte|go|rs|java|kts?|scala|groovy|gradle|cs|fs[ix]?|vb|cc?|c(?:pp|xx)|hh?|h(?:pp|xx)|rb|php"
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
    runs of a part, the newest of which began with the files *again_at*. *unnamed* is True when it does not say which tests passed."""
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
    unnamed: bool = False

    def languages(self) -> list[str]:
        """The suffixes of the code files its runner runs the tests of."""
        return [ending for tool in languages.TEST_TOOLS if re.match(tool.labels, self.runner)
                for ending in tool.covers]

    def flat(self) -> bool:
        """Whether it is a ``go test`` that leaves out the folders below those it names."""
        return self.runner.startswith("go") and self.tool != "run_tests" and "..." not in self.key

    def reaches(self, path: Path) -> bool:
        """Whether, with no file or folder in its command, it takes in the file *path*: a runner of its language, of any
        for a file of none, in a folder above it, that of no other package, with ``flat`` in the same folder."""
        above, base, suffix = list(path.parents), self.base.resolve(), path.suffix.lower()
        covered = self.languages()
        if self.files or self.folders or base not in above or not covered or suffix not in covered and suffix in _TESTED:
            return False
        below = above[:above.index(base)]
        return not (below and self.flat()) and not any(
            (folder / name).is_file() for folder in below for name in ("package.json", "go.mod", "Cargo.toml"))

    def label(self) -> str:
        """The failing tests by name, at most three, else the files or the
        command."""
        shown = list(map(_said, sorted(self.names)))
        if not shown:
            what = self.command()[:80]
            return f"{what} ({self.detail})" if self.detail else what
        more = len(shown) - _NAMES_SHOWN
        return ", ".join(shown[:_NAMES_SHOWN]) + (f" and {more} more" if more > 0 else "")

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
_CHOOSES = re.compile(rf"(?:{_PICKS_BY_NAME.pattern}|--run|--tests?)(?:=.*)?|-Dtest=.*")
# A command that runs what was built before, and the endings of what a build makes.
_BUILDS_NOTHING = re.compile(r"(?:^|[\s/\\])ctest(?:\.exe)?(?=\s|$)(?!.*--build-and-test)|\s--no-(?:re)?build\b")
_ALONE_MAX = 5      # test files that are run one by one
_BUILT = re.compile(r"\.(?:o|obj|a|lib|so|dylib|dll|exe|pdb)$")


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


# A text in quotes on one line.
_QUOTED = r""""(?:\\.|[^"\\\n])*"|'(?:\\.|[^'\\\n])*'"""


def _code_lines(text: str, rel: str, lang: languages.Language) -> list[str]:
    """The lines of *text*, that of the file *rel* in *lang*, each empty when it is no code of a test: it begins inside a block comment or
    a text over several lines (``Language.no_code``), or the tests of a file of code begin below it (``Language.test_part``)."""
    lines, at = text.splitlines(), 0
    marks = "|".join(map(re.escape, lang.lexer.line_comments if lang.lexer else ("//",)))
    raw = r"|`(?:\\.|[^`\\])*`" if lang.lexer and lang.lexer.backtick else ""
    for found in re.finditer(rf"(?P<none>{lang.no_code})|{_QUOTED}{raw}|(?:{marks})[^\n]*", text):
        if found.group("none"):
            first = at = text.count("\n", 0, found.start())
            at += found.group(0).count("\n")
            lines[first + 1:at + 1] = [""] * (at - first)
    if lang.test_part and not test_file_kind(rel) and (part := re.search(lang.test_part, text, re.M)):
        before = text.count("\n", 0, part.start())
        lines[:before] = [""] * before
    return lines


def lines_only_in(text: str, other: str, rel: str, what: str) -> list[tuple[int, str]]:
    """The lines of *text* that match the pattern *what* (``asserts`` or ``switches_off``) of the language of the
    file *rel* and that *other* does not have, each with its number and stripped, in order. A line counts once per occurrence,
    whitespace differences do not matter, and a comment line counts only when the pattern matches from its start."""
    from .versioncheck import line_map
    lang = languages.of_file(rel)
    if lang is None or not getattr(lang, what):
        return []
    pattern = re.compile(getattr(lang, what))
    marks = lang.lexer.line_comments if lang.lexer else ("#", "//")
    comment = re.compile(rf"\s*(?:{'|'.join(map(re.escape, marks))}|/\*|\*[\s/])")
    lines, there = _code_lines(text, rel, lang), list(map(_squash, _code_lines(other, rel, lang)))
    said = list(map(_squash, lines))
    same, remaining, found = line_map(there, said), Counter(there), []
    remaining.subtract(said[row] for row in same)
    for row, line in enumerate(lines):
        if row in same or not pattern.search(line) or comment.match(line) and not pattern.match(line):
            continue
        if remaining[said[row]] > 0:
            remaining[said[row]] -= 1
        else:
            found.append((row + 1, line.strip()))
    return found


# A value: a number, a text, a truth value, nothing, a constant.
_VALUE = r"""-?\b\d[\w.]*|(?P<q>["'`])(?:\\.|(?!(?P=q))[^\\])*(?P=q)|\b(?:[Tt]rue|TRUE|[Ff]alse|FALSE|None|NULL|null|nullptr|nil|undefined)\b""" \
         r"|\b(?!ANY\b)[A-Z][A-Z\d_]+\b|\b[A-Z]\w*(?:(?:::|\.)[A-Z]\w*)+\b"
_VALUE_OR_BRACKET = re.compile(rf"(?P<value>{_VALUE})|(?P<open>[(\[{{])|(?P<close>[)\]}}])")
_GENERIC = r"<[\w:.,\s*&\[\]?]*>"
# The name that stands before a bracket, with what it is called on: ".not.toBe", "Is.Not.EqualTo", "std::string".
_CALLED = re.compile(rf"([\w.:?$]*\w[!']?)(?:{_GENERIC})?\s*$")
# What a value may stand in as the expected one: an assertion, a comparison, a condition, a list, a wrapper.
_HOLDS = re.compile(r"(?i)(?:\w*(?:assert|expect|require|check|equal|fail)\w*|(?:to|should)?_?(?:be|is|eq|that)|(?:to_?)?ha(?:s|ve)_?(?:size|length|count)"
                    r"|deepeq\w*|str(?:case)?n?cmp|if|elif|else|return|new|and|or|not|in|test|it|ok|err|some|of|from|\w*list(?:of)?|set(?:of)?|tuple|vec|vector"
                    r"|array\w*|string|(?:big)?decimal|date(?:time)?|fatal\w*|error\w*)[!']?")
_LISTS = re.compile(r"#(?:\s*[,:]\s*#)+|([\[{])\s*#?\s*(?=[\]}])|\b(?:Ok|Err|Some)\(\s*(?:#|\(\)|)\s*\)")
_NOTHING = r"(?:None|nil|null|nullptr|NULL)\b"
_BRANCH = re.compile(r"(?:\} else )?if\b")            # one that fails the test
# The words in the name of an assertion that another value can make easier to meet: a bound, a tolerance, a part of a text, "not equal".
_LOOSE = frozenset("not ne strne strcasene ge gt le lt almost close near nearly approx greater less more range between within delta in contain contains "
                   "containing include includes match matches start starts end ends prefix suffix".split())


def _what_it_checks(line: str) -> tuple[str, bool]:
    """The assertion *line* with ``#`` for each value it expects, and whether one of them stands in a loose comparison.
    What goes into the thing that is checked stays: the argument of its call, an index, and so does a tolerance."""
    line = re.sub(r"(?i)\b((?:assert|expect)\w*?[._]?(?:is)?_?|is[._])(?:true|false)\b|\b(is_)(?:ok|err)\b", r"\1\2#", line)
    said, at, loose = "", 0, False
    inside: list[list] = [[True, "", 0, False]]     # of each open bracket: may it hold a value, its name, its commas, a number before
    for m in _VALUE_OR_BRACKET.finditer(line):
        before, after, gap = line[:m.start()], line[m.end():], line[at:m.start()]
        said, at, word = said + gap, m.end(), m.group(0)
        inside[-1][2] += gap.count(",")
        if m.group("open"):
            name = found.group(1) if (found := _CALLED.search(before)) else ""
            last = re.split(r"[.:]+", name)[-1]
            inside.append([word == "{" or (last == "vec!" or not re.search(r"[\w)\]\"']$", before) if word == "[" else not name or bool(_HOLDS.fullmatch(last))), name, 0, False])
        elif m.group("close"):
            inside = inside[:-1] if len(inside) > 1 else inside
        else:
            number, infix, (_, name, commas, counted) = word[-1].isalnum() and word.lstrip("-")[0].isdigit(), re.search(r"([\w']+) $", before), inside[-1]
            if all(ok for ok, *_ in inside) and not re.search(r"(?:[-+*/%^~]|(?<!&)&|\w=)\s*$", before) and not re.match(
                    r"\s*(?:[-+*/%^(\[]|:\w|\.(?!(?:to_string|to_owned|into|toString)\(\))\w)", after) and (not infix or _HOLDS.fullmatch(infix.group(1))) and not (
                    number and commas >= 2 and counted and after.startswith(")") and re.search(r"(?i)equal|eq\b", name)):
                word = "#"
                loose = loose or any({w.lower() for w in re.findall(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+", called)} & _LOOSE for _, called, *_ in inside)
                inside[-1][3] = counted or number and commas < 2
        said += word
    said, before = said + line[at:], ""
    while said != before:
        said, before = _LISTS.sub(lambda m: m.group(1) or "#", said), said
    return re.sub(r"\bis (?=#)", "== ", said), loose


def _expects_other(old: str, new: str) -> bool:
    """Whether the assertion *new* checks the same as *old*, as strictly, and only expects another value."""
    old, new = (re.sub(rf"({_QUOTED})|\s(?:#|//)\s.*", r"\1", _squash(line)[:1000]) for line in (old, new))      # without the comment behind
    branch = _BRANCH.match(old)
    exact, other = ("!=", "==") if branch else ("==", "!=")
    old = re.sub(rf"(?:{other}=?|{'(?!)' if branch else 'is not'}) (?={_NOTHING})", f"{exact} ", old)
    if not re.search(r"[=!<>]=|[<>]|\b(?:in|is)\b", new):
        new = re.sub(r"(\bassert(?:!\(|(?!!)\s*\(?)\s*)(?:not\s+|!)", r"\1", new)
    (was, loose), (now, _) = map(_what_it_checks, (old, new))
    checked = old.startswith(".") or any(w == "err" or not _HOLDS.fullmatch(w) for w in re.findall(r"[A-Za-z_]\w*", was))
    bare = re.sub(rf"{_QUOTED}|(?<=\w){_GENERIC}(?=\s*[({{])", "", was)
    return was == now and checked and not (loose or other in bare or re.search(
        r"(?<![-=|<>@])[<>](?![-<>@|])|\bin\b", bare) or not branch and re.search(r"\bnot\b(?!')|(?<![\w=!])!(?=[\w(])", bare) or re.search(
        r"(?i)(?:assert|expect|require|check|is)\w*?[._]?(?:is)?_?false\W.*(?:==|equal)", old))


def test_file_kind(path: str, cwd: Optional[Path] = None) -> Optional[str]:
    """The test family (``python``, ``js``, ``go`` ...) of a file that is named like a test file; with *cwd*, the folder
    *path* is relative to, also of one whose text holds tests (``Language.test_inside``). None for any other file."""
    kind, lang = languages.test_family(path), languages.of_file(path)
    if not kind and cwd is not None and lang and lang.test_inside:
        with contextlib.suppress(OSError):   # a file that is gone holds no tests
            text = (cwd / path).read_text(encoding="utf-8", errors="replace")
            kind = lang.test_family if re.search(lang.test_inside, text, re.MULTILINE) else ""
    return kind or None


def files_state(cwd: Path) -> Optional[dict]:
    """``{path: (size, time of the last change)}`` of the code, test and
    configuration files under *cwd* without what git ignores, or without tool,
    build and dot folders where git cannot tell. None for a folder with more than
    ``_MAX_ENTRIES`` entries."""
    from .tools.git import run_git
    listed = run_git(("ls-files", "-z", "-o", "-i", "--exclude-standard", "--directory"), cwd, timeout=10)
    ignored = {path.rstrip("/") for path in str(listed.stdout or "").split("\0")}
    by_git = listed.returncode == 0 and not listed.timed_out and "." not in ignored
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
        for entry in entries:
            rel = folder + entry.name
            if by_git and rel in ignored:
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
        self.unnamed = False               # whether some of it is covered only by runs that name no passed test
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
        """The test files in the project that *text*, printed in *base*, names. Where runners leave the folder out (all
        but ``_BY_FILE``), a name that is no file there stands for all files of that name, or those in its folders."""
        root, found = self.cwd.resolve(), set()
        for name in {name.replace("\\", "/") for name in _FILE_NAME.findall(text)}:
            file = (base / name).resolve()
            if file.is_file():
                found |= {file.relative_to(root).as_posix()} if file.is_relative_to(root) else set()
            elif _CODE_SUFFIXES[file.suffix] not in _BY_FILE:
                named = {f for f in self.now if f.rsplit("/", 1)[-1] == name.rsplit("/", 1)[-1]}
                found |= {f for f in named if f"/{name}".endswith(f"/{f}") or f.endswith(f"/{name}")} or named
        return {f for f in found if test_file_kind(f, self.cwd)}

    def _covers(self, run: TestRun, rel: str) -> bool:
        """Whether *run* is known to have run the test file *rel*, or some of its tests
        when it ran a ``part``: it names the file or a folder of it (one above only without ``flat``), its output
        shows it, or, called alone, it is pytest or unittest and collects it, or a runner of another language than
        Python and JavaScript that ``reaches`` it."""
        path, base = (self.cwd / rel).resolve(), run.base.resolve()
        if rel in run.files or rel in run.shown:
            return True
        if run.files or run.folders:
            return any(f in ([path.parent] if run.flat() else path.parents) for f in run.folders) and (
                path.suffix.lower() in run.languages())
        if _CODE_SUFFIXES.get(path.suffix) not in _BY_FILE:
            return run.reaches(path)
        if base not in path.parents or path.suffix != ".py" or run.runner not in ("pytest", "unittest"):
            return False
        inside = path.relative_to(base)
        if run.runner == "pytest":
            return not _may_skip(base, inside.as_posix())
        return path.name.startswith("test") and all(
            (base / folder / "__init__.py").is_file() for folder in list(inside.parents)[:-1])

    def record(self, tool: str, args: dict, run: dict, output: str,
               complete: str = "", runner: str = "", took: float = 0.0,
               began: Optional[dict] = _NOW, found: bool = False) -> None:
        """Take in one test run (*run* is ``agent.execution.read_test_run``'s
        answer, or has the state ``unknown`` when its result could not be read).

        *output* is what the model was shown; the run's state and *complete*, all
        it printed, become ``last_run`` (*output* when *complete* is empty).
        *runner* names what ran the tests, *took* is its time in seconds and
        *began* the files (``look``) before it, None when not known. *found* is True for the command localm found for
        the project, which runs all its tests whatever its words are."""
        from .testcalls import _ASSIGNMENT, _split, entered_folder, run_words, runner_call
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
            target = base / re.sub(r"[/\\]\.\.\.$", "", word.split("::")[0])
            if by_name or "::" in word or target.exists() or _PICKS_BY_NAME.fullmatch(word) or word.startswith("-Dtest=") or (
                    not word.startswith("-") and runner.split(" ")[0] in ("cargo", "meson", "unittest")):
                new.picked.add(word)
                place = [w for w in place if w != word]
            by_name = bool(_PICKS_BY_NAME.fullmatch(word)) and "=" not in word
            if target.is_dir():
                new.folders.append(target.resolve())
                continue
            new.files |= self._test_files_in(word.split("::")[0], base)
            named = target.is_file() and bool(test_file_kind(target.as_posix()))
            new.part = new.part or "::" in word or not named
            new.own_way = new.own_way or not (named or picks or _CHOOSES.fullmatch(word) or word in new.picked and runner.startswith("cargo"))
            picks = bool(_CHOOSES.fullmatch(word)) and "=" not in word
        new.place = None if words is None or moved else tuple(sorted(place))
        if call and tool != "run_tests" and _BUILDS_NOTHING.search(call.part) and self._changed_since_built():
            new.part, new.own_way = True, False
        if found and not new.files:
            new.files, new.folders, new.part, new.own_way = set(), [], False, bool(by_make)
        if new.state == "did not finish":
            self.cut = new
            return
        listed = self._count(new)
        new.unnamed = not listed.passed and any(tool.hides_passed and re.match(tool.labels, runner) for tool in languages.TEST_TOOLS)
        new.whole = listed.whole and "|" not in command
        early = new.state == "failed" and (_STOPS_EARLY.search(command) or re.search(
            r"!+ (?:Interrupted|stopping after)|INTERNALERROR", text))
        new.exact = bool(early) or words is None and bool(runner) or any(w.startswith("-") or _ASSIGNMENT.match(w) for w in kept)
        if new.state == "failed":
            shown = self._test_files_in("\n".join(
                ln for ln in printed.splitlines() if _FAILURE_LINE.search(ln) and "PASSED" not in ln), base)
            in_names = {n.split("::", 1)[0] for n in new.names if _IN_FILE.match(n)}
            new.failing = {f for f in in_names if (self.cwd / f).is_file()} or shown or set(new.files)
            if not any(map(is_code, self.changed())):
                self.failed_before |= new.names or new.failing
            for rel in sorted(new.files | shown or self._files_of(new)):
                self.baseline.setdefault(rel, self._text(rel))
        new.early = bool(early)
        self._take(new)
        for rel in list(self.baseline) if new.state == "passed" and not (new.part or self.left) else ():
            if self._covers(new, rel) and not any(self._checks_since(rel)):
                self.baseline.pop(rel)

    def _count(self, new: TestRun) -> Shown:
        """Put the tests that the output of *new* names and counts into it, a file from the folder of the project on."""
        from .failure_report import failing_ids, named_failures
        within, listed = new.base.resolve().relative_to(self.cwd.resolve()), shown_tests(new.text)

        def here(names: Iterable[str]) -> set[str]:
            return {(within / n).as_posix() if _IN_FILE.match(n) else n for n in names}
        new.passed, new.skipped = here(listed.passed), here(listed.skipped)
        new.counted, new.left_out, new.parts, new.empty = listed.all, listed.left, listed.parts, listed.empty
        new.ran, new.whole = listed.all - listed.left, listed.whole
        if new.state == "failed":
            names = failing_ids(new.text)
            new.names = here(names)
            new.single = {n for n in new.names if ("::" in n or n in here(listed.failed)) and not _NO_TEST.search(n)}
            new.more = listed.red > max(len(names), named_failures(new.text))
            new.ran -= 0 if new.more else max(0, listed.red - len(names))         # one that failed twice
        return listed

    def _files_of(self, red: TestRun) -> set[str]:
        """The test files a failed run is about that names none: those its failing tests are named for, else those the task needs."""
        def plain(name: str) -> str:
            return re.sub(r"[\W_]", "", name).lower()
        names = set(map(plain, red.names))
        return {f for f in _test_files(self.cwd) if plain(Path(f).stem) in names} or set(self._needed(self.changed()))

    def _changed_since_built(self) -> bool:
        """Whether a code file the run changed is newer than all that a build made in the project."""
        changed = [self.now[rel][1] for rel in self.changed() if is_code(rel) and rel in self.now]
        for root, dirs, names in os.walk(self.cwd) if changed else ():
            dirs[:] = [name for name in dirs if name not in (".git", "node_modules")]
            for name in filter(_BUILT.search, names):
                with contextlib.suppress(OSError):       # it was removed meanwhile
                    if os.stat(os.path.join(root, name)).st_mtime_ns >= max(changed):
                        return False
        return bool(changed)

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
            elif new.state == "passed" and name not in passed and self._unmarked(name):
                self.left[name] = entry._replace(why="gone")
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

    def _unmarked(self, name: str) -> bool:
        """Whether the failed test *name* was marked as a test in a test file when it failed (``Language.test_mark``) and is not now."""
        last = re.escape(re.split(r"::|\.| > ", re.sub(r"[(\[].*", "", name))[-1])
        for rel, before in self.baseline.items():
            if (lang := languages.of_file(rel)) and lang.test_mark:
                marked = re.compile(rf"^[ \t]*{lang.test_mark}[^;{{}}]*?(?<!\w){last}(?!\w)", re.M)
                if marked.search(before) and not marked.search(self._text(rel)):
                    return True
        return False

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
                self._prove({n for n in red.names if gone and gone == red.failing or n.split("::", 1)[0] in gone}, new, red)
            red.failing -= gone
            red.names = {n for n in red.names if n.split("::", 1)[0] not in gone}
            if gone and not red.failing:
                del self.runs[key]
        self.runs[new.key] = new

    def _checks_since(self, rel: str) -> tuple[list[str], list[int]]:
        """What became of the assertions the test file *rel* had when it failed: the lines that are gone, with
        ``switched off by: <line>``, and the numbers of those of now that only expect another value than they did. One that does so in
        a task that changed no code is gone: nothing but the test made it hold."""
        before = self.baseline.get(rel)
        if before is None:
            return [], []
        text = self._text(rel)
        gone, came = ([(number, f"if {part}" if n and part.endswith("{") and _BRANCH.match(line) else part)
                       for number, line in lines_only_in(a, b, rel, "asserts") for n, part in enumerate(re.split(r"(?<=;)\s+", line))]
                      for a, b in ((before, text), (text, before)))
        lost, other = [], []
        coded = any(is_code(p) and not test_file_kind(p) for p in self.changed())
        left = Counter(line for _, line in gone) - Counter(line for _, line in came)
        came = [new for new in came if new[1] not in {line for _, line in gone}]
        for line in left.elements():
            now = next((new for new in came if coded and _expects_other(line, new[1])), None)
            if now is None:
                lost.append(line)
            else:
                came.remove(now)
                other.append(now[0])
        return lost + [f"switched off by: {line}" for _, line in lines_only_in(text, before, rel, "switches_off")], other

    def weakened(self) -> dict[str, list[str]]:
        """``{file: lines}`` for every test that failed in this run and now lacks
        an assertion it had when it failed (the removed lines) or was switched
        off since (``switched off by: <line>``)."""
        return {rel: lost for rel in sorted(self.baseline) if (lost := self._checks_since(rel)[0])}

    def expects(self) -> tuple[str, ...]:
        """``file:lines`` of every test that failed in this run, lost nothing and now expects other values, at those."""
        from .left_open import Place, in_short
        return in_short([Place(rel, number) for rel in sorted(self.baseline) for lost, other in [self._checks_since(rel)] if not lost for number in sorted(other)])

    def _green(self, rel: str, named: bool = False) -> bool:
        """Whether a run of the whole test file *rel* passed and no code changed
        since it began, with *named* one that says which tests passed."""
        return any(run.state == "passed" and not (run.part or named and self._nameless(run, rel)) and self._covers(run, rel)
                   and not self.moved(run.began, code=True) for run in self.runs.values())

    def _nameless(self, run: TestRun, rel: str) -> bool:
        """Whether *run* does not say that a test of the file *rel* passed: its tool never does, or CTest or Meson names no such test."""
        from .own_run import named_for
        return run.unnamed or bool(run.tool and re.match(r"ctest|meson", run.runner)) and not named_for(self.cwd, rel, run.passed)

    def _needed(self, changed: list[str]) -> list[str]:
        """The test files among *changed* and the ones that cover the code files in
        it (``covering_tests``); the code files without one become ``uncovered``."""
        covering, self.uncovered = covering_tests(self.cwd, changed)
        return sorted(f for f in {*covering, *(f for f in changed if test_file_kind(f, self.cwd))}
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
        self.unproven = []
        if (not self.whole or self.unclear or not self.last_run or self.last_run[0] != "passed"
                or self.reds() or self.left or self.moved(self.last_began, code=True)):
            return False
        changed = [p for p in self.changed() if _COUNTED.search(p)]
        needed = self._needed(changed)
        tested = {p for p in changed if test_file_kind(p)} | set(_code_files(changed)) - set(self.uncovered)
        rest = [p for p in changed if p not in tested]
        self.unproven = [f for f in needed if not self._green(f)] + [p for p in rest if not self._in_full(p)]
        self.unnamed = not all([self._green(f, True) for f in needed] + [self._in_full(p, True) for p in rest]) if (
            needed or rest) else self.newest_unnamed()
        return not self.unproven

    def newest_unnamed(self) -> bool:
        """Whether the newest run passed and does not say which tests did."""
        return bool(self.runs) and next(reversed(self.runs.values())).unnamed

    def _in_full(self, rel: str, named: bool = False) -> bool:
        """:meth:`_green` for a file *rel* that is no test: a runner that ``reaches`` it passed when called alone."""
        path = (self.cwd / rel).resolve()
        return any(run.state == "passed" and not (run.part or named and run.unnamed) and run.reaches(path)
                   and not self.moved(run.began, code=True) for run in self.runs.values())

    def settle(self, outcome: SessionRun, began: Optional[dict] = _NOW) -> None:
        """Remember the outcome of the pre-done run of *outcome.files*, which began
        with the files *began*. A run that passed, failed or did not finish becomes
        ``last_run``, with the output of its failing runs when it failed."""
        ended = self.look()
        began = ended if began is _NOW else began
        ran = {f for f in outcome.files if f not in outcome.unrun}
        self.result = {"state": outcome.state, "files": sorted(ran) or list(outcome.files),
                       "unrun": list(outcome.unrun), "why": dict(outcome.why), "unnamed": bool(outcome.unnamed & ran)}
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
        runs = outcome.failed_runs if outcome.state == "failed" else [
            (sorted(part), 0, text) for files, text in outcome.green_runs or [(outcome.files, outcome.output)]
            for part in ({*files} & ran - outcome.unnamed, {*files} & ran & outcome.unnamed) if part] if outcome.state == "passed" else []
        for members, code, text in runs:
            names = set(failing_ids(text)) if code else set()
            hit = {n.split("::", 1)[0] for n in names} & set(members) or set(members)
            for rel in hit if code else ():
                self.baseline.setdefault(rel, self._text(rel))
            new = TestRun("", {}, "", outcome.state, f"own {members}", self.cwd, set(members), unnamed=not code and set(members) <= outcome.unnamed,
                          failing=hit if code else set(), detail=f"exit {code}", text=text, began=began, ended=ended)
            self._count(new)
            self._take(new)
            for rel in () if code or self.left else hit:
                if not any(self._checks_since(rel)):
                    self.baseline.pop(rel, None)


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
    """The written code files of the languages with known test files that are no test files."""
    return sorted({Path(p).as_posix() for p in written
                   if Path(p).suffix in _CODE_SUFFIXES and not test_file_kind(p)
                   and Path(p).name != "conftest.py"})


def _test_files(cwd: Path) -> list[str]:
    """Every test file under *cwd* (``test_file_kind``), skipping tool and
    dependency folders, at most ``_MAX_TEST_FILES_SCANNED`` of them."""
    found: list[str] = []
    for root, dirs, names in os.walk(cwd):
        dirs[:] = sorted(d for d in dirs if d not in _SKIPPED_DIRS)
        folder = Path(root).relative_to(cwd)
        for name in sorted(names):
            if test_file_kind(rel := (folder / name).as_posix()):
                found.append(rel)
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


# How a test file names the code it tests, by test family; STEM stands for the name of the code file.
_USES = {"c": r"#\s*include\s*[\"<](?:[^\">]*/)?STEM\.h", "rust": r"\bSTEM\b(?=\s*(?:::|;|,|\}))"}


def _other_patterns(rel: str, kind: str) -> tuple[re.Pattern, re.Pattern]:
    """The ``(name, use)`` patterns of the test files that cover the file *rel* of any other test family *kind*. In Go
    the use is a path in its folder, in Rust those in ``tests/`` cover the main file of the crate."""
    path = Path(rel)
    stem = re.escape(path.parent.name if path.name == "mod.rs" else path.stem)
    if kind == "go":
        folder = re.escape(rel[:rel.rfind("/") + 1])
        return re.compile(rf"^{folder}{stem}_test\.go$"), re.compile(rf"^{folder}[^/]+$")
    if kind == "rust" and path.stem in ("lib", "main"):
        return re.compile(rf"^{re.escape(rel.rpartition('src/')[0])}tests/"), re.compile(r"(?!)")
    name = rf"(?:^|/)(?:{stem}[_-]?(?:tests?|it|specs?|facts|testcase|unittest)\d*|(?:unit)?tests?[_-]?{stem})\.\w+$"
    return re.compile(name, re.IGNORECASE), re.compile(_USES.get(kind, r"(?<!\w)STEM(?!\w)").replace("STEM", stem))


def covering_tests(cwd: Path, written: list[str]) -> tuple[list[str], list[str]]:
    """``(tests, uncovered)``: the test files that cover the code files in
    *written* (the file itself when it holds tests, a test named for the file, or one that uses it), at most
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
        name, imports = _python_patterns(rel) if kind == "python" else _js_patterns(
            rel) if kind == "js" else _other_patterns(rel, kind)
        same_kind = [t for t in candidates if test_file_kind(t) == kind]
        named = [t for t in same_kind if name.search(t)]
        imported = [t for t in same_kind if t not in named and imports.search(t if kind == "go" else text_of(t))]
        itself = [rel] if test_file_kind(rel, cwd) else []
        mine = (itself + named + imported)[:_MAX_COVERING_PER_FILE]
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
    collected). *why* tells for each file of *unrun* why nothing is known of it, and
    *green_runs* are the files of each green run with its output, *others* are failing tests of other files, in a run of all tests; *unnamed* the files whose tool does not say which tests passed."""
    state: str
    files: list = field(default_factory=list)
    unrun: list = field(default_factory=list)
    output: str = ""
    detail: str = ""
    failed_runs: list = field(default_factory=list)
    green_runs: list = field(default_factory=list)
    why: dict = field(default_factory=dict)
    others: list = field(default_factory=list)
    unnamed: set = field(default_factory=set)

    def leave(self, files: list[str], why: str) -> str:
        """Say of *files* that nothing is known of them, and *why*; the line that says so."""
        self.unrun += files
        self.why.update(dict.fromkeys(files, why))
        return f"{', '.join(files)}: {why}"


def _group(cwd: Path, files: list[str]) -> tuple[dict[str, list[str]], list[str]]:
    groups: dict[str, list[str]] = {}
    other = []
    for rel in files:
        kind = test_file_kind(rel, cwd)
        if kind is None:
            other.append(rel)
        else:
            groups.setdefault(kind, []).append(rel)
    return groups, other


def _command(cwd: Path, kind: str, files: list[str]) -> tuple[Optional[list[str]], Optional[str]]:
    """``(argv, None)`` that runs *files* with the project's runner of *kind*, or
    ``(None, reason)``."""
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
            args = ["-vv", *files] if shell._is_python_pytest(cmd) else list(files)
        return shell._append_caller_args(cmd, args), None
    from .testrunners import NotRunnable
    try:
        manager = shell._package_manager(cwd)
        cmd = (shell._js_test_command(cwd, manager) if shell._has_js_test_script(cwd) or manager == "bun"
               else shell._deno_command(cwd))
    except NotRunnable as e:
        return None, str(e)
    if cmd is None:
        return None, "the project has no npm test script"
    return shell._append_caller_args(cmd, list(files)), None


def _by_part(cwd: Path, files: list[str]) -> dict[Path, list[str]]:
    """The *files* by the folder of the part of the project they lie in, *cwd* for those in none."""
    from .testrunners import grouped
    from .tools.shell import _part_of
    parts = {folder: _part_of(cwd, folder.as_posix()) for folder in {Path(rel).parent for rel in files}}
    return grouped(files, lambda rel: (parts[Path(rel).parent] or (cwd.resolve(),))[0])


def _run_part(cwd: Path, root: Path, files: list[str], cancel: Optional[Callable], changed: set[str],
              outcome: SessionRun, may_start: Optional[Callable[[], bool]] = None) -> list[tuple[str, str]]:
    """Run the test *files*, of one language in the part *root* of the project, with the tool that part has for them and
    without a download. ``(state, output)`` of each run that says something about them; *outcome* takes in the others.
    *changed* are the files the task changed."""
    from . import own_run
    from .testresults import FAILED, NONE, UNSURE
    from .testrunners import NotRunnable, picked, tool_for
    from .tools import shell
    inside = {(cwd.resolve() / rel).relative_to(root).as_posix(): rel for rel in files}
    try:
        tool, plan = tool_for(root, files[0])
    except NotRunnable as e:
        return [("", outcome.leave(files, str(e)))]
    entry = own_run.tool_named(tool)
    why = f"{plan.runner} needs a build folder first; run_tests makes one" if plan is not None and plan.fresh else (
        own_run.cannot_start(root, tool, plan.steps[-1][1][0] if plan else tool, [cwd / file for file in changed]))
    if why or entry is None:
        return [("", outcome.leave(files, why))]
    runs = []
    for mine, path, picks in picked(tool, root, list(inside)):
        done = shell._run_tests(root, tool, path, " ".join(filter(None, (picks, entry.names_tests, *entry.offline))), cancel,
                                variables=dict(entry.offline_env), may_start=may_start)
        text, code, asked = done.test_output or done.output, (done.why or {}).get("code", ""), [inside[f] for f in mine]
        if done.tests_ran:
            left = own_run.unproven(tool, root, mine, text)
            passed = shown_tests(text).passed
            outcome.unnamed |= {inside[f] for f in mine if entry.hides_passed or tool in ("cmake", "meson") and not own_run.named_for(root, f, passed)}
            runs += [("", outcome.leave([inside[file]], reason)) for file, reason in left.items()]
            runs += [("passed", text)] if len(left) < len(mine) else []
            outcome.green_runs.append((asked, text))
        elif code == "time_limit":
            runs.append(("unfinished", text))
        elif done.tests_state in (NONE, UNSURE):
            runs.append(("", outcome.leave(asked, (done.shown or "").partition("\n")[0].removeprefix("No test ran: ").rstrip("."))))
        elif done.tests_state != FAILED and not own_run.failed(tool, text, cwd, root, asked, changed):
            runs.append(("", outcome.leave(asked, own_run.telling_line(text))))
        else:
            only, others = own_run.others(cwd, root, mine, changed, text) if not picks and code != "build_failed" else (False, [])
            outcome.others += others
            if only:
                runs.append(("", outcome.leave(asked, f"all tests ran, and failed: {', '.join(others[:_NAMES_SHOWN])}")))
            else:
                outcome.failed_runs.append((asked, 1, text))
                runs.append(("failed", text))
    return runs


def _takes_files(cwd: Path, runners: str = r"\b(?:jest|vitest|mocha|ava|jasmine)\b|\bnode\s.*--test\b") -> bool:
    """Whether the ``test`` script of the package in *cwd* ends in a runner that runs
    the test files it is given, one that the pattern *runners* matches."""
    from .tools.shell import _js_test_script, _last_command_of
    return bool(re.search(runners, _last_command_of(_js_test_script(cwd) or "")))


# An option of a JavaScript test runner whose value is no file or folder with tests.
_ONE_VALUE = re.compile(r"-[rRcu]|--(?:require|config|ui|file|import|(?:experimental-)?loader|(?:test-)?reporter)")


def _others_ran(cwd: Path, file: str, text: str) -> bool:
    """Whether the green output *text* of a JavaScript run speaks against the test *file*: it names other test files as run,
    or it counts tests that did not run and the script runs files or folders of its own."""
    from .testresults import _ANSI
    from .tools.shell import _js_test_script, _last_command_of
    if re.search(r"^\s*(?:PASS +\S+\.[cm]?[jt]sx?\b|[\u2713\u2714\u221a] +\S+\.(?:(?:test|spec)\.\w+\b|[cm]?[jt]sx? +\(\d))", _ANSI.sub("", text), re.M):
        return True
    words = ["", *re.split(r"\b(?:jest|vitest|mocha|ava|jasmine)\b|--test\b", _last_command_of(_js_test_script(cwd) or ""), maxsplit=1)[-1].split()]
    return shown_tests(text).left > 0 and any(
        word not in ("run", "") and word[0] != "-" and not _ONE_VALUE.fullmatch(before) and (before[:1] != "-" or (cwd / word).exists()) for before, word in zip(words, words[1:], strict=False))


def _run_alone(cwd: Path, kind: str, files: list[str]) -> list[list[str]]:
    """The test *files* of *kind* in the groups they are run in: alone when their runner names no file and they are few."""
    from .tools import shell
    silent = _takes_files(cwd, r"\b(?:mocha|ava|jasmine)\b|\bnode\s.*--test\b") if kind == "js" else shell._is_python_unittest(
        shell._python_test_command(cwd))
    return [[file] for file in files] if silent and len(files) <= _ALONE_MAX else [files]


def runners_of(cwd: Path) -> list:
    """The commands that run the test files found under *cwd*, none for a part that needs a build folder first."""
    from .testrunners import NotRunnable, tool_for
    cwd, found = Path(cwd), []
    for kind, files in _group(cwd, _test_files(cwd))[0].items():
        if kind in _BY_FILE:
            found.append(_command(cwd, kind, [])[0])
            continue
        for root, mine in _by_part(cwd, files).items():
            with contextlib.suppress(NotRunnable):     # its tests are not run
                tool, plan = tool_for(root, mine[0])
                found.append([tool, "test"] if plan is None else None if plan.fresh else list(plan.steps[-1][1]))
    return [command for command in found if command]


def run_session_tests(cwd: Path, files: list[str], cancel: Optional[Callable[[], bool]] = None,
                      changed: Iterable[str] = (), may_start: Optional[Callable[[], bool]] = None) -> SessionRun:
    """Run the test *files* (relative to *cwd*), each language with the
    project's own runner, stopping a run only when it prints nothing and uses no CPU for
    ``TEST_IDLE_TIMEOUT_S`` seconds. No run downloads anything, and one that ends red failed only when its output shows it
    (``own_run``). A file of which nothing is known then is listed in ``unrun``, as is each one left once *may_start*, asked
    before every program, says no. *changed* are the files the task changed."""
    from . import own_run
    from .testcalls import PASSED, all_skipped, verdict
    from .testresults import FAILED, NONE, RAN, UNSURE, read_failed, read_run, test_env, test_program
    from .tools import shell
    from .tools.base import _partial_on_timeout, run_subprocess
    groups, other = _group(cwd, files)
    # The tests of a package in a folder below are not the ones of the script here.
    below = [f for f in groups.get("js", ()) if any(
        (cwd / folder / "package.json").is_file() for folder in list(Path(f).parents)[:-1])]
    other += below
    if below:
        groups["js"] = [f for f in groups["js"] if f not in below]
    outcome = SessionRun(state="inconclusive", files=list(files))
    states, outputs = [], [outcome.leave(other, "no test tool here runs it")] if other else []
    for kind, members in [(name, part) for name, mine in groups.items() for part in (
            _run_alone(cwd, name, mine) if name in _BY_FILE and mine else [mine])]:
        if kind not in _BY_FILE:
            runs = [run for root, mine in _by_part(cwd, members).items()
                    for run in _run_part(cwd, root, mine, cancel, set(changed), outcome, may_start)]
            states += [state for state, _ in runs]
            outputs += [text for _, text in runs]
            continue
        if not members:
            continue
        found, missing = _command(cwd, kind, members)
        reason = missing if found is None else own_run.cannot_start(cwd, test_program(found) or "", " ".join(found[1:]))
        if may_start is not None and not may_start():
            reason = shell.SWITCHED_OFF
        if found is None or reason:
            outputs.append(outcome.leave(members, reason or ""))
            continue
        words, variables = own_run.offline(found, cwd)
        cmd = list(words)
        try:
            launch = shell._launch_form(cmd)
        except shell.CommandNotRunnable as e:
            outputs.append(outcome.leave(members, str(e)))
            continue
        result = run_subprocess(launch, cwd, timeout=None, cancel=cancel,
                                idle_timeout=TEST_IDLE_TIMEOUT_S, env=test_env(cmd, variables))
        text = f"{result.stdout or ''}{result.stderr or ''}".strip()
        state, why = (read_failed if result.returncode else read_run)(cmd, text)
        if result.not_found or result.error is not None:
            outputs.append(outcome.leave(members, str(result.error or cmd[0] + " not found")))
        elif result.cancelled:
            outputs.append(outcome.leave(members, "stopped before the tests finished"))
        elif result.timed_out:
            states.append("unfinished")
            outputs.append(f"{members}: stopped by the tool after {TEST_IDLE_TIMEOUT_S}s "
                           f"without output{_partial_on_timeout(result)}")
        elif shell._collected_nothing(cmd, result.returncode, text):
            outputs.append(outcome.leave(members, "it collected no tests"))
        elif state in (NONE, UNSURE) or not result.returncode and all_skipped(text):
            outputs.append(outcome.leave(members, why or "every test was skipped"))
        elif not result.returncode and state != FAILED:
            named = own_run.shown_files(members, text) or (
                members if len(members) == 1 and (kind == "python" or _takes_files(cwd) and not _others_ran(cwd, members[0], text)) and (state == RAN or verdict(text) == PASSED) and not re.search(
                    rf"\u2193.*{re.escape(Path(members[0]).name)}", text) else [])
            if left := [m for m in members if m not in named]:
                outputs.append(outcome.leave(left, "nothing shows that it ran"))
            states += ["passed"] if named else []
            outcome.green_runs.append((list(members), text))
        elif result.returncode and not own_run.failed(kind, text, cwd, cwd.resolve(), members, changed):
            outputs.append(outcome.leave(members, own_run.telling_line(text)))
        else:
            states.append("failed")
            outputs.append(f"{members} (exit {result.returncode}):\n{text}")
            outcome.failed_runs.append((list(members), result.returncode or 1, text))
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
        "[tests weakened] This message comes from LocaLM, not from the person you work for. A test failed earlier in "
        "this task, and it now checks less (assertions removed, or the test switched off):\n"
        + "\n".join(lines) + "\n"
        "What the person asked for goes first: keep the change that was asked for. If the test expects the old behaviour, "
        "write the check so that it expects what the task asks for. If the check still fits the task, put it back and correct "
        "the code so that it holds. If it was wrong or is not needed any more, change nothing and say why in your answer.")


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
    from .failure_report import HOW_TO_CORRECT, TOTAL_BUDGET, failure_report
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
        + HOW_TO_CORRECT + (f"\n\nTests of other files failed too: {_others(outcome)}" if outcome.others else ""))


def _others(outcome: SessionRun) -> str:
    more = len(outcome.others) - _MAX_SHOWN
    return (f"{', '.join(outcome.others[:_MAX_SHOWN])}{f' and {more} more' if more > 0 else ''}. They may have failed before this "
            "task. Repair them only if your change broke them; when the task itself asks for something they do not expect yet, change "
            "them to what it asks for. Do not edit, skip or delete them otherwise.")


def others_feedback(outcome: SessionRun) -> str:
    """The message about failing tests of other files, in a run of all tests in which nothing speaks against the change."""
    return (f"[tests] Before finishing, all tests were run, because the tests of this task ({', '.join(outcome.files)}) cannot "
            f"be run alone here. These failed: {_others(outcome)} If it did not, answer again and change nothing.")
