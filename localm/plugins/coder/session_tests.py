# SPDX-License-Identifier: AGPL-3.0-or-later
"""The tests of one coder run: which of them failed, which the run wrote, and
whether a test that failed lost assertions afterwards.

:class:`SessionTests` is the run's record. The agent feeds it every test run
(``record``) and asks it, at the pre-done boundary, for the assertions a failing
test lost (``weakened``), the test files that must run again (``to_rerun``) and the
test runs that failed and were not green since (``open_reds``); :func:`run_session_tests` runs those with each language's own
runner.
"""

from __future__ import annotations

import hashlib
import os
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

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
    r"\bFAILED\b|\bERROR\b|Error\b|Traceback|\.(?:py|js|ts|mjs|cjs|jsx|tsx):\d+|^E ")
# A line that switches a test off: a skip or expected-failure marker, a skipped
# JavaScript test, or a block that can never run.
_DISABLER = re.compile(
    r"@pytest\.mark\.(?:skip|skipif|xfail)\b|\bpytest\.(?:skip|xfail)\s*\("
    r"|@(?:unittest\.)?(?:skip|skipIf|skipUnless|expectedFailure)\b|\.skipTest\s*\("
    r"|\b(?:it|test|describe)\.(?:skip|todo)\b|\b(?:xit|xtest|xdescribe)\s*\("
    r"|^\s*if\s+(?:False|0|not\s+True)\s*:|^\s*if\s*\(\s*(?:false|0)\s*\)")
# A flag that narrows a run to some of its tests.
_FILTER_FLAG = re.compile(
    r"(?:^|\s)(?:-k|-m|--lf|--last-failed|--ff|--failed-first|--sw|--stepwise"
    r"|--deselect|-t|--testNamePattern|--test-name-pattern|--grep|--filter)(?:\s|=|$)")
# The word "test" that names what a program does, not a folder.
_TEST_TASK_WORD = re.compile(
    r"\b(npm|pnpm|yarn|bun|deno|go|cargo|dotnet|mvnw?|gradlew?|g?make|just|run|manage\.py)"
    r"\s+(?:tests?|check)(?=\s|$)")
_PYTHON_RUNNER = re.compile(r"\b(?:pytest|py\.test|unittest|tox|nox)\b")
_JS_RUNNER = re.compile(
    r"\b(?:npm|pnpm|yarn|bun|npx|jest|vitest|mocha|ava)\b|\bnode\s+--test\b")
_JS_TEST_NAME = re.compile(r"\.(?:test|spec)\.(?:js|mjs|cjs|jsx|ts|tsx)$")

_MAX_SHOWN = 5
_MAX_COVERING_PER_FILE = 15
_MAX_TEST_FILES_SCANNED = 5000
_MAX_TEST_BYTES = 400_000
_SKIPPED_DIRS = frozenset({
    ".git", "node_modules", "__pycache__", ".venv", "venv", "env", "build", "dist",
    "target", ".localcoder", ".pytest_cache", ".tox", ".mypy_cache"})
_CODE_SUFFIXES = {".py": "python", ".js": "js", ".mjs": "js", ".cjs": "js",
                  ".jsx": "js", ".ts": "js", ".tsx": "js"}


# A flag that ends a run at its first failures.
_STOPS_EARLY = re.compile(r"(?:^|\s)(?:-x|--exitfirst|--maxfail|--bail|-f|--failfast|--fail-fast)(?:[\s=]|$)")
_NAMES_SHOWN = 3


@dataclass
class RedRun:
    """A test run that failed: the *tool* and *args* that ran it and its
    *runner*, the failing tests by *names* and the test *files* they are in
    (both may be empty), the state of the code it saw (*stamp*, "?" when it
    is to run again whatever changed), how long it *took* in seconds and *why* it was not run again. *usual*
    is True when its runner called alone runs these tests too (``odd_words``)."""
    tool: str
    args: dict
    runner: str
    names: set
    files: set
    detail: str = ""
    stamp: str = ""
    took: float = 0.0
    usual: bool = True
    why: str = ""

    def label(self) -> str:
        """The failing tests by name, at most three, else the files or the
        command."""
        shown = [" in ".join(reversed(n.split(" (")[0].split("::", 1)))
                 for n in sorted(self.names)]
        if not shown:
            command = " ".join(str(self.args.get("command") or "").split())
            what = command[:80] or ", ".join(sorted(self.files)) or self.runner or self.tool
            return f"{what} ({self.detail})" if self.detail else what
        more = len(shown) - _NAMES_SHOWN
        return ", ".join(shown[:_NAMES_SHOWN]) + (f" and {more} more" if more > 0 else "")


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


def _digest(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8", errors="replace")).hexdigest()


class SessionTests:
    """What one run did with its tests; see the module docstring."""

    def __init__(self, cwd: Path, written: Optional[Callable[[], list]] = None):
        """``last_run`` is ``(state, output, tool)`` of the newest test run
        this record took in: *tool* names the tool that ran it (``record``),
        or is None for the pre-done run (``settle``). None before any."""
        self.cwd = Path(cwd)
        self.written = written or (lambda: [])
        self.state: dict[str, str] = {}
        self.passed_digest: dict[str, str] = {}
        self.baseline: dict[str, str] = {}
        self.result: Optional[dict] = None
        self.uncovered: list[str] = []
        self.last_run: Optional[tuple[str, str, Optional[str]]] = None
        self.reds: dict[str, RedRun] = {}
        self.ran_all = False       # the newest green run was not narrowed to a part
        # The tests (or test files) that failed before the run changed any code.
        self.failed_before: set[str] = set()

    def reset(self) -> None:
        self.reds.clear()
        self.failed_before = set()
        self.ran_all = False
        self.state.clear()
        self.passed_digest.clear()
        self.baseline.clear()
        self.result = None
        self.uncovered = []
        self.last_run = None

    def _stamp(self, rel: str) -> str:
        """A digest of the test file *rel* and of every file this run has written:
        a pass counts only until one of them changes."""
        parts = [self._text(rel)] + [self._text(p) for p in sorted(self.written())]
        return _digest("\x00".join(parts))

    def digest(self, rel: str) -> str:
        """A digest of the text of the project file *rel*."""
        return _digest(self._text(rel))

    def code_stamp(self) -> str:
        """A digest of the code and test files this run has written, "" when it
        has written none."""
        from .agent.constants import _CODE_EXTS
        code = sorted(p for p in self.written() if Path(p).suffix.lower() in _CODE_EXTS)
        return _digest("\x00".join(self._text(p) for p in code)) if code else ""

    def _settle_reds(self, key: str, runner: str, files: set, folders: list,
                     languages: set, narrowed: bool, ids: set) -> None:
        """Forget what a finished run ran again: the same command, and of the
        *usual* runs every one of the same *runner* when it ran everything, the
        test files it covers, and the single tests (*ids*) a green one names."""
        for old, red in list(self.reds.items()):
            if old == key or (red.usual and red.runner == runner and runner
                              and not (narrowed or files or folders)):
                del self.reds[old]
                continue
            if not red.usual:
                continue
            gone = set() if narrowed else {
                f for f in red.files if self._covers(f, files, folders, languages)}
            left = {n for n in red.names if n not in ids and n.split("::", 1)[0] not in gone}
            if (red.names and not left) or (red.files and red.files <= gone):
                del self.reds[old]
            else:
                red.names, red.files = left, red.files - gone

    def old_failures_note(self) -> str:
        """What a request to fix failing tests adds: the tests that failed before
        the run changed any code, and what to do when one is meant to fail."""
        old = ", ".join(sorted(self.failed_before)[:_MAX_SHOWN])
        return ((f"\n\nAlready failing before you changed anything: {old}. Leave these alone "
                 "unless the task is about them; do not edit, skip or delete them."
                 if old else "")
                + "\n\nIf the test is meant to fail, answer again and change nothing.")

    def deleted(self) -> set[str]:
        """The test files of the runs that failed and were not green since that are
        gone."""
        return {f for red in self.reds.values() for f in red.files
                if not (self.cwd / f).is_file()}

    def open_reds(self) -> list[RedRun]:
        """The runs that failed and were not green since, without those whose test
        files are all gone."""
        return [red for red in self.reds.values()
                if not red.files or any((self.cwd / f).is_file() for f in red.files)]

    def _text(self, rel: str) -> str:
        try:
            return (self.cwd / rel).read_text(encoding="utf-8", errors="replace")
        except OSError:
            return ""

    def _named(self, tool: str, args: dict, output: str) -> tuple[set, list, set]:
        """``(files, folders, from_output)``: the test files the call names, the
        folders it names, and the test files its output mentions."""
        from .testcalls import entered_folder
        base = self.cwd
        if tool == "run_tests":
            given = f"{args.get('path') or ''} {args.get('extra_args') or ''}"
        else:
            base, given = entered_folder(str(args.get("command") or ""), self.cwd)
            base, given = base or self.cwd, _TEST_TASK_WORD.sub(r"\1", given)
        within = base.resolve().relative_to(self.cwd.resolve())
        files, folders = set(), []
        for token in re.split(r"\s+", given.replace("::", " ")):
            token = token.strip("\"'")
            if not token or token.startswith("-"):
                continue
            target = base / token
            if target.is_dir() and target.resolve() != self.cwd.resolve():
                folders.append(target.resolve())
            for found in _FILE_NAME.findall(token):
                if test_file_kind(found) and (base / found).is_file():
                    files.add((within / found).as_posix())
        if not files and not folders and within.parts:
            folders.append(base.resolve())
        failing = "\n".join(ln for ln in (output or "").splitlines()
                            if _FAILURE_LINE.search(ln) and "PASSED" not in ln)
        seen = {
            (within / found).as_posix() for found in _FILE_NAME.findall(failing)
            if test_file_kind(found) and (base / found).is_file()}
        self._within = within
        return files, folders, seen - files

    @staticmethod
    def _languages(tool: str, args: dict, output: str) -> set:
        """The test languages (``python``, ``js``) a run used, from the runner
        ``run_tests`` names in its output or from the command ``run_shell`` ran."""
        if tool == "run_tests":
            match = re.search(r"<runner>([^<]*)</runner>", output or "")
            text = match.group(1) if match else ""
        else:
            text = str(args.get("command") or "")
        found = set()
        if _PYTHON_RUNNER.search(text):
            found.add("python")
        if _JS_RUNNER.search(text):
            found.add("js")
        return found

    @staticmethod
    def _filtered(tool: str, args: dict) -> bool:
        """True when the run was narrowed to some of its tests (``-k``, ``-m``,
        ``--lf``, a test id with ``::`` ...). Only the arguments after the
        runner's name count, so ``python -m pytest`` is not a ``-m`` filter."""
        if tool == "run_tests":
            text = f"{args.get('path') or ''} {args.get('extra_args') or ''}"
        else:
            text = str(args.get("command") or "")
            starts = [m.end() for m in (_PYTHON_RUNNER.search(text), _JS_RUNNER.search(text))
                      if m]
            text = text[min(starts):] if starts else text
        return "::" in text or bool(_FILTER_FLAG.search(text))

    def _unusual(self, tool: str, args: dict, picks: bool = False) -> bool:
        """True when the run may have left out tests of the files, folders or
        project it names (``testcalls.odd_words``). With *picks*, whether it may
        have run tests the runner called alone leaves out."""
        from .testcalls import entered_folder, odd_words
        if tool == "run_tests":
            base, command = self.cwd, f"pytest {args.get('path') or ''} {args.get('extra_args') or ''}"
        else:
            base, command = entered_folder(str(args.get("command") or ""), self.cwd)
        return base is None or any(
            "::" in word or word.startswith("-") or not (base / word).exists()
            or not picks and (base / word).is_file() and (
                not test_file_kind(word) or Path(word).is_absolute())
            for word in odd_words(command, picks))

    def _covers(self, rel: str, files: set, folders: list, languages: set) -> bool:
        """True when a run of *languages* that named *files* and *folders* ran
        every test of the file *rel*; a run that named nothing ran the files of
        its own languages."""
        if rel in files:
            return True
        kind = test_file_kind(rel)
        if not files and not folders:
            return kind in languages
        if languages and kind not in languages:
            return False
        target = (self.cwd / rel).resolve()
        return any(folder == target.parent or folder in target.parents
                   for folder in folders)

    def record(self, tool: str, args: dict, run: dict, output: str,
               complete: str = "", runner: str = "", took: float = 0.0,
               seen_code: bool = True) -> None:
        """Take in one finished test run (*run* is ``agent.execution.read_test_run``'s answer).

        A passing run clears the earlier failure of a test file only when it ran
        the whole file: a run narrowed to some tests clears nothing, and a run
        that names no file clears the files of its own language. *output* is what
        the model was shown; the run's state and *complete*, all it printed, become
        ``last_run`` (*output* when *complete* is empty). *runner* names what ran
        the tests and *took* is its time in seconds. *seen_code* is False for a
        run that may have begun before the last change."""
        self.last_run = (run["state"], complete or output or "", tool)
        files, folders, mentioned = self._named(tool, args, output)
        if run["state"] not in ("passed", "failed"):
            return
        unusual, languages = self._unusual(tool, args), self._languages(tool, args, output)
        from .testcalls import without_display
        given = " ".join(str(args.get(k) or "") for k in ("command", "path", "extra_args")).split()
        key = f"{tool} {runner if tool == 'run_tests' else ''} {without_display(' '.join(given))}"
        passed = run["state"] == "passed"
        self._settle_reds(key, runner, files, folders, languages,
                          unusual or (not passed and bool(_STOPS_EARLY.search(" ".join(given)))),
                          {w.strip("\"'") for w in given if "::" in w} if passed else set())
        self.ran_all = passed and not (unusual or files or folders)
        for red in self.reds.values():
            if passed and unusual and red.runner == runner:
                red.stamp = "?"
        if not passed:
            from .failure_report import failing_ids
            names = {(self._within / n).as_posix() if "::" in n else n
                     for n in failing_ids(complete or output or "")}
            named = {n.split("::", 1)[0] for n in names if "::" in n}
            self.reds[key] = RedRun(
                tool, dict(args), runner, names,
                {f for f in named if (self.cwd / f).is_file()} or mentioned or files,
                run.get("detail", ""), self.code_stamp() if seen_code else "?",
                took, not self._unusual(tool, args, picks=True))
            if not self.code_stamp():
                self.failed_before |= names or self.reds[key].files
        if passed:
            if self._filtered(tool, args):
                return
            for rel in list(self.state) + sorted(files):
                if self._covers(rel, files, folders, languages):
                    self.state[rel] = "passed"
                    self.passed_digest[rel] = self._stamp(rel)
                    if not self._removed(rel):
                        self.baseline.pop(rel, None)
            return
        for rel in sorted(files | mentioned) if not self._within.parts else ():
            self.state[rel] = "failed"
            self.baseline.setdefault(rel, self._text(rel))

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

    def to_rerun(self, written: list[str]) -> list[str]:
        """The test files to run before the run is done: the test files the run
        wrote, the ones whose last run failed, and the ones that cover the code
        files it wrote (``covering_tests``), except those that passed since the
        last change to any file the run wrote."""
        wanted = {Path(p).as_posix() for p in written if test_file_kind(p)}
        wanted |= {rel for rel, state in self.state.items() if state == "failed"}
        covering, self.uncovered = covering_tests(self.cwd, written)
        wanted |= set(covering)
        out = []
        for rel in sorted(wanted):
            if not (self.cwd / rel).is_file():
                continue
            if (self.state.get(rel) == "passed"
                    and self.passed_digest.get(rel) == self._stamp(rel)):
                continue
            out.append(rel)
        return out

    def settle(self, outcome: SessionRun) -> None:
        """Remember the outcome of the pre-done run of *outcome.files*. A run
        that passed, failed or did not finish becomes ``last_run``, with the
        output of its failing runs when it failed."""
        ran = [f for f in outcome.files if f not in outcome.unrun]
        self.ran_all = False
        self.result = {"state": outcome.state, "files": ran or list(outcome.files),
                       "unrun": list(outcome.unrun)}
        if outcome.state in ("passed", "failed", "unfinished"):
            failed = "\n\n".join(text for _members, _code, text in outcome.failed_runs)
            self.last_run = (outcome.state, failed or outcome.output or "", None)
        if outcome.state in ("passed", "failed"):
            from .failure_report import failing_ids
            self._settle_reds("", "", set(ran), [], set(), False, set())
            for members, code, text in outcome.failed_runs:
                names = set(failing_ids(text))
                hit = {n.split("::", 1)[0] for n in names} & set(members)
                self.reds[f"own {' '.join(members)}"] = RedRun(
                    "", {}, "", names, hit or set(members), f"exit {code}", self.code_stamp())
        for rel in ran:
            if outcome.state == "passed":
                self.state[rel] = "passed"
                self.passed_digest[rel] = self._stamp(rel)
            elif outcome.state == "failed":
                self.state[rel] = "failed"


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


def _command(cwd: Path, kind: str, files: list[str]):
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
            args = list(files)
        return shell._append_caller_args(cmd, args), None
    if not (cwd / "package.json").exists() or not shell._has_js_test_script(cwd):
        return None, "the project has no npm test script"
    from .testrunners import NotRunnable
    try:
        cmd = shell._js_test_command(cwd, shell._package_manager(cwd))
    except NotRunnable as e:
        return None, str(e)
    return shell._append_caller_args(cmd, list(files)), None


def runners_of(cwd: Path) -> list:
    """The command that runs each kind of test file found under *cwd*."""
    kinds, _ = _group(_test_files(Path(cwd)))
    found = (_command(Path(cwd), kind, [])[0] for kind in kinds)
    return [command for command in found if command]


def run_session_tests(cwd: Path, files: list[str],
                      cancel: Optional[Callable[[], bool]] = None) -> SessionRun:
    """Run the test *files* (relative to *cwd*), each language with the
    project's own runner, stopping a run only when it prints nothing and uses no CPU for
    ``TEST_IDLE_TIMEOUT_S`` seconds. A file no runner here collects is
    listed in ``unrun``."""
    from .tools import shell
    from .tools.base import _partial_on_timeout, run_subprocess
    groups, other = _group(files)
    outcome = SessionRun(state="inconclusive", files=list(files), unrun=list(other))
    states, outputs = [], []
    for kind, members in groups.items():
        cmd, reason = _command(cwd, kind, members)
        if cmd is None:
            outcome.unrun += members
            outputs.append(f"not run ({kind}): {reason}")
            continue
        try:
            launch = shell._launch_form(cmd)
        except shell.CommandNotRunnable as e:
            outcome.unrun += members
            outputs.append(f"not run ({kind}): {e}")
            continue
        result = run_subprocess(launch, cwd, timeout=None, cancel=cancel,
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
            states.append("passed")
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
        "says nothing about your change. Run the tests yourself with a smaller selection, "
        "or with timeout=N, and answer from their result.")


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
