# SPDX-License-Identifier: AGPL-3.0-or-later
"""The tests of one coder run: which of them failed, which the run wrote, and
whether a test that failed lost assertions afterwards.

:class:`SessionTests` is the run's record. The agent feeds it every test run
(``record``) and asks it, at the pre-done boundary, for the assertions a failing
test lost (``weakened``) and the test files that must run again
(``to_rerun``); :func:`run_session_tests` runs those with each language's own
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
        self.cwd = Path(cwd)
        self.written = written or (lambda: [])
        self.state: dict[str, str] = {}
        self.passed_digest: dict[str, str] = {}
        self.baseline: dict[str, str] = {}
        self.result: Optional[dict] = None
        self.uncovered: list[str] = []

    def reset(self) -> None:
        self.state.clear()
        self.passed_digest.clear()
        self.baseline.clear()
        self.result = None
        self.uncovered = []

    def _stamp(self, rel: str) -> str:
        """A digest of the test file *rel* and of every file this run has written:
        a pass counts only until one of them changes."""
        parts = [self._text(rel)] + [self._text(p) for p in sorted(self.written())]
        return _digest("\\x00".join(parts))

    def _text(self, rel: str) -> str:
        try:
            return (self.cwd / rel).read_text(encoding="utf-8", errors="replace")
        except OSError:
            return ""

    def _named(self, tool: str, args: dict, output: str) -> tuple[set, list, set]:
        """``(files, folders, from_output)``: the test files the call names, the
        folders it names, and the test files its output mentions."""
        if tool == "run_tests":
            given = str(args.get("path") or "")
        else:
            given = str(args.get("command") or "")
        files, folders = set(), []
        for token in re.split(r"\s+", given.replace("::", " ")):
            token = token.strip("\"'")
            if not token or token.startswith("-"):
                continue
            target = self.cwd / token
            if target.is_dir() and target.resolve() != self.cwd.resolve():
                folders.append(target.resolve())
            for found in _FILE_NAME.findall(token):
                if test_file_kind(found) and (self.cwd / found).is_file():
                    files.add(Path(found).as_posix())
        failing = "\n".join(ln for ln in (output or "").splitlines()
                            if _FAILURE_LINE.search(ln) and "PASSED" not in ln)
        seen = {
            Path(found).as_posix() for found in _FILE_NAME.findall(failing)
            if test_file_kind(found) and (self.cwd / found).is_file()}
        return files, folders, seen - files

    def _covers(self, rel: str, files: set, folders: list) -> bool:
        """True when a run that named *files* and *folders* ran the file *rel*;
        a run that named nothing ran everything."""
        if not files and not folders:
            return True
        if rel in files:
            return True
        target = (self.cwd / rel).resolve()
        return any(folder == target.parent or folder in target.parents
                   for folder in folders)

    def record(self, tool: str, args: dict, run: dict, output: str) -> None:
        """Take in one finished test run (*run* is ``agent.execution.read_test_run``'s answer)."""
        files, folders, mentioned = self._named(tool, args, output)
        if run["state"] == "passed":
            for rel in list(self.state) + sorted(files):
                if self._covers(rel, files, folders):
                    self.state[rel] = "passed"
                    self.passed_digest[rel] = self._stamp(rel)
                    if not self._removed(rel):
                        self.baseline.pop(rel, None)
            return
        for rel in sorted(files | mentioned):
            self.state[rel] = "failed"
            self.baseline.setdefault(rel, self._text(rel))

    def _removed(self, rel: str) -> list[str]:
        before = self.baseline.get(rel)
        if before is None:
            return []
        return removed_assertions(before, self._text(rel))

    def weakened(self) -> dict[str, list[str]]:
        """``{file: removed assertion lines}`` for every test that failed in this
        run and now lacks an assertion it had when it failed."""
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
        """Remember the outcome of the pre-done run of *outcome.files*."""
        self.result = {"state": outcome.state, "files": list(outcome.files),
                       "unrun": list(outcome.unrun)}
        for rel in outcome.files:
            if outcome.state == "passed":
                self.state[rel] = "passed"
                self.passed_digest[rel] = self._stamp(rel)
            elif outcome.state == "failed":
                self.state[rel] = "failed"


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
    """The result of :func:`run_session_tests`: *state* is ``passed``,
    ``failed`` or ``inconclusive`` (nothing ran or nothing was collected)."""
    state: str
    files: list = field(default_factory=list)
    unrun: list = field(default_factory=list)
    output: str = ""
    detail: str = ""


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


def run_session_tests(cwd: Path, files: list[str],
                      cancel: Optional[Callable[[], bool]] = None) -> SessionRun:
    """Run the test *files* (relative to *cwd*), each language with the
    project's own runner, stopping a run only when it prints nothing for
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
            states.append("failed")
            outputs.append(f"{members}: no output for {TEST_IDLE_TIMEOUT_S}s, "
                           f"stopped{_partial_on_timeout(result)}")
        elif shell._collected_nothing(cmd, result.returncode, text):
            outputs.append(f"{members}: collected no tests")
        elif result.returncode == 0:
            states.append("passed")
        else:
            states.append("failed")
            outputs.append(f"{members} (exit {result.returncode}):\n{text}")
    outcome.output = "\n\n".join(outputs)
    if "failed" in states:
        outcome.state = "failed"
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
        "[tests weakened] A test of yours failed earlier in this task, and it no "
        "longer has these assertions:\n" + "\n".join(lines) + "\n"
        "A failing assertion shows what the code does wrong. Fix the code so the "
        "assertion holds. Keep the assertion unless it was wrong; if it was, say "
        "in your answer why it was wrong and what the right one is.")


def tests_feedback(outcome: SessionRun) -> str:
    """The message that hands the model the red result of the pre-done run."""
    tail = (outcome.output or "").strip()[-4000:] or "(no output)"
    return (
        f"[tests] Before finishing, the tests of this task ({', '.join(outcome.files)}) "
        f"were run and they fail:\n{tail}\n\n"
        "Diagnose the real cause and fix the code. Do not remove or loosen an "
        "assertion to make a test pass.")
