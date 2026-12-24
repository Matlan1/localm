# SPDX-License-Identifier: AGPL-3.0-or-later
"""The pre-done checks that are not tests: files the run left behind, and the
project's own linter over the files the run changed.

:func:`scratch_candidates` names the new untracked files nothing refers to;
:func:`run_lint` runs the linters the project configures (ruff, flake8, pyright,
basedpyright, eslint) over the changed files and returns their findings.
"""

from __future__ import annotations

import json
import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

from localm.config import coder_command_mark, user_command_env

from . import languages
from .session_tests import test_file_kind

_SCRATCH_SUFFIXES = frozenset({
    ".py", ".js", ".mjs", ".cjs", ".ts", ".tsx", ".jsx", ".sh", ".bat", ".ps1",
    ".txt", ".log", ".md"})
_MAX_REFERENCE_BYTES = 400_000
_MAX_LINT_FINDINGS_SHOWN = 40
LINT_IDLE_TIMEOUT_S = 120.0
_PYTHON_SUFFIXES = languages.endings("lint", "python")
_JS_SUFFIXES = languages.endings("lint", "js")

_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def _listed(cwd: Path, *args: str) -> Optional[list[str]]:
    """The paths ``git ls-files *args`` prints in *cwd*, relative to *cwd*, or
    None when git is missing or fails. Runs no program the repository names:
    ``ls-files`` compares no file contents, so it starts no filter, and the
    hardened git starts no fsmonitor."""
    from .tools.git import run_git
    done = run_git(("ls-files", "-z", *args), cwd, timeout=30)
    if done.error is not None or done.returncode != 0:
        return None
    return [p for p in str(done.stdout).split("\0") if p]


def _read(path: Path) -> str:
    try:
        with open(path, encoding="utf-8", errors="replace") as handle:
            return handle.read(_MAX_REFERENCE_BYTES)
    except OSError:
        return ""


def scratch_candidates(cwd: Path, written: list[str], task: str = "") -> list[str]:
    """The files in *written* (paths relative to *cwd*) that the run created and
    git does not track, that no other file of *written* refers to by its module
    name, and that are not tests placed next to tests the project already
    tracks, and whose path or file name the *task* text does not name. Empty
    outside a git work tree."""
    cwd = Path(cwd)
    existing = sorted({Path(p).as_posix() for p in written
                       if (cwd / p).is_file() and Path(p).suffix in _SCRATCH_SUFFIXES})
    if not existing:
        return []
    untracked = [p for p in _listed(cwd, "--others", "--exclude-standard", "--", *existing) or []
                 if not p.startswith("../")]
    if not untracked:
        return []
    tracked_tests_by_dir: set[str] = {
        Path(t).parent.as_posix() for t in _listed(cwd) or [] if test_file_kind(t)}
    texts = {p: _read(cwd / p) for p in existing}
    found = []
    for rel in untracked:
        if test_file_kind(rel) and Path(rel).parent.as_posix() in tracked_tests_by_dir:
            continue
        if task and (rel in task or Path(rel).name in task):
            continue
        stem = re.escape(Path(rel).stem)
        pattern = re.compile(rf"(?<![\w]){stem}(?![\w])")
        if any(pattern.search(text) for other, text in texts.items() if other != rel):
            continue
        found.append(rel)
    return found


def scratch_feedback(files: list[str]) -> str:
    """The message that asks once about the new untracked files in *files*."""
    return (
        "[scratch files] This run created files that git does not track, that no other "
        "file you changed refers to, and that are not tests beside the project's own "
        "tests:\n" + "\n".join(f"- {f}" for f in files) + "\n"
        "If they are scratch (a debug script, a throwaway test, a check you ran once), "
        "delete them now. If one belongs to the change, say which and why in your "
        "answer, and carry on.")


@dataclass
class LintRun:
    """The outcome of :func:`run_lint`: *state* is ``clean``, ``failed``,
    ``unavailable`` (no configured linter, or none could run) or ``unfinished``;
    *findings* are the reported problems with line and column numbers left out,
    *output* the linters' text, *tools* the linters that ran."""
    state: str
    tools: list = field(default_factory=list)
    findings: frozenset = frozenset()
    output: str = ""
    notes: list = field(default_factory=list)


def _has_section(text: str, *names: str) -> bool:
    return any(re.search(rf"^\s*\[{re.escape(n)}[\].]", text, re.MULTILINE) for n in names)


def configured_linters(cwd: Path) -> list[str]:
    """The linters *cwd* configures: ``ruff``, ``flake8``, ``basedpyright``,
    ``pyright``, ``eslint``, in that order. A linter counts only when the
    project has configuration for it."""
    cwd = Path(cwd)
    pyproject = _read(cwd / "pyproject.toml")
    found = []
    if (cwd / "ruff.toml").is_file() or (cwd / ".ruff.toml").is_file() \
            or _has_section(pyproject, "tool.ruff"):
        found.append("ruff")
    if ((cwd / ".flake8").is_file() or _has_section(_read(cwd / "setup.cfg"), "flake8")
            or _has_section(_read(cwd / "tox.ini"), "flake8")):
        found.append("flake8")
    if (cwd / "basedpyrightconfig.json").is_file() or _has_section(
            pyproject, "tool.basedpyright"):
        found.append("basedpyright")
    if (cwd / "pyrightconfig.json").is_file() or _has_section(pyproject, "tool.pyright"):
        found.append("pyright")
    if _eslint_configured(cwd):
        found.append("eslint")
    return found


def _eslint_configured(cwd: Path) -> bool:
    names = [*(f"eslint.config.{e}" for e in ("js", "mjs", "cjs", "ts")),
             *(f".eslintrc{e}" for e in ("", ".js", ".cjs", ".json", ".yml", ".yaml"))]
    if any((cwd / n).is_file() for n in names):
        return True
    try:
        data = json.loads(_read(cwd / "package.json") or "{}")
    except (ValueError, RecursionError):
        return False
    return isinstance(data, dict) and "eslintConfig" in data


_ESLINT_PROGRAMS = ("node_modules/.bin/eslint.cmd", "node_modules/.bin/eslint")

_FINDING_PATTERNS = (
    re.compile(r"^(?P<file>(?:[A-Za-z]:)?[^\s:][^:]*):(?P<line>\d+):(?P<col>\d+)[: -]+(?P<rest>.+)$"),
    re.compile(r"^\s+(?P<line>\d+):(?P<col>\d+)\s+(?P<rest>(?:error|warning)\s.+)$"),
)


def project_linters(cwd: Path) -> list[str]:
    """The configured linters that are a program of the project: all but a ruff
    on PATH outside *cwd*, and eslint only where the project has it installed."""
    from .tools.diagnostics import find_ruff
    cwd = Path(cwd).resolve()
    ruff = find_ruff()
    skip = {"ruff"} if ruff and not Path(ruff).resolve().is_relative_to(cwd) else set()
    if not any((cwd / rel).is_file() for rel in _ESLINT_PROGRAMS):
        skip.add("eslint")
    return [name for name in configured_linters(cwd) if name not in skip]


def _finding(line: str, context: str) -> Optional[str]:
    """*line* of a linter's output without its line and column numbers, or None
    when it reports no problem. *context* is the file name a stylish report (eslint)
    printed above."""
    text = line.rstrip()
    first = _FINDING_PATTERNS[0].match(text.strip())
    if first:
        return f"{first.group('file')}: {first.group('rest').strip()}"
    second = _FINDING_PATTERNS[1].match(text)
    if second:
        return f"{context}: {second.group('rest').strip()}"
    return None


def findings_of(output: str) -> frozenset:
    """The problems a linter's *output* reports, as text without line and
    column numbers."""
    found = set()
    context = ""
    for line in (output or "").splitlines():
        if line and not line[0].isspace() and ":" not in line[:3] and re.search(
                r"\.\w+$", line.strip()):
            context = line.strip()
        item = _finding(line, context)
        if item:
            found.add(item)
    return frozenset(found)


def _tool_command(cwd: Path, name: str, files: list[str]) -> Optional[list[str]]:
    """The argv that runs linter *name* on *files*, or None when the linter is
    not installed for this project."""
    from .pyenv import find_any_python
    from .tools.diagnostics import find_ruff
    if name == "eslint":
        for rel in _ESLINT_PROGRAMS:
            exe = cwd / rel
            if exe.is_file():
                return [str(exe), "--quiet", *files]
        return None
    if name == "ruff":
        exe = find_ruff()
        if exe:
            return [exe, "check", "--no-cache", "--output-format=concise", *files]
    python = find_any_python(cwd).python
    if python is None:
        return None
    probe = subprocess.run(
        [python, "-m", name, "--version"], cwd=cwd, capture_output=True, text=True,
        timeout=60, creationflags=_NO_WINDOW,
        env={**user_command_env(), **coder_command_mark()})
    if probe.returncode != 0:
        return None
    base = [python, "-m", name]
    if name == "ruff":
        return base + ["check", "--no-cache", "--output-format=concise", *files]
    return base + list(files)


def run_lint(cwd: Path, files: list[str],
             cancel: Optional[Callable[[], bool]] = None,
             started: Optional[Callable[[str, list[str]], None]] = None) -> LintRun:
    """Run each linter *cwd* configures over the files in *files* it reads
    (relative to *cwd*, existing files only). A linter that is not installed
    or that stops without naming a problem is left out with a note in *notes*,
    and never counts as a failure of the change. *started* gets each linter's
    name and files right before it runs."""
    from .tools.base import run_subprocess
    cwd = Path(cwd)
    present = sorted({Path(f).as_posix() for f in files if (cwd / f).is_file()})
    linters = configured_linters(cwd)
    run = LintRun(state="unavailable")
    if not linters or not present:
        return run
    outputs, states = [], []
    for name in linters:
        suffixes = _JS_SUFFIXES if name == "eslint" else _PYTHON_SUFFIXES
        mine = [f for f in present if f.endswith(suffixes)]
        if not mine:
            continue
        try:
            argv = _tool_command(cwd, name, mine)
        except (OSError, subprocess.SubprocessError) as e:
            run.notes.append(f"{name} could not be started: {e}")
            continue
        if argv is None:
            run.notes.append(f"{name} is configured but not installed for this project")
            continue
        if started is not None:
            started(name, mine)
        result = run_subprocess(argv, cwd, timeout=None, cancel=cancel,
                                idle_timeout=LINT_IDLE_TIMEOUT_S)
        text = f"{result.stdout or ''}{result.stderr or ''}".strip()
        run.tools.append(name)
        if result.cancelled or result.not_found or result.error is not None:
            run.notes.append(f"{name} did not run: {result.error or 'stopped'}")
        elif result.timed_out:
            states.append("unfinished")
            run.notes.append(f"{name} printed nothing for {LINT_IDLE_TIMEOUT_S:.0f}s and was stopped")
        elif result.returncode == 0:
            states.append("clean")
        elif findings_of(text):
            states.append("failed")
            outputs.append(f"{name} (exit {result.returncode}):\n{text}")
            run.findings |= findings_of(text)
        else:
            run.notes.append(f"{name} exited {result.returncode} with no problem named: "
                             f"{text[-300:]}")
    run.output = "\n\n".join(outputs)
    if "failed" in states:
        run.state = "failed"
    elif "unfinished" in states:
        run.state = "unfinished"
    elif "clean" in states:
        run.state = "clean"
    return run


def lint_feedback(run: LintRun) -> str:
    """The message that hands the model the linter's findings."""
    lines = [ln for ln in run.output.splitlines() if ln.strip()]
    shown = lines[:_MAX_LINT_FINDINGS_SHOWN * 2]
    more = len(lines) - len(shown)
    return (
        f"[lint] The project's linter ({', '.join(run.tools)}) reports problems in files "
        "you changed:\n" + "\n".join(shown)
        + (f"\n... and {more} more lines" if more > 0 else "") + "\n\n"
        "Fix them in the code. A problem that was already in the file before your change "
        "and has nothing to do with it may be left; say so in your answer.")
