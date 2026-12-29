# SPDX-License-Identifier: AGPL-3.0-or-later
"""Post-edit diagnostics: the mistakes in the Python files a file tool just wrote that break
them when they run (``coder/mistakes.py``).

LocaLM's own checker process gets the text of each file and answers; no program of the
project is started and none of its settings is read. The result is a short block for the tool
result, or None when there is nothing to say.

A restricted session never reaches it (the file tools take a ``_restricted`` flag,
default-deny), since a process is started. Project opt-out: ``diagnostics = false`` in
``.localcoder/config.toml``. After repeated failures in one project the look stops for that
project until the process restarts.

:func:`find_ruff` finds the ruff for the project's linters before a task ends."""

from __future__ import annotations

import logging
import os
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Mapping, Optional, Sequence

from localm import textfile
from .. import pycheck

log = logging.getLogger(__name__)

# The file tools that run the pass; each takes the session's ``_restricted`` flag.
DIAGNOSED_TOOLS = frozenset({"write_file", "edit_file", "edit_files", "patch_file"})

MAX_DIAGNOSTICS = 10
TIMEOUT_SECONDS = 5.0
MAX_FILE_BYTES = 1024 * 1024
MAX_FAILURES = 2
_DEFAULT_PATHEXT = ".EXE;.COM"
_OFF_WORDS = frozenset({"false", "off", "no", "0"})

# Consecutive failures per project directory.
_failures: dict[str, int] = {}


def _resolve_ruff(path_value: str, pathext: str) -> Optional[str]:
    """The absolute path of the first ``ruff`` executable in the absolute entries of
    *path_value*, or None.

    Empty and relative entries are skipped, and the current directory is never
    searched, so an executable inside the project tree runs only when the user put
    its directory on PATH (an activated virtualenv does). On Windows only ``.exe``
    and ``.com`` count."""
    suffixes = [""]
    if sys.platform == "win32":
        listed = (pathext or _DEFAULT_PATHEXT).lower().split(os.pathsep)
        suffixes = [e for e in listed if e in (".exe", ".com")] or [".exe", ".com"]
    for entry in path_value.split(os.pathsep):
        if not entry or not os.path.isabs(entry):
            continue
        for suffix in suffixes:
            candidate = os.path.join(entry, "ruff" + suffix)
            if os.path.isfile(candidate) and os.access(candidate, os.X_OK):
                return candidate
    return None


def find_ruff() -> Optional[str]:
    """The ruff executable on the current PATH, or None."""
    return _resolve_ruff(os.environ.get("PATH", ""), os.environ.get("PATHEXT", ""))


def diagnostics_enabled(cwd: Path) -> bool:
    """False when the project's ``.localcoder/config.toml`` turns ``diagnostics`` off
    (``false``, ``0`` or one of ``"false"``, ``"off"``, ``"no"``, ``"0"``).

    An unreadable config disables diagnostics: the opt-out cannot be read, so it
    cannot be honoured."""
    from ..project_config import ProjectConfigUnreadable, load_project_config
    try:
        cfg = load_project_config(cwd)
    except ProjectConfigUnreadable as e:
        log.debug("post-edit diagnostics skipped, project config unreadable: %s", e)
        return False
    value = cfg.get("diagnostics", True)
    if isinstance(value, str):
        return value.strip().lower() not in _OFF_WORDS
    return bool(value)


def _shown(path: Path, cwd: Path) -> str:
    """*path* relative to *cwd*, or absolute when it cannot be made relative (another drive)."""
    try:
        return os.path.relpath(path, cwd)
    except ValueError:
        return os.path.abspath(path)


def _note_failure(cwd: Path, note: str) -> str:
    """Count a failure for *cwd* and return *note*, with a closing remark
    once the project has reached MAX_FAILURES."""
    key = str(cwd)
    _failures[key] = _failures.get(key, 0) + 1
    if _failures[key] >= MAX_FAILURES:
        return f"{note}; post-edit diagnostics are off for this project until restart"
    return note


def _python_for(path: Path) -> tuple[Optional[tuple[int, int]], Optional[str]]:
    """The Python version the file *path* is for in the active session, and the interpreter that
    looks at it: the one of a version later than localm's own when it is installed, else None."""
    from ..toolchains import active_context
    ctx = active_context()
    lang = ctx.language("python", path) if ctx is not None else None
    m = re.match(r"(\d+)\.(\d+)", lang.version) if lang is not None and lang.version else None
    version = (int(m.group(1)), int(m.group(2))) if m else None
    if ctx is None or version is None or version <= sys.version_info[:2]:
        return version, None
    tool = ctx.python_judge(path).interpreter
    return version, tool.path if tool is not None and tool.minor() > sys.version_info[:2] else None


def _mistakes(path: Path, text: str, before: Optional[str]) -> list[tuple[int, str, str]]:
    """The mistakes in *text*, the content of *path*, that *before* did not have. A name that *before* used
    without defining it is not told again, wherever it stands now. All are told when the look at *before*
    gives no answer. Raises ``pycheck.CheckUnavailable`` when the one at *text* gives none."""
    version, exe = _python_for(path)

    def look(one: str) -> list[tuple[int, str, str]]:
        return pycheck.mistakes_in(one, path.name, version, exe, TIMEOUT_SECONDS)

    def known(one: str, found) -> list[tuple[str, ...]]:
        lines = one.split("\n")
        return [(rule, said) if rule == "F821" else
                (rule, re.sub(r"\bline \d+", "line", said), "".join(lines[line - 1:line]).strip()) for line, rule, said in found]

    now = look(text)
    if not now or not before:
        return now
    try:
        had = known(before, look(before))
    except pycheck.CheckUnavailable as e:
        log.debug("post-edit diagnostics: the text before was not looked at: %s", e)
        return now
    names, others = {one for one in had if one[0] == "F821"}, Counter(one for one in had if one[0] != "F821")
    new = []
    for found, one in zip(now, known(text, now), strict=True):
        if one in names or others[one] > 0:
            others[one] -= 1
        else:
            new.append(found)
    return new


def run_diagnostics(cwd: Path, paths: Sequence[Path], before: Mapping[Path, Optional[str]] | None = None) -> Optional[str]:
    """The ``[mistakes]`` block for the Python files in *paths*, or None when there is
    nothing to say (opted out, stopped after repeated failures, pyflakes not installed, no
    Python file, or no mistakes). A mistake that the text of *before* had is left out.

    A look that fails returns a one-line note instead of None, because silence
    would read as a clean result."""
    py = [p for p in paths if p.suffix.lower() == ".py"]
    if not py or _failures.get(str(cwd), 0) >= MAX_FAILURES or not diagnostics_enabled(cwd):
        return None
    findings, failed = [], ""
    for p in py:
        try:
            if p.stat().st_size > MAX_FILE_BYTES:
                continue
            text = textfile.read_text(p)
        except OSError:
            continue
        try:
            findings += [f"{_shown(p, cwd)}:{line}: {rule} {said}"
                         for line, rule, said in _mistakes(p, text, (before or {}).get(p))]
        except pycheck.PyflakesMissing as e:
            log.debug("post-edit diagnostics: %s", e)
            return None
        except pycheck.CheckUnavailable as e:
            log.debug("post-edit diagnostics: %s", e)
            failed = _note_failure(cwd, "[mistakes] not looked for: the check gave no answer")
            break
    if not failed:
        _failures.pop(str(cwd), None)
    if not findings:
        return failed or None
    more = len(findings) - MAX_DIAGNOSTICS
    return "\n".join([f"[mistakes] {len(findings)} issue(s):", *(f"  {line}" for line in findings[:MAX_DIAGNOSTICS]),
                      *([f"  ... and {more} more"] if more > 0 else []), *([failed] if failed else [])])
