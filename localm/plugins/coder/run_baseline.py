# SPDX-License-Identifier: AGPL-3.0-or-later
"""What the files of a run held when the run began.

The pre-done checks judge only what a run wrote. A file changed earlier in the
session is read at the start of each run (:func:`snapshot`); a file the run is
first to change has the original the session recorded for it. :func:`start_text`
answers with either, ``""`` for a file the run created, and None when the start
is not known. :func:`added_line_numbers` and :func:`run_diff` measure the run's
text against it.
"""

from __future__ import annotations

import difflib
from pathlib import Path
from typing import Optional

from .diffutil import unified_diff_lines

MAX_BYTES = 2_000_000
MAX_DIFF_LINES = 20_000


def snapshot(cwd: Path, changed: dict) -> dict[str, Optional[str]]:
    """The text now on disk of every file in *changed* (the session's
    changed-files map, keyed by path relative to *cwd*): ``""`` for a file that
    is gone, None for one too large or unreadable."""
    out: dict[str, Optional[str]] = {}
    for key in list(changed):
        path = Path(cwd) / key
        try:
            if not path.is_file():
                out[key] = ""
            elif path.stat().st_size > MAX_BYTES:
                out[key] = None
            else:
                out[key] = path.read_bytes().decode("utf-8", errors="replace")
        except OSError:
            out[key] = None
    return out


def start_text(snap: dict, changed: dict, key: str) -> Optional[str]:
    """The text of *key* when the run began: from *snap* when the file was
    already changed then, else the original the session recorded in *changed*
    (``""`` when the run created the file). None when it is not known."""
    if key in snap:
        return snap[key]
    entry = changed.get(key)
    if entry is None:
        return None
    original = entry["original"]
    if original is None:
        return ""
    if len(original) > MAX_BYTES:
        return None
    return original.decode("utf-8", errors="replace")


def added_line_numbers(old: str, new: str) -> Optional[set]:
    """The 1-based numbers of the lines of *new* that *old* does not hold (added
    or rewritten), or None when the files are too long to compare."""
    old_lines, new_lines = old.splitlines(), new.splitlines()
    if len(old_lines) > MAX_DIFF_LINES or len(new_lines) > MAX_DIFF_LINES:
        return None
    matcher = difflib.SequenceMatcher(None, old_lines, new_lines, autojunk=False)
    added: set[int] = set()
    for tag, _i1, _i2, j1, j2 in matcher.get_opcodes():
        if tag in ("insert", "replace"):
            added.update(range(j1 + 1, j2 + 1))
    return added


def run_diff(cwd: Path, snap: dict, changed: dict, paths: list[str]) -> dict[str, str]:
    """The unified diff of each of *paths* from its text at the start of the run
    to its text now, for the files that differ and whose start is known."""
    out: dict[str, str] = {}
    for key in paths:
        old = start_text(snap, changed, key)
        if old is None:
            continue
        path = Path(cwd) / key
        try:
            new = path.read_bytes().decode("utf-8", errors="replace") if path.is_file() else ""
        except OSError:
            continue
        diff = "".join(unified_diff_lines(
            old, new, f"a/{key}" if old else "/dev/null", f"b/{key}" if new else "/dev/null"))
        if diff:
            out[key] = diff
    return out
