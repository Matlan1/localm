# SPDX-License-Identifier: AGPL-3.0-or-later
"""What a run is about to end without: a file whose writing was cut off, an edit that was
refused together with others and never made. The model is asked about all of it once, in
one message (``agent/loop.py`` ``_run_left_open_gate``)."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, NamedTuple

MOST_PLACES = 30      # how many places one source names
_SHOWN = 100          # how much of a line is shown


class Place(NamedTuple):
    """The *text* at *line* of the file *path*; a file as a whole has line 0 and no text."""
    path: str
    line: int = 0
    text: str = ""


class Source(NamedTuple):
    """One kind of thing left open: what the model is told about it, and its places now."""
    says: str
    places: list[Place]


class RefusedEdit(NamedTuple):
    """An edit that was not made. *texts* are the lines it would take away or, when it takes
    none away, those it would add (*adds*), each with how often it stood in the file then;
    *new* is the text it would write and *near* the first line of the text it looks for."""
    path: str
    texts: dict[str, int]
    adds: bool
    new: str
    near: str


def _pattern(text: str) -> re.Pattern:
    """*text* with any white space between its words, never inside a longer word."""
    body = r"\s+".join(map(re.escape, text.split()))
    return re.compile((r"(?<!\w)" if text[:1].isalnum() or text[:1] == "_" else "") + body
                      + (r"(?!\w)" if text[-1:].isalnum() or text[-1:] == "_" else ""))


def _count(text: str, wanted: str, new: str = "") -> int:
    """How often *wanted* stands in *text*, without those that *new* brought there."""
    find = _pattern(wanted)
    inside = len(find.findall(new))
    return len(find.findall(text)) - (inside * len(_pattern(new).findall(text)) if inside else 0)


def _read(cwd: Path, path: str) -> str | None:
    """The text of the file *path* in *cwd*, None when it is not there or outside of it."""
    from .tools.base import _confine
    try:
        return _confine(cwd, path).read_text(encoding="utf-8", errors="replace")
    except OSError:      # PermissionError for a path outside of cwd is one of them
        return None


def refused_edits(cwd: Path, edits: Any) -> dict[tuple[str, str], RefusedEdit]:
    """The edits of a refused ``edit_files`` call that can be looked for later, by path and
    the text they look for. One edit alone, one without a file or without a change, one
    whose lines are not in the file, and a line without a word (``}``) are left out."""
    found: dict[tuple[str, str], RefusedEdit] = {}
    for edit in edits if isinstance(edits, list) and len(edits) > 1 else ():
        path, old, new = [edit.get(k) if isinstance(edit, dict) else None for k in ("path", "old", "new")]
        if not (isinstance(path, str) and isinstance(old, str) and isinstance(new, str)):
            continue
        text = _read(cwd, path)
        before, after = [[ln.strip() for ln in part.splitlines() if re.search(r"\w", ln)] for part in (old, new)]
        if text is None or not before:
            continue
        gone = [ln for ln in before if ln not in after]
        added = [] if gone else [ln for ln in after if ln not in before]
        counts = {ln: _count(text, ln) for ln in added}
        counts.update({ln: n for ln in gone if (n := _count(text, ln, new)) > 0})
        if counts:
            found[Path(path).as_posix(), old] = RefusedEdit(Path(path).as_posix(), counts, not gone, new, before[0])
    return found


def open_places(cwd: Path, edits: dict[tuple[str, str], RefusedEdit]) -> list[Place]:
    """Where *edits* are still not made: each line that stands in its file as often as when
    the edit was refused, or that was to be added and is not there."""
    found: dict[tuple[str, int], Place] = {}
    for edit in edits.values():
        text = _read(cwd, edit.path)
        for wanted, then in edit.texts.items() if text is not None else ():
            now = _count(text or "", wanted, "" if edit.adds else edit.new)
            if (now > then) if edit.adds else (now < then):
                continue
            at = _pattern(edit.near if edit.adds else wanted).search(text or "")
            line = (text or "").count("\n", 0, at.start()) + 1 if at else 0
            shown = wanted if len(wanted) <= _SHOWN else wanted[:_SHOWN - 3] + "..."
            found.setdefault((edit.path, line), Place(edit.path, line, f"not added: {shown}" if edit.adds else shown))
    return list(found.values())[:MOST_PLACES]


def question(sources: list[Source]) -> str:
    """The one message about everything in *sources*. A place two of them name stands in the
    first only."""
    seen: set[tuple[str, int]] = set()
    parts = ["[unfinished] Before you end:"]
    for says, places in sources:
        fresh = [p for p in places if (p.path, p.line) not in seen]
        seen.update((p.path, p.line) for p in fresh)
        if fresh:
            parts += [says, *(f"- {p.path}" + (f" line {p.line}" if p.line else "") + (f": {p.text}" if p.text else "")
                              for p in fresh)]
    return "\n".join([*parts, "Do this now. If the task is done without it, begin your reply with [not needed] and "
                              "give your final answer."])


def in_short(places: list[Place]) -> tuple[str, ...]:
    """*places* in short, one for each file: ``a.py:7,11``."""
    lines: dict[str, list[int]] = {}
    for p in places:
        lines.setdefault(p.path, []).append(p.line)
    return tuple(f"{path}:{','.join(map(str, sorted(at)))}" if all(at) else path for path, at in lines.items())
