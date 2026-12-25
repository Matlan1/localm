# SPDX-License-Identifier: AGPL-3.0-or-later
"""What a run is about to end without: a file whose writing was cut off, an edit that was
refused together with others and never made. The model is asked about all of it once, in
one message (``agent/loop.py`` ``_run_left_open_gate``)."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, NamedTuple

MOST_PLACES = 30      # how many places of one source are named
_MOST_LINES = 10      # how many lines of one file stand in the short form
_SHOWN = 100          # how much of a line is shown


class Place(NamedTuple):
    """The *text* at *line* of the file *path*; a file as a whole has line 0 and no text.
    *sure* is False where the file does not prove that something is missing."""
    path: str
    line: int = 0
    text: str = ""
    sure: bool = True


class Source(NamedTuple):
    """One kind of thing left open: what the model is told about it, and its places now."""
    says: str
    places: list[Place]


class RefusedEdit(NamedTuple):
    """An edit that was not made: *old* is the text of the file it would replace, which stood
    there *times* times, or the text it looks for when the file has none (0). *gone* are the
    lines it takes away, *added* those it adds when it takes none away, each with how often
    it stood in the file then. *find* and those in *gone*: see :func:`_as_found`."""
    path: str
    old: str
    new: str
    times: int
    find: tuple[re.Pattern, bool]
    gone: dict[str, tuple[int, tuple[re.Pattern, bool]]]
    added: dict[str, int]


def _lines(text: str) -> list[str]:
    """The lines of *text* that hold a word, without the white space around them."""
    return [ln.strip() for ln in text.splitlines() if re.search(r"\w", ln)]


def _words(line: str) -> str:
    """The pattern of *line* with any white space between its words, never inside a longer word."""
    first, *rest = map(re.escape, line.split())
    # The look-behind stands after the first word: a pattern that begins with plain text is found faster.
    return (first + (rf"(?<!\w{first})" if re.match(r"\w", line) else "")
            + "".join(rf"\s+{word}" for word in rest) + (r"(?!\w)" if re.search(r"\w\Z", line) else ""))


def _starts_line(text: str, at: int) -> bool:
    return not text[max(0, at - 300):at].rsplit("\n", 1)[-1].strip()


def _as_found(text: str, pattern: str, start: int = 0) -> tuple[re.Pattern, bool]:
    """The search for *pattern*, only at the end of a line where it stands at one in *text*, at
    its first place from *start* on, and whether it begins a line there, white space aside."""
    plain = re.compile(pattern)
    at = plain.search(text, start) or plain.search(text)
    if at and at[0][-1:] != "\n" and re.compile(r"[ \t]*$", re.M).match(text, at.end()):
        plain = re.compile(pattern + r"(?=[ \t]*$)", re.M)
    return plain, bool(at and _starts_line(text, at.start()))


def _places(text: str, find: tuple[re.Pattern, bool]) -> list[int]:
    """Where *find*, one of :func:`_as_found`, stands in *text*."""
    return [at.start() for at in find[0].finditer(text) if not find[1] or _starts_line(text, at.start())]


def _without(text: str, old: str, new: list[str]) -> str:
    """*text*, as long as before, with each part of *new* that holds *old* blanked out."""
    for part in new:
        if old in part:
            text = text.replace(part, "\0" * len(part))
    return text


def _file(cwd: Path, path: Any) -> tuple[str, str | None]:
    """The name of the file *path* below *cwd* and its text, None when it is not there or
    outside of *cwd*."""
    from .tools.base import _confine
    try:
        found = _confine(cwd, str(path))
        return found.relative_to(cwd.resolve()).as_posix(), found.read_text(encoding="utf-8", errors="replace")
    except (OSError, ValueError):      # PermissionError for a path outside of cwd is one of them
        return str(path), None


def _usable(edits: Any) -> list[tuple[str, str, str]]:
    """Path, old and new text of each of *edits* that has all three."""
    parts = [tuple(e.get(k) for k in ("path", "old", "new")) for e in edits if isinstance(e, dict)] \
        if isinstance(edits, list) else []
    return [(path, *(re.sub(r"\r\n?", "\n", text) for text in texts)) for path, *texts in parts
            if all(isinstance(part, str) for part in (path, *texts))]


def refused_edits(cwd: Path, edits: Any) -> dict[tuple[str, str], RefusedEdit]:
    """The edits of a refused ``edit_files`` call that can be looked for later, by file and
    the text they look for. One edit alone, one without a file or without a change, and one
    of which nothing is in the file are left out."""
    from .tools.files import _resolve_edit
    found: dict[tuple[str, str], RefusedEdit] = {}
    files: dict[str, tuple[str, str | None]] = {}
    for path, old, new in _usable(edits) if isinstance(edits, list) and len(edits) > 1 else ():
        name, text = files[path] if path in files else files.setdefault(path, _file(cwd, path))
        if text is None or not old.strip() or old == new:
            continue
        place = _resolve_edit(text, old)
        there = text[place[0]:place[1]] if place else old
        rest = _without(text, there, [new])
        find = _as_found(rest, re.escape(there))
        times, gone = len(_places(rest, find)), {}
        before, after = _lines(old), _lines(new)
        for ln in (ln for ln in before if ln not in after):
            rest = _without(text, ln, after)
            gone[ln] = len(_places(rest, at := _as_found(rest, _words(ln), place[0] if place else 0))), at
        added = {} if gone else {ln: len(re.findall(_words(ln), text)) for ln in after if ln not in before}
        if times or any(n for n, _at in gone.values()) or added and before:
            found[name, old] = RefusedEdit(name, there, new, times, find, gone, added)
    return found


def without_made(cwd: Path, kept: dict[tuple[str, str], RefusedEdit], edits: Any) -> dict[tuple[str, str], RefusedEdit]:
    """*kept* without those that *edits*, which were made, stand for: the same text of the same
    file, or a longer one around a text that was there once, whatever they write in its place."""
    made = [(_file(cwd, path)[0], old) for path, old, _new in _usable(edits)] if kept else []
    return {key: edit for key, edit in kept.items() if key not in made
            and not any(path == edit.path and edit.times == 1 and edit.old in old for path, old in made)}


def open_places(cwd: Path, edits: dict[tuple[str, str], RefusedEdit]) -> list[Place]:
    """Where *edits* are still not made. While the text an edit replaces stands in its file as
    often as when it was refused, that is each of its lines; when it is gone, those of its lines
    that still stand there as often. A line that was only to be added is not *sure*."""
    found: dict[Place, None] = {}
    texts = {path: _file(cwd, path)[1] for path in {edit.path for edit in edits.values()}}
    for edit in edits.values():
        text = texts[edit.path]
        if text is None:
            continue
        spots = _places(_without(text, edit.old, [edit.new]), edit.find) if edit.times else []
        whole = 0 < edit.times <= len(spots)
        if edit.times and not whole and (spots or not edit.gone):
            continue
        before, after, left = _lines(edit.old), _lines(edit.new), []
        near = re.search(_words(before[0]), text) if before and not whole else None
        start = spots[0] if whole else near.start() if near else 0
        for line, (then, find) in edit.gone.items():
            at = _places(_without(text, line, after), find)
            if whole or len(at) >= then > 0:
                left.append((line, next((n for n in at if n >= start), at[0] if at else start), True))
        left += [(f"not added: {line}", start, False) for line, then in edit.added.items()
                 if len(re.findall(_words(line), text)) <= then]
        if whole and not edit.gone and not edit.added:
            left.append((before[0] if before else "", start, True))
        found.update({Place(edit.path, text.count("\n", 0, at) + 1, line, sure): None for line, at, sure in left})
    return list(found)


def question(sources: list[Source]) -> str:
    """The one message about everything in *sources*. A place two of them name stands in the
    first only."""
    seen: set[tuple[str, int]] = set()
    parts = ["[unfinished] Before you end:"]
    for says, places in sources:
        fresh = [p for p in places if (p.path, p.line) not in seen]
        seen.update((p.path, p.line) for p in fresh)
        if fresh:
            parts += [says, *(f"- {p.path}" + (f" line {p.line}" if p.line else "") + (f": {p.text[:_SHOWN]}" if p.text else "")
                              + ("..." if len(p.text) > _SHOWN else "") for p in fresh[:MOST_PLACES])]
        if len(fresh) > MOST_PLACES:
            parts.append(f"- and {len(fresh) - MOST_PLACES} more")
    return "\n".join([*parts, "Do this now. If the task is done without it, begin your reply with [not needed] and "
                              "give your final answer."])


def in_short(places: list[Place]) -> tuple[str, ...]:
    """*places* in short, one for each file: ``a.py:7,11``, with ``(+5)`` for five lines more."""
    lines: dict[str, set[int]] = {}
    for p in places:
        lines.setdefault(p.path, set()).add(p.line)
    return tuple(path + (f":{','.join(map(str, sorted(at)[:_MOST_LINES]))}" if all(at) else "")
                 + (f" (+{len(at) - _MOST_LINES})" if len(at) > _MOST_LINES else "") for path, at in lines.items())
