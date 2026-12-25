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
# The rest of a line behind text that ends it: nothing, a comma, a semicolon, a comment.
_REST = r"(?=[ \t]*[,;]?[ \t]*(?:$|#|//|/\*|--))"
_GAP = 10             # how many other lines may stand between those of an edit that did not fit


class Place(NamedTuple):
    """The *text* at *line* of the file *path*; a file as a whole has line 0 and no text.
    *sure* is False where the file does not prove that something is missing, *of* tells apart
    what is missing at two places with the same text."""
    path: str
    line: int = 0
    text: str = ""
    sure: bool = True
    of: str = ""

    @property
    def key(self) -> tuple[str, str, str]:
        """What it is the place of, whatever line it has moved to."""
        return self.path, self.text, self.of


class Source(NamedTuple):
    """One kind of thing left open: what the model is told about it, and its places now."""
    says: str
    places: list[Place]


Search = tuple[re.Pattern, bool, int]      # see _as_found


class RefusedEdit(NamedTuple):
    """An edit that was not made: *old* is the text of the file it would replace, which stood
    there *times* times, or the text it looks for when that did not fit (0). *gone* are the
    lines it takes away, *added* those it adds when it takes none away, each with how often
    it stood in the file then."""
    path: str
    old: str
    new: str
    times: int
    find: Search
    gone: dict[str, tuple[int, Search]]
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


def _line(text: str, at: int) -> int:
    return text.count("\n", 0, at) + 1


def _starts_line(text: str, at: int) -> bool:
    return not text[max(0, at - 300):at].rsplit("\n", 1)[-1].strip()


def _as_found(text: str, pattern: str, start: int) -> Search:
    """How to look for *pattern* later, from its first place in *text* from *start* on: only at
    the end of a line when it stands at one there, whether it begins a line there, white
    space aside, and the number of that line."""
    find = re.compile(pattern)
    at = find.search(text, start) or find.search(text)
    if at and at[0][-1:] != "\n" and re.compile(_REST, re.M).match(text, at.end()):
        find = re.compile(pattern + _REST, re.M)
    return find, bool(at and _starts_line(text, at.start())), _line(text, at.start() if at else start)


def _places(text: str, find: Search) -> list[int]:
    """Where *find* stands in *text*."""
    return [at.start() for at in find[0].finditer(text) if not find[1] or _starts_line(text, at.start())]


def _in_order(text: str, lines: list[str]) -> int | None:
    """Where *lines* begin in *text* when all stand there in this order, near each other."""
    for first in re.finditer(_words(lines[0]), text) if lines else ():
        at: re.Match | None = first
        for line in lines[1:]:
            at = at and re.compile(_words(line)).search(text, at.end())
        if at and text.count("\n", first.start(), at.start()) < len(lines) + _GAP:
            return first.start()
    return None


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


def refused_edits(cwd: Path, edits: Any) -> dict[tuple[str, str, int], RefusedEdit]:
    """The edits of a refused ``edit_files`` call that can be looked for later, by file, the
    text they look for and how many before them look for the same. One edit alone, one without
    a file or without a change, and one that did not fit are left out, the last unless its
    lines stand in the file near each other. Each is looked for as if those before it were made."""
    from .tools.files import _resolve_edit
    found: dict[tuple[str, str, int], RefusedEdit] = {}
    files: dict[str, tuple[str, str | None]] = {}
    planned: dict[str, str] = {}
    for path, old, new in _usable(edits) if isinstance(edits, list) and len(edits) > 1 else ():
        name, now = files[path] if path in files else files.setdefault(path, _file(cwd, path))
        text = planned.get(name, now)
        if text is None or not old.strip() or old == new:
            continue
        before, after = _lines(old), _lines(new)
        place = _resolve_edit(text, old)
        start = place[0] if place else _in_order(text, before)
        same = sum(key[:2] == (name, old) for key in found)
        if start is None:
            continue
        there = text[start:place[1]] if place else old
        find = _as_found(rest := _without(text, there, [new]), re.escape(there), start)
        times, gone = len(_places(rest, find)) if place else 0, {}
        times = min(times, len(_places(_without(now or "", there, [new]), find)) - same or times)
        for ln in (ln for ln in before if ln not in after):
            at = _as_found(rest := _without(text, ln, after), _words(ln), start)
            gone[ln] = len(_places(rest, at)), at
        added = {} if gone else {ln: len(re.findall(_words(ln), text)) for ln in after if ln not in before}
        if times > 0 or gone and not place:
            found[name, old, same] = RefusedEdit(name, there, new, times, find, gone, added)
        if place:
            planned[name] = text[:start] + new + text[place[1]:]
    return found


def without_made(cwd: Path, kept: dict[tuple[str, str, int], RefusedEdit], edits: Any) -> dict[tuple[str, str, int], RefusedEdit]:
    """*kept* without those that *edits*, which were made, stand for: the same text of the same
    file, whatever is written in its place. An edit that did not fit loses the lines that a
    made one around its first line does not have."""
    kept = dict(kept)
    for path, old, _new in _usable(edits) if kept else ():
        name, lines = _file(cwd, path)[0], _lines(old)
        if same := [key for key in kept if key[:2] == (name, old)]:
            del kept[min(same)]
        for key, edit in kept.items():
            if edit.path == name and not edit.times and len(lines) > 1 and _lines(edit.old)[0] in lines:
                kept[key] = edit._replace(gone={ln: was for ln, was in edit.gone.items() if ln in lines})
    return kept


def open_places(cwd: Path, edits: dict[tuple[str, str, int], RefusedEdit]) -> list[Place]:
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
        before, after = _lines(edit.old), _lines(edit.new)
        left = [(line, spots[0], False) for line, then in edit.added.items() if len(re.findall(_words(line), text)) <= then]
        for line, (then, find) in edit.gone.items():
            at = _places(_without(text, line, after), find)
            if whole:
                left.append((line, next((n for n in at if n >= spots[0]), spots[0]), True))
            elif len(at) >= then > 0:
                left.append((line, min(at, key=lambda n, find=find: abs(_line(text, n) - find[2])), True))
        if whole and not edit.gone and not edit.added:
            first = re.compile(_words(before[0])).search(text, spots[0]) if before else None
            left.append((before[0] if before else "", first.start() if first else spots[0], True))
        found.update({Place(edit.path, _line(text, at), line if sure else f"not added: {line}", sure, edit.old): None
                      for line, at, sure in left})
    return list(found)


def question(sources: list[Source]) -> str:
    """The one message about everything in *sources*. A place two of them name stands in the
    first only."""
    seen: set[tuple[str, int]] = set()
    parts = ["[unfinished] Before you end:"]
    for says, places in sources:
        fresh = list({p[:3]: p for p in places if (p.path, p.line) not in seen}.values())
        seen.update((p.path, p.line) for p in fresh)
        if fresh:
            parts += [says, *(f"- {p.path}" + (f" line {p.line}" if p.line else "") + (f": {p.text[:_SHOWN]}" if p.text else "")
                              + ("..." if len(p.text) > _SHOWN else "") for p in fresh[:MOST_PLACES])]
        if len(fresh) > MOST_PLACES:
            parts.append(f"- and {len(fresh) - MOST_PLACES} more")
    return "\n".join([*parts, "Do this now. Only if the task is done without all of it, begin your reply with "
                              "[not needed] and give your final answer."])


def in_short(places: list[Place]) -> tuple[str, ...]:
    """*places* in short, one for each file: ``a.py:7,11``, with ``(+5)`` for five lines more."""
    lines: dict[str, set[int]] = {}
    for p in places:
        lines.setdefault(p.path, set()).add(p.line)
    return tuple(path + (f":{','.join(map(str, sorted(at)[:_MOST_LINES]))}" if all(at) else "")
                 + (f" (+{len(at) - _MOST_LINES})" if len(at) > _MOST_LINES else "") for path, at in lines.items())
