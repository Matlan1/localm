# SPDX-License-Identifier: AGPL-3.0-or-later
"""What a run is about to end without: a file whose writing was cut off, an edit that was
refused together with others and never made. The model is asked about all of it once, in
one message (``agent/loop.py`` ``_run_left_open_gate``)."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, NamedTuple

from localm import textfile

MOST_PLACES = 30      # how many places of one source are named
_MOST_LINES = 10      # how many lines of one file stand in the short form
_SHOWN = 100          # how much of a line is shown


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


class RefusedEdit(NamedTuple):
    """An edit that was not made: *old* is the text of the file it would replace, which stood
    there *times* times, or the text it looks for when that did not fit (0). *begins* and
    *ends* say whether it began and ended a line there, white space aside."""
    path: str
    old: str
    new: str
    times: int = 0
    begins: bool = False
    ends: bool = False


def _begins(text: str, at: int) -> bool:
    return not text[max(0, at - 300):at].rsplit("\n", 1)[-1].strip()


def _spots(text: str, edit: RefusedEdit) -> list[int]:
    """Where the old text of *edit* stands in *text*, not as a part of its new text and only
    at the begin and end of a line where it stood at one."""
    if edit.old in edit.new:
        text = text.replace(edit.new, "\0" * len(edit.new))
    find = re.compile(re.escape(edit.old) + (r"(?=[ \t]*$)" if edit.ends else ""), re.M)
    return [at.start() for at in find.finditer(text) if not edit.begins or _begins(text, at.start())]


def _plain(line: str) -> str:
    """*line* without what may differ: white space, a comma or semicolon at its end. "" when it
    has no word."""
    return " ".join(line.split()).rstrip(",; ") if re.search(r"\w", line) else ""


def _file(cwd: Path, path: Any) -> tuple[str, str | None]:
    """The name of the file *path* below *cwd* and its text, None when it is not there or
    outside of *cwd*."""
    from .tools.base import _confine
    try:
        found = _confine(cwd, str(path))
        return found.relative_to(cwd.resolve()).as_posix(), textfile.read_text(found)
    except (OSError, ValueError):      # PermissionError for a path outside of cwd is one of them
        return str(path), None


def _usable(edits: Any) -> list[tuple[str, str, str]]:
    """Path, old and new text of each of *edits* that has all three."""
    found: list[tuple[str, str, str]] = []
    for edit in edits if isinstance(edits, list) else ():
        path, old, new = [edit.get(k) if isinstance(edit, dict) else None for k in ("path", "old", "new")]
        if isinstance(path, str) and isinstance(old, str) and isinstance(new, str):
            found.append((path, re.sub(r"\r\n?", "\n", old), re.sub(r"\r\n?", "\n", new)))
    return found


def refused_edits(cwd: Path, edits: Any) -> dict[tuple[str, str], RefusedEdit]:
    """The edits of a refused ``edit_files`` call, by file and the text they look for. One edit
    alone, one without a file and one without a change are left out."""
    from .tools.files import _resolve_edit
    found: dict[tuple[str, str], RefusedEdit] = {}
    files: dict[str, tuple[str, str | None]] = {}
    for path, old, new in _usable(edits) if isinstance(edits, list) and len(edits) > 1 else ():
        name, text = files[path] if path in files else files.setdefault(path, _file(cwd, path))
        if text is None or not old.strip() or old == new:
            continue
        edit = RefusedEdit(name, old, new)
        if place := _resolve_edit(text, old):
            start, end = place[:2]
            edit = RefusedEdit(name, text[start:end], new, 0, text[start] != "\n" and _begins(text, start),
                               text[end - 1] != "\n" and not text[end:end + 300].split("\n", 1)[0].strip())
            edit = edit._replace(times=len(_spots(text, edit)))
        found[name, old] = edit
    return found


def without_made(cwd: Path, kept: dict[tuple[str, str], RefusedEdit], edits: Any) -> dict[tuple[str, str], RefusedEdit]:
    """*kept* without those that look for the same text of the same file as one of *edits*,
    which were made, whatever that wrote in its place. One inside a longer text of a made edit
    stays, as one that is no longer sure to be missing. One that would take a made edit back is left out."""
    made = [(_file(cwd, path)[0], old) for path, old, _new in _usable(edits)] if kept else []
    wrote = [(_file(cwd, path)[0], old, new) for path, old, new in _usable(edits)] if kept else []
    return {key: edit._replace(times=0) if any(path == edit.path and edit.old in old for path, old in made) else edit
            for key, edit in kept.items() if key not in made and not any(
                path == edit.path and edit.old in new and edit.old not in old and edit.new and edit.new in old for path, old, new in wrote)}


def open_places(cwd: Path, edits: dict[tuple[str, str], RefusedEdit]) -> list[Place]:
    """Where *edits* are not made. An edit is *sure* to be missing while the whole text it
    replaces stands in its file as often as when it was refused. Not *sure* is a line it takes
    away that still stands somewhere when that is not so, and a line it only adds."""
    found: dict[Place, None] = {}
    files: dict[str, tuple[str | None, dict[str, int]]] = {}
    for path in {edit.path for edit in edits.values()}:
        files[path] = _file(cwd, path)[1], {}
        for number, line in enumerate((files[path][0] or "").split("\n"), 1):
            files[path][1].setdefault(_plain(line), number)
    for edit in edits.values():
        text, lines = files[edit.path]
        if text is None:
            continue
        before, after = [{_plain(ln): ln.strip() for ln in part.split("\n") if _plain(ln)} for part in (edit.old, edit.new)]
        gone, added = before.keys() - after.keys(), after.keys() - before.keys()
        spots = _spots(text, edit) if edit.times else []
        whole = 0 < edit.times <= len(spots)
        if added and not gone:
            left = [(lines.get(next(iter(before), ""), 1), f"not added: {after[ln]}", False)
                    for ln in after if ln in added and (whole or ln not in lines)]
        elif whole:
            left = [(number, ln.strip(), True)
                    for number, ln in enumerate(edit.old.split("\n"), text.count("\n", 0, spots[0]) + 1)
                    if (_plain(ln) in gone if gone else ln.strip())]
        else:
            left = [(lines[ln], before[ln], False) for ln in before if ln in gone and ln in lines]
        found.update({Place(edit.path, line, shown, sure, edit.old): None for line, shown, sure in left})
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
