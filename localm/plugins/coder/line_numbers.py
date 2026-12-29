# SPDX-License-Identifier: AGPL-3.0-or-later
"""Line numbers of LocaLM's own answers in a text the model writes: they belong to the
answer, not to the file. No file is read here."""

from __future__ import annotations

import re
from typing import Callable, Iterable, NamedTuple, Optional

# The tools whose answers put a line number in front of each line of a file.
NUMBERING = frozenset({"grep", "read_output", "edit_file", "edit_files", "patch_file", "search_replace"})
_FORM = re.compile(r"( {0,3}(\d{1,7})(?:\t|: ))(.*)")


class _Line(NamedTuple):
    head: str       # the number as written, with what stands between it and the text
    number: int
    text: str


def _read(line: str) -> Optional[_Line]:
    """*line* taken apart when it begins with a number exactly as an answer writes it, else None."""
    m = _FORM.fullmatch(line)
    if m is None:
        return None
    number = int(m[2])
    return _Line(m[1], number, m[3]) if m[1] in (f"{number}\t", f"{number:4d}: ") else None


def shown_lines(messages: Iterable[str]) -> set[str]:
    """The lines with a number in the answers of :data:`NUMBERING` tools in *messages*."""
    found: set[str] = set()
    for message in messages:
        for block in message.split('<tool_result name="')[1:]:
            if block.partition('"')[0] in NUMBERING:
                for line in block.partition("\n</tool_result>")[0].split("\n"):
                    found.update(one for one in (line, line[2:]) if _read(one))        # grep marks a line with two signs
    return found


def left_in(before: str, after: str, shown: Callable[[], set[str]]) -> str:
    """The first line with a number of an answer that a change from *before* to *after* puts into
    a file, "" for none. *shown* gives :func:`shown_lines`, asked only when a new line has such a form.

    Judged are the new lines with that form. More than half of them have to be known: the line was shown
    so; or, when *before* holds text, it repeats the line of its number, stands on that line now, or its number was shown
    with a line it replaces. A file that already has a line with that form is not judged."""
    old, new = before.split("\n"), after.split("\n")
    had, stays = set(old), set(new)
    fresh = [(at, line, read) for at, line in enumerate(new, 1) if line not in had and (read := _read(line))]
    if not fresh or any(map(_read, had)):
        return ""
    seen, gone, holds = shown(), [line for line in had if line and line not in stays], bool(before.strip())
    replaced = {one.head for line in seen if (one := _read(line)) and one.text in gone} if gone else set()
    known = sum(1 for at, line, read in fresh if (
        bool(read.text) and line in seen
        or holds and (at == read.number or read.head in replaced
                      or 0 < read.number <= len(old) and old[read.number - 1] == read.text)))
    return fresh[0][1] if known * 2 > len(fresh) else ""


def in_wanted(wanted: str, text: str, shown: Callable[[], set[str]]) -> str:
    """The first line with a number of an answer in *wanted*, the lines a change expects in the file text *text*
    and that do not stand there; "" when more than half of its lines that are not blank carry none."""
    lines = [line for line in wanted.split("\n") if line.strip()]
    read = [(line, one) for line in lines if (one := _read(line))]
    if len(read) * 2 <= len(lines):
        return ""
    old, seen = text.split("\n"), shown()
    known = sum(line in seen or 0 < one.number <= len(old) and old[one.number - 1] == one.text for line, one in read)
    return read[0][0] if known * 2 > len(read) else ""
