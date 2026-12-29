# SPDX-License-Identifier: AGPL-3.0-or-later
"""Line numbers of LocaLM's own answers in a text the model writes: they belong to the
answer, not to the file. No file is read here."""

from __future__ import annotations

import re
from difflib import SequenceMatcher
from typing import Callable, Iterable, NamedTuple, Optional

# The tools whose answers put a line number in front of each line of a file.
NUMBERING = frozenset({"grep", "read_output", "edit_file", "edit_files", "patch_file", "search_replace"})
_FORM = re.compile(r"( {0,3}(\d{1,7})(?:\t|: ))(.*)")
_LIKE = 0.5             # from this likeness on (1 is the same) a line is a changed form of another
_COMPARED = 200         # characters of a line that are compared

# What stood behind each number as it was written: "  12: " -> the texts shown with it.
Shown = dict[str, set[str]]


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


def may_carry(text: str) -> bool:
    """Whether a line of *text* begins like a line with a number, also where a tab or a line break is written as ``\\t`` or ``\\n``."""
    return any(_read(line) for line in text.replace("\\t", "\t").replace("\\n", "\n").replace("\r\n", "\n").split("\n"))


def shown_lines(messages: Iterable[str]) -> Shown:
    """The lines with a number in the answers of :data:`NUMBERING` tools in *messages*."""
    found: Shown = {}

    def keep(line: str) -> None:
        if one := _read(line):
            found.setdefault(one.head, set()).add(one.text)

    for message in messages:
        for block in message.split('<tool_result name="')[1:]:
            tool, lines = block.partition('"')[0], block.partition("\n</tool_result>")[0].split("\n")
            if tool not in NUMBERING:
                continue
            of_grep = tool == "grep" or tool == "read_output" and any(line.endswith(", from grep]") for line in lines[:4])
            for line in lines:
                keep(line)
                if of_grep:                                     # grep marks each line with two signs
                    keep((line.partition("\t")[2] if tool == "read_output" else line)[2:])
    return found


def _stems_from(line: str, read: _Line, text: str) -> bool:
    """Whether *line* is *text*, once shown behind its number or standing there in the file, with that number put before it,
    also when it was changed. False when the number is part of *text* itself."""
    if read.text == text:
        return True
    if line == text:
        return False
    bare, whole = (SequenceMatcher(None, one[:_COMPARED].casefold(), text[:_COMPARED].casefold(), autojunk=False).ratio() for one in (read.text, line))
    return bare >= _LIKE and bare > whole


def left_in(before: str, after: str, shown: Callable[[], Shown]) -> str:
    """The first line with a number of an answer that a change from *before* to *after* puts into
    a file, "" for none. *shown* gives :func:`shown_lines`, asked only when a new line has such a form.

    Judged are the new lines with that form and a text behind it. More than half of them have to come from a line that
    was shown with the number, or that has it in *before* (:func:`_stems_from`); or the number was shown with a line that is
    gone, or is that of the line it takes the place of. A file that already has a line with that form is not judged."""
    old, new = before.split("\n"), after.replace("\r\n", "\n").split("\n")
    had, stays = set(old), set(new)
    fresh = [(at, line, read) for at, line in enumerate(new, 1) if line not in had and (read := _read(line)) and read.text.strip()]
    if not fresh or any(map(_read, had)):
        return ""
    seen, gone, known = shown(), {line for line in had if line.strip() and line not in stays}, 0
    for at, line, read in fresh:
        texts, there = seen.get(read.head, set()), old[read.number - 1] if 0 < read.number <= len(old) else ""
        known += (read.text in texts or bool(there.strip()) and _stems_from(line, read, there) or not gone.isdisjoint(texts)
                  or at == read.number and there in gone and not re.match(rf"\s*{read.number}\b", there)
                  or any(_stems_from(line, read, text) for text in texts))
    return fresh[0][1] if known * 2 > len(fresh) else ""


def in_wanted(wanted: str, text: str, shown: Callable[[], Shown]) -> str:
    """The first line with a number of an answer in *wanted*, the lines a change expects in the file text *text*
    and that do not stand there; "" when more than half of its lines that are not blank carry none."""
    lines = [line for line in wanted.replace("\r\n", "\n").split("\n") if line.strip()]
    read = [(line, one) for line in lines if (one := _read(line))]
    if len(read) * 2 <= len(lines):
        return ""
    old, seen = text.split("\n"), shown()
    known = sum(one.text in seen.get(one.head, ()) or 0 < one.number <= len(old) and old[one.number - 1] == one.text for line, one in read)
    return read[0][0] if known * 2 > len(read) else ""
