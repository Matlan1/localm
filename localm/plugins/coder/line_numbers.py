# SPDX-License-Identifier: AGPL-3.0-or-later
"""Line numbers of LocaLM's own answers in a text the model writes: they belong to the
answer, not to the file. No file is read here."""

from __future__ import annotations

import re
from difflib import SequenceMatcher
from typing import Callable, Iterable, NamedTuple, Optional

# The tools whose answers put a line number in front of lines of a file, beside a read (:data:`_READ`).
NUMBERING = frozenset({"grep", "read_output", "edit_file", "edit_files", "patch_file", "search_replace"})
_FORM = re.compile(r"( *)(\d{1,7})(\t|: )(.*)")
# A file as read_file shows it, also to a sub-agent and where a person attached it.
_READ = "</lines>\n<content>\n"
NUMBERED = "\n[LocaLM put a number and a tab before each line; the file itself has neither.]"      # behind such a read
NO_NUMBERS = ("\n[The lines above carry no numbers. For line numbers call outline_file(path): it gives the first and last "
              "line of each declaration; grep gives those of a text.]")               # behind a read without them
_WITHOUT = "\n[LocaLM took the line numbers out of this to save room. grep and outline_file give them.]"
_AFTER_A_CUT = re.compile(r"\n\[file truncated - lines \d+-(\d+) of \d+ are missing ")
_ELIDED = "chars of tool output elided to save context"          # in the line where agent/context.py cuts a long answer
_COUNTED = re.compile(r"\d+\b")
_LIKE = 0.5             # from this likeness on (1 is the same) a line is a changed form of another
_COMPARED = 80          # characters of a line that are compared
_MOST = 20              # texts shown with one number that a line is compared with, the newest

# What stood behind each number as it was written, in this order: "  12: " -> the texts shown with it.
Shown = dict[str, dict[str, None]]


class _Line(NamedTuple):
    head: str       # the number as an answer writes it, with what stands between it and the text
    number: int
    text: str
    exact: bool     # False when more or fewer blanks stand before the number than in an answer


def _read(line: str) -> Optional[_Line]:
    """*line* taken apart when it begins with a number as an answer writes it, behind any blanks, else None."""
    m = _FORM.fullmatch(line)
    if m is None or m[2] != str(int(m[2])):
        return None
    head = f"{m[2]}\t" if m[3] == "\t" else f"{m[2]:>4}: "
    return _Line(head, int(m[2]), m[4], line.startswith(head))


def may_carry(text: str) -> bool:
    """Whether a line of *text* begins like a line with a number, also where a tab or a line break is written as ``\\t`` or ``\\n``."""
    return any(_read(line) for line in text.replace("\\t", "\t").replace("\\n", "\n").split("\n"))


def shown_lines(messages: Iterable[str]) -> Shown:
    """The lines with a number in the files read and in the answers of :data:`NUMBERING` tools in *messages*."""
    found: Shown = {}

    def keep(line: str) -> None:
        if (one := _read(line)) and one.exact:
            texts = found.setdefault(one.head, {})
            texts.pop(one.text, None)
            texts[one.text] = None

    for message in messages:
        for text in message.split(_READ)[1:]:
            for line in text.partition("\n</content>")[0].split("\n"):
                keep(line)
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
    also when it was changed. False when *text* begins with a number of its own and the line has only the one."""
    text, bare = text.strip(), read.text.strip()
    if not text or not bare or _COUNTED.match(text) and not _COUNTED.match(bare):
        return False
    if bare == text:
        return True
    likeness = SequenceMatcher(None, "", text[:_COMPARED].casefold(), autojunk=False)
    likeness.set_seq1(bare[:_COMPARED].casefold())
    return likeness.real_quick_ratio() >= _LIKE and likeness.quick_ratio() >= _LIKE and likeness.ratio() >= _LIKE


def taken_off(text: str) -> Optional[str]:
    """*text* without the numbers when each of its lines, two at least, begins with one and they count up by one, else None."""
    lines = text.split("\n")
    end = lines.pop() if lines[-1] == "" else None
    read = [one for line in lines if (one := _read(line)) and one.exact]
    if len(read) < max(2, len(lines)) or any(one.number != read[0].number + n for n, one in enumerate(read)):
        return None
    return "\n".join([one.text for one in read] + ([] if end is None else [end]))


def without_numbers(message: str, say: bool = True) -> str:
    """*message* with the reads in it as the files have them: each line without the number read_file put before it, and with
    *say* a sentence that says so. The numbers in the text of a file stay."""
    end = "\n</content>"
    *reads, rest = message.split(end + NUMBERED)
    for at, part in enumerate(reads):
        before, frame, body = part.rpartition(_READ)
        lines, cut = body.split("\n"), _AFTER_A_CUT.findall(body)
        first = _read(lines[0]) if frame else None
        if first is None:
            reads[at] += end + NUMBERED
            continue
        due, behind, elided = first.number, int(cut[-1]) + 1 if cut else 0, False
        last = before.rpartition(">")[2].partition(" of ")[0].rpartition("-")[2]          # of "14" or "40-42 of 100"
        for n, line in enumerate(lines):
            one = _read(line)
            elided = elided or not one and _ELIDED in line
            goes_on = elided and one and one.number > due and (
                f"{one.number}" == last or "".join(lines[n + 1:n + 2]).startswith(f"{one.number + 1}\t"))
            if one and line.startswith(f"{one.number}\t") and (one.number in (due, behind) or goes_on):
                lines[n], due = one.text, one.number + 1
        reads[at] = before + frame + "\n".join(lines) + end + _WITHOUT
    bare = "".join(reads) + rest
    return bare if say else bare.replace(end + _WITHOUT, end)


def left_in(before: str, after: str, shown: Callable[[], Shown]) -> str:
    """The first line with a number of an answer that a change from *before* to *after* puts into
    a file, "" for none. *shown* gives :func:`shown_lines`, asked only when a new line has such a form.

    Judged are the new lines with that form and a text behind it. At least half of them have to come from a line that
    was shown with the number, or that has it in *before* (:func:`_stems_from`). Where no more blanks stand before the number than in
    an answer, it is enough that the number was shown with a line that is gone, or is that of the line it takes the place of."""
    old, new = before.split("\n"), after.split("\n")
    had, stays = set(old), set(new)
    fresh = [(at, line, read) for at, line in enumerate(new, 1) if line not in had and (read := _read(line)) and read.text.strip()]
    if not fresh:
        return ""
    seen, gone, known = shown(), {line for line in had if line.strip() and line not in stays}, 0
    for at, line, read in fresh:
        texts, there = seen.get(read.head, {}), old[read.number - 1] if 0 < read.number <= len(old) else ""
        lately = list(texts)[-_MOST:]
        known += (_stems_from(line, read, there)
                  or read.exact and (read.text in texts or any(text in gone and not _COUNTED.match(text.lstrip()) for text in lately)
                                     or at == read.number and there in gone and not _COUNTED.match(there.lstrip()))
                  or any(_stems_from(line, read, text) for text in lately))
        if known * 2 >= len(fresh):
            return fresh[0][1]
    return ""


def in_wanted(wanted: str, text: str, shown: Callable[[], Shown]) -> str:
    """The first line with a number of an answer in *wanted*, the lines a change expects in the file text *text*
    and that do not stand there; "" when more than half of its lines that are not blank carry none."""
    lines = [line for line in wanted.split("\n") if line.strip()]
    read = [(line, one) for line in lines if (one := _read(line))]
    if len(read) * 2 <= len(lines):
        return ""
    old, seen = text.split("\n"), shown()
    known = sum(one.text in seen.get(one.head, {}) or 0 < one.number <= len(old) and old[one.number - 1] == one.text for line, one in read)
    return read[0][0] if known * 2 > len(read) else ""
