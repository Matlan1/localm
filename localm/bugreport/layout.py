# SPDX-License-Identifier: AGPL-3.0-or-later
"""A report as sections under fixed headings: composed into one markdown file, split
again by those headings, repaired when a hand edit damaged one, and cut into the
issue's text and the files that go along."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import Sequence

#: Where a section goes on sending.
ISSUE, FREEZE, LOG = "issue", "freeze", "log"
#: What an emptied section says.
REMOVED_BY_REPORTER = "(removed by the reporter)"
#: The issue's limit, counted as the server counts (UTF-16 units), and one file's.
ISSUE_CHARS = 60_000
FILE_BYTES = 4_194_304
CONTINUED_NOTE = "\n(continued in report-continued.txt)\n"

#: The start of the title line; the words after it are the reporter's.
TITLE = "# localm bug report:"
_FENCE = "```"
# The line the server expects right under a heading.
_LEADS = {"## App state": "- Model: ", "## Environment": "- localm: "}
_FILE_NAMES = {FREEZE: "freeze-lists", LOG: "log"}
_SAME, _LIKE = 0.85, 0.65


@dataclass
class Section:
    """A heading line, the text under it, where it goes and whether the file
    shows the text between code fences."""

    heading: str
    text: str
    place: str = ISSUE
    fenced: bool = False

    def __post_init__(self) -> None:
        self.heading, self.text = clean(self.heading), clean(self.text)


def clean(text: str) -> str:
    """*text* without NUL characters and with broken Unicode replaced."""
    return text.replace("\x00", "").encode("utf-8", "replace").decode("utf-8")


def _body(section: Section, headings: set) -> str:
    """The text of *section* as written: heading lines quoted with ``> ``, the
    server's lead line kept, and an emptied section saying so."""
    # A fenced text keeps its leading and trailing blank lines.
    lines = (section.text if section.fenced else section.text.strip("\n")).split("\n")
    lines = [f"> {ln.strip()}" if ln.strip() in headings else ln for ln in lines]
    text = "\n".join(lines)
    lead = _LEADS.get(section.heading)
    if not text.strip():
        if section.heading.startswith("# "):
            return ""
        return (lead or "") + REMOVED_BY_REPORTER
    if lead and not text.startswith(lead):
        if text.startswith("(could not collect"):
            return f"{lead}{text}"
        return f"{lead}{REMOVED_BY_REPORTER}\n{text}"
    return text


def _render(section: Section, body: str) -> str:
    if section.fenced:
        body = f"{_FENCE}\n{body}\n{_FENCE}"
    return f"{section.heading}\n{body}\n" if body else f"{section.heading}\n"


def compose(sections: Sequence[Section]) -> str:
    """The report file of *sections*."""
    headings = {s.heading for s in sections}
    return "\n".join(_render(s, _body(s, headings)) for s in sections)


def _digest(line: str) -> str:
    return hashlib.sha256(line.strip().encode("utf-8", "replace")).hexdigest()[:16]


def record(sections: Sequence[Section], text: str) -> dict:
    """What is kept beside a report localm built: its headings and places, and
    digests of lines it wrote."""
    written = [ln for ln in text.split("\n")
               if len(ln.strip()) > 12 and ln.startswith("- ")][:100]
    return {"sections": [[s.heading, s.place, s.fenced] for s in sections],
            "lines": [_digest(ln) for ln in written]}


def title_words(line: str) -> str:
    """The words of a title line, without its fixed start."""
    mark = line.lower().find("bug report:")
    return (line[mark + len("bug report:"):] if mark >= 0 else line.lstrip("# ")).strip()


def _positions(lines: list, record_: dict) -> list:
    """The line number of each recorded heading, in order, or None. The title
    is found by its fixed start, whatever words follow."""
    found, start = [], 0
    for heading, _place, _fenced in record_["sections"]:
        title = heading.startswith(TITLE)
        at = next((i for i in range(start, len(lines))
                   if (lines[i].startswith(TITLE) if title else lines[i].rstrip() == heading)), None)
        found.append(at)
        if at is not None:
            start = at + 1
    return found


def split(text: str, record_: dict) -> list:
    """The sections of *text* by the headings of *record_*; lines before the first
    heading go with the first section."""
    lines = text.replace("\r\n", "\n").split("\n")
    found = [(at, row) for at, row in zip(_positions(lines, record_), record_["sections"], strict=True)
             if at is not None]
    sections = []
    for index, (at, (heading, place, fenced)) in enumerate(found):
        end = found[index + 1][0] if index + 1 < len(found) else len(lines)
        body = (lines[:at] if index == 0 else []) + lines[at + 1:end]
        if heading.startswith(TITLE):
            heading = lines[at].rstrip()
        while body and not body[-1].strip():
            body.pop()
        if fenced:
            if body and body[0].strip() == _FENCE:
                body.pop(0)
            if body and body[-1].strip() == _FENCE:
                body.pop()
        sections.append(Section(heading, "\n".join(body), place, fenced))
    return sections


def letters(line: str) -> str:
    """The letters of *line*, lower case."""
    return "".join(c for c in line.lower() if c.isalpha())


def repair(text: str, record_: dict) -> str:
    """*text*, a report edited by hand, with every recorded heading present: a
    damaged one repaired in place and a missing one added. A text holding no line
    localm wrote comes back as it is."""
    lines = text.replace("\r\n", "\n").split("\n")
    rows = record_["sections"]
    found = _positions(lines, record_)
    written = set(record_.get("lines", ()))
    if all(at is None for at in found) and not any(_digest(ln) in written for ln in lines):
        return text
    if rows and rows[0][0].startswith(TITLE) and found[0] is None:
        high = min((at for at in found[1:] if at is not None), default=len(lines))
        at = next((i for i in range(high) if lines[i].startswith("# ")
                   or letters(lines[i]).startswith("localmbugreport")), None)
        if at is None:
            lines.insert(0, f"{TITLE} {REMOVED_BY_REPORTER}")
        else:
            lines[at] = f"{TITLE} {title_words(lines[at]) or REMOVED_BY_REPORTER}"
        found = _positions(lines, record_)
    for index, (heading, _place, fenced) in enumerate(rows):
        if found[index] is not None:
            continue
        low = max((at for at in found[:index] if at is not None), default=-1) + 1
        high = min((at for at in found[index + 1:] if at is not None), default=len(lines))
        wanted, lead = letters(heading), _LEADS.get(heading)
        best, score = None, 0.0
        for i in range(low, high):
            if lines[i].startswith(("> ", "- ")):
                continue
            ratio = SequenceMatcher(None, letters(lines[i]), wanted).ratio()
            placed = not lead or (i + 1 < len(lines) and lines[i + 1].startswith(lead))
            if (ratio >= _SAME or (ratio >= _LIKE and placed and lines[i].startswith("#"))) \
                    and ratio > score:
                best, score = i, ratio
        if best is not None:
            add = [heading] if score >= _SAME else [heading, lines[best]]
            cut = 1
        else:
            best = next((i for i in range(low, high) if lead and lines[i].startswith(lead)), None)
            if best is not None:
                add, cut = [heading], 0
            else:
                best, cut = high, 0
                add = [heading, f"{_FENCE}\n{REMOVED_BY_REPORTER}\n{_FENCE}" if fenced
                       else (lead or "") + REMOVED_BY_REPORTER, ""]
        lines[best:best + cut] = add
        found = _positions(lines, record_)
    return "\n".join(lines)


def utf16_len(text: str) -> int:
    """The length the server counts."""
    return len(text) + sum(1 for c in text if ord(c) > 0xFFFF)


def _pieces(text: str, limit: int, size) -> list:
    """*text* in pieces of at most *limit* by *size*, cut at line ends where a line
    fits, joining back to *text*."""
    pieces, current, used = [], [], 0
    for line in text.splitlines(keepends=True):
        start = 0
        # A character counts at least one, so a longer slice never fits.
        while len(line) - start > limit or size(line[start:]) > limit:
            low, high = 1, min(len(line) - start, limit)
            while low < high:
                middle = (low + high + 1) // 2
                if size(line[start:start + middle]) <= limit:
                    low = middle
                else:
                    high = middle - 1
            if current:
                pieces.append("".join(current))
                current, used = [], 0
            pieces.append(line[start:start + low])
            start += low
        line = line[start:]
        if current and used + size(line) > limit:
            pieces.append("".join(current))
            current, used = [], 0
        current.append(line)
        used += size(line)
    if current:
        pieces.append("".join(current))
    return pieces


def _utf8_len(text: str) -> int:
    return len(text.encode("utf-8", "replace"))


def _named(stem: str, text: str) -> list:
    pieces = _pieces(text, FILE_BYTES, _utf8_len)
    return [(f"{stem}.txt" if len(pieces) == 1 else f"{stem}-{n}.txt",
             piece.encode("utf-8", "replace")) for n, piece in enumerate(pieces, 1)]


def upload_parts(sections: Sequence[Section]) -> tuple:
    """``(issue_body, [(file name, bytes)])`` of *sections*: what does not fit
    the issue continues in ``report-continued.txt``."""
    headings = {s.heading for s in sections}
    issue = [s for s in sections if s.place == ISSUE]
    bodies = [_body(s, headings) for s in issue]
    body = "\n".join(_render(s, b) for s, b in zip(issue, bodies, strict=True))
    files: list = []
    if utf16_len(body) > ISSUE_CHARS:
        # Every heading and lead line stays in the issue; only section texts move on.
        spare = ISSUE_CHARS - utf16_len("\n".join(
            _render(s, (_LEADS.get(s.heading, "") + CONTINUED_NOTE + _FENCE + "\n")) for s in issue))
        # The shortest texts take what they need first; the long ones share the rest.
        share = {}
        for done, i in enumerate(sorted(range(len(bodies)), key=lambda i: utf16_len(bodies[i]))):
            share[i] = min(utf16_len(bodies[i]), max(spare, 0) // (len(bodies) - done))
            spare -= share[i]
        kept, rest = [], []
        for i, (section, text) in enumerate(zip(issue, bodies, strict=True)):
            head, tail = text, ""
            if utf16_len(text) > share[i]:
                head = _pieces(text, share[i], utf16_len)[0] if share[i] > 1 else ""
                tail = text[len(head):]
                if not head.startswith(_LEADS.get(section.heading, "")):
                    head, tail = _LEADS.get(section.heading, ""), text
            if tail and not section.fenced and head.split("\n").count(_FENCE) % 2:
                head, tail = f"{head.rstrip(chr(10))}\n{_FENCE}", f"{_FENCE}\n{tail}"
            if tail:
                rest.append(_render(section, tail))
                head += CONTINUED_NOTE
            kept.append(_render(section, head))
        body = "\n".join(kept)
        files += _named("report-continued", "\n".join(rest))
    for place, stem in _FILE_NAMES.items():
        text = "\n".join(s.text for s in sections if s.place == place and s.text.strip()
                         and s.text.strip() != REMOVED_BY_REPORTER)
        if text:
            files += _named(stem, text)
    return body, files
