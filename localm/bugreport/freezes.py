# SPDX-License-Identifier: AGPL-3.0-or-later
"""The server freezes recorded in a run's hang files, for a bug report.

A run can have several hang files and one freeze several blocks in them: the
freeze helper's snapshot, the stall watch's record, the hang watchdog's and the
hang alarm's stacks. ``parse_freezes`` puts the blocks that belong together into
one ``Freeze``; ``render_freezes`` shows the newest one whole and the others in
one line each.
"""

from __future__ import annotations

import re
import time
from typing import Optional

_HEADER = re.compile(
    r"^===== LOCALM (HANG WATCHDOG|STALL WATCH|FREEZE SNAPSHOT|HANG ALARM)\b(.*?)=====\s*$",
    re.MULTILINE)
_STAMP = re.compile(r"\d{4}-\d\d-\d\d \d\d:\d\d:\d\d")
_FREEZE_ID = re.compile(r"\bfreeze (\d+-\d+(?:-\d+)?)")
_LENGTH = re.compile(r"(?:stalled |stall of |No sign of life for )(\d+(?:\.\d+)?) ?s")
_ENDED = re.compile(r"the server process ended (\d+) s after this snapshot")
_THREAD = re.compile(r'^(Thread 0x[0-9a-fA-F]+ .*?)(?: \(most recent call first\))?:$')
_FRAME = re.compile(r'^ {1,8}(?:File ")?(.+?)(?:", line |:)(\d+),? in (\S+)$')

#: First line of the evidence block localm before 0.3.7 wrote after its stacks.
_OLD_EVIDENCE = "[read when the stall ended"

#: What opens the readings of the PC in a stall record, and the stacks after them.
_EVIDENCE = "\n-- What the server was doing --"
_STACKS = "\n-- Thread stacks --"

#: Seconds a native dump of localm before 0.3.7 was read after the freeze began,
#: when its own "Timeout" line does not say it.
_OLD_TIMEOUT = re.compile(r"^Timeout \((\d+):(\d+):(\d+)")

#: Seconds two blocks of one freeze may be apart.
_SLACK_S = 3.0

#: The order blocks of one freeze are shown in.
_ORDER = ("STALL WATCH", "FREEZE SNAPSHOT", "HANG WATCHDOG", "HANG ALARM", "")

#: Earlier freezes listed by a line of their own.
_EARLIER = 8


class _Block:
    """One headed part of a hang file: *kind*, *header* and *body*, and when the
    freeze it describes began and was last seen (epoch seconds, 0 when the
    header does not say)."""

    def __init__(self, kind: str, header: str, body: str) -> None:
        self.kind, self.header, self.body = kind, header, body.strip("\n")
        found = _FREEZE_ID.search(header)
        self.id = found.group(1) if found else ""
        self.ended_after: Optional[int] = None
        ended = _ENDED.search(header)
        if ended:
            self.ended_after = int(ended.group(1))
        stamp = _STAMP.search(header)
        at = 0.0
        if stamp:
            try:
                at = time.mktime(time.strptime(stamp.group(0), "%Y-%m-%d %H:%M:%S"))
            except (ValueError, OverflowError):
                at = 0.0
        length = _LENGTH.search(header) or _LENGTH.search(self.body[:400])
        self.seconds = float(length.group(1)) if length else 0.0
        old = _OLD_TIMEOUT.match(self.body)
        if old and not self.seconds:
            hours, minutes, seconds = (int(n) for n in old.groups())
            self.seconds = float(hours * 3600 + minutes * 60 + seconds)
        begins = kind == "STALL WATCH" and "stall of" in header
        self.began = at if begins else at - self.seconds
        self.seen = at + self.seconds if begins else at

    @property
    def text(self) -> str:
        return f"{self.header}\n{self.body}" if self.header else self.body

    def headline(self) -> str:
        """The first line that says where the server stood."""
        for line in self.body.splitlines():
            line = line.strip()
            if line and not line.startswith(("Timeout", "[", "Thread 0x", "No sign of life")):
                return line
        return ""


class Freeze:
    """The blocks of one freeze. *began* and *seen* are its first and last known
    moment (epoch seconds, 0 when no block says it), *seconds* its known length and
    *open_end* whether the server process ended without running again."""

    def __init__(self, block: _Block) -> None:
        self.blocks = [block]

    @property
    def ids(self) -> set:
        return {b.id for b in self.blocks if b.id}

    @property
    def began(self) -> float:
        return min((b.began for b in self.blocks if b.seen > 0), default=0.0)

    @property
    def seen(self) -> float:
        return max(b.seen for b in self.blocks)

    @property
    def open_end(self) -> bool:
        return any(b.ended_after is not None for b in self.blocks)

    @property
    def seconds(self) -> float:
        known = max(b.seconds for b in self.blocks)
        after = [b.ended_after for b in self.blocks if b.ended_after is not None]
        return known + (after[0] if after else 0)

    def takes(self, block: _Block) -> bool:
        """Whether *block* describes this freeze."""
        if block.id and self.ids:
            return block.id in self.ids
        if block.body.startswith(_OLD_EVIDENCE):
            return True
        return self._near(block.began, block.seen)

    def _near(self, began: float, seen: float) -> bool:
        return began <= self.seen + _SLACK_S and seen >= self.began - _SLACK_S

    def joins(self, other: Freeze) -> bool:
        """Whether *other* is this freeze too, now that both have all their blocks."""
        return not (self.ids and other.ids) and self._near(other.began, other.seen)

    def headline(self) -> str:
        ordered = sorted(self.blocks, key=lambda b: _ORDER.index(b.kind))
        return next((h for h in (b.headline() for b in ordered) if h), "")


def parse_freezes(texts: list) -> list:
    """The ``Freeze`` objects in the hang files' *texts*, oldest first. A text
    without a known header is one freeze of its own."""
    blocks: list = []
    for text in texts:
        marks = list(_HEADER.finditer(text))
        lead = text[:marks[0].start()] if marks else text
        if lead.strip():
            blocks.append(_Block("", "", lead))
        ends = [m.start() for m in marks[1:]] + [len(text)]
        for mark, end in zip(marks, ends, strict=False):
            blocks.append(_Block(mark.group(1), mark.group(0).strip(), text[mark.end():end]))
    freezes: list = []
    for block in blocks:
        old_evidence = block.body.startswith(_OLD_EVIDENCE)
        for freeze in reversed(freezes):
            if freeze.takes(block):
                freeze.blocks.append(block)
                break
            if old_evidence:
                break
        else:
            freezes.append(Freeze(block))
    merged: list = []
    for freeze in sorted(freezes, key=lambda f: f.began):
        if merged and merged[-1].joins(freeze):
            merged[-1].blocks += freeze.blocks
        else:
            merged.append(freeze)
    return sorted(merged, key=lambda f: f.seen)


def _idle_place(frame_line: str) -> str:
    """Where the thread whose innermost frame is *frame_line* waits, "" when it does
    not only wait."""
    from localm.pathscrub import short_code_path
    from localm.thread_places import waits
    m = _FRAME.match(frame_line)
    if not m or not waits((m.group(1), int(m.group(2)), m.group(3))):
        return ""
    return f"{short_code_path(m.group(1))}:{m.group(2)} in {m.group(3)}"


def fold_idle_threads(text: str) -> str:
    """*text* with the stack of every thread that only waits as one line,
    ``Thread ...: idle in <place>``. The event loop thread and the thread that held
    the GIL keep their stacks."""
    out: list = []
    lines = text.splitlines()
    i = 0
    while i < len(lines):
        head = _THREAD.match(lines[i])
        end = i + 1
        while head and end < len(lines) and lines[end].startswith("  "):
            end += 1
        idle = (_idle_place(lines[i + 1]) if head and end > i + 1
                and not lines[i].rpartition('"')[2].count("[") else "")
        if head and idle:
            out.append(f"{head.group(1)}: idle in {idle}")
            i = end + 1 if end < len(lines) and not lines[end].strip() else end
            continue
        out += lines[i:end]
        i = end
    return "\n".join(out)


def _clip(text: str, limit: int) -> str:
    """*text* cut in its middle to *limit* characters, with a line saying so."""
    if len(text) <= limit:
        return text
    head = limit * 2 // 3
    return (text[:head] + "\n... (trace truncated - full stacks in the hang_*.log file) ...\n"
            + text[-(limit - head):])


def _split_evidence(block: _Block) -> tuple:
    """(what the block says about the freeze, its readings of the PC and the log)."""
    if block.body.startswith(_OLD_EVIDENCE):
        return "", block.text
    at = block.text.find(_EVIDENCE) if block.kind == "STALL WATCH" else -1
    end = block.text.find(_STACKS, at) if at >= 0 else -1
    if at < 0:
        return block.text, ""
    if end < 0:
        return block.text[:at], block.text[at + 1:]
    return block.text[:at] + block.text[end:], block.text[at + 1:end]


def render_freezes(freezes: list, max_chars: int, scrub=lambda text: text) -> str:
    """The newest freeze in full, its stacks once, with short paths and idle
    threads in one line each: what it was, the stacks, then the readings of the PC,
    each part cut to its share of about *max_chars*; then one line per earlier
    freeze. *scrub* redacts each part before it is cut."""
    from localm.pathscrub import compact_stack_text
    if not freezes:
        return ""
    newest = freezes[-1]
    blocks = sorted(newest.blocks, key=lambda b: _ORDER.index(b.kind))
    snapshot = any(b.kind == "FREEZE SNAPSHOT" and b.ended_after is None for b in blocks)
    parts, readings = [], []
    for block in blocks:
        if snapshot and block.kind in ("HANG WATCHDOG", "HANG ALARM"):
            parts.append(f"{block.header}\n{block.headline()}\n(stacks read during the freeze: "
                         f"see the freeze snapshot)")
            continue
        told, read = _split_evidence(block)
        parts.append(fold_idle_threads(told))
        readings.append(read)

    def whole(texts: list) -> str:
        return scrub(compact_stack_text("\n\n".join(t for t in texts if t.strip())))

    evidence = whole(readings)
    text = _clip(whole(parts), max_chars - min(len(evidence), max_chars // 3))
    if evidence:
        text += "\n\n" + _clip(evidence, max(max_chars // 3, max_chars - len(text)))
    earlier = freezes[:-1]
    if earlier:
        rows = []
        for freeze in reversed(earlier[-_EARLIER:]):
            when = (time.strftime("%H:%M:%S", time.localtime(freeze.began))
                    if freeze.began > 0 else "?")
            rows.append(f"  {when}, {freeze.seconds:.0f} s: {scrub(freeze.headline())[:200]}")
        more = len(earlier) - len(rows)
        text += (f"\n\nEarlier freezes of this run ({len(earlier)}):\n" + "\n".join(rows)
                 + (f"\n  ... and {more} more" if more else ""))
    return text
