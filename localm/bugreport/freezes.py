# SPDX-License-Identifier: AGPL-3.0-or-later
"""The server freezes recorded in a run's hang files, for a bug report.

A run can have several hang files and one freeze several blocks in them: the
freeze helper's snapshot, the stall watch's record, the hang watchdog's and the
hang alarm's stacks. ``parse_freezes`` puts the blocks that belong together into
one ``Freeze``; ``render_freezes`` shows the newest one, a thread list that repeats
the one before it as one line, and the other freezes in one line each.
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
_LENGTH = re.compile(r"(?:stalled |stall of |frozen for |No sign of life for )(\d+(?:\.\d+)?) ?s")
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

#: What opens the asyncio tasks after the thread list of a hang alarm.
_TASKS = "\n----- asyncio tasks"

#: What a thread list says in which threads with the same stack share one entry.
_GROUPED = " threads with the same stack ("

#: Seconds two blocks of one freeze may be apart, and those a time in a header is
#: cut by when the freeze is known to be over.
_SLACK_S = 3.0
_STAMP_S = 1.0

#: The order blocks of one freeze are shown in; those of one rank by their time.
_ORDER = {"STALL WATCH": 0, "FREEZE SNAPSHOT": 1, "HANG WATCHDOG": 2, "HANG ALARM": 2, "": 3}

#: Earlier freezes listed by a line of their own.
_EARLIER = 8


class _Block:
    """One headed part of a hang file: *kind*, *header* and *body*, and when the
    freeze it describes began and was last seen (epoch seconds, 0 when the
    header does not say). *over* is the freeze's end, 0 when the block does not know
    it, *sized* whether it says how long the freeze had lasted, and *threads* its
    list of all threads (``_threads``), {} when it holds none."""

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
        self.over = self.seen if begins else 0.0
        self.sized = self.seconds > 0
        self.threads = (_threads(self.body) if kind and kind != "STALL WATCH"
                        and self.ended_after is None else {})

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


class _Thread:
    """One thread of a list: its *head* line, its stack as *lines* and as *frames*
    [(path, line, function), ...], innermost first."""

    def __init__(self, head: str, lines: list) -> None:
        self.head, self.lines = head, lines
        self.frames = [m.groups() for m in map(_FRAME.match, lines) if m]

    @property
    def tags(self) -> str:
        return self.head.rpartition('"')[2]

    @property
    def loop(self) -> bool:
        return "[event loop thread]" in self.tags

    @property
    def waits(self) -> bool:
        """Whether it only waits: not the event loop thread, nor one that held the GIL."""
        return bool(self.lines) and "[" not in self.tags and bool(_idle_place(self.lines[0]))

    def stands_as(self, other: _Thread) -> bool:
        """Whether both stacks are the same, as far as both were read."""
        depth = min(len(self.frames), len(other.frames))
        return (self.frames[:depth] == other.frames[:depth]
                and (depth > 0 or self.lines == other.lines))


def _threads(text: str) -> dict:
    """{ident: ``_Thread``} of the thread list in *text*, {} for one that groups
    threads."""
    text = text.partition(_TASKS)[0]
    if _GROUPED in text:
        return {}
    out: dict = {}
    lines = text.splitlines()
    for i, line in enumerate(lines):
        if not _THREAD.match(line):
            continue
        end = i + 1
        while end < len(lines) and lines[end].startswith("  "):
            end += 1
        out[line.split()[1]] = _Thread(line, lines[i + 1:end])
    return out


def _in_order(blocks: list) -> list:
    """*blocks* of one freeze in the order they are shown in."""
    return sorted(blocks, key=lambda b: (_ORDER[b.kind], b.seen if _ORDER[b.kind] == 2 else 0))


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

    @property
    def over(self) -> float:
        """When it is known to have ended, else 0."""
        return max(b.over for b in self.blocks)

    @property
    def sized(self) -> bool:
        return all(b.sized for b in self.blocks if b.seen > 0)

    def takes(self, block: _Block) -> bool:
        """Whether *block* describes this freeze."""
        if block.id and self.ids:
            return block.id in self.ids
        if block.body.startswith(_OLD_EVIDENCE):
            return True
        return self._near(block)

    def _near(self, other) -> bool:
        """Whether *other*, a block or a freeze, can be this one by its times. One
        that says when it began is another one when that was after the end of this."""
        first, second = (self, other) if self.began <= other.began else (other, self)
        if first.over and second.sized:
            return second.began < first.over + _STAMP_S
        return second.began <= first.seen + _SLACK_S

    def joins(self, other: Freeze) -> bool:
        """Whether *other* is this freeze too, now that both have all their blocks."""
        return not (self.ids and other.ids) and self._near(other)

    def headline(self) -> str:
        return next((h for h in (b.headline() for b in _in_order(self.blocks)) if h), "")

    def places(self) -> list:
        """``headline`` and that of every later thread list in which the event loop
        thread stood at another place than in the one before."""
        out, last = [self.headline()], None
        for block in _in_order(self.blocks):
            loop = next((t for t in block.threads.values() if t.loop), None)
            if loop is None:
                continue
            if last is not None and not loop.stands_as(last):
                out.append(block.headline())
            last = loop
        return out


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
    from localm.thread_places import waits
    m = _FRAME.match(frame_line)
    if not m or not waits((m.group(1), int(m.group(2)), m.group(3))):
        return ""
    return _place(frame_line)


def _place(frame_line: str) -> str:
    """*frame_line* as ``<short path>:<line> in <function>``."""
    from localm.pathscrub import short_code_path
    m = _FRAME.match(frame_line)
    return (f"{short_code_path(m.group(1))}:{m.group(2)} in {m.group(3)}" if m
            else frame_line.strip())


def _head(line: str) -> str:
    """The head line of a thread without what follows its name and tags."""
    m = _THREAD.match(line)
    return m.group(1) if m else line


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


def _thread_changes(block: _Block, before: _Block) -> str:
    """What the thread list of *block* adds to that of *before*, the list above it: one
    line when every thread both have stands at the same place and no thread came or
    went but some that only wait; else also the stacks of the threads that stand
    elsewhere or are new, the event loop thread first, and those that are gone."""
    now, then = block.threads, before.threads
    after = round(block.seen - before.seen)
    when = ("at another time than the list above" if not (block.seen and before.seen) else
            f"{abs(after)} s {'after' if after > 0 else 'before'} the list above" if after else
            "in the same second as the list above")
    moved = [t for i, t in now.items() if i in then and not t.stands_as(then[i])]
    new = [t for i, t in now.items() if i not in then]
    gone = [t for i, t in then.items() if i not in now]
    shown = sorted(moved + [t for t in new if not t.waits], key=lambda t: not t.loop)
    lost = [t for t in gone if not t.waits]
    same = sum(1 for i in now if i in then) - len(moved)
    quiet = [f"{n} waiting thread{'s' if n > 1 else ''} {word}" for n, word in (
        (sum(t.waits for t in new), "came"), (sum(t.waits for t in gone), "went")) if n]
    text = (f"(read {when}: {'all ' if not moved else ''}{same} threads in both lists "
            f"still stood at the same place{'; ' if quiet else ''}{', '.join(quiet)}")
    if not shown and not lost:
        return text + ")"
    out = [text + "; the others:)"]
    for thread in shown:
        out += [thread.head, *thread.lines, ""]
    for thread in lost:
        place = f", it was in {_place(thread.lines[0])}" if thread.lines else ""
        out.append(f"{_head(thread.head)}: no longer there{place}")
    return fold_idle_threads("\n".join(out).rstrip("\n"))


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
    """The newest freeze with short paths and idle threads in one line each: what it
    was and the first thread list, what each later list adds to the one before it
    (``_thread_changes``), the readings of the PC and the asyncio tasks, each part cut
    to its share of about *max_chars*; then one line per earlier freeze. *scrub*
    redacts each part before it is cut."""
    from localm.pathscrub import compact_stack_text
    if not freezes:
        return ""
    lead: list = []
    later: list = []
    readings: list = []
    tasks: list = []
    before: Optional[_Block] = None
    for block in _in_order(freezes[-1].blocks):
        told, read = _split_evidence(block)
        readings.append(read)
        if block.threads:
            told, mark, rest = told.partition(_TASKS)
            tasks.append((mark + rest).strip("\n"))
        if block.threads and before is not None:
            later.append(f"{block.header}\n{block.headline()}\n{_thread_changes(block, before)}")
        else:
            lead.append(fold_idle_threads(told))
        if block.threads:
            before = block

    def whole(texts: list) -> str:
        return scrub(compact_stack_text("\n\n".join(t for t in texts if t.strip())))

    more = [t for t in map(whole, (later, readings, tasks)) if t]
    share = max_chars // (3 if len(more) < 2 else 4)
    limit = max_chars - sum(min(len(t), share) for t in more)
    text = _clip(whole(lead), limit)
    spare = max(0, limit - len(text))
    for part in more:
        cut = _clip(part, share + spare)
        spare -= max(0, min(len(cut), share + spare) - share)
        text += "\n\n" + cut
    earlier = freezes[:-1]
    if earlier:
        rows = []
        for freeze in reversed(earlier[-_EARLIER:]):
            when = (time.strftime("%H:%M:%S", time.localtime(freeze.began))
                    if freeze.began > 0 else "?")
            places = "; later: ".join(scrub(p)[:200] for p in freeze.places())
            rows.append(f"  {when}, {freeze.seconds:.0f} s: {places}")
        more = len(earlier) - len(rows)
        text += (f"\n\nEarlier freezes of this run ({len(earlier)}):\n" + "\n".join(rows)
                 + (f"\n  ... and {more} more" if more else ""))
    return text
