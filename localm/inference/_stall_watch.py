# SPDX-License-Identifier: AGPL-3.0-or-later
"""Detect a server-wide stall and keep a small in-memory record of where it was.

Three kinds of stall are recorded:

* GIL: one thread holds the interpreter lock inside a long C call (a large
  ``json.dumps``, a native library called without releasing it) and no other
  Python thread runs.
* LOOP: the event loop thread runs one long piece of code while other threads
  keep running.
* SYSTEM: the whole process was not scheduled (the PC stalled, for example while
  Windows paged other programs out to load a model, or the process was
  suspended), or the GIL's own record showed that no thread held it.

``_classify`` tells the cases apart.

A keeper thread gives a sign of life every *poll* seconds to a small helper
process (``_stall_link``, ``_stall_helper``). It needs the GIL for that, so the
signs stop when a GIL stall begins. After *threshold* seconds without one the
helper reads every thread's stack, and which thread holds the GIL, from outside
the server; the keeper takes the result when it runs again. A LOOP stall is read
by the keeper from the heartbeat gap, with the stacks from
``sys._current_frames()``. No code in this process walks another thread's frames
without the GIL.

Where no helper can work, a GIL stall is recorded when it ends, with the stacks
of that moment. ``source`` in a record says which of the two it is:
``helper``, or ``after`` with the reason in ``source_note``.

Each record holds the stall's length, its kind and code locations only
(module-relative file paths, line numbers, function names and, for localm's own
files, the source line), never a variable, an argument's value or an absolute
path. Every thread's stack is kept with its name, ident and daemon flag, the
event loop thread first (``records(with_threads=True)``). This process writes
nothing to disk unless the caller passes a *trace_sink*, and the helper nothing
unless it passes a *snapshot_file*.
"""

from __future__ import annotations

import collections
import itertools
import os
import re
import sys
import threading
import time
from typing import Callable, Optional

from localm.debuglog import logger
from localm.inference import _stall_evidence as _ev
from localm.inference._stall_helper import THREAD_FRAMES as _THREAD_FRAMES
from localm.inference._stall_helper import frame_line, thread_header, thread_label
from localm.inference._stall_link import HelperLink
from localm.pathscrub import short_code_path as short_path
from localm.thread_places import event_loop_idles, keeps_gil, load_lines, source_line, waits

#: Seconds the keeper waits for the helper's account of a stall that is over.
_END_WAIT_S = 2.0

#: Records kept.
_KEEP = 8

#: Frames kept per record, innermost first.
_FRAMES_KEPT = 12

_THREAD_RE = re.compile(r"^(?:Current thread|Thread) (0x[0-9a-fA-F]+)")

#: Seconds between two wake-ups of the ticker, the gaps it keeps, and how long the
#: keeper waits for its next wake-up.
_TICK_S = 0.25
_GAPS_KEPT = 64
_SETTLE_S = 1.0

#: localm's threads that watch the server; a freeze wakes them up.
_WATCHING_THREADS = frozenset({
    "localm-hang-watchdog", "localm-hang-alarm", "localm-stall-watch", "localm-stall-gpu",
    "localm-stall-ticker", "localm-source-lines"})

#: Seconds of its own readings after which the keeper names the slow one.
_SLOW_ROUND_S = 1.0

#: Seconds the keeper waits for source files a busy disk does not give.
_SOURCE_WAIT_S = 1.0

#: Characters of a source line quoted in a record.
_SOURCE_CHARS = 80

_ids = itertools.count(1)
_BOOT = f"{os.getpid()}-{int(time.time())}"


def _new_id() -> str:
    """A record id unique across processes and restarts."""
    return f"{_BOOT}-{next(_ids)}"


def _parse_frame(line: str) -> Optional[tuple]:
    """(file, line, function) for a dump line ``  File "x", line N in f``, else
    None."""
    body = line.lstrip()
    if not body.startswith('File "'):
        return None
    path, sep, rest = body[6:].rpartition('", line ')
    number, sep2, func = rest.partition(" in ")
    if not sep or not sep2 or not number.isdecimal():
        return None
    return path, int(number), func


def parse_dump(text: str) -> dict:
    """{thread ident: [(file, line, function), ...] innermost first} for a
    faulthandler dump."""
    threads: dict = {}
    current = None
    for line in text.splitlines():
        m = _THREAD_RE.match(line)
        if m:
            current = threads.setdefault(int(m.group(1), 16), [])
            continue
        frame = _parse_frame(line)
        if frame is not None and current is not None:
            current.append(frame)
    return threads


def live_frames() -> dict:
    """{thread ident: [(file, line, function), ...] innermost first} for every
    thread of this process, read from ``sys._current_frames()``, at most
    ``_THREAD_FRAMES`` frames each. The calling thread is included."""
    out: dict = {}
    for ident, frame in sys._current_frames().items():
        frames = []
        while frame is not None and len(frames) < _THREAD_FRAMES:
            frames.append((frame.f_code.co_filename, frame.f_lineno,
                           frame.f_code.co_name))
            frame = frame.f_back
        out[ident] = frames
    return out


def thread_names() -> dict:
    """{ident: (name, daemon)} for every live ``threading.Thread``."""
    return {t.ident: (t.name, t.daemon) for t in threading.enumerate()
            if t.ident is not None}


def native_names() -> dict:
    """{the system's thread id: (name, daemon)} for every live
    ``threading.Thread``."""
    return {t.native_id: (t.name, t.daemon) for t in threading.enumerate()
            if t.native_id is not None}


def thread_entries(frames_by_ident: dict, loop_thread: Optional[int],
                   names: Optional[dict] = None) -> list:
    """One dict per thread in *frames_by_ident*: ident, name and daemon (from
    *names*, ``{ident: (name, daemon)}``, by default those of the live threads;
    None when not known), loop (True for *loop_thread*) and frames (as given).
    The event loop thread comes first; the others keep their order."""
    known = thread_names() if names is None else names
    entries = []
    for ident, frames in frames_by_ident.items():
        name, daemon = known.get(ident, (None, None))
        entries.append({"ident": ident, "name": name, "daemon": daemon,
                        "loop": loop_thread is not None and ident == loop_thread,
                        "frames": list(frames)})
    entries.sort(key=lambda e: not e["loop"])
    return entries


def _thread_header(entry: dict) -> str:
    return thread_header(entry["ident"], entry["name"], entry["daemon"], entry["loop"])


def _frame_out(frame) -> str:
    """*frame* as a line of a rendered stack: a string frame as it is."""
    return f"  {frame}" if isinstance(frame, str) else frame_line(frame)


def format_stacks(entries: list) -> str:
    """Every thread in *entries* (see ``thread_entries``) as text, in order:
    a ``Thread 0x<ident> "<name>" daemon=<flag>`` header (the event loop thread
    tagged ``[event loop thread]``), then its frames innermost first, at most
    ``_THREAD_FRAMES``. A (file, line, function) frame is written as
    ``  File "<file>", line N in <function>`` (``parse_dump`` reads it back); a
    string frame is written as it is."""
    out = []
    for entry in entries:
        out.append(f"{_thread_header(entry)} (most recent call first):")
        out += [_frame_out(f) for f in entry["frames"][:_THREAD_FRAMES]]
        out.append("")
    return "\n".join(out)


def format_stacks_compact(entries: list, *, names_shown: int = 6) -> str:
    """Like ``format_stacks``, but threads with the same frames are one block
    under a header giving their count and the first *names_shown* names, so
    twenty idle pool workers cost one stack. The event loop thread is always
    its own block, first."""
    groups: list = []
    index: dict = {}
    for entry in entries:
        key = (entry["loop"], tuple(map(str, entry["frames"][:_THREAD_FRAMES])))
        if key not in index:
            index[key] = len(groups)
            groups.append([])
        groups[index[key]].append(entry)
    out = []
    for group in groups:
        first = group[0]
        if len(group) == 1:
            out.append(f"{_thread_header(first)} (most recent call first):")
        else:
            names = [e["name"] or hex(e["ident"]) for e in group]
            more = f", and {len(names) - names_shown} more" if len(names) > names_shown else ""
            out.append(f"{len(group)} threads with the same stack ("
                       f"{', '.join(names[:names_shown])}{more}), most recent call first:")
        out += [_frame_out(f) for f in first["frames"][:_THREAD_FRAMES]]
        out.append("")
    return "\n".join(out)


def loop_summary(entries: list) -> str:
    """One line naming what the event loop thread in *entries* was running
    (``describe`` of its frames), or saying it was not found or had no frame."""
    for entry in entries:
        if entry["loop"]:
            frames = [f for f in entry["frames"] if not isinstance(f, str)]
            if frames:
                return f"the event loop thread was in {describe(frames)}"
            if entry["frames"]:
                return f"the event loop thread was in {entry['frames'][0]}"
            return "the event loop thread had no Python frame"
    return "the event loop thread was not found"


def _short_entries(entries: list) -> list:
    """*entries* with every frame as its ``_frame_text`` string."""
    return [dict(e, frames=[f if isinstance(f, str) else _frame_text(f)
                            for f in e["frames"][:_THREAD_FRAMES]])
            for e in entries]


def _waiting(frames: list) -> bool:
    """Whether a thread with these *frames* waits with the GIL released, by what
    ``_load_source`` has read."""
    return not frames or waits(frames[0], cached=True)


def _load_source(threads: dict) -> None:
    """Read the source line every thread in *threads* stands on, as far as the disk
    gives them within ``_SOURCE_WAIT_S``."""
    load_lines([frames[0] for frames in threads.values() if frames], _SOURCE_WAIT_S)


def _frame_text(frame) -> str:
    path, line, func = frame
    return f"{short_path(path)}:{line} in {func}"


def _own_code(frame) -> bool:
    return short_path(frame[0]).startswith(("localm/", "plugins/"))


def describe(frames: list) -> str:
    """The innermost frame, plus "called from <innermost localm frame>" when
    the innermost frame is not localm's own code."""
    if not frames:
        return "unknown code"
    text = _frame_text(frames[0])
    if not _own_code(frames[0]):
        for f in frames[1:]:
            if _own_code(f):
                text += f", called from {_frame_text(f)}"
                break
    return text


def _own_line(frames: list) -> str:
    """The source line the innermost of *frames* stands on when it is localm's own
    code, cut to ``_SOURCE_CHARS``; else ""."""
    code = source_line(frames[0], cached=True) if frames and _own_code(frames[0]) else ""
    return code[:_SOURCE_CHARS] + "..." if len(code) > _SOURCE_CHARS else code


def brief_place(frames: list) -> str:
    """Where *frames* stand in few words: localm's own source line with its file
    and line when the innermost frame is localm's, else ``describe``."""
    code = _own_line(frames)
    if code:
        return f"{code} in {short_path(frames[0][0])}:{frames[0][1]}"
    return describe(frames)


class _ThreadCpu:
    """CPU seconds per Python thread, where the platform can tell; ``read``
    returns {} where it cannot. Every call keeps the GIL: Windows calls go
    through ``ctypes.PyDLL``, Linux reads ``time.pthread_getcpuclockid``
    clocks."""

    def __init__(self) -> None:
        self._win: Optional[tuple] = None
        self._linux = sys.platform.startswith("linux") and hasattr(time, "pthread_getcpuclockid")
        if sys.platform == "win32":
            try:
                import ctypes
                from ctypes import wintypes
                k32 = ctypes.PyDLL("kernel32")
                k32.OpenThread.restype = wintypes.HANDLE
                k32.OpenThread.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
                k32.GetThreadTimes.argtypes = [wintypes.HANDLE] + [ctypes.POINTER(wintypes.FILETIME)] * 4
                k32.CloseHandle.argtypes = [wintypes.HANDLE]
                self._win = (ctypes, wintypes, k32)
            except (OSError, AttributeError) as e:
                logger.debug("stall watch: per-thread CPU unavailable: %s", e)

    @staticmethod
    def _one_win(win: tuple, native_id: int) -> Optional[float]:
        ctypes, wintypes, k32 = win
        h = k32.OpenThread(0x0800, False, native_id)   # THREAD_QUERY_LIMITED_INFORMATION
        if not h:
            return None
        try:
            times = [wintypes.FILETIME() for _ in range(4)]
            if not k32.GetThreadTimes(h, *[ctypes.byref(t) for t in times]):
                return None
            total = 0
            for t in times[2:]:
                total += (t.dwHighDateTime << 32) | t.dwLowDateTime
            return total / 1e7
        finally:
            k32.CloseHandle(h)

    @staticmethod
    def _one_linux(ident: int) -> Optional[float]:
        try:
            return time.clock_gettime(time.pthread_getcpuclockid(ident))
        except (OSError, OverflowError):
            return None

    def read(self) -> dict:
        """{thread ident: CPU seconds} for every live ``threading`` thread."""
        if self._win is None and not self._linux:
            return {}
        out = {}
        for t in threading.enumerate():
            if t.ident is None:
                continue
            if self._win is not None:
                nid = getattr(t, "native_id", None)
                cpu = None if nid is None else self._one_win(self._win, nid)
            else:
                cpu = self._one_linux(t.ident)
            if cpu is not None:
                out[t.ident] = cpu
        return out


class _Ticker:
    """A thread that does nothing but wake up every *step* seconds and keeps the
    gaps between two wake-ups: time in which Python did not run, also when it began
    during the keeper's own readings."""

    def __init__(self, step: float, stop: threading.Event) -> None:
        self._step, self._stop = step, stop
        self._last = time.monotonic()
        self._gaps: collections.deque = collections.deque(maxlen=_GAPS_KEPT)

    def start(self) -> None:
        """Start the thread, which ends when *stop* is set."""
        threading.Thread(target=self._run, daemon=True, name="localm-stall-ticker").start()

    def _run(self) -> None:
        self._last = time.monotonic()
        while not self._stop.wait(self._step):
            now = time.monotonic()
            if now - self._last >= 2 * self._step:
                self._gaps.append((self._last, now))
            self._last = now

    def settle(self) -> None:
        """Wait until the thread has woken up since this call, at most
        ``_SETTLE_S``: a gap that is just over is kept then."""
        called = time.monotonic()
        while self._last < called and time.monotonic() - called < _SETTLE_S:
            if self._stop.wait(self._step / 4):
                return

    def take(self, since: float) -> list:
        """[(start, end), ...] (monotonic) of the gaps since the last call, cut to
        what lies after *since*."""
        out = []
        while self._gaps:
            began, ended = self._gaps.popleft()
            if ended > since:
                out.append((max(began, since), ended))
        return out


def _joined(gaps: list, threshold: float) -> list:
    """*gaps* (see ``_Ticker.take``) with those that follow each other after a single
    wake-up made one, when the longest of them is at least half of *threshold*."""
    runs: list = []
    for gap in gaps:
        if runs and gap[0] <= runs[-1][-1][1]:
            runs[-1].append(gap)
        else:
            runs.append([gap])
    out: list = []
    for run in runs:
        if max(b - a for a, b in run) >= 0.5 * threshold:
            out.append((run[0][0], run[-1][1]))
        else:
            out += run
    return out


def _exact_span(away: float, gaps: list, shot: Optional[dict]) -> tuple:
    """(seconds, monotonic start) of a stall during which no sign of life came for
    *away* seconds: those of the longest gap in *gaps* (see ``_Ticker.take``) that
    lies in it, when it covers at least half of it, else *away* itself. *shot* is the
    helper's snapshot of the stall, or None."""
    start = shot["mono"] if shot is not None else time.monotonic() - away
    inside = [g for g in gaps if shot is None or (g[1] > start and g[0] < start + away)]
    longest = max(inside, key=lambda g: g[1] - g[0], default=(0.0, 0.0))
    if longest[1] - longest[0] >= 0.5 * away:
        return longest[1] - longest[0], longest[0]
    return away, start


def _held_text(end: Optional[dict]) -> str:
    """Over which seconds of the stall one thread kept the GIL, from the helper's
    ``end`` message, as " from X s to Y s of it"; that Python kept switching threads
    when no thread kept it for half of the stall; "" when nothing is known."""
    if not end or end.get("held_to") is None:
        return ""
    if end["held_to"] - end["held_from"] < 0.5 * (end["gap_s"] - end["held_from"]):
        return " when it was read; Python kept switching threads"
    return f" from {end['held_from']:.0f} s to {end['held_to']:.0f} s of it"


class StallWatch:
    """The keeper thread and the records it keeps. ``start()`` then
    ``stop()``; ``records()`` any time.

    *heartbeat_gap* returns seconds since the event loop last ticked, or None
    before its first tick. *loop_thread* is the event loop thread's ident.
    *trace_sink*, when given, receives the text of each recorded GIL or system
    stall. *snapshot_file*, when given, returns the path of the file the helper
    writes its snapshots to while the server is frozen.
    *server_activity*, when given, returns what the server is working on (see
    ``_stall_evidence.render``); it is called on the keeper thread when a stall
    is recorded."""

    def __init__(self, *, threshold: float,
                 heartbeat_gap: Callable[[], Optional[float]],
                 loop_thread: Optional[int],
                 trace_sink: Optional[Callable[[str], None]] = None,
                 snapshot_file: Optional[Callable[[], object]] = None,
                 server_activity: Optional[Callable[[], dict]] = None,
                 poll: float = 1.0) -> None:
        self.threshold = threshold
        self.poll = poll
        self._hb_gap = heartbeat_gap
        self._loop_thread = loop_thread
        self._trace_sink = trace_sink
        self._server_activity = server_activity
        self._link = HelperLink(threshold=threshold, poll=poll, loop_thread=loop_thread,
                                file=snapshot_file)
        self._probe = _ev.ScheduleProbe()
        self._gpu = _ev.GpuReader()
        self._samples: collections.deque = collections.deque(maxlen=16)
        self._records: collections.deque = collections.deque(maxlen=_KEEP)
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._cpu = _ThreadCpu()
        self._ticker = _Ticker(min(poll, _TICK_S), self._stop)
        self._recorded = 0.0
        self._open_loop: Optional[dict] = None
        self._open_loop_from = 0.0
        self._names: dict = {}
        self._loop_suspect = False

    def start(self) -> StallWatch:
        """Start the keeper, which starts the helper process."""
        self._thread = threading.Thread(target=self._run, name="localm-stall-watch",
                                        daemon=True)
        self._thread.start()
        return self

    def stop(self, timeout: float = 5.0) -> None:
        """Stop the keeper, which ends the helper."""
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout)
        self._probe.close()
        self._gpu.close()

    @property
    def helper_ready(self) -> bool:
        """Whether a helper that passed its start check is watching."""
        return self._link.ready

    @property
    def helper_note(self) -> str:
        """Why no helper is watching; empty when one is."""
        return self._link.reason

    def records(self, *, with_threads: bool = False) -> list:
        """The kept records, oldest first, each a dict: id, at (epoch
        seconds), seconds, kind ("gil", "loop" or "system"), cause, where, brief
        (where in few words), frames, source ("helper": read while the server
        stood still, "after": read when it ran again, "live": read by the
        keeper), source_note, ongoing. ``frames`` is the stack of the thread
        that held the GIL when that is known, else the event loop thread's. With *with_threads* each record also
        carries ``threads``: every thread's stack at the stall (see
        ``thread_entries``; frames as ``file:line in function`` strings), the
        event loop thread first, and ``evidence`` (the readings of
        ``_stall_evidence.collect``)."""
        with self._lock:
            out = []
            for r in self._records:
                rec = {k: v for k, v in r.items() if k not in ("threads", "evidence")}
                rec["frames"] = list(r["frames"])
                if with_threads:
                    rec["threads"] = [dict(t, frames=list(t["frames"]))
                                      for t in r.get("threads", [])]
                    rec["evidence"] = r.get("evidence")
                out.append(rec)
            return out

    def _add(self, record: dict) -> None:
        with self._lock:
            self._records.append(record)

    def _arm(self) -> tuple:
        """Take the readings a later stall is compared with, then give the sign of
        life. Returns (when it was given, CPU seconds per thread before it). A
        reading that took long is named in the debug log."""
        steps = [("start", time.monotonic())]
        cpu = self._cpu.read()
        steps.append(("CPU per thread", time.monotonic()))
        self._names = native_names()
        self._probe.arm(self.threshold / 2)
        steps.append(("native timer", time.monotonic()))
        self._samples.append(_ev.system_sample())
        steps.append(("system state", time.monotonic()))
        self._link.beat(self._names)
        if steps[-1][1] - steps[0][1] > _SLOW_ROUND_S:
            logger.debug("stall watch: its own readings were slow: %s", ", ".join(
                f"{name} {at - before:.1f} s"
                for (_, before), (name, at) in zip(steps, steps[1:], strict=False)))
        return time.monotonic(), cpu

    def _sample_before(self, at: float) -> Optional[dict]:
        """The newest system sample taken before epoch second *at*."""
        for sample in reversed(self._samples):
            if sample.get("at", 0) <= at:
                return sample
        return self._samples[0] if self._samples else None

    def _run(self) -> None:
        """Each poll: take what the helper read, record a stall when one is over,
        then take a CPU reading and give the next sign of life. The helper expects
        one only while this thread waits for its next poll: ``busy`` or ``resumed``
        comes first and ``beat`` last, so slow work in between is no freeze; one that
        begins in between is found by the helper from the GIL's own record. A gap of
        the ticker of *threshold* seconds that no snapshot covers (no helper, or one that
        did not read the stall) records a stall from the stacks of this moment; without
        a snapshot this thread waking up late while the ticker runs is none. A snapshot that
        arrives after its stall was recorded is dropped. Every stall since the last
        poll gets a record."""
        try:
            self._gpu.request()
            self._names = native_names()
            self._ticker.start()
            self._link.start(self._names)
            cur = self._arm()
            while not self._stop.wait(self.poll):
                away = time.monotonic() - cur[0]
                shots: list = []
                for message in self._link.receive():
                    if message["t"] == "snapshot":
                        if self._is_new(message):
                            shots.append([message, None])
                    elif shots:
                        shots[-1][1] = message
                gaps = self._ticker.take(self._recorded)
                if not shots:
                    if away >= self.threshold:
                        self._ticker.settle()
                        gaps += self._ticker.take(self._recorded)
                    away = max((b - a for a, b in _joined(gaps, self.threshold)), default=0.0)
                if shots or away >= self.threshold:
                    if self._link.ready and not (shots and shots[-1][1]):
                        self._link.resumed()
                        later, end = self._link.wait_end(_END_WAIT_S)
                        if later is not None and not self._is_new(later):
                            later = end = None
                        if later is not None or not shots:
                            shots.append([later, None])
                        shots[-1][1] = end
                    self._ticker.settle()
                    gaps = _joined(gaps + self._ticker.take(self._recorded), self.threshold)
                    self._recorded = time.monotonic()
                    stalls: list = []
                    for shot, end in shots or [[None, None]]:
                        seconds, began = _exact_span(
                            end["gap_s"] if shot is not None and end else away, gaps, shot)
                        stalls.append((began, seconds, shot, end))
                    stalls += [(a, b - a, None, None) for a, b in gaps
                               if b - a >= self.threshold
                               and all(b <= t[0] or a >= t[0] + t[1] for t in stalls)]
                    for began, seconds, shot, end in sorted(stalls, key=lambda t: t[0]):
                        self._gil_stall(seconds, began, cur[1] if len(stalls) == 1 else None,
                                        shot, end)
                else:
                    self._link.busy()
                    self._check_loop()
                cur = self._arm()
        except Exception:
            logger.warning("stall watch stopped after an error", exc_info=True)
        finally:
            self._link.close()

    def _is_new(self, shot: dict) -> bool:
        """Whether the snapshot *shot* was taken after the last recorded stall."""
        return shot["mono"] + shot["after_s"] > self._recorded

    def _stacks_of(self, shot: Optional[dict]) -> tuple:
        """(threads, their names by ident, source, source note) of a stall: from the
        helper's *shot*, else from this moment."""
        if shot is not None and not shot.get("error"):
            threads = {row["ident"]: [tuple(f) for f in row["frames"]]
                       for row in shot["threads"]}
            note = f"{shot['after_s']:.1f} s into it, in {shot['took_ms']:.0f} ms"
            lost = sum(1 for row in shot["threads"] if row["error"])
            if lost:
                note += f"; {lost} not readable"
            if not shot["consistent"]:
                note += "; threads kept changing, so they may not fit together"
            known = {**self._names, **native_names()}
            names = {row["ident"]: known[row["native"]] for row in shot["threads"]
                     if row["native"] in known}
            return threads, names, "helper", note
        if shot is not None:
            note = f"the threads could not be read from outside: {shot['error']}"
        elif not self._link.ready:
            note = self._link.reason
        else:
            note = "it ended before the freeze helper had read it"
        return live_frames(), thread_names(), "after", note

    def _schedule(self, away: float, shot: Optional[dict],
                  end: Optional[dict], *, timer: bool = True) -> Optional[dict]:
        """Whether this process ran during the stall: from the native timer (unless
        *timer* is false), else from what the helper saw, None when neither can tell."""
        verdict = _ev.schedule_verdict(self._probe.read()) if timer else None
        if verdict is not None or shot is None:
            return verdict
        if shot.get("stopped"):
            return {"stopped": True, "late_s": round(away, 1),
                    "text": "the system had stopped this process (a stop signal or a "
                            "debugger)"}
        late = max(shot.get("late_s") or 0.0, (end or {}).get("late_s") or 0.0)
        if late > max(1.0, 0.5 * away):
            return {"stopped": True, "late_s": late,
                    "text": f"the freeze helper, a process of its own, did not run for about "
                            f"{late:.1f} s either: the PC stalled"}
        if shot.get("stopped") is None:
            return None
        return {"stopped": False, "late_s": late,
                "text": "the freeze helper, a process of its own, ran on time and the system "
                        "had not stopped this process"}

    def _gil_stall(self, away: float, began: float, cpu_before: Optional[dict],
                   shot: Optional[dict] = None, end: Optional[dict] = None) -> None:
        """Record a stall of *away* seconds that began at *began* (monotonic).
        *shot* and *end* are the helper's messages about it (None: none came); their
        times count from the last sign of life and are moved to *began*. *cpu_before* is
        the CPU time per thread from before it; None when the readings taken before it
        cover other stalls too: it, the system sample and the native timer are not used
        then.

        The holder is the thread the GIL's own record named (``read``), else the
        thread that used at least half of *away* in CPU time (``cpu``), else
        nobody: without a helper the threads not in a wait are then candidates (``guess``; those
        that ended since come first, then those on a call known to keep the GIL).
        ``kind``, ``cause``, ``where`` and ``brief`` come from ``_classify``; the
        record also holds the evidence ``_stall_evidence.collect`` read at that
        moment. The trace sink receives the record as text, with the stacks unless
        the helper read them (it wrote them to its own file)."""
        at = time.time() - (time.monotonic() - began)
        if shot is not None:
            early = began - shot["mono"]
            shot = {**shot, "after_s": max(0.0, shot["after_s"] - early)}
            if end is not None and end.get("held_to") is not None:
                end = {**end, "gap_s": away, "held_from": max(0.0, end["held_from"] - early),
                       "held_to": min(away, max(0.0, end["held_to"] - early))}
        threads, names, source, note = self._stacks_of(shot)
        threads.pop(threading.get_ident(), None)
        _load_source(threads)
        entries = thread_entries(threads, self._loop_thread, names)
        cpu_after = self._cpu.read()
        spent = {} if cpu_before is None else {
            t: cpu_after[t] - cpu_before.get(t, 0.0) for t in threads if t in cpu_after}
        read = source == "helper" and shot is not None and shot["consistent"]
        holder, basis = None, None
        if read and shot["locked"] and shot["holder"] in threads:
            holder, basis = shot["holder"], "read"
        switching = source == "helper" and not read
        if source == "after":
            busiest = max(spent, key=lambda t: spent[t], default=None)
            if busiest is not None and spent[busiest] >= 0.5 * away:
                holder, basis = busiest, "cpu"
        active = [t for t, frames in threads.items() if not _waiting(frames)]
        if source == "after":
            active = [t for t in active
                      if (names.get(t) or ("",))[0] not in _WATCHING_THREADS]
        alive = sys._current_frames()
        ended = [t for t in active if t not in alive]
        if holder is None and source == "after" and active:
            active.sort(key=lambda t: (t not in ended, not keeps_gil(threads[t][0], cached=True)))
            holder, basis = active[0], "guess"
        schedule = self._schedule(away, shot, end, timer=cpu_before is not None)
        used, over = spent.get(holder), away
        if basis == "read" and end and end.get("held_by") != next(
                row["native"] for row in shot["threads"] if row["ident"] == holder):
            end = None
        if basis == "read" and end and end.get("held_cpu") is not None:
            used, over = end["held_cpu"], end["held_to"] - end["held_from"]
        busy = holder is not None and ((used or 0.0) >= 0.5 * max(over, 0.1)
                                       or bool(basis == "read" and shot["moving"]))
        before = self._sample_before(at) if cpu_before is not None else None
        evidence = _ev.collect(before=before, at=at, seconds=away, verdict=schedule,
                               server=self._server_activity, gpu=self._gpu.read)
        facts = {"holder": holder, "basis": basis, "busy": busy, "free": read and holder is None,
                 "switching": switching,
                 "used": used, "ended": holder in ended, "held": _held_text(end),
                 "others": [t for t in active if t not in (holder, self._loop_thread)],
                 "proc_cpu": _ev.process_cpu_between(before, evidence["system"]["after"])}
        rec = self._classify(threads, entries, facts, seconds=away, schedule=schedule)
        if rec["kind"] == "system":
            pressure = _ev.memory_pressure(evidence["system"])
            if pressure:
                rec["where"] += f"; {pressure}"
        rec.update({"id": shot["id"] if shot is not None else _new_id(), "at": at,
                    "seconds": round(away, 1), "source": source, "source_note": note,
                    "frames": [_frame_text(f) for f in rec["frames"][:_FRAMES_KEPT]],
                    "threads": _short_entries(entries), "evidence": evidence,
                    "ongoing": False})
        self._add(rec)
        logger.warning("server stall (%s): %s for %.1f s: %s", rec["cause"],
                       _LOG_TEXT.get(rec["cause"], "the server stopped"), away, rec["where"])
        self._write_trace(render_record(rec, stacks=source != "helper"))

    def _write_trace(self, text: str) -> None:
        """Give *text* to the trace sink, when there is one."""
        if self._trace_sink is None:
            return
        try:
            self._trace_sink(text)
        except Exception:
            logger.debug("stall watch: trace sink failed", exc_info=True)

    def _classify(self, threads: dict, entries: list, facts: dict, *, seconds: float,
                  schedule: Optional[dict]) -> dict:
        """kind, cause, frames, where and brief of a stall whose stacks are
        *threads*. *facts*: ``holder`` (ident or None) and its ``basis`` (see
        ``_gil_stall``), ``busy`` (it used the CPU), ``used`` (its CPU seconds or
        None), ``ended`` (it has ended since), ``held`` (over which time the GIL
        record stood still, as text), ``free`` (the GIL record said that no thread
        held it), ``switching`` (it changed hands during every reading), ``others`` (threads not in a wait besides the holder and the
        event loop thread), ``proc_cpu`` (CPU seconds of the process or None).

        * ``system``, cause ``not-scheduled``: the whole process did not run.
        * ``gil``, cause ``thread-cpu`` or ``blocked-native``: the GIL's own record named
          the holder, and it used the CPU, or did not.
        * ``gil``, cause ``switching``: the GIL kept changing hands; no thread is named
          as the holder.
        * ``system``, cause ``python-idle``: the GIL record said that no thread held it.
        * ``gil``, cause ``unproven-thread``: no holder is known and the threads were
          read after the stall; ``where`` names every candidate as such, the event loop
          thread first when it was inside Python code.
        * ``gil``, cause ``unseen``: the same without a candidate."""
        names = {e["ident"]: thread_label(e["name"], e["ident"], e["frames"])
                 for e in entries}
        loop_frames = threads.get(self._loop_thread) if self._loop_thread is not None else None
        loop_idle = loop_frames is not None and (not loop_frames
                                                 or event_loop_idles(loop_frames[0]))
        loop_text = ("" if loop_frames is None else
                     f"; the event loop thread was {'idle ' if loop_idle else ''}in "
                     f"{describe(loop_frames)}")
        holder, basis = facts["holder"], facts["basis"]
        held = threads.get(holder) or []
        who = ("the event loop thread" if holder is not None and holder == self._loop_thread
               else f"thread {names.get(holder, '?')}")
        others = (f"; also not idle: {', '.join(names[t] for t in facts['others'])}"
                  if facts["others"] else "")

        def out(kind, cause, frames, where, brief):
            return {"kind": kind, "cause": cause, "frames": frames or [], "where": where,
                    "brief": brief}

        if schedule is not None and schedule["stopped"] and not (
                facts["busy"] and basis != "guess"):
            return out("system", "not-scheduled", loop_frames,
                       f"{schedule['text']}{loop_text}", "the whole process did not run")
        if basis == "read":
            code = _own_line(held)
            brief = f"{brief_place(held)} ({who})"
            if facts["busy"]:
                used = facts["used"]
                how = f"used {used:.1f} s of CPU" if used else "was running Python code"
                how += f" and held Python{facts['held']}"
            else:
                used = facts["used"]
                cpu = ("" if used is None else " without using the CPU" if used < 0.1 else
                       f" and used {used:.1f} s of CPU")
                how = f"held Python{cpu}{facts['held']}"
            where = f"{describe(held)}{f' ({code})' if code else ''}: {who} {how}"
            if holder != self._loop_thread:
                where += loop_text
            return out("gil", "thread-cpu" if facts["busy"] else "blocked-native", held,
                       where + others, brief)
        if facts["switching"]:
            seen = [t for t in ([self._loop_thread] if loop_frames and not loop_idle else [])
                    + facts["others"]]
            places = ", ".join(f"{names[t]} in {describe(threads[t])}" for t in seen)
            return out("gil", "switching", loop_frames,
                       "Python kept switching between threads while they were read"
                       + (f": {places}" if places else "") + (loop_text if loop_idle else ""),
                       ", ".join(names[t] for t in seen[:3]) or "several threads")
        if facts["free"]:
            return out("system", "python-idle", loop_frames,
                       f"no thread held Python when it was read{loop_text}{others}",
                       "no thread was running Python")
        ran = "" if schedule is not None else (
            "; whether the process itself ran could not be measured here")
        if basis == "cpu":
            return out("gil", "unproven-thread", held,
                       f"most likely {who}, which used {facts['used']:.1f} s of CPU; afterwards it "
                       f"was in {describe(held)}"
                       f"{'' if holder == self._loop_thread else loop_text}{others}",
                       f"{who} (afterwards in {brief_place(held)})")
        if holder is not None and facts["ended"] and (facts["proc_cpu"] or 0) >= 0.5 * seconds:
            return out("gil", "unproven-thread", held,
                       f"most likely {who}: it ended after running in {describe(held)}; "
                       f"the process used {facts['proc_cpu']:.1f} s of CPU{loop_text}{others}",
                       f"{brief_place(held)} ({who})")
        if loop_frames is not None and not loop_idle:
            return out("gil", "unproven-thread", loop_frames,
                       f"most likely {describe(loop_frames)} on the event loop thread"
                       + (others if holder == self._loop_thread or holder is None else
                          f"; also not idle: {', '.join(names[t] for t in [holder, *facts['others']])}")
                       + ran,
                       f"{brief_place(loop_frames)} (the event loop thread)")
        if holder is not None:
            also = "".join(f", or {names[t]} in {describe(threads[t])}" for t in facts["others"])
            return out("gil", "unproven-thread", held,
                       f"most likely {who} in {describe(held)}{also}{loop_text}{ran}",
                       f"{brief_place(held)} ({who})")
        what = ("Python did not run although the process did" if schedule is not None else
                "Python did not run; whether the process itself did could not be measured here")
        return out("gil", "unseen", loop_frames,
                   f"{what}; what held it up could not be seen: no thread stood out "
                   f"afterwards{loop_text}",
                   "what held it up could not be seen")

    def _collect_loop(self, at: float, seconds: float) -> dict:
        """The evidence of a LOOP stall that began at epoch second *at* and has
        lasted *seconds*; the keeper ran throughout, so this process was
        scheduled."""
        verdict = {"stopped": False, "late_s": 0.0,
                   "text": "the stall watch thread kept running, so this process was "
                           "scheduled; only the event loop was blocked"}
        return _ev.collect(before=self._sample_before(at), at=at, seconds=seconds,
                           verdict=verdict, server=self._server_activity,
                           gpu=self._gpu.read)

    def _check_loop(self) -> None:
        """Open a LOOP record on the second consecutive poll that finds the
        heartbeat gap at or over the threshold, keep its length current while
        it lasts, and close it on the first poll under the threshold."""
        gap = self._hb_gap()
        rec = self._open_loop
        if gap is not None and gap >= self.threshold:
            if rec is None and not self._loop_suspect:
                self._loop_suspect = True
                return
            if rec is None:
                stacks = live_frames()
                stacks.pop(threading.get_ident(), None)
                _load_source(stacks)
                frames = ([] if self._loop_thread is None
                          else stacks.get(self._loop_thread, []))[:_FRAMES_KEPT]
                where = describe(frames)
                if frames and event_loop_idles(frames[0]):
                    where += " (its idle wait: the loop was not running Python code)"
                at = time.time() - gap
                self._open_loop_from = time.monotonic() - gap
                rec = {"id": _new_id(), "at": at,
                       "seconds": round(gap, 1), "kind": "loop", "cause": "loop-running",
                       "where": where, "brief": brief_place(frames),
                       "source": "live", "source_note": "",
                       "frames": [_frame_text(f) for f in frames],
                       "threads": _short_entries(thread_entries(stacks, self._loop_thread)),
                       "evidence": self._collect_loop(at, gap),
                       "ongoing": True}
                self._open_loop = rec
                self._add(rec)
            else:
                with self._lock:
                    rec["seconds"] = round(gap, 1)
            return
        self._loop_suspect = False
        if rec is not None:
            seconds = time.monotonic() - self._open_loop_from
            evidence = self._collect_loop(rec["at"], seconds)
            with self._lock:
                rec["seconds"] = round(seconds, 1)
                rec["evidence"] = evidence
                rec["ongoing"] = False
            self._open_loop = None
            logger.warning("server stall: the event loop was blocked for %.1f s in %s",
                           rec["seconds"], rec["where"])


_WATCH: Optional[StallWatch] = None


def set_active(watch: Optional[StallWatch]) -> None:
    """Make *watch* the one ``recent_stalls`` reads (None when stopped)."""
    global _WATCH
    _WATCH = watch


def recent_stalls(*, with_threads: bool = False) -> list:
    """The active watch's records (see ``StallWatch.records``), or [] when
    none runs."""
    w = _WATCH
    return w.records(with_threads=with_threads) if w is not None else []


_LOG_TEXT = {
    "thread-cpu": "Python was busy",
    "loop-running": "Python was busy",
    "blocked-native": "a call into native code held Python",
    "switching": "several threads kept Python busy",
    "unproven-thread": "Python did not run",
    "unseen": "the server stood still",
}

_CAUSE_TEXT = {
    "thread-cpu": "a thread held the GIL and used the CPU",
    "loop-running": "the event loop thread was running Python code",
    "blocked-native": "a thread stayed inside a call that keeps the GIL",
    "switching": "several threads ran Python code in turn; none kept the GIL",
    "unproven-thread": "not proven; the likeliest thread is named, from its CPU time or from "
                       "what the threads did after the stall",
    "unseen": "not known; no thread stood out when they were read after the stall",
    "not-scheduled": "the whole process was not scheduled (the PC or the process "
                     "stalled), not only Python",
    "python-idle": "no thread held the GIL when it was read",
}

_SOURCE_TEXT = {
    "helper": "read from outside while the server was frozen",
    "live": "read by the stall watch during the stall",
    "after": "read after the stall had ended, so they may show later code",
}


def render_record(rec: dict, *, stacks: bool = True) -> str:
    """The stall record *rec* (``records(with_threads=True)``) as report text:
    a header with its kind, length and id, its cause and where it stood, where
    its stacks come from, the evidence blocks (``_stall_evidence.render``) and,
    with *stacks*, every thread's stack (``format_stacks_compact``), the event
    loop thread first."""
    when = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(rec["at"]))
    head = (f"===== LOCALM STALL WATCH: {rec['kind']} stall of "
            f"{rec['seconds']:.1f} s at {when} (pid {os.getpid()}, freeze {rec['id']}) =====\n"
            f"{rec['where']}\n")
    cause = _CAUSE_TEXT.get(rec.get("cause") or "")
    if cause:
        head += f"Cause: {cause}\n"
    source = _SOURCE_TEXT.get(rec.get("source") or "")
    if source:
        note = rec.get("source_note")
        head += f"Stacks: {source}{f' ({note})' if note else ''}\n"
    evidence = rec.get("evidence")
    body = f"\n{_ev.render(evidence, rec['seconds'])}" if evidence else ""
    if not stacks:
        return f"{head}{body}"
    return f"{head}{body}\n-- Thread stacks --\n{format_stacks_compact(rec['threads'])}"


def recent_stall_stacks() -> str:
    """The newest recorded stall that carries thread stacks, as text
    (``render_record``). Empty when no such stall is recorded."""
    for rec in reversed(recent_stalls(with_threads=True)):
        if rec.get("threads"):
            return render_record(rec)
    return ""
