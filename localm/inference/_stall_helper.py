# SPDX-License-Identifier: AGPL-3.0-or-later
"""The freeze helper: a small process that reads the server's Python threads
from outside while the server is frozen.

Started by path with a plain interpreter (``python -I -S _stall_helper.py``) by
``_stall_link.HelperLink``. It uses the standard library only and never imports
localm. Windows and Linux, 64-bit CPython 3.12.

The server is only read, never paused or written to: ``ReadProcessMemory`` on
Windows, ``process_vm_readv`` on Linux. An address that is not valid any more is
an error in this process and nothing in the server.

Which thread holds the GIL is read from the interpreter's own record of it
(``interp->ceval.gil``). Python frames change only while their thread holds the
GIL, so a reading before and after which the GIL's ``locked``, ``last_holder``
and ``switch_number`` are the same is true for every thread but the last
holder. The last holder's stack is read twice and reported as moving when the
two differ.

Its first message is ``pid``. The server sends ``hello`` once this process may read
it: on Windows at once, on Linux after ``pid``. On Linux it is started with ``--detach``: it then leaves the process
the server started, which ends at once, and runs in a session of its own.

Messages are one JSON object per line. From the server: ``hello`` (see
``Watcher.hello``), then ``beat``, ``busy``, ``idle``, ``resumed``, ``names`` and
``stop``. To the server: ``ready`` or ``unavailable`` with a reason, ``alive``
after every tenth beat, ``snapshot`` during a freeze and ``end`` with
the first message after one, or after ``resumed``. The end of standard input ends this process.
"""

from __future__ import annotations

import ctypes as C
import json
import os
import queue
import sys
import threading
import time

#: Frames kept per thread, innermost first.
THREAD_FRAMES = 64

#: Most threads read.
MAX_THREADS = 2000

#: Readings tried before a snapshot is given as not consistent.
TRIES = 5

#: Seconds between two looks at the server's sign of life (a tenth of the
#: threshold when that is shorter).
STEP_S = 0.25

#: Beats between two ``alive`` answers.
ALIVE_EVERY = 10

_PTR = C.c_void_p
_SSIZE = C.c_ssize_t


class LayoutError(Exception):
    """What was read is not what this Python's layout says it is."""


class ReadRefused(Exception):
    """The system refused the reading, or the address is not valid."""


class _GcHead(C.Structure):
    _fields_ = [("next", C.c_size_t), ("prev", C.c_size_t)]


class _GcGeneration(C.Structure):
    _fields_ = [("head", _GcHead), ("threshold", C.c_int), ("count", C.c_int)]


class _GcStats(C.Structure):
    _fields_ = [("collections", _SSIZE), ("collected", _SSIZE), ("uncollectable", _SSIZE)]


class _Gc(C.Structure):
    _fields_ = [("trash_delete_later", _PTR), ("trash_delete_nesting", C.c_int),
                ("enabled", C.c_int), ("debug", C.c_int), ("generations", _GcGeneration * 3),
                ("generation0", _PTR), ("permanent_generation", _GcGeneration),
                ("generation_stats", _GcStats * 3), ("collecting", C.c_int),
                ("garbage", _PTR), ("callbacks", _PTR), ("long_lived_total", _SSIZE),
                ("long_lived_pending", _SSIZE)]


class _Interp(C.Structure):
    """The start of ``PyInterpreterState``, up to ``ceval.gil``."""

    _fields_ = [("next", _PTR), ("id", C.c_int64), ("id_refcount", C.c_int64),
                ("requires_idref", C.c_int), ("id_mutex", _PTR), ("initialized", C.c_int),
                ("finalizing", C.c_int), ("monitoring_version", C.c_uint64),
                ("last_restart_version", C.c_uint64), ("next_unique_id", C.c_uint64),
                ("threads_head", _PTR), ("threads_count", C.c_long),
                ("threads_stacksize", C.c_size_t), ("runtime", _PTR), ("finalizing_ts", _PTR),
                ("gc", _Gc), ("sysdict", _PTR), ("builtins", _PTR), ("eval_breaker", C.c_int),
                ("gil_drop_request", C.c_int), ("recursion_limit", C.c_int), ("gil", _PTR)]


class _Gil(C.Structure):
    """The start of ``struct _gil_runtime_state``."""

    _fields_ = [("interval", C.c_ulong), ("last_holder", _PTR), ("locked", C.c_int),
                ("switch_number", C.c_ulong)]


class _ThreadState(C.Structure):
    """The start of ``PyThreadState``, up to ``native_thread_id``."""

    _fields_ = [("prev", _PTR), ("next", _PTR), ("interp", _PTR), ("status", C.c_uint),
                ("py_recursion_remaining", C.c_int), ("py_recursion_limit", C.c_int),
                ("c_recursion_remaining", C.c_int), ("recursion_headroom", C.c_int),
                ("tracing", C.c_int), ("what_event", C.c_int), ("cframe", _PTR),
                ("c_profilefunc", _PTR), ("c_tracefunc", _PTR), ("c_profileobj", _PTR),
                ("c_traceobj", _PTR), ("current_exception", _PTR), ("exc_info", _PTR),
                ("dict", _PTR), ("gilstate_counter", C.c_int), ("async_exc", _PTR),
                ("thread_id", C.c_ulong), ("native_thread_id", C.c_ulong)]


class _Frame(C.Structure):
    """``_PyInterpreterFrame`` without its locals."""

    _fields_ = [("code", _PTR), ("previous", _PTR), ("funcobj", _PTR), ("globals", _PTR),
                ("builtins", _PTR), ("locals", _PTR), ("frame_obj", _PTR),
                ("prev_instr", _PTR), ("stacktop", C.c_int), ("return_offset", C.c_uint16),
                ("owner", C.c_byte)]


#: ``enum _frameowner``.
_OWNED_BY_GENERATOR = 1
_OWNED_BY_CSTACK = 3


class _Code(C.Structure):
    """``PyCodeObject`` up to its instructions."""

    _fields_ = [("refcnt", _SSIZE), ("type", _PTR), ("size", _SSIZE), ("consts", _PTR),
                ("names", _PTR), ("exceptiontable", _PTR), ("flags", C.c_int),
                ("argcount", C.c_int), ("posonlyargcount", C.c_int),
                ("kwonlyargcount", C.c_int), ("stacksize", C.c_int),
                ("firstlineno", C.c_int), ("nlocalsplus", C.c_int), ("framesize", C.c_int),
                ("nlocals", C.c_int), ("ncellvars", C.c_int), ("nfreevars", C.c_int),
                ("version", C.c_uint32), ("localsplusnames", _PTR),
                ("localspluskinds", _PTR), ("filename", _PTR), ("name", _PTR),
                ("qualname", _PTR), ("linetable", _PTR), ("weakreflist", _PTR),
                ("cached", _PTR), ("instrumentation_version", C.c_uint64),
                ("monitoring", _PTR), ("firsttraceable", C.c_int), ("extra", _PTR)]


#: Offset of the first instruction in a code object.
_CODE_START = _Code.extra.offset + C.sizeof(_PTR)


class _Text(C.Structure):
    """``PyASCIIObject``."""

    _fields_ = [("refcnt", _SSIZE), ("type", _PTR), ("length", _SSIZE), ("hash", _SSIZE),
                ("state", C.c_uint)]


#: Offsets of the size and of the data in a bytes object.
_BYTES_SIZE = 16
_BYTES_DATA = 32

_LINES_OF = compile("0", "x", "exec")


class _WindowsSource:
    """Reads the memory of process *pid*."""

    def __init__(self, pid: int) -> None:
        from ctypes import wintypes as W
        self._k = k = C.WinDLL("kernel32", use_last_error=True)  # type: ignore[attr-defined]
        k.OpenProcess.restype = W.HANDLE
        k.OpenProcess.argtypes = [W.DWORD, W.BOOL, W.DWORD]
        k.ReadProcessMemory.argtypes = [W.HANDLE, _PTR, _PTR, C.c_size_t,
                                        C.POINTER(C.c_size_t)]
        k.WaitForSingleObject.argtypes = [W.HANDLE, W.DWORD]
        k.OpenThread.restype = W.HANDLE
        k.OpenThread.argtypes = [W.DWORD, W.BOOL, W.DWORD]
        k.GetThreadTimes.argtypes = [W.HANDLE] + [C.POINTER(C.c_uint64)] * 4
        k.CloseHandle.argtypes = [W.HANDLE]
        self._thread = (0, None)
        # PROCESS_VM_READ | PROCESS_QUERY_LIMITED_INFORMATION | SYNCHRONIZE
        self._h = k.OpenProcess(0x0010 | 0x1000 | 0x00100000, False, pid)
        if not self._h:
            raise ReadRefused(f"Windows refused to open the server for reading "
                              f"(error {C.get_last_error()})")  # type: ignore[attr-defined]

    def read(self, addr: int, size: int) -> bytes:
        buf = C.create_string_buffer(size)
        got = C.c_size_t()
        if (not self._k.ReadProcessMemory(self._h, addr, buf, size, C.byref(got))
                or got.value != size):
            raise ReadRefused(f"Windows refused a reading of the server (error "
                              f"{C.get_last_error()})")  # type: ignore[attr-defined]
        return buf.raw

    def ended(self, wait_s: float) -> bool:
        """Whether the server has ended, waiting up to *wait_s* for it."""
        return self._k.WaitForSingleObject(self._h, int(wait_s * 1000)) == 0

    def stopped(self):
        """Whether the system has stopped the server; None: not known here."""
        return None

    def thread_cpu(self, native: int):
        """CPU seconds thread *native* has used, None when that cannot be read. The
        thread asked about last is kept open, so it is answered after its end."""
        if self._thread[0] != native:
            if self._thread[1]:
                self._k.CloseHandle(self._thread[1])
            # THREAD_QUERY_LIMITED_INFORMATION
            self._thread = (native, self._k.OpenThread(0x0800, False, native))
        times = [C.c_uint64() for _ in range(4)]
        if not self._thread[1] or not self._k.GetThreadTimes(
                self._thread[1], *[C.byref(t) for t in times]):
            return None
        return (times[2].value + times[3].value) / 1e7


class _LinuxSource:
    """Reads the memory of process *pid*."""

    class _IoVec(C.Structure):
        _fields_ = [("base", _PTR), ("len", C.c_size_t)]

    def __init__(self, pid: int) -> None:
        self._pid = pid
        self._libc = C.CDLL(None, use_errno=True)
        vec = C.POINTER(self._IoVec)
        self._libc.process_vm_readv.argtypes = [C.c_int, vec, C.c_ulong, vec, C.c_ulong,
                                                C.c_ulong]
        self._libc.process_vm_readv.restype = _SSIZE

    def read(self, addr: int, size: int) -> bytes:
        buf = C.create_string_buffer(size)
        here = self._IoVec(C.addressof(buf), size)
        there = self._IoVec(addr, size)
        got = self._libc.process_vm_readv(self._pid, C.byref(here), 1, C.byref(there), 1, 0)
        if got != size:
            raise ReadRefused(f"Linux refused a reading of the server "
                              f"({os.strerror(C.get_errno())})")
        return buf.raw

    def _state(self) -> str:
        try:
            with open(f"/proc/{self._pid}/stat", "rb") as fh:
                raw = fh.read()
            return raw[raw.rindex(b")") + 2:raw.rindex(b")") + 3].decode("ascii")
        except (OSError, ValueError):
            return ""

    def ended(self, wait_s: float) -> bool:
        """Whether the server has ended, waiting up to *wait_s* for it."""
        end = time.monotonic() + wait_s
        while self._state() not in ("", "Z", "X"):
            if time.monotonic() >= end:
                return False
            time.sleep(0.05)
        return True

    def stopped(self):
        """Whether the system has stopped the server (SIGSTOP, a debugger)."""
        return self._state() in ("T", "t")

    def thread_cpu(self, native: int):
        """CPU seconds thread *native* has used, None when that cannot be read."""
        try:
            with open(f"/proc/{self._pid}/task/{native}/stat", "rb") as fh:
                raw = fh.read()
            fields = raw[raw.rindex(b")") + 2:].split()
            return (int(fields[11]) + int(fields[12])) / os.sysconf("SC_CLK_TCK")
        except (OSError, ValueError, IndexError):
            return None


def open_source(pid: int):
    """A reader of process *pid*'s memory. Raises ReadRefused."""
    if C.sizeof(_PTR) != 8:
        raise ReadRefused("only a 64-bit Python can be read")
    if sys.platform == "win32":
        return _WindowsSource(pid)
    if sys.platform.startswith("linux"):
        return _LinuxSource(pid)
    raise ReadRefused("the server's threads cannot be read from outside on this system")


class Reader:
    """Reads the thread stacks and the GIL of the interpreter at *interp* through
    *source* (``read(addr, size) -> bytes``). *interval_us* is the interpreter's
    switch interval, which its GIL record must hold; None: not checked."""

    def __init__(self, source, interp: int, interval_us) -> None:
        self._read = source.read
        self._interp = interp
        self.interval = interval_us
        self._gil_at = 0
        self._codes: dict = {}

    def _struct(self, cls, addr):
        if not addr:
            raise LayoutError(f"no address for {cls.__name__}")
        return cls.from_buffer_copy(self._read(addr, C.sizeof(cls)))

    def _text(self, addr) -> str:
        head = self._struct(_Text, addr)
        kind, compact, ascii_only = (head.state >> 2) & 7, head.state & 0x20, head.state & 0x40
        if not compact or kind not in (1, 2, 4) or not 0 <= head.length <= 4096:
            raise LayoutError("a text object is not one")
        start = 40 if ascii_only else 56
        raw = self._read(addr + start, head.length * kind) if head.length else b""
        return raw.decode({1: "latin-1", 2: "utf-16-le", 4: "utf-32-le"}[kind], "replace")

    def _code(self, addr) -> tuple:
        """(file, function, [(start, end, line)], instruction bytes, first traceable
        byte) of the code object at *addr*."""
        known = self._codes.get(addr)
        if known is None:
            code = self._struct(_Code, addr)
            if not code.linetable:
                raise LayoutError("a code object has no line table")
            size = int.from_bytes(self._read(code.linetable + _BYTES_SIZE, 8), "little")
            if not 0 <= size < 1 << 22 or not 0 < code.size < 1 << 24:
                raise LayoutError("a code object is not one")
            table = self._read(code.linetable + _BYTES_DATA, size) if size else b""
            try:
                lines = list(_LINES_OF.replace(
                    co_code=b"\x00\x00" * code.size, co_linetable=table,
                    co_firstlineno=code.firstlineno).co_lines())
            except (ValueError, TypeError, OverflowError) as e:
                raise LayoutError("a line table cannot be decoded") from e
            known = self._codes[addr] = (self._text(code.filename), self._text(code.name),
                                         lines, code.size * 2, code.firsttraceable * 2)
        return known

    def frames(self, cframe) -> list:
        """[[file, line, function], ...], innermost first, of the thread whose
        ``cframe`` is given."""
        out: list = []
        if not cframe:
            return out
        at = int.from_bytes(self._read(cframe, 8), "little")
        seen = set()
        while at and len(out) < THREAD_FRAMES:
            if at in seen:
                raise LayoutError("a stack leads back to itself")
            seen.add(at)
            frame = self._struct(_Frame, at)
            at = frame.previous
            if frame.owner == _OWNED_BY_CSTACK:
                continue
            if not 0 <= frame.owner < _OWNED_BY_CSTACK:
                raise LayoutError("a frame is not one")
            file, func, lines, size, first = self._code(frame.code)
            offset = (frame.prev_instr or 0) - (frame.code + _CODE_START)
            if not -2 <= offset < size:
                raise LayoutError("a frame points outside its code")
            if frame.owner != _OWNED_BY_GENERATOR and offset < first:
                continue
            line = next((n for a, b, n in lines if a <= max(offset, 0) < b), None)
            out.append([file, line or 0, func])
        return out

    def gil(self) -> tuple:
        """(locked, last holder's thread state address, switch count)."""
        if not self._gil_at:
            self._gil_at = self._struct(_Interp, self._interp).gil or 0
        gil = self._struct(_Gil, self._gil_at)
        if self.interval not in (None, gil.interval) or gil.locked not in (0, 1):
            raise LayoutError("the GIL record is not where this Python keeps it")
        return bool(gil.locked), gil.last_holder or 0, gil.switch_number

    def gil_wanted(self) -> bool:
        """Whether a thread has waited for the GIL longer than the switch interval
        and its holder has not let go of it since."""
        return bool(self._struct(_Interp, self._interp).gil_drop_request)

    def native_id(self, state_at: int) -> int:
        """The system's id of the thread whose thread state is at *state_at*."""
        state = self._struct(_ThreadState, state_at)
        if state.interp != self._interp:
            raise LayoutError("a thread state is not one")
        return state.native_thread_id

    def _threads(self) -> list:
        """[(address, thread state)] of every thread."""
        at = self._struct(_Interp, self._interp).threads_head
        out: list = []
        while at and len(out) < MAX_THREADS:
            state = self._struct(_ThreadState, at)
            if state.interp != self._interp:
                raise LayoutError("a thread state is not one")
            out.append((at, state))
            at = state.next
        return out

    def _one_pass(self) -> dict:
        self._codes.clear()
        before = self.gil()
        threads = self._threads()
        rows, holder, moving = [], None, False
        for addr, state in threads:
            error = None
            try:
                frames = self.frames(state.cframe)
            except (LayoutError, ReadRefused) as e:
                frames, error = [], str(e)
            if addr == before[1]:
                holder = state.thread_id
                again = None
                try:
                    again = self.frames(self._struct(_ThreadState, addr).cframe)
                except (LayoutError, ReadRefused):
                    error = error or "it changed while it was read"
                if again != frames or error:
                    moving = True
                    frames, error = common_outer(frames, again or []), None
            rows.append({"ident": state.thread_id, "native": state.native_thread_id,
                         "frames": frames, "error": error})
        after = self.gil()
        return {"consistent": before == after and (holder is not None or not before[0]),
                "locked": before[0],
                "holder": holder, "moving": moving, "threads": rows}

    def snapshot(self) -> dict:
        """Every thread's stack and the GIL: ``consistent`` (the GIL did not change
        hands meanwhile and a thread that holds it is one of the threads), ``locked``,
        ``holder`` (ident of the thread that holds the GIL, or held it last; None when
        that one has ended),
        ``moving`` (the holder's stack changed while it was read; its ``frames``
        are then the outer ones both readings share), ``threads`` (dicts of
        ident, native, frames and error). Tries ``TRIES`` times for a consistent
        one. Raises LayoutError or ReadRefused when no try could be finished."""
        last = None
        failed: Exception = LayoutError("nothing was read")
        for _ in range(TRIES):
            try:
                last = self._one_pass()
            except (LayoutError, ReadRefused) as e:
                failed = e
                continue
            if last["consistent"]:
                return last
        if last is None:
            raise failed
        return last


def common_outer(one: list, two: list) -> list:
    """The outermost frames *one* and *two* (innermost first) share."""
    n = 0
    while n < min(len(one), len(two)) and one[-1 - n] == two[-1 - n]:
        n += 1
    return one[len(one) - n:]


def thread_header(ident: int, name, daemon, loop: bool, holder: bool = False) -> str:
    """The line that opens a thread's stack: ``Thread 0x<ident> "<name>"
    daemon=<flag>``, ``?`` for what is not known, the event loop thread and the
    thread that held the GIL (*holder*) tagged."""
    tags = (" [event loop thread]" if loop else "") + (" [held the GIL]" if holder else "")
    return (f'Thread 0x{ident:08x} "{"?" if name is None else name}" '
            f'daemon={"?" if daemon is None else daemon}{tags}')


def thread_label(name, ident: int, frames: list) -> str:
    """*name*, or for a thread without a known one what it was started to run."""
    if name:
        return name
    own = [f for f in frames if not f[0].replace("\\", "/").endswith("/threading.py")]
    return f"{ident:#x} (runs {own[-1][2]})" if own else hex(ident)


def frame_line(frame) -> str:
    path, line, func = frame
    return f'  File "{path}", line {line} in {func}'


class Watcher:
    """Waits for the server's sign of life and reads the server when it is
    missing. *send* takes one message (a dict)."""

    def __init__(self, send) -> None:
        self._send = send
        self._texts: queue.Queue = queue.Queue()
        self._inbox: queue.Queue = queue.Queue()
        self._source = None
        self._reader = None
        self._names: dict = {}
        self._loop = None
        self._pid = 0
        self._threshold = 10.0
        self._poll = 1.0
        self._step = STEP_S
        self._file = ""
        #: False while the server's last sign of life said to write nothing.
        self._writing = True
        self._beats = 0
        self._armed = False
        self._greeted = False
        self._last = 0.0
        self._last_at = 0.0
        self._settle = 0
        self._late_s = 0.0
        self._hold = None
        self._longest = None
        self._freeze = None
        self._open_snapshot = 0.0

    # -- messages ----------------------------------------------------------- #

    def feed(self, stream) -> None:
        """Queue every message of *stream*, then None at its end."""
        for line in stream:
            try:
                message = json.loads(line)
            except (ValueError, RecursionError):
                continue
            if isinstance(message, dict):
                self._inbox.put(message)
        self._inbox.put(None)

    def hello(self, message: dict) -> None:
        """Take what the server says about itself and check that it can be read:
        *pid*, *interp* (address of its interpreter state), *interval_us*,
        *version* ([major, minor]), *threshold* and *poll* in seconds, *file*
        (where a snapshot is written, or null for nowhere), *loop* (ident of the
        event loop thread), *names* ([[native id, name, daemon], ...]), and *canary* ({"ident", "frames"}, a parked
        thread and its true stack). Answers ``ready`` or ``unavailable``."""
        self._pid = message["pid"]
        self._threshold, self._poll = message["threshold"], message["poll"]
        self._step = min(STEP_S, self._threshold / 10)
        self._file, self._loop = message.get("file") or "", message.get("loop")
        self._take_names(message)
        try:
            if tuple(message["version"]) != (3, 12):
                raise LayoutError("only Python 3.12 can be read")
            self._source = open_source(self._pid)
            self._source.read(message["interp"], 8)
            self._reader = Reader(self._source, message["interp"], message["interval_us"])
            try:
                self._check_canary(self._reader, message["canary"])
            except ReadRefused as e:
                raise LayoutError("an address read from it is not valid") from e
            self._reader.interval = None
        except LayoutError as e:
            self._reader = None
            self._send({"t": "unavailable",
                        "reason": f"this Python's memory layout is not known ({e})"})
        except ReadRefused as e:
            self._reader = None
            self._send({"t": "unavailable", "reason": str(e)})
        else:
            self._greeted = True
            self._last, self._last_at = time.monotonic(), time.time()
            self._send({"t": "ready"})

    def _check_canary(self, reader: Reader, canary: dict) -> None:
        for _ in range(20):
            shot = reader.snapshot()
            row = next((r for r in shot["threads"] if r["ident"] == canary["ident"]), None)
            if not shot["consistent"] and (row is None or row["frames"] != canary["frames"]):
                time.sleep(0.02)
                continue
            if row is None:
                raise LayoutError("a thread that runs was not found")
            if row["frames"] != canary["frames"]:
                raise LayoutError("a known stack was not read as it is")
            return
        raise LayoutError("no reading was consistent")

    def _take_names(self, message: dict) -> None:
        if isinstance(message.get("names"), list):
            self._names = {row[0]: (row[1], row[2]) for row in message["names"]}

    def _name(self, row: dict) -> tuple[object, object]:
        """(name, daemon) of the thread *row* of a snapshot, (None, None) if unknown."""
        return self._names.get(row["native"], (None, None))

    def _take(self, message: dict) -> None:
        kind = message.get("t")
        if kind == "names":
            self._take_names(message)
        if kind == "resumed" or self._freeze is not None:
            self._end_freeze(message.get("n"))
        self._freeze = None
        self._armed = kind in ("beat", "idle") or (self._armed and kind == "names")
        self._last, self._last_at = time.monotonic(), time.time()
        self._late_s, self._open_snapshot = 0.0, 0.0
        self._hold = self._longest = None
        if kind == "beat":
            self._writing = message.get("write", True)
            self._beats += 1
            if self._beats % ALIVE_EVERY == 0:
                self._send({"t": "alive"})

    # -- watching ----------------------------------------------------------- #

    def run(self) -> None:
        """Work through the messages until the server's end of the pipe closes."""
        stop = False
        looked = time.monotonic()
        while True:
            try:
                message = self._inbox.get(timeout=self._step)
            except queue.Empty:
                message = False
            now = time.monotonic()
            late = now - looked - self._step
            looked = now
            if message is None:
                if not stop:
                    self._server_gone()
                return
            if message:
                stop = message.get("t") == "stop"
                if message.get("t") == "hello":
                    self.hello(message)
                    looked = time.monotonic()
                else:
                    self._take(message)
                continue
            if late > 1.0:
                self._settle, self._late_s = 2, self._late_s + late
            if self._settle:
                self._settle -= 1
                continue
            self._look(now)

    def _look(self, now: float) -> None:
        """Read the server when it is frozen. After ``beat`` a missing sign of life
        is one, whatever the reason. After ``hello``, ``busy`` or ``resumed`` the server's own
        readings may be slow, so it is one only when a thread kept the GIL from
        another that waited for it, for the threshold."""
        if self._reader is None or not self._greeted:
            return
        away = now - self._last
        if away < 2 * self._poll:
            return
        self._sample_gil(now)
        held = self._hold is not None and self._hold["wanted"] and (
            self._hold["to"] - self._hold["from"] >= self._threshold - 3 * self._poll)
        if away >= self._threshold and self._freeze is None and (self._armed or held):
            self._take_snapshot(away)

    def _sample_gil(self, now: float) -> None:
        """Keep the time over which the GIL record has been the same, and the CPU
        time its holder used in it."""
        if self._reader is None or self._source is None:
            return
        try:
            state = self._reader.gil()
            if self._hold is None or self._hold["state"] != state:
                native = self._reader.native_id(state[1]) if state[0] else 0
                self._hold = {
                    "state": state, "from": now - self._last, "native": native,
                    "wanted": True,
                    "cpu_from": self._source.thread_cpu(native) if native else None}
            self._hold["wanted"] = bool(self._hold["wanted"] and self._hold["native"]
                                        and self._reader.gil_wanted())
        except (LayoutError, ReadRefused):
            self._hold = None
            return
        hold = self._hold
        hold["to"] = now - self._last
        if hold["cpu_from"] is not None:
            used = self._source.thread_cpu(hold["native"])
            if used is not None:
                hold["cpu"] = used - hold["cpu_from"]
        if self._longest is None or (hold["to"] - hold["from"]
                                     >= self._longest["to"] - self._longest["from"]):
            self._longest = hold

    def _take_snapshot(self, away: float) -> None:
        if self._reader is None or self._source is None:
            return
        self._freeze = {"id": f"{self._pid}-{int(self._last_at * 1000)}",
                        "at": self._last_at, "mono": self._last}
        began = time.monotonic()
        message = {"t": "snapshot", **self._freeze, "after_s": round(away, 2),
                   "late_s": round(self._late_s, 1), "stopped": self._source.stopped()}
        try:
            message.update(self._reader.snapshot())
        except (LayoutError, ReadRefused) as e:
            message["error"] = str(e)
        message["took_ms"] = round((time.monotonic() - began) * 1000, 1)
        self._write_file(self._as_text(message))
        self._open_snapshot = time.monotonic()
        self._send(message)

    def _end_freeze(self, question=None) -> None:
        """Tell the server after a freeze, or when it asks with ``resumed`` (*question*,
        its number, comes back as ``n``): how long it gave no sign of life, and the
        longest time over which one thread kept the GIL (``held_by``, its native id,
        0 when the GIL was free) with the CPU seconds it used in it."""
        hold = self._longest
        self._send({"t": "end", "id": self._freeze["id"] if self._freeze else None,
                    "n": question,
                    "gap_s": round(time.monotonic() - self._last, 2),
                    "late_s": round(self._late_s, 1),
                    "held_from": round(hold["from"], 1) if hold else None,
                    "held_to": round(hold["to"], 1) if hold else None,
                    "held_cpu": round(hold["cpu"], 2) if hold and "cpu" in hold else None,
                    "held_by": hold["native"] if hold else None})

    # -- the trace file ------------------------------------------------------ #

    def _as_text(self, shot: dict) -> str:
        stamp = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
        out = [f"\n===== LOCALM FREEZE SNAPSHOT: read while the server was frozen "
               f"(pid {self._pid}, {stamp}, freeze {shot['id']}) =====",
               f"No sign of life for {shot['after_s']:.1f} s; read in {shot['took_ms']:.0f} ms"]
        if shot.get("error"):
            return "\n".join([*out, f"(the threads could not be read: {shot['error']})", ""])
        holder = shot["holder"]
        row = next((r for r in shot["threads"] if r["ident"] == holder), None)
        frames = row["frames"] if row else []
        name = thread_label(self._name(row)[0] if row else None, holder or 0, frames)
        if not shot["consistent"]:
            out.append("The GIL changed hands during every reading: the stacks may not fit "
                       "together")
        elif shot["locked"]:
            place = f", in {frames[0][2]}" if frames else ""
            out.append(f"Thread {name} held the GIL{place}"
                       + (" and was running Python code" if shot["moving"] else ""))
        else:
            out.append("No thread held the GIL")
        rows = sorted(shot["threads"], key=lambda r: (
            not (shot["locked"] and r["ident"] == holder), r["ident"] != self._loop))
        for row in rows:
            held = shot["consistent"] and shot["locked"] and row["ident"] == holder
            out.append(thread_header(row["ident"], *self._name(row),
                                     row["ident"] == self._loop, held)
                       + " (most recent call first):")
            if row["error"]:
                out.append(f"  (not read: {row['error']})")
            out += [frame_line(f) for f in row["frames"]]
            out.append("")
        return "\n".join(out)

    def _write_file(self, text: str) -> None:
        """Hand *text* to the thread that writes the file, so a disk that does not
        answer holds up nothing else."""
        if self._file and self._writing:
            self._texts.put(text)

    def write_texts(self) -> None:
        """Write what ``_write_file`` queues, for ever."""
        while True:
            text = self._texts.get()
            try:
                with open(self._file, "a", encoding="utf-8", errors="backslashreplace") as fh:
                    fh.write(text + "\n")
            except OSError as e:
                self._send({"t": "note", "text": f"the snapshot was not written to disk "
                                                 f"({type(e).__name__})"})
            finally:
                self._texts.task_done()

    def _server_gone(self) -> None:
        """Note the server's end after a snapshot that no sign of life followed, and
        wait until everything is on disk."""
        if self._open_snapshot and self._source is not None and self._source.ended(3.0):
            after = time.monotonic() - self._open_snapshot
            self._write_file(f"===== LOCALM FREEZE SNAPSHOT: the server process ended "
                             f"{after:.0f} s after this snapshot (pid {self._pid}, "
                             f"{time.strftime('%Y-%m-%d %H:%M:%S')}, freeze "
                             f"{self._freeze['id'] if self._freeze else '?'}) =====")
        self._texts.join()


def _normal_memory_priority() -> None:
    """Undo a memory priority inherited from the server (Windows)."""
    from ctypes import wintypes as W
    k = C.WinDLL("kernel32")  # type: ignore[attr-defined]
    k.GetCurrentProcess.restype = W.HANDLE
    k.SetProcessInformation.argtypes = [W.HANDLE, C.c_int, _PTR, W.DWORD]
    level = W.ULONG(5)
    k.SetProcessInformation(k.GetCurrentProcess(), 0, C.byref(level), C.sizeof(level))


def _ignore_terminal_signals() -> None:
    import signal
    for name in ("SIGINT", "SIGHUP", "SIGBREAK"):
        number = getattr(signal, name, None)
        if number is not None:
            signal.signal(number, signal.SIG_IGN)


def main() -> None:
    """Run until standard input ends. Standard output and the file have a thread
    each, so neither a server that does not read nor a busy disk holds up the
    watching."""
    _ignore_terminal_signals()
    if sys.platform == "win32":
        _normal_memory_priority()
    outbox: queue.Queue = queue.Queue()
    outbox.put({"t": "pid", "pid": os.getpid()})

    def write() -> None:
        out = sys.stdout.buffer
        try:
            while True:
                out.write(json.dumps(outbox.get()).encode("ascii") + b"\n")
                out.flush()
                outbox.task_done()
        except (OSError, ValueError):
            return

    watcher = Watcher(outbox.put)
    threading.Thread(target=write, name="write", daemon=True).start()
    threading.Thread(target=watcher.feed, args=(sys.stdin.buffer,), name="read",
                     daemon=True).start()
    threading.Thread(target=watcher.write_texts, name="file", daemon=True).start()
    try:
        watcher.run()
    except Exception as e:
        outbox.put({"t": "unavailable",
                    "reason": f"the freeze helper failed ({type(e).__name__}: {e})"})
        end = time.monotonic() + 5
        while outbox.unfinished_tasks and time.monotonic() < end:
            time.sleep(0.02)
        os._exit(1)
    os._exit(0)


def detach() -> None:
    """Go on in a new process with a session of its own and end this one."""
    if os.fork():
        os._exit(0)
    os.setsid()


if __name__ == "__main__":
    if "--detach" in sys.argv[1:]:
        detach()
    main()
