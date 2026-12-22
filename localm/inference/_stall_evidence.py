# SPDX-License-Identifier: AGPL-3.0-or-later
"""What the machine and the server were doing around a stall.

Read by the stall watch's keeper thread, never by the event loop. A record
carries:

* ``system``: memory, commit charge, pagefile, paging and CPU, read before the
  stall and after it (``system_sample``), so their difference is what happened
  while Python was blocked;
* ``gpu``: dedicated and shared GPU memory in use (``gpu_sample``);
* ``desktop``: whether the Windows shell window still answered, and how fast
  (``desktop_probe``);
* ``schedule``: whether this process itself ran while Python was blocked, read
  from a native timer that needs no GIL (``ScheduleProbe``);
* ``server``: the model loads, jobs and requests in flight (a provider the
  server passes in);
* ``log``: the in-memory log lines around the stall.

Every reading either holds numbers or says why it could not be read (an
``error`` or ``note`` key); nothing is dropped silently. No chat content, no
file path and no process name other than localm's own is read: a page file's
name and other processes' names are never recorded.
"""

from __future__ import annotations

import atexit
import ctypes
import os
import sys
import threading
import time
from typing import Any, Callable, Optional

from localm.debuglog import logger

_PAGE = 4096

#: Seconds the shell window gets to answer ``desktop_probe``.
_SHELL_TIMEOUT_MS = 1000

#: Log lines kept in a record, and the longest one.
_LOG_LINES = 40
_LOG_LINE_CHARS = 300

#: Window of log lines kept: seconds before the stall began and after it ended.
_LOG_BEFORE_S = 20.0
_LOG_AFTER_S = 10.0

_EPOCH_FILETIME_S = 11644473600


def _err(e: BaseException) -> dict:
    return {"error": f"{type(e).__name__}: {e}"}


def _gb(n: Optional[float]) -> str:
    return "?" if n is None else f"{n / 1024 ** 3:.1f} GB"


def _mb(n: Optional[float]) -> str:
    return "?" if n is None else f"{n / 1024 ** 2:.0f} MB"


class _Win:
    """The Windows structures and prototypes, built once."""

    def __init__(self) -> None:
        from ctypes import wintypes
        self.wintypes = wintypes
        win: Any = ctypes
        self.k32 = win.WinDLL("kernel32", use_last_error=True)
        self.psapi = win.WinDLL("psapi", use_last_error=True)
        self.user32 = win.WinDLL("user32", use_last_error=True)
        self.ntdll = win.WinDLL("ntdll")

        class MemStatus(ctypes.Structure):
            _fields_ = [("dwLength", wintypes.DWORD), ("dwMemoryLoad", wintypes.DWORD),
                        ("ullTotalPhys", ctypes.c_uint64), ("ullAvailPhys", ctypes.c_uint64),
                        ("ullTotalPageFile", ctypes.c_uint64),
                        ("ullAvailPageFile", ctypes.c_uint64),
                        ("ullTotalVirtual", ctypes.c_uint64),
                        ("ullAvailVirtual", ctypes.c_uint64),
                        ("ullAvailExtendedVirtual", ctypes.c_uint64)]

        class PerfInfo(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD)] + [
                (n, ctypes.c_size_t) for n in (
                    "CommitTotal", "CommitLimit", "CommitPeak", "PhysicalTotal",
                    "PhysicalAvailable", "SystemCache", "KernelTotal", "KernelPaged",
                    "KernelNonpaged", "PageSize", "HandleCount", "ProcessCount",
                    "ThreadCount")]

        class ProcMem(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + [
                (n, ctypes.c_size_t) for n in (
                    "PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage",
                    "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage",
                    "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage",
                    "PrivateUsage")]

        class PageFileInfo(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("Reserved", wintypes.DWORD),
                        ("TotalSize", ctypes.c_size_t), ("TotalInUse", ctypes.c_size_t),
                        ("PeakUsage", ctypes.c_size_t)]

        self.MemStatus, self.PerfInfo = MemStatus, PerfInfo
        self.ProcMem, self.PageFileInfo = ProcMem, PageFileInfo
        self.PageFileCb = win.WINFUNCTYPE(wintypes.BOOL, ctypes.c_void_p,
                                             ctypes.POINTER(PageFileInfo), wintypes.LPCWSTR)
        self.k32.GetCurrentProcess.restype = wintypes.HANDLE
        self.k32.GlobalMemoryStatusEx.argtypes = [ctypes.POINTER(MemStatus)]
        self.k32.GetSystemTimes.argtypes = [ctypes.POINTER(wintypes.FILETIME)] * 3
        self.k32.GetProcessTimes.argtypes = [wintypes.HANDLE] + [
            ctypes.POINTER(wintypes.FILETIME)] * 4
        self.psapi.GetPerformanceInfo.argtypes = [ctypes.POINTER(PerfInfo), wintypes.DWORD]
        self.psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(ProcMem),
                                                    wintypes.DWORD]
        self.psapi.EnumPageFilesW.argtypes = [self.PageFileCb, ctypes.c_void_p]
        self.ntdll.NtQuerySystemInformation.argtypes = [
            ctypes.c_ulong, ctypes.c_void_p, ctypes.c_ulong, ctypes.POINTER(ctypes.c_ulong)]
        self.k32.CreateTimerQueueTimer.argtypes = [
            ctypes.POINTER(wintypes.HANDLE), wintypes.HANDLE, ctypes.c_void_p, ctypes.c_void_p,
            wintypes.DWORD, wintypes.DWORD, wintypes.ULONG]
        self.k32.CreateTimerQueueTimer.restype = wintypes.BOOL
        self.k32.DeleteTimerQueueTimer.argtypes = [wintypes.HANDLE, wintypes.HANDLE,
                                                   wintypes.HANDLE]
        self.k32.DeleteTimerQueueTimer.restype = wintypes.BOOL
        self.user32.GetShellWindow.restype = wintypes.HWND
        self.user32.SendMessageTimeoutW.argtypes = [
            wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM, wintypes.UINT,
            wintypes.UINT, ctypes.POINTER(ctypes.c_size_t)]
        self.user32.SendMessageTimeoutW.restype = ctypes.c_size_t
        self.user32.IsHungAppWindow.argtypes = [wintypes.HWND]
        self.user32.IsHungAppWindow.restype = wintypes.BOOL


_win: Optional[_Win] = None
_win_lock = threading.Lock()


def _winapi() -> _Win:
    global _win
    with _win_lock:
        if _win is None:
            _win = _Win()
        return _win


def _ft(ft) -> float:
    return ((ft.dwHighDateTime << 32) | ft.dwLowDateTime) / 1e7


def _win_paging(w: _Win, perf) -> dict:
    """Cumulative system-wide paging counters from ``NtQuerySystemInformation``
    (SystemPerformanceInformation), or ``{"paging_note": reason}`` when the
    layout does not match what ``GetPerformanceInfo`` reports (the structure is
    not documented, so it is checked against two documented readings first)."""
    buf = ctypes.create_string_buffer(512)
    got = ctypes.c_ulong(0)
    status = w.ntdll.NtQuerySystemInformation(2, buf, len(buf), ctypes.byref(got))
    if status != 0 or got.value < 112:
        return {"paging_note": f"the paging counters could not be read (status {status:#x})"}

    def u32(off: int) -> int:
        return int.from_bytes(buf.raw[off:off + 4], "little")

    avail, committed = u32(44), u32(48)
    ok = (abs(avail - perf.PhysicalAvailable) <= max(2048, perf.PhysicalAvailable // 20)
          and abs(committed - perf.CommitTotal) <= max(2048, perf.CommitTotal // 20))
    if not ok:
        return {"paging_note": "the paging counters were not read: this Windows build lays "
                               "them out differently than expected"}
    return {"paged_in_bytes": u32(80) * _PAGE,
            "paged_out_bytes": (u32(96) + u32(104)) * _PAGE}


def _win_sample() -> dict:
    w = _winapi()
    out: dict = {}
    ms = w.MemStatus()
    ms.dwLength = ctypes.sizeof(ms)
    if w.k32.GlobalMemoryStatusEx(ctypes.byref(ms)):
        out["ram_total"], out["ram_free"] = ms.ullTotalPhys, ms.ullAvailPhys
    perf = w.PerfInfo()
    perf.cb = ctypes.sizeof(perf)
    page = _PAGE
    if w.psapi.GetPerformanceInfo(ctypes.byref(perf), perf.cb):
        page = perf.PageSize or _PAGE
        out["commit_used"] = perf.CommitTotal * page
        out["commit_limit"] = perf.CommitLimit * page
        out.update(_win_paging(w, perf))
    sizes: list = []

    def _one(_ctx, info, _name):
        sizes.append((info.contents.TotalSize, info.contents.TotalInUse))
        return True
    cb = w.PageFileCb(_one)
    if w.psapi.EnumPageFilesW(cb, None):
        out["pagefile_total"] = sum(s for s, _ in sizes) * page
        out["pagefile_used"] = sum(u for _, u in sizes) * page
        out["pagefile_files"] = len(sizes)
    pm = w.ProcMem()
    pm.cb = ctypes.sizeof(pm)
    if w.psapi.GetProcessMemoryInfo(w.k32.GetCurrentProcess(), ctypes.byref(pm), pm.cb):
        out["proc_working_set"] = pm.WorkingSetSize
        out["proc_commit"] = pm.PagefileUsage
        out["proc_page_faults"] = pm.PageFaultCount
    idle, kern, user = (w.wintypes.FILETIME() for _ in range(3))
    if w.k32.GetSystemTimes(ctypes.byref(idle), ctypes.byref(kern), ctypes.byref(user)):
        out["cpu_total_s"] = _ft(kern) + _ft(user)
        out["cpu_busy_s"] = _ft(kern) + _ft(user) - _ft(idle)
    ct, et, kt, ut = (w.wintypes.FILETIME() for _ in range(4))
    if w.k32.GetProcessTimes(w.k32.GetCurrentProcess(), ctypes.byref(ct), ctypes.byref(et),
                             ctypes.byref(kt), ctypes.byref(ut)):
        out["proc_cpu_s"] = _ft(kt) + _ft(ut)
    return out


def _proc_kv(path: str) -> dict:
    out = {}
    with open(path, encoding="ascii", errors="replace") as fh:
        for line in fh:
            key, _, rest = line.partition(":")
            if not rest:
                key, _, rest = line.partition(" ")
            parts = rest.split()
            if parts:
                try:
                    out[key.strip()] = int(parts[0]) * (1024 if "kB" in rest else 1)
                except ValueError:
                    continue
    return out


def _linux_sample() -> dict:
    out: dict = {}
    mem = _proc_kv("/proc/meminfo")
    out["ram_total"] = mem.get("MemTotal")
    out["ram_free"] = mem.get("MemAvailable")
    out["commit_used"] = mem.get("Committed_AS")
    out["commit_limit"] = mem.get("CommitLimit")
    out["pagefile_total"] = mem.get("SwapTotal")
    if mem.get("SwapTotal") is not None and mem.get("SwapFree") is not None:
        out["pagefile_used"] = mem["SwapTotal"] - mem["SwapFree"]
    vm = _proc_kv("/proc/vmstat")
    if "pgmajfault" in vm:
        out["paged_in_bytes"] = vm["pgmajfault"] * _PAGE
    if "pswpout" in vm:
        out["paged_out_bytes"] = vm["pswpout"] * _PAGE
    try:
        with open("/proc/pressure/memory", encoding="ascii") as fh:
            for line in fh:
                kind, _, rest = line.partition(" ")
                fields = dict(p.split("=", 1) for p in rest.split() if "=" in p)
                if "avg10" in fields:
                    out[f"memory_pressure_{kind}_avg10"] = float(fields["avg10"])
    except OSError:
        out["pressure_note"] = "memory pressure (/proc/pressure/memory) is not available"
    t = os.times()
    out["proc_cpu_s"] = t.user + t.system
    return {k: v for k, v in out.items() if v is not None}


def system_sample() -> dict:
    """One reading of memory, commit, pagefile, cumulative paging and CPU for
    this machine and process, with ``at`` (epoch seconds). Windows and Linux
    only; elsewhere ``{"note": ...}``. Never raises: a failure is ``{"error":
    ...}``. Costs well under a millisecond."""
    out: dict = {"at": time.time()}
    try:
        if sys.platform == "win32":
            out.update(_win_sample())
        elif sys.platform.startswith("linux"):
            out.update(_linux_sample())
        else:
            out["note"] = "the system state is not read on this platform"
    except Exception as e:
        out.update(_err(e))
        logger.debug("stall watch: system sample failed", exc_info=True)
    return out


def process_cpu_between(before: Optional[dict], after: Optional[dict]) -> Optional[float]:
    """CPU seconds this process used between two ``system_sample`` readings, or
    None when either has no process CPU reading. Counts threads that have ended."""
    if not before or not after or "proc_cpu_s" not in before or "proc_cpu_s" not in after:
        return None
    return max(0.0, after["proc_cpu_s"] - before["proc_cpu_s"])


def gpu_sample(wait_s: Optional[float] = None) -> dict:
    """Dedicated and shared GPU memory in use, per adapter, as
    ``{"adapters": [{"dedicated": n, "shared": n}], "process": {...}}`` in
    bytes (Windows with ``win32pdh``), else ``{"note": reason}``. *wait_s*
    bounds the wait for the GPU module's lock (None waits as long as it takes);
    past it the result is ``{"note": "GPU reading busy: ..."}``. Never
    raises."""
    if sys.platform != "win32":
        return {"note": "GPU memory is read only on Windows"}
    try:
        from localm import gpu_usage
    except Exception as e:
        logger.debug("stall watch: GPU module unavailable", exc_info=True)
        return _err(e)
    try:
        adapters = gpu_usage.adapter_memory_usage(wait_s)
        if adapters is None:
            return {"note": "GPU memory could not be read (the Windows GPU counters or "
                            "win32pdh are not available)"}
        out: dict = {"adapters": adapters}
        proc = gpu_usage.process_gpu_memory(wait_s=wait_s)
        if proc is not None:
            out["process"] = {"dedicated": proc[0], "shared": proc[1]}
        return out
    except gpu_usage.GpuReadingBusy as e:
        return {"note": f"GPU reading busy: {e}"}
    except Exception as e:
        logger.debug("stall watch: GPU sample failed", exc_info=True)
        return _err(e)


class GpuReader:
    """GPU memory readings taken on a thread of their own, so a driver call that
    does not return can never stop the thread that asks. ``read`` hands over the
    newest reading, asking for a fresh one and waiting at most *wait_s* for it."""

    def __init__(self) -> None:
        self._want = threading.Event()
        self._done = threading.Event()
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._latest: Optional[dict] = None
        self._at = 0.0
        self._thread: Optional[threading.Thread] = None

    def _run(self) -> None:
        while not self._stop.is_set():
            self._want.wait()
            if self._stop.is_set():
                return
            self._want.clear()
            reading = gpu_sample(wait_s=1.0)
            with self._lock:
                self._latest, self._at = reading, time.time()
            self._done.set()

    def request(self) -> None:
        """Ask for a fresh reading without waiting for it."""
        with self._lock:
            if self._thread is None and not self._stop.is_set():
                self._thread = threading.Thread(target=self._run, daemon=True,
                                                name="localm-stall-gpu")
                self._thread.start()
        self._done.clear()
        self._want.set()

    def read(self, wait_s: float = 0.5) -> dict:
        """The newest reading after asking for a fresh one: the fresh one when it
        arrives within *wait_s*, else the previous one with ``stale_s`` (its age),
        else ``{"note": ...}``."""
        self.request()
        self._done.wait(wait_s)
        with self._lock:
            latest, at = self._latest, self._at
        if latest is None:
            return {"note": f"GPU reading busy: no answer within {wait_s:g} s"}
        age = time.time() - at
        return latest if age < wait_s + 1.0 else dict(
            latest, stale_s=round(age, 1),
            note=f"GPU reading busy: the values are {age:.0f} s old")

    def close(self) -> None:
        """Stop the thread; one blocked in a driver call ends when it returns."""
        self._stop.set()
        self._want.set()


def desktop_probe(timeout_ms: int = _SHELL_TIMEOUT_MS) -> dict:
    """Whether the desktop shell (another process) answers a message now:
    ``{"shell_ms": n}``, or ``{"shell_ms": None, "hung": bool}`` when it did not
    answer within *timeout_ms*. Windows only; elsewhere ``{"note": ...}``. Never
    raises."""
    if sys.platform != "win32":
        return {"note": "the desktop is probed only on Windows"}
    try:
        w = _winapi()
        hwnd = w.user32.GetShellWindow()
        if not hwnd:
            return {"note": "this session has no desktop shell window"}
        result = ctypes.c_size_t(0)
        t0 = time.perf_counter()
        # WM_NULL, SMTO_BLOCK | SMTO_ABORTIFHUNG
        ok = w.user32.SendMessageTimeoutW(hwnd, 0, 0, 0, 0x0001 | 0x0002, timeout_ms,
                                          ctypes.byref(result))
        elapsed = (time.perf_counter() - t0) * 1000
        if ok:
            return {"shell_ms": round(elapsed, 1)}
        return {"shell_ms": None, "waited_ms": round(elapsed), "hung": bool(
            w.user32.IsHungAppWindow(hwnd))}
    except Exception as e:
        logger.debug("stall watch: desktop probe failed", exc_info=True)
        return _err(e)


# The buffers native timers write into, and the probes that may have a timer
# armed. A buffer is never released (``_pin`` leaks one reference the interpreter's
# finalization never drops), so a timer that outlives its probe writes into
# memory that is still valid; ``_close_live_probes`` runs at exit and deletes
# every armed timer.
_PROBE_BUFFERS: list = []
_LIVE_PROBES: list = []


def _pin(obj: object) -> None:
    """Keep *obj* alive for the life of the process: one reference that is never
    released, not held by any container finalization clears."""
    ctypes.pythonapi.Py_IncRef(ctypes.py_object(obj))


def _close_live_probes() -> None:
    """Delete the timer of every probe not yet closed. Registered with ``atexit``."""
    for probe in list(_LIVE_PROBES):
        try:
            probe.close()
        except Exception:
            logger.debug("stall watch: a probe did not close at exit", exc_info=True)


atexit.register(_close_live_probes)


#: Seconds the PC's clock and the monotonic one may differ over a stall.
_CLOCK_SLACK_S = 0.5


class ScheduleProbe:
    """Tells whether this process ran while Python was blocked. A one-shot
    native timer (a Windows timer-queue timer whose callback is the system's
    ``GetSystemTimeAsFileTime``, which needs no GIL) is armed to fire *due_s*
    after each ``arm``. When Python is blocked by a thread holding the GIL the
    timer still fires on time; when the process was not scheduled (the PC
    stalled, the process was suspended) it fires late, when the process runs
    again. Windows 64-bit only: ``available`` is False elsewhere and ``read``
    returns None.

    ``arm`` and ``close`` are serialised by one lock, so a timer is created and
    deleted by one caller at a time and never deleted twice; every delete waits
    for a callback that is running (``INVALID_HANDLE_VALUE``). After ``close``
    ``arm`` does nothing. A delete that cannot be confirmed within
    ``_CLOSE_WAIT_S`` is abandoned and the probe stays unusable; the buffer is
    pinned for the life of the process, and every probe still open at exit is
    closed by an ``atexit`` handler."""

    _CLOSE_WAIT_S = 2.0

    def __init__(self) -> None:
        self.available = False
        self._lock = threading.Lock()
        self._closed = False
        self._timer = None
        self._buf = ctypes.c_uint64(0)
        _PROBE_BUFFERS.append(self._buf)
        _pin(self._buf)
        self._addr: Optional[int] = None
        self._armed = 0.0
        self._armed_mono = 0.0
        self._due = 0.0
        if sys.platform == "win32" and ctypes.sizeof(ctypes.c_void_p) == 8:
            try:
                w = _winapi()
                self._addr = ctypes.cast(w.k32.GetSystemTimeAsFileTime, ctypes.c_void_p).value
                self.available = self._addr is not None
            except Exception as e:
                logger.debug("stall watch: the schedule probe is unavailable: %s", e)
        if self.available:
            _LIVE_PROBES.append(self)

    def arm(self, due_s: float) -> None:
        """Cancel the previous timer and arm one that fires after *due_s*."""
        if not self.available:
            return
        with self._lock:
            if self._closed:
                return
            w = _winapi()
            if not self._delete(w):
                self._closed = True
                return
            self._buf.value = 0
            self._due = due_s
            self._armed, self._armed_mono = time.time(), time.monotonic()
            handle = w.wintypes.HANDLE()
            # WT_EXECUTEINTIMERTHREAD | WT_EXECUTEONLYONCE
            if not w.k32.CreateTimerQueueTimer(ctypes.byref(handle), None, self._addr,
                                               ctypes.addressof(self._buf),
                                               max(1, int(due_s * 1000)), 0, 0x20 | 0x8):
                self._closed = True
                logger.debug("stall watch: the schedule probe could not arm a timer "
                             "(error %s)", getattr(ctypes, "get_last_error", lambda: 0)())
                return
            self._timer = handle

    def _delete(self, w: _Win) -> bool:
        """Delete the armed timer, waiting for a callback that is running.
        True when there is no timer afterwards. Caller holds ``_lock``."""
        if self._timer is None:
            return True
        # INVALID_HANDLE_VALUE: wait for a callback that is running
        ok = w.k32.DeleteTimerQueueTimer(None, self._timer, w.wintypes.HANDLE(-1))
        if not ok:
            logger.debug("stall watch: the schedule probe timer was not deleted "
                         "(error %s)", getattr(ctypes, "get_last_error", lambda: 0)())
            return False
        self._timer = None
        return True

    def read(self) -> Optional[dict]:
        """``{"due_s", "fired_after_s", "age_s"}`` for the timer armed last:
        *fired_after_s* is when it fired after being armed (None when it has
        not fired), *age_s* is how long ago it was armed. None when
        unavailable, never armed, or when the PC's clock was set since then."""
        if not self.available or not self._armed:
            return None
        age = time.monotonic() - self._armed_mono
        if abs(time.time() - self._armed - age) > _CLOCK_SLACK_S:
            return None
        fired = self._buf.value
        after = None
        if fired:
            after = fired / 1e7 - _EPOCH_FILETIME_S - self._armed
        return {"due_s": self._due, "fired_after_s": after,
                "age_s": age}

    def close(self) -> None:
        """Delete the timer and make ``arm`` a no-op. Safe to call more than
        once and while another thread is in ``arm``."""
        if not self.available:
            return
        if not self._lock.acquire(timeout=self._CLOSE_WAIT_S):
            self._closed = True
            logger.debug("stall watch: the schedule probe was busy at close; "
                         "its timer is left to expire")
            return
        try:
            self._closed = True
            self._delete(_winapi())
        finally:
            self._lock.release()
            if self in _LIVE_PROBES:
                _LIVE_PROBES.remove(self)


def schedule_verdict(info: Optional[dict]) -> Optional[dict]:
    """Interpret ``ScheduleProbe.read``: ``{"stopped": bool, "late_s": n,
    "text": str}``, or None when the probe could not tell. A timer that fires
    more than half of the time still left after its due time late means the
    process did not run for about that long."""
    if info is None:
        return None
    due, fired, age = info["due_s"], info["fired_after_s"], info["age_s"]
    if age <= due:
        return None
    late = max(0.0, (age if fired is None else fired) - due)
    stopped = late > max(1.0, 0.5 * (age - due))
    if fired is None:
        text = (f"a native timer due after {due:.1f} s had not fired {age:.1f} s after it "
                f"was armed: this process was not running")
    elif stopped:
        text = (f"a native timer (no GIL needed) due after {due:.1f} s fired after "
                f"{fired:.1f} s: this process was not scheduled for about {late:.1f} s")
    else:
        text = (f"a native timer (no GIL needed) due after {due:.1f} s fired after "
                f"{fired:.1f} s: this process kept running while Python was blocked")
    return {"stopped": stopped, "late_s": round(late, 1), "text": text}


def log_window(at: float, until: float) -> list:
    """The in-memory log lines stamped from ``_LOG_BEFORE_S`` before *at* to
    ``_LOG_AFTER_S`` after *until* (epoch seconds), at most ``_LOG_LINES``, each
    cut to ``_LOG_LINE_CHARS``. A line whose stamp cannot be read is kept when
    it follows a kept line (a continuation). Never raises."""
    try:
        from localm._log_digest import withhold_content
        from localm.debuglog import recent_activity
        lines = withhold_content(recent_activity())
    except Exception as e:
        logger.debug("stall watch: the log window is unavailable", exc_info=True)
        return [f"(the log could not be read: {type(e).__name__}: {e})"]
    lo, hi = at - _LOG_BEFORE_S, until + _LOG_AFTER_S
    kept: list = []
    inside = False
    for line in lines:
        stamp = _line_time(line)
        if stamp is not None:
            inside = lo <= stamp <= hi
        if inside:
            kept.append(line[:_LOG_LINE_CHARS])
    return kept[-_LOG_LINES:]


def _line_time(line: str) -> Optional[float]:
    """Epoch seconds of a log line stamped ``YYYY-MM-DD HH:MM:SS,mmm``, else
    None."""
    try:
        base = time.mktime(time.strptime(line[:19], "%Y-%m-%d %H:%M:%S"))
    except (ValueError, OverflowError):
        return None
    millis = line[20:23]
    return base + (int(millis) / 1000 if line[19:20] == "," and millis.isdigit() else 0.0)


def collect(*, before: Optional[dict], at: float, seconds: float,
            verdict: Optional[dict], server: Optional[Callable[[], dict]],
            probe_desktop: bool = True,
            gpu: Optional[Callable[[], dict]] = None) -> dict:
    """The evidence record for a stall that began at epoch second *at* and
    lasted *seconds*: ``system`` (``{"before": ..., "after": ...}``), ``gpu``
    (what *gpu* returns, default ``gpu_sample`` bounded to one second),
    ``desktop``, ``schedule`` (*verdict*, a ``schedule_verdict``, or a note
    that it could not be measured), ``server`` (what *server* returns, or its
    error) and ``log``."""
    rec: dict = {"system": {"before": before, "after": system_sample()},
                 "gpu": (gpu or (lambda: gpu_sample(wait_s=1.0)))()}
    rec["desktop"] = desktop_probe() if probe_desktop else {"note": "not probed"}
    rec["schedule"] = verdict if verdict is not None else {
        "note": "whether this process ran during the stall could not be measured"}
    if server is None:
        rec["server"] = {"note": "no server activity was provided"}
    else:
        try:
            rec["server"] = server()
        except Exception as e:
            logger.debug("stall watch: server activity failed", exc_info=True)
            rec["server"] = _err(e)
    rec["log"] = log_window(at, at + seconds)
    return rec


def memory_pressure(system: dict) -> Optional[str]:
    """A short phrase when the machine was short of memory around the stall
    (free RAM under 10% of the total, commit over 90% of its limit, or at least
    256 MB paged in or out while Python was blocked), else None."""
    before, after = system.get("before") or {}, system.get("after") or {}
    notes = []
    total, free = after.get("ram_total"), after.get("ram_free")
    if total and free is not None and free < 0.10 * total:
        notes.append(f"only {_gb(free)} of {_gb(total)} RAM was free")
    used, limit = after.get("commit_used"), after.get("commit_limit")
    if used and limit and used > 0.9 * limit:
        notes.append(f"commit charge was {used * 100 // limit}% of its limit")
    for key, word in (("paged_in_bytes", "in"), ("paged_out_bytes", "out")):
        if key in before and key in after and after[key] - before[key] >= 256 * 1024 ** 2:
            notes.append(f"{_mb(after[key] - before[key])} was paged {word} meanwhile")
    return "the machine was short of memory: " + ", ".join(notes) if notes else None


def _system_lines(system: dict, seconds: float) -> list:
    before, after = system.get("before") or {}, system.get("after") or {}
    out = []
    for key in ("error", "note"):
        if after.get(key):
            out.append(f"(not fully read: {after[key]})")
    if after.get("ram_total") is not None:
        line = (f"RAM: {_gb(after.get('ram_free'))} free of {_gb(after['ram_total'])} after "
                f"the stall")
        if before.get("ram_free") is not None:
            line += f", {_gb(before['ram_free'])} free before it"
        out.append(line)
    if after.get("commit_limit"):
        out.append(f"Commit charge: {_gb(after.get('commit_used'))} of "
                   f"{_gb(after['commit_limit'])} limit")
    if after.get("pagefile_total") is not None:
        if after["pagefile_total"] == 0:
            out.append("Pagefile: none in use (no page file or swap is configured)")
        else:
            out.append(f"Pagefile: {_gb(after.get('pagefile_used'))} in use of "
                       f"{_gb(after['pagefile_total'])}")
    for key, label in (("paged_in_bytes", "paged in from disk"),
                       ("paged_out_bytes", "paged out to disk")):
        if key in before and key in after:
            moved = after[key] - before[key]
            rate = f", {_mb(moved / seconds)}/s" if seconds > 0 else ""
            out.append(f"While Python was blocked, {_mb(moved)} was {label}{rate}")
    for key in ("paging_note", "pressure_note"):
        if after.get(key):
            out.append(after[key])
    for key in ("memory_pressure_some_avg10", "memory_pressure_full_avg10"):
        if key in after:
            out.append(f"Memory pressure ({key.split('_')[2]}, 10 s average): "
                       f"{after[key]:.1f}%")
    if after.get("proc_working_set") is not None:
        out.append(f"This process: {_mb(after['proc_working_set'])} in RAM, "
                   f"{_mb(after.get('proc_commit'))} committed")
        if "proc_page_faults" in before and "proc_page_faults" in after:
            out.append(f"  page faults during the stall: "
                       f"{after['proc_page_faults'] - before['proc_page_faults']}")
    if all(k in before and k in after for k in ("cpu_busy_s", "cpu_total_s", "proc_cpu_s")):
        total = after["cpu_total_s"] - before["cpu_total_s"]
        if total > 0:
            busy = 100 * (after["cpu_busy_s"] - before["cpu_busy_s"]) / total
            mine = 100 * (after["proc_cpu_s"] - before["proc_cpu_s"]) / total
            out.append(f"CPU while Python was blocked: whole PC {busy:.0f}% busy, "
                       f"this process {mine:.0f}% of all cores")
    return out


def _gpu_lines(gpu: dict) -> list:
    if "error" in gpu:
        return [f"(not collected: {gpu['error']})"]
    if "note" in gpu and "adapters" not in gpu:
        return [f"(not collected: {gpu['note']})"]
    out = [f"(old reading: {gpu['note']})"] if "note" in gpu else []
    out += [f"GPU adapter {i}: {_gb(a.get('dedicated'))} dedicated (VRAM) in use, "
           f"{_gb(a.get('shared'))} shared (system RAM) in use"
           for i, a in enumerate(gpu.get("adapters", []))]
    if "process" in gpu:
        out.append(f"This process on the GPU: {_gb(gpu['process']['dedicated'])} dedicated, "
                   f"{_gb(gpu['process']['shared'])} shared")
    return out or ["(no GPU adapter reported)"]


def _desktop_lines(desktop: dict) -> list:
    if "error" in desktop or "note" in desktop:
        return [f"(not collected: {desktop.get('error') or desktop['note']})"]
    if desktop.get("shell_ms") is not None:
        return [f"The desktop shell (another process) answered in {desktop['shell_ms']} ms "
                f"right after the stall"]
    return [f"The desktop shell (another process) did not answer within "
            f"{desktop.get('waited_ms')} ms (marked hung by Windows: "
            f"{'yes' if desktop.get('hung') else 'no'})"]


def _server_lines(server: dict) -> list:
    if "error" in server or "note" in server:
        return [f"(not collected: {server.get('error') or server['note']})"]
    out = []
    for load in server.get("loads", []):
        stage = f", last stage: {load['stage']}" if load.get("stage") else ""
        out.append(f"Model load in progress: {load.get('model')} for "
                   f"{load.get('running_s')} s{stage}")
    if not server.get("loads"):
        out.append("No model load was in progress")
    for job in server.get("jobs", []):
        bits = [str(job.get(k)) for k in ("kind", "phase") if job.get(k)]
        pct = f" {job['pct']:.0f}%" if isinstance(job.get("pct"), (int, float)) else ""
        out.append(f"Running job: {' / '.join(bits)}{pct}")
    for name, state in server.get("engines", {}).items():
        out.append(f"Engine {name}: {state}")
    reqs = server.get("requests", [])
    out.append(f"Requests in flight: {len(reqs)}")
    out += [f"  {r['label']} for {r['age_s']} s" for r in reqs[:10]]
    if len(reqs) > 10:
        out.append(f"  ... and {len(reqs) - 10} more")
    return out


def report_state() -> dict:
    """The readings every report carries from a running server: ``system``
    (``system_sample``) and ``gpu`` (``gpu_sample``). Never raises."""
    return {"system": system_sample(), "gpu": gpu_sample()}


def state_lines(state: dict) -> list:
    """Report lines for ``report_state``'s *state*: memory, commit, pagefile,
    this process and GPU memory, each reading or the reason it is missing."""
    if not isinstance(state, dict) or "error" in state:
        return [f"(not collected: {state.get('error') if isinstance(state, dict) else state})"]
    return (_system_lines({"before": None, "after": state.get("system") or {}}, 0)
            + _gpu_lines(state.get("gpu") or {}))


def server_activity_lines(activity: dict) -> list:
    """Report lines for what the server is working on (``stall_server_activity``)."""
    if not isinstance(activity, dict):
        return [f"(not collected: {activity})"]
    return _server_lines(activity)  # an {"error": ...} source result renders as "(not collected: ...)"


def render(rec: dict, seconds: float) -> str:
    """The evidence record *rec* of a stall of *seconds* as report text, one
    titled block per reading."""
    system = rec.get("system") or {}
    sched = rec.get("schedule") or {}
    blocks = [
        ("What the server was doing", _server_lines(rec.get("server") or {})),
        ("Was this process running", [sched.get("text") or f"(unknown: {sched.get('note')})"]),
        ("Memory and paging", _system_lines(system, seconds)),
        ("GPU memory", _gpu_lines(rec.get("gpu") or {})),
        ("Other processes (desktop)", _desktop_lines(rec.get("desktop") or {})),
        ("Log lines around the stall", list(rec.get("log") or []) or ["(none)"]),
    ]
    return "\n".join(f"-- {title} --\n" + "\n".join(lines) + "\n" for title, lines in blocks)
