# SPDX-License-Identifier: AGPL-3.0-or-later
"""Best-effort live system stats for the GUI hardware monitor.

Pure and NEVER raises: a probe that fails just omits its field, so the status
bar degrades gracefully (e.g. VRAM still shows on a box without psutil). Safe
to call on a short GUI poll - CPU/RAM are cheap; the two GPU-touching probes
below run throttled and single-flighted on their own background thread so a
slow driver/subprocess call never blocks the poll itself (see _vram/_gpu_util):
  * CPU % and RAM via psutil (the optional ``[monitor]`` extra)
  * VRAM via localm.discover.vram_capacity (combined across a configured
    multi-GPU split, else the single main GPU - torch -> nvidia-smi ->
    Windows registry)
  * GPU utilisation % best-effort via nvidia-smi (NVIDIA only; omitted elsewhere)
"""

from __future__ import annotations

import os
import sys
import threading
import time
from pathlib import Path

from localm import cgroup as _cgroup


def _clamped_field_deltas(t1, t2):
    """Per-field ``t2 - t1`` from two same-shaped ``psutil.cpu_times()`` ntuples,
    each trimmed to >= 0. CPU-time counters are supposed to only increase, but
    some fields (Windows ``interrupt``/``dpc``, some Linux counters) can
    occasionally regress even while total CPU time moves forward, so each field is
    trimmed to zero independently - the same shape as psutil's own
    ``_cpu_times_deltas``."""
    return type(t2)(*(max(0.0, float(b) - float(a)) for a, b in zip(t1, t2, strict=True)))


def _busy_total(times) -> tuple[float, float]:
    """``(busy, total)`` CPU-seconds from a ``psutil.cpu_times()``-shaped ntuple -
    either an absolute snapshot or a delta from :func:`_clamped_field_deltas` (the
    formula is identical either way; this mirrors psutil's own
    ``_cpu_busy_time``/``_cpu_tot_time``, which run on both shapes too).
    ``iowait``/``guest``/``guest_nice`` exist only on some platforms (Linux); the
    ``getattr`` defaults keep this correct on Windows and macOS, which have
    neither, so ``busy`` there is simply ``total - idle``."""
    total = float(sum(times))
    # Linux already counts guest/guest_nice inside user/nice; subtract them so the
    # total is not double-counted (mirrors psutil._cpu_tot_time).
    total -= float(getattr(times, "guest", 0.0) or 0.0)
    total -= float(getattr(times, "guest_nice", 0.0) or 0.0)
    # iowait is a wait, not work: fold it into idle like psutil._cpu_busy_time does.
    idle = float(times.idle) + float(getattr(times, "iowait", 0.0) or 0.0)
    return total - idle, total


class _CpuMeter:
    """Non-blocking CPU-utilisation meter that keeps its OWN previous snapshot.

    ``psutil.cpu_percent(interval=None)`` measures CPU% "since the previous call"
    off psutil's process-global state, and the GUI polls /api/stats off a
    MULTI-thread executor (get_plugin_executor), which chops that shared window
    into unpredictable slices.

    This meter does not use that implicit state. It stores its own previous
    ``(times, monotonic)`` snapshot and derives the percent from the CLAMPED
    per-field delta over a real, known window (see :func:`_clamped_field_deltas`).
    The first reading (no baseline yet) reports ``None`` so the caller omits the
    CPU field for that one poll instead of showing a made-up number."""

    # Two samples closer than this (seconds) form too short a window to trust -
    # rapid or concurrent polls, where the delta is noise; reuse the last value.
    _MIN_INTERVAL = 0.1

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._prev: tuple[object, float] | None = None  # times, monotonic
        self._last: float | None = None                  # last computed percent

    def percent(self, times, now: float) -> float | None:
        """CPU% over the interval since the previous sample, or ``None`` when there
        is no trustworthy baseline yet. *times* is a ``psutil.cpu_times()`` ntuple;
        *now* is a monotonic timestamp. Deterministic given its inputs plus the prior
        state, so it is unit-testable with fabricated snapshots."""
        with self._lock:
            prev = self._prev
            if prev is None:                       # first poll: seed, no baseline yet
                self._prev = (times, now)
                return None
            prev_times, prev_now = prev
            if now - prev_now < self._MIN_INTERVAL:
                return self._last                  # window too short; keep last value
            self._prev = (times, now)
            busy_delta, total_delta = _busy_total(_clamped_field_deltas(prev_times, times))
            if total_delta <= 0:                   # no CPU time advanced (or clock skew)
                return self._last
            pct = max(0.0, min(100.0, busy_delta / total_delta * 100.0))
            self._last = round(pct, 1)
            return self._last


# Process-global meter: the status bar polls repeatedly, so its previous snapshot
# must survive across requests.
_cpu_meter = _CpuMeter()


_PROC_STAT = Path("/proc/stat")

_PROC_STAT_FIELDS = ("user", "nice", "system", "idle", "iowait", "irq", "softirq", "steal",
                     "guest", "guest_nice")


def _proc_stat_times(path: Path = _PROC_STAT, tick: float | None = None):
    """The aggregate ``cpu`` line of a ``/proc/stat``-format file at *path* as a
    namedtuple shaped like ``psutil.cpu_times()`` (seconds), or None when it
    cannot be read or has no such line. The kernel counts in clock ticks of
    *tick* seconds-per-second (``SC_CLK_TCK`` when None)."""
    import collections
    try:
        text = path.read_text(encoding="ascii", errors="replace")
        if tick is None:
            tick = float(os.sysconf("SC_CLK_TCK"))
    except (OSError, ValueError, AttributeError):
        return None
    for line in text.splitlines():
        parts = line.split()
        if parts and parts[0] == "cpu":
            try:
                values = [int(p) / tick for p in parts[1:1 + len(_PROC_STAT_FIELDS)]]
            except ValueError:
                return None
            if len(values) < 4:
                return None
            values += [0.0] * (len(_PROC_STAT_FIELDS) - len(values))
            return collections.namedtuple("ProcStatTimes", _PROC_STAT_FIELDS)(*values)
    return None


def _cpu_times():
    """The CPU time counters: psutil's, else on Linux the kernel's own
    (:func:`_proc_stat_times`), else None."""
    try:
        import psutil
        return psutil.cpu_times()
    except Exception as e:
        if not sys.platform.startswith("linux"):
            return None
        times = _proc_stat_times(_PROC_STAT)
        if times is None:
            from localm.debuglog import logger
            logger.debug("cpu stats: neither psutil (%s) nor /proc/stat can be read", e)
        return times


def _cpu_ram() -> dict:
    """{"cpu": {...}, "ram": {...}}. On Linux, CPU % from :func:`_cpu_times` and RAM
    from :func:`system_ram` (which works without psutil and honours a container's
    memory limit); elsewhere both from psutil, or {} when psutil is absent. Each
    field is absent when it cannot be read."""
    linux = sys.platform.startswith("linux")
    out: dict = {}
    try:
        # CPU% is derived from our own previous snapshot over a real window, not
        # from psutil's since-last-call global. Non-blocking: cpu_times() is an
        # instantaneous read. The first poll has no baseline, so pct is None and
        # the CPU field is omitted rather than fabricated.
        if linux:
            times = _cpu_times()
        else:
            import psutil
            times = psutil.cpu_times()
        pct = _cpu_meter.percent(times, time.monotonic()) if times is not None else None
        if pct is not None:
            out["cpu"] = {"percent": pct}
    except Exception:
        pass
    try:
        if linux:
            total, available = system_ram()
        else:
            import psutil
            vm = psutil.virtual_memory()
            total, available = int(vm.total), int(vm.available)
        if total and available is not None:
            used = max(0, int(total) - int(available))
            out["ram"] = {"used": used, "total": int(total),
                          "percent": round(used / int(total) * 100, 1)}
    except Exception:
        pass
    return out


# System RAM reading ------------------------------------------------------- #

_PROC_MEMINFO = Path("/proc/meminfo")
_PROC_SELF_CGROUP = _cgroup.PROC_SELF
_CGROUP_ROOT = _cgroup.ROOT
_cgroup_levels = _cgroup.levels
_read_int = _cgroup.read_int
# A cgroup v1 memory limit at or above this reads as unlimited (v1 reports
# "no limit" as PAGE_COUNTER_MAX pages, about 9.2e18 bytes).
_CGROUP_UNLIMITED = 1 << 60


def system_ram() -> tuple[int | None, int | None]:
    """``(total, available)`` system RAM in bytes, each None when it cannot be
    read. Never raises; a failed read is logged at debug.

    Read through psutil when it is installed, else the platform's own
    interface: ``GlobalMemoryStatusEx`` on Windows, ``/proc/meminfo`` on Linux,
    and on any other platform ``sysconf`` for the total with available None.
    On Linux a memory limit on this process's cgroup or one of its ancestors
    (:func:`_cgroup_memory`) caps a known reading (:func:`_cap_to_cgroup`)."""
    total, available = _psutil_ram()
    if total is None and available is None:
        total, available = _platform_ram()
    if sys.platform.startswith("linux"):
        total, available = _cap_to_cgroup(
            total, available, _cgroup_memory(_CGROUP_ROOT, _PROC_SELF_CGROUP))
    return total, available


def _psutil_ram() -> tuple[int | None, int | None]:
    """``(total, available)`` from ``psutil.virtual_memory()``, or
    ``(None, None)`` when psutil is absent or the read fails."""
    try:
        import psutil
    except Exception:
        return None, None
    try:
        vm = psutil.virtual_memory()
        return int(vm.total), int(vm.available)
    except Exception as e:
        from localm.debuglog import logger
        logger.debug("system_ram: psutil read failed: %s", e)
        return None, None


def _platform_ram() -> tuple[int | None, int | None]:
    """``(total, available)`` from this platform's own interface, either None
    when it cannot be read."""
    try:
        if sys.platform == "win32":
            return _windows_ram()
        if sys.platform.startswith("linux"):
            return _meminfo_ram(_PROC_MEMINFO)
        total = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
        return (int(total) if total > 0 else None), None
    except Exception as e:
        from localm.debuglog import logger
        logger.debug("system_ram: platform read failed: %s", e)
        return None, None


def _windows_ram() -> tuple[int | None, int | None]:
    """``(ullTotalPhys, ullAvailPhys)`` from ``GlobalMemoryStatusEx``, or
    ``(None, None)`` when the call fails."""
    status = _windows_memory_status()
    if status is None:
        return None, None
    return int(status.ullTotalPhys), int(status.ullAvailPhys)


def commit_available() -> int | None:
    """Bytes this machine can still commit: on Windows ``ullAvailPageFile`` of
    ``GlobalMemoryStatusEx`` (the commit limit, RAM plus page files, less the
    commit charge), elsewhere psutil's available RAM plus free swap; on Linux a
    memory limit on this process's cgroup caps that to the cgroup's room plus
    the swap it may still use (:func:`_cap_commit_to_cgroup`). None when it
    cannot be read. Never raises; a failed read is logged at debug."""
    try:
        if sys.platform == "win32":
            status = _windows_memory_status()
            return None if status is None else int(status.ullAvailPageFile)
        import psutil
        vm = psutil.virtual_memory()
        swap_free = int(psutil.swap_memory().free)
        commit = int(vm.available) + swap_free
        if sys.platform.startswith("linux"):
            commit = _cap_commit_to_cgroup(
                commit, int(vm.total), swap_free,
                _cgroup_memory(_CGROUP_ROOT, _PROC_SELF_CGROUP),
                _cgroup_swap_room(_CGROUP_ROOT, _PROC_SELF_CGROUP))
        return commit
    except Exception as e:
        from localm.debuglog import logger
        logger.debug("commit_available: read failed: %s", e)
        return None


def commit_charge() -> tuple[int | None, int | None]:
    """``(charge, limit)``: the bytes committed on this machine now, and the
    commit limit it would have without page files. On Windows from
    ``GlobalMemoryStatusEx``: ``ullTotalPageFile`` less ``ullAvailPageFile``
    (the commit charge), and ``ullTotalPageFile`` less the current size of every
    configured page file (:func:`_windows_page_file_bytes`). Elsewhere psutil's
    total RAM less its available RAM, and its total RAM. ``(None, None)`` when
    either cannot be read. Never raises; a failed read is logged at debug."""
    try:
        if sys.platform == "win32":
            status = _windows_memory_status()
            page_files = _windows_page_file_bytes()
            if status is None or page_files is None:
                return None, None
            limit = int(status.ullTotalPageFile)
            return limit - int(status.ullAvailPageFile), limit - page_files
        import psutil
        vm = psutil.virtual_memory()
        return int(vm.total) - int(vm.available), int(vm.total)
    except Exception as e:
        from localm.debuglog import logger
        logger.debug("commit_charge: read failed: %s", e)
        return None, None


def _windows_page_file_bytes() -> int | None:
    """The summed current size in bytes of every page file Windows has
    configured (``NtQuerySystemInformation`` with ``SystemPageFileInformation``;
    0 with none), or None off Windows or when the query fails (logged at
    debug)."""
    if sys.platform != "win32":
        return None
    import ctypes
    from ctypes import wintypes

    _PageFileInformation = page_file_information_type()
    system_page_file_information = 18
    status_info_length_mismatch = 0xC0000004
    ntdll = ctypes.WinDLL("ntdll")
    ntdll.NtQuerySystemInformation.restype = ctypes.c_long
    ntdll.NtQuerySystemInformation.argtypes = [ctypes.c_int, ctypes.c_void_p, wintypes.ULONG,
                                               ctypes.POINTER(wintypes.ULONG)]
    size = 4096
    buf = ctypes.create_string_buffer(size)
    returned = wintypes.ULONG(0)
    status = status_info_length_mismatch
    for _ in range(8):
        buf = ctypes.create_string_buffer(size)
        returned = wintypes.ULONG(0)
        status = ntdll.NtQuerySystemInformation(system_page_file_information, buf, size,
                                                ctypes.byref(returned)) & 0xFFFFFFFF
        if status != status_info_length_mismatch:
            break
        size *= 2
    if status != 0:
        from localm.debuglog import logger
        logger.debug("page file size: NtQuerySystemInformation failed (status %#x)", status)
        return None
    return _page_file_pages(buf, int(returned.value), _PageFileInformation) * _windows_page_size()


def page_file_information_type():
    """The ctypes ``SYSTEM_PAGEFILE_INFORMATION`` structure."""
    import ctypes

    class _UnicodeString(ctypes.Structure):
        _fields_ = [("Length", ctypes.c_ushort), ("MaximumLength", ctypes.c_ushort),
                    ("Buffer", ctypes.c_void_p)]

    class _PageFileInformation(ctypes.Structure):
        _fields_ = [("NextEntryOffset", ctypes.c_uint32), ("TotalSize", ctypes.c_uint32),
                    ("TotalInUse", ctypes.c_uint32), ("PeakUsage", ctypes.c_uint32),
                    ("PageFileName", _UnicodeString)]

    return _PageFileInformation


def _page_file_pages(buf, length: int, entry_type) -> int:
    """The summed ``TotalSize`` (pages) of the ``SYSTEM_PAGEFILE_INFORMATION``
    entries in the first *length* bytes of *buf*, laid out as *entry_type*
    and chained by ``NextEntryOffset``. 0 when *length* is 0 (no page file)."""
    import ctypes
    pages = 0
    offset = 0
    while length and offset + ctypes.sizeof(entry_type) <= length:
        entry = entry_type.from_buffer(buf, offset)
        pages += int(entry.TotalSize)
        if not entry.NextEntryOffset:
            break
        offset += int(entry.NextEntryOffset)
    return pages


def _windows_page_size() -> int:
    """The system page size in bytes (``GetSystemInfo``); 4096 off Windows."""
    if sys.platform != "win32":
        return 4096
    import ctypes
    from ctypes import wintypes

    class _SystemInfo(ctypes.Structure):
        _fields_ = [("wProcessorArchitecture", wintypes.WORD), ("wReserved", wintypes.WORD),
                    ("dwPageSize", wintypes.DWORD), ("lpMinimumApplicationAddress", ctypes.c_void_p),
                    ("lpMaximumApplicationAddress", ctypes.c_void_p),
                    ("dwActiveProcessorMask", ctypes.c_size_t), ("dwNumberOfProcessors", wintypes.DWORD),
                    ("dwProcessorType", wintypes.DWORD), ("dwAllocationGranularity", wintypes.DWORD),
                    ("wProcessorLevel", wintypes.WORD), ("wProcessorRevision", wintypes.WORD)]

    info = _SystemInfo()
    ctypes.windll.kernel32.GetSystemInfo(ctypes.byref(info))
    return int(info.dwPageSize) or 4096


def _windows_memory_status():
    """The filled ``MEMORYSTATUSEX`` of ``GlobalMemoryStatusEx``, or None when
    the call fails (logged at debug)."""
    import ctypes
    from ctypes import wintypes

    class _MemoryStatusEx(ctypes.Structure):
        _fields_ = [
            ("dwLength", wintypes.DWORD),
            ("dwMemoryLoad", wintypes.DWORD),
            ("ullTotalPhys", ctypes.c_ulonglong),
            ("ullAvailPhys", ctypes.c_ulonglong),
            ("ullTotalPageFile", ctypes.c_ulonglong),
            ("ullAvailPageFile", ctypes.c_ulonglong),
            ("ullTotalVirtual", ctypes.c_ulonglong),
            ("ullAvailVirtual", ctypes.c_ulonglong),
            ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
        ]

    status = _MemoryStatusEx()
    status.dwLength = ctypes.sizeof(_MemoryStatusEx)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        from localm.debuglog import logger
        logger.debug("system_ram: GlobalMemoryStatusEx failed (error %s)",
                     ctypes.GetLastError())
        return None
    return status


def _meminfo_ram(path: Path) -> tuple[int | None, int | None]:
    """``(MemTotal, MemAvailable)`` in bytes from a ``/proc/meminfo``-format
    file at *path*, each None when its line is missing or unparseable."""
    fields: dict = {}
    for line in path.read_text(encoding="ascii", errors="replace").splitlines():
        name, _, rest = line.partition(":")
        if name in ("MemTotal", "MemAvailable"):
            parts = rest.split()
            if parts and parts[0].isdigit():
                scale = 1024 if len(parts) > 1 and parts[1] == "kB" else 1
                fields[name] = int(parts[0]) * scale
    return fields.get("MemTotal"), fields.get("MemAvailable")


def _inactive_file(stat_path: Path, v2: bool) -> int:
    """Reclaimable page-cache bytes (``inactive_file``, or v1's hierarchical
    ``total_inactive_file``) from a cgroup ``memory.stat`` at *stat_path*; 0
    when it cannot be read."""
    key = "inactive_file" if v2 else "total_inactive_file"
    try:
        text = stat_path.read_text(encoding="ascii", errors="replace")
    except OSError:
        return 0
    for line in text.splitlines():
        name, _, value = line.partition(" ")
        if name == key and value.strip().isdigit():
            return int(value)
    return 0


def _cgroup_memory(root: Path, proc_cgroup: Path) -> tuple[int | None, int | None]:
    """``(limit, room)`` in bytes for this process's cgroup memory
    controller (:func:`_cgroup_levels`): the smallest memory limit set on any
    level, and the smallest limit minus usage across those levels, where usage
    excludes reclaimable page cache (:func:`_inactive_file`) and an unreadable
    usage counts as 0. ``(None, None)`` when no level sets a limit; a v1 limit
    of :data:`_CGROUP_UNLIMITED` or more is no limit."""
    limit = room = None
    for d, v2 in _cgroup_levels(root, proc_cgroup):
        lim = _read_int(d / ("memory.max" if v2 else "memory.limit_in_bytes"))
        if lim is None or lim >= _CGROUP_UNLIMITED:
            continue
        usage = _read_int(d / ("memory.current" if v2 else "memory.usage_in_bytes")) or 0
        level_room = max(0, lim - max(0, usage - _inactive_file(d / "memory.stat", v2)))
        limit = lim if limit is None else min(limit, lim)
        room = level_room if room is None else min(room, level_room)
    return limit, room


def _cap_to_cgroup(total: int | None, available: int | None,
                   cgroup: tuple[int | None, int | None]) -> tuple[int | None, int | None]:
    """*total* and *available* capped by a cgroup ``(limit, room)``
    (:func:`_cgroup_memory`). Unchanged when *total* is None (an unknown
    reading stays unknown), when there is no limit, or when the limit is at or
    above *total*; otherwise the total becomes the limit and the available the
    smaller of *available* and *room* (*room* alone when *available* is None)."""
    limit, room = cgroup
    if total is None or limit is None or limit >= total:
        return total, available
    return limit, (room if available is None else min(available, room))


def _cgroup_swap_room(root: Path, proc_cgroup: Path) -> int | None:
    """Bytes of swap this process's cgroup may still use: the smallest swap
    allowance set on any level (v2 ``memory.swap.max``, v1 the memsw limit less
    the memory limit) minus its swap usage. None when no level limits swap."""
    room = None
    for d, v2 in _cgroup_levels(root, proc_cgroup):
        if v2:
            allowed = _read_int(d / "memory.swap.max")
            used = _read_int(d / "memory.swap.current") or 0
        else:
            memsw = _read_int(d / "memory.memsw.limit_in_bytes")
            mem = _read_int(d / "memory.limit_in_bytes")
            if memsw is None or mem is None or memsw >= _CGROUP_UNLIMITED:
                continue
            allowed = max(0, memsw - mem)
            used = max(0, (_read_int(d / "memory.memsw.usage_in_bytes") or 0)
                       - (_read_int(d / "memory.usage_in_bytes") or 0))
        if allowed is None or allowed >= _CGROUP_UNLIMITED:
            continue
        level = max(0, allowed - used)
        room = level if room is None else min(room, level)
    return room


def oom_kill_count(root: Path | None = None, proc_cgroup: Path | None = None) -> int | None:
    """How many processes the kernel's out-of-memory killer has killed in this
    process's own cgroup, from its ``memory.events`` (v2) or ``memory.oom_control``
    (v1) ``oom_kill`` line. None off Linux and when no such counter can be read.
    A count that rose across a worker's death says the kernel killed it."""
    if not sys.platform.startswith("linux"):
        return None
    root = _CGROUP_ROOT if root is None else root
    proc_cgroup = _PROC_SELF_CGROUP if proc_cgroup is None else proc_cgroup
    for d, v2 in _cgroup_levels(root, proc_cgroup):
        try:
            text = (d / ("memory.events" if v2 else "memory.oom_control")).read_text(
                encoding="ascii", errors="replace")
        except OSError:
            continue
        for line in text.splitlines():
            name, _, value = line.partition(" ")
            if name == "oom_kill" and value.strip().isdigit():
                return int(value)
        return None
    return None


def _cap_commit_to_cgroup(commit: int, total: int, swap_free: int,
                          cgroup: tuple[int | None, int | None],
                          swap_room: int | None) -> int:
    """*commit* (host available RAM plus free swap) capped by a cgroup
    ``(limit, room)`` (:func:`_cgroup_memory`) and its *swap_room*
    (:func:`_cgroup_swap_room`): the cgroup's room plus the smaller of the free
    swap and the swap the cgroup may still use. Unchanged when no limit is set
    or the limit is at or above *total*."""
    limit, room = cgroup
    if limit is None or room is None or limit >= total:
        return commit
    swap = swap_free if swap_room is None else min(swap_free, swap_room)
    return min(commit, room + swap)


def _vram_reading_trusted(info: dict, status) -> bool:
    """Whether a ``vram_capacity``/``vram_info`` reading's ``free`` may be shown as
    the board's CURRENT free VRAM. True only when the reading is BOTH:

      * fresh - ``status`` is GPU_PROBE_OK, i.e. a probe actually completed. A
        GPU_PROBE_TIMEOUT/BUSY reading is a served last-known-good value (possibly
        frozen from an earlier state), not a current measurement.
      * device-global - ``free_scope`` is FREE_SCOPE_DEVICE, i.e. it counts every
        process's VRAM. On Windows + an AMD ROCm/HIP torch build the driver query is
        blind to other processes (FREE_SCOPE_PROCESS); since every GGUF loads in an
        isolated worker the model's own VRAM is invisible there, so a process-scoped
        ``free`` overstates what is available.

    A stale or process-scoped reading shows total-only instead (board capacity is
    always true). Linux/NVIDIA tag every live reading FREE_SCOPE_DEVICE, so this
    never withholds there."""
    from localm.discover import FREE_SCOPE_DEVICE, GPU_PROBE_OK
    return (status == GPU_PROBE_OK
            and info.get("free_scope") == FREE_SCOPE_DEVICE
            and info.get("free") is not None)


# VRAM enumeration is throttled and single-flighted here, not inside
# list_gpus()/vram_capacity(), which carry no TTL cache of their own because
# switch_engine's eviction-wait loop needs a live reading.
_VRAM_REFRESH_INTERVAL_S = 10.0   # much longer than _GPU_UTIL_REFRESH_INTERVAL_S:
                                  # this probe is far more expensive and its answer
                                  # changes on the timescale of plugging in
                                  # hardware, not of a ~2.5s UI poll.

# A refresh asks list_gpus() (which starts a torch child process when torch is not
# imported here and no device list is kept) only when it must:
#   * _VRAM_TOPOLOGY_INTERVAL_S: the device list is re-read this often while a
#     torch-free source re-reads every device's used VRAM on each refresh. The
#     re-read asks list_gpus() to enumerate again (request_gpu_reenumeration);
#     list_gpus() otherwise answers from the device list it keeps.
#   * _VRAM_UNCOVERED_INTERVAL_S: used VRAM is re-read this often while no
#     torch-free source covers a device that reports free VRAM.
# Torch already imported in this process, or no completed reading yet, asks every
# refresh.
_VRAM_TOPOLOGY_INTERVAL_S = 300.0
_VRAM_UNCOVERED_INTERVAL_S = 60.0

_vram_lock = threading.Lock()
_vram_cond = threading.Condition(_vram_lock)   # notified when a probe lands
_vram_force_full = False                   # the next probe may not reuse a reading: set by
                                           # refresh_vram_now, consumed by _refresh_vram
_vram_claims = 0                           # probes started so far; never reset
_vram_probe_claim = 0                      # the claim number of the probe now in flight
_vram_last_claim = 0                       # the claim number of the probe behind _vram_last
_vram_inflight = False
_vram_probe_threads: set = set()    # probe threads started and not yet seen finished;
                                    # only :func:`_reset_vram_probe_cache` reads it.
_vram_last: dict | None = None      # last COMPLETED reading. May be {} (looked,
                                    # found nothing); None means no attempt has
                                    # landed yet. A FAILED attempt never writes here.
_vram_last_at: float | None = None  # monotonic time of the last COMPLETED attempt,
                                    # success or failure, so a persistently failing
                                    # probe is throttled too.
_vram_ready = threading.Event()     # set once, after the first completed attempt
                                    # lands; never cleared. Lets a one-shot caller
                                    # block for a real reading.
_vram_last_is_seed = False          # True while _vram_last is the torch-free first
                                    # reading from _quick_vram(), not a completed
                                    # vram_capacity() attempt.
_vram_probe_epoch = 0               # bumped by _reset_vram_probe_cache() to
                                    # retire an in-flight probe; read (never
                                    # assigned) by _vram_probe. See that
                                    # function and _reset_vram_probe_cache.
_vram_devices_shown: list | None = None  # the last_known_gpus() reading the meter
                                         # last took a figure from.
_vram_full_at: float | None = None  # monotonic time of the last list_gpus()-driven
                                    # reading that completed GPU_PROBE_OK; None
                                    # until one has, and again after one that did not.
_full_status = threading.local()    # .value: probe status of the calling thread's
                                    # last _compute_vram() reading.
_vram_good_at: float | None = None  # monotonic time of the last reading that had a total.
_VRAM_HOLD_S = 60.0                 # how long a reading that found nothing is answered
                                    # by the last one that had a total.


_VRAM_PROBE_JOIN_S = 30.0   # list_gpus() bounds a probe at 15 s (_GPU_PROBE_DEADLINE)


def _join_vram_probes() -> None:
    """Wait for the probe threads :func:`_vram` started (test hook only)."""
    with _vram_lock:
        threads = list(_vram_probe_threads)
    deadline = time.monotonic() + _VRAM_PROBE_JOIN_S
    for t in threads:
        t.join(max(0.0, deadline - time.monotonic()))
    with _vram_lock:
        _vram_probe_threads.difference_update(t for t in threads if not t.is_alive())
        alive = [t for t in threads if t.is_alive()]
    if alive:
        raise RuntimeError(
            f"the VRAM probe thread {alive[0].name!r} is still running "
            f"{_VRAM_PROBE_JOIN_S:.0f} s after its test ended")


def _reset_vram_probe_cache() -> None:
    """Test hook: drop the cached VRAM reading and in-flight flag, and retire
    any probe still in flight so a late write cannot land in a later test.

    Mirrors :func:`localm.discover._reset_gpu_probe_cache` for the identical
    hazard one layer up: :func:`_vram_probe` runs on an abandoned-not-cancelled
    background thread, so clearing the globals alone does not stop a slow
    unmocked probe from writing its reading afterwards. Bumping the epoch makes
    that write a no-op - see :func:`_vram_probe`.

    Also waits for every probe thread started so far to end (at most
    :data:`_VRAM_PROBE_JOIN_S`), so a test that started one cannot leave it
    running: a probe reads the config and so creates the data folder from the
    module-level paths, in whichever later test has patched them. Raises
    ``RuntimeError`` naming the thread when one is still running after that."""
    global _vram_last, _vram_last_at, _vram_inflight, _vram_probe_epoch
    global _vram_ready, _vram_last_is_seed, _vram_full_at, _vram_devices_shown
    global _vram_probe_claim, _vram_last_claim, _vram_force_full, _vram_good_at
    _join_vram_probes()
    with _vram_lock:
        _vram_force_full = False
        _vram_probe_claim = 0
        _vram_last_claim = 0
        _vram_full_at = None
        _vram_good_at = None
        _vram_devices_shown = None
        _vram_last = None
        _vram_last_is_seed = False
        _vram_last_at = None
        _vram_inflight = False
        _vram_probe_epoch += 1
        _vram_ready = threading.Event()


def _held_vram(previous: dict | None, good_at: float | None, computed: dict) -> dict | None:
    """*previous* (a reading with a ``vram`` section) when *computed* has none and
    *previous* is at most :data:`_VRAM_HOLD_S` old, else None. Past that age the
    figure is gone and the debug log says so once."""
    if (not sys.platform.startswith("linux") or computed.get("vram") or not previous
            or not previous.get("vram") or good_at is None):
        return None
    if time.monotonic() - good_at <= _VRAM_HOLD_S:
        return previous
    from localm.debuglog import logger
    logger.debug("_vram: no VRAM reading for %.0f s; the meter drops its figure",
                 time.monotonic() - good_at)
    return None


def _quick_vram() -> dict:
    """``{"total", "used", "percent"}`` from sources that never touch torch or
    the native runtime, or ``{}`` when they cannot give an unambiguous answer.

    On Linux: the drivers' own files (:func:`_quick_vram_linux`). On Windows: the display-adapter registry's total plus the ADL/PDH
    device-global used figure, accepted only when
    :func:`localm.gpu_usage.device_global_used_bytes` can pair them with that
    one adapter (exactly one AMD adapter, or exactly one WDDM instance). A box
    where the pairing is a guess answers ``{}`` and waits for the full probe.
    Costs well under a second even cold, against several seconds for the torch
    probe behind :func:`_compute_vram`."""
    if sys.platform.startswith("linux"):
        return _quick_vram_linux()
    if sys.platform != "win32":
        return {}
    from localm import discover, gpu_usage
    entry = discover._windows_largest_adapter_registry_entry()
    if not entry or not entry.get("total"):
        return {}
    used = gpu_usage.device_global_used_bytes([entry]).get(entry["index"])
    if used is None:
        return {}
    total = int(entry["total"])
    used = max(0, min(total, int(used)))
    return {"total": total, "used": used, "percent": round(used / total * 100, 1)}


def _quick_vram_linux() -> dict:
    """``{"total", "used"?, "percent"?}`` of the card :func:`localm.discover.vram_info`
    would pick, from the Linux drivers' own files (:mod:`localm.linux_gpus`), or
    ``{}`` when no card offers a VRAM total. Used and percent are present when
    the driver gives used VRAM."""
    from localm import discover, linux_gpus
    cards = linux_gpus.read_cards(nvml=discover._nvml_wanted(), load=False)
    if any(c.driver == linux_gpus.DRIVER_NVIDIA and not c.total for c in cards):
        return {}
    entries = discover._linux_driver_gpus(cards)
    if not entries:
        return {}
    info = discover._vram_info_from(entries, discover.GPU_PROBE_OK)
    total = info.get("total")
    if not total:
        return {}
    out: dict = {"total": int(total)}
    if info.get("free") is not None:
        used = max(0, int(total) - int(info["free"]))
        out["used"] = used
        out["percent"] = round(used / int(total) * 100, 1)
    return out


def _compute_vram() -> dict:
    """The actual vram_capacity() call and the dict-shaping around it, split
    out of :func:`_vram` so :func:`_vram_probe` can run it on a background
    thread. May raise - :func:`_vram_probe` is the exception boundary, the
    same split :func:`_gpu_util_probe`/``subprocess.run`` use below.

    ``used``/``percent`` are included ONLY when the free reading is trustworthy
    (see :func:`_vram_reading_trusted`); a stale or process-blind reading shows
    ``total`` alone.

    Joins a GPU probe already in flight (``wait_for_inflight``) instead of
    taking its instant BUSY answer: this runs on its own thread, and a BUSY
    reading is never trusted, so the figure would drop to ``total`` alone for a
    whole refresh interval whenever another caller held the probe first.

    Always takes a fresh list_gpus() reading; :func:`_refresh_vram` decides when
    that is needed. Leaves the reading's probe status in ``_full_status.value``
    on the calling thread."""
    from localm.discover import vram_capacity
    info, status = vram_capacity(return_status=True, wait_for_inflight=True)
    _full_status.value = status
    if not info.get("total"):
        from localm.discover import _driver_numbered, _vram_info_from, last_known_gpus
        gpus = last_known_gpus()
        if _driver_numbered(gpus):
            info = _vram_info_from(gpus, status, {})
    return _shape_vram(info, status)


def _shape_vram(info: dict, status, devices: list | None = None) -> dict:
    """The meter's ``{"vram": {...}}`` for a ``vram_capacity`` answer *info*
    taken with probe *status*, or ``{}`` when it has no total.

    *devices* is the per-device reading *info* was built from; None reads
    ``last_known_gpus()`` and, when that is empty, the native runtime's device
    list."""
    from localm.discover import FREE_SCOPE_DEVICE as _FREE_SCOPE_DEVICE
    from localm.discover import last_known_gpus
    total = info.get("total")
    if not total:
        return {}
    vram: dict = {"total": int(total)}
    trusted = _vram_reading_trusted(info, status)
    if trusted:
        used = max(0, int(total) - int(info["free"]))
        vram["used"] = used
        vram["percent"] = round(used / int(total) * 100, 1)

    # PER-DEVICE breakdown. The aggregate above does not describe one card on a
    # multi-GPU board: with a gpu_split_indices configured it SUMS the split
    # devices, and with no split it falls back to vram_info(), the single MAIN GPU.
    #
    # No extra probes: this reads the reading vram_capacity() just took (see
    # last_known_gpus). It runs on the single-flighted background thread of
    # _vram_probe, throttled to _VRAM_REFRESH_INTERVAL_S.
    #
    # The SAME trust gate applies per device: a process-scoped or stale reading
    # overstates free, so those devices report total only.
    try:
        # last_known_gpus(), not list_gpus(): vram_capacity() above has just driven
        # a probe, and list_gpus has no TTL cache, so calling it here would probe
        # again (and can spawn a torch subprocess) for data already produced.
        #
        # Source order matters. last_known_gpus() comes from list_gpus(), which
        # enumerates only via torch.cuda or nvidia-smi and never calls the Vulkan
        # loader, so it cannot see a device visible only through Vulkan.
        # The ggml runtime's own registry sees whatever backend is loaded, Vulkan
        # included; it is the fallback, read through the crash-isolated probe
        # daemon so the native runtime is never loaded into this process. None
        # means the registry could not be read this call: no breakdown.
        raw = devices if devices is not None else last_known_gpus()
        if not raw:
            try:
                from localm.discover import _apply_device_global_free
                from localm.inference.backends.llamacpp._loader import (
                    gpu_devices_isolated)
                raw = list(gpu_devices_isolated() or [])
                # The registry returns a raw driver `free` with no free_scope tag,
                # and on Windows with AMD that counts only this process's
                # allocations. _apply_device_global_free corrects it and tags the
                # scope, so the per-card gate below has something true to read.
                _apply_device_global_free(raw)
            except Exception:
                raw = []
        devices = []
        for g in raw:
            t = g.get("total")
            if not t:
                continue
            d = {"index": g.get("index"), "total": int(t)}
            if g.get("name"):
                d["name"] = g["name"]
            # Both halves are required:
            #   `trusted`  - the reading is fresh, i.e. a probe completed rather
            #                than a last-known-good value being served. Board-wide.
            #   free_scope - whether THIS card's free counts every process. Per
            #                device; a device list from the native registry never
            #                went through vram_capacity at all.
            if (g.get("free") is not None and trusted
                    and g.get("free_scope") == _FREE_SCOPE_DEVICE):
                u = max(0, int(t) - int(g["free"]))
                d["used"] = u
                d["percent"] = round(u / int(t) * 100, 1)
            load = _card_load(g.get("pci_bus_id"))
            if load is not None:
                d["gpu_percent"] = load
            devices.append(d)
        devices.extend(_cards_not_listed(raw))
        # Only worth sending when it says something the aggregate does not.
        if len(devices) > 1:
            vram["devices"] = devices
    except Exception as e:
        # The per-device breakdown never costs the aggregate, which was already
        # computed above. Its failure shows as a missing breakdown.
        from localm.debuglog import logger
        logger.debug("_vram: per-device breakdown unavailable: %s", e)
    return {"vram": vram}


def _cards_not_listed(listed: list) -> list:
    """Rows for the Linux graphics cards that *listed* (``discover.list_gpus`` entries) leaves
    out, as one of another maker is, by PCI address: no ``index``, the ``label`` (the maker, with a
    number when several are of the same, "GPU" when it is not known), the name, memory and load
    from the driver's files. [] when an entry of *listed* has no PCI bus number. Never raises."""
    if not sys.platform.startswith("linux") or not listed:
        return []
    known = {g.get("pci_bus_id") for g in listed}
    if not all(isinstance(bus, int) for bus in known):
        return []
    from localm import discover, linux_gpus
    cards = linux_gpus.read_cards(nvml=discover._nvml_wanted(), load=False)
    left = [(linux_gpus.maker(c.vendor), g) for c in sorted(cards, key=lambda c: c.address)
            for g in discover._linux_driver_gpus([c])
            if g.get("integrated") is not True and g["pci_bus_id"] not in known]
    makers = [m for m, _g in left]
    rows = []
    for at, (made_by, g) in enumerate(left):
        number = f" {makers[:at + 1].count(made_by)}" if made_by and makers.count(made_by) > 1 else ""
        row = {"index": None, "label": f"{made_by or 'GPU'}{number}", "name": g["name"], "total": g["total"]}
        if "free" in g:
            row["used"] = g["total"] - g["free"]
            row["percent"] = round(row["used"] / g["total"] * 100, 1)
        load = _card_load(g["pci_bus_id"])
        if load is not None:
            row["gpu_percent"] = load
        rows.append(row)
    return rows


def _nvidia_smi_used_by_bus() -> dict[int, tuple[int, int]]:
    """:func:`localm.discover.nvidia_smi_used_by_bus`: every board nvidia-smi
    lists, by PCI bus, as ``(total_bytes, used_bytes)``."""
    from localm.discover import nvidia_smi_used_by_bus
    return nvidia_smi_used_by_bus()


def _fresh_device_readings(devices: list) -> list | None:
    """:func:`localm.discover.fresh_device_readings` of *devices*, with
    nvidia-smi read through :func:`_nvidia_smi_used_by_bus`."""
    from localm.discover import fresh_device_readings
    return fresh_device_readings(devices, nvidia_smi=_nvidia_smi_used_by_bus)


def _cheap_vram(fresh: list) -> dict:
    """:func:`_compute_vram`'s reading for the device list *fresh*
    (:func:`_fresh_device_readings`), with no list_gpus() probe: the split,
    main-GPU and multi-GPU rules of ``vram_capacity`` apply to *fresh* as they
    would to a probe's answer."""
    from localm import discover
    state = discover.new_shared_gpu_reading()
    state["gpus"] = fresh
    info, status = discover.using_shared_gpu_reading(
        state, discover.vram_capacity, return_status=True, wait_for_inflight=True)
    return _shape_vram(info, status, fresh)


def _refresh_vram() -> tuple[dict | None, str | None]:
    """``(reading, full_status)`` for one refresh of the meter.

    A list_gpus() reading (:func:`_compute_vram`; ``full_status`` is its probe
    status, None when :func:`_compute_vram` did not record one) is taken when
    none has completed OK yet, when torch is already imported in this process, or
    when the last one is older than the interval that applies:
    :data:`_VRAM_TOPOLOGY_INTERVAL_S` while :func:`_fresh_device_readings`
    re-reads every device (or there is no device),
    :data:`_VRAM_UNCOVERED_INTERVAL_S` while it cannot. At the topology interval
    the list_gpus() reading enumerates the devices again
    (``discover.request_gpu_reenumeration``). Otherwise ``full_status``
    is None and the reading is :func:`_cheap_vram` of the re-read devices (for
    no device: the rest of ``vram_capacity`` that needs no torch, i.e. the
    Windows registry total with its ADL/PDH figure and the native runtime's
    registry). When they cannot be re-read it is :func:`_cheap_vram` of the
    device list itself if another caller's probe changed that list since the
    meter last read it, else None (keep the reading already cached).

    The device list is ``last_known_gpus()``, so a probe any other caller took
    is picked up at once. May raise; :func:`_vram_probe` is the boundary."""
    global _vram_devices_shown, _vram_force_full
    from localm import discover

    def _full() -> tuple[dict | None, str | None]:
        global _vram_devices_shown
        _full_status.value = None
        reading = _compute_vram()
        _vram_devices_shown = discover.last_known_gpus()
        return reading, _full_status.value

    with _vram_lock:
        full_at = _vram_full_at
        forced = _vram_force_full
        _vram_force_full = False
    if full_at is None or discover._torch_is_resident():
        return _full()
    age = time.monotonic() - full_at
    devices = discover.last_known_gpus()
    fresh = _fresh_device_readings(devices) if devices else []
    limit = (_VRAM_UNCOVERED_INTERVAL_S if fresh is None
             else _VRAM_TOPOLOGY_INTERVAL_S)
    if age >= limit:
        if fresh is not None:
            discover.request_gpu_reenumeration()
        return _full()
    if fresh is None:
        if forced:
            return _full()
        if devices == _vram_devices_shown:
            return None, None
        _vram_devices_shown = devices
        return _cheap_vram(devices) or None, None
    return _cheap_vram(fresh) or None, None


def _vram_probe(my_epoch: int) -> None:
    """The actual (blocking) vram_capacity() call, which drives list_gpus()'s
    out-of-process torch probe, or the torch-free re-read of a known device list
    (:func:`_refresh_vram`). Runs on its OWN single-flighted daemon thread,
    started by :func:`_vram` - never call this directly.

    On a genuine exception the cache is left UNTOUCHED, never overwritten with
    an empty reading: an error is "could not look", not "confirmed nothing
    there". list_gpus' own TIMEOUT/BUSY/INCONCLUSIVE statuses are NOT this case
    - vram_capacity() already degrades those to a total-only or last-known-good
    dict via :func:`_vram_reading_trusted`, so a clean return here, whatever its
    status, IS a completed attempt worth caching. The refresh-window timer
    advances on a raised exception too, so a persistently erroring probe backs
    off at the same cadence as a healthy one.

    list_gpus()'s own deadline bounds this call so it can never HANG - but
    bounded is not fast, and a cold or contended probe can still land well
    after its caller has moved on. *my_epoch* is the :data:`_vram_probe_epoch`
    this probe claimed when :func:`_vram` started it; a mismatch at write time
    means :func:`_reset_vram_probe_cache` retired it in the meantime, so its
    reading is discarded instead of racing whatever probe holds the slot now."""
    global _vram_inflight, _vram_last, _vram_last_at, _vram_last_is_seed
    global _vram_full_at, _vram_last_claim, _vram_good_at
    with _vram_lock:
        first_ever = _vram_last is None
    if first_ever:
        try:
            quick = _quick_vram()
        except Exception as e:
            quick = {}
            from localm.debuglog import logger
            logger.debug("_vram: quick first reading unavailable: %s", e)
        if quick:
            with _vram_lock:
                if _vram_probe_epoch == my_epoch and _vram_last is None:
                    _vram_last = {"vram": quick}
                    _vram_last_is_seed = True
                    _vram_good_at = time.monotonic()
    computed = None
    full_status = None
    try:
        computed, full_status = _refresh_vram()
    except Exception as e:
        from localm.debuglog import logger
        logger.debug("_vram: probe raised unexpectedly: %s", e)
    with _vram_lock:
        if _vram_probe_epoch != my_epoch:
            from localm.debuglog import logger
            logger.debug("_vram: discarding probe result from retired epoch "
                         "%s (current %s)", my_epoch, _vram_probe_epoch)
            return
        if full_status is not None:
            from localm.discover import GPU_PROBE_OK
            _vram_full_at = time.monotonic() if full_status == GPU_PROBE_OK else None
        if computed and computed.get("vram"):
            _vram_last = computed
            _vram_last_is_seed = False
        elif _vram_last_is_seed:
            # The seed stood in for the first full reading and that attempt
            # failed or found nothing: keep the total (a hardware fact), drop
            # the used figure that nothing is refreshing any more.
            _vram_last = {"vram": {"total": _vram_last["vram"]["total"]}}
            _vram_last_is_seed = False
        elif computed is not None:
            held = _held_vram(_vram_last, _vram_good_at, computed)
            _vram_last = held if held is not None else computed
        if computed and computed.get("vram"):
            _vram_good_at = time.monotonic()
        _vram_last_at = time.monotonic()
        _vram_last_claim = _vram_probe_claim
        _vram_inflight = False
        _vram_cond.notify_all()
    _vram_ready.set()


def _vram(wait_first: bool = False) -> dict:
    """{"vram": {"used"?, "total", "percent"?}} - combined across a configured
    multi-GPU split, else the single main GPU, or {} when unmeasurable or
    before the first reading has landed.

    NEVER blocks the calling (poll) thread on the underlying torch/nvidia-smi
    probe: the actual vram_capacity() call runs single-flighted on its own
    background thread (:func:`_vram_probe`), throttled to at most once per
    :data:`_VRAM_REFRESH_INTERVAL_S` (most refreshes re-read used VRAM without
    a list_gpus() probe, see :func:`_refresh_vram`), and this function always
    returns immediately with the last completed reading - omitting the section (never
    fabricating one) until a reading has landed.

    *wait_first*: for a ONE-SHOT caller that will never poll again to pick up
    a reading that lands later (e.g. the MCP system_stats tool, unlike the
    GUI's repeating ~2.5s poll) - when no reading has ever landed AND a probe
    is genuinely in flight, block for up to the underlying probe's own
    cold-init-tolerant deadline instead of omitting VRAM. Default False keeps
    the non-blocking contract for every repeating-poll caller."""
    global _vram_inflight, _vram_claims, _vram_probe_claim
    now = time.monotonic()
    start_probe = False
    my_epoch = 0
    with _vram_lock:
        stale = (_vram_last_at is None
                 or now - _vram_last_at >= _VRAM_REFRESH_INTERVAL_S)
        probe_running = _vram_inflight
        if stale and not _vram_inflight:
            _vram_inflight = True
            _vram_claims += 1
            _vram_probe_claim = _vram_claims
            start_probe = True
            my_epoch = _vram_probe_epoch
        last = _vram_last
    if start_probe:
        try:
            probe = threading.Thread(target=_vram_probe, args=(my_epoch,),
                                     name="localm-vram-probe", daemon=True)
            with _vram_lock:
                _vram_probe_threads.difference_update(
                    [t for t in _vram_probe_threads if not t.is_alive()])
                _vram_probe_threads.add(probe)
            try:
                probe.start()
            except BaseException:
                with _vram_lock:
                    _vram_probe_threads.discard(probe)
                raise
            probe_running = True
        except Exception as e:
            # Could not spawn the probe thread: clear the in-flight guard so a
            # later call can retry.
            from localm.debuglog import logger
            logger.debug("_vram: could not start probe thread: %s", e)
            with _vram_lock:
                _vram_inflight = False
    if last is None and wait_first and probe_running:
        # Only wait when a probe is genuinely running: if the thread spawn failed,
        # nothing will ever set _vram_ready.
        from localm.discover import _GPU_PROBE_DEADLINE
        if _vram_ready.wait(timeout=_GPU_PROBE_DEADLINE + 1.0):
            with _vram_lock:
                last = _vram_last
    return last if last is not None else {}


def refresh_vram_now(timeout: float = 3.0) -> bool:
    """Take a VRAM reading now instead of waiting out ``_VRAM_REFRESH_INTERVAL_S``.

    Blocks the calling thread, so call it off the event loop. A probe already
    in flight began before this call and so may predate the change that
    prompted it; its reading is not counted, and a second probe is started when
    it lands. Returns True once a probe that began after this call has landed
    (whatever it found), False when *timeout* seconds pass first - the last
    completed reading then stays in place and the probe keeps running."""
    global _vram_last_at, _vram_force_full
    deadline = time.monotonic() + max(0.0, timeout)
    with _vram_lock:
        claimed_before = _vram_claims

    def landed() -> bool:
        return _vram_last_claim > claimed_before

    while True:
        with _vram_cond:
            if landed():
                return True
            if not _vram_inflight:
                _vram_last_at = None
                _vram_force_full = True
        _vram()
        with _vram_cond:
            if landed():
                return True
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return False
            _vram_cond.wait(remaining)


def fresh_stats(*, timeout: float = 3.0) -> dict:
    """:func:`system_stats` with the VRAM reading taken now
    (:func:`refresh_vram_now`). Blocks up to *timeout* for it; when it does not
    land in time the VRAM section is the last completed reading."""
    refresh_vram_now(timeout)
    return system_stats()


_GPU_UTIL_REFRESH_INTERVAL_S = 2.0    # do not re-probe more often than the GUI polls

_gpu_util_lock = threading.Lock()
_gpu_util_inflight = False
_gpu_util_last: float | None = None      # last successfully read percent
_gpu_util_last_at: float | None = None   # monotonic time of the last COMPLETED
                                         # attempt, success or failure, so a
                                         # no-nvidia-smi box is throttled too
_gpu_util_good_at: float | None = None   # monotonic time of the last reading that had a figure
_gpu_busy_by_bus: dict = {}              # PCI bus number -> load percent of that card
_gpu_util_drop_told = False                # the debug line about a dropped figure was written
_GPU_UTIL_HOLD_S = 60.0                  # Linux: how long the last figure stands when the
                                         # source stops answering


def _linux_gpu_load(inside: bool) -> tuple:
    """``(busiest card's load or None, {bus number: load})`` of the Linux cards,
    from the drivers' own files (:mod:`localm.linux_gpus`). With *inside* False the graphics
    inside the processor are left out of the first part. Never raises."""
    try:
        from localm import discover, linux_gpus
        cards = linux_gpus.read_cards(nvml=discover._nvml_wanted(), memory=False, kind=not inside)
        return linux_gpus.whole_machine_load(cards, inside=inside), linux_gpus.card_loads(cards)
    except Exception as e:
        from localm.debuglog import logger
        logger.debug("_gpu_util: the Linux driver files could not be read (%s: %s)",
                     type(e).__name__, e)
        return None, {}


def _card_load(bus) -> float | None:
    """The load percent of the card on PCI bus number *bus* from the last reading
    (nvidia-smi, on Linux also the drivers' files), or None."""
    if not isinstance(bus, int) or isinstance(bus, bool):
        return None
    with _gpu_util_lock:
        fresh = (_gpu_util_good_at is not None
                 and time.monotonic() - _gpu_util_good_at <= _GPU_UTIL_HOLD_S)
        return _gpu_busy_by_bus.get(bus) if fresh else None


def _gpu_util_current() -> float | None:
    """The last GPU load figure. On Linux a figure older than
    :data:`_GPU_UTIL_HOLD_S` is dropped (and the debug log says so once)."""
    with _gpu_util_lock:
        last, good_at = _gpu_util_last, _gpu_util_good_at
    if last is None or not sys.platform.startswith("linux") or good_at is None:
        return last
    if time.monotonic() - good_at <= _GPU_UTIL_HOLD_S:
        return last
    from localm.debuglog import logger
    global _gpu_util_drop_told
    if not _gpu_util_drop_told:
        _gpu_util_drop_told = True
        logger.debug("_gpu_util: no GPU load reading for %.0f s; the meter drops its figure",
                     time.monotonic() - good_at)
    return None


def _nvidia_loads(text: str) -> tuple:
    """``(the load of every card, {bus number: load})`` from nvidia-smi's lines
    ``pci.bus_id, utilization.gpu``. A line without a figure is left out, and a bus number
    two cards share is in the first part only."""
    from localm.discover import _pci_bus_number
    loads, by_bus, shared = [], {}, set()
    for line in text.strip().splitlines():
        address, _, figure = line.rpartition(",")
        try:
            load = round(float(figure.strip()), 1)
        except ValueError:
            continue
        loads.append(load)
        bus = _pci_bus_number(address)
        if bus is not None:
            shared.update({bus} & by_bus.keys())
            by_bus[bus] = load
    return loads, {bus: load for bus, load in by_bus.items() if bus not in shared}


def _gpu_util_probe() -> None:
    """The actual (blocking) nvidia-smi call. Runs on its OWN daemon thread,
    started single-flighted by :func:`_gpu_util` - never call this directly,
    it can take up to its subprocess timeout on a slow/wedged driver.

    KNOWN RESIDUAL RISK, not guarded: CPython's ``subprocess.run(..., timeout=N)``
    on Windows, after a ``TimeoutExpired``, calls ``process.kill()`` then calls
    ``communicate()`` a SECOND time with NO timeout to drain the killed process's
    pipes (``Lib/subprocess.py``'s ``run()``, the ``if _mswindows:`` branch). If a
    killed nvidia-smi's pipes never close, that second call - and this whole
    thread - can hang past the stated 4s indefinitely, leaving
    ``_gpu_util_inflight`` stuck True forever. The reading then freezes at its
    last value; nothing user-facing blocks."""
    global _gpu_util_inflight, _gpu_util_last, _gpu_util_last_at, _gpu_util_good_at
    global _gpu_busy_by_bus, _gpu_util_drop_told
    import subprocess
    from localm import sysprog
    every, loads = [], None
    try:
        p = subprocess.run(
            [sysprog.require("nvidia-smi"), "--query-gpu=pci.bus_id,utilization.gpu",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=4,
        )
        if p.returncode == 0 and p.stdout.strip():
            every, loads = _nvidia_loads(p.stdout)
    except Exception:
        pass
    if sys.platform.startswith("linux"):
        driver_pct, driver_loads = _linux_gpu_load(inside=not every)
        loads = {**driver_loads, **(loads or {})}
        if driver_pct is not None:
            every.append(driver_pct)
    pct = max(every, default=None)
    with _gpu_util_lock:
        if pct is not None:
            _gpu_util_last = pct
            _gpu_util_good_at = time.monotonic()
            _gpu_util_drop_told = False
        if loads is not None:
            _gpu_busy_by_bus = loads
        _gpu_util_last_at = time.monotonic()
        _gpu_util_inflight = False


def _gpu_util() -> dict:
    """{"gpu": {"percent": N}}, the load of the busiest card, via nvidia-smi (NVIDIA)
    and on Linux also the drivers' own files (:mod:`localm.linux_gpus`), or {}
    on any other box or before the first reading has landed.

    The non-NVIDIA path is PER VENDOR, not one shared counter. Source order:
    nvidia-smi where it exists, then ADL's own whole-GPU activity sensor on AMD,
    then the vendor-neutral WDDM counter for everything else.

    The AMD branch is required because the vendor-neutral counter is blind to the
    workload localm itself creates: ROCm/HIP compute appears on no WDDM engine, so
    that counter can report another process's video encoder as GPU load while the
    card is saturated. Every figure this returns is WHOLE-GPU - all work on the
    board, whichever process caused it - never localm's own share.

    NEVER blocks the calling (poll) thread on nvidia-smi: the subprocess call
    runs single-flighted on its own daemon thread (:func:`_gpu_util_probe`),
    and this function always returns immediately with the last completed
    reading, omitting the field (never fabricating 0%) until one has landed."""
    global _gpu_util_inflight
    now = time.monotonic()
    start_probe = False
    with _gpu_util_lock:
        stale = (_gpu_util_last_at is None
                 or now - _gpu_util_last_at >= _GPU_UTIL_REFRESH_INTERVAL_S)
        if stale and not _gpu_util_inflight:
            _gpu_util_inflight = True
            start_probe = True
    last = _gpu_util_current()
    if start_probe:
        try:
            threading.Thread(target=_gpu_util_probe, name="localm-gpu-util-probe",
                              daemon=True).start()
        except Exception as e:
            # Could not spawn the probe thread: clear _gpu_util_inflight here so a
            # later call can retry. No epoch gate is needed - Thread.start() itself
            # raised, so no thread exists that could write a late reading.
            from localm.debuglog import logger
            logger.debug("_gpu_util: could not start probe thread: %s", e)
            with _gpu_util_lock:
                _gpu_util_inflight = False
    if last is None:
        # Vendor-neutral WDDM fallback: works on AMD and Intel, and on NVIDIA when
        # nvidia-smi is absent. Reads the busiest engine on the main GPU's adapter
        # via a persistent PDH query. Returns {} on its first call, since a rate
        # counter has nothing to rate against yet.
        #
        # ADL is tried first on AMD: the WDDM fold does not track that card's
        # actual load and can report an unrelated process's video encoder instead.
        # It is unreliable there, not dead, so it stays as the fallback.
        try:
            from localm.gpu_usage import amd_whole_gpu_activity
            amd = amd_whole_gpu_activity()
            if amd is not None:
                return {"gpu": {"percent": amd}}
        except Exception as e:
            from localm.debuglog import logger
            logger.debug("_gpu_util: ADL utilisation unavailable: %s", e)
        try:
            from localm.gpu_usage import adapter_utilisation
            per_adapter = adapter_utilisation()
            if per_adapter:
                # Non-AMD Windows boards, where there is no ADL and this is the
                # only device-global source, and the fallback when ADL refuses.
                #
                # No LUID->device mapping is attempted: the payload carries one
                # system-wide gpu.percent, and the LUID carries no device identity.
                # The per-card breakdown keys off the device list instead.
                #
                # This is the busiest ENGINE TYPE, so it under-reports compute a
                # vendor does not publish through the WDDM counters and can be
                # carried by an unrelated process's engine.
                return {"gpu": {"percent": max(per_adapter.values())}}
        except Exception as e:
            from localm.debuglog import logger
            logger.debug("_gpu_util: WDDM utilisation unavailable: %s", e)
        return {}

    return {"gpu": {"percent": last}}


def system_stats(*, wait_first_vram: bool = False) -> dict:
    """Combined live stats; any unmeasurable section is simply absent.

    *wait_first_vram*: pass True only for a one-shot caller that will not
    poll again (see :func:`_vram`'s ``wait_first``) - blocks up to the GPU
    probe's own deadline so a cold first call gets a real VRAM reading
    instead of omitting it. The GUI's repeating status-bar poll must never
    pass this: it self-heals within one refresh window, and blocking it would
    stall the plugin executor."""
    out: dict = {}
    out.update(_cpu_ram())
    out.update(_vram(wait_first=wait_first_vram))
    out.update(_gpu_util())
    out.update(_conversion())
    return out


def _conversion() -> dict:
    """``{"converting": {"model", "pct"}}`` while this process converts a model
    file, else empty."""
    module = sys.modules.get("localm.model_manager.gguf_repack")
    running = module.current_conversion() if module is not None else None
    return {"converting": running} if running else {}


STATS_REPLY_BUDGET_S = 1.5   # longest the stats route waits for system_stats() before
                             # answering from cached_stats() instead.


def cached_stats() -> dict:
    """The stats that need no probe: CPU and RAM read now (cheap system calls,
    no thread and no GPU driver), plus the last completed VRAM and GPU-load
    readings. Never blocks, never starts a thread, never raises. What the stats
    route serves when :func:`system_stats` does not return within
    :data:`STATS_REPLY_BUDGET_S`."""
    out: dict = {}
    try:
        out.update(_cpu_ram())
    except Exception:
        pass
    last = _vram_last
    if last:
        out.update(last)
    util = _gpu_util_current()
    if util is not None:
        out["gpu"] = {"percent": util}
    out.update(_conversion())
    return out


def prewarm() -> None:
    """Take the first CPU baseline and start the first VRAM and GPU-load
    probes, so the first status-bar poll after startup finds readings instead
    of starting them. Never raises."""
    for fn in (_cpu_ram, _vram, _gpu_util):
        try:
            fn()
        except Exception as e:
            from localm.debuglog import logger
            logger.debug("sysstats.prewarm: %s failed: %s", fn.__name__, e)


# VRAM footprint estimate -------------------------------------------------- #
# The overhead term comes from localm.vram. The KV-cache term prefers the exact
# per-token cost read from the model's GGUF header and falls back to
# GgufBackend._bytes_per_token's size-class rule when no header could be read.
# Approximate: callers should label it an estimate.
from localm.vram import VRAM_ESTIMATE_OVERHEAD_BYTES as _VRAM_OVERHEAD_BYTES


def estimate_vram(model_bytes: int, n_ctx: int,
                  n_gpu_layers: int = 99, n_layers: int | None = None,
                  kv_bytes_per_token: int = 0, moe_pinned_bytes: int = 0,
                  input_layer_bytes: int = 0, keeps_kv: bool = True,
                  kv_cache_type: str | None = None) -> dict:
    """Rough VRAM footprint (bytes) to load a GGUF model at *n_ctx* with
    *n_gpu_layers* offloaded. Returns a breakdown {weights, kv_cache, overhead,
    needed} so the UI can show where the memory goes. A model/ctx of 0 yields 0
    needed (nothing to load).

    *kv_bytes_per_token*, when > 0, is the exact per-token KV cost the caller
    read from the model's GGUF header via gguf_kv_bytes_per_token(path) - this
    function only ever sees a raw byte count, not a path, so it cannot read the
    header itself (the /api/vram-estimate route does that read off the event
    loop and passes the result in). 0 means no header reading was possible
    (missing file, unreadable header, or an unresolved attention shape); this
    then falls back to the size-class heuristic by calling
    GgufBackend._bytes_per_token, the same one VramSizingMixin._kv_bytes_per_token
    falls back to post-load.

    *moe_pinned_bytes*, when > 0, is the caller's own read of
    gguf_moe_pinned_expert_bytes(path, n_cpu_moe) - the exact byte count of
    routed-expert tensors an n_cpu_moe load pins to system RAM instead of
    VRAM (see llamacpp/_sizing.py's VramSizingMixin._effective_model_bytes_for_vram,
    which applies the identical discount to the preflight that decides whether
    a load is even attempted). Same "0 means no signal, do nothing" contract as
    kv_bytes_per_token - this function cannot read a header itself.

    *input_layer_bytes*, when > 0, is the caller's own read of
    gguf_input_layer_bytes(path) - the exact byte count of the input-layer
    tensors (token_embd and its siblings) llama.cpp keeps on the CPU for
    every load, not only an n_cpu_moe one. Same contract and same mirrored
    function as moe_pinned_bytes above; applied first, unconditionally.

    *kv_bytes_per_token* is the f16 cost; *kv_cache_type* (a
    ``localm.kv_cache.KV_CACHE_TYPES`` value, None for f16) rescales it, and the
    size-class fallback, to the type the KV cache is stored in. Raises
    ValueError for a *kv_cache_type* that is not a known type.

    *keeps_kv* False (a diffusion language model, which llama.cpp gives no KV
    cache) charges no KV cache at all. Otherwise the KV cache is charged for the
    same share of layers as the weights: a CPU layer keeps its KV cache in
    system RAM."""
    model_bytes = max(0, int(model_bytes or 0))
    n_ctx = max(0, int(n_ctx or 0))
    # The input-layer share never touches VRAM for any load, dense or MoE -
    # applied first and unconditionally, mirroring
    # _effective_model_bytes_for_vram's ordering.
    model_bytes = max(0, model_bytes - max(0, int(input_layer_bytes or 0)))
    # The MoE-pinned share never touches VRAM regardless of n_gpu_layers - it
    # is subtracted from the file's total BEFORE the GPU-offload fraction
    # below is applied, mirroring _effective_model_bytes_for_vram's ordering.
    model_bytes = max(0, model_bytes - max(0, int(moe_pinned_bytes or 0)))
    # Fraction of the weights placed on the GPU. Without the model's true layer
    # count, treat >= 99 (the "all" sentinel) as full; otherwise scale linearly.
    if n_gpu_layers is None or n_gpu_layers < 0:
        frac = 1.0
    elif n_layers and n_layers > 0:
        frac = min(1.0, n_gpu_layers / n_layers)
    else:
        frac = 1.0 if n_gpu_layers >= 99 else min(1.0, n_gpu_layers / 99)
    weights = int(model_bytes * frac)
    # KV cache grows with context; bytes-per-token is the model's real
    # attention shape when the caller could read it, else the size-class guess.
    if not keeps_kv:
        bytes_per_token = 0
    elif kv_bytes_per_token > 0:
        bytes_per_token = kv_bytes_per_token
    else:
        from localm.inference.backends.gguf import GgufBackend
        bytes_per_token = GgufBackend._bytes_per_token(model_bytes)
    from localm.kv_cache import kv_bytes_for_type
    bytes_per_token = kv_bytes_for_type(bytes_per_token, kv_cache_type)
    kv_cache = int(n_ctx * bytes_per_token * frac)
    overhead = _VRAM_OVERHEAD_BYTES if (weights or kv_cache) else 0
    return {"weights": weights, "kv_cache": kv_cache, "overhead": overhead,
            "needed": weights + kv_cache + overhead}
