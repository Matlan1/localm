# SPDX-License-Identifier: AGPL-3.0-or-later
"""Release the pages a memory-mapped model load read from this process's
working set on Windows."""

from __future__ import annotations

import os
import re
import sys
from typing import Iterable, Optional

_SPLIT_RE = re.compile(r"^(?P<stem>.+)-(?P<part>\d{5})-of-(?P<count>\d{5})\.gguf$", re.IGNORECASE)


def _private_working_set() -> Optional[tuple[int, int]]:
    """``(working set, private working set)`` of this process in bytes from
    ``K32GetProcessMemoryInfo`` with ``PROCESS_MEMORY_COUNTERS_EX2``; None on
    other platforms than Windows, when the call fails or leaves the private working set at 0 (a Windows that does
    not fill that structure)."""
    if sys.platform != "win32":
        return None
    import ctypes
    from ctypes import wintypes

    class _Counters(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t),
                    ("PrivateUsage", ctypes.c_size_t), ("PrivateWorkingSetSize", ctypes.c_size_t),
                    ("SharedCommitUsage", ctypes.c_ulonglong)]

    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.GetCurrentProcess.restype = wintypes.HANDLE
    k32.K32GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD]
    k32.K32GetProcessMemoryInfo.restype = wintypes.BOOL
    counters = _Counters()
    counters.cb = ctypes.sizeof(counters)
    if not k32.K32GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(counters),
                                       counters.cb):
        return None
    if counters.PrivateWorkingSetSize <= 0:
        return None
    return int(counters.WorkingSetSize), int(counters.PrivateWorkingSetSize)


def file_backed_resident_bytes() -> Optional[int]:
    """Bytes of this process's working set that are not private, the pages of
    mapped files: on Windows the working set less the private working set
    (``K32GetProcessMemoryInfo``, else the unique set size of
    ``psutil.Process().memory_full_info``), on Linux ``RssFile`` of
    ``/proc/self/status``; None on other platforms and when it cannot be read
    (logged at DEBUG)."""
    try:
        if sys.platform == "win32":
            sets = _private_working_set()
            if sets is not None:
                return max(0, sets[0] - sets[1])
            import psutil
            info = psutil.Process().memory_full_info()
            return max(0, int(info.rss) - int(info.uss))
        if sys.platform.startswith("linux"):
            with open("/proc/self/status", encoding="ascii") as status:
                for line in status:
                    if line.startswith("RssFile:"):
                        return int(line.split()[1]) * 1024
        return None
    except Exception as exc:
        from localm.debuglog import logger
        logger.debug("mapped pages: the file-backed working set was not read (%s)",
                     type(exc).__name__)
        return None


_ODD_BYTE = bytes(i & 1 for i in range(256))


def resident_bytes_of(names: Iterable[str]) -> Optional[int]:
    """Bytes of this process's working set that are pages of a mapped file
    whose base name is in *names* (lower case): on Windows the valid pages
    ``QueryWorkingSetEx`` reports over the views of those files, on Linux the
    ``Rss`` of their mappings in ``/proc/self/smaps``; 0 when none is mapped,
    None on other platforms and when it cannot be read (logged at DEBUG)."""
    wanted = {n.lower() for n in names}
    if not wanted:
        return 0
    try:
        if sys.platform == "win32":
            return _resident_in_views(_mapped_views(wanted))
        if sys.platform.startswith("linux"):
            total, inside = 0, False
            with open("/proc/self/smaps", encoding="utf-8", errors="replace") as fh:
                for line in fh:
                    head = line.split(None, 5)
                    if head and "-" in head[0] and len(head) >= 5:
                        path = head[5].strip() if len(head) > 5 else ""
                        inside = os.path.basename(path).lower() in wanted
                    elif inside and line.startswith("Rss:"):
                        total += int(line.split()[1]) * 1024
            return total
        return None
    except Exception as exc:
        from localm.debuglog import logger
        logger.debug("mapped pages: the resident pages of %s were not read (%s)",
                     sorted(wanted), type(exc).__name__)
        return None


def _resident_in_views(views: list[tuple[int, int]]) -> Optional[int]:
    """Bytes of the pages of *views* (``(base, size)``) in this process's
    working set, from ``QueryWorkingSetEx`` 65,536 pages at a time; None when
    the call fails and on other platforms than Windows."""
    if sys.platform != "win32":
        return None
    import ctypes
    from array import array
    from ctypes import wintypes
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    psapi = ctypes.WinDLL("psapi", use_last_error=True)
    k32.GetCurrentProcess.restype = wintypes.HANDLE
    psapi.QueryWorkingSetEx.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD]
    psapi.QueryWorkingSetEx.restype = wintypes.BOOL
    process = k32.GetCurrentProcess()
    page, chunk = 4096, 1 << 16
    pages_in = 0
    for base, size in views:
        count = size // page
        for first in range(0, count, chunk):
            n = min(chunk, count - first)
            entries = array("Q", bytes(16 * n))
            entries[0::2] = array("Q", range(base + first * page, base + (first + n) * page,
                                             page))
            if not psapi.QueryWorkingSetEx(process, entries.buffer_info()[0], 16 * n):
                return None
            pages_in += entries.tobytes()[8::16].translate(_ODD_BYTE).count(1)
    return pages_in * page


def model_file_names(model_path: str) -> set[str]:
    """Lower-case base names of the files a load of *model_path* maps: the
    file itself, or every part of a split GGUF named
    ``<stem>-NNNNN-of-MMMMM.gguf``."""
    name = os.path.basename(model_path)
    match = _SPLIT_RE.match(name)
    if not match:
        return {name.lower()}
    count = int(match.group("count"))
    stem = match.group("stem")
    return {f"{stem}-{i:05d}-of-{count:05d}.gguf".lower() for i in range(1, count + 1)}


def release_mapped_views(names: Iterable[str]) -> Optional[int]:
    """On Windows, drop from this process's working set the pages of every
    view this process maps of a file whose base name is in *names* (lower
    case): ``VirtualUnlock`` on a range that is not locked removes its pages
    from the working set, and they stay in the system's standby cache, counted
    as available, until the memory is needed. A page read again comes back
    from that cache. Returns the bytes of the views released, 0 when none was
    found, None on other platforms. Never raises; a failed call is logged at
    DEBUG."""
    if sys.platform != "win32":
        return None
    wanted = {n.lower() for n in names}
    try:
        views = _mapped_views(wanted)
    except Exception as exc:
        from localm.debuglog import logger
        logger.debug("mapped pages: the views were not listed (%s)", type(exc).__name__)
        return 0
    return _unlock(views)


def load_releaser(model_path: str, *, use_mmap: Optional[bool], gpu_layers: int,
                  mlock: bool) -> Optional[LoadReleaser]:
    """A :class:`LoadReleaser` for a load of *model_path* on Windows that may
    memory-map the weights (*use_mmap* not False) and places layers on a GPU
    (*gpu_layers* not 0), its weights not locked in RAM (*mlock* False); None
    for any other load."""
    if sys.platform != "win32" or use_mmap is False or gpu_layers == 0 or mlock:
        return None
    return LoadReleaser(model_file_names(model_path))


class LoadReleaser:
    """Releases a memory-mapped load's pages from the working set while its
    tensors upload: :meth:`step`, called from the load's progress callback,
    releases the views of the model's files every :attr:`STEP` of progress. The views
    are listed at the first step and kept; a load that maps no view of them
    is not looked at again. Windows only (``release_mapped_views``)."""

    STEP = 0.02

    def __init__(self, names: Iterable[str]) -> None:
        self.names = {n.lower() for n in names}
        self.views: Optional[list[tuple[int, int]]] = None
        self.next = 0.0
        self.released = 0

    def step(self, progress: float) -> None:
        """Release the views when *progress* (0.0 to 1.0) reached the next
        step; a *progress* of 1.0 always reaches it. Never raises; a failure
        is logged at DEBUG."""
        if progress < self.next or sys.platform != "win32":
            return
        self.next = min(progress + self.STEP, 1.0)
        try:
            if self.views is None:
                self.views = _mapped_views(self.names)
            if self.views:
                self.released = max(self.released, _unlock(self.views))
        except Exception as exc:
            from localm.debuglog import logger
            logger.debug("mapped pages: release during the load failed (%s)",
                         type(exc).__name__)


def _unlock(views: list[tuple[int, int]]) -> int:
    """``VirtualUnlock`` every ``(base, size)`` of *views*; the bytes of the
    views whose pages left the working set, 0 on other platforms than Windows.
    A failure is logged at DEBUG."""
    if sys.platform != "win32":
        return 0
    import ctypes
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.VirtualUnlock.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    k32.VirtualUnlock.restype = ctypes.c_int
    released = 0
    for base, size in views:
        if k32.VirtualUnlock(ctypes.c_void_p(base), ctypes.c_size_t(size)):
            released += size
            continue
        # ERROR_NOT_LOCKED (158): the pages were removed from the working set.
        error = ctypes.get_last_error()
        if error == 158:
            released += size
        else:
            from localm.debuglog import logger
            logger.debug("mapped pages: VirtualUnlock of %d bytes failed (error %d)",
                         size, error)
    return released


def _mapped_views(names: set[str]) -> list[tuple[int, int]]:
    """``(base, size)`` of every committed mapped region of this process whose
    file's base name is in *names*; empty on other platforms than Windows."""
    if sys.platform != "win32":
        return []
    import ctypes
    from ctypes import wintypes

    class _MBI(ctypes.Structure):
        _fields_ = [("BaseAddress", ctypes.c_void_p), ("AllocationBase", ctypes.c_void_p),
                    ("AllocationProtect", wintypes.DWORD), ("PartitionId", wintypes.WORD),
                    ("RegionSize", ctypes.c_size_t), ("State", wintypes.DWORD),
                    ("Protect", wintypes.DWORD), ("Type", wintypes.DWORD)]

    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    psapi = ctypes.WinDLL("psapi", use_last_error=True)
    k32.VirtualQuery.argtypes = [ctypes.c_void_p, ctypes.POINTER(_MBI), ctypes.c_size_t]
    k32.VirtualQuery.restype = ctypes.c_size_t
    k32.GetCurrentProcess.restype = wintypes.HANDLE
    psapi.GetMappedFileNameW.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.LPWSTR,
                                         wintypes.DWORD]
    psapi.GetMappedFileNameW.restype = wintypes.DWORD
    mem_commit, mem_mapped = 0x1000, 0x40000
    process = k32.GetCurrentProcess()
    buf = ctypes.create_unicode_buffer(1024)
    mbi = _MBI()
    views: list[tuple[int, int]] = []
    address = 0
    while k32.VirtualQuery(ctypes.c_void_p(address), ctypes.byref(mbi), ctypes.sizeof(mbi)):
        base = int(mbi.BaseAddress or 0)
        size = int(mbi.RegionSize)
        if mbi.Type == mem_mapped and mbi.State == mem_commit:
            if psapi.GetMappedFileNameW(process, ctypes.c_void_p(base), buf, len(buf)):
                if os.path.basename(buf.value.replace("\\", "/")).lower() in names:
                    views.append((base, size))
        if size <= 0:
            break
        address = base + size
    return views
