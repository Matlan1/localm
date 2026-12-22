# SPDX-License-Identifier: AGPL-3.0-or-later
"""``os.utime`` that lets other Python threads run while Windows sets the times.

CPython's ``os.utime`` holds the interpreter lock on Windows while it calls
``SetFileTime`` and ``CloseHandle``, and ``SetFileTime`` waits while the disk is
busy. :func:`utime` makes the same calls through ctypes, which releases the lock
for each of them. :func:`install` puts it in the place of ``os.utime`` in this
process, so ``shutil.copy2``, ``shutil.copystat``, ``pathlib.Path.touch`` and
``tarfile`` use it too. Off Windows ``os.utime`` releases the lock itself and
:func:`install` changes nothing.

Imports only the standard library: the update program loads this file by its path.
"""

from __future__ import annotations

import ctypes
import math
import os
import sys
from typing import Any

_original = os.utime

_UNSET = object()
#: Seconds between 1601-01-01 and 1970-01-01, and the 100 ns steps of a second.
_EPOCH_S, _STEPS = 11644473600, 10_000_000
_FILE_WRITE_ATTRIBUTES, _SHARE_ALL, _OPEN_EXISTING = 0x100, 7, 3
_FILE_FLAG_BACKUP_SEMANTICS = 0x02000000

_kernel32 = None


def _load_kernel32():
    """A ``kernel32`` of this module's own, with the argument types of the calls
    :func:`utime` makes. A ``WinDLL`` function runs without the interpreter lock."""
    global _kernel32
    if _kernel32 is None:
        from ctypes import wintypes
        k = ctypes.WinDLL("kernel32", use_last_error=True)  # type: ignore[attr-defined]
        times = ctypes.POINTER(wintypes.FILETIME)
        k.CreateFileW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, ctypes.c_void_p,
                                  wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]
        k.CreateFileW.restype = ctypes.c_void_p
        k.SetFileTime.argtypes = [ctypes.c_void_p, times, times, times]
        k.SetFileTime.restype = wintypes.BOOL
        k.CloseHandle.argtypes = [ctypes.c_void_p]
        k.CloseHandle.restype = wintypes.BOOL
        k.GetSystemTimeAsFileTime.argtypes = [times]
        k.GetSystemTimeAsFileTime.restype = None
        _kernel32 = k
    return _kernel32


def _steps(value, unit_ns: bool) -> int | None:
    """*value* (nanoseconds when *unit_ns*, else seconds since 1970) in 100 ns steps
    since 1601, rounded down as ``os.utime`` does; None for a value to leave to it:
    another type, not finite, or outside what a file time holds."""
    if type(value) is int:
        seconds, ns = divmod(value, 1_000_000_000) if unit_ns else (value, 0)
    elif type(value) is float and not unit_ns and math.isfinite(value):
        part, whole = math.modf(value)
        ns, seconds = math.floor(part * 1e9), int(whole)
        if ns < 0:
            ns, seconds = ns + 1_000_000_000, seconds - 1
    else:
        return None
    steps = (seconds + _EPOCH_S) * _STEPS + ns // 100
    return steps if 0 < steps < 1 << 63 else None


def _text(path) -> str | None:
    """*path* as the text ``CreateFileW`` takes, None for one to leave to ``os.utime``."""
    try:
        text = os.fsdecode(path)
    except (TypeError, ValueError):
        return None
    return None if "\0" in text else text


def utime(path, times=None, *, ns=_UNSET, dir_fd=None, follow_symlinks=True):
    """``os.utime(path, times, *, ns, dir_fd, follow_symlinks)`` without the
    interpreter lock held while the disk works. Same times, same exceptions, same
    audit event. The file is opened with full sharing, where ``os.utime`` fails while
    another program has it open. Arguments ``os.utime`` refuses go to it unchanged."""
    rest: dict[str, Any] = {} if ns is _UNSET else {"ns": ns}
    steps: list | None = None
    given = times if times is not None else None if ns is _UNSET else ns
    text = _text(path)
    usable = (sys.platform == "win32" and text is not None and dir_fd is None
              and follow_symlinks is True and (times is None or ns is _UNSET))
    if usable and (times is not None or ns is not _UNSET):
        if type(given) is tuple and len(given) == 2:
            steps = [_steps(v, times is None) for v in given]
        usable = steps is not None and None not in steps
    if not usable:
        return _original(path, times, dir_fd=dir_fd, follow_symlinks=follow_symlinks, **rest)
    path = os.fspath(path)
    sys.audit("os.utime", path, times, None if ns is _UNSET else ns, -1)
    from ctypes import wintypes
    k = _load_kernel32()
    handle = k.CreateFileW(text, _FILE_WRITE_ATTRIBUTES, _SHARE_ALL, None, _OPEN_EXISTING,
                           _FILE_FLAG_BACKUP_SEMANTICS, None)
    if handle is None or handle == ctypes.c_void_p(-1).value:
        raise _error(path)
    try:
        if steps is None:
            now = wintypes.FILETIME()
            k.GetSystemTimeAsFileTime(ctypes.byref(now))
            atime = mtime = now
        else:
            atime, mtime = (wintypes.FILETIME(s & 0xFFFFFFFF, s >> 32) for s in steps)
        if not k.SetFileTime(handle, None, ctypes.byref(atime), ctypes.byref(mtime)):
            raise _error()
    finally:
        k.CloseHandle(handle)
    return None


def _error(path=None) -> OSError:
    """The OSError for the last error of this module's ``kernel32``, with *path* as
    its file name when given."""
    code = ctypes.get_last_error()  # type: ignore[attr-defined]
    text = ctypes.FormatError(code).rstrip(" .\r\n")  # type: ignore[attr-defined]
    return OSError(0, text, path, code) if path is not None else OSError(0, text, None, code)


def install() -> bool:
    """Make ``os.utime`` of this process :func:`utime`. Returns whether it is now;
    False off Windows, where nothing is changed. Calling it again changes nothing."""
    if sys.platform != "win32":
        return False
    if str(getattr(os.utime, "__module__", "")).endswith("filetimes"):
        return True
    os.utime = utime
    return True
