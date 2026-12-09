# SPDX-License-Identifier: AGPL-3.0-or-later
"""Starting and killing the KoboldCpp process so it never outlives localm.

A small watcher process ends the server once localm's process is gone, for any
reason. Windows: the watcher holds every process the server starts and, when
localm's process or the server ends, stops the server's tree and each of those
still running, so a child the server leaves behind ends too. POSIX:
the process leads its own session, and the watcher kills that session when
localm's PID goes away. :func:`kill` stops the server and its descendants. Only
the process localm started is ever signalled.
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
from typing import Any, Optional

from localm import procs

# Runs in its own session with SIGINT, SIGHUP and SIGTERM ignored, so a Ctrl-C or
# a closed terminal that ends localm does not end the watcher first. It kills the
# process group (whose id is the child's PID) once localm is gone, and exits when
# the group is empty. See test_the_watcher_outlives_localm_and_kills_the_group.
_WATCHER = r"""
import os, signal, sys, time
for s in (signal.SIGINT, signal.SIGHUP, signal.SIGTERM):
    signal.signal(s, signal.SIG_IGN)
parent, group = int(sys.argv[1]), int(sys.argv[2])
def group_alive():
    try:
        os.killpg(group, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
while group_alive():
    if os.getppid() != parent:
        try:
            os.killpg(group, signal.SIGKILL)
        except OSError:
            pass
        break
    time.sleep(1.0)
"""

# Windows: argv is localm's pid, the server's pid and the taskkill program. The
# watcher opens the server and localm's process and, every 0.5 s until either
# ends, opens each new process whose parent it holds and that started no earlier
# than that parent. When either ends it stops the server's live tree (taskkill /T)
# and every process it holds that still runs, then exits. It exits without
# stopping anything when the server cannot be opened (code 0), localm's process
# cannot be opened for a reason other than having exited (code 3), or the wait
# fails (code 4). See test_the_watcher_kills_the_server_when_localm_is_killed and
# test_the_watcher_ends_what_the_server_left_running.
_WIN_WATCHER = r"""
import ctypes, signal, subprocess, sys
from ctypes import wintypes
signal.signal(signal.SIGINT, signal.SIG_IGN)
k32 = ctypes.WinDLL("kernel32", use_last_error=True)
H = wintypes.HANDLE
k32.OpenProcess.restype = H
k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
k32.WaitForMultipleObjects.restype = wintypes.DWORD
k32.WaitForMultipleObjects.argtypes = [wintypes.DWORD, ctypes.POINTER(H), wintypes.BOOL,
                                       wintypes.DWORD]
k32.WaitForSingleObject.restype = wintypes.DWORD
k32.WaitForSingleObject.argtypes = [H, wintypes.DWORD]
k32.GetProcessTimes.argtypes = [H] + [ctypes.POINTER(wintypes.FILETIME)] * 4
k32.TerminateProcess.argtypes = [H, wintypes.UINT]
k32.CreateToolhelp32Snapshot.restype = H
k32.CreateToolhelp32Snapshot.argtypes = [wintypes.DWORD, wintypes.DWORD]
k32.CloseHandle.argtypes = [H]


class Entry(ctypes.Structure):
    _fields_ = [("dwSize", wintypes.DWORD), ("cntUsage", wintypes.DWORD),
                ("th32ProcessID", wintypes.DWORD), ("th32DefaultHeapID", ctypes.c_size_t),
                ("th32ModuleID", wintypes.DWORD), ("cntThreads", wintypes.DWORD),
                ("th32ParentProcessID", wintypes.DWORD), ("pcPriClassBase", ctypes.c_long),
                ("dwFlags", wintypes.DWORD), ("szExeFile", ctypes.c_wchar * 260)]


k32.Process32FirstW.argtypes = [H, ctypes.POINTER(Entry)]
k32.Process32NextW.argtypes = [H, ctypes.POINTER(Entry)]
ACCESS = 0x00100000 | 0x0001 | 0x1000
WAIT_TIMEOUT, INVALID = 0x102, ctypes.c_void_p(-1).value
parent, child, taskkill = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]


def started(h):
    t = [wintypes.FILETIME() for _ in range(4)]
    if not k32.GetProcessTimes(h, *[ctypes.byref(x) for x in t]):
        return None
    return (t[0].dwHighDateTime << 32) | t[0].dwLowDateTime


def running(h):
    return k32.WaitForSingleObject(h, 0) == WAIT_TIMEOUT


server = k32.OpenProcess(ACCESS, False, child)
if not server:
    sys.exit(0)
owner = k32.OpenProcess(0x00100000, False, parent)
if not owner and ctypes.get_last_error() != 87:
    sys.exit(3)
held = {child: (server, started(server))}


def record():
    snap = k32.CreateToolhelp32Snapshot(2, 0)
    if snap in (None, INVALID):
        return
    rows = []
    try:
        e = Entry()
        e.dwSize = ctypes.sizeof(Entry)
        ok = k32.Process32FirstW(snap, ctypes.byref(e))
        while ok:
            rows.append((e.th32ProcessID, e.th32ParentProcessID))
            ok = k32.Process32NextW(snap, ctypes.byref(e))
    finally:
        k32.CloseHandle(snap)
    added = True
    while added:
        added = False
        for pid, ppid in rows:
            if pid in held or ppid not in held:
                continue
            h = k32.OpenProcess(ACCESS, False, pid)
            if not h:
                continue
            made, above = started(h), held[ppid][1]
            if made is None or above is None or made < above:
                k32.CloseHandle(h)
                continue
            held[pid] = (h, made)
            added = True


if owner:
    both = (H * 2)(owner, server)
    while True:
        record()
        first = k32.WaitForMultipleObjects(2, both, False, 500)
        if first != WAIT_TIMEOUT:
            break
    if first not in (0, 1):
        sys.exit(4)
record()
if running(server):
    subprocess.run([taskkill, "/F", "/T", "/PID", str(child)], stdin=subprocess.DEVNULL,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=60,
                   creationflags=0x08000000)
for h, _ in held.values():
    if running(h):
        k32.TerminateProcess(h, 1)
"""


class ManagedProcess:
    """A started KoboldCpp process and what is needed to kill exactly it.
    ``pgid`` is the process group localm created for it (POSIX), or None."""

    def __init__(self, proc: subprocess.Popen, watcher=None,
                 pgid: Optional[int] = None) -> None:
        self.proc = proc
        self._watcher = watcher
        self.pgid = pgid

    @property
    def pid(self) -> int:
        return self.proc.pid

    def poll(self) -> Optional[int]:
        return self.proc.poll()


def start(argv: list, *, cwd: str, env: dict) -> ManagedProcess:
    """Start *argv* with stdout and stderr merged into one text pipe, tied to
    localm's lifetime as described in the module docstring."""
    kwargs: dict[str, Any] = dict(
        cwd=cwd, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace", bufsize=1)
    if sys.platform == "win32":
        kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW
        proc = procs.start(argv, purpose="koboldcpp", **kwargs)
        from localm import sysprog
        taskkill = sysprog.find("taskkill")
        watcher = None
        why = "taskkill was not found"
        if taskkill:
            try:
                watcher = procs.start(
                    [sys.executable, "-I", "-c", _WIN_WATCHER, str(os.getpid()), str(proc.pid),
                     taskkill],
                    purpose="koboldcpp watcher", stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                    creationflags=subprocess.CREATE_NO_WINDOW)
            except OSError as e:
                why = str(e)
        if watcher is None:
            from localm.debuglog import logger
            logger.warning("koboldcpp: could not start the exit watcher for pid %s (%s); it is "
                           "stopped with localm's normal shutdown only", proc.pid, why)
        return ManagedProcess(proc, watcher=watcher)
    kwargs["start_new_session"] = True
    proc = procs.start(argv, purpose="koboldcpp", **kwargs)
    watcher = None
    try:
        watcher = procs.start(
            [sys.executable, "-I", "-c", _WATCHER, str(os.getpid()), str(proc.pid)],
            purpose="koboldcpp watcher",
            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            close_fds=True, start_new_session=True)
    except OSError as e:
        from localm.debuglog import logger
        logger.warning("koboldcpp: could not start the exit watcher for pid %s (%s); it is "
                       "stopped with localm's normal shutdown only", proc.pid, e)
    return ManagedProcess(proc, watcher=watcher, pgid=proc.pid)


def kill(mp: ManagedProcess, *, grace: float = 5.0) -> None:
    """Stop the process localm started and everything it started, then reap it.
    Never raises and never blocks on the output pipe: a reader of ``proc.stdout``
    ends at end of file once every process holding the pipe has exited. See
    test_stop_kills_what_the_server_started."""
    proc = mp.proc
    if sys.platform == "win32":
        if proc.poll() is None:
            from localm import sysprog
            taskkill = sysprog.find("taskkill")
            try:
                if taskkill:
                    subprocess.run([taskkill, "/F", "/T", "/PID", str(proc.pid)],
                                   capture_output=True, timeout=15,
                                   creationflags=subprocess.CREATE_NO_WINDOW)
            except (OSError, subprocess.SubprocessError):
                pass
    else:
        pgid = mp.pgid
        if pgid is not None and (pgid <= 1 or pgid == os.getpgrp()):
            pgid = None
        for sig in (signal.SIGTERM, signal.SIGKILL):
            try:
                if pgid is not None:
                    os.killpg(pgid, sig)
                elif proc.poll() is None:
                    proc.send_signal(sig)
                else:
                    break
            except ProcessLookupError:
                break
            except OSError:
                pass
            try:
                proc.wait(timeout=grace)
            except subprocess.TimeoutExpired:
                continue
            if pgid is None:
                break
            try:
                os.killpg(pgid, 0)
            except OSError:
                break
    try:
        proc.kill()
    except OSError:
        pass
    try:
        proc.wait(timeout=grace)
    except subprocess.TimeoutExpired:
        pass
    if mp._watcher is not None:
        try:
            mp._watcher.wait(timeout=grace)
        except subprocess.TimeoutExpired:
            try:
                mp._watcher.kill()
            except OSError:
                pass
        mp._watcher = None
