# SPDX-License-Identifier: AGPL-3.0-or-later
"""Starting and killing the KoboldCpp process so it never outlives localm.

A small watcher process ends the server once localm's process is gone, for any
reason. Windows: the watcher opens the server, waits on localm's process and
the server, and when localm's ends first while the server runs, stops the
server and everything it started (taskkill /T). POSIX:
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
# watcher opens the server, then localm's process, waits on both, and when
# localm's ends first and the server still runs, stops the server's whole tree.
# It exits when the server cannot be opened. See
# test_the_watcher_kills_the_server_when_localm_is_killed.
_WIN_WATCHER = r"""
import ctypes, signal, subprocess, sys
from ctypes import wintypes
signal.signal(signal.SIGINT, signal.SIG_IGN)
k32 = ctypes.WinDLL("kernel32", use_last_error=True)
k32.OpenProcess.restype = wintypes.HANDLE
k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
k32.WaitForMultipleObjects.restype = wintypes.DWORD
k32.WaitForMultipleObjects.argtypes = [wintypes.DWORD, ctypes.POINTER(wintypes.HANDLE),
                                       wintypes.BOOL, wintypes.DWORD]
k32.WaitForSingleObject.restype = wintypes.DWORD
k32.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
parent, child, taskkill = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
SYNCHRONIZE, QUERY_LIMITED = 0x00100000, 0x1000
server = k32.OpenProcess(SYNCHRONIZE | QUERY_LIMITED, False, child)
if not server:
    sys.exit(0)
owner = k32.OpenProcess(SYNCHRONIZE, False, parent)
first = 0
if owner:
    both = (wintypes.HANDLE * 2)(owner, server)
    first = k32.WaitForMultipleObjects(2, both, False, 0xFFFFFFFF)
if first != 1 and k32.WaitForSingleObject(server, 0) != 0:
    subprocess.run([taskkill, "/F", "/T", "/PID", str(child)], stdin=subprocess.DEVNULL,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=60,
                   creationflags=0x08000000)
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
                                   capture_output=True, timeout=15)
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
