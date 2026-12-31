#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Detached crash-recovery watchdog: relaunch the server once if it dies
without a clean shutdown, without waiting for a human to notice and restart
it by hand.

``localm.portmux.run_server()`` spawns this DETACHED once, right after arming
the crash guard (``bugreport.arm_crash_guard``). It is stdlib-only, with ZERO
``localm`` package imports, so a broken localm install cannot break the thing
meant to recover from one - the same reasoning as ``update_watchdog.py``.

It watches exactly one pid/instance and returns as soon as ONE of these is
true, and never follows a transition to a different pid:

* the watched instance's crash marker is gone while its pid still runs: the
  instance restarted in place (os.execv keeps the pid on POSIX) or is stopping
  cleanly. The restarted instance spawns its own watchdog.

* the watched pid answers ``GET /whoami`` with an instance_id other than its
  own within the grace window after exiting: an ordinary restart or update
  was already in flight. Nothing to do - that instance's own run_server()
  call already spawned its own watchdog.
* nothing answers, and the watched instance's own crash marker file (see
  ``localm.bugreport._crash_marker_path`` - the naming is duplicated here
  rather than imported, and pinned by
  test_crash_watchdog_marker_path_matches_bugreport) is gone: a clean,
  intentional shutdown (disarm_crash_guard already ran). Nothing to recover.
* nothing answers, and the marker is still present: the process died without
  reaching its own clean-shutdown path. Relaunch it with the saved command
  line, then return - the relaunched process's own startup spawns a fresh
  watchdog for itself, so this one does not keep watching afterward. Two
  watchdogs both adopting the same replacement would race to relaunch it
  twice on a later crash; retiring on handoff avoids that entirely.

While a restart is under way (``server-restart.<id>.restart``, written by
``localm/restart_record.py``), none of the above applies: it watches the process
the restart starts, and relaunches it only once that process is provably gone,
until the record is deleted (the new server is armed, or a person stopped it),
under the same cap (:func:`watch_restart`).

Once the watched pid is gone, before any relaunch and whichever of the above
holds, it stops the coder background jobs the dead server started that still
run (``stop_recorded_jobs``): the ``coder shell`` entries of localm's process
record (``localm/procs.py``, folder ``--procs-dir``, files named with the id
``--procs-here``) whose parent is the dead
server (``--pid`` with ``--server-start``). Each is stopped only when the
process with that pid still has the start recorded for it. On Windows the job
and each process below it are ended through a handle whose start was checked,
the tree read from one process table and the creation order of its processes;
on POSIX the job's process group is signalled. Nothing is stopped by name or
port, or by a pid whose process cannot be shown to be the one meant. While the marker is gone
but the instance's stopping record (``server-crash.<id>.stopping``) is still
there, the server is in its stop sequence and is watched on, so a server
killed while stopping also has its jobs stopped. ``stop_leftovers`` does the
same at a server's start for every dead earlier instance of the home that left
a marker or stopping record (``localm.portmux``).

Relaunches are capped within a rolling window (_STORM_LIMIT/_STORM_WINDOW_S)
so a process that crashes on every startup is not retried forever. Because
each watchdog is a short-lived, one-shot process, that history cannot live in
its own memory - it is carried in the LOCALM_CRASH_WATCHDOG_HISTORY
environment variable, set on the relaunched child so its own next watchdog
inherits it, mirroring localm.inference._hang_alarm's in-process restart
history but threaded across real process boundaries instead of an execv.

With ``--listen`` the server tells it on standard input which model it has loaded, one
line of JSON at each change (:class:`_Told`); the server it starts after a crash gets the
last one in LOCALM_RESTART_MODEL. The end of the input means nothing: a re-exec closes it
while the server lives on.

This does not touch privacy mode: it writes no new persistent file by default
(--log-file is opt-in, mirroring update_watchdog.py), never reads or logs
request/chat content, and a relaunch is an action on an already-running
server, not a new disclosure.

Run standalone for manual testing:
    python scripts/crash_recovery_watchdog.py --pid 12345 --host 127.0.0.1 \\
        --port 8642 --instance-id abc123 --crash-dir /path/to/home/run \\
        --relaunch-argv '["python", "-m", "localm", "gui", "-p", "8642"]'
"""

from __future__ import annotations

import argparse
import http.client
import json
import os
import ssl
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Optional

EXIT_OK = 0
EXIT_STORM_CAPPED = 1
EXIT_RELAUNCH_FAILED = 2
EXIT_DIED_ON_STARTUP = 3

DEFAULT_POLL_INTERVAL_S = 3.0
DEFAULT_GRACE_S = 25.0
DEFAULT_REQUEST_TIMEOUT_S = 3.0
_STORM_LIMIT = 4
_STORM_WINDOW_S = 300.0
# A watched process that dies THIS soon after its watchdog began watching
# never finished starting up, so relaunching it runs the same startup again
# and it dies again. The storm cap alone still permits _STORM_LIMIT of those
# in a row, which is a console visibly crashing and reloading several times
# before anything stops it. Below this, one death is reported instead.
_MIN_UPTIME_TO_RELAUNCH_S = 20.0
_HISTORY_ENV = "LOCALM_CRASH_WATCHDOG_HISTORY"
#: Names the record of a restart to the process that restart starts.
_RECORD_ENV = "LOCALM_RESTART_RECORD"
#: How many starts a restart took so far, read by the server that comes up.
_TRIES_ENV = "LOCALM_RESTART_TRIES"
_RECORD_POLL_S = 0.2
#: What a server had loaded, for the one started after it (localm.inference.http_server).
_MODEL_ENV = "LOCALM_RESTART_MODEL"
#: Exit codes of a Windows process ended by Ctrl+C, Ctrl+Break or its console closing.
_CONSOLE_STOPS = (0xC000013A, 0x40010004, 0x40010008)
#: A child of this watchdog that a stop signal ended (POSIX): SIGHUP, SIGINT, SIGTERM.
_SIGNAL_STOPS = (-1, -2, -15)
_ASK_EVERY_S = 3.0
#: 100 ns units between 1601 and 1970.
_FILETIME_EPOCH = 116_444_736_000_000_000


def _log(log_path: Optional[Path], msg: str) -> None:
    """Timestamped trace line to stdout and, best-effort, *log_path*."""
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    if log_path is None:
        return
    try:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(line + "\n")
    except OSError:
        pass


def _is_zombie(pid: int) -> bool:
    """True if *pid* has exited but has not been reaped by its parent.

    ``os.kill(pid, 0)`` SUCCEEDS for such a process: a zombie still holds a
    process-table entry until its parent waits on it, so a signal-0 probe
    alone reports a dead process as alive, and a caller polling for it to
    disappear waits forever. Linux answers this definitively in
    ``/proc/<pid>/stat``; where that is unavailable (macOS, BSD) this returns
    False and the signal-0 answer stands unchanged.

    The state is the first field after the ``comm`` field, and ``comm`` is
    parenthesised and may itself contain ``)`` - so the split is on the LAST
    ``)``, never the first.
    """
    try:
        with open(f"/proc/{pid}/stat", "rb") as fh:
            return fh.read().decode("utf-8", "replace").rpartition(")")[2].split()[0] == "Z"
    except (OSError, IndexError):
        return False


def pid_alive(pid: int) -> bool:
    """True if *pid* names a live process. Windows and POSIX both handled
    without a third-party dependency. A zombie (exited, not yet reaped) is
    NOT alive: see _is_zombie, and test_pid_alive_is_false_for_an_unreaped_child."""
    if sys.platform == "win32":
        import ctypes
        import ctypes.wintypes

        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        STILL_ACTIVE = 259
        handle = ctypes.windll.kernel32.OpenProcess(
            PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
        if not handle:
            return False
        try:
            code = ctypes.wintypes.DWORD()
            ok = ctypes.windll.kernel32.GetExitCodeProcess(
                handle, ctypes.byref(code))
            return bool(ok) and code.value == STILL_ACTIVE
        finally:
            ctypes.windll.kernel32.CloseHandle(handle)
    else:
        import errno

        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return False
        except PermissionError:
            return True
        except OSError as e:
            return e.errno != errno.ESRCH
        return not _is_zombie(pid)


def marker_path(crash_dir: Path, instance_id: str) -> Path:
    """Mirrors localm.bugreport._crash_marker_path's naming exactly - pinned
    by test_crash_watchdog_marker_path_matches_bugreport so the two cannot
    silently drift apart."""
    return crash_dir / f"server-crash.{instance_id}.marker"


def trace_path(crash_dir: Path, instance_id: str) -> Path:
    """Mirrors localm.bugreport._crash_trace_path's naming exactly - pinned
    by test_trace_path_matches_bugreport so the two cannot silently drift
    apart."""
    return crash_dir / f"server-crash-trace.{instance_id}.txt"


def exit_record_path(crash_dir: Path, instance_id: str) -> Path:
    """Mirrors localm.bugreport._crash_exit_path's naming exactly - pinned
    by test_exit_record_path_matches_bugreport so the two cannot silently
    drift apart."""
    return crash_dir / f"server-crash-exit.{instance_id}.json"


def write_exit_record(crash_dir: Path, instance_id: str, *, pid: int,
                      exit_code: int, watched_for_s: float,
                      log_path: Optional[Path]) -> None:
    """Record how the watched process ended, for the next start's crash
    report. Holds the pid, the raw exit code and how long this watchdog had
    watched the process; nothing else. Best-effort: a failed write is logged
    and never blocks the relaunch."""
    try:
        crash_dir.mkdir(parents=True, exist_ok=True)
        record = exit_record_path(crash_dir, instance_id)
        temp = record.with_name(f"{record.name}.{os.getpid()}.tmp")
        temp.write_text(json.dumps({"pid": pid, "exit_code": exit_code,
                                    "watched_for_s": round(watched_for_s, 1)}),
                        encoding="utf-8")
        os.replace(temp, record)
    except OSError as e:
        _log(log_path, f"could not write the exit record: {e}")


def marker_allows_exit_record(marker: Path) -> bool:
    """False when *marker* records ``"diagnostics": false`` (a run armed in
    privacy mode, which writes no automatic trace), or cannot be read, or is
    not a JSON object. When *marker* is missing, its stopping record
    (``server-crash.<id>.stopping``, left by a clean stop) is read the same
    way; when both are missing, or the record has no ``diagnostics`` key, it
    returns True."""
    record = marker
    if not marker.exists():
        record = marker.with_name(marker.name[:-len(".marker")] + ".stopping")
    try:
        data = json.loads(record.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return True
    except (OSError, ValueError):
        return False
    return isinstance(data, dict) and data.get("diagnostics") is not False


def remove_exit_record(crash_dir: Path, instance_id: str,
                       log_path: Optional[Path]) -> None:
    """Delete the exit record for *instance_id*; a missing file is fine."""
    try:
        exit_record_path(crash_dir, instance_id).unlink(missing_ok=True)
    except OSError as e:
        _log(log_path, f"could not remove the exit record: {e}")


def read_marker_pid(marker: Path) -> Optional[int]:
    """The pid recorded in *marker*, or None if it is missing/unreadable."""
    try:
        data = json.loads(marker.read_text(encoding="utf-8"))
        pid = data.get("pid")
        return int(pid) if pid is not None else None
    except (OSError, ValueError, TypeError):
        return None


def record_path(crash_dir: Path, instance_id: str) -> Path:
    """Mirrors localm.restart_record.path - pinned by
    test_watchdog_record_path_matches_restart_record."""
    return crash_dir / f"server-restart.{instance_id}.restart"


def read_record(record: Path) -> Optional[dict]:
    try:
        data = json.loads(record.read_text(encoding="utf-8"))
    except (OSError, ValueError, RecursionError):
        return None
    return data if isinstance(data, dict) else None


def record_to_marker(crash_dir: Path, instance_id: str, record: Path,
                     log_path: Optional[Path]) -> None:
    """Turn the record back into the crash marker it replaced, so that the next start
    reports the restart as a crash."""
    data = read_record(record) or {}
    marker = marker_path(crash_dir, instance_id)
    temp = marker.with_name(f"{marker.name}.{os.getpid()}.tmp")
    try:
        temp.write_text(json.dumps(data.get("marker") or {}), encoding="utf-8")
        os.replace(temp, marker)
        record.unlink(missing_ok=True)
    except OSError as e:
        _log(log_path, f"{marker.name} cannot be written: {e}")


class _Told:
    """The last whole line the server wrote to the file descriptor *fd*, read on a thread
    of its own. It reads the descriptor and no file object: a buffered one, still reading
    when this program ends, makes Python end with a crash."""

    def __init__(self, fd: int) -> None:
        self._line = ""
        threading.Thread(target=self._read, args=(fd,), daemon=True).start()

    def _read(self, fd: int) -> None:
        rest = b""
        try:
            while data := os.read(fd, 65536):
                *lines, rest = (rest + data).split(b"\n")
                for line in filter(None, map(bytes.strip, lines)):
                    self._line = line.decode("ascii")
        except (OSError, ValueError):
            pass

    def env(self) -> dict:
        """The variable the next server learns it from; empty when nothing was told."""
        return {_MODEL_ENV: self._line} if self._line else {}


class _Successor:
    """The process a restart turns the server *pid* (started at *start*) into. On POSIX
    the re-exec keeps the pid; on Windows it is a new process below *pid*, which exists
    before *pid* ends."""

    def __init__(self, pid: int, start: Optional[str], since: float) -> None:
        self.pid, self.start = pid, start
        self.since = int(since * 10_000_000) + _FILETIME_EPOCH
        self.below: dict = {}    # {pid: start} found below the server since the restart
        self.handles: dict = {}  # {pid: handle}, which keeps a pid from being reused
        if sys.platform == "win32":
            self._hold(pid)      # a server that waits to start again is stopped too

    def alive(self) -> bool:
        """False only when the process is provably gone."""
        if sys.platform != "win32":
            if not pid_alive(self.pid):
                return False
            now = process_start_text(self.pid)
            return self.start is None or now is None or now == self.start
        try:
            table = _win_table()
        except OSError:
            return True
        live = {p for p, s in self.below.items() if p in table and table[p][1] == s}
        todo = [self.pid, *self.below]
        while todo:
            above = todo.pop()
            for child, (parent, start) in table.items():
                if (parent != above or child in self.below or child == os.getpid()
                        or int(start) < self.since):
                    continue
                self.below[child] = start
                self._hold(child)
                live.add(child)
                todo.append(child)
        still_old = self.pid in table and table[self.pid][1] == self.start
        return bool(live) or still_old

    def _hold(self, pid: int) -> None:
        handle = _win_k32().OpenProcess(_WIN_QUERY_LIMITED | _WIN_SYNCHRONIZE, 0, int(pid))
        if handle:
            self.handles[pid] = handle

    def stopped_by_a_person(self) -> bool:
        """Whether a process of it ended with the code of a console stop (Windows)."""
        if not self.handles:
            return False
        import ctypes
        k32 = _win_k32()
        k32.GetExitCodeProcess.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        for handle in self.handles.values():
            code = ctypes.c_uint32()
            if k32.GetExitCodeProcess(handle, ctypes.byref(code)) and code.value in _CONSOLE_STOPS:
                return True
        return False

    def close(self) -> None:
        while self.handles:
            _win_k32().CloseHandle(self.handles.popitem()[1])


def watch_restart(*, pid: int, server_start: Optional[str], crash_dir: Path, instance_id: str,
                  relaunch_argv: list, restart_history: list, log_path: Optional[Path],
                  procs_dir: Optional[Path], procs_here: Optional[str], host: str, port: int,
                  scheme: str, request_timeout: float) -> int:
    """Watch a restart of the server *pid* until its record is gone. The new process is
    started again, under the relaunch cap, each time it is provably gone while the record
    is still there; at the cap the record becomes a crash marker again. Nothing is started
    after a time limit: a process that waits (for its port, an update, the network) is
    alive. When a LocaLM with another instance id answers on the server's address, the
    watch ends: the restart is through, or a person started one."""
    record = record_path(crash_dir, instance_id)
    data = read_record(record) or {}
    successor = _Successor(pid, server_start, float(data.get("at") or time.time()))
    relaunched: list = []
    jobs_stopped = False
    asked = time.monotonic()

    def another_answers() -> bool:
        body = probe_whoami(host, port, scheme, request_timeout)
        return bool(body and body.get("instance_id") not in (None, instance_id))

    def drop() -> None:
        for _ in range(10):
            try:
                record.unlink(missing_ok=True)
                return
            except OSError as e:
                error = e
                time.sleep(0.1)
        _log(log_path, f"{record.name} cannot be deleted: {error}")

    def done_elsewhere() -> int:
        drop()
        _log(log_path, "another LocaLM answers on this address; nothing to start")
        return EXIT_OK

    _log(log_path, f"pid {pid} is restarting; watching until the new server is armed")
    try:
        while record.exists():
            if relaunched:
                alive = relaunched[-1].poll() is None
            else:
                alive = successor.alive()
            if not jobs_stopped and not pid_alive(pid):
                jobs_stopped = True
                try:
                    stop_recorded_jobs(procs_dir, pid, server_start, log_path, here=procs_here)
                except Exception as e:
                    _log(log_path, f"stopping the coder jobs of pid {pid} failed: "
                                   f"{type(e).__name__}: {e}")
            if alive:
                if time.monotonic() - asked >= _ASK_EVERY_S:
                    asked = time.monotonic()
                    if another_answers():
                        return done_elsewhere()
                time.sleep(_RECORD_POLL_S)
                continue
            if not record.exists():
                break
            if another_answers():
                return done_elsewhere()
            stopped = (relaunched[-1].returncode in (*_CONSOLE_STOPS, *_SIGNAL_STOPS) if relaunched
                       else successor.stopped_by_a_person())
            if stopped:
                drop()
                _log(log_path, "the new server was stopped from its console; not starting it again")
                return EXIT_OK
            data = read_record(record) or data
            now = time.time()
            if storm_active(restart_history, now):
                _log(log_path, f"the restart failed {_STORM_LIMIT} times in "
                               f"{_STORM_WINDOW_S:.0f}s - not starting it again")
                record_to_marker(crash_dir, instance_id, record, log_path)
                return EXIT_STORM_CAPPED
            _log(log_path, "the new server ended before it was armed; starting it again")
            extra = {**{k: str(v) for k, v in (data.get("variables") or {}).items()},
                     _RECORD_ENV: str(record), _TRIES_ENV: str(len(relaunched) + 2)}
            if relaunch(relaunch_argv, restart_history=restart_history, now_epoch=now,
                        log_path=log_path, extra_env=extra, started=relaunched) is None:
                record_to_marker(crash_dir, instance_id, record, log_path)
                return EXIT_RELAUNCH_FAILED
            restart_history = [*restart_history, now]
    finally:
        successor.close()
    _log(log_path, "the restart is complete or was stopped")
    return EXIT_OK


def stopping_path(crash_dir: Path, instance_id: str) -> Path:
    """Mirrors localm.bugreport._crash_stopping_path's naming exactly - pinned
    by test_stopping_path_matches_bugreport."""
    return crash_dir / f"server-crash.{instance_id}.stopping"


# --------------------------------------------------------------------------- #
#  Coder jobs of a dead server                                                 #
# --------------------------------------------------------------------------- #
# The start of a process in the form localm/procs.py records it (_text of the
# start number): 100 ns units since 1601 on Windows, "<boot id>.<clock ticks
# since boot>" on Linux, microseconds since 1970 on macOS. Pinned against
# procs by test_watchdog_start_text_matches_procs.

JOB_PURPOSE = "coder shell"
_RECORD_MAX_BYTES = 64 * 1024
_JOB_STOP_GRACE_S = 3.0
_WIN_SYNCHRONIZE = 0x00100000
_WIN_TERMINATE = 0x0001
_WIN_QUERY_LIMITED = 0x1000


def _win_k32():
    import ctypes
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.OpenProcess.restype = ctypes.c_void_p
    k32.OpenProcess.argtypes = [ctypes.c_uint32, ctypes.c_int, ctypes.c_uint32]
    k32.CloseHandle.argtypes = [ctypes.c_void_p]
    k32.GetProcessTimes.argtypes = [ctypes.c_void_p] * 5
    k32.WaitForSingleObject.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    k32.TerminateProcess.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    return k32


def _win_handle_start(k32, handle) -> Optional[str]:
    """The start of the running process *handle* is open on, or None when it
    has ended or cannot be read."""
    import ctypes
    if k32.WaitForSingleObject(handle, 0) == 0:
        return None
    times = (ctypes.c_uint64 * 4)()
    base = ctypes.addressof(times)
    if not k32.GetProcessTimes(handle, base, base + 8, base + 16, base + 24):
        return None
    return str(int(times[0]))


def _linux_boot() -> str:
    with open("/proc/sys/kernel/random/boot_id", encoding="ascii") as fh:
        return f"{int(fh.read().strip().replace('-', ''), 16):032x}"


def _linux_start(pid: int) -> Optional[str]:
    try:
        with open(f"/proc/{int(pid)}/stat", "rb") as fh:
            raw = fh.read()
        fields = raw[raw.rindex(b")") + 2:].split()
        if fields[0] in (b"Z", b"X"):
            return None
        return f"{_linux_boot()}.{int(fields[19])}"
    except (OSError, ValueError, IndexError):
        return None


def _mac_start(pid: int) -> Optional[str]:
    import ctypes
    import struct
    try:
        lib = ctypes.CDLL("/usr/lib/libproc.dylib", use_errno=True)
        lib.proc_pidinfo.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_uint64, ctypes.c_void_p, ctypes.c_int]
        buf = ctypes.create_string_buffer(136)
        if lib.proc_pidinfo(int(pid), 3, 1, buf, 136) != 136:
            return None
        raw = buf.raw
        if struct.unpack_from("=I", raw, 4)[0] == 5:
            return None
        sec, usec = struct.unpack_from("=QQ", raw, 120)
        return str(sec * 1000000 + usec)
    except (OSError, AttributeError, struct.error):
        return None


def process_start_text(pid: int) -> Optional[str]:
    """The start of the running process *pid* as localm/procs.py records it,
    or None when no such process runs or its start cannot be read."""
    if sys.platform == "win32":
        k32 = _win_k32()
        handle = k32.OpenProcess(_WIN_QUERY_LIMITED | _WIN_SYNCHRONIZE, 0, int(pid))
        if not handle:
            return None
        try:
            return _win_handle_start(k32, handle)
        finally:
            k32.CloseHandle(handle)
    if sys.platform.startswith("linux"):
        return _linux_start(pid)
    if sys.platform == "darwin":
        return _mac_start(pid)
    return None


def _record_key(text: str) -> Optional[tuple]:
    """``(pid, start)`` of "pid-start", or None."""
    pid, sep, start = text.partition("-")
    if not sep or not pid.isdigit() or not start or not all(
            c.isdigit() or c == "." or c in "abcdef" for c in start):
        return None
    return int(pid), start


def read_job_records(procs_dir: Path, server_pid: int, server_start: str,
                     log_path: Optional[Path] = None,
                     here: Optional[str] = None) -> list:
    """``[(pid, start)]`` of every "coder shell" record in *procs_dir* whose
    parent is the server ``(server_pid, server_start)``. Only files whose name
    carries *here* (the machine and folder id localm/procs.py names its files
    with) are read, as procs reads them; without *here* none is. A file that is
    not a well-formed regular record (and, on POSIX, one of another user) is
    skipped."""
    parent = f"{int(server_pid)}-{server_start}"
    found: list = []
    if not here:
        _log(log_path, "the id of the process record was not given, so no record is read")
        return found
    try:
        names = os.listdir(procs_dir)
    except OSError as e:
        _log(log_path, f"the process record {procs_dir} cannot be read: {e}")
        return found
    for name in names:
        if not name.endswith(".proc"):
            continue
        name_here, sep, rest = name[:-5].partition("-")
        key = _record_key(rest) if sep and name_here == here else None
        if key is None:
            continue
        path = procs_dir / name
        try:
            at = os.lstat(path)
            import stat as _stat
            if not _stat.S_ISREG(at.st_mode) or at.st_size > _RECORD_MAX_BYTES:
                continue
            if sys.platform != "win32" and at.st_uid != os.geteuid():
                continue
            lines = path.read_bytes().decode("ascii").split("\n")
        except (OSError, ValueError):
            continue
        if len(lines) < 4 or lines[0] != name[:-5]:
            continue
        if lines[1] == JOB_PURPOSE and lines[2] == parent:
            found.append(key)
    return sorted(found)


def _win_table() -> dict:
    """{pid: (parent pid, start)} of every process, from one
    ``NtQuerySystemInformation(SystemProcessInformation)``: parent and start
    are read together. Mirrors ``localm.procs._win_table`` (pinned by
    test_watchdog_process_table_matches_procs). Raises OSError when the
    system does not say."""
    import ctypes
    import struct
    nt = ctypes.WinDLL("ntdll", use_last_error=True)
    nt.NtQuerySystemInformation.argtypes = [
        ctypes.c_int, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p]
    nt.NtQuerySystemInformation.restype = ctypes.c_uint32
    size, need = 1 << 20, ctypes.c_uint32(0)
    for _ in range(8):
        buf = ctypes.create_string_buffer(size)
        status = nt.NtQuerySystemInformation(5, buf, size, ctypes.addressof(need))
        if status == 0:
            break
        if status != 0xC0000004:            # STATUS_INFO_LENGTH_MISMATCH
            raise OSError(f"the running processes cannot be listed (0x{status:08X})")
        size = max(size, need.value) + (1 << 18)
    else:
        raise OSError("the running processes cannot be listed")
    raw, rows, at = buf.raw, {}, 0
    while True:
        step, threads = struct.unpack_from("<II", raw, at)
        created, = struct.unpack_from("<q", raw, at + 32)
        pid, parent = struct.unpack_from("<QQ", raw, at + 80)
        if threads:
            rows[int(pid)] = (int(parent), str(int(created)))
        if not step:
            return rows
        at += step


def _win_order(pid: int, start: str) -> Optional[int]:
    """The process's number in the order of creation since this system was
    installed (``ProcessTelemetryIdInformation``), read through a handle whose
    start is checked to be *start*, or None. No clock is part of it. Mirrors
    ``localm.procs._win_order``."""
    import ctypes
    import struct
    k32 = _win_k32()
    handle = k32.OpenProcess(_WIN_QUERY_LIMITED, 0, int(pid))
    if not handle:
        return None
    try:
        times = (ctypes.c_uint64 * 4)()
        base = ctypes.addressof(times)
        if not k32.GetProcessTimes(handle, base, base + 8, base + 16, base + 24):
            return None
        if str(int(times[0])) != start:
            return None
        nt = ctypes.WinDLL("ntdll", use_last_error=True)
        nt.NtQueryInformationProcess.argtypes = [
            ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p]
        buf = ctypes.create_string_buffer(8192)
        if nt.NtQueryInformationProcess(handle, 64, ctypes.addressof(buf), 8192, None) != 0:
            return None
        return struct.unpack_from("<Q", buf.raw, 8)[0]
    finally:
        k32.CloseHandle(handle)


def _win_descendants(pid: int, start: str, known: Optional[dict] = None,
                     held: Optional[list] = None) -> dict:
    """{pid: start} of the processes below the process ``(pid, start)``,
    which may have ended (this watchdog holds its handle). Parent and start of
    every process come from one table read; a process counts as a child only
    when it is provably younger than that parent: both creation-order numbers
    read through handles whose start matches the table, the child's larger. A
    process whose order cannot be read is not counted.

    *known* ({pid: start} found by an earlier read) are walked as parents too,
    so a child of one that has ended since is still found. With *held*, a
    handle to each process found is opened (its start checked through it) and
    appended there, which keeps an ended one readable and its pid from being
    reused until the caller closes it. Raises OSError when the processes cannot
    be listed."""
    table = _win_table()
    found: dict = {}
    orders: dict = {}
    k32 = _win_k32() if held is not None else None

    def order(p: int, s: str) -> Optional[int]:
        if (p, s) not in orders:
            orders[(p, s)] = _win_order(p, s)
        return orders[(p, s)]

    def hold(p: int, s: str) -> None:
        if k32 is None or held is None:
            return
        handle = k32.OpenProcess(
            _WIN_QUERY_LIMITED | _WIN_SYNCHRONIZE | _WIN_TERMINATE, 0, int(p))
        if not handle:
            return
        if _win_handle_start(k32, handle) == s:
            held.append(handle)
        else:
            k32.CloseHandle(handle)

    seen = {int(pid)} | set(known or {})
    todo = [(int(pid), start), *(known or {}).items()]
    while todo:
        above, above_start = todo.pop()
        above_order = order(above, above_start)
        if above_order is None:
            continue
        for child, (parent, child_start) in table.items():
            if parent != above or child in found or child in seen:
                continue
            child_order = order(child, child_start)
            if child_order is None or child_order <= above_order:
                continue
            found[child] = child_start
            hold(child, child_start)
            todo.append((child, child_start))
    return found


def _win_end(k32, pid: int, start: str, held: Optional[list] = None) -> bool:
    """End process ``(pid, start)`` through a handle whose start was checked.
    True when no process with that start runs afterwards. With *held*, the
    handle is appended to it instead of closed: the ended process then stays
    readable (start and creation order) and its pid is not reused, so the
    processes it started can still be told to be its children."""
    handle = k32.OpenProcess(
        _WIN_QUERY_LIMITED | _WIN_SYNCHRONIZE | _WIN_TERMINATE, 0, int(pid))
    if not handle:
        return process_start_text(pid) != start
    keep = False
    try:
        if _win_handle_start(k32, handle) != start:
            return True
        k32.TerminateProcess(handle, 1)
        keep = held is not None
        return k32.WaitForSingleObject(handle, int(_JOB_STOP_GRACE_S * 1000)) == 0
    finally:
        if keep and held is not None:
            held.append(handle)
        else:
            k32.CloseHandle(handle)


# How many times in all the tree of a stopped job is read, the read before the
# job is ended included, and how often that first read is tried.
_TREE_READS = 10
_PRESTOP_READ_TRIES = 3


def _stop_tree_windows(pid: int, start: str, log_path: Optional[Path]) -> str:
    """Stop the job *pid* and its tree when it still has *start*. The job is
    ended through the handle that proved its start, which is held throughout,
    so its pid cannot name another process meanwhile. Its descendants
    (:func:`_win_descendants`) are ended parents before children (creation
    order), each through its own handle whose start was checked
    (:func:`_win_end`). A handle to every process found is held until the end,
    and every read walks from all processes found so far, so the tree can be
    read again through processes that have ended (by this stop or on their
    own). The tree is read before the job is ended (tried up to
    :data:`_PRESTOP_READ_TRIES` times) and again after, also when that first
    read failed, then again until a read finds nothing new, at most
    :data:`_TREE_READS` reads in all; what each read finds is ended, also
    while the job has not ended yet. A job still running after a second grace
    is reported as running, with how many descendants ended. A
    descendant that survives, a tree whose last allowed read still found new
    processes, a tree whose last read failed, or one read only after the job
    ended is reported, never "stopped"."""
    import ctypes
    k32 = _win_k32()
    ctypes.set_last_error(0)
    handle = k32.OpenProcess(
        _WIN_QUERY_LIMITED | _WIN_SYNCHRONIZE | _WIN_TERMINATE, 0, int(pid))
    if not handle:
        error = ctypes.get_last_error()
        if error == 87:
            return "gone"
        return f"could not be opened (error {error}) - not signalled"
    try:
        live = _win_handle_start(k32, handle)
        if live is None:
            return "gone"
        if live != start:
            return "another process has this pid now - not signalled"
        unlisted = ""
        held: list = []
        tree: dict = {}
        left: list = []
        growing = False
        job_ended = False
        before_failed = ""
        try:
            batch: dict = {}
            for _attempt in range(_PRESTOP_READ_TRIES):
                try:
                    batch = _win_descendants(pid, start, held=held)
                    before_failed = ""
                    break
                except OSError as e:
                    before_failed = str(e)
                    time.sleep(0.1)
            how = "TerminateProcess through its checked handle"
            k32.TerminateProcess(handle, 1)
            job_ended = k32.WaitForSingleObject(handle, int(_JOB_STOP_GRACE_S * 1000)) == 0
            reads = 1
            while True:
                new = {p: s for p, s in batch.items() if p not in tree}
                tree.update(new)
                for p, s in sorted(new.items(),
                                   key=lambda ps: _win_order(ps[0], ps[1]) or 0):
                    if not _win_end(k32, p, s, held):
                        left.append(p)
                if reads >= _TREE_READS:
                    growing = bool(new)
                    break
                try:
                    batch = _win_descendants(pid, start, known=tree, held=held)
                except OSError as e:
                    unlisted = str(e)
                    break
                reads += 1
                unlisted = ""
                if not any(p not in tree for p in batch):
                    break
            if not job_ended:
                job_ended = k32.WaitForSingleObject(
                    handle, int(_JOB_STOP_GRACE_S * 1000)) == 0
        finally:
            for h in held:
                k32.CloseHandle(h)
        if not job_ended:
            return (f"still running after {how}; {len(tree) - len(left)} of its "
                    f"{len(tree)} descendant(s) ended")
        if left:
            return (f"the job ended ({how}) but {len(left)} of its {len(tree)} "
                    "descendant(s) still run: pid(s) " + ", ".join(str(p) for p in left))
        if unlisted:
            return (f"the job ended ({how}) but its descendants could not be listed "
                    f"({unlisted}), so they were not checked")
        if growing:
            return (f"the job ended ({how}) but its tree was still growing at the "
                    f"last of {reads} reads ({len(tree)} descendant(s) ended)")
        if before_failed:
            return (f"the job ended ({how}) and the {len(tree)} descendant(s) read "
                    f"after it were ended, but every read before it failed "
                    f"({before_failed}), so a descendant whose parent ended with the "
                    "job may not have been found")
        return f"stopped ({how}; {len(tree)} descendant(s) checked gone)"
    finally:
        k32.CloseHandle(handle)


def _group_alive(pgid: int) -> bool:
    """Whether process group *pgid* still has a member that has not ended.
    On Linux the members are read from /proc, where an ended member that its
    parent has not reaped yet (a zombie) is told apart; elsewhere a member is
    whatever ``killpg(pgid, 0)`` reaches."""
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    if not sys.platform.startswith("linux"):
        return True
    try:
        names = os.listdir("/proc")
    except OSError:
        return True
    for name in names:
        if not name.isdigit():
            continue
        try:
            with open(f"/proc/{name}/stat", "rb") as fh:
                fields = fh.read().rpartition(b")")[2].split()
        except OSError:
            continue
        if len(fields) > 2 and fields[2] == str(pgid).encode() and fields[0] not in (b"Z", b"X"):
            return True
    return False


def _stop_tree_posix(pid: int, start: str, log_path: Optional[Path]) -> str:
    """Stop the job *pid* and its process group (a coder job leads its own
    session) when it still has *start*: SIGTERM, then SIGKILL after a grace.
    The group is captured while the leader still has its recorded start, and
    signalled only while it still has a member (its id is not reused while it
    does), so a member that outlives the leader is reached too. A job that does
    not lead its own group is signalled alone, through a pidfd where there is
    one. The result says what was checked."""
    import signal
    fd = None
    if hasattr(os, "pidfd_open"):
        try:
            fd = os.pidfd_open(pid)
        except OSError:
            fd = None
    try:
        live = process_start_text(pid)
        if live != start:
            return ("gone" if live is None
                    else "another process has this pid now - not signalled")
        try:
            pgid = os.getpgid(pid)
        except OSError:
            return "gone"
        if process_start_text(pid) != start:
            return "gone"
        group = pgid == pid and pgid > 1 and pgid != os.getpgrp()

        def leader_alive() -> bool:
            return process_start_text(pid) == start

        def done() -> bool:
            return not leader_alive() and (not group or not _group_alive(pgid))

        for sig in (signal.SIGTERM, signal.SIGKILL):
            if done():
                break
            try:
                if group:
                    os.killpg(pgid, sig)
                elif fd is not None:
                    signal.pidfd_send_signal(fd, sig)
                else:
                    os.kill(pid, sig)
            except ProcessLookupError:
                pass
            except OSError as e:
                return f"could not be signalled: {e}"
            deadline = time.monotonic() + _JOB_STOP_GRACE_S
            while time.monotonic() < deadline and not done():
                time.sleep(0.05)
        if not done():
            what = ("the job" if leader_alive()
                    else f"a member of its process group {pgid}")
            return f"still running after SIGKILL: {what}"
        if group:
            return f"stopped (process group {pgid} checked empty)"
        return "stopped (the job only: it does not lead its own process group)"
    finally:
        if fd is not None:
            os.close(fd)


def stop_job_tree(pid: int, start: str, log_path: Optional[Path] = None) -> str:
    """Stop one recorded job and its process tree, never a process that does
    not have the recorded start. Returns the outcome text."""
    if sys.platform == "win32":
        return _stop_tree_windows(pid, start, log_path)
    return _stop_tree_posix(pid, start, log_path)


def stop_recorded_jobs(procs_dir: Optional[Path], server_pid: int,
                       server_start: Optional[str],
                       log_path: Optional[Path] = None,
                       here: Optional[str] = None) -> int:
    """Stop every coder job the dead server ``(server_pid, server_start)``
    recorded that still runs. Returns how many it stopped."""
    if procs_dir is None or not server_start:
        _log(log_path, "no process record of the server was given, so the coder "
                       "jobs it started cannot be found")
        return 0
    stopped = 0
    for pid, start in read_job_records(procs_dir, server_pid, server_start, log_path,
                                       here=here):
        outcome = stop_job_tree(pid, start, log_path)
        if outcome == "gone":
            continue
        _log(log_path, f"coder job pid {pid} of the dead server pid {server_pid}: {outcome}")
        if outcome.startswith("stopped"):
            stopped += 1
    return stopped


def _record_server(path: Path) -> Optional[tuple]:
    """``(pid, procs_start)`` from a crash marker or stopping record."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        pid = int(data["pid"])
        start = (data.get("context") or {}).get("procs_start")
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return None
    return (pid, start) if isinstance(start, str) and start else None


def stop_leftovers(crash_dir: Path, procs_dir: Path,
                   log_path: Optional[Path] = None,
                   here: Optional[str] = None) -> int:
    """At a server's start: stop the recorded coder jobs of every earlier
    server of this home that left a crash marker or stopping record and no
    longer runs. Returns how many it stopped."""
    stopped = 0
    try:
        records = sorted(crash_dir.glob("server-crash.*.marker")) + sorted(
            crash_dir.glob("server-crash.*.stopping"))
    except OSError:
        return 0
    for record in records:
        server = _record_server(record)
        if server is None:
            continue
        pid, start = server
        if process_start_text(pid) == start:
            continue
        stopped += stop_recorded_jobs(procs_dir, pid, start, log_path, here=here)
    return stopped


def _insecure_ssl_context() -> ssl.SSLContext:
    ctx = ssl.create_default_context()
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE
    return ctx


def probe_whoami(host: str, port: int, scheme: str, timeout: float) -> Optional[dict]:
    """One GET against the instance's own /whoami. None on any failure - a
    refused connection, a timeout, a non-200, an answer that is cut off, or an unparseable body all just
    mean "nothing answering yet". localm's own local CA is self-signed, so an
    https probe never verifies the certificate - the watchdog only needs to
    know the instance answered, not to validate the LAN-exposure cert chain."""
    _host = f"[{host}]" if ":" in host and not host.startswith("[") else host
    url = f"{scheme}://{_host}:{port}/whoami"
    try:
        req = urllib.request.Request(
            url, headers={"User-Agent": "localm-crash-watchdog"})
        handlers = [urllib.request.ProxyHandler({})]
        if url.startswith("https://"):
            handlers.append(urllib.request.HTTPSHandler(context=_insecure_ssl_context()))
        opener = urllib.request.build_opener(*handlers)
        with opener.open(req, timeout=timeout) as resp:
            if resp.status != 200:
                return None
            return json.loads(resp.read().decode("utf-8"))
    except (urllib.error.URLError, http.client.HTTPException, TimeoutError, OSError, ValueError):
        return None


def poll_for_new_instance(host: str, port: int, scheme: str, old_instance_id: str,
                          crash_dir: Path, *, deadline_s: float, poll_interval: float,
                          request_timeout: float, log_path: Optional[Path]
                          ) -> Optional[tuple]:
    """Poll /whoami until it answers with an instance_id other than
    *old_instance_id*, or *deadline_s* elapses. Returns (new_instance_id,
    new_pid) once that instance's own crash marker names a pid (arm_crash_guard
    writes the marker before the server can answer /whoami at all, so a
    responding new instance always has one), else None on timeout."""
    deadline = time.monotonic() + deadline_s
    while True:
        body = probe_whoami(host, port, scheme, request_timeout)
        if body is not None:
            new_id = body.get("instance_id")
            if new_id and new_id != old_instance_id:
                new_pid = read_marker_pid(marker_path(crash_dir, new_id))
                if new_pid is not None:
                    return (new_id, new_pid)
        if time.monotonic() >= deadline:
            return None
        time.sleep(min(poll_interval, max(0.0, deadline - time.monotonic())))


def restart_history_from_string(raw: str) -> list:
    """Parse the comma-separated epoch-seconds list carried in
    LOCALM_CRASH_WATCHDOG_HISTORY. An unparseable entry is dropped rather
    than failing the whole history, since a corrupt env var must never block
    a genuine crash recovery."""
    out = []
    for part in raw.split(","):
        part = part.strip()
        if part:
            try:
                out.append(float(part))
            except ValueError:
                continue
    return out


def storm_active(history: list, now_epoch: float) -> bool:
    recent = [t for t in history if now_epoch - t < _STORM_WINDOW_S]
    return len(recent) >= _STORM_LIMIT


_DEBUG_ENV = "LOCALM_DEBUG"


def relaunch_env(base, history: list) -> dict:
    """The environment of the relaunched server: *base* with the restart
    *history* set, and, when ``LOCALM_DEBUG`` names the dead server's debug log
    file, set to ``1`` instead, so the relaunched server keeps debug on in a
    log file of its own and the dead server's log stays as it ended."""
    env = dict(base)
    env[_HISTORY_ENV] = ",".join(f"{t:.3f}" for t in history)
    if env.get(_DEBUG_ENV, "").strip().lower() not in ("", "1", "true", "yes"):
        env[_DEBUG_ENV] = "1"
    return env


def relaunch(argv: list, *, restart_history: list, now_epoch: float,
            log_path: Optional[Path], extra_env: Optional[dict] = None,
            started: Optional[list] = None) -> Optional[int]:
    """Start *argv* detached, with the creation flags of a process meant to
    outlive its spawner. The updated restart history is set on the child's
    environment (a plain Popen, unlike os.execv, does not inherit implicitly)
    so the watchdog THAT process spawns for itself can see how many
    relaunches already happened in this window. *extra_env* is set on the
    child too; its Popen is appended to *started*. Returns the new process's
    pid, or None on failure."""
    kept = [t for t in restart_history if now_epoch - t < _STORM_WINDOW_S]
    kept.append(now_epoch)
    env = relaunch_env(os.environ, kept)
    env.update(extra_env or {})
    kwargs = dict(stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                  stderr=subprocess.DEVNULL, close_fds=True, env=env)
    if sys.platform == "win32":
        kwargs["creationflags"] = (
            getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
            | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x00000200))
    else:
        kwargs["start_new_session"] = True
    try:
        proc = subprocess.Popen(argv, **kwargs)
    except OSError as e:
        _log(log_path, f"relaunch failed to start: {e}")
        return None
    _log(log_path, f"relaunched (pid {proc.pid}): {argv!r}")
    if started is not None:
        started.append(proc)
    return proc.pid


def run(*, pid: int, host: str, port: int, scheme: str, instance_id: str,
       crash_dir: Path, relaunch_argv: list, restart_history: list,
       poll_interval: float, grace_s: float, request_timeout: float,
       log_path: Optional[Path], procs_dir: Optional[Path] = None,
       server_start: Optional[str] = None, procs_here: Optional[str] = None,
       up_for: float = 0.0, restarted: bool = False, told: Optional[_Told] = None) -> int:
    """Watch exactly one pid/instance until ONE of the module's conditions holds, then
    return - this watchdog never follows a transition to a new pid. Whatever
    replaces the watched instance (a relaunch this call performs, or an
    ordinary restart/update already in flight) goes through run_server()
    again on its own, which spawns ITS OWN fresh watchdog - so two watchdogs
    racing to watch the same replacement is avoided by each one retiring as
    soon as it sees a replacement exists, rather than adopting it."""
    _log(log_path,
        f"watching pid {pid} (instance {instance_id!r}) on "
        f"{scheme}://{host}:{port}")

    proc_handle = None
    if sys.platform == "win32":
        try:
            import ctypes
            PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
            proc_handle = ctypes.windll.kernel32.OpenProcess(
                PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
        except Exception:
            pass

    marker = marker_path(crash_dir, instance_id)
    stopping = stopping_path(crash_dir, instance_id)
    record = record_path(crash_dir, instance_id)
    start = server_start or process_start_text(pid)
    try:
        watch_started = time.monotonic()
        while pid_alive(pid):
            # A restart writes the record before it removes the marker: read in this
            # order, "both are gone" is never true in between.
            marked = marker.exists() or stopping.exists()
            if record.exists():
                break
            if not marked:
                _log(log_path,
                    f"{marker.name} is gone while pid {pid} is still running - "
                    "the instance restarted in place or is stopping cleanly. "
                    "Nothing to watch.")
                return EXIT_OK
            # A restart writes its record moments before it re-execs.
            waited = time.monotonic() + poll_interval
            while time.monotonic() < waited and not record.exists():
                time.sleep(min(_RECORD_POLL_S, poll_interval))
        watched_for = up_for + time.monotonic() - watch_started
        if record.exists():
            return watch_restart(
                pid=pid, server_start=start, crash_dir=crash_dir, instance_id=instance_id,
                relaunch_argv=relaunch_argv, restart_history=restart_history,
                log_path=log_path, procs_dir=procs_dir, procs_here=procs_here, host=host,
                port=port, scheme=scheme, request_timeout=request_timeout)

        exit_code = None
        if proc_handle:
            try:
                import ctypes
                import ctypes.wintypes
                code = ctypes.wintypes.DWORD()
                if ctypes.windll.kernel32.GetExitCodeProcess(proc_handle, ctypes.byref(code)):
                    exit_code = code.value
            except Exception:
                pass
    finally:
        if proc_handle:
            try:
                import ctypes
                ctypes.windll.kernel32.CloseHandle(proc_handle)
            except Exception:
                pass

    try:
        stop_recorded_jobs(procs_dir, pid, server_start, log_path, here=procs_here)
    except Exception as e:
        _log(log_path, f"stopping the coder jobs of pid {pid} failed: "
                       f"{type(e).__name__}: {e}")

    if not marker.exists():
        _log(log_path,
            f"pid {pid} is gone and {marker.name} is gone - this was "
            "a clean, intentional shutdown. Nothing to recover.")
        return EXIT_OK

    # STATUS_CONTROL_C_EXIT (0xC000013A) or DBG_CONTROL_C (0x40010004) /
    # DBG_CONTROL_BREAK (0x40010008): intentional Ctrl+C or console window close.
    if exit_code in (0xC000013A, 0x40010004, 0x40010008):
        try:
            marker.unlink()
        except OSError:
            pass
        try:
            trace_path(crash_dir, instance_id).unlink()
        except OSError:
            pass
        _log(log_path,
            f"pid {pid} exited with console interrupt/close code 0x{exit_code:08X} - "
            "intentional stop. Nothing to recover.")
        return EXIT_OK

    if exit_code is None:
        _log(log_path, f"pid {pid} is gone; its exit code could not be read")
    else:
        _log(log_path, f"pid {pid} is gone with exit code {exit_code} "
                       f"(0x{exit_code:08X}) after {watched_for:.1f}s watched")
        if marker_allows_exit_record(marker):
            write_exit_record(crash_dir, instance_id, pid=pid,
                              exit_code=exit_code, watched_for_s=watched_for,
                              log_path=log_path)
    _log(log_path, f"waiting up to {grace_s}s for a "
                   "replacement to come up on its own")
    replacement = poll_for_new_instance(
        host, port, scheme, instance_id, crash_dir, deadline_s=grace_s,
        poll_interval=poll_interval, request_timeout=request_timeout,
        log_path=log_path)
    if replacement is not None:
        new_id, new_pid = replacement
        _log(log_path,
            f"replacement instance {new_id!r} (pid {new_pid}) is already "
            "up with its own watchdog - nothing more for this one to do")
        return EXIT_OK

    if not marker.exists():
        remove_exit_record(crash_dir, instance_id, log_path)
        _log(log_path,
            f"no replacement appeared and {marker.name} is gone - this was "
            "a clean, intentional shutdown. Nothing to recover.")
        return EXIT_OK

    if watched_for < _MIN_UPTIME_TO_RELAUNCH_S and not restarted:
        _log(log_path,
            f"{marker.name} is still present, but the process died "
            f"{watched_for:.1f}s after this watchdog started watching - it "
            f"never finished starting up, so a relaunch would run the same "
            f"startup and die the same way. NOT relaunching; the crash "
            f"marker and any trace file are left in place for the next "
            f"manual start to report.")
        return EXIT_DIED_ON_STARTUP

    now = time.time()
    if storm_active(restart_history, now):
        _log(log_path,
            f"{marker.name} is still present (no clean shutdown) but "
            f"{_STORM_LIMIT} relaunches already happened in the last "
            f"{_STORM_WINDOW_S:.0f}s - not relaunching again. Giving up; "
            "the crash marker and any trace file are left in place for "
            "the next manual start to report.")
        return EXIT_STORM_CAPPED

    _log(log_path,
        f"{marker.name} is still present - the process died without a "
        "clean shutdown. Relaunching.")
    new_os_pid = relaunch(relaunch_argv, restart_history=restart_history,
                          now_epoch=now, log_path=log_path,
                          extra_env=told.env() if told else None)
    if new_os_pid is None:
        return EXIT_RELAUNCH_FAILED
    _log(log_path,
        f"relaunch (pid {new_os_pid}) started - it will spawn its own "
        "watchdog on startup. This watchdog's job is done.")
    return EXIT_OK


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="Watch a localm server pid; relaunch it once if it "
                    "dies without a clean shutdown.")
    ap.add_argument("--pid", required=True, type=int)
    ap.add_argument("--host", required=True)
    ap.add_argument("--port", required=True, type=int)
    ap.add_argument("--scheme", default="http", choices=("http", "https"))
    ap.add_argument("--instance-id", required=True)
    ap.add_argument("--crash-dir", required=True, type=Path)
    ap.add_argument("--relaunch-argv", required=True,
                    help="JSON-encoded list, e.g. '[\"python\",\"-m\",\"localm\"]'")
    ap.add_argument("--restart-history", default="",
                    help="Comma-separated epoch-seconds list, normally set "
                        "via LOCALM_CRASH_WATCHDOG_HISTORY rather than by hand.")
    ap.add_argument("--poll-interval", type=float, default=DEFAULT_POLL_INTERVAL_S)
    ap.add_argument("--grace", type=float, default=DEFAULT_GRACE_S)
    # Seconds the server had been serving before this watchdog started.
    ap.add_argument("--up-for", type=float, default=0.0)
    ap.add_argument("--restarted", action="store_true",
                    help="A restart started the watched server.")
    ap.add_argument("--listen", action="store_true",
                    help="The server tells its loaded model on standard input.")
    ap.add_argument("--request-timeout", type=float, default=DEFAULT_REQUEST_TIMEOUT_S)
    ap.add_argument("--log-file", type=Path, default=None)
    ap.add_argument("--procs-dir", type=Path, default=None,
                    help="localm's process record folder (.localm-run).")
    ap.add_argument("--procs-here", default=None,
                    help="The machine and folder id that names the record's files.")
    ap.add_argument("--server-start", default=None,
                    help="The watched server's start as its process record names it.")
    args = ap.parse_args(argv)

    try:
        relaunch_argv = json.loads(args.relaunch_argv)
        if not isinstance(relaunch_argv, list) or not relaunch_argv:
            raise ValueError("relaunch-argv must be a non-empty JSON list")
    except ValueError as e:
        _log(args.log_file, f"bad --relaunch-argv: {e}")
        return EXIT_RELAUNCH_FAILED

    restart_history = restart_history_from_string(
        args.restart_history or os.environ.get(_HISTORY_ENV, ""))

    return run(pid=args.pid, host=args.host, port=args.port, scheme=args.scheme,
              instance_id=args.instance_id, crash_dir=args.crash_dir.resolve(),
              relaunch_argv=relaunch_argv, restart_history=restart_history,
              poll_interval=args.poll_interval, grace_s=args.grace,
              request_timeout=args.request_timeout, log_path=args.log_file,
              procs_dir=args.procs_dir, server_start=args.server_start,
              procs_here=args.procs_here, up_for=args.up_for, restarted=args.restarted,
              told=_Told(0) if args.listen else None)


if __name__ == "__main__":
    raise SystemExit(main())
