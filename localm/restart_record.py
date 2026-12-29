# SPDX-License-Identifier: AGPL-3.0-or-later
"""The record of a restart that is under way: ``server-restart.<instance id>.json``
in the run folder of the data folder.

A server writes it in place of its crash marker before it re-execs itself
(:func:`hand_over`). While it is there, the crash watchdog keeps watching and
starts the server again when the new process is gone. The new process writes its
own pid into it at the start of its command line (:func:`take_over`) and
deletes it once its own crash guard is armed (:func:`done`). A stop by a person
deletes it. It holds no content of the user: pids, times, the port, the folder
the server serves and the variables a restart sets.

``scripts/crash_recovery_watchdog.py`` reads the same file without importing
localm. Standard library only; nothing of localm is imported at import time.
"""

from __future__ import annotations

import json
import os
import signal
import sys
import threading
import time
from pathlib import Path

#: Names the record of the restart this process came from, until it is armed.
ENV = "LOCALM_RESTART_RECORD"
_PREFIX = "server-restart."
#: A record with no living watchdog and no living successor is left over after this.
_LEFTOVER_AFTER_S = 120.0
_STOP_SIGNALS = ("SIGINT", "SIGTERM", "SIGHUP", "SIGBREAK")

#: The record this process came from, and the handlers :func:`take_over` replaced.
_own: Path | None = None
_previous: dict = {}


def path(crash_dir, instance_id: str) -> Path:
    return Path(crash_dir) / f"{_PREFIX}{instance_id}.json"


def read(record) -> dict | None:
    """The record at *record*, or None when there is none or it cannot be read."""
    try:
        data = json.loads(Path(record).read_text(encoding="utf-8"))
    except (OSError, ValueError, RecursionError):
        return None
    return data if isinstance(data, dict) else None


def write(record, data: dict) -> None:
    """Write *data* as the record, replacing it in one step. Raises OSError."""
    record = Path(record)
    temp = record.with_name(f"{record.name}.{os.getpid()}.tmp")
    temp.write_text(json.dumps(data), encoding="utf-8")
    os.replace(temp, record)


def hand_over(crash_dir, instance_id: str, *, port, root_dir, watchdog_pid,
              variables: dict) -> Path | None:
    """Write the record of a restart of the instance *instance_id* and remove its crash
    marker, in that order, so that one of the two is always there. *variables* are the
    ones the restart sets for the next process. Returns the record's path, or None when
    the instance has no crash marker. Raises OSError when the record cannot be written;
    the marker is left then."""
    from localm import procid
    marker = Path(crash_dir) / f"server-crash.{instance_id}.marker"
    if not marker.exists():
        return None
    armed = read(marker) or {}
    record = path(crash_dir, instance_id)
    watchdog = None
    if watchdog_pid:
        watchdog = {"pid": watchdog_pid, "identity": procid.process_start_identity(watchdog_pid)}
    write(record, {"instance_id": instance_id, "at": time.time(), "port": port,
                   "root_dir": str(root_dir or ""), "watchdog": watchdog, "successor": None,
                   "variables": variables, "marker": armed,
                   "diagnostics": armed.get("diagnostics")})
    marker.unlink(missing_ok=True)
    return record


def take_over(argv) -> None:
    """Called at the start of the command line (``localm/cli/__init__.py``) with
    ``sys.orig_argv``. In a process a restart started (``LOCALM_RESTART_RECORD`` set):
    in the server (a ``gui`` or ``serve`` command) write this process into the record
    and, until :func:`restore_signals`, have Ctrl+C, SIGTERM, SIGHUP and SIGBREAK delete
    it before they do what they did before; in every such process the stop signals the
    old server held back are let through. A record that is gone was deleted by a stop:
    the server then ends with status 0. Raises nothing but that SystemExit."""
    global _own
    named = os.environ.get(ENV, "")
    if not named:
        return
    try:
        from localm import procs
        if procs._purpose(argv) not in ("gui", "serve"):
            return
        record = Path(named)
        if not os.path.lexists(record):
            _stopped_before_the_start()
        data = read(record)
        if data is None:
            return
        from localm import procid
        data["successor"] = {"pid": os.getpid(),
                             "identity": procid.process_start_identity(os.getpid())}
        _own = record
        _handle_stops()
        # Written into the file that is there: one deleted meanwhile is not made again.
        with open(record, "r+", encoding="utf-8") as f:
            f.write(json.dumps(data))
            f.truncate()
    except FileNotFoundError:
        _stopped_before_the_start()
    except Exception as e:
        print(f"[localm] the record of this restart cannot be updated: {e}", file=sys.stderr)
    finally:
        _unblock()


def _stopped_before_the_start() -> None:
    os.environ.pop(ENV, None)
    print("[localm] LocaLM was stopped while it restarted.", file=sys.stderr)
    sys.exit(0)


def _handle_stops() -> None:
    for name in _STOP_SIGNALS:
        number = getattr(signal, name, None)
        if number is None:
            continue
        try:
            _previous[number] = signal.signal(number, _stopped)
        except (ValueError, OSError):
            continue


def _stopped(number, frame) -> None:
    """A person's stop before this server is armed: delete the record, then do what the
    signal did before."""
    before = _previous.get(number, signal.SIG_DFL)
    _delete(_own)
    restore_signals()
    if callable(before):
        before(number, frame)
    elif before != signal.SIG_IGN:
        signal.raise_signal(number)


def restore_signals() -> None:
    """Give the signals :func:`take_over` handles their earlier handlers. On the main
    thread only, where a handler can be set; elsewhere nothing happens and they stay
    handled. Never raises."""
    if threading.current_thread() is not threading.main_thread():
        return
    while _previous:
        number, before = _previous.popitem()
        try:
            signal.signal(number, before if before is not None else signal.SIG_DFL)
        except (ValueError, OSError, TypeError):
            continue


def block_stops():
    """Hold back the stop signals of this thread over a re-exec, so that one sent while
    the new program starts reaches its handlers (POSIX; a no-op on Windows). Returns what
    :func:`unblock_stops` takes."""
    if not hasattr(signal, "pthread_sigmask"):
        return None
    numbers = [getattr(signal, n) for n in _STOP_SIGNALS if hasattr(signal, n)]
    return signal.pthread_sigmask(signal.SIG_BLOCK, numbers)


def unblock_stops(before) -> None:
    """Undo :func:`block_stops` after a re-exec that did not happen."""
    if before is not None:
        signal.pthread_sigmask(signal.SIG_SETMASK, before)


def _unblock() -> None:
    if hasattr(signal, "pthread_sigmask"):
        signal.pthread_sigmask(signal.SIG_UNBLOCK,
                               [getattr(signal, n) for n in _STOP_SIGNALS if hasattr(signal, n)])


def pending() -> bool:
    """Whether this process came from a restart whose record it has not deleted."""
    return _own is not None


def done() -> None:
    """This server is armed, or ends by a clean stop: delete the record it came from.
    Never raises."""
    global _own
    restore_signals()
    if _own is not None:
        _delete(_own)
        _own = None
    os.environ.pop(ENV, None)


def cancel(crash_dir, instance_ids=(), pids=()) -> list:
    """A person stops the instances *instance_ids* or the processes *pids*: delete their
    records, and those whose new process is one of *pids*, so that nothing starts them
    again. Returns what the deleted records held. Never raises."""
    ids, processes = set(instance_ids), set(pids)
    wanted = [record for record, data in _records(crash_dir)
              if data.get("instance_id") in ids
              or (isinstance(data.get("successor"), dict) and data["successor"].get("pid") in processes)]
    wanted += [r for r in (path(crash_dir, i) for i in ids if i) if r not in wanted]
    return [data for data in map(_delete, wanted) if data is not None]


def _delete(record) -> dict | None:
    """Delete the record at *record* and return what it held, or None when there was
    none. It is renamed away first, so that nothing is written into it after it was
    read. Another program that holds the file is waited for up to a second."""
    if record is None:
        return None
    record = Path(record)
    taken = record.with_name(f"{record.name}.stopped")
    error = None
    for _ in range(10):
        try:
            os.replace(record, taken)
            break
        except FileNotFoundError:
            return None
        except OSError as e:
            error = e
            time.sleep(0.1)
    else:
        print(f"[localm] {record} cannot be deleted: {error}", file=sys.stderr)
        return None
    data = read(taken) or {}
    try:
        taken.unlink(missing_ok=True)
    except OSError as e:
        print(f"[localm] {taken} cannot be deleted: {e}", file=sys.stderr)
    return data


def _records(crash_dir) -> list:
    try:
        found = sorted(Path(crash_dir).glob(f"{_PREFIX}*.json"))
    except OSError:
        return []
    return [(record, data) for record in found if (data := read(record)) is not None]


def _lives(who) -> bool:
    """Whether the process *who* (``{"pid", "identity"}``) is still that process. True
    when that cannot be told."""
    from localm import procid
    if not isinstance(who, dict) or not procid.is_pid(who.get("pid")):
        return False
    if not procid.pid_alive(int(who["pid"])):
        return False
    return not procid.start_identity_differs(who.get("identity"),
                                             procid.process_start_identity(int(who["pid"])))


def records(crash_dir) -> list:
    """What every record of a restart under way holds."""
    return [data for _record, data in _records(crash_dir)]


def running(data: dict) -> dict | None:
    """``{"pid", "identity"}`` of the new process of the record *data* when it runs and its
    start time is known, so that it can be ended without ending another process that has
    its pid now; else None."""
    who = data.get("successor")
    if isinstance(who, dict) and who.get("identity") and _lives(who):
        return who
    return None


def leftovers(crash_dir) -> list:
    """``[(path, data), ...]`` of the records nothing acts on any more: older than two
    minutes, neither their watchdog nor their new process runs, and not the one this
    process came from."""
    now = time.time()
    return [(record, data) for record, data in _records(crash_dir)
            if record != _own and str(record) != os.environ.get(ENV)
            and now - float(data.get("at") or 0) > _LEFTOVER_AFTER_S
            and not _lives(data.get("watchdog")) and not _lives(data.get("successor"))]


def to_marker(crash_dir, record, data: dict) -> None:
    """Turn the record at *record* back into the crash marker it replaced, so that the
    next start reports the restart as a crash. Never raises."""
    marker = Path(crash_dir) / f"server-crash.{data.get('instance_id')}.marker"
    try:
        write(marker, data.get("marker") or {})
    except OSError as e:
        print(f"[localm] {marker} cannot be written: {e}", file=sys.stderr)
        return
    _delete(record)
