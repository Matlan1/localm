# SPDX-License-Identifier: AGPL-3.0-or-later
"""What the commands a run waits for leave running.

A command that starts a server and ends leaves the server. Every command of a run is
given a label (:data:`localm.procs.LABEL_ENV`), which each program it starts inherits.
After it has ended, and its result has been given, one thread looks for programs that
carry the label: :data:`FIRST_LOOK_S` seconds later, one search for every command that
ended meanwhile, and again :data:`SECOND_LOOK_S` seconds after that when something was
there. What still runs then becomes a background job of the run
(:class:`~.background.LeftJob`). :func:`settle` looks at once; every end of a run calls it.
"""

from __future__ import annotations

import contextlib
import os
import sys
import threading
import time
from contextvars import ContextVar
from pathlib import Path
from typing import Any, Optional

from localm import procs

FIRST_LOOK_S = 0.3
SECOND_LOOK_S = 2.0
# How many searches may end before they have read every program, for one command.
UNFINISHED_LOOKS = 3

ANY = object()

_run: ContextVar[Optional[str]] = ContextVar("coder_run", default=None)
_written: ContextVar[Optional[str]] = ContextVar("coder_command_written", default=None)

_ended: list[Command] = []
_lock = threading.Lock()            # guards _ended and _thread
_look_lock = threading.Lock()       # one look at a time; taken before _lock and a job's lock
_wake = threading.Event()
_thread: Optional[threading.Thread] = None


@contextlib.contextmanager
def of_run(owner: Optional[str]):
    """While entered on this thread, a command belongs to the run of *owner*
    (``Agent.job_owner``). A command of no run is not followed."""
    token = _run.set(owner)
    try:
        yield
    finally:
        _run.reset(token)


@contextlib.contextmanager
def written(command: str):
    """While entered on this thread, *command* is what a listing calls the command."""
    token = _written.set(command)
    try:
        yield
    finally:
        _written.reset(token)


class Command:
    """One command from before its start to the look at what it left. *env* gets the
    label. Call :meth:`started` with its pid, set :attr:`code` when it ended by itself,
    and call :meth:`ended`."""

    def __init__(self, env: dict, argv: Any, cwd: Path | str) -> None:
        self.owner = _run.get()
        self.label = procs.new_label()
        self.name = _written.get() or (argv if isinstance(argv, str) else " ".join(
            [os.path.basename(str(argv[0])), *map(str, argv[1:])]))
        self.cwd = str(cwd)
        self.code: Optional[int] = None
        self.root: tuple = ()
        self.due = 0.0
        self.seen = False
        self.unfinished = 0
        if self.owner is not None:
            procs.add_label(env, self.label)

    def started(self, pid: int) -> None:
        if self.owner is not None:
            self.root = procs.key_of(pid) or (pid, (procs.key_of(os.getpid()) or (0, "0"))[1])

    def ended(self) -> None:
        """Have it looked at. Without a :attr:`code` it was stopped: what it left is
        ended then."""
        global _thread
        if not self.root:
            return
        from .background import get_registry
        get_registry()              # its exit hook ends what is found
        self.due = time.monotonic() + (0.0 if self.code is None else FIRST_LOOK_S)
        with _lock:
            _ended.append(self)
            if _thread is None or not _thread.is_alive():
                _thread = threading.Thread(target=_follow, name="coder-leftovers", daemon=True)
                _thread.start()
        _wake.set()


def pending(owner: Any = ANY) -> bool:
    """Whether a command of *owner* (default: of any run) that ended has not been looked at yet."""
    with _lock:
        return any(owner is ANY or c.owner == owner for c in _ended)


def _follow() -> None:
    global _thread
    while True:
        with _lock:
            if not _ended:
                _thread = None
                return
            wait = min(c.due for c in _ended) - time.monotonic()
        if wait > 0:
            _wake.wait(wait)
            _wake.clear()
            continue
        try:
            _look()
        except Exception:
            _log().warning("coder: the look at what commands left running failed", exc_info=True)
            time.sleep(SECOND_LOOK_S)


def settle(owner: Any = ANY, registry=None) -> None:
    """Look now at every command of *owner* (default: of every run) that was not looked
    at to the end, and make what still runs a job. Never raises."""
    try:
        _look(owner, now=True, registry=registry)
    except Exception:
        _log().warning("coder: what commands left running could not be looked at", exc_info=True)


def end_in(folder: Path) -> None:
    """End what commands that ran in *folder* or below it left running and nobody kept."""
    run = _run.get()
    settle(ANY if run is None else run)
    from .background import LeftJob, get_registry
    registry = get_registry()
    for job in map(registry.get, registry.ids(kind="shell")):
        if (isinstance(job, LeftJob) and job.active and job.disposition != "keep"
                and Path(job.cwd).is_relative_to(folder)):
            job.kill()


def _look(owner: Any = ANY, now: bool = False, registry=None) -> None:
    with _look_lock:
        at = time.monotonic()
        with _lock:
            batch = [c for c in _ended if (owner is ANY or c.owner == owner) and (now or c.due <= at)]
        if not batch:
            return
        try:
            found, unread = procs.find_labelled({c.label: c.root[1] for c in batch}, ())
        except OSError as e:
            found, unread = {}, [(0, str(e))]
        for command in batch:
            try:
                if not _settled(command, found.get(command.label), bool(unread), now, registry):
                    command.due = time.monotonic() + SECOND_LOOK_S
                    continue
            except Exception:
                _log().warning("coder: what a command left running cannot be followed: %s",
                               command.name[:200], exc_info=True)
            with _lock:
                _ended.remove(command)


def _settled(command: Command, keys, unread: bool, now: bool, registry) -> bool:
    """Whether nothing more is to be looked at for *command*, of whose programs *keys*
    were found."""
    if keys and command.code is None:
        procs.end_labelled({command.label: (*command.root, _session())})
        return True
    if keys and (now or command.seen):
        _adopt(command, keys, registry)
        return True
    if keys:
        command.seen = True
        return False
    if unread:
        command.unfinished += 1
        if not now and command.unfinished < UNFINISHED_LOOKS:
            return False
        _log().warning("coder: whether a command left a program running could not be told: %s",
                       command.name[:200])
    return True


def _adopt(command: Command, keys, registry) -> None:
    from . import ports
    from .background import LeftJob, get_registry
    job = LeftJob(command.name, command.cwd, root=command.root, mark=command.label,
                  session=_session(), owner=command.owner, exit_code=command.code or 0)
    if not job.find(keys):
        return
    (registry or get_registry()).adopt(job)
    # No thread starts any more while the interpreter ends: the caller ends the job then.
    with contextlib.suppress(RuntimeError):
        job.start_watcher()
        ports.watch(job)
    try:
        for pid in job.pids:
            procs.record(pid, purpose="coder shell")
    except OSError as e:
        _log().warning("coder: %s is not ended should LocaLM crash, its record cannot be "
                       "written: %s", job.id, e)


def _session() -> int:
    """The session of a command that a run waits for: that of this process."""
    return 0 if sys.platform == "win32" else os.getsid(0)


def _log():
    from localm.debuglog import logger
    return logger
