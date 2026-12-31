# SPDX-License-Identifier: AGPL-3.0-or-later
"""The program that carries an update out, shipped with the release it installs.

The installed version extracts the release into ``<id>/new``, copies this package to
``<id>/applier`` and runs it twice with its base Python, ``-I -S``:

- ``check <root> <id>``, while localm runs: lists the files of the user the update
  replaces; downloads nothing and changes nothing of the install. Result in
  ``<id>/check.json``; exit status 0, else refused with the reason.
- ``apply <root> <id> [<command line>]``, as the last act of the installed version: reads
  the hand-off (:data:`HANDOFF_KEYS`) as one JSON line on standard input, takes the lock, writes the
  record in phase ENDING and prints ``ready`` on standard output. Then it waits, without
  a time limit, until the process that handed the update over has ended; in mode
  ``command`` also until the waiting ``localm update`` reports at the gate of
  ``localm/__init__.py``. It prepares the steps (:func:`.steps_update.prepare`, unless
  ``<id>`` already holds them), ends every other process of localm that was confirmed (in
  mode ``server`` also what that server re-executed into, waiting at the gate or not)
  and goes through MOVING, STEPS, STARTING and DONE; in mode ``server`` it starts the
  new version itself with the server's command line and waits, without a time limit
  while it runs, until it answers. Any failure puts the old version back
  (:func:`.steps_update.put_back`) and, in mode ``server``, starts it again. The
  outcome is written to
  :data:`RESULT` in the data folder's ``updates`` folder. Exit status 0 when the new
  version runs, 1 when the old one does or the install could not be put back, 3 when
  another process is updating the install. While it prepares, the update can be stopped:
  by closing the window, or by ending the waiting ``localm update`` (Ctrl+C) at a
  terminal; the old version then stays.

In mode ``server`` the progress shows in a small window (:mod:`.window`), which also asks
"Try again" or "Cancel" about a held file or a process that does not end; where no window
can be shown the update goes on without it and says so in its log.

A release that ships no update program of its own (an older one, chosen with ``localm
update --to``) is installed by this program, copied there by the installed version
(:func:`is_older`): its files by its own list, its Python packages from its own lock, and
the rest by that release when it starts, where it does (``steps_update.prepare``
*older*).
"""

from __future__ import annotations

import http.client
import json
import os
import re
import sys
import threading
import time
import urllib.request
from pathlib import Path
from typing import Callable, Optional

from . import (disk, job, mover, restoring, shared, steps, steps_data, steps_probe, steps_update,
               window)

#: In the update's folder: what ``check`` found.
CHECK = "check.json"
#: In ``<data folder>/updates``: how the last update ended.
RESULT = "update-result.json"
#: The keys of the hand-off. ``mode``: ``server`` (a server restarts into the update
#: and is let through at STARTING) or ``command`` (``localm update`` waits for it).
#: ``starter``: ``<pid>-<start>`` of the process that starts this one; ``confirmed``:
#: the same of each process the user agreed to end; ``home``: the data folder;
#: ``old``, ``new``: the versions; ``watch``: ``{"host", "port", "scheme"}`` of the
#: server. The command line that starts the old version again, when the new one was let
#: through and failed, follows the id on the command line of ``apply``.
HANDOFF_KEYS = frozenset({"mode", "starter", "confirmed", "home", "old", "new", "watch"})
#: The keys a hand-off may carry besides :data:`HANDOFF_KEYS`. ``restarting``:
#: ``[<pid>-<start>, purpose]`` of each other server that was asked to restart into the
#: update.
#: ``ancestors``: ``<pid>-<start>`` of each process above the starter that goes on
#: running and is neither ended nor named: a :data:`LAUNCHER` (it shows the window of the
#: app), the ``localm update`` that waits for the update, and the programs between them
#: that have no file of their own. Any other process listed there is ended only when the
#: user agreed, like every other process.
#: ``ask``: true when, in mode ``command``, the user is at the terminal of ``localm
#: update`` and is asked "Try again" or "Cancel" about what is in the way.
#: ``downgrade``: true when *new* is older than *old*; the outcome then says "Went back to".
MORE_KEYS = frozenset({"restarting", "ancestors", "ask", "downgrade"})
#: In the environment of ``apply``: the working folder of the server that hands the
#: update over, where the update starts localm again. An environment variable, not a key
#: of the hand-off, which an older applier would refuse.
SERVER_CWD = "LOCALM_SERVER_CWD"
SERVER, COMMAND = "server", "command"
#: The purpose of the process that shows the window of the app.
LAUNCHER = "launcher"
#: In the update's folder: the JSON list of ``<pid>-<start>`` of each other server that
#: was asked to restart and did not; the update does not wait for it.
NOT_RESTARTING = "not-restarting"
#: Mode ``command``: seconds the waiting ``localm update`` has to report at the gate once
#: the process that handed the update over has ended.
ARRIVE_S = 120.0
#: Seconds another server that was asked to restart has to wait at the gate.
RESTART_S = 30.0
#: Seconds a process of localm has to end when asked before it is ended harder.
END_S = 20.0
#: Below this many seconds a waiting ``localm update`` that ends was ended (``_WAIT_S``).
GIVES_UP_S = 3500.0
#: Seconds preparing may take where there is no window and no terminal to stop it from.
UNSEEN_S = 6 * 3600.0
#: Why an update the person stopped was not started.
STOPPED = "you stopped it"
#: Seconds after which a wait for the process that handed the update over is said.
SAY_WAIT_S = 3.0
#: Seconds the new version may show no running process after the process the update
#: started ended with status 0 (a re-exec of itself) before it counts as ended.
GONE_S = 5.0
_LINES = 40
_VERSION = re.compile(r"[0-9A-Za-z][0-9A-Za-z.+_-]{0,63}")


#: Why an install without its uv is not updated.
NO_UV = "the uv of this install cannot be found; run setup again"


class Abandoned(Exception):
    """The update was not started: nothing of the install was changed."""


def _procs():
    """The process record of this build (``localm/procs.py`` beside this package).
    Raises :class:`Abandoned` when the build has none."""
    procs = shared.also("procs")
    if procs is None:
        raise Abandoned("this build cannot list the processes of localm")
    return procs


# --------------------------------------------------------------------- check

def is_older(root, update_id: str) -> bool:
    """Whether the release extracted for the update *update_id* ships no update program
    of its own, so that this one, a copy of the installed version's, carries it out."""
    new = mover.work_folder(Path(root), update_id) / "new"
    return not (new / "localm" / "update_mechanism" / "applier.py").is_file()


def check(root, update_id: str, say: Callable[[str], None]) -> int:
    """``check``: see the module. Returns the exit status."""
    root = Path(root)
    work = mover.work_folder(root, update_id)
    out: dict = {"refused": None, "edited": [], "notes": []}
    try:
        statement = _statement(mover.work_folder(root, update_id) / "new")
        if statement is None:
            raise mover.Refused("the new version carries no list of its files")
        old = _statement(root)
        plan = mover.plan_files(root, update_id, statement["files"],
                                old["files"] if old else None, protect=_protect(root),
                                checked=_is_of(old, root))
        out["edited"] = sorted(op.path for op in plan.ops if op.edited and op.old is not None)
        if restoring.find_uv(root) is None:
            raise mover.Refused(NO_UV)
    except (*steps.STEP_ERRORS, ValueError, LookupError) as e:
        out["refused"] = str(e)
    disk.write_json(work / CHECK, out)
    if out["refused"]:
        say(f"The update cannot be made: {out['refused']}")
        return restoring.FAILED
    return restoring.OK


def _statement(folder: Path) -> Optional[dict]:
    package = shared.update_package
    raw = disk.read_file(folder / package.NAME, package.MAX_BYTES)
    return package.parse(raw.decode("utf-8")) if raw else None


def _is_of(statement: Optional[dict], root: Path) -> bool:
    """Whether LocaLM's own check (``localm.integrity.statement``) compares the install at
    *root* with *statement*: not when its ``VERSION`` names another version."""
    if statement is None:
        return False
    try:
        return statement["version"] == (root / "VERSION").read_text(encoding="utf-8").strip()
    except UnicodeDecodeError:
        return False
    except OSError:
        return True


def _protect(root: Path) -> list:
    """The data folder, when it is inside the install."""
    try:
        home = disk.real_folder(restoring.data_folder(root))
    except (OSError, ValueError, LookupError):
        return []
    whole = disk.real_folder(root)
    return [home.relative_to(whole).as_posix()] if whole in home.parents else []


# --------------------------------------------------------------------- apply

#: What the server that restarts for the update had loaded, for the one started after it.
RESTART_MODEL = "LOCALM_RESTART_MODEL"


class Applier:
    """One update being carried out; see the module."""

    #: What uv printed for the failure that ended the update, "" without one.
    uv_output = ""

    def _other_told(self, told: str) -> bool:
        """Whether another version than the one being replaced wrote *told*: an older
        version does not know the variable and passes on what it was started with."""
        try:
            return bool(told) and json.loads(told).get("by") != self.h.get("old")
        except (ValueError, AttributeError, RecursionError):
            return True

    def __init__(self, root, update_id: str, handoff: dict, relaunch=()) -> None:
        self.root, self.id, self.h = Path(root), update_id, handoff
        self.home = data_folder()
        self.relaunch = [str(a) for a in relaunch]
        self.env = {k: v for k, v in os.environ.items()
                    if not k.startswith(("LOCALM_UPDATE_",)) and k != SERVER_CWD}
        #: Mode ``server``: the working folder of the server (:data:`SERVER_CWD`; on Linux
        #: read from the server while it runs), "" when it is not known.
        self.cwd = os.environ.get(SERVER_CWD, "")
        self.env["LOCALM_HOME"] = str(self.home)
        if self._other_told(self.env.get(RESTART_MODEL, "")):
            del self.env[RESTART_MODEL]
        self.lines: list = []
        self.proot = disk.short_path(disk.real_folder(self.root))
        self.primary: Optional[str] = None
        #: Mode ``server``: whether this program started the new version, and the keys of
        #: the processes of localm that ran just before.
        self.let_through = False
        self.started_before: set = set()
        self.started = None
        #: Mode ``server``: whether the server that handed the update over has ended, so
        #: that this program starts localm again.
        self.server_ended = False
        self.older = is_older(self.root, update_id)
        self.window: Optional[window.Window] = None
        #: Asks the user about what is in the way (a held file, a process that does not
        #: end): True to try again, False to cancel. None: nobody is asked.
        self.ask: Optional[Callable[[str], bool]] = (
            terminal_ask() if handoff.get("ask") and handoff["mode"] == COMMAND else None)
        #: :attr:`ask` while the old version is put back, where closing the window is
        #: no answer; None: :attr:`ask` itself.
        self.ask_back: Optional[Callable[[str], bool]] = None

    def _installed(self) -> str:
        """The outcome of an update that installed the new version."""
        verb = "Went back to" if self.h.get("downgrade") else "Updated to"
        return f"{verb} localm {self.h['new']}."

    def _held(self, held) -> bool:
        return self.ask is not None and self.ask(f"{held}. Close that program, then try again.")

    def _held_back(self, held) -> bool:
        """:meth:`_held` while the old version is put back: cancel then leaves the
        install neither old nor new, which the question says with the ways out."""
        ask = self.ask_back or self.ask
        return ask is not None and ask(
            f"{held}. Close that program, then try again. Cancel leaves localm "
            f"{self.h['old']} not put back completely: " + " ".join(restoring.ways_out(self.root)))

    def say(self, text: str) -> None:
        self.lines = [*self.lines, text][-_LINES:]
        restoring.say(text)
        if self.window is not None:
            self.window.say(text)

    def show_window(self, program=None) -> None:
        """Show the progress in the small update window (*program*: :mod:`.window` when
        None), which from then on asks about what is in the way. Without a window the
        update goes on as before; the reason is said."""
        self.window = window.Window.start(restoring.say, program,
                                          back=bool(self.h.get("downgrade")),
                                          preparing=not self._prepared())
        if self.window is None:
            return
        shown = self.window
        self.ask = shown.ask
        self.ask_back = lambda text: shown.ask(text, closing=None)
        for line in self.lines:
            self.window.say(line)
        if not self._prepared():
            self.window.stoppable(True)

    def close_window(self, text: str) -> None:
        """Show *text* in the window as the outcome; it then closes itself."""
        shown, self.window = self.window, None
        if shown is not None:
            shown.end(text)

    def end_window(self) -> None:
        """Close a window still open when the update stopped before its result, with the
        outcome of the direction it went: :data:`.window.GOING_BACK_ENDED` for a
        downgrade, else :data:`.window.UPDATE_ENDED`."""
        self.close_window(window.GOING_BACK_ENDED if self.h.get("downgrade")
                          else window.UPDATE_ENDED)

    # ------------------------------------------------------------- the phases

    def run(self, lock: job.Lock) -> dict:
        """Carry the update out under *lock*, whose record is in phase ENDING. Returns
        the result (:data:`RESULT`)."""
        h, uv = self.h, restoring.find_uv(self.root)
        try:
            if h["mode"] == SERVER:
                self._wait_for_starter()
            else:
                self.primary = self._wait_for_primary()
            self._wait_for_restarts()
            self._prepare(uv)
            while True:
                try:
                    self._end_others()
                    break
                except Abandoned as e:
                    if self.ask is None or not self.ask(
                            f"{e}. Close them, then try again; cancel leaves localm "
                            f"{h['old']} as it is."):
                        raise
            self.server_ended = h["mode"] == SERVER
        except (Abandoned, OSError) as e:
            if h["mode"] == SERVER:
                self._end_restarted()
                try:
                    self.server_ended = not self._starter_runs()
                except (Abandoned, OSError):
                    self.server_ended = False
            steps_update.discard(self.root, self.id)
            job.restore(lock)
            if self.server_ended:
                self._relaunch()
            return self._result("old", f"The update to {h['new']} was not started: {e}")
        try:
            job.advance(lock, job.MOVING)
            self.say(f"Replacing the files of localm {h['old']} by those of {h['new']}...")
            steps_data.keep(self.root, self.id, self.home)
            new = _statement(mover.work_folder(self.root, self.id) / "new")
            old = _statement(self.root)
            checked = _is_of(old, self.root)   # asked before VERSION is the new one
            if new is None:
                raise mover.Refused("the new version carries no list of its files")
            ask = self._held if self.ask is not None else None
            files = (new["files"], old["files"] if old else None)
            # Into a release without the gate, the gate files go in a plan of their own
            # after every other step (mover.GATE_FILES_LAST).
            plan = mover.plan_files(self.root, self.id, *files, protect=_protect(self.root),
                                    checked=checked,
                                    **({"swap": (), "among": mover.is_not_gate}
                                       if self.older else {}))
            mover.write_plan(self.root, self.id, plan)
            mover.forward(self.root, self.id, plan, ask=ask)
            job.advance(lock, job.STEPS)
            packages_env = restoring.environment(self.root, self.env)
            carried = steps_update.run(lock, self.id, uv=uv, home=self.home,
                                       env=packages_env, say=self.say, ask=ask)
            for part in range(len(mover.GATE_PLANS)) if self.older else ():
                gate = mover.plan_gate(self.root, self.id, part, *files,
                                       protect=_protect(self.root), checked=checked)
                if gate.ops:
                    mover.write_plan(self.root, self.id, gate)
                    mover.forward(self.root, self.id, gate, ask=ask)
            job.advance(lock, job.STARTING)
            self.say(f"Checking that localm {h['new']} starts...")
            why = steps_probe.probe(steps_update.steps_packages.python_in(self.root / ".venv"),
                                    self.root, version=h["new"], home=self.home, env=self.env,
                                    update_id=self.id, older=self.older)
            if why is None and h["mode"] == SERVER:
                why = self._start_new()
            if why:
                raise mover.Refused(why)
            done = job.finish(lock, ask=ask)
        except (*steps.STEP_ERRORS, steps.Failed) as e:
            self.uv_output = _uv_output(e)
            return self._back(lock, uv, getattr(e, "reason", None) or str(e))
        except BaseException as e:
            self._back(lock, uv, f"{type(e).__name__}: {e}")
            raise
        try:
            why = steps_update.record(self.root, old=h["old"], new=h["new"],
                                      kept=carried.kept, home=self.home, env=self.env,
                                      say=self.say, older=self.older)
        except (*steps.STEP_ERRORS, ValueError) as e:
            why = f"The record of what this update installed could not be written: {e}"
        notes = [*carried.notes, *done.notes, *([why] if why else [])]
        try:
            restoring.note_cache(self.root, packages_env["UV_CACHE_DIR"])
        except (OSError, ValueError, disk.Held) as e:
            notes.append(f"The package cache this update used could not be recorded: {e}")
        return self._result("new", self._installed(), notes=notes)

    def _back(self, lock: job.Lock, uv, reason: str) -> dict:
        """Put the old version back after *reason*, and start it again when the server
        that handed the update over has ended."""
        h = self.h
        self.say(f"The update to {h['new']} failed: {reason}. Putting localm {h['old']} back...")
        if self.let_through:
            self._end_new()
        try:
            back = steps_update.put_back(lock, uv=uv, say=self.say,
                                         env=restoring.environment(self.root, self.env),
                                         network=restoring.network(self.root),
                                         ask=self._held_back if self.ask is not None else None)
        except steps.STEP_ERRORS as e:
            back = job.Result("failed", [str(e)])
        steps_update.discard(self.root, self.id)
        if back.state == "new":
            if self.server_ended:
                self._relaunch()
            return self._result("new", self._installed(), notes=back.notes)
        if back.errors or back.state != "old":
            errors = back.errors or [f"the way back ended as {back.state!r}"]
            return self._result(
                "failed", f"The update to {h['new']} failed ({reason}), and localm {h['old']} "
                f"could not be put back completely: " + "; ".join(errors),
                notes=[*back.notes, *restoring.ways_out(self.root)])
        if self.server_ended:
            self._relaunch()
        # One sentence says the outcome: the way back's own "was undone" note is left out.
        undone = job.undone_note(h["new"], h["old"])
        return self._result("old", f"The update to {h['new']} failed and was undone: "
                            f"{reason}. localm {h['old']} runs.",
                            notes=[n for n in back.notes if n != undone])

    # ----------------------------------------------------------- preparing

    def _prepared(self) -> bool:
        """Whether the update's folder holds its prepared steps."""
        return (mover.work_folder(self.root, self.id) / steps_update.STEPS_FILE).exists()

    def _prepare(self, uv) -> None:
        """Fetch and test what the steps of the update need (``steps_update.prepare``);
        nothing of the install is changed yet. Steps already prepared are used as they
        are. It can be stopped (:meth:`_stop_asked`, or :data:`UNSEEN_S` where nobody
        can). Raises :class:`Abandoned` when it is stopped or cannot be made."""
        if self._prepared():
            return
        if uv is None:
            raise Abandoned(NO_UV)
        failed: list = []

        def work() -> None:
            try:
                steps_update.prepare(
                    steps.Place(self.root, self.id), uv=uv, home=self.home,
                    env=restoring.environment(self.root, self.env), say=self.say,
                    older=self.older)
            except BaseException as e:   # noqa: BLE001  (raised again below)
                failed.append(e)

        if self.h["mode"] == COMMAND and _at_terminal():
            self.say("Press Ctrl+C to stop the update; nothing has been changed yet.")
        begun = time.monotonic()
        thread = threading.Thread(target=work, daemon=True)
        if not self._stop_asked(begun):
            thread.start()
        late = False
        while thread.is_alive():
            late = late or (not self._can_be_stopped()
                            and time.monotonic() - begun > UNSEEN_S)
            if late or self._stop_asked(begun):
                self._end_preparing()
            thread.join(0.2)
        if self.window is not None and not failed:   # a failed one is not headed as updating
            self.window.stoppable(False)
        if self._stop_asked(begun):
            raise Abandoned(STOPPED)
        if late:
            raise Abandoned(f"preparing it did not end within {UNSEEN_S / 3600:.0f} hours")
        if failed:
            e = failed[0]
            self.uv_output = _uv_output(e)
            known = (*steps.STEP_ERRORS, ValueError, LookupError)
            raise Abandoned(str(e) if isinstance(e, known) else f"{type(e).__name__}: {e}")

    def _stop_asked(self, begun: float) -> bool:
        """Whether the person stopped the update: closed the window, or, at a terminal,
        ended the waiting ``localm update``. Without an answer about the processes of
        localm that command counts as running."""
        if self.window is not None and self.window.stopped.is_set():
            return True
        if self.h["mode"] != COMMAND or not _at_terminal():
            return False
        procs = _procs()
        key = procs._key(self.primary or "")
        if key is None or procs.alive(procs.Entry(*key, "update")):
            return False
        return bool(self.h.get("ask")) or time.monotonic() - begun < GIVES_UP_S

    def _can_be_stopped(self) -> bool:
        """Whether somebody can still stop the update: at its window while the window's
        program runs, or, in command mode at a terminal, by ending the ``localm update``
        that waits."""
        window = self.window
        if window is not None and not window.gone and window.proc.poll() is None:
            return True
        return self.h["mode"] == COMMAND and _at_terminal() and not self._command_ended()

    def _command_ended(self) -> bool:
        """Whether the ``localm update`` that waited for this update has ended.
        False in another mode and when that cannot be told."""
        if self.h["mode"] != COMMAND:
            return False
        procs = _procs()
        key = procs._key(self.primary or "")
        return key is not None and not procs.alive(procs.Entry(*key, "update"))

    def _end_preparing(self) -> None:
        """End every process below this one but its window and the console hosts; one
        that cannot be ended now is tried again at the next call."""
        procs = _procs()
        try:
            table = procs._table()
            children = procs._children(table)
            keep = {p for p, row in table.items() if row[2].lower() in procs._CONSOLE_HOSTS}
            todo = [self.window.proc.pid] if self.window is not None else []
            while todo:
                pid = todo.pop()
                if pid not in keep:
                    keep.add(pid)
                    todo.extend(children.get(pid, ()))
            for pid in self._mine(procs, table) - keep - {os.getpid()}:
                procs._end(procs.Entry(pid, procs._text(table[pid][1]), "prepare"), True)
        except OSError as e:
            restoring.say(f"What prepares the update could not be ended yet: {e}")

    # -------------------------------------------------- the processes of localm

    def _wait_for_primary(self) -> str:
        """Mode ``command``: ``<pid>-<start>`` of the ``localm update`` that waits for the
        update, once it waits at the gate and the process that handed the update over has
        ended. There is no time limit while that process runs; once it has ended, the
        waiting one has :data:`ARRIVE_S`. Raises :class:`Abandoned`."""
        procs = _procs()
        folder = mover.update_folder(self.root)
        deadline = None
        while deadline is None or time.monotonic() < deadline:
            starter_runs = self._starter_runs(procs)
            if starter_runs:
                deadline = None
            elif deadline is None:
                deadline = time.monotonic() + ARRIVE_S
            for name in sorted(os.listdir(folder)):
                # A starter that re-executed itself in place (POSIX execv) keeps its pid
                # and start time: it waits under its own key.
                if not name.startswith("waiting-") or (
                        starter_runs and name[len("waiting-"):] != self.h["starter"]):
                    continue
                try:
                    said = (folder / name).read_text(encoding="ascii").strip()
                except (OSError, ValueError):
                    continue
                if said == self.id:
                    return name[len("waiting-"):]
            time.sleep(0.1)
        raise Abandoned(f"the localm update that waits for the update did not report within "
                        f"{ARRIVE_S:.0f} s after the process that handed it over ended")

    def _starter_runs(self, procs=None) -> bool:
        """Whether the process that handed the update over still runs; *procs* is the
        process record (:func:`_procs` when None)."""
        procs = procs or _procs()
        key = procs._key(self.h["starter"])
        return key is not None and procs.alive(procs.Entry(*key, "starter"))

    def _mine(self, procs, table) -> set:
        """This process and every process below it in *table* (its update window), but
        not the new version it started (:meth:`_start_new`) nor what that started."""
        children = procs._children(table)
        started = self.started.pid if self.started is not None else None
        found, todo = set(), [os.getpid()]
        while todo:
            pid = todo.pop()
            if pid in found or pid == started:
                continue
            found.add(pid)
            todo.extend(c for c in children.get(pid, ()) if procs._proven(pid, c, table))
        return found

    def _wait_for_starter(self) -> None:
        """Mode ``server``: wait until the server that handed the update over has ended or,
        re-executed in place (POSIX), waits at the gate under its own key. There is no
        time limit: a server that runs is on its way. On Windows its re-exec is a new
        process, which is ended with what it started (:meth:`_end_successor`)."""
        procs = _procs()
        key = procs._key(self.h["starter"])
        if key is None:
            return
        own = mover.update_folder(self.root) / f"waiting-{self.h['starter']}"
        if not self.cwd and sys.platform.startswith("linux"):
            try:
                self.cwd = os.readlink(f"/proc/{key[0]}/cwd")
            except OSError:
                pass
        begun, said = time.monotonic(), False
        while self._starter_runs(procs) and not os.path.lexists(own):
            if not said and time.monotonic() - begun >= SAY_WAIT_S:
                said = True
                self.say(f"Waiting until localm {self.h['old']} has stopped...")
            time.sleep(0.1)
        if not os.path.lexists(own):
            self._end_successor(procs, key)

    def _end_successor(self, procs, key) -> None:
        """End each process of the install the ended server *key* started and what that
        started, deepest first, until none runs: on Windows its re-exec starts a new
        process, which may not have a file of its own yet. A process it started whose
        program is not in the install is not touched, nor what that one started, nor
        this process and its window; nothing is when another process has that pid now."""
        pid, start = key
        number = procs._number(start)
        if number is None or sys.platform != "win32":
            return
        said = False
        while True:
            table = procs._table()
            if pid in table:
                return
            children = procs._children(table)
            mine = self._mine(procs, table)
            tops = [p for p, row in table.items() if row[0] == pid and row[1] >= number
                    and p not in mine]
            found: list = []
            todo = [p for p in tops if procs._within(procs._win_image(p), str(self.root))]
            while todo:
                p = todo.pop()
                if p in found or p in mine:
                    continue
                found.append(p)
                todo.extend(c for c in children.get(p, ()) if procs._proven(p, c, table))
            if not found:
                return
            if not said:
                said = True
                self.say(f"Ending what localm {self.h['old']} left running (pid "
                         + ", ".join(str(p) for p in found) + ")...")
            for p in reversed(found):
                procs._end(procs.Entry(p, procs._text(table[p][1]), "restart"), True)
            time.sleep(0.1)

    def _wait_for_restarts(self) -> None:
        """Wait, at most :data:`RESTART_S`, until for each other server that was asked to
        restart (``restarting``, less those in :data:`NOT_RESTARTING`) a process waits at
        the gate: the same process after its re-exec in place, or the process its re-exec
        started (on Windows a new one), whose file at the gate names it
        (``restarted <pid>-<start>``, ``LOCALM_RESTARTED_FROM``). Each server that has none
        by then is named and ended with the rest (:meth:`_end_others`)."""
        wanted = [(str(k), str(p)) for k, p in self.h.get("restarting") or ()]
        refused = set(self._not_restarting())
        wanted = [(k, p) for k, p in wanted if k not in refused]
        procs = shared.also("procs")
        if not wanted or procs is None:
            return
        folder = mover.update_folder(self.root)

        def said(e) -> str:
            try:
                return (folder / f"waiting-{e.pid}-{e.start}").read_text(
                    encoding="ascii").strip()
            except (OSError, ValueError):
                return ""

        deadline = time.monotonic() + RESTART_S
        while True:
            running = procs.list(self.proot)
            waiting = restoring._waiting(self.root, running)
            at_gate = [(e, said(e)) for e in running if e.pid in waiting and e.recorded
                       and f"{e.pid}-{e.start}" != self.primary]
            taken: set = set()
            left = []
            for key, purpose in wanted:
                found = next((e for e, text in at_gate if e.key not in taken and (
                    f"{e.pid}-{e.start}" == key or text == f"restarted {key}")), None)
                if found is None:
                    left.append((key, purpose))
                else:
                    taken.add(found.key)
            if not left:
                return
            if time.monotonic() >= deadline:
                self.say("These servers of localm did not restart within "
                         f"{RESTART_S:.0f} s and are ended: " + ", ".join(
                             f"{p} (pid {k.split('-')[0]})" for k, p in left))
                return
            time.sleep(0.2)

    def _not_restarting(self) -> list:
        """The keys in :data:`NOT_RESTARTING`; none when it cannot be read."""
        try:
            keys = disk.read_json(mover.work_folder(self.root, self.id) / NOT_RESTARTING,
                                  1024 * 1024)
        except (OSError, ValueError, disk.Held, disk.Unsafe):
            return []
        return [k for k in keys if isinstance(k, str)] if isinstance(keys, list) else []

    def _restarted(self, entries) -> set:
        """Mode ``server``: the pids of *entries* that are the server that handed the
        update over or what it re-executed into at the gate: its file there names this
        update (``LOCALM_UPDATE_PRIMARY``) or that server (``restarted <pid>-<start>``)."""
        if self.h["mode"] != SERVER:
            return set()
        folder = mover.update_folder(self.root)
        marks = (self.id, f"restarted {self.h['starter']}")
        found = set()
        for e in entries:
            key = f"{e.pid}-{e.start}"
            if key == self.h["starter"]:
                found.add(e.pid)
                continue
            try:
                said = (folder / f"waiting-{key}").read_text(encoding="ascii").strip()
            except (OSError, ValueError):
                continue
            if said in marks:
                found.add(e.pid)
        return found

    def _end_others(self) -> None:
        """End the processes of localm the user agreed to end and those the starter
        started; in mode ``server`` also the starter and what it re-executed into, also
        at the gate (:meth:`_restarted`). Raises :class:`Abandoned`, naming each process
        nobody agreed to end, or when the processes cannot be listed. A process that does
        not end when asked is ended harder until it is gone; one that ends by itself
        meanwhile is fine (:meth:`_end_all`)."""
        procs = _procs()
        root = self.proot
        holders = shared.apply_update.rm_holders
        running = procs.list(root, holders=holders)
        ours = self._restarted(running)
        waiting = restoring._waiting(self.root, running) - ours
        agreed = set(self.h["confirmed"]) | {self.h["starter"]}
        named_above = set(self.h.get("ancestors") or ())
        # Of the processes the hand-off names above the starter, only a launcher and a
        # program without a file of its own go on unasked.
        above = {f"{e.pid}-{e.start}" for e in running if f"{e.pid}-{e.start}" in named_above
                 and (e.purpose == LAUNCHER or not e.recorded)}
        by_key = {(e.pid, e.start): e for e in running}

        def agreed_to(e) -> bool:
            seen = set()
            while e is not None and (e.pid, e.start) not in seen:
                seen.add((e.pid, e.start))
                parent = tuple(e.parent) if e.parent else None
                if e.pid in ours or f"{e.pid}-{e.start}" in agreed or (
                        parent and f"{parent[0]}-{parent[1]}" in agreed):
                    return True
                e = by_key.get(parent) if parent else None
            return False

        def spare(entries) -> set:
            found = (restoring._waiting(self.root, entries) - self._restarted(entries)) | {
                e.pid for e in entries if f"{e.pid}-{e.start}" in above}
            return found | {e.pid for e in entries
                            if e.parent and e.parent[0] in found and not e.recorded}

        others = [e for e in running if e.recorded and e.pid not in waiting
                  and e.pid != os.getpid() and f"{e.pid}-{e.start}" not in above]
        refused = [e for e in others if not agreed_to(e)]
        if refused:
            raise Abandoned("these processes of localm run and nobody agreed to end them: "
                            + ", ".join(f"{e.purpose} (pid {e.pid})" for e in refused))
        if others:
            self.say("Ending " + ", ".join(f"{e.purpose} (pid {e.pid})" for e in others) + "...")
        self._end_all(procs, spare)
        # end_others also spares the processes above this one (on POSIX, where the server
        # that started the update re-executes itself in place, what started that server);
        # those of them the user agreed to end are ended here.
        self._end_above(procs, others)

    def _end_all(self, procs, spare) -> None:
        """``procs.end_others`` with *spare*, again and again until it leaves nothing:
        each process that did not end when asked is ended with what it started, by the
        end that cannot be refused. Raises :class:`Abandoned` when the processes cannot
        be listed."""
        said: set = set()
        while True:
            try:
                left = procs.end_others(self.proot, spare=spare, timeout=END_S,
                                        holders=shared.apply_update.rm_holders)
            except OSError as e:
                raise Abandoned(str(e)) from None
            if left:
                # One that reached the gate meanwhile goes on with the update; this
                # process and its window are spared, as end_others spares them.
                try:
                    spared = set(spare(procs.list(self.proot))) | self._mine(procs, procs._table())
                except OSError as e:
                    raise Abandoned(str(e)) from None
                left = [e for e in left if e.pid not in spared]
            if not left:
                return
            named = [e for e in left if e.key not in said]
            if named:
                said.update(e.key for e in named)
                self.say("These processes of localm did not end when asked and are ended "
                         "now: " + "; ".join(restoring._in_the_way(w) for e in named for w in (
                             e.in_the_way or ({"pid": e.pid, "name": e.purpose},))))
            self._end_trees(procs, left)

    def _end_trees(self, procs, entries) -> None:
        """End each of *entries* with what it started, by the end that cannot be refused,
        never this process or its window."""
        try:
            mine = self._mine(procs, procs._table())
        except OSError:
            mine = {os.getpid()}
        for entry in entries:
            try:
                tree = [*procs.descendants(entry, self.proot), entry]
            except OSError:
                tree = [entry]
            for e in tree:
                if e.pid not in mine:
                    procs._end(e, True)

    def _end_above(self, procs, entries) -> None:
        """End each of *entries* that still runs and does not wait at the gate (other than
        :meth:`_restarted`), as ``procs.end_others`` ends a process: asked first, ended
        after ``procs._POSIX_GRACE_S``, until none of them runs."""
        asked: dict = {}
        while True:
            try:
                running = procs.list(self.proot)
            except OSError as e:
                raise Abandoned(str(e)) from None
            waiting = restoring._waiting(self.root, running) - self._restarted(running)
            rest = [e for e in entries if e.pid not in waiting and procs.alive(e)]
            if not rest:
                return
            now = time.monotonic()
            for entry in rest:
                first = asked.setdefault(entry.key, now)
                procs._end(entry, now - first >= procs._POSIX_GRACE_S)
            time.sleep(0.1)

    def _end_restarted(self) -> None:
        """Mode ``server``: end what the server that handed the update over re-executed
        into, while it waits at the gate, with what it started, until it is gone. A
        failure to list the processes is said; nothing is raised."""
        try:
            procs = _procs()
            running = procs.list(self.proot)
            waiting = restoring._waiting(self.root, running)
            ours = [e for e in running if e.pid in self._restarted(running) & waiting
                    and e.pid != os.getpid()]
            if ours:
                self.say(f"Ending what localm {self.h['old']} restarted into (pid "
                         + ", ".join(str(e.pid) for e in ours) + ")...")
            while ours:
                self._end_trees(procs, ours)
                time.sleep(0.1)
                ours = [e for e in ours if procs.alive(e)]
        except (Abandoned, OSError) as e:
            self.say(f"What the server of localm {self.h['old']} restarted into could not be "
                     f"ended: {e}")

    def _start_new(self) -> Optional[str]:
        """Mode ``server``: start the new version with the server's command line, let
        through the gate (``LOCALM_UPDATE_STARTED``), and wait until it answers with the
        new version. There is no time limit while a process it started runs. None when it
        answers, or when nothing can tell (no command line, no port), else why not."""
        h, watch = self.h, self.h.get("watch") or {}
        self._end_restarted()
        if not self.relaunch:
            self.say(f"localm {h['new']} is installed; start localm to use it.")
            return None
        procs = _procs()
        self.started_before = {e.key for e in procs.list(self.proot)}
        proc, error = self._launch({"LOCALM_UPDATE_STARTED": self.id})
        if proc is None:
            return f"localm {h['new']} could not be started: {error}"
        self.started = proc
        self.let_through = True
        self.say(f"Starting localm {h['new']}...")
        if not watch.get("port"):
            return None
        begun, said, seen = time.monotonic(), False, ""
        gone = None
        while True:
            where = self._listens(procs) or watch
            host = where.get("host") or "127.0.0.1"
            if ":" in host:
                host = f"[{host}]"
            url = f"{where.get('scheme') or 'http'}://{host}:{where['port']}/whoami"
            try:
                version = whoami(url)
                if version == h["new"]:
                    return None
                seen = f"it answered version {version!r}"
            except (OSError, ValueError, http.client.HTTPException) as e:
                seen = str(e) or type(e).__name__
            code = proc.poll()
            if code is None or self._new(procs):
                gone = None
            elif code != 0:
                return (f"localm {h['new']} ended before it answered (exit status {code}; "
                        f"{seen or 'no answer'})")
            elif gone is None:
                gone = time.monotonic()
            elif time.monotonic() - gone >= GONE_S:
                return (f"localm {h['new']} ended before it answered (exit status 0, and no "
                        f"process of it runs; {seen or 'no answer'})")
            if not said and time.monotonic() - begun >= SAY_WAIT_S:
                said = True
                self.say(f"Waiting until localm {h['new']} answers...")
            time.sleep(0.5)

    def _listens(self, procs) -> Optional[dict]:
        """``{"host", "port", "scheme"}`` from the server entry of the new version that a
        process :meth:`_new` names wrote into the data folder's ``run`` folder (``*.json``,
        or ``*.hold`` of an isolated server), or None. For a server on every interface the
        host is the one of the hand-off. A file that cannot be read is left out."""
        pids = {e.pid for e in self._new(procs)}
        watch = self.h.get("watch") or {}
        folder = self.home / "run"
        try:
            names = os.listdir(folder)
        except OSError:
            return None
        for name in names:
            if not name.endswith((".json", ".hold")):
                continue
            try:
                entry = json.loads((folder / name).read_bytes())
                pid, port, host = entry["pid"], entry["port"], entry["host"]
                scheme = entry.get("scheme") or "http"
                version = entry.get("version")
            except (OSError, ValueError, KeyError, TypeError, AttributeError,
                    RecursionError):
                continue
            if (pid in pids and version == self.h["new"]
                    and isinstance(port, int) and 0 < port < 65536
                    and isinstance(host, str) and scheme in ("http", "https")):
                if host in ("", "0.0.0.0", "::"):
                    host = watch.get("host") or "127.0.0.1"
                return {"host": host, "port": port, "scheme": scheme}
        return None

    def _new(self, procs) -> list:
        """The processes of localm that started after the new version was started
        (:meth:`_start_new`): not this process or its window, not one that waits at the
        gate, nor a launcher above or a tool below one that waits there."""
        try:
            running = procs.list(self.proot)
            mine = self._mine(procs, procs._table())
        except OSError:
            return []
        waiting = restoring._waiting(self.root, running)
        held = waiting | {e.pid for e in running if not e.recorded and (
            (e.parent and e.parent[0] in waiting)
            or any(c.parent and c.parent[0] == e.pid and c.pid in waiting for c in running))}
        return [e for e in running if e.key not in self.started_before
                and e.pid not in held and e.pid not in mine]

    def _end_new(self) -> None:
        """End what :meth:`_start_new` started, and what that started, until it is gone."""
        procs = _procs()
        proc = self.started
        while True:
            if proc is not None and proc.poll() is None:
                proc.kill()
                procs.ended(proc.pid)
            new = self._new(procs)
            if not new and (proc is None or proc.poll() is not None):
                return
            self._end_trees(procs, new)
            time.sleep(0.1)

    def _launch(self, more: Optional[dict] = None) -> tuple:
        """Start localm with the server's command line, hidden, with :attr:`env` and
        *more*, in the server's working folder (:attr:`cwd`) where that is a folder, else
        in the install. Returns ``(process, None)``, or ``(None, why)`` when it cannot be
        started or there is no command line."""
        argv = self.relaunch
        if not argv:
            return None, "there is no command line to start it with"
        import subprocess
        flags: dict = ({"creationflags": subprocess.CREATE_NO_WINDOW
                  | subprocess.CREATE_NEW_PROCESS_GROUP} if os.name == "nt"
                 else {"start_new_session": True})
        cwd = self.cwd
        try:
            return subprocess.Popen([str(a) for a in argv],
                                    cwd=cwd if cwd and os.path.isdir(cwd) else str(self.root),
                                    env={**self.env, **(more or {})},
                                    stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                    stderr=subprocess.DEVNULL, **flags), None
        except OSError as e:
            return None, str(e)

    def _relaunch(self) -> None:
        """Start the installed version again with the server's command line."""
        if not self.relaunch:
            return
        proc, error = self._launch()
        if proc is None:
            self.say(f"localm could not be started again: {error}. Start it yourself.")

    # ------------------------------------------------------------- the result

    def _result(self, state: str, text: str, notes: Optional[list] = None) -> dict:
        h = self.h
        result = {"state": state, "from": h["old"], "to": h["new"],
                  "version": h["new"] if state == "new" else h["old"], "note": text,
                  "notes": [str(n) for n in notes or ()], "lines": self.lines, "at": time.time()}
        # The window shows the outcome as its heading (close_window), not as a line.
        shown, self.window = self.window, None
        self.say(text)
        self.window = shown
        for line in result["notes"]:
            self.say(line)
            if self.window is not None:
                self.window.note(line)
        printed = {"output": self.uv_output} if self.uv_output else {}
        places = [(self.home / "updates" / RESULT, {**result, **printed})]
        if h["mode"] == COMMAND:
            places.append((mover.update_folder(self.root) / job.result_name(self.id),
                           {**result, job.RESULT_FOR: self.primary}))
        for path, value in places:
            try:
                path.parent.mkdir(parents=True, exist_ok=True)
                disk.write_json(path, value)
            except (OSError, disk.Unsafe, disk.Held) as e:
                restoring.say(f"The result of the update could not be written to {path}: {e}")
        self.close_window(text)
        return result


def whoami(url: str) -> str:
    """The version the server at *url* (its own ``/whoami`` on this machine) answers,
    asked without a proxy and, over https, without checking its certificate: the server
    is this install's own, on a loopback address, and may use localm's own certificate.
    Raises OSError or ValueError."""
    import ssl
    handlers: list = [urllib.request.ProxyHandler({})]
    if url.startswith("https://"):
        ctx = ssl.create_default_context()
        ctx.check_hostname = False
        ctx.verify_mode = ssl.CERT_NONE
        handlers.append(urllib.request.HTTPSHandler(context=ctx))
    with urllib.request.build_opener(*handlers).open(url, timeout=5) as r:
        try:
            said = json.loads(r.read(65536))
        except RecursionError:
            raise ValueError("the answer of /whoami is nested too deeply") from None
        return str(said.get("version") or "") if isinstance(said, dict) else ""


def try_again(text: str, answers, say: Callable[[str], None] = restoring.say) -> bool:
    """Say *text* and ask "Try again" or "Cancel", reading the answer from the lines of
    *answers*. True to try again; the end of *answers* counts as cancel."""
    say(text)
    return restoring._try_again(answers, then="", tell=say)


def read_result(updates: Path) -> Optional[dict]:
    """How the last update ended, from :data:`RESULT` in the folder *updates*; None without
    a readable one."""
    try:
        raw = json.loads((updates / RESULT).read_text(encoding="utf-8"))
    except (OSError, ValueError, RecursionError):
        return None
    return raw if isinstance(raw, dict) else None


def failed_uv_output(updates: Path) -> str:
    """What uv printed when the last update failed (:func:`read_result`), under the line
    that says how that update ended; "" when it succeeded, when uv was not what failed and
    when no update is recorded."""
    last = read_result(updates)
    if not last or last.get("state") == "new" or not isinstance(last.get("output"), str):
        return ""
    return f"{last.get('note')}\n{last['output']}"


def _uv_output(error: Optional[BaseException]) -> str:
    """What uv printed for *error* (:func:`.packages.refused`) or for the error it was
    raised from, "" without one."""
    while error is not None:
        notes = getattr(error, "__notes__", None)
        if notes:
            return "\n".join(notes)
        error = error.__cause__
    return ""


def _at_terminal() -> bool:
    return bool(sys.stderr and sys.stderr.isatty())


def terminal_ask() -> Optional[Callable[[str], bool]]:
    """:func:`try_again` at the terminal this program shares with the ``localm update``
    that waits for it; None when there is none. On Windows that is the console
    (``CONIN$``). Elsewhere this program runs in a session of its own, without a
    controlling terminal, so ``/dev/tty`` names none: the terminal is the one its
    standard error was given (``os.ttyname``), opened without making it the controlling
    terminal."""
    try:
        if sys.platform == "win32":
            answers = open("CONIN$", encoding="utf-8", errors="replace")
        else:
            fd = os.open(os.ttyname(2), os.O_RDONLY | os.O_NOCTTY)
            answers = open(fd, encoding="utf-8", errors="replace")
    except OSError:
        return None
    return lambda text: try_again(text, answers)


def data_folder() -> Path:
    """The data folder this program was started with (``LOCALM_HOME``). Raises
    ValueError."""
    named = os.environ.get("LOCALM_HOME", "").strip()
    if not named:
        raise ValueError("the update was started without its data folder (LOCALM_HOME)")
    return Path(os.path.expanduser(named)).absolute()


def read_handoff(stream) -> dict:
    """The hand-off on *stream*, each value of the type it has to have, its versions plain
    version strings and its data folder the one this program was started with (only
    :func:`data_folder` is used). Raises ValueError."""
    try:
        raw = json.loads(stream.readline(1024 * 1024) or "null")
    except RecursionError:
        raise ValueError("the hand-off of the update is nested too deeply") from None
    if not isinstance(raw, dict) or not HANDOFF_KEYS <= set(raw) <= HANDOFF_KEYS | MORE_KEYS:
        raise ValueError("the hand-off of the update is not complete")

    def keys(value) -> bool:
        return isinstance(value, list) and all(isinstance(k, str) for k in value)

    watch = raw["watch"]
    if raw["mode"] not in (SERVER, COMMAND) or not isinstance(raw["starter"], str) \
            or not keys(raw["confirmed"]) or not keys(raw.get("ancestors") or []) \
            or not all(isinstance(r, list) and len(r) == 2 and keys(r)
                       for r in raw.get("restarting") or ()) \
            or not all(isinstance(raw[v], str) and _VERSION.fullmatch(raw[v])
                       for v in ("old", "new")) \
            or not isinstance(raw["home"], str) or not isinstance(raw.get("ask", False), bool) \
            or not isinstance(raw.get("downgrade", False), bool) \
            or not (watch is None or (isinstance(watch, dict) and all(
                isinstance(watch.get(k), t) or watch.get(k) is None
                for k, t in (("host", str), ("port", int), ("scheme", str))))):
        raise ValueError("the hand-off of the update is not what it has to be")
    if os.path.normcase(str(Path(os.path.expanduser(raw["home"])).absolute())) \
            != os.path.normcase(str(data_folder())):
        raise ValueError("the hand-off names another data folder than LOCALM_HOME")
    return raw


def apply(root, update_id: str, relaunch=()) -> int:
    """``apply``: see the module; *relaunch* is the command line that follows the id.
    Returns the exit status."""
    try:
        handoff = read_handoff(sys.stdin)
        with job.Lock(root) as lock:
            job.start(lock, update_id, old=handoff["old"], new=handoff["new"])
            print("ready", flush=True)
            sys.stdout.close()
            sys.stdout = None   # type: ignore[assignment]
            update = Applier(root, update_id, handoff, relaunch)
            if handoff["mode"] == SERVER:
                update.show_window()
            try:
                result = update.run(lock)
            finally:
                update.end_window()
    except job.Busy as e:
        restoring.say(f"The update cannot be made: {e}")
        return restoring.BUSY
    except (*steps.STEP_ERRORS, ValueError) as e:
        restoring.say(f"The update cannot be made: {e}")
        return restoring.FAILED
    return restoring.OK if result["state"] == "new" else restoring.FAILED
