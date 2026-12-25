# SPDX-License-Identifier: AGPL-3.0-or-later
"""The check for hidden content of models that were found in a folder.

``sync_models_dir`` and the ComfyUI import mark the entries they add (:func:`mark`). A
running server checks the marked models one after another, as a job that can be stopped
(:class:`Checker`), each in a process of its own (``localm scan --found NAME``). That process
is ended when a chat model loads or answers, and the model is checked again after that; and
when any localm process wants to delete, move or replace the file it reads (:func:`let_go`).
Nothing is blocked, moved or taken off the list for being unchecked."""

from __future__ import annotations

import json
import os
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Callable, Iterable, Optional

import localm.model_manager as _mm
from localm import install_manifest, instances, models_folder

from ..debuglog import logger
from ..storekit import ConfigLockTimeout, atomic_write, retry_refused, store_lock

JOB_KIND = "found-model-scan"
# On a registry entry: found in a folder and not checked since.
FOUND_KEY = "found"
_LET_GO_S = 10.0
# Seconds without a load or an answer before a check starts.
_QUIET_S = 10.0
_LOOK_EVERY_S = 0.2


def _record() -> Path:
    """The file that names the model being read and the process that reads it."""
    return models_folder.data_folder(_mm.MODELS_DIR) / "found-scan.json"


def mark(names: Iterable[str]) -> None:
    """Mark the registry entries *names* as found in a folder and not checked."""
    wanted = set(names)

    def _apply(reg: dict) -> None:
        for name in wanted:
            if isinstance(reg.get(name), dict):
                reg[name][FOUND_KEY] = True
    if wanted:
        _mm.update_registry(_apply)


def waiting(registry: dict, but: Iterable[str] = ()) -> dict[str, str]:
    """``{path: name}`` of the marked models of *registry* that have a file the scan covers
    and no result, without the paths *but*."""
    from . import model_scan
    out: dict[str, str] = {}
    for name, entry in sorted(registry.items()):
        path = _mm._entry_path(entry)
        if (path and path not in but and path not in out and entry.get(FOUND_KEY)
                and model_scan.scannable(Path(path)) and model_scan.stored_result(entry, Path(path)) is None):
            out[path] = name
    return out


def _reading() -> Optional[dict]:
    """The record of the model that is read now by another process of this system, or None.
    The process is the one that wrote the record: its pid still has the same start identity."""
    from .pull import _same_pid_space
    try:
        rec = json.loads(retry_refused(lambda: _record().read_text(encoding="utf-8")))
        owner = rec["owner"]
        pid, start = int(owner["pid"]), owner["start"]
        same = (start and pid != os.getpid() and _same_pid_space(owner, _record().parent)
                and instances.process_start_identity(pid) == start)
        return rec if same else None
    except (OSError, ValueError, RecursionError, KeyError, TypeError):
        return None


def being_checked(path: Path) -> bool:
    """Whether the check reads the model at *path* now."""
    rec = _reading()
    return rec is not None and rec.get("path") == str(path)


def check_one(name: str) -> None:
    """In the process of one model: check the model *name*. Does nothing while the process of
    another server checks one."""
    from . import model_scan
    from .pending_pulls import _owner_record
    path = _mm._entry_path(_mm.load_registry().get(name))
    try:
        with store_lock(_record(), timeout=0):
            atomic_write(_record(), json.dumps({"path": path, "owner": _owner_record()}))
            model_scan.scan_registered([name])
            atomic_write(_record(), "{}")
    except ConfigLockTimeout:
        logger.info("another check of new models is running")


def _end_tree(pid: int) -> bool:
    """End the process *pid* and every process below it. False when one still runs."""
    rows = {row[0]: row for row in install_manifest.list_processes() or ()}
    return not install_manifest.stop_tree(
        install_manifest.descendants(rows, pid) if pid in rows else [pid],
        time.monotonic() + _LET_GO_S, {p: row[3] for p, row in rows.items()})


def let_go(path: Path) -> bool:
    """End the process that reads the model at *path*, or a file of it. True when one did, so
    what failed for a file in use can be tried again."""
    from .model_scan import _gguf_parts
    rec = _reading()
    if rec is None:
        return False
    at, held = Path(path), Path(str(rec.get("path")))
    if held not in at.parents and at not in held.parents and at not in (held, *_gguf_parts(held)):
        return False
    return _end_tree(int(rec["owner"]["pid"]))


def in_use_by_the_check(path: Path, change: Callable, *args) -> Any:
    """What *change* of *args*, which moves, deletes or replaces the file or folder *path*,
    returns. When the check of new models has it open, that check ends and *change* runs
    once more."""
    try:
        return change(*args)
    except PermissionError:
        if not let_go(path):
            raise
        return change(*args)


class _Process(subprocess.Popen):
    def terminate(self) -> None:
        """End the process and every process below it."""
        if self.poll() is None:
            _end_tree(self.pid)


def _start(name: str) -> subprocess.Popen:
    from localm import selfcmd
    return _Process(selfcmd.argv("scan", "--found", "--", name, flags=("-X", "utf8")),
                    stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))


class Checker:
    """Checks the marked models as jobs of the server's job manager *jobs*. *busy* says
    whether a chat model loads or answers."""

    def __init__(self, jobs, busy: Callable[[], bool]) -> None:
        self._jobs, self._busy = jobs, busy
        self._lock = threading.Lock()
        self._job = None
        self._had: set = set()

    def offer(self, registry: dict) -> None:
        """Start a job for the waiting models of *registry* unless one runs. Each file has one
        turn: one left over by a job that was stopped, or whose process was ended for a change
        of the file, waits for the next start of the server."""
        with self._lock:
            if self._job is not None and self._job.status == "running":
                return
            self._had.intersection_update(filter(None, map(_mm._entry_path, registry.values())))
            found = waiting(registry, self._had)
            if found:
                self._had.update(found)
                self._job = self._jobs.start_fn(JOB_KIND, lambda job: self._work(job, list(found.values())),
                                                label="Check of new models")

    def _work(self, job, names: list) -> bool:
        total = len(names)
        while names:
            job.progress(done=total - len(names), total=total, unit="models", name=names[0])
            name = names.pop(0)
            if not self._check(job, name):
                names.append(name)
        return True

    def _check(self, job, name: str) -> bool:
        """Check the model *name* once no chat model has loaded or answered for some seconds.
        False when one did before the check was through. Raises JobCancelled when *job* was
        stopped."""
        quiet = time.monotonic()
        while time.monotonic() - quiet < _QUIET_S:
            job.raise_if_cancelled()
            if self._busy():
                quiet = time.monotonic()
            time.sleep(_LOOK_EVERY_S)
        proc = job._proc = _start(name)
        while proc.poll() is None:
            if job.cancel_requested or self._busy():
                proc.terminate()
                proc.wait(_LET_GO_S)
                job.raise_if_cancelled()
                return False
            time.sleep(_LOOK_EVERY_S)
        if proc.returncode and not job.cancel_requested:
            logger.warning("the check of the new model %s was not finished (code %s)", name, proc.returncode)
        return True
