# SPDX-License-Identifier: AGPL-3.0-or-later
"""The check for hidden content of models that were found in a folder.

``sync_models_dir`` and the ComfyUI import mark the entries they add (:func:`mark`). A
running server checks the marked models one after another: ``localm scan --found``, a job
that can be stopped, starts one process per model. That process waits while the server says
that a model loads or answers, and is ended at once when any localm process wants to delete,
move or replace the file it reads (:func:`let_go`). Nothing is blocked, moved or taken off
the list for being unchecked."""

from __future__ import annotations

import contextlib
import functools
import json
import os
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Optional

import localm.model_manager as _mm
from localm import models_folder

from ..debuglog import logger
from ..storekit import atomic_write, retry_refused

JOB_KIND = "found-model-scan"
# On a registry entry: found in a folder and not checked since.
FOUND_KEY = "found"
_LET_GO_S = 10.0
_LOOK_EVERY_S = 0.1
# Seconds a WAIT file counts for after its server last renewed it.
_WAIT_VALID_S = 15.0


def _file(name: str) -> Path:
    return models_folder.data_folder(_mm.MODELS_DIR) / f"found-scan.{name}"


def _remove(*names: str) -> None:
    """Remove the files *names*, waiting for a process that reads one; a failure is logged."""
    for name in names:
        try:
            retry_refused(functools.partial(_file(name).unlink, missing_ok=True))
        except OSError as e:
            logger.warning("could not remove %s: %s", _file(name).name, e)


def mark(names: Iterable[str]) -> None:
    """Mark the registry entries *names* as found in a folder and not checked."""
    wanted = set(names)

    def _apply(reg: dict) -> None:
        for name in wanted:
            if isinstance(reg.get(name), dict):
                reg[name][FOUND_KEY] = True
    if wanted:
        _mm.update_registry(_apply)


def marked(registry: dict) -> list[str]:
    """The models of *registry* that were found in a folder and not checked since."""
    return [name for name, entry in sorted(registry.items())
            if isinstance(entry, dict) and entry.get(FOUND_KEY)]


def waiting(registry: dict, names: Optional[Iterable[str]] = None) -> list[str]:
    """The marked models of *registry*, or of *names* alone, that have a file the scan
    covers and no result."""
    from . import model_scan
    out = []
    for name in marked(registry) if names is None else names:
        entry = registry[name]
        path = _mm._entry_path(entry)
        if path and model_scan.scannable(Path(path)) and model_scan.stored_result(entry, Path(path)) is None:
            out.append(name)
    return out


def _reading() -> Optional[dict]:
    """The record of the model that is read now, or None."""
    from .pull import _record_holder_is_gone
    try:
        rec = json.loads(retry_refused(lambda: _file("json").read_text(encoding="utf-8")))
        return rec if not _record_holder_is_gone(rec["owner"], _file("json").parent) else None
    except (OSError, ValueError, RecursionError, KeyError, TypeError):
        return None


def being_checked(path: Path) -> bool:
    """Whether the check reads the model at *path* now."""
    rec = _reading()
    return rec is not None and rec.get("path") == str(path)


@contextlib.contextmanager
def _claim(path: Path) -> Iterator[None]:
    from .pending_pulls import _owner_record
    _remove("stop")
    atomic_write(_file("json"), json.dumps({"path": str(path), "owner": _owner_record()}))
    try:
        yield
    finally:
        _remove("json", "stop")


def _server_is_busy() -> bool:
    try:
        return time.time() - _file("wait").stat().st_mtime <= _WAIT_VALID_S
    except OSError:
        return False


def _wanted(path: Path) -> bool:
    try:
        return _file("stop").read_text(encoding="utf-8") == str(path)
    except (OSError, ValueError):
        return False


def _start(name: str) -> subprocess.Popen:
    """The process that checks the model *name*. It ends when its standard input closes."""
    from localm import selfcmd
    return subprocess.Popen(selfcmd.argv("scan", "--found", "--", name, flags=("-X", "utf8")),
                            stdin=subprocess.PIPE, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))


def _end_with_the_job() -> None:
    while os.read(0, 1):
        pass
    os._exit(1)


def check_one(name: str, on_result: Callable) -> None:
    """In the process of one model: check the model *name*, waiting while the server is busy.
    *on_result* as in ``model_scan.scan_registered``."""
    from . import model_scan

    def _wait(*_a) -> None:
        while _server_is_busy():
            time.sleep(_LOOK_EVERY_S)
    threading.Thread(target=_end_with_the_job, daemon=True, name="found-scan-end").start()
    _wait()
    model_scan.scan_registered([name], on_result=on_result, on_progress=_wait)


def check_waiting() -> int:
    """Check every waiting model, one after another, each in a process of its own, and return
    how many have a result now. A model whose file is wanted, or whose process fails, is left
    for a later run. Does nothing while another run is going."""
    from localm.install_manifest import end_child
    from ..storekit import ConfigLockTimeout, store_lock
    seen: list = []
    try:
        with store_lock(_file("json"), timeout=0):
            while names := [n for n in waiting(_mm.load_registry()) if n not in seen]:
                seen.append(names[0])
                path = Path(_mm._entry_path(_mm.load_registry().get(names[0])) or "")
                with _claim(path):
                    proc = _start(names[0])
                    while proc.poll() is None:
                        if _wanted(path):
                            end_child(proc.pid, _LET_GO_S)
                            proc.wait()
                        time.sleep(_LOOK_EVERY_S)
                    if proc.stdin is not None:
                        proc.stdin.close()
    except ConfigLockTimeout:
        logger.info("another check of new models is running")
    left = marked(_mm.load_registry())
    return sum(name not in left for name in seen)


def let_go(path: Path) -> bool:
    """End the process that reads the model at *path*, or a file of it. True when one did, so
    what failed for a file in use can be tried again."""
    rec = _reading()
    if rec is None:
        return False
    from .model_scan import _gguf_parts
    at, held = Path(path), Path(str(rec.get("path")))
    if held not in at.parents and at not in held.parents and at not in (held, *_gguf_parts(held)):
        return False
    try:
        atomic_write(_file("stop"), str(held))
    except OSError as e:
        logger.warning("could not ask the check of %s to stop: %s", held.name, e)
        return False
    end = time.monotonic() + _LET_GO_S
    while time.monotonic() < end:
        if not being_checked(held):
            return True
        time.sleep(0.05)
    return False


def in_use_by_the_check(path: Path, change: Callable, *args) -> Any:
    """What *change* of *args*, which moves, deletes or replaces the file or folder *path*, returns.
    When the check of new models has it open, that check ends and *change* runs once more."""
    try:
        return change(*args)
    except PermissionError:
        if not let_go(path):
            raise
        return change(*args)


class Checker:
    """Starts the check as a job of the server's job manager *jobs* when models wait.
    *busy* says whether a model loads or answers."""

    def __init__(self, jobs, busy: Callable[[], bool]) -> None:
        self._jobs, self._busy = jobs, busy
        self._lock = threading.Lock()
        self._job = None
        self._left: set = set()

    def offer(self, registry: dict) -> bool:
        """Start a job for the waiting models of *registry* unless one runs. Models left
        over by an earlier job, one that was stopped included, wait for the next start of
        the server."""
        with self._lock:
            if self._job is not None and self._job.status == "running":
                return False
            new = [n for n in marked(registry) if n not in self._left]
            self._left.update(new)
            if not waiting(registry, new):
                return False
            self._job = self._jobs.start_cli(JOB_KIND, ["scan", "--found"],
                                             host_label="Check of new models")
            threading.Thread(target=self._watch, args=(self._job,), daemon=True,
                             name="found-model-scan").start()
            return True

    def _watch(self, job) -> None:
        """Keep the WAIT file fresh while the server is busy, until *job* ends."""
        wait = _file("wait")
        try:
            while job.status == "running":
                if self._busy():
                    wait.touch()
                else:
                    _remove("wait")
                time.sleep(1.0)
            _remove("wait")
        except OSError as e:
            logger.warning("the check of new models cannot be told to wait: %s", e)
