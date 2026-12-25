# SPDX-License-Identifier: AGPL-3.0-or-later
"""The check for hidden content of models that were found in a folder.

``sync_models_dir`` and the ComfyUI import mark the entries they add (:func:`mark`). A
running server checks the marked models one after another in a child process
(``localm scan --found``), a job that can be stopped. The child waits while the server
says that a model loads or answers, and lets go of a file at once when any localm process
wants to delete, move or replace it (:func:`let_go`). Nothing is blocked, moved or taken
off the list for being unchecked."""

from __future__ import annotations

import contextlib
import functools
import json
import threading
import time
from pathlib import Path
from typing import Callable, Iterable, Iterator, Optional

import localm.model_manager as _mm
from localm import models_folder

from ..debuglog import logger
from ..storekit import atomic_write, retry_refused

JOB_KIND = "found-model-scan"
# On a registry entry: found in a folder and not checked since.
FOUND_KEY = "found"
_LET_GO_S = 10.0
_LOOK_EVERY_S = 0.5
# Seconds a WAIT file counts for after its server last renewed it.
_WAIT_VALID_S = 15.0


class LetGo(BaseException):
    """Ends the reading of a file that another localm process wants to change."""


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


def waiting(registry: dict) -> list[str]:
    """The marked models of *registry* that have a file the scan covers and no result."""
    from . import model_scan
    out = []
    for name, entry in sorted(registry.items()):
        if not isinstance(entry, dict) or not entry.get(FOUND_KEY):
            continue
        path = _mm._entry_path(entry)
        if path and model_scan.scannable(Path(path)) and model_scan.stored_result(entry, Path(path)) is None:
            out.append(name)
    return out


def _reading() -> Optional[dict]:
    """The record of the child that reads a model now, or None."""
    from .pull import _record_holder_is_gone
    try:
        rec = json.loads(retry_refused(lambda: _file("json").read_text(encoding="utf-8")))
        return rec if not _record_holder_is_gone(rec["owner"], _file("json").parent) else None
    except (OSError, ValueError, RecursionError, KeyError, TypeError):
        return None


def being_checked(path: Path) -> bool:
    """Whether the child reads the model at *path* now."""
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


def _pause_point() -> None:
    """In the child: raises :class:`LetGo` when the file is wanted, and returns only when no
    server says that a model loads or answers."""
    while True:
        if _file("stop").exists():
            raise LetGo
        try:
            if time.time() - _file("wait").stat().st_mtime > _WAIT_VALID_S:
                return
        except OSError:
            return
        time.sleep(_LOOK_EVERY_S)


def check_waiting(on_result: Callable) -> int:
    """In the child: check every waiting model, one after another, and return how many were
    checked. A model whose file is wanted is left for a later run. *on_result* as in
    ``model_scan.scan_registered``. Does nothing while another child runs."""
    from . import model_scan
    if _reading() is not None:
        return 0
    seen: set = set()
    while names := [n for n in waiting(_mm.load_registry()) if n not in seen]:
        name = names[0]
        seen.add(name)
        path = Path(_mm._entry_path(_mm.load_registry().get(name)) or "")
        with contextlib.suppress(LetGo), _claim(path):
            _pause_point()
            model_scan.scan_registered([name], on_result=on_result,
                                       on_progress=lambda *_a: _pause_point())
    return len(seen)


def let_go(path: Path) -> bool:
    """Make the child that reads the model at *path*, or a file of it, close it. True when
    one did, so what failed for a file in use can be tried again."""
    rec = _reading()
    if rec is None:
        return False
    from .model_scan import _gguf_parts
    at, held = Path(path), Path(str(rec.get("path")))
    if held not in at.parents and at not in held.parents and at not in (held, *_gguf_parts(held)):
        return False
    try:
        _file("stop").touch()
    except OSError as e:
        logger.warning("could not ask the check of %s to stop: %s", held.name, e)
        return False
    end = time.monotonic() + _LET_GO_S
    while time.monotonic() < end:
        if _reading() is None:
            return True
        time.sleep(0.05)
    return False


class Checker:
    """Starts the child as a job of the server's job manager *jobs* when models wait.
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
            names = [n for n in waiting(registry) if n not in self._left]
            if not names:
                return False
            self._left.update(names)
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
