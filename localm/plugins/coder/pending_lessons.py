# SPDX-License-Identifier: AGPL-3.0-or-later
"""Pending lessons: the input of a coder lesson still being distilled, kept on disk
until the lesson is stored.

A background reflection writes its input here when a session closes and deletes it
once the lesson is stored. A process that ends first (a client that kills the MCP
server, a crash, a stop that skips the lesson) leaves the file, and the next coder
agent of any later process distils it (:func:`start_recovery`), once each, at most
:data:`MAX_ATTEMPTS` times. Files live under ``<home>/coder/pending_lessons``, like
the episodes they become."""

from __future__ import annotations

import json
import os
import re
import threading
import uuid
from pathlib import Path
from typing import Callable, Optional

from localm.storekit import atomic_write, lock_create_refusal_is_transient

from .episodes import EpisodeStore, ReflectionAbandoned, _key_for, reflect_and_store

#: Times a pending lesson is handed to the model before it is set aside.
MAX_ATTEMPTS = 3

#: Longest stored task, diff and error text: the caps the reflection prompt applies.
_MAX_TASK = 1000
_MAX_DIFF = 6000
_MAX_ERRORS = 2000

_SUFFIX = ".json"
_BAD_SUFFIX = ".bad"
_CLAIM_SUFFIX = ".claim"
_VERSION = 1
_REQUIRED = {"task": str, "diff": str, "outcome": str, "files": list,
             "turns": int, "errors": str, "cwd": str, "ts": (int, float),
             "attempts": int}


def pending_root() -> Path:
    """The pending-lessons data dir, resolved at call time."""
    from localm.config import home_dir
    return (home_dir() / "coder" / "pending_lessons").resolve()


def write(*, cwd: Path, task: str, diff: str, outcome: str, files: list,
          turns: int, errors: str, ts: float,
          root: Optional[Path] = None, payer: str = "") -> Optional[Path]:
    """Write one pending lesson atomically, under the lock of its project's episode log,
    and return its path; None when the project's lessons were erased after *ts*, or
    (logged at WARNING) when it cannot be written. The text is cut to the lengths the
    reflection prompt uses. *payer* names the LocaLM key the session ran for, "" the
    owner."""
    base = Path(root) if root is not None else pending_root()
    record = {"version": _VERSION, "task": (task or "")[:_MAX_TASK],
              "diff": (diff or "")[:_MAX_DIFF], "outcome": outcome,
              "files": [str(f) for f in (files or [])], "turns": int(turns or 0),
              "errors": (errors or "")[:_MAX_ERRORS], "cwd": str(cwd),
              "ts": float(ts), "attempts": 0, "payer": payer}
    path = base / f"{int(ts * 1000):013d}-{uuid.uuid4().hex[:12]}{_SUFFIX}"
    try:
        base.mkdir(parents=True, exist_ok=True)
        store = EpisodeStore(Path(cwd), root=root)
        with store._locked():
            if store.erased(ts):
                return None
            atomic_write(path, json.dumps(record))
    except OSError as e:
        from localm.debuglog import logger
        logger.warning("episodic memory: the input of a lesson could not be kept "
                       "for a later start (%s); the lesson is lost if this process "
                       "ends before it is written", e)
        return None
    return path


def discard(path: Optional[Path]) -> None:
    """Delete the pending lesson at *path* (None and a missing file are fine)."""
    if path is None:
        return
    try:
        Path(path).unlink()
    except FileNotFoundError:
        pass
    except OSError as e:
        from localm.debuglog import logger
        logger.warning("episodic memory: the stored lesson's pending file %s could "
                       "not be deleted (%s); it is distilled again at the next "
                       "start", Path(path).name, e)


def of_project(cwd: Path, *, root: Optional[Path] = None) -> list[Path]:
    """The files of *cwd*'s unfinished lessons, those set aside and those a process did not
    finish writing included, and every file that is no lesson any more: it names no project
    and is never distilled. Raises OSError when the folder or a file cannot be read."""
    from localm.procid import pid_alive
    base = Path(root) if root is not None else pending_root()
    key, found = _key_for(cwd), []
    for name in sorted(os.listdir(base) if base.exists() else []):
        writer = re.search(r"\.json\.(\d+)\.\d+\.tmp$", name)
        if not writer and not name.endswith((_SUFFIX, _SUFFIX + _BAD_SUFFIX)):
            continue
        try:
            project = json.loads((base / name).read_text(encoding="utf-8")).get("cwd")
        except FileNotFoundError:
            continue
        except (ValueError, RecursionError, AttributeError):
            project = None
            if writer and pid_alive(int(writer[1])):
                continue
        try:
            if not isinstance(project, str) or _key_for(Path(project)) == key:
                found.append(base / name)
        except OSError:
            continue
    return found


def forget(cwd: Path, *, root: Optional[Path] = None) -> None:
    """Delete the files of_project() names until it names none. The caller holds the lock of
    *cwd*'s episode log. Raises OSError when one cannot be read or deleted."""
    while files := of_project(cwd, root=root):
        for path in files:
            path.unlink(missing_ok=True)


def _read(path: Path) -> dict:
    """The record in *path*. Raises ValueError when it is unreadable or not a
    pending lesson."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, RecursionError) as e:
        raise ValueError(f"cannot be read ({type(e).__name__})") from e
    if not isinstance(data, dict):
        raise ValueError("is not a JSON object")
    for key, kind in _REQUIRED.items():
        if key not in data or isinstance(data[key], bool) or not isinstance(
                data[key], kind):
            raise ValueError(f"has no valid {key!r}")
    return data


def _set_aside(path: Path, reason: str) -> None:
    from localm.debuglog import logger
    target = path.with_name(path.name + _BAD_SUFFIX)
    try:
        os.replace(path, target)
        logger.warning("episodic memory: the pending lesson %s %s; it is set "
                       "aside as %s and no lesson is written from it", path.name,
                       reason, target.name)
    except OSError as e:
        logger.warning("episodic memory: the pending lesson %s %s and could not be "
                       "set aside (%s); it is skipped", path.name, reason, e)


def _claim_refused(claim: Path, error: OSError) -> None:
    """Log that the claim file *claim* could not be created; the lesson is left
    for the next start."""
    from localm.debuglog import logger
    logger.warning("episodic memory: the claim %s could not be created (%s); that "
                   "pending lesson is left for the next start", claim.name, error)


def _claim(path: Path) -> Optional[Path]:
    """Take the claim on *path* for this process: a ``.claim`` file holding this
    pid, created exclusively. A claim of a process that is gone is taken over.
    None when a live process holds it."""
    from localm.procid import pid_alive
    claim = path.with_name(path.name + _CLAIM_SUFFIX)
    for _ in range(2):
        try:
            fd = os.open(claim, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            try:
                holder = int(claim.read_text(encoding="utf-8").strip() or 0)
            except (OSError, ValueError):
                holder = 0
            if holder and pid_alive(holder):
                return None
            try:
                claim.unlink()
            except OSError:
                return None
            continue
        except PermissionError as e:
            if not lock_create_refusal_is_transient(e):
                _claim_refused(claim, e)
            return None
        except OSError as e:
            _claim_refused(claim, e)
            return None
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(str(os.getpid()))
        return claim
    return None


def recover(complete: Callable[[str], str], *, root: Optional[Path] = None,
            store_root: Optional[Path] = None,
            abandoned: Optional[threading.Event] = None,
            payer: str = "", paid: bool = False) -> int:
    """Distil every pending lesson found, oldest first, with *complete* (the
    model call of ``episodes.reflect_and_store``), and delete each one whose
    lesson is settled. Returns how many were settled.

    Each file is handled once per call. A file that is unreadable or not a
    pending lesson, or that has already been handed to the model
    :data:`MAX_ATTEMPTS` times, is renamed with a ``.bad`` suffix and logged at
    WARNING. A file whose model call failed stays for the next start, its attempt
    counted. A file a live process is distilling is left alone. With *paid* True
    (*complete* costs *payer* money) a lesson of another payer is left as it is.
    Stops at the first sign that *abandoned* is set. Never raises."""
    from localm.debuglog import logger
    base = Path(root) if root is not None else pending_root()
    settled = 0
    try:
        files = sorted(p for p in base.glob(f"*{_SUFFIX}") if p.is_file())
    except OSError as e:
        logger.warning("episodic memory: the pending lessons could not be listed "
                       "(%s)", e)
        return 0
    for path in files:
        if abandoned is not None and abandoned.is_set():
            break
        try:
            claim = _claim(path)
            if claim is None:
                continue
            try:
                settled += _recover_one(path, complete, store_root, abandoned,
                                        payer if paid else None)
            finally:
                try:
                    claim.unlink()
                except OSError:
                    pass
        except Exception as e:
            logger.warning("episodic memory: the pending lesson %s could not be "
                           "distilled (%s); it stays for the next start", path.name, e)
    return settled


def _recover_one(path: Path, complete: Callable[[str], str],
                 store_root: Optional[Path],
                 abandoned: Optional[threading.Event],
                 only_payer: Optional[str] = None) -> int:
    """Distil the pending lesson at *path*, whose claim this process holds,
    unless *only_payer* is given and the lesson is another payer's. Returns 1
    when it is settled, else 0."""
    from localm.debuglog import logger
    if not path.exists():
        return 0
    try:
        data = _read(path)
    except ValueError as e:
        _set_aside(path, f"is unusable: it {e}")
        return 0
    if only_payer is not None and data.get("payer", "") != only_payer:
        return 0
    if data["attempts"] >= MAX_ATTEMPTS:
        _set_aside(path, f"was handed to the model {data['attempts']} times without "
                         "a stored lesson")
        return 0
    data["attempts"] += 1
    store = EpisodeStore(Path(data["cwd"]), root=store_root)
    with store._locked():
        if store.erased(data["ts"]) or not path.exists():
            discard(path)
            return 0
        atomic_write(path, json.dumps(data))
    failed: list = []

    def _watched(prompt: str) -> str:
        try:
            return complete(prompt)
        except ReflectionAbandoned:
            raise
        except Exception as e:
            failed.append(e)
            raise

    try:
        episode = reflect_and_store(store, task=data["task"], diff=data["diff"],
                          outcome=data["outcome"], files=data["files"],
                          turns=data["turns"], errors=data["errors"],
                          complete=_watched, ts=data["ts"])
    except ReflectionAbandoned:
        logger.info("episodic memory: the pending lesson %s was not finished; the "
                    "process is stopping, so it stays for the next start", path.name)
        return 0
    if failed:
        logger.info("episodic memory: the model call for the pending lesson %s "
                    "failed (%s); it stays for the next start", path.name, failed[0])
        return 0
    discard(path)
    if not (episode.summary or episode.what_worked or episode.what_failed
            or episode.lesson):
        logger.info("episodic memory: the model gave no usable lesson for the pending "
                    "lesson %s; it is discarded and nothing is stored", path.name)
        return 1
    logger.info("episodic memory: the pending lesson %s from an earlier run was "
                "distilled and stored", path.name)
    return 1


_recovery_lock = threading.Lock()
_recovery_started = False


def start_recovery(complete: Callable[[str], str],
                   abandoned: threading.Event, *, payer: str = "",
                   paid: bool = False) -> Optional[threading.Thread]:
    """Distil the pending lessons on a daemon thread, the first time this is
    called in the process; None on every later call or when none is pending.
    With *paid* True that run distils *payer*'s own lessons only (see
    ``recover``); the others stay for a later start.
    *complete* is the model call, *abandoned* ends the work when the process
    stops. The caller registers the thread so a stop can wait for it."""
    global _recovery_started
    with _recovery_lock:
        if _recovery_started:
            return None
        _recovery_started = True
    try:
        if not any(pending_root().glob(f"*{_SUFFIX}")):
            return None
    except OSError:
        return None
    thread = threading.Thread(
        target=lambda: recover(complete, abandoned=abandoned, payer=payer,
                               paid=paid),
        name="coder-pending-lessons", daemon=True)
    return thread
