# SPDX-License-Identifier: AGPL-3.0-or-later
"""Whose the files in the models folder are.

localm's own folder is ``<data>/models``. In a shared install it is
``<data>/models/localm``: one that was new when its ``models`` was a link or held files,
or when its data folder held anything that is not localm's. ``models-folder.json`` in
the data folder keeps that answer, the models taken off the list whose files stay, the
choice "always do this for this folder", and notes of localm's own files, which tell them
from others' when ``models`` became a link later.

Stdlib and :mod:`localm.storekit` only at module level: configuration imports it."""

from __future__ import annotations

import ctypes
import json
import logging
import os
import re
import struct
import sys
import threading
from pathlib import Path
from typing import Callable, Iterable, Iterator, Optional

from localm.storekit import (READ_ABSENT, READ_CURRENT, READ_FROM_BACKUP, atomic_write,
                             read_json_state, replace_atomic, store_lock)

FILE = "models-folder.json"
logger = logging.getLogger("localm")
# Taken before the lock file, which refuses a second thread of the same process.
_LOCK = threading.Lock()

MODELS = "models"
OWN = "localm"

DATA_MARKER = ".localm-data"

# The top-level names localm itself creates inside its data folder. In a data
# folder that already existed before setup, only these (and the marker) are
# removed by "delete saved data". Kept in sync with the package by
# test_data_entries_cover_every_data_dir_child.
DATA_FILES = frozenset({
    "config.json", "registry.json", "instance_id.txt", "auth.key", "auth.json",
    "auth.kdf.json", "sessions.json", "model_source_credentials.json",
    "model_meta.json", "runtime_breakdowns.json", "coder-projects.json", "coder-hook-trust.json",
    "coder-job-choices.json", "prompts.json",
    "launcher.json", "chat-memory.md", "model_refs.migrated", "models-folder.json",
})
DATA_DIRS = frozenset({
    "models", "cache", "logs", "run", "sessions", "bug-reports", "tls", "updates",
    "plugins", "rag", "memory", "chats", "coder", "checkpoints", "jobs",
    "activity", "uploads", "share_inbox", "gui_images", "gui_video", "gui_music",
    "gallery_index", "workflows", "mcp-images", "comfyui", "comfyui-models",
    "skills", "app-window", "runtimes", "voices", "tmp", "locks", "pending-pulls",
})
DATA_ENTRIES = frozenset({DATA_MARKER}) | DATA_FILES | DATA_DIRS
_DATA_PATTERNS = ("comfy-launch-*.log", "comfy-launched-*.json")

# Files only a data folder localm has used holds.
_USED = ("registry.json", "registry.json.bak", DATA_MARKER)
# Names the system puts into a folder by itself, in lower case.
_SYSTEM_NAMES = frozenset({"desktop.ini", "thumbs.db", ".ds_store", "lost+found",
                           "$recycle.bin", "system volume information"})


def is_data_entry(name: str) -> bool:
    """Whether *name* is a top-level entry localm creates in its data folder:
    one of DATA_ENTRIES, a ``comfy-launch-*.log`` or ``comfy-launched-*.json``, or the ``.lock`` / ``.bak`` /
    ``.<suffix>.tmp`` companion of one of localm's own files."""
    import fnmatch
    if name in DATA_ENTRIES:
        return True
    if any(fnmatch.fnmatchcase(name, p) for p in _DATA_PATTERNS):
        return True
    for f in DATA_FILES:
        if name in (f + ".lock", f + ".bak") or (
                name.startswith(f + ".") and name.endswith(".tmp")):
            return True
    return False


# ---------------------------------------------------------------- whose folder

def is_link(path) -> bool:
    """Whether *path* is a symbolic link, a junction, or the place of a mounted drive or
    folder."""
    return _points_away(path) or os.path.ismount(path) or _mounted(str(path))


def _points_away(path) -> bool:
    """Whether *path* is a symbolic link or a junction, also one that leads nowhere."""
    isjunction = getattr(os.path, "isjunction", lambda _p: False)
    return os.path.islink(path) or isjunction(path)


def _mounted(path: str) -> bool:
    """Whether Linux lists *path* as a mount, also one of a folder on the same disk."""
    if not sys.platform.startswith("linux"):
        return False
    try:
        with open("/proc/self/mountinfo", encoding="utf-8", errors="surrogateescape") as f:
            places = [line.split(" ")[4] for line in f if line.count(" ") > 4]
    except OSError:
        return False
    here = os.path.join(os.path.realpath(os.path.dirname(os.path.abspath(path))),
                        os.path.basename(path))
    return here in (re.sub(r"\\([0-7]{3})", lambda m: chr(int(m[1], 8)), p) for p in places)


def not_connected(home: Path) -> bool:
    """Whether the models folder is a link that leads nowhere."""
    return os.path.lexists(home / MODELS) and not (home / MODELS).exists()


def not_connected_text(home: Path) -> str:
    """What the user is told while the models folder leads nowhere, else an empty string."""
    return (f"Your models folder is not connected: {os.path.realpath(home / MODELS)}"
            if not_connected(home) else "")


def _foreign(home: Path) -> bool:
    """Whether *home* holds anything that is neither localm's nor the system's."""
    return any(not is_data_entry(n) and n.lower() not in _SYSTEM_NAMES
               for n in os.listdir(home))


def is_shared(own: Path) -> bool:
    """Whether localm's own folder *own* lies in a models folder it shares."""
    return own.name == OWN and own.parent.name == MODELS


def data_folder(own: Path) -> Path:
    """The data folder localm's own folder *own* belongs to."""
    return own.parent.parent if is_shared(own) else own.parent


def own_folder(home: Path) -> Path:
    """localm's own folder in the data folder *home*: the kept answer, else what the
    folder shows now. A folder that cannot be looked into counts as shared. Without an
    answer, or while it cannot be read, a ``models/localm`` that is there is localm's."""
    kept = _read(home)
    models = home / MODELS
    if kept and "shared" in kept:
        shared = bool(kept["shared"])
    elif (models / OWN).is_dir():
        shared = True
    elif kept is None or any((home / n).exists() for n in _USED):
        shared = False
    else:
        try:
            shared = (is_link(models) or models.is_dir() and any(models.iterdir())
                      or home.is_dir() and _foreign(home))
        except OSError:
            shared = True
    return models / OWN if shared else models


def remember(home: Path, own: Path) -> None:
    """Keep the answer that *own* is localm's folder, and what ``models`` is now, unless an
    answer is kept already: ``link`` is False for a folder, True for a link and "mount" for
    a mounted drive or folder. A link that is gone becomes False; a mount does not, because
    the drive can be away."""
    kept = _read(home)
    models = home / MODELS
    if kept is not None and "shared" not in kept:
        answer = {"shared": is_shared(own),
                  "link": _points_away(models) or is_link(models) and "mount"}
        _change(home, lambda d: d.update({**answer, **d}))
    elif kept and not kept["shared"] and kept.get("link") is True and not is_link(models):
        _change(home, lambda d: d.update(link=False))


# ---------------------------------------------------------------- the file

def _read(home: Path) -> Optional[dict]:
    """What is kept for *home*, empty when nothing is; None when the file is there and
    cannot be read, also after waiting for another process that is replacing it. For a
    damaged file it is what the ``.bak`` holds, else what the folder shows: ``models/localm``
    is there only in a shared one, and no file is noted."""
    data, state = read_json_state(home / FILE, dict)
    if state in (READ_CURRENT, READ_ABSENT) and isinstance(data, dict):
        return data
    if not _damaged(home / FILE):
        return None
    if state == READ_FROM_BACKUP and isinstance(data, dict):
        return data
    return {"shared": (home / MODELS / OWN).is_dir(), "link": False}


def _damaged(path: Path) -> bool:
    """Whether the file *path* can be read and does not hold what localm writes."""
    try:
        return not isinstance(json.loads(path.read_bytes()), dict)
    except OSError:
        return False
    except (ValueError, RecursionError):
        return True


def _change(home: Path, change: Callable[[dict], object]) -> None:
    """Read, *change* and write what is kept for *home*; the file before it becomes the
    ``.bak``. Raises OSError, and leaves the file as it is, when it cannot be read."""
    with _LOCK, store_lock(home / FILE):
        data = _read(home)
        if data is None:
            raise OSError(f"{home / FILE} cannot be read, so it was not changed")
        change(data)
        if (home / FILE).is_file() and not _damaged(home / FILE):
            replace_atomic(home / FILE, home / (FILE + ".bak"))
        atomic_write(home / FILE, json.dumps(data, indent=2) + "\n")


def through(own: Path) -> Optional[Callable[[str], str]]:
    """How a path is written that lies where the link ``models`` leads to: through
    ``models``. None when ``models`` is no link."""
    models = str(data_folder(own) / MODELS)
    real = os.path.realpath(models).rstrip("/\\")
    if not real or not is_link(models):
        return None

    def write(path: str) -> str:
        inside = (os.path.normcase(path[:len(real)]) == os.path.normcase(real)
                  and path[len(real):][:1] in ("/", os.sep))
        return models + path[len(real):] if inside else path
    return write


# ---------------------------------------------------------------- notes of localm's files

def became_link(home: Path) -> bool:
    """Whether ``models`` was localm's own folder and is a link now, so that only the notes
    tell localm's files. True as well while what is kept cannot be read."""
    kept = _read(home)
    return kept is None or kept.get("link") is False and is_link(home / MODELS)


def _marks(home: Path, paths: Iterable[Path]) -> Iterator[tuple[str, list]]:
    """``(key, [size, time, creation time])`` of each file among *paths* and in the folders
    among them that lies in ``models``, hidden ones left out. 0 for a creation time the
    system does not give."""
    for path in paths:
        top = key(home, path) or ""
        if not top.startswith(MODELS + "/"):
            continue
        for f in [path] if path.is_file() else path.rglob("*"):
            k = top if f == path else f"{top}/{f.relative_to(path).as_posix()}"
            if f.is_file() and not any(part.startswith(".") for part in k.split("/")):
                st = f.stat()
                yield k, [st.st_size, st.st_mtime, _born(f, st)]


def _born(path: Path, st: os.stat_result) -> float:
    """When the file *path* was made, 0 when the system does not tell. Python gives it on
    Windows and macOS; on Linux the system call ``statx`` does."""
    if hasattr(st, "st_birthtime") or not sys.platform.startswith("linux"):
        return getattr(st, "st_birthtime", 0)
    statx, found = getattr(ctypes.CDLL(None), "statx", None), ctypes.create_string_buffer(256)
    at_fdcwd, btime = -100, 0x800
    if statx is None or statx(at_fdcwd, os.fsencode(path), 0, btime, found) != 0:
        return 0
    (given,), (sec, nsec) = struct.unpack_from("I", found), struct.unpack_from("qI", found, 80)
    return sec + nsec / 1e9 if given & btime else 0


def note(home: Path, paths: Iterable[Path], *, own: bool = False) -> None:
    """Note the files *paths*, and those in the folders among them, as localm's. After
    ``models`` became a link only with *own*: localm put them there itself. In one that was a
    link at first nothing is noted until it is a folder with files again. What cannot be
    noted is logged; it counts as another program's then."""
    kept = _read(home) or {}
    link = kept.get("link")
    if kept.get("shared") or link is None or is_link(home / MODELS) and (link or not own):
        return
    old = kept.get("notes") or {}
    try:
        new = {k: m for k, m in _marks(home, paths) if old.get(k) != m}
        if new:
            _change(home, lambda d: (d.update(link=False),
                                     d.setdefault("notes", {}).update(new)))
    except OSError as e:
        logger.warning("could not note localm's own model files: %s", e)


def noted(home: Path, paths: Iterable[Path]) -> bool:
    """Whether every file of the model *paths* is as noted: its size, its time (within two
    seconds), and not made earlier. False when one was never noted, cannot be read, or the
    system does not tell when it was made."""
    notes = (_read(home) or {}).get("notes") or {}
    try:
        now = list(_marks(home, paths))
    except OSError:
        return False
    return bool(now) and all(
        k in notes and m[0] == notes[k][0] and abs(m[1] - notes[k][1]) <= 2
        and m[2] and notes[k][2] and m[2] >= notes[k][2] - 2 for k, m in now)


# ---------------------------------------------------------------- off the list

def key(home: Path, path) -> Optional[str]:
    """*path* as ``models/...`` or as a path in the data folder *home*, whatever a link
    leads to; None when it lies in neither."""
    real = os.path.realpath(path)
    for root, name in ((home / MODELS, MODELS), (home, "")):
        base = os.path.realpath(root)
        try:
            inside = os.path.commonpath([base, real]) == os.path.commonpath([base])
        except ValueError:
            continue
        if inside and os.path.normcase(real) != os.path.normcase(base):
            return Path(name, os.path.relpath(real, base)).as_posix()
    return None


def _stamp(path: Path) -> Optional[list]:
    """The size of the file or folder *path* and its newest time; None when it is gone."""
    try:
        files = [path] if path.is_file() else [p for p in path.rglob("*") if p.is_file()]
        stats = [p.stat() for p in files]
    except OSError:
        return None
    return [sum(s.st_size for s in stats), int(max(s.st_mtime for s in stats))] if stats else None


def off_list(home: Path) -> dict:
    """``{key: {"name", "entry", "stamp"}}`` of the models taken off the list."""
    rows = (_read(home) or {}).get("off_list")
    return {k: r for k, r in rows.items() if isinstance(r, dict)
            and isinstance(r.get("entry"), dict)} if isinstance(rows, dict) else {}


def off_paths(home: Path) -> set:
    """The real paths of the models off the list that have not changed since."""
    return {os.path.realpath(home / k) for k, r in off_list(home).items()
            if _stamp(home / k) == r.get("stamp") is not None}


def take_off(home: Path, path, name: str, entry: dict) -> None:
    """Keep the model at *path* off the list; *name* and *entry* bring it back."""
    k = key(home, path)
    if k is not None:
        row = {"name": name, "entry": entry, "stamp": _stamp(home / k)}
        _change(home, lambda d: d.setdefault("off_list", {}).update({k: row}))


def forget(home: Path, path) -> None:
    """Drop the model at *path* from the ones off the list."""
    rows = off_list(home)
    k = key(home, path) if rows else None
    if k in rows:
        _change(home, lambda d: d.get("off_list", {}).pop(k, None))


# ---------------------------------------------------------------- always

def always(home: Path) -> bool:
    """Whether files in the shared models folder are to be deleted as a rule, chosen for
    the folder ``models`` leads to now."""
    return (_read(home) or {}).get("always") == os.path.realpath(home / MODELS)


def set_always(home: Path, on: bool) -> None:
    value = os.path.realpath(home / MODELS) if on else None
    if always(home) != on:
        _change(home, lambda d: d.update(always=value))
