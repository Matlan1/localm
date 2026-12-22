# SPDX-License-Identifier: AGPL-3.0-or-later
"""What localm remembers about model files beside the model list, in
``<data dir>/model-files.json``.

``kept``: models taken off the list whose files stay, so that the scan of the models
folder does not list them again. ``placed``: the files localm itself put into the
models folder, with size and time, which only matters when that folder is a link
(:func:`localm.model_manager.removal.deletable`).

LOCK ORDER: the registry lock, then the lock of this file."""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any, Callable, Iterable, Optional

import localm.model_manager as _mm  # read package-patchable names at call time

from .. import storekit
from ..debuglog import logger
from . import model_files

FILE_NAME = "model-files.json"


def store_path() -> Path:
    return _mm.MODELS_DIR.parent / FILE_NAME


def key(path: Path) -> str:
    """How *path* is written down: relative to the models folder when it lies there, so
    a data folder that is moved keeps its records, else in full."""
    return _folded(_spelled(path))


def _spelled(path: Path) -> str:
    real = Path(path).resolve()
    try:
        return real.relative_to(_mm.MODELS_DIR.resolve()).as_posix()
    except ValueError:
        return str(real)


def _folded(text: str) -> str:
    folded = os.path.normcase(text)
    return folded if os.path.isabs(text) else folded.replace("\\", "/")


def _shaped(data: Any) -> dict:
    data = data if isinstance(data, dict) else {}
    out: dict = {}
    for section in ("kept", "placed"):
        value = data.get(section)
        out[section] = dict(value) if isinstance(value, dict) else {}
    return out


def read() -> dict:
    """``{"kept": {...}, "placed": {...}}``; both empty when there is no readable file."""
    return _shaped(storekit.read_json_state(store_path(), {})[0])


def update(change: Callable[[dict], None]) -> None:
    """Change the file under its lock. One that cannot be read is kept beside it under
    another name and a new one is started."""
    from ..config import _atomic_write_json
    path = store_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    with storekit.store_lock(path):
        data, state = storekit.read_json_state(path, {})
        if state == storekit.READ_UNREADABLE:
            aside = path.with_name(f"{FILE_NAME}.unreadable-{time.time_ns()}")
            os.replace(path, aside)
            logger.warning("%s could not be read; it is kept as %s. Models taken off the list "
                           "are listed again.", path.name, aside.name)
        data = _shaped(data)
        before = {k: dict(v) for k, v in data.items()}
        change(data)
        if data != before:
            _atomic_write_json(path, data)


# --------------------------------------------------------------- placed files

def _in_models(path: Path) -> bool:
    return _mm.MODELS_DIR.resolve() in Path(path).resolve().parents


def note_placed(paths: Iterable[Path]) -> None:
    """Record that localm put the files *paths* where they are. Paths outside the models
    folder are left out. A failure is logged: the files then count as not placed."""
    try:
        rows = {}
        for p in paths:
            st = model_files.stamp(p)
            if st is not None and _in_models(p):
                rows[key(p)] = list(st)
        if rows:
            update(lambda d: d["placed"].update(rows))
    except (OSError, TimeoutError, ValueError) as e:
        logger.warning("could not record which model files localm placed: %s", e)


def is_placed(path: Path, data: Optional[dict] = None) -> bool:
    """True when localm put the file *path* there and it was not changed since."""
    st = model_files.stamp(path)
    row = (data if data is not None else read())["placed"].get(key(path))
    return st is not None and row == list(st)


class rewriting:
    """``with rewriting(paths):`` around localm replacing files it may have placed: those
    it had placed stay marked with their new size and time."""

    def __init__(self, paths: Iterable[Path]) -> None:
        self._paths = [Path(p) for p in paths]

    def __enter__(self) -> None:
        data = read()
        self._mine = [p for p in self._paths if data["placed"] and is_placed(p, data)]

    def __exit__(self, kind, _value, _tb) -> None:
        if self._mine:
            note_placed(self._mine)


# --------------------------------------------------------------- kept models

def _kept_row(name: str, entry: dict, path: Path) -> dict:
    st = None if path.is_dir() else model_files.stamp(path)
    return {"name": name, "entry": dict(entry), "at": _spelled(path),
            "stamp": list(st) if st else None}


def keep(name: str, entry: dict, path: Path) -> None:
    """Remember that the model *entry* was taken off the list as *name* and its files stay."""
    row = _kept_row(name, entry, path)
    update(lambda d: d["kept"].__setitem__(key(path), row))


def forget(paths: Iterable[Path]) -> None:
    """Remove what is remembered about the files or folders *paths*."""
    keys = [key(p) for p in paths]

    def _drop(d: dict) -> None:
        for k in keys:
            d["kept"].pop(k, None)
            d["placed"].pop(k, None)
    update(_drop)


def kept_path(k: str, row: Optional[dict] = None) -> Path:
    """The path of the kept model with the key *k*; spelled as on disk when its *row* is
    given."""
    at = (row or {}).get("at")
    p = Path(at if isinstance(at, str) and _folded(at) == k else k)
    return p if p.is_absolute() else _mm.MODELS_DIR.resolve() / p


def kept_models(reg: Optional[dict] = None) -> dict[str, dict]:
    """``{key: row}`` of the models that are off the list: remembered, not registered
    again since, and, for a file, still the same file (a missing one counts as the same)."""
    rows = read()["kept"]
    if not rows:
        return {}
    listed = set()
    for entry in (reg if reg is not None else _mm.load_registry()).values():
        epath = _mm._entry_path(entry)
        if epath is not None:
            try:
                listed.add(key(Path(epath)))
            except (OSError, ValueError):
                continue
    out = {}
    for k, row in rows.items():
        if (k in listed or not isinstance(row, dict) or not isinstance(row.get("entry"), dict)
                or not isinstance(row.get("name"), str)):
            continue
        now = model_files.stamp(kept_path(k)) if row.get("stamp") else None
        if now is not None and list(now) != row["stamp"]:
            continue
        out[k] = row
    return out


def tidy(reg: dict) -> None:
    """Drop the rows :func:`kept_models` no longer counts."""
    valid = kept_models(reg)
    if set(read()["kept"]) - set(valid):
        update(lambda d: d.__setitem__("kept", {k: v for k, v in d["kept"].items() if k in valid}))
