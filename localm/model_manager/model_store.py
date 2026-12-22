# SPDX-License-Identifier: AGPL-3.0-or-later
"""What localm remembers about model files beside the model list, in
``<data dir>/model-files.json``.

``kept``: models taken off the list whose files stay, so that the scan of the models
folder does not list them again.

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
    kept = data.get("kept")
    return {"kept": dict(kept) if isinstance(kept, dict) else {}}


def read() -> dict:
    """``{"kept": {...}}``; empty when there is no readable file."""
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


# --------------------------------------------------------------- kept models

def _kept_row(name: str, entry: dict, path: Path) -> dict:
    st = None if path.is_dir() else model_files.stamp(path)
    return {"name": name, "entry": dict(entry), "at": _spelled(path),
            "stamp": list(st) if st else None}


def keep(name: str, entry: dict, path: Path) -> None:
    """Remember that the model *entry* was taken off the list as *name* and its files stay."""
    row = _kept_row(name, entry, path)
    update(lambda d: d["kept"].__setitem__(key(path), row))


def forget(paths: Iterable[Path]) -> dict:
    """Remove what is remembered about the files or folders *paths*; returns it."""
    keys = [key(p) for p in paths]
    rows: dict = {}

    def _drop(d: dict) -> None:
        rows.update({k: d["kept"].pop(k) for k in keys if k in d["kept"]})
    update(_drop)
    return rows


def restore(rows: dict) -> None:
    """Remember again what :func:`forget` returned. A failure is logged: the scan then
    lists those models."""
    if not rows:
        return
    try:
        update(lambda d: d["kept"].update(rows))
    except OSError as e:
        logger.warning("could not write %s; the scan lists %s again: %s", FILE_NAME,
                       ", ".join(str(r.get("name")) for r in rows.values()), e)


def kept_path(k: str, row: Optional[dict] = None) -> Path:
    """The path of the kept model with the key *k*; spelled as on disk when its *row* is
    given."""
    at = (row or {}).get("at")
    p = Path(at if isinstance(at, str) and _folded(at) == k else k)
    return p if p.is_absolute() else _mm.MODELS_DIR.resolve() / p


def kept_models(reg: Optional[dict] = None) -> dict[str, dict]:
    """``{key: row}`` of the models that are off the list: remembered, not registered
    again since, and, for a file, still the same file (a missing one counts as the same).
    A row's ``name`` is one no listed and no other kept model has; ``was`` is the name it
    had on the list."""
    rows = read()["kept"]
    if not rows:
        return {}
    reg = reg if reg is not None else _mm.load_registry()
    listed = set()
    for entry in reg.values():
        epath = _mm._entry_path(entry)
        if epath is not None:
            try:
                listed.add(key(Path(epath)))
            except (OSError, ValueError):
                continue
    out: dict = {}
    taken = set(reg)
    for k, row in sorted(rows.items()):
        if (k in listed or not isinstance(row, dict) or not isinstance(row.get("entry"), dict)
                or not isinstance(row.get("name"), str)):
            continue
        now = model_files.stamp(kept_path(k)) if row.get("stamp") else None
        if now is not None and list(now) != row["stamp"]:
            continue
        out[k] = {**row, "was": row["name"], "name": _free_name(row["name"], taken)}
        taken.add(out[k]["name"])
    return out


def _free_name(name: str, taken: set) -> str:
    free, n = name, 2
    while free in taken:
        free, n = f"{name}-{n}", n + 1
    return free


def tidy(reg: dict) -> None:
    """Drop the rows :func:`kept_models` no longer counts."""
    valid = kept_models(reg)
    if set(read()["kept"]) - set(valid):
        update(lambda d: d.__setitem__("kept", {k: v for k, v in d["kept"].items() if k in valid}))
