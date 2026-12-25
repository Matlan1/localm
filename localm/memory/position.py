# SPDX-License-Identifier: AGPL-3.0-or-later
"""Up to where a memory has read what was said, so that a pass learns from new words only.

One small file beside a memory holds, for every source it learns from ("logs"), a time in
milliseconds since 1970, how often a pass failed there, and marks of the turns behind it that
were read out of order; and the time of the last turn while learning was off. It holds no text."""

from __future__ import annotations

import hashlib
import json
import math
import time
from pathlib import Path
from typing import Iterable, Optional

from localm.storekit import atomic_write

#: After this many failed passes at one place the text there is given up.
MAX_TRIES = 3
_MAX_MARKS = 400


def _now() -> float:
    return time.time() * 1000


def _file(store: Path) -> Path:
    return store.with_name(store.stem + ".read.json")


def _is_time(value) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def _load(store: Path) -> Optional[dict]:
    """``{source: {"at", "tries", "marks"}, "off": time}``: empty when absent or damaged, None
    when the file is there and cannot be opened now."""
    try:
        data = json.loads(_file(store).read_text(encoding="utf-8"))
    except (FileNotFoundError, ValueError, RecursionError):
        return {}
    except OSError:
        return None
    out: dict = {}
    for source, entry in data.items() if isinstance(data, dict) else ():
        if source == "off" and _is_time(entry):
            out[source] = entry
        elif isinstance(entry, dict) and _is_time(entry.get("at")):
            tries, marks = entry.get("tries"), entry.get("marks")
            out[source] = {"at": entry["at"], "tries": tries if type(tries) is int else 0,
                           "marks": [m for m in marks if isinstance(m, str)] if isinstance(marks, list) else []}
            if _is_time(entry.get("from")):
                out[source]["from"] = entry["from"]
    return out


def _change(store: Path, source: str, **values) -> None:
    data = _load(store)
    try:
        if data is None:
            raise PermissionError(f"{_file(store).name} cannot be opened")
        data[source] = {"at": 0.0, "tries": 0, "marks": [], **data.get(source, {}), **values}
        _save(store, data)
    except OSError as e:
        from localm.debuglog import logger
        logger.warning("memory: could not write up to where it has read, so the same words are read again: %s", e)


def _save(store: Path, data: dict) -> None:
    store.parent.mkdir(parents=True, exist_ok=True)
    atomic_write(_file(store), json.dumps(data))


def read_up_to(store: Path, source: str, start: float) -> float:
    """The time up to which the memory in the file *store* has read *source*, never later
    than now. The first call for a source keeps *start*: what was said before it is not
    learned from. Infinite, so nothing counts as unread, while the file cannot be opened."""
    data = _load(store)
    if data is None:
        return math.inf
    at, now = data.get(source, {}).get("at"), _now()
    if at is None or at > now:
        first = at is None
        at = min(start if first else now, now)
        _change(store, source, at=at, **({"from": at} if first else {}))
    return at


def begun(store: Path, source: str) -> float:
    """The time from which on *source* is read; minus infinity when it was not kept."""
    return (_load(store) or {}).get(source, {}).get("from", -math.inf)


def move(store: Path, source: str, at: float, *, keep_marks: bool = False) -> None:
    """Everything of *source* up to *at* is read; a later place stays. The marks go unless
    *keep_marks* says that there is more to read."""
    if not _is_time(at):
        return
    known = (_load(store) or {}).get(source, {})
    _change(store, source, at=max(at, known.get("at", at)), tries=0,
            marks=known.get("marks", []) if keep_marks else [])


def move_all(store: Path) -> None:
    """Everything up to now is read, in every source the memory has read before."""
    for source in (_load(store) or {}).keys() - {"off"}:
        move(store, source, _now())


def failed(store: Path, source: str) -> bool:
    """Count a failed pass at the present place; True when it was the last try."""
    tries = (_load(store) or {}).get(source, {}).get("tries", 0) + 1
    _change(store, source, tries=tries)
    return tries >= MAX_TRIES


def mark(text: str) -> str:
    """What tells a turn with *text* from another one."""
    return hashlib.sha256(" ".join(text.split())[:500].encode("utf-8", "replace")).hexdigest()[:16]


def marks(store: Path, source: str) -> frozenset:
    """The marks of the turns behind the place that were read already."""
    return frozenset((_load(store) or {}).get(source, {}).get("marks", ()))


def add_marks(store: Path, source: str, texts: Iterable[str]) -> None:
    """The turns with *texts* were read out of order: a pass does not read them again."""
    known = (_load(store) or {}).get(source, {}).get("marks", [])
    _change(store, source, marks=list(dict.fromkeys([*known, *map(mark, texts)]))[-_MAX_MARKS:])


def follow(store: Path, source: str, start: float, learning: bool) -> None:
    """Called after every turn: what is said while *learning* is off is not learned from by
    itself later on."""
    read_up_to(store, source, start)
    data = _load(store) or {}
    try:
        if not learning:
            _save(store, {**data, "off": _now()})
        elif "off" in data:
            off = data.pop("off")
            _save(store, data)
            move(store, source, off, keep_marks=True)
    except OSError as e:
        from localm.debuglog import logger
        logger.debug("memory: could not keep that learning is off: %s", e)
