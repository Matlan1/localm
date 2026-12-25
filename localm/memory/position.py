# SPDX-License-Identifier: AGPL-3.0-or-later
"""Up to where a memory has read what was said, so that a pass learns from new words only.

One small file beside a memory holds, for every source it learns from ("logs"), a time in
milliseconds since 1970, how often a pass failed there, marks of the turns behind it that
were read out of order, and the stretches before it that were passed over; and the time of the last turn while learning was off. It holds no text.

A second file holds the names of the messages the owner wrote on the page, each with the time
it was said and where it is learned from."""

from __future__ import annotations

import hashlib
import json
import math
import threading
import time
from pathlib import Path
from typing import Callable, Iterable, Optional

from localm.storekit import atomic_write

#: After this many failed passes at one place the text there is given up.
MAX_TRIES = 3
_MAX_MARKS = 400
_MAX_NOTED = 3000
_NOTED_LOCK = threading.Lock()
#: Where a message of the page is learned from: the saved chat, not read yet or read; not
#: there, because a log holds it; nowhere, because learning was off.
UNREAD, READ, LOGGED, OFF = range(4)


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
            left_out = entry.get("left_out")
            out[source]["left_out"] = [s for s in left_out if isinstance(s, list) and len(s) == 2 and all(
                map(_is_time, s))] if isinstance(left_out, list) else []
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


def _save(store: Path, data: dict, path: Optional[Path] = None) -> None:
    store.parent.mkdir(parents=True, exist_ok=True)
    atomic_write(path or _file(store), json.dumps(data))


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


def was_read(store: Path, source: str) -> Callable[[float], bool]:
    """Tells of a time whether a pass has read what was said then."""
    known = (_load(store) or {}).get(source, {})
    start, at, left_out = known.get("from", -math.inf), known.get("at", -math.inf), known.get("left_out", [])
    return lambda t: start < t <= at and not any(a < t <= b for a, b in left_out)


def move(store: Path, source: str, at: float, *, keep_marks: bool = False, left_out: bool = False) -> None:
    """Everything of *source* up to *at* is read, or, with *left_out*, is passed over; a
    later place stays. The marks go unless *keep_marks* says that there is more to read."""
    if not _is_time(at):
        return
    known = (_load(store) or {}).get(source, {})
    old = known.get("at", at)
    spans = [*known.get("left_out", []), [old, at]] if left_out and at > old else known.get("left_out", [])
    _change(store, source, at=max(at, old), tries=0, left_out=spans[-50:],
            marks=known.get("marks", []) if keep_marks else [])


def move_all(store: Path) -> None:
    """Everything up to now is read, in every source the memory has read before."""
    for source in (_load(store) or {}).keys() - {"off"}:
        move(store, source, _now())
    with _NOTED_LOCK:
        try:
            if known := noted(store):
                _save(store, {name: (at, LOGGED) for name, (at, _state) in known.items()}, _noted_file(store))
        except OSError as e:
            from localm.debuglog import logger
            logger.warning("memory: what to read from the saved chats could not be cleared: %s", e)


def passed_over(store: Path, source: str) -> Callable[[float], bool]:
    """Tells of a time whether what was said then was left out of learning."""
    spans = (_load(store) or {}).get(source, {}).get("left_out", [])
    return lambda t: any(a < t <= b for a, b in spans)


def _noted_file(store: Path) -> Path:
    return store.with_name(store.stem + ".chats.json")


def noted(store: Path) -> dict[str, tuple[float, int]]:
    """``{name: (when it was said, UNREAD, READ, LOGGED or OFF)}`` for the memory in the file
    *store*, the oldest first. Raises OSError when the file is there and cannot be opened."""
    from localm.storekit import retry_refused
    path = _noted_file(store)
    try:
        data = json.loads(retry_refused(lambda: path.read_text(encoding="utf-8"), path=path))
    except FileNotFoundError:
        return {}
    except (ValueError, RecursionError):
        from localm.debuglog import logger
        logger.warning("memory: %s is damaged; messages it named are not learned from", path.name)
        return {}
    return {name: tuple(entry) for name, entry in (data.items() if isinstance(data, dict) else ())
            if isinstance(entry, list) and len(entry) == 2 and _is_time(entry[0]) and entry[1] in range(4)}


def note(store: Path, names: Iterable[str], state: Optional[int], *, anew: bool = False) -> list[str]:
    """The messages *names* were said now, one after the other, and are learned from as
    *state* says; None: their chat was deleted. A name that is noted already keeps its time
    and, unless *anew* or while it is OFF, its state. Returns the names that got the state."""
    from localm.debuglog import logger
    with _NOTED_LOCK:
        try:
            known, now = noted(store), _now()
            given = [n for n in names if anew or known.get(n, (0, OFF))[1] == OFF]
            for i, name in enumerate(given):
                at = known.pop(name, (now + i, OFF)) if anew else (now + i, OFF)
                if state is not None:
                    known[name] = (at[0], state)
            known = dict(sorted(known.items(), key=lambda item: item[1][0]))
            for name in list(known)[:-_MAX_NOTED]:
                if known.pop(name)[1] == UNREAD:
                    logger.warning("memory: a message in the saved chats is too long ago and is not learned from")
            if given:
                _save(store, known, _noted_file(store))
            return given
        except OSError as e:
            logger.warning("memory: could not note where messages are learned from: %s", e)
            return []


def failed(store: Path, source: str) -> bool:
    """Count a failed pass at the present place; True when it was the last try."""
    tries = (_load(store) or {}).get(source, {}).get("tries", 0) + 1
    _change(store, source, tries=tries)
    return tries >= MAX_TRIES


def mark(text: str, reply: str = "") -> str:
    """What tells a user turn with *text* from another one. A very short one, like "Yes,
    please.", is told from others by the beginning of the *reply* before it, too."""
    from localm.textnorm import strip_think
    text = " ".join(text.split())
    if len(text) < 40 and len(text.split()) < 5:
        text += "\n" + " ".join(strip_think(reply).split())[:200]
    return hashlib.sha256(" ".join(text.split()).encode("utf-8", "replace")).hexdigest()[:16]


def marks(store: Path, source: str) -> frozenset:
    """The marks of the turns behind the place that were read already."""
    return frozenset((_load(store) or {}).get(source, {}).get("marks", ()))


def add_marks(store: Path, source: str, new: Iterable[str], start: float) -> None:
    """The turns with the marks *new* were read out of order: a pass does not read them
    again. *start* is as for :func:`read_up_to`."""
    read_up_to(store, source, start)
    known = (_load(store) or {}).get(source, {}).get("marks", [])
    _change(store, source, marks=list(dict.fromkeys([*known, *new]))[-_MAX_MARKS:])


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
            move(store, source, off, keep_marks=True, left_out=True)
    except OSError as e:
        from localm.debuglog import logger
        logger.debug("memory: could not keep that learning is off: %s", e)
