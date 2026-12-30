# SPDX-License-Identifier: AGPL-3.0-or-later
"""Up to where a memory has read what was said, so that a pass learns from new words only.

One small file beside a memory holds, for every source it learns from ("logs"), a time in
milliseconds since 1970, how often a pass failed there, marks of the turns behind it that
were read out of order, and up to when a pass was asked for: such a pass also reads what was
said while the memory did not learn by itself. It holds no text.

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

from localm.storekit import atomic_write, retry_refused

#: After this many failed passes at one place the text there is given up.
MAX_TRIES = 3
_MAX_MARKS = 400
_MAX_NOTED = 3000
_NOTED_LOCK = threading.Lock()
#: The entry beside the messages, ``{"summed": [names], "silent": [names]}``. None of them can have its name.
_MORE = " more"
#: Where a message of the page is learned from: the saved chat, not read yet or read; not
#: there, because a log holds it or it was passed over; there, but only by an asked pass (said
#: while the memory did not learn by itself); nowhere, for the same reason.
UNREAD, READ, LOGGED, OFF, SILENT = range(5)


def _now() -> float:
    return time.time() * 1000


def _file(store: Path) -> Path:
    return store.with_name(store.stem + ".read.json")


def _is_time(value) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def _load(store: Path) -> Optional[dict]:
    """``{source: {"at", "tries", "marks", "from", "asked"}}``: empty when absent or damaged, None
    when the file is there and cannot be opened now."""
    try:
        data = json.loads(_file(store).read_text(encoding="utf-8"))
    except (FileNotFoundError, ValueError, RecursionError):
        return {}
    except OSError:
        return None
    out: dict = {}
    for source, entry in data.items() if isinstance(data, dict) else ():
        if isinstance(entry, dict) and _is_time(entry.get("at")):
            tries, marks = entry.get("tries"), entry.get("marks")
            out[source] = {"at": entry["at"], "tries": tries if type(tries) is int else 0,
                           "marks": [m for m in marks if isinstance(m, str)] if isinstance(marks, list) else []}
            out[source].update({k: entry[k] for k in ("from", "asked") if _is_time(entry.get(k))})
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


def was_read(store: Path, source: str) -> Callable[..., bool]:
    """Tells of the time of a turn whether a pass has read it; *learn* is False for one from
    a time when the memory did not learn by itself, which only an asked pass reads."""
    known = (_load(store) or {}).get(source, {})
    start, at, asked = known.get("from", -math.inf), known.get("at", -math.inf), known.get("asked", -math.inf)
    return lambda t, learn=True: start < t <= (at if learn else asked)


def move(store: Path, source: str, at: float, *, keep_marks: bool = False, asked: bool = False) -> None:
    """Everything of *source* up to *at* is read, with *asked* also what only an asked pass
    reads; a later place stays. The marks go unless *keep_marks* says that there is more to
    read."""
    if not _is_time(at):
        return
    known = (_load(store) or {}).get(source, {})
    at = max(at, known.get("at", at))
    _change(store, source, at=at, tries=0, marks=known.get("marks", []) if keep_marks else [],
            **({"asked": at} if asked else {}))


def move_all(store: Path) -> None:
    """Everything up to now is read, in every source the memory has read before, and is
    left out of the summaries of conversations, too (:func:`cleared`)."""
    for source in _load(store) or {}:
        move(store, source, _now())
    pass_over(store, UNREAD, READ, OFF)
    _change(store, "cleared", at=_now())


def cleared(store: Path) -> float:
    """When the memory in the file *store* was erased (ms), 0 when it never was."""
    at = (_load(store) or {}).get("cleared", {}).get("at")
    return float(at) if isinstance(at, (int, float)) else 0.0


def pass_over(store: Path, *states: int) -> None:
    """The messages of the page that are noted with one of *states* are learned from no more."""
    with _NOTED_LOCK:
        try:
            known = noted(store)
            if any(state in states for _at, state, _summed in known.values()):
                _save_noted(store, {n: (at, state if state not in states else SILENT if state == OFF else LOGGED, done)
                                    for n, (at, state, done) in known.items()})
        except OSError as e:
            from localm.debuglog import logger
            logger.warning("memory: what to read from the saved chats could not be cleared: %s", e)


def _noted_file(store: Path) -> Path:
    return store.with_name(store.stem + ".chats.json")


def noted(store: Path) -> dict[str, tuple[float, int, bool]]:
    """``{name: (when it was said, UNREAD, READ, LOGGED, OFF or SILENT, whether a summary
    holds it)}`` for the memory file *store*, the oldest first. OSError: it is there and cannot be opened."""
    path = _noted_file(store)
    try:
        data = json.loads(retry_refused(lambda: path.read_text(encoding="utf-8"), path=path))
    except FileNotFoundError:
        return {}
    except (ValueError, RecursionError):
        from localm.debuglog import logger
        logger.warning("memory: %s is damaged; messages it named are not learned from", path.name)
        return {}
    data = data if isinstance(data, dict) else {}
    lists = ({k: v if isinstance(v, list) else [] for k, v in more.items()}
             if isinstance(more := data.get(_MORE), dict) else {})
    summed, silent = (frozenset(map(str, lists.get(k, ()))) for k in ("summed", "silent"))
    # Without the entry, all that is not newer than the last summary counts as summarised.
    until = -math.inf if lists else _last_summary(store)
    return {name: (entry[0], SILENT if name in silent else entry[1], name in summed or entry[0] <= until)
            for name, entry in data.items()
            if isinstance(entry, list) and len(entry) == 2 and _is_time(entry[0]) and entry[1] in range(4)}


def _last_summary(store: Path) -> float:
    path = store.with_name(store.stem + ".chats.episodic-watermark.json")
    try:
        return float(json.loads(retry_refused(lambda: path.read_text(encoding="utf-8"), path=path))["last_mtime"]) * 1000
    except (FileNotFoundError, ValueError, TypeError, KeyError, RecursionError):
        return -math.inf


def _save_noted(store: Path, known: dict) -> None:
    data: dict = {name: (at, LOGGED if state == SILENT else state) for name, (at, state, _summed) in known.items()}
    data[_MORE] = {"summed": [n for n, e in known.items() if e[2]],
                   "silent": [n for n, e in known.items() if e[1] == SILENT]}
    _save(store, data, _noted_file(store))


def summed(store: Path, names: Iterable[str]) -> None:
    """A summary holds the messages *names* now, or they are worth none."""
    with _NOTED_LOCK:
        try:
            known = noted(store)
            _save_noted(store, {**known, **{n: (*known[n][:2], True) for n in names if n in known}})
        except OSError as e:
            from localm.debuglog import logger
            logger.warning("memory: could not note what is summarised, so it is summarised again: %s", e)


def note(store: Path, names: Iterable[str], state: Optional[int], *, anew: bool = False) -> list[str]:
    """The messages *names* were said now, one after the other, and are learned from as
    *state* says; None: their chat was deleted. A name that is noted already keeps its time
    and, unless *anew*, its state. Returns the names that got the state."""
    from localm.debuglog import logger
    with _NOTED_LOCK:
        try:
            known, now = noted(store), _now()
            given = [n for n in names if anew or n not in known]
            for i, name in enumerate(given):
                at, _before, in_summary = known.get(name, (now + i, state, False))
                if state is None:
                    known.pop(name, None)
                else:
                    known[name] = (at, state, in_summary)
            for name in list(known)[:-_MAX_NOTED]:
                if known.pop(name)[1] == UNREAD:
                    logger.warning("memory: a message in the saved chats is too long ago and is not learned from")
            if given:
                _save_noted(store, known)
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
