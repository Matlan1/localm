# SPDX-License-Identifier: AGPL-3.0-or-later
"""Whether a job the coder sets up waits for the user or is turned on at once.

The answer is one of :data:`CHOICES`:

- ``ask``: every job waits until the user turns it on.
- ``risky``: only a job that may run programs or can cost money waits.
- ``start``: no job waits.

It is given for everything (the ``coder_schedules`` setting) or for one folder
(``<data dir>/coder-schedule-choices.json``). A folder's own answer wins. A folder
without one takes the strictest of the setting and the answers of the folders above it.

:func:`decide` is the only place that decides, and some jobs wait whatever was chosen.
"""

from __future__ import annotations

import json
import os
import threading
from pathlib import Path
from typing import NamedTuple, Optional

from .job_choices import project_key

# From the strictest to the loosest.
CHOICES = ("ask", "risky", "start")
SETTING = "coder_schedules"
_FILENAME = "coder-schedule-choices.json"
_LOCK = threading.Lock()


class Decision(NamedTuple):
    """*starts*: the job is turned on at once. *why*: what made it wait although the
    user chose otherwise (``outside``, ``broad``, ``replaced``, ``unreadable``), or None."""

    starts: bool
    why: Optional[str] = None


def general() -> Optional[str]:
    """The answer for everything, or None when the setting cannot be read or holds
    something else."""
    from localm.config import load_config
    from localm.debuglog import logger
    try:
        value = load_config().get(SETTING, CHOICES[0])
    except Exception as e:                                  # noqa: BLE001
        logger.warning("coder: %s could not be read (%s); every scheduled job waits", SETTING, e)
        return None
    if value in CHOICES:
        return value
    logger.warning("coder: %s is %r, not one of %s; every scheduled job waits",
                   SETTING, value, ", ".join(CHOICES))
    return None


def _store() -> Path:
    from localm.config import home_dir
    return home_dir() / _FILENAME


def _folder_id(folder) -> Optional[list]:
    """What a folder keeps when its content changes and another one at its place does
    not have, or None when there is no folder."""
    from localm.models_folder import _born
    try:
        found = os.stat(folder)
        return [found.st_ino, _born(Path(folder), found)]
    except OSError:
        return None


def _entries() -> Optional[dict]:
    """The answers of the folders by :func:`project_key`, or None when they cannot be
    read. A backup copy does not count: it can hold an answer that was changed since."""
    from localm.storekit import READ_ABSENT, READ_CURRENT, read_json_state
    value, state = read_json_state(_store(), {})
    if state == READ_ABSENT:
        return {}
    if state != READ_CURRENT or not isinstance(value, dict) or not all(
            isinstance(e, dict) and e.get("choice") in CHOICES for e in value.values()):
        return None
    return value


def folders() -> Optional[list]:
    """The folders with their own answer: ``{"folder", "choice", "state"}`` with *state*
    ``ok``, ``missing`` or ``replaced``. None when they cannot be read."""
    entries = _entries()
    if entries is None:
        return None
    said = []
    for key, entry in sorted(entries.items()):
        now = _folder_id(key)
        said.append({"folder": str(entry.get("folder") or key), "choice": entry["choice"],
                     "state": "missing" if now is None else "ok" if now == entry.get("id") else "replaced"})
    return said


def chosen(folder) -> bool:
    """Whether the user has answered yet, for *folder* or for everything."""
    from localm.config import config_key_stored
    return config_key_stored(SETTING) or project_key(folder) in (_entries() or {})


def choose(folder, choice: Optional[str]) -> None:
    """Keep *choice* for *folder*; None drops its answer. Raises ValueError for a choice
    or a folder that is none, and OSError when the answers cannot be read or written."""
    from localm.storekit import atomic_write_private, store_lock
    if choice is not None and choice not in CHOICES:
        raise ValueError(f"must be one of {', '.join(CHOICES)}")
    store = _store()
    store.parent.mkdir(parents=True, exist_ok=True)
    with _LOCK, store_lock(store):
        entries = _entries()
        if entries is None:
            raise OSError(f"{_FILENAME} could not be read, so it was not changed")
        key = project_key(folder)
        if choice is None:
            entries.pop(key, None)
        else:
            now = _folder_id(key)
            if now is None or not os.path.isdir(key):
                raise ValueError("the folder was not found")
            entries[key] = {"folder": str(Path(folder).resolve()), "choice": choice, "id": now}
        atomic_write_private(store, json.dumps(entries, indent=2, sort_keys=True), retrying=True)


def _broad(key: str) -> bool:
    """Whether the folder *key* is a whole drive, holds the user's home folder or
    LocaLM's data, or is inside that data."""
    from localm.config import home_dir
    folder, data = Path(key), Path(project_key(home_dir()))
    holds = [Path(project_key(Path.home())), data]
    return (os.path.ismount(key) or folder == Path(folder.anchor) or data in folder.parents
            or any(folder == kept or folder in kept.parents for kept in holds))


def decide(folder, risky: bool, outside: bool) -> Decision:
    """Whether a job for *folder* is turned on at once. *risky*: it may run programs or
    can cost money. *outside*: outside content was read in the conversation."""
    entries, choice = _entries(), general()
    if entries is None or choice is None:
        return Decision(False, "unreadable")
    key = project_key(folder)
    own = entries.get(key)
    if own is not None:
        choice = own["choice"]
    else:
        above = [entries[str(p)]["choice"] for p in Path(key).parents if str(p) in entries]
        choice = min([choice, *above], key=CHOICES.index)
    if choice == "ask" or (choice == "risky" and risky):
        return Decision(False)
    if own is not None and own.get("id") != _folder_id(key):
        return Decision(False, "replaced")
    if outside:
        return Decision(False, "outside")
    if _broad(key):
        return Decision(False, "broad")
    return Decision(True)
