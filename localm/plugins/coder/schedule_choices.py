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
    something else. The settings' backup copy does not count: it can hold an answer that
    was changed since."""
    from localm import config
    from localm.debuglog import logger
    from localm.storekit import READ_CURRENT, read_json_state
    try:
        file = Path(config.CONFIG_FILE)
        backup = file.with_name(file.name + ".bak")
        if file.is_file() and read_json_state(file, {})[1] != READ_CURRENT or (
                backup.is_file() and not file.is_file()):
            raise ValueError("config.json is damaged or missing")
        value = config.load_config().get(SETTING, CHOICES[0])
    except Exception as e:                                  # noqa: BLE001
        logger.warning("coder: %s could not be read (%s); every scheduled job waits", SETTING, e)
        return None
    if value in CHOICES:
        return value
    logger.warning("coder: %s is %r, not one of %s; every scheduled job waits",
                   SETTING, value, ", ".join(CHOICES))
    return None


def answers_file() -> Path:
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
    store = answers_file()
    value, state = read_json_state(store, {})
    if state == READ_ABSENT or not store.is_file():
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


def answer(folder, own: bool = True) -> dict:
    """The answer that counts for *folder*, with *own* False the one without its own: ``choice``, None when it cannot be read; ``of``:
    ``folder``, ``all`` or the path of the folder above that makes it stricter; and
    ``chosen``: whether the user has answered yet. A looser answer than ``ask`` of a folder
    that was replaced since is none: ``replaced`` is there then, and jobs wait."""
    from localm.config import config_key_stored
    entries, everything = _entries(), general()
    if entries is None or everything is None:
        return {"choice": None, "of": "all", "chosen": True}
    key = project_key(folder)
    if own and key in entries:
        if entries[key]["choice"] != "ask" and entries[key].get("id") != _folder_id(key):
            return {"choice": "ask", "of": "folder", "chosen": False, "replaced": True}
        return {"choice": entries[key]["choice"], "of": "folder", "chosen": True}
    above = [entries[str(p)] for p in Path(key).parents if str(p) in entries]
    strictest = min([{"choice": everything}, *above], key=lambda e: CHOICES.index(e["choice"]))
    return {"choice": strictest["choice"], "of": str(strictest.get("folder", "all")),
            "chosen": bool(above) or config_key_stored(SETTING)}


def choose(folder, choice: Optional[str]) -> None:
    """Keep *choice* for *folder*; None drops its answer. Raises ValueError for a choice
    or a folder that is none, and OSError when the answers cannot be read or written."""
    from localm.storekit import atomic_write_private, store_lock
    if choice is not None and choice not in CHOICES:
        raise ValueError(f"must be one of {', '.join(CHOICES)}")
    store = answers_file()
    store.parent.mkdir(parents=True, exist_ok=True)
    with _LOCK, store_lock(store):
        entries = _entries()
        if entries is None:
            raise OSError(f"{_FILENAME} could not be read, so it was not changed")
        key = project_key(folder)
        if choice is None:
            # The folder can be a link to another one by now, whose answer stays.
            written = os.path.normcase(os.path.abspath(folder))
            entries.pop(written if written in entries else key, None)
        else:
            now = _folder_id(key)
            if now is None or not os.path.isdir(key):
                raise ValueError("the folder was not found")
            entries[key] = {"folder": str(Path(folder).resolve()), "choice": choice, "id": now}
        atomic_write_private(store, json.dumps(entries, indent=2, sort_keys=True), retrying=True)


def discard_unreadable() -> None:
    """Empty the file with the folders' answers when it cannot be read. One that can be
    read stays as it is."""
    from localm.storekit import atomic_write_private, store_lock
    with _LOCK, store_lock(answers_file()):
        if _entries() is None:
            atomic_write_private(answers_file(), "{}", retrying=True)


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
    counts = answer(folder)
    choice = counts["choice"]
    if choice is None:
        return Decision(False, "unreadable")
    if "replaced" in counts:
        return Decision(False, "replaced")
    if choice == "ask" or (choice == "risky" and risky):
        return Decision(False)
    if outside:
        return Decision(False, "outside")
    if _broad(project_key(folder)):
        return Decision(False, "broad")
    return Decision(True)
