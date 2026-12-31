# SPDX-License-Identifier: AGPL-3.0-or-later
"""Which tests run after a change, while the coder works and at the end of a task.

A choice is ``changed`` (the tests of the changed files), ``all`` or, at the end only,
``none``. ``changed`` means all tests in a project with up to :data:`FEW_TEST_FILES` test files.

It is set for all projects (the settings in :data:`SETTINGS`) and for one project
(``<data dir>/coder-test-choices.json``). The project's own choice wins. Nothing is read
from the project folder.
"""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import NamedTuple, Optional

from .job_choices import project_key

WORKING, AT_END = "working", "end"
CHANGED, ALL, NONE = "changed", "all", "none"
SETTINGS = {WORKING: "coder_tests_while_working", AT_END: "coder_tests_at_end"}
CHOICES = {WORKING: (CHANGED, ALL), AT_END: (CHANGED, ALL, NONE)}
# "changed" runs all tests of a project with no more test files than this.
FEW_TEST_FILES = 30

_FILENAME = "coder-test-choices.json"
_LOCK = threading.Lock()


class Choice(NamedTuple):
    """The *value* that holds and whether it is the project's *own* choice, else that of the settings."""

    value: str
    own: bool


def _store() -> Path:
    from localm.config import home_dir
    return home_dir() / _FILENAME


def _setting(when: str) -> str:
    """The choice for all projects. One that cannot be read or is not known counts as ``changed`` and is logged."""
    from localm.config import load_config
    from localm.debuglog import logger
    try:
        value = load_config().get(SETTINGS[when], CHANGED)
    except Exception as e:                                  # noqa: BLE001
        logger.warning("coder: %s could not be read (%s); the tests of the changed files run", SETTINGS[when], e)
        return CHANGED
    if value in CHOICES[when]:
        return value
    logger.warning("coder: %s is %r, not one of %s; the tests of the changed files run",
                   SETTINGS[when], value, ", ".join(CHOICES[when]))
    return CHANGED


def own(cwd, when: str) -> Optional[str]:
    """The choice kept for the project in *cwd*, None without one. One that cannot be read is none and is logged."""
    from localm.debuglog import logger
    from localm.storekit import READ_UNREADABLE, read_json_state
    kept, state = read_json_state(_store(), {})
    if state == READ_UNREADABLE:
        logger.warning("coder: %s could not be read; the choice in the settings holds", _FILENAME)
        return None
    entry = kept.get(project_key(cwd)) if isinstance(kept, dict) else None
    value = entry.get(when) if isinstance(entry, dict) else None
    return value if value in CHOICES[when] else None


def choice(cwd, when: str) -> Choice:
    """What holds for the project in *cwd*, *when* being :data:`WORKING` or :data:`AT_END`."""
    value = own(cwd, when)
    return Choice(_setting(when), False) if value is None else Choice(value, True)


def choose(cwd, when: str, value: Optional[str]) -> None:
    """Keep *value* for the project in *cwd*; None drops its choice. Raises ValueError for a value that is no choice there,
    and OSError when the kept choices cannot be read or written; they stay as they are then."""
    from localm.storekit import READ_ABSENT, READ_CURRENT, atomic_write_private, read_json_state, store_lock
    if when not in CHOICES:
        raise ValueError(f"must be one of {', '.join(CHOICES)}")
    if value is not None and value not in CHOICES[when]:
        raise ValueError(f"must be one of {', '.join(CHOICES[when])}")
    store = _store()
    store.parent.mkdir(parents=True, exist_ok=True)
    with _LOCK, store_lock(store):
        kept, state = read_json_state(store, {})
        if state not in (READ_CURRENT, READ_ABSENT) or not isinstance(kept, dict):
            raise OSError(f"{_FILENAME} could not be read, so it was not changed")
        entry = kept.get(project_key(cwd))
        entry = {k: v for k, v in entry.items() if k != when} if isinstance(entry, dict) else {}
        if value is not None:
            entry[when] = value
        kept = {k: v for k, v in kept.items() if k != project_key(cwd)} | ({project_key(cwd): entry} if entry else {})
        atomic_write_private(store, json.dumps(kept, indent=2, sort_keys=True), retrying=True)
