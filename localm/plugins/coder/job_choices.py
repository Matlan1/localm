# SPDX-License-Identifier: AGPL-3.0-or-later
"""What happens to a coder background job when the run that started it ends.

The choice is one of :data:`CHOICES`:

- ``ask``: a job that listens on a port is asked about once someone can answer;
  a job nobody is asked about, or that opens no port, stops with the run.
- ``keep``: the job keeps running until the localm server stops.
- ``stop``: the job stops with the run, without a question.

It is set at three levels and the closest one wins: the session (the run's own
answer "for this session"), the project (``<data dir>/coder-job-choices.json``,
written only when the user answers "always for this project"), and the
``coder_background_servers`` setting.

The caps on running jobs are the ``coder_background_jobs_per_run`` and
``coder_background_jobs_per_server`` settings (:func:`caps`).
"""

from __future__ import annotations

import os
import threading
from pathlib import Path
from typing import Optional

CHOICES = ("ask", "keep", "stop")
SETTING = "coder_background_servers"
PER_RUN_SETTING = "coder_background_jobs_per_run"
PER_SERVER_SETTING = "coder_background_jobs_per_server"
DEFAULT_CHOICE = "ask"

_FILENAME = "coder-job-choices.json"
_LOCK = threading.Lock()
_warned: set = set()


def normalise(value) -> Optional[str]:
    """*value* as one of :data:`CHOICES`, or None when it is not one."""
    text = str(value).strip().lower() if value is not None else ""
    return text if text in CHOICES else None


def _warn_once(key: str, message: str, *args) -> None:
    if key in _warned:
        return
    _warned.add(key)
    from localm.debuglog import logger
    logger.warning(message, *args)


def global_choice() -> str:
    """The ``coder_background_servers`` setting. A value that is not one of
    :data:`CHOICES`, or a config that cannot be read, answers ``ask`` and is
    logged once."""
    try:
        from localm.config import load_config
        raw = load_config().get(SETTING, DEFAULT_CHOICE)
    except Exception as e:                                  # noqa: BLE001
        _warn_once(f"read:{e}", "coder: %s could not be read (%s); background "
                   "jobs that open a port are asked about", SETTING, e)
        return DEFAULT_CHOICE
    value = normalise(raw)
    if value is None:
        _warn_once(f"value:{raw!r}", "coder: %s is %r, which is not one of %s; "
                   "background jobs that open a port are asked about",
                   SETTING, raw, ", ".join(CHOICES))
        return DEFAULT_CHOICE
    return value


def _store() -> Path:
    from localm.config import home_dir
    return home_dir() / _FILENAME


def project_key(cwd) -> str:
    """The store key of the project in *cwd*: its resolved folder, case-folded
    where the file system ignores case."""
    return os.path.normcase(str(Path(cwd).resolve()))


def project_choice(cwd) -> Optional[str]:
    """The choice remembered for the project in *cwd*, or None. A store that
    cannot be read answers None and is logged once."""
    from localm.storekit import READ_UNREADABLE, read_json_state
    value, state = read_json_state(_store(), {})
    if state == READ_UNREADABLE:
        _warn_once("store", "coder: %s could not be read; the per-project "
                   "choices for background jobs are not used", _FILENAME)
        return None
    if not isinstance(value, dict):
        return None
    return normalise(value.get(project_key(cwd)))


def set_project_choice(cwd, value: Optional[str]) -> None:
    """Remember *value* for the project in *cwd*; None forgets it. Raises
    ValueError for a value that is not a choice and OSError when the store
    cannot be written; a store that exists but cannot be read is left
    unchanged (OSError)."""
    if value is not None and normalise(value) is None:
        raise ValueError(f"must be one of {', '.join(CHOICES)}")
    import json

    from localm.storekit import (
        READ_CURRENT, READ_ABSENT, atomic_write_private, read_json_state, store_lock,
    )
    store = _store()
    store.parent.mkdir(parents=True, exist_ok=True)
    with _LOCK, store_lock(store):
        entries, state = read_json_state(store, {})
        if state not in (READ_CURRENT, READ_ABSENT) or not isinstance(entries, dict):
            raise OSError(f"{_FILENAME} could not be read, so it was not changed")
        key = project_key(cwd)
        if value is None:
            if entries.pop(key, None) is None:
                return
        else:
            entries[key] = normalise(value)
        atomic_write_private(store, json.dumps(entries, indent=2, sort_keys=True),
                             retrying=True)


def choice_for(cwd, session: Optional[str] = None) -> tuple[str, str]:
    """``(choice, level)`` for a job of a run in *cwd*: the *session* answer
    when it is a choice, else the project's, else the setting's. *level* is
    ``session``, ``project`` or ``setting``."""
    value = normalise(session)
    if value is not None:
        return value, "session"
    value = project_choice(cwd)
    if value is not None:
        return value, "project"
    return global_choice(), "setting"


def _int_setting(key: str, default: int) -> int:
    try:
        from localm.config import load_config
        raw = load_config().get(key, default)
    except Exception as e:                                  # noqa: BLE001
        _warn_once(f"read:{key}:{e}", "coder: %s could not be read (%s); using %d",
                   key, e, default)
        return default
    if isinstance(raw, bool) or not isinstance(raw, (int, float)) or int(raw) < 1:
        _warn_once(f"value:{key}:{raw!r}", "coder: %s is %r, which is not a whole "
                   "number of at least 1; using %d", key, raw, default)
        return default
    return int(raw)


def caps() -> tuple[int, int]:
    """``(per run, per server)``: how many background shell jobs one run and
    the whole server may have running at once."""
    from .background import CODER_BACKGROUND_JOBS_PER_RUN, CODER_BACKGROUND_JOBS_PER_SERVER
    return (_int_setting(PER_RUN_SETTING, CODER_BACKGROUND_JOBS_PER_RUN),
            _int_setting(PER_SERVER_SETTING, CODER_BACKGROUND_JOBS_PER_SERVER))
