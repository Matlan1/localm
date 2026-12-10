# SPDX-License-Identifier: AGPL-3.0-or-later
"""Owner-only credential store for optional third-party model-source tokens
(Hugging Face, CivitAI). See dev-notes/ADR-0015-civitai-model-source.md,
Decision 4.

Values never live in config.json: PATCH /v1/config and `localm config` both
intercept these keys before they reach validate_update/update_config and route
them here instead, to a small file of their own, written with the same
owner-restricted primitive auth.key/auth.json/sessions.json already use.
"""

from __future__ import annotations

import json
import os
import threading
from pathlib import Path
from typing import Optional

# Serializes the read-modify-write in set_credentials against other THREADS in
# this process; a cross-process lock (see set_credentials) covers other
# localm processes (the CLI alongside the running server) the same way
# auth.py's _KEYSTORE_LOCK does for the keystore.
_CRED_LOCK = threading.Lock()

# key -> the env var huggingface_hub / CivitAI tooling already recognizes, so a
# value a user has set for other tools is picked up here for free.
_ENV_FALLBACK = {
    "hf_token": "HF_TOKEN",
    "civitai_api_key": "CIVITAI_API_KEY",
}

CREDENTIAL_KEYS = frozenset(_ENV_FALLBACK)

_MAX_CREDENTIAL_LEN = 4096


def credentials_path() -> Path:
    from localm.config import home_dir
    return home_dir() / "model_source_credentials.json"


def _read_all_checked() -> tuple:
    """``(records, read_ok)``. ``read_ok`` is False when the file is PRESENT
    and either could not be read even after ``storekit.read_json_checked``'s
    own retry, or parses to something other than a JSON object - mirrors
    ``auth._load_keystore_checked`` for this store. A read-modify-write
    (``set_credentials``) must refuse on ``read_ok`` False rather than persist
    ``{}`` over an existing file. A plain read treats both as no records."""
    from localm.storekit import read_json_checked
    data, read_ok = read_json_checked(credentials_path(), {})
    if not isinstance(data, dict):
        return {}, False
    return data, read_ok


def _read_all() -> dict:
    return _read_all_checked()[0]


def _write_all(records: dict) -> bool:
    from localm.storekit import atomic_write_private
    path = credentials_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    # retrying=True: set_credentials serializes every writer of this file
    # cross-process before calling here. See
    # test_credentials_two_process_set_no_lost_writes.
    return atomic_write_private(path, json.dumps(records, indent=2), retrying=True)


def _blank_to_none(value) -> Optional[str]:
    """*value* stripped, or None for anything that is not a non-blank string."""
    if isinstance(value, str):
        s = value.strip()
        if s:
            return s
    return None


def get_credential(key: str) -> Optional[str]:
    """The stored value for *key*, else its env var fallback, else None. A
    blank or whitespace-only value counts as unset in both cases."""
    stored = _blank_to_none(_read_all().get(key))
    if stored is not None:
        return stored
    env_name = _ENV_FALLBACK.get(key)
    if env_name:
        env_val = _blank_to_none(os.environ.get(env_name))
        if env_val is not None:
            return env_val
    return None


def get_credential_source(key: str) -> Optional[str]:
    """Return 'unreadable' if the credentials file exists but could not be
    read (so whether *key* is stored there is unknown), 'stored' if *key* is
    persisted in the credentials file, 'env' if sourced from an environment
    variable fallback, else None."""
    records, read_ok = _read_all_checked()
    if not read_ok:
        return "unreadable"
    if _blank_to_none(records.get(key)) is not None:
        return "stored"
    env_name = _ENV_FALLBACK.get(key)
    if env_name and _blank_to_none(os.environ.get(env_name)) is not None:
        return "env"
    return None


def is_credential_set(key: str) -> bool:
    """True when *key* has a non-empty value, either stored or from environment."""
    return get_credential(key) is not None


def get_hf_token() -> Optional[str]:
    """The Hugging Face token (the saved one, else ``HF_TOKEN``), or None.

    Side effect: installs localm's wording for the Hub server's warnings
    (:func:`localm.hf_output.use_localm_hub_notices`). Every Hugging Face request
    localm makes calls this first."""
    from localm.hf_output import use_localm_hub_notices
    use_localm_hub_notices()
    return get_credential("hf_token")


def get_civitai_api_key() -> Optional[str]:
    return get_credential("civitai_api_key")


def validate_credential_updates(updates: dict) -> dict:
    """Check *updates* (a subset of CREDENTIAL_KEYS -> str | None) without
    writing anything. Returns ``{key: value}`` with each value stripped, where
    ``""`` means clear that key. Raises ValueError on an unknown key, a
    non-string value, or a value longer than the length cap."""
    checked: dict = {}
    for key, value in updates.items():
        if key not in CREDENTIAL_KEYS:
            raise ValueError(f"unknown credential key: {key!r}")
        if value is not None and not isinstance(value, str):
            raise ValueError(f"{key}: expected a string, got {value!r}")
        s = (value or "").strip()
        if len(s) > _MAX_CREDENTIAL_LEN:
            raise ValueError(
                f"{key}: too long ({len(s)} characters, max {_MAX_CREDENTIAL_LEN})")
        checked[key] = s
    return checked


def _unreadable_store_error(path: Path):
    from localm.storekit import ConfigUnreadable
    return ConfigUnreadable(
        f"{path.name} exists but could not be read as a JSON object, so "
        f"saving would replace every stored credential with just this change; "
        f"refused. Fix or remove {path.name} (deleting it clears "
        f"stored credentials).")


def check_credentials_readable() -> None:
    """Raise ``storekit.ConfigUnreadable`` if the credentials file exists but
    could not be read or does not hold a JSON object; return None when it is
    readable or absent. Writes
    nothing and takes no lock."""
    if not _read_all_checked()[1]:
        raise _unreadable_store_error(credentials_path())


def set_credentials(updates: dict) -> None:
    """Apply *updates* (a subset of CREDENTIAL_KEYS -> str | None) as one
    read-modify-write. A blank or None value clears that key. Raises
    ValueError (see validate_credential_updates) before anything is written,
    and ``storekit.ConfigUnreadable``, writing nothing, if the store file exists
    but could not be read or does not hold a JSON object."""
    checked = validate_credential_updates(updates)
    from localm.config import ensure_dirs
    from localm.storekit import store_lock
    ensure_dirs()
    path = credentials_path()
    with _CRED_LOCK, store_lock(path):
        records, read_ok = _read_all_checked()
        if not read_ok:
            raise _unreadable_store_error(path)
        for key, s in checked.items():
            if s:
                records[key] = s
            else:
                records.pop(key, None)
        _write_all(records)
