# SPDX-License-Identifier: AGPL-3.0-or-later
"""Owner-only credential store for optional third-party tokens and API keys
(Hugging Face, CivitAI, Anthropic, OpenAI, and the web search services).

Values never live in config.json: PATCH /v1/config and `localm config` both
intercept these keys before they reach validate_update/update_config and route
them here instead, to a small file of their own, written with the same
owner-restricted primitive auth.key/auth.json/sessions.json already use.
"""

from __future__ import annotations

import json
import os
import threading
import unicodedata
from pathlib import Path
from typing import Optional

# Serializes the read-modify-write in set_credentials against other THREADS in
# this process; a cross-process lock (see set_credentials) covers other
# localm processes (the CLI alongside the running server) the same way
# auth.py's _KEYSTORE_LOCK does for the keystore.
_CRED_LOCK = threading.Lock()

# key -> the env var the service's own tooling already recognizes, so a value a
# user has set for other tools is picked up here for free.
_ENV_FALLBACK = {
    "hf_token": "HF_TOKEN",
    "civitai_api_key": "CIVITAI_API_KEY",
    "anthropic_api_key": "ANTHROPIC_API_KEY",
    "openai_api_key": "OPENAI_API_KEY",
    "tavily_api_key": "TAVILY_API_KEY",
    "exa_api_key": "EXA_API_KEY",
    "keenable_api_key": "KEENABLE_API_KEY",
    "brave_search_api_key": "BRAVE_API_KEY",
}

CREDENTIAL_KEYS = frozenset(_ENV_FALLBACK)

# The API keys of online model providers. Each is printable ASCII without
# spaces (see provider_key_problem).
PROVIDER_CREDENTIAL_KEYS = frozenset({"anthropic_api_key", "openai_api_key"})

# The API keys of web search services. A search uses the saved one only
# (stored_credential), never one found in the environment.
SEARCH_CREDENTIAL_KEYS = frozenset({
    "tavily_api_key", "exa_api_key", "keenable_api_key", "brave_search_api_key"})

# Keys sent in a request header: printable ASCII only, and removed from reports.
HEADER_CREDENTIAL_KEYS = PROVIDER_CREDENTIAL_KEYS | SEARCH_CREDENTIAL_KEYS

_MAX_CREDENTIAL_LEN = 4096

# LocaLM keys' own saved keys: {key record id: {credential name: value}}.
OWN_KEYS_ENTRY = "localm_keys"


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


def stored_credential(key: str) -> Optional[str]:
    """The saved value for *key*, or None; the environment is not read. A
    value that cannot be sent in a header (see ``provider_key_problem``)
    counts as unset."""
    value = _blank_to_none(_read_all().get(key))
    return value if value and not provider_key_problem(value) else None


def _own_entries(records: dict) -> dict:
    """The per-key entries of *records*, those that are objects."""
    entries = records.get(OWN_KEYS_ENTRY)
    if not isinstance(entries, dict):
        return {}
    return {key_id: saved for key_id, saved in entries.items() if isinstance(saved, dict)}


def own_credential(key_id: str, key: str) -> tuple:
    """``(value or None, read_ok)`` of *key* as LocaLM key *key_id* saved it."""
    records, read_ok = _read_all_checked()
    return _blank_to_none(_own_entries(records).get(key_id, {}).get(key)), read_ok


def own_credential_names() -> tuple:
    """``({key id: providers it saved a key for}, read_ok)``; never a value."""
    records, read_ok = _read_all_checked()
    return {key_id: sorted(name.split("_", 1)[0] for name in saved
                           if name in PROVIDER_CREDENTIAL_KEYS)
            for key_id, saved in _own_entries(records).items()}, read_ok


def drop_own_credentials(keep) -> int:
    """Delete entries not in ``keep()`` (None: none), under the store lock; the count."""
    if not credentials_path().exists():
        return 0
    from localm.storekit import store_lock
    path = credentials_path()
    with _CRED_LOCK, store_lock(path):
        records, read_ok = _read_all_checked()
        if not read_ok:
            raise _unreadable_store_error(path)
        entries = _own_entries(records)
        live = keep() if entries else None
        if live is None:
            return 0
        kept = {key_id: saved for key_id, saved in entries.items() if key_id in live}
        if len(kept) == len(entries):
            return 0
        records[OWN_KEYS_ENTRY] = kept
        _write_all(records)
        return len(entries) - len(kept)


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


def credential_variable(key: str) -> str:
    """The environment variable *key* can stand in, or ""."""
    return _ENV_FALLBACK.get(key, "")


def environment_credential(key: str) -> Optional[str]:
    """The value of *key*'s environment variable, or None. The saved value is
    not read."""
    name = credential_variable(key)
    return _blank_to_none(os.environ.get(name)) if name else None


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


# Shortest value removed from text: a shorter one would mangle ordinary words.
_MIN_SECRET_LEN = 8
_held_secrets: set = set()
_held_secrets_lock = threading.Lock()
# Set once the warning about an unreadable store file has been logged.
_unreadable_warned = False


def remember_secret(value) -> None:
    """Have ``known_secrets`` return *value* for as long as this process runs.
    Ignores None and a value under 8 characters. Thread-safe."""
    text = str(value or "").strip()
    if len(text) >= _MIN_SECRET_LEN:
        with _held_secrets_lock:
            _held_secrets.add(text)


# The last read of the store file: (its stamp, the provider keys saved in it).
_saved_keys_cache: tuple = (None, ())


def _saved_provider_keys() -> tuple:
    """``(read_ok, keys)``: the provider keys saved in the store file, and
    whether it could be read. The file is read again only when its size or
    modification time changed, or the last read failed."""
    global _saved_keys_cache
    path = credentials_path()
    try:
        info = os.stat(path)
        stamp = (str(path), info.st_mtime_ns, info.st_size, info.st_ino)
    except OSError:
        stamp = (str(path), None)
    cached_stamp, keys = _saved_keys_cache
    if cached_stamp == stamp:
        return True, keys
    records, read_ok = _read_all_checked()
    held = [records, *_own_entries(records).values()]
    found = (_blank_to_none(one.get(k)) for one in held for k in HEADER_CREDENTIAL_KEYS)
    keys = tuple(value for value in found if value)
    if read_ok:
        _saved_keys_cache = (stamp, keys)
    return read_ok, keys


def known_secrets() -> list:
    """Every provider API key this process can name, to remove from text that
    leaves it: the remembered ones, and the saved and environment keys named in
    HEADER_CREDENTIAL_KEYS. Longest first. A saved key in an unreadable store file is not
    included."""
    global _unreadable_warned
    with _held_secrets_lock:
        found = set(_held_secrets)
    read_ok, saved = _saved_provider_keys()
    if not read_ok and not _unreadable_warned:
        _unreadable_warned = True
        from localm.debuglog import logger
        logger.warning("%s cannot be read, so the keys saved in it are not removed "
                       "from reports", credentials_path().name)
    from_env = (os.environ.get(_ENV_FALLBACK[k]) for k in HEADER_CREDENTIAL_KEYS)
    for value in (*saved, *from_env):
        text = str(value or "").strip()
        if len(text) >= _MIN_SECRET_LEN:
            found.add(text)
    return sorted(found, key=len, reverse=True)


def env_name(key: str) -> str:
    """The environment variable read for credential *key* when none is saved.
    Raises KeyError for a key that is not in CREDENTIAL_KEYS."""
    return _ENV_FALLBACK[key]


def provider_key_problem(value: str) -> Optional[str]:
    """Why *value* cannot be a provider API key, or None when it can: it must be
    printable ASCII (0x21 to 0x7E), so no space, line break or other character.
    The text never contains *value*. See
    test_an_environment_key_with_a_newline_is_refused_without_being_printed."""
    if all("!" <= c <= "~" for c in value):
        return None
    return "an API key holds printable ASCII characters only, without spaces"


def header_key(value: str, *, alone: bool = False) -> str:
    """*value*, a key for a localm or other server given by address, as it is sent
    in a request header: line breaks at either end taken off and, with *alone*
    (the header holds nothing but the key), blanks in front. Raises ValueError,
    whose text never contains *value*, when it holds a control character other
    than a tab, or a character outside Latin-1."""
    key = value.strip("\r\n")
    if alone:
        key = key.lstrip(" \t")
    if any(c > "\xff" or (c != "\t" and unicodedata.category(c) == "Cc") for c in key):
        raise ValueError("The server's API key cannot be used: it holds a line break "
                         "or another character that cannot be sent.")
    return key


def validate_credential_updates(updates: dict) -> dict:
    """Check *updates* (a subset of CREDENTIAL_KEYS -> str | None) without
    writing anything. Returns ``{key: value}`` with each value stripped, where
    ``""`` means clear that key. Raises ValueError on an unknown key, a
    non-string value, a value longer than the length cap, or a provider API key
    ``provider_key_problem`` refuses. No message contains a value."""
    checked: dict = {}
    for key, value in updates.items():
        if key not in CREDENTIAL_KEYS:
            raise ValueError(f"unknown credential key: {key!r}")
        if value is not None and not isinstance(value, str):
            raise ValueError(f"{key}: expected a string, got {type(value).__name__}")
        s = (value or "").strip()
        if len(s) > _MAX_CREDENTIAL_LEN:
            raise ValueError(
                f"{key}: too long ({len(s)} characters, max {_MAX_CREDENTIAL_LEN})")
        if key in HEADER_CREDENTIAL_KEYS:
            problem = provider_key_problem(s)
            if problem:
                raise ValueError(f"{key}: {problem}")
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


def set_credentials(updates: dict, key_id: Optional[str] = None) -> list[str]:
    """Apply *updates* (a subset of CREDENTIAL_KEYS -> str | None) as one
    read-modify-write. A blank or None value clears that key. Raises
    ValueError (see validate_credential_updates) before anything is written,
    and ``storekit.ConfigUnreadable``, writing nothing, if the store file exists
    but could not be read or does not hold a JSON object.

    With *key_id* the values are saved for that LocaLM key alone, and only the
    two provider names are accepted.

    Returns warnings for the caller to show: one when the file written could
    not be limited to the current user, else an empty list."""
    if key_id is not None:
        others = sorted(set(updates) - PROVIDER_CREDENTIAL_KEYS)
        if others:
            raise ValueError(f"unknown credential key: {others[0]!r}")
    checked = validate_credential_updates(updates)
    from localm.config import ensure_dirs
    from localm.storekit import is_owner_only, store_lock
    ensure_dirs()
    path = credentials_path()
    with _CRED_LOCK, store_lock(path):
        records, read_ok = _read_all_checked()
        if not read_ok:
            raise _unreadable_store_error(path)
        entries = _own_entries(records)
        target = records if key_id is None else dict(entries.get(key_id, {}))
        for key, s in checked.items():
            if s:
                target[key] = s
            else:
                target.pop(key, None)
        if key_id is not None:
            entries.pop(key_id, None)
            if target:
                entries[key_id] = target
            records[OWN_KEYS_ENTRY] = entries
        _write_all(records)
        if is_owner_only(path) is False:
            return [f"{path.name} could not be limited to your account, so other "
                    "users of this computer may be able to read it."]
    return []
