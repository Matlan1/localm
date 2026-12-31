# SPDX-License-Identifier: AGPL-3.0-or-later
"""
Single shared API-key authentication for localm's HTTP surface.

localm has no accounts or login - "auth" is one shared secret (the API key) that
a client presents as ``Authorization: Bearer <key>`` to reach protected
endpoints. This module is the single source of truth for that key.

Key resolution precedence (first hit wins):

    1. LOCALM_API_KEY environment variable (non-empty)  - transient override,
       e.g. injected by the launcher for one run
    2. <data dir>/auth.key file                         - persistent; written by
       the launcher's Auth card or ``localm key`` and read by every entry point
    3. none                                             - open mode (no key)

When no key resolves the server runs open (local/dev) UNLESS auth is *required*
(``LOCALM_REQUIRE_AUTH`` env var, or config ``"require_auth": true``), in which
case protected endpoints refuse every request until a key is configured. This is
the fail-closed switch; without it, loopback installs stay conveniently keyless.

The empty string is treated as "no key" everywhere (so ``LOCALM_API_KEY=""`` and
an empty file both mean open mode, not a usable empty key).
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
import secrets
import threading
import time
import unicodedata
from collections import OrderedDict
from pathlib import Path
from contextvars import ContextVar
from typing import Callable
from typing import Any, NamedTuple, Optional

from localm.debuglog import logger
from localm.storeformat import StoreFormatTooNew, check_stamp

ENV_VAR = "LOCALM_API_KEY"
REQUIRE_ENV_VAR = "LOCALM_REQUIRE_AUTH"
_TRUTHY = ("1", "true", "yes", "on")

# Minimum length for an owner key to pass the length floor that gates a NETWORK
# bind. Enforced at set time (set_api_key) AND at the network-bind gate
# (cli._exposed_bind_warning).
MIN_KEY_LEN = 8

# Characters an owner key may contain, enforced at set time (set_api_key). This is
# EXACTLY the alphabet generate_key() emits (secrets.token_urlsafe -> base64url),
# and a strict subset of RFC 7235 token68, so a conforming key is always safe to
# put in an Authorization header. Explicit ASCII classes, not \w or str.isalnum():
# both match non-ASCII letters and digits ("ä", "٣"), which is the very thing
# this rejects.
_KEY_CHARSET = re.compile(r"\A[A-Za-z0-9_-]+\Z")


def ct_equal(presented: Optional[str], expected: Optional[str]) -> bool:
    """Constant-time compare of two secrets. Safe for ANY input, never raises.

    Use this for every secret comparison rather than calling hmac.compare_digest()
    on str. compare_digest() raises TypeError if EITHER operand is a non-ASCII str,
    and a bearer/CSRF token reaches us as a latin-1 decoded HTTP header, so any
    caller can supply a non-ASCII operand. Comparing bytes keeps the compare
    constant-time AND total.

    Encoded with surrogatepass because os.environ carries lone surrogates on
    Windows, which a plain utf-8 encode raises on.
    """
    # A falsy operand means "no credential presented" or "no secret configured".
    # Neither is secret-dependent, so the short-circuit is not timing-sensitive.
    if not presented or not expected:
        return False
    return hmac.compare_digest(presented.encode("utf-8", "surrogatepass"),
                               expected.encode("utf-8", "surrogatepass"))


def key_file() -> Path:
    """Path to the persisted API key, inside the resolved localm data dir.

    Uses the lazy ``home_dir()`` so it honours LOCALM_HOME / portable installs
    at call time (and lets tests redirect it)."""
    from localm.config import home_dir
    return home_dir() / "auth.key"


def generate_key(nbytes: int = 32) -> str:
    """Return a fresh, URL-safe random key. Not persisted - the caller decides
    whether to store it (see ``set_api_key`` / ``regenerate_key``)."""
    return secrets.token_urlsafe(nbytes)


# Transient read retry for the owner key file, mirroring storekit.read_json. On
# Windows a concurrent atomic replace (set_api_key), an antivirus / indexer, or a
# backup scanner can hold auth.key open for a microsecond, making read_text raise
# a TRANSIENT PermissionError (WinError 5); a short bounded retry rides it out
# rather than momentarily reading the owner key as absent. A PERSISTENT failure
# still returns None here; the fail-closed guard in any_key_configured() (via
# _owner_key_present) then keeps auth IN EFFECT so the server locks instead of
# dropping to open mode.
_KEY_READ_RETRIES = 8
_KEY_READ_BACKOFF = 0.01       # seconds; escalates linearly to the cap
_KEY_READ_BACKOFF_CAP = 0.05


# The three genuinely distinct states auth.key can be in. They must stay
# distinct: collapsing "unreadable" into "absent" silently opens a keyed server,
# and collapsing "holds nothing" into "holds a key" locks its owner out.
_KEY_ABSENT = "absent"
_KEY_UNREADABLE = "unreadable"
_KEY_OK = "ok"


def _read_owner_key_file():
    """Read auth.key once and report WHICH state it is in: ``(status, text, err)``.

      (_KEY_ABSENT, None, None)     no file -> no owner key, open mode
      (_KEY_UNREADABLE, None, err)  it exists but cannot be read or decoded: we
                                    cannot TELL whether a key exists -> callers
                                    fail CLOSED
      (_KEY_OK, text, None)         we read it; *text* is what it holds (maybe "")

    THE single place that decides what auth.key contains. The value path
    (get_api_key) and the in-effect path (any_key_configured) both go through it,
    so they cannot disagree about whether a key exists.

    A transient Windows sharing violation (a concurrent set_api_key replace, an
    antivirus, the indexer holding it for a microsecond) is ridden out with a
    bounded retry rather than flapping the owner's auth.

    Decoded as ``utf-8-sig``, not ``utf-8``: a BOM is what a Windows editor or
    PowerShell's ``Out-File -Encoding utf8`` writes at the front of a hand-made
    file, and ``str.strip()`` does NOT remove U+FEFF."""
    path = key_file()
    for attempt in range(_KEY_READ_RETRIES):
        try:
            return _KEY_OK, path.read_text(encoding="utf-8-sig"), None
        except FileNotFoundError:
            return _KEY_ABSENT, None, None     # genuinely absent -> open by design
        except PermissionError as e:
            # Transient class on Windows. Retry briefly; a persistent failure
            # falls through to unreadable (and the caller's warning).
            if attempt < _KEY_READ_RETRIES - 1:
                time.sleep(min(_KEY_READ_BACKOFF * (attempt + 1),
                               _KEY_READ_BACKOFF_CAP))
                continue
            return _KEY_UNREADABLE, None, e
        except (OSError, ValueError) as e:
            # Not the transient sharing-violation class (a real IO error, a
            # directory in its place, undecodable bytes): do not spin the budget.
            return _KEY_UNREADABLE, None, e
    return _KEY_UNREADABLE, None, None


def _key_text_or_none(text: str) -> Optional[str]:
    """The key *text* holds, or None when it holds none.

    NUL bytes are stripped alongside whitespace: a file truncated by a crash or a
    sync is padded with NULs, and a run of NULs is not a key anyone could ever
    present - so it means "no key", exactly like an empty file."""
    return text.strip().strip("\x00").strip() or None


def _read_key_file() -> Optional[str]:
    """The persisted owner key, or None when the file is absent or persistently
    unreadable. A persistent unreadable file returns None but is separately
    treated as auth-in-effect by any_key_configured() (fail closed). A read
    failure is SURFACED, never silently equated with "no key"."""
    status, text, err = _read_owner_key_file()
    if status == _KEY_UNREADABLE:
        logger.warning("owner key file %s exists but is unreadable (%s); "
                       "treating auth as IN EFFECT (fail closed) until it can "
                       "be read - fix its permissions", key_file(), err)
        return None
    if status == _KEY_ABSENT:
        return None
    return _key_text_or_none(text)


def get_api_key() -> Optional[str]:
    """The active key, or None for open mode. Env var (non-empty) wins over the
    persisted file. Empty / whitespace-only values count as no key."""
    env = os.environ.get(ENV_VAR)
    if env and env.strip():
        return env.strip()
    return _read_key_file()


# True once this process has said that the configured key cannot be sent.
_unsendable_said = False


def sendable_api_key() -> Optional[str]:
    """The key of ``get_api_key()`` when a client can send it in a request
    header, else None. For a key that cannot be sent, the first call of a process
    says so in a warning (stderr and the log) that names where the key comes
    from, never the key. What the server accepts is unchanged."""
    key = get_api_key()
    return _as_sent(key) if key else None


def _as_sent(key: str) -> Optional[str]:
    """*key*, the configured one, as ``sendable_api_key`` gives it."""
    global _unsendable_said
    from localm.model_source_credentials import header_key
    try:
        return header_key(key)
    except ValueError:
        if not _unsendable_said:
            _unsendable_said = True
            env = os.environ.get(ENV_VAR)
            source = ENV_VAR if env and env.strip() else "the key file auth.key in LocaLM's data folder"
            logger.warning("%s", _why_unsendable(key, source))
        return None


def _why_unsendable(key: str, source: str) -> str:
    """What is said of *key*, from *source*, which cannot be sent. Never the key."""
    cannot = "Programs, LocaLM's own commands included, cannot send it."
    if "\r" in key or "\n" in key:
        return (f"The API key from {source} holds a line break. {cannot} "
                "It cannot be typed into the browser's sign-in field either.")
    if any(c != "\t" and unicodedata.category(c) == "Cc" for c in key):
        return f"The API key from {source} holds a control character. {cannot}"
    return (f"The API key from {source} holds a character outside Latin-1. "
            f"Signing in with it in the browser works; {cannot[0].lower()}{cannot[1:]}")


def resolve_bearer_token(instance_token: Optional[str] = None) -> Optional[str]:
    """The bearer credential value (if any) a self-call or management client
    should present: the owner key (env, else the persisted ``auth.key``) if
    one is configured, else *instance_token* in OPEN (keyless) mode, else
    None. None too for a configured key that cannot be sent in a header
    (``sendable_api_key``).

    This is the precedence every self-authenticated caller of localm's own
    HTTP surface needs and none may skip: ``_origin_guard``'s open-mode gate
    (``http_server.py``) requires proof of a local process - a key when one
    exists, or the per-instance attach token (the 0600 registry file) when it
    does not - for any unsafe method or metadata GET not listed in
    ``_CROSS_ORIGIN_OK``; and ``_enforce_request``'s key check (every gated
    route once a key IS configured) accepts a real key ONLY - it has no
    notion of instance tokens at all, so presenting one there always 401s.
    *instance_token* is used ONLY when no key is configured, matching the
    server's own condition for requiring one at all; a protected-mode server
    always keeps using the real key.

    THE single place this precedence is decided. ``resolve_bearer_headers``
    below is a thin wrapper for callers that want a ready-to-use headers
    dict; callers that build their own request (or, like ``HttpEngine``,
    store the token and build the header per-call) should call this
    directly rather than re-deriving ``get_api_key() or instance_token``
    inline.
    """
    key = get_api_key()
    if key:
        return _as_sent(key)
    return instance_token or None


def resolve_bearer_headers(instance_token: Optional[str] = None) -> dict:
    """The ``Authorization`` header (if any) a self-call or management client
    should send - see ``resolve_bearer_token`` for the precedence. Returns a
    plain ``dict`` (empty when neither credential is available) rather than
    mutating a caller-supplied one, so every call site stays a simple
    ``headers = resolve_bearer_headers(...)``.
    """
    token = resolve_bearer_token(instance_token)
    if token:
        return {"Authorization": f"Bearer {token}"}
    return {}


_REVOCATION_LOCK = threading.Lock()
_revocation_epoch = 0
_revoke_listeners: list = []
#: The answers kept for the request being handled (``http_server._caller_record``),
#: None outside a request.
REQUEST_RECORD: ContextVar[Optional[dict]] = ContextVar("localm_request_record", default=None)
#: For :func:`change_key`: leave the expiry as it is.
UNCHANGED: Any = object()


def revocation_epoch() -> int:
    """A counter that grows every time this process removes or replaces a
    credential (a named key revoked, every key cleared, the owner key set)."""
    return _revocation_epoch


def add_revoke_listener(fn: Callable[[Optional[str]], None]) -> None:
    """Call *fn* after this process revokes keystore keys: with the revoked
    key's sha256 hash, or with None when every keystore key was removed."""
    with _REVOCATION_LOCK:
        if fn not in _revoke_listeners:
            _revoke_listeners.append(fn)


def remove_revoke_listener(fn: Callable[[Optional[str]], None]) -> None:
    """Stop calling *fn* (see :func:`add_revoke_listener`)."""
    with _REVOCATION_LOCK:
        if fn in _revoke_listeners:
            _revoke_listeners.remove(fn)


def _credentials_changed(revoked_hash: Optional[str] = None, *,
                         notify: bool = True) -> None:
    """Advance :func:`revocation_epoch` and, with *notify*, call every revoke
    listener with *revoked_hash*. A listener that raises is logged at WARNING
    and the others still run."""
    global _revocation_epoch
    with _REVOCATION_LOCK:
        _revocation_epoch += 1
        listeners = list(_revoke_listeners) if notify else []
    for fn in listeners:
        try:
            fn(revoked_hash)
        except Exception as e:
            logger.warning("a key revocation listener (%s) failed: %s",
                           getattr(fn, "__qualname__", fn), e)


def _record_event(kind: str, **fields) -> None:
    """Append a management event; never raises into the key operation."""
    from localm import config, mgmt_events
    mgmt_events.record(kind, home=config.HOME_DIR, **fields)


def set_api_key(key: Optional[str]) -> None:
    """Persist *key* to ``auth.key`` (atomic write, owner-only perms). An empty
    or None *key* clears it, returning the server to open mode.

    Raises ValueError if *key* is shorter than MIN_KEY_LEN or uses characters
    outside _KEY_CHARSET. Both are CONFIG-time guards on what a user may CHOOSE
    here; they are not a promise about what verify() will see. The LOCALM_API_KEY
    env var and a hand-edited auth.key both bypass this function entirely, so
    verify() stays liberal and never raises on whatever it is handed."""
    if not key or not key.strip():
        clear_api_key()
        return
    key = key.strip()
    if len(key) < MIN_KEY_LEN:
        raise ValueError(
            f"API key must be at least {MIN_KEY_LEN} characters long.")
    if not _KEY_CHARSET.match(key):
        # A key is carried in an HTTP Authorization header, which cannot hold these
        # characters reliably. Clients send UTF-8 but RFC 7230 obs-text decodes
        # latin-1, so a NON-ASCII key reaches the server as mojibake and the
        # owner's OWN key is refused from most clients; spaces and control
        # characters break or inject into the header outright. This guard does NOT
        # make verify() safe: LOCALM_API_KEY and a hand-edited auth.key never come
        # through here, and a hostile caller picks its own presented token anyway.
        # verify() is total on its own (see ct_equal); this only stops you
        # CHOOSING a key that will not work.
        raise ValueError(
            "API key must use only letters, numbers, '-' and '_' (the characters "
            "'localm key generate' produces). Spaces, punctuation, and non-English "
            "letters cannot be sent reliably in an HTTP Authorization header, so "
            "most clients would fail to authenticate with such a key.")
    _store_owner_key(key)


def _store_owner_key(key: str, *, keep_existing: bool = False) -> str:
    """Write *key* to ``auth.key`` (atomic, owner-only perms) under the file's
    store lock, then record and pre-derive it as :func:`set_api_key` does.
    With *keep_existing*, an owner key already in the file is kept and
    returned instead, and nothing is written; the read and the write happen
    under the same lock, and a file that exists but cannot be read raises
    ``ConfigUnreadable`` without being written. Returns the key the file
    holds afterwards. The caller validates *key*."""
    from localm.config import ensure_dirs
    from localm.storekit import store_lock
    ensure_dirs()
    path = key_file()
    path.parent.mkdir(parents=True, exist_ok=True)
    with store_lock(path):
        if keep_existing:
            status, text, err = _read_owner_key_file()
            if status == _KEY_UNREADABLE:
                from localm.storekit import ConfigUnreadable
                logger.warning("owner key file %s exists but is unreadable (%s); "
                               "no new owner key was written over it", path, err)
                raise ConfigUnreadable(
                    "the owner key file exists but cannot be read, so no new "
                    "owner key was written over it")
            existing = _key_text_or_none(text or "")
            if existing:
                return existing
        _atomic_write_private(path, key.strip() + "\n", retrying=True)
    _record_event("key_minted", principal="owner")
    # The key changed, so any memoised derivation for the OLD one is stale.
    _forget_cached_digests()
    _credentials_changed(notify=False)
    # Derive at SET time, not on the per-request verify path, so the salt is on
    # disk before anything can stamp an identity with it. _owner_digest first
    # re-verifies every KEPT historical record (_OWNER_KDF_KEEP) before minting a
    # new one, so a caller that sets the key repeatedly (an admin route, a
    # rotation loop) pays that on every call, in whatever thread called it.
    # Best-effort regardless: a failure costs a derivation on first use, not
    # access.
    try:
        _owner_digest(key)
    except Exception as e:
        logger.warning("could not pre-derive the owner key identity (%s); it "
                       "will be derived on first use instead", e)
    return key.strip()


def clear_api_key() -> list[dict[str, str]]:
    """Remove the persisted key (open mode). A leftover env var still applies.

    RETURNS the list of things that could NOT be removed. An EMPTY list means the
    clear genuinely completed; a non-empty one means credentials SURVIVE and the
    caller must not report success. Each entry is::

        {"what":  "the API key file",        # path-free label, safe anywhere
         "path":  "<absolute path>",         # LOCAL surfaces only
         "error": "PermissionError: ..."}    # LOCAL surfaces only

    **A caller on a NETWORK surface must expose only ``what``.** ``path`` is an
    absolute filesystem path (which carries the account name) and ``error`` is raw
    OS exception text. The local CLI prints all three, because there the user owns
    the machine and needs the path to fix it by hand.

    The warnings below go to ``debuglog.logger``, which a user never sees without
    ``--debug``, so a caller reporting the outcome has to read this return value:
    a surviving key STILL GRANTS ACCESS."""
    failures: list[dict[str, str]] = []
    had_key = key_file().exists() or keystore_file().exists()
    try:
        key_file().unlink(missing_ok=True)
    except OSError as e:
        # This is a security step (removing the persisted key). If the file cannot
        # be deleted the key STILL GRANTS access, so warn rather than pass
        # silently, which would imply a clear that did not happen.
        logger.warning("could not remove the API key file %s (%s); the key may "
                       "still be active until it is deleted by hand", key_file(), e)
        failures.append({"what": "the API key file", "path": str(key_file()),
                         "error": f"{type(e).__name__}: {e}"})
    try:
        keystore_file().unlink(missing_ok=True)
    except OSError as e:
        # Same: a leftover keystore means scoped keys remain valid. A failed delete
        # must not look like a successful clear.
        logger.warning("could not remove the keystore %s (%s); scoped keys may "
                       "still be active until it is deleted by hand",
                       keystore_file(), e)
        failures.append({"what": "the keystore (scoped device keys)",
                         "path": str(keystore_file()),
                         "error": f"{type(e).__name__}: {e}"})
    try:
        drop_dead_own_keys()
    except Exception as e:
        from localm.model_source_credentials import credentials_path
        logger.warning("the Claude and OpenAI keys saved by key holders could not "
                       "be removed (%s)", type(e).__name__)
        failures.append({"what": "the Claude and OpenAI keys saved by key holders",
                         "path": str(credentials_path()),
                         "error": f"{type(e).__name__}: {e}"})
    # The derivation records describe credentials that no longer exist. They hold
    # no plaintext and authenticate nothing, but a stale salt would re-link a
    # future identical key to the cleared install's identities.
    try:
        owner_kdf_file().unlink(missing_ok=True)
    except OSError as e:
        logger.warning("could not remove the owner key derivation records %s "
                       "(%s); delete it by hand", owner_kdf_file(), e)
        failures.append({"what": "the owner key derivation records",
                         "path": str(owner_kdf_file()),
                         "error": f"{type(e).__name__}: {e}"})
    _forget_cached_digests()
    if had_key and not failures:
        _record_event("key_revoked", principal="all")
    if had_key:
        _credentials_changed(None)
    return failures


def regenerate_key(nbytes: int = 32) -> str:
    """Generate a new random key, persist it, and return it (for display)."""
    key = generate_key(nbytes)
    set_api_key(key)
    return key


def ensure_owner_key(nbytes: int = 32) -> tuple[str, bool]:
    """``(key, created)``: the owner key in force, generated and persisted
    only when none is configured. The check of ``auth.key`` and the write
    happen under that file's store lock, so callers in several processes
    asking at once end up with one key. A ``LOCALM_API_KEY`` set in the
    environment is returned with *created* False and nothing is written."""
    existing = get_api_key()
    if existing:
        return existing, False
    key = generate_key(nbytes)
    stored = _store_owner_key(key, keep_existing=True)
    return stored, stored == key


def require_auth_refusal() -> Optional[str]:
    """Why ``require_auth`` cannot be turned on now, or None when it can. With no
    key configured every keyless request would answer 401."""
    if any_key_configured():
        return None
    return ("Cannot enable require_auth while no API key is configured: "
            "this would lock you out. Set an owner key (the launcher or "
            "LOCALM_API_KEY) or create a named key first, then enable it.")


def config_unreadable_detail() -> str:
    """What to tell a person whose server is locked because its config file
    could not be read: names the file (never its path), says no API key is
    involved, and how to recover."""
    from localm.config import CONFIG_FILE
    name = CONFIG_FILE.name
    return (f"{name} exists but could not be read (it is damaged), so this "
            f"server is locked until it is fixed. No API key is involved. "
            f"Fix {name} or restore it from {name}.bak next to it, then "
            f"restart the server.")


def require_auth_state() -> tuple:
    """``(required, unreadable)``: *required* as :func:`require_auth_enabled`
    resolves it, and *unreadable* True when it is True ONLY because config.json
    (or its ``.bak``) is present but cannot be read, with no
    ``LOCALM_REQUIRE_AUTH`` override."""
    if os.environ.get(REQUIRE_ENV_VAR, "").strip().lower() in _TRUTHY:
        return True, False
    from localm.config import ConfigReadSlow
    try:
        from localm.config import load_config_checked
        cfg, read_ok = load_config_checked()
        if not read_ok:
            logger.warning(
                "config.json is present but unreadable; cannot confirm "
                "require_auth - treating as required (fail closed) until it "
                "can be read")
            return True, True
        return bool(cfg.get("require_auth", False)), False
    except ConfigReadSlow:
        raise
    except Exception:
        # The load itself raised (e.g. ensure_dirs() on an inaccessible home
        # dir): fail closed, same as an unreadable config.json above.
        logger.warning(
            "config unreadable; cannot confirm require_auth - treating as "
            "required (fail closed) until it can be read")
        return True, True


def require_auth_source() -> Optional[str]:
    """What makes this server refuse everyone while no API key exists:
    "environment" (LOCALM_REQUIRE_AUTH), "setting" (``require_auth`` in config.json,
    also when config.json cannot be read), or None when nothing does."""
    if os.environ.get(REQUIRE_ENV_VAR, "").strip().lower() in _TRUTHY:
        return "environment"
    return "setting" if require_auth_state()[0] else None


def locked_by_unreadable_config() -> bool:
    """True when no API key is configured and the server refuses requests only
    because config.json could not be read."""
    if any_key_configured():
        return False
    return require_auth_state()[1]


def require_auth_enabled() -> bool:
    """True when the server must refuse requests if no key is configured.

    Enabled via the ``LOCALM_REQUIRE_AUTH`` env var or config
    ``"require_auth": true``. Default false keeps loopback installs keyless.

    On a config-read failure this resolves to True: a security kill-switch
    resolves toward MORE restriction when config is unreadable, never less.
    That covers a load that raises and a config.json (with its .bak) that is
    present but cannot be read (read_ok False). Raises
    ``config.ConfigReadSlow`` (answered 503 by the server) when a read on the
    event loop cannot finish in time; the caller then decides nothing."""
    return require_auth_state()[0]


def _restrict_perms(path: Path) -> bool:
    """Best-effort: restrict the key file to the current user. No-op on failure
    or unsupported platforms - the data dir is already user-scoped. Returns True
    when the tightening is believed to have happened.

    Delegates to ``storekit.restrict_file_perms``, so sessions.json and jobs.json
    (which hold the key DIGEST) get the identical treatment as auth.key (which
    holds the PLAINTEXT).

    RETAINED although ``_atomic_write_private`` no longer calls it (that moved to
    ``storekit.atomic_write_private``, which calls ``restrict_file_perms`` itself):
    this name is the unit-level equivalence point against
    ``sessions._restrict_perms``.

    The bool is PASSED THROUGH rather than discarded so a caller doing the atomic
    temp+replace dance can restrict the temp file and retry on the destination
    only when the first attempt failed - the contract the shared writer relies
    on."""
    from localm.storekit import restrict_file_perms
    return restrict_file_perms(path)


def _atomic_write_private(path: Path, text: str, *, retrying: bool = False) -> None:
    """Write *text* to *path* atomically, owner-restricted from the moment the
    bytes first exist on disk. Delegates to ``storekit.atomic_write_private``,
    which is the one implementation shared by sessions.json, the instance
    registry entry, the GPU coordination entry and this module's three
    credential files.

    *retrying* is passed straight through - see ``storekit.atomic_write_private``.
    Two callers in this module pass True, each while holding the cross-process
    ``store_lock`` on the file it writes: the owner key writer
    (``set_api_key``, auth.key) and the keystore writer (``_save_keystore``,
    auth.json, under ``create_key``/``revoke_key``/``_mark_record_alg``/
    ``_touch_last_used``). The owner-KDF writer passes True while it holds
    the cross-process lock on its file and False when that lock could not be
    taken.

    Kept as a name here because it is referenced throughout this module. The bool
    the shared writer returns is dropped: no caller in this module logs a
    subsystem-named warning of its own, and reporting the failed tightening is
    already ``restrict_file_perms``'s job."""
    from localm.storekit import atomic_write_private
    atomic_write_private(path, text, retrying=retrying)


# --------------------------------------------------------------------------- #
#  Scoped keystore (auth.json) - named keys with explicit scopes              #
# --------------------------------------------------------------------------- #
# The owner key above (env LOCALM_API_KEY / auth.key) is implicitly ADMIN.
# auth.json holds ADDITIONAL named keys, each limited to a set of scopes, so a
# client (a chat session, a read-only dashboard, a third-party tool) can be
# issued a key that does only what it needs. Only a hash of each key is stored;
# the plaintext is shown once at creation and is never recoverable.


# Serializes the read-modify-write of the keystore. create_key/revoke_key both
# load the full record list, mutate it, and write it back; without this lock two
# concurrent calls can read the same list and the last writer clobbers the
# other's change (a lost write / dropped key). Module-level so it is shared by
# every caller in the process.
_KEYSTORE_LOCK = threading.Lock()


def keystore_file() -> Path:
    """Path to the scoped-key store (inside the localm data dir)."""
    from localm.config import home_dir
    return home_dir() / "auth.json"


# --------------------------------------------------------------------------- #
#  Key digests: a KDF for the user-choosable owner key, fast for generated ones #
# --------------------------------------------------------------------------- #
# Two kinds of secret are digested here and they are NOT equivalent:
#
#   * NAMED KEYSTORE KEYS are always secrets.token_urlsafe(32) (create_key is the
#     only writer) - 256 bits of CSPRNG output. No dictionary and no rainbow table
#     touches 2^256, so a KDF's work factor buys nothing. These stay on the cheap
#     path, marked EXPLICITLY on the record (never inferred from the key's shape).
#   * THE OWNER KEY CAN BE USER-CHOSEN and may be human-memorable. `localm key set
#     KEY` persists a key the user provides, and LOCALM_API_KEY / a hand-edited
#     auth.key bypass set_api_key entirely, so they are not even length- or
#     charset-checked. Its digest is PERSISTED (sessions.json key_hash, jobs.json
#     owner), where one fast unsalted hash is an offline brute-force oracle that
#     recovers the PLAINTEXT - which does authenticate.
#
# The digest is also a stable PRINCIPAL IDENTIFIER: it is recomputed later and
# compared with == (jobs.runner._shell_still_authorized, principal_id -> job
# ownership, sessions.key_hash). So it must be DETERMINISTIC for a given key - a
# per-call random salt would break every one of those. The salt is therefore
# persisted PER KEY, and the derivation is memoised per process (see
# _digest_cache) so the KDF never runs on the per-request verify path more than
# once per key.
_SCRYPT_N = 2 ** 14            # RFC 7914 interactive-login cost
_SCRYPT_R = 8
_SCRYPT_P = 1
_SCRYPT_DKLEN = 32
# 128*N*r = 16 MiB is the actual working set, asked for explicitly rather than
# relying on OpenSSL's default cap, which fails the derivation outright when it
# is too low.
_SCRYPT_MAXMEM = 64 * 1024 * 1024

# Marker recorded ON a stored record saying which construction produced its
# digest, so the cheap path is a DECLARED property of that record and not a guess
# from the key's shape. A record with no marker is a generated keystore token
# (create_key was the only writer then), so it reads as _ALG_FAST and is upgraded
# in place on its next successful verify.
_ALG_FAST = "sha256"
_ALG_KDF = "scrypt"

# How many owner-key verifier records to keep. The same install legitimately sees
# more than one owner key over time (a LOCALM_API_KEY override for one run, then
# the file again; a rotation), and the SAME key must always derive the SAME digest
# or job ownership and session identity would flip underneath the user. Keeping a
# few records makes that stable; the cap stops the file growing without bound.
#
# It is ALSO the direct bound on how many full scrypt derivations a single
# set_api_key call can burn: _owner_kdf_record_for re-verifies EVERY kept record
# (a real derivation each, there is no cheap way to rule one out) before minting a
# new one. 3 is the smallest value with headroom above the 2-key scenario
# described above (an env-var override alternating with the persisted file).
_OWNER_KDF_KEEP = 3


def owner_kdf_file() -> Path:
    """Path to the owner-key KDF verifier records (inside the localm data dir)."""
    from localm.config import home_dir
    return home_dir() / "auth.kdf.json"


def _fast_digest(key: str) -> str:
    """Unsalted sha256 of a GENERATED 256-bit token. Never call this on a secret
    a human may have chosen - that is what the KDF path exists for.

    The only value this produces that is ever PERSISTED is a keystore record's
    hash, and create_key is the only writer of those: every one is
    secrets.token_urlsafe(32). At 256 bits of CSPRNG entropy no dictionary and no
    rainbow table applies, so hash speed is irrelevant there.

    Encoded with surrogatepass for the same reason as ct_equal: a plain utf-8
    encode raises UnicodeEncodeError on a lone surrogate. Byte-identical to
    encode("utf-8") for every key that encodes at all, so no stored digest
    changes."""
    return hashlib.sha256(key.encode("utf-8", "surrogatepass")).hexdigest()


def _legacy_owner_identity(key: str) -> str:
    """The digest the owner key is identified by in records written before the
    KDF landed.

    Reproducing a historical value is tied to the construction that produced it,
    so this is the one place a possibly-user-chosen key still meets a fast hash.
    It is confined to the MIGRATION path and is never persisted: it is used to
    FIND rows still carrying the old identity so they can be rewritten to the
    derived one (and, in the jobs plugin, to recognise a job stamped before the
    upgrade so it is not orphaned). Nothing is stored under it and nothing
    authenticates from it.

    A separate function from _fast_digest despite the identical body, so the two
    uses cannot be confused: one is "a generated token's permanent id", this one
    is "a legacy value being migrated AWAY from"."""
    return _fast_digest(key)


_MEMO_SECRET = secrets.token_bytes(32)


def _memo_key(key: str) -> str:
    """Lookup handle for the in-memory memo: HMAC-SHA256 of the presented secret
    under a per-process random secret. Never persisted, never leaves the process,
    and not an unsalted hash of the secret; the digest that IS written to disk
    for the owner key is the scrypt derivation."""
    return hmac.new(_MEMO_SECRET, key.encode("utf-8", "surrogatepass"),
                    hashlib.sha256).hexdigest()


def _scrypt_derive(key: str, salt: bytes, n: int, r: int, p: int,
                   dklen: int) -> str:
    """Salted scrypt of *key* -> hex. A module-level function, not an inline
    call, so the memoisation above it stays patchable and countable."""
    return hashlib.scrypt(key.encode("utf-8", "surrogatepass"), salt=salt,
                          n=n, r=r, p=p, dklen=dklen,
                          maxmem=_SCRYPT_MAXMEM).hex()


# Memoises the EXPENSIVE derivation only: fast-path digests are never inserted, so
# a caller spraying random bearer tokens cannot pollute or grow this (the entries
# it would create are exactly the ones we refuse to make). Bounded LRU because an
# unbounded cache on a per-request path is a memory leak. Keyed on the presented
# secret's fast DIGEST plus the data home - never the plaintext, and never a bare
# digest, because one process legitimately serves more than one LOCALM_HOME and
# each home has its own salt.
_DIGEST_CACHE_MAX = 64
_digest_cache: OrderedDict[str, str] = OrderedDict()
_DIGEST_CACHE_LOCK = threading.Lock()

# Serialises MINTING an owner-key record. Without it two concurrent requests
# presenting the owner key with a cold memo both find no record, both mint a
# FRESH SALT, and both write - so the two requests stamp two different identities
# and only one of them matches what ends up on disk. Distinct from
# _DIGEST_CACHE_LOCK (which only guards the dict) because it must be held across
# the whole read-derive-write, and it is taken BEFORE any sessions lock, never
# after.
#
# RLock, not Lock: _hash_key takes it to make its check-then-derive atomic and
# then calls _owner_digest, which takes it again so that set_api_key's DIRECT
# call is covered by the same mutex. A plain Lock would deadlock that nesting.
_OWNER_KDF_LOCK = threading.RLock()


def _cache_scope() -> str:
    """Scope component for a cache entry: which data home the salt came from."""
    try:
        return str(owner_kdf_file())
    except Exception:
        return ""


def _cache_get(ck: str) -> Optional[str]:
    with _DIGEST_CACHE_LOCK:
        hit = _digest_cache.get(ck)
        if hit is not None:
            _digest_cache.move_to_end(ck)
        return hit


def _cache_put(ck: str, digest: str) -> None:
    with _DIGEST_CACHE_LOCK:
        _digest_cache[ck] = digest
        _digest_cache.move_to_end(ck)
        while len(_digest_cache) > _DIGEST_CACHE_MAX:
            _digest_cache.popitem(last=False)


def _forget_cached_digests() -> None:
    """Drop the memoised derivations. Called whenever the owner key changes, so a
    rotation takes effect at once instead of serving a stale identity."""
    with _DIGEST_CACHE_LOCK:
        _digest_cache.clear()


def _load_owner_kdf() -> list:
    """The owner-key verifier records, or [] when there are none.

    A present-but-unreadable/corrupt file returns [] so a fresh record is minted
    rather than locking the owner out of their own identity - the file is a
    derivation aid, not a credential: it holds no plaintext, and nothing
    AUTHENTICATES from it (the owner key is verified by plaintext ct_equal against
    auth.key). The damage is SURFACED and repaired instead of being fatal."""
    from localm.storekit import retry_refused
    path = owner_kdf_file()
    try:
        data = json.loads(retry_refused(lambda: path.read_text(encoding="utf-8"), path=path))
    except FileNotFoundError:
        return []
    except (OSError, ValueError, RecursionError) as e:
        logger.warning("owner key KDF file %s is unreadable or corrupt (%s); "
                       "minting a fresh derivation record. Sessions and jobs "
                       "owned by the owner key are re-linked automatically on "
                       "the next successful verify", path, e)
        return []
    if not isinstance(data, dict):
        return []
    try:
        check_stamp(data.get("v"), 1, path, "owner key record file")
    except StoreFormatTooNew as e:
        logger.warning("%s; its records are not used and a fresh derivation "
                       "record is minted", e)
        return []
    recs = data.get("records")
    return [r for r in recs if isinstance(r, dict)] if isinstance(recs, list) else []


def _save_owner_kdf(records: list, *, retrying: bool = False) -> None:
    """Write the owner key derivation records. *retrying* is True only while
    the caller holds the cross-process lock on the file."""
    from localm.config import ensure_dirs
    ensure_dirs()
    path = owner_kdf_file()
    path.parent.mkdir(parents=True, exist_ok=True)
    # Restrict the TEMP file (it already holds the whole payload) before the
    # rename, so a crash between the two lines cannot leave an unrestricted
    # copy behind. _atomic_write_private additionally creates the temp file
    # already restricted rather than tightening it a moment later.
    _atomic_write_private(path, json.dumps({"v": 1, "records": records},
                                           indent=2), retrying=retrying)


def _owner_kdf_record_for(key: str, records: list) -> Optional[dict]:
    """The existing verifier record matching *key*, or None.

    Verifies with EACH record's OWN stored parameters, which is what lets the cost
    parameters be raised later without invalidating a key derived under the old
    ones. Only ever called for a key already known to be the owner key.

    NOT "once per process": that only holds on the verify() path (_hash_key
    memoises the result - see _digest_cache). set_api_key calls this again on
    EVERY set, uncached, so a caller that sets the key repeatedly (an admin
    route, a rotation loop) pays a full scrypt derivation per kept record, per
    call. _OWNER_KDF_KEEP is the bound on that cost."""
    for r in records:
        if r.get("alg") != _ALG_KDF:
            continue
        try:
            salt = bytes.fromhex(str(r.get("salt", "")))
            digest = _scrypt_derive(key, salt, int(r["n"]), int(r["r"]),
                                    int(r["p"]), int(r["dklen"]))
        except (ValueError, KeyError, TypeError) as e:
            # A hand-edited or truncated row must not break the whole lookup.
            logger.debug("skipping an unusable owner KDF record (%s)", e)
            continue
        if ct_equal(digest, str(r.get("digest", ""))):
            return r
    return None


def _owner_digest(key: str) -> str:
    """The KDF-derived principal identity for the OWNER key *key*.

    Reuses the persisted record for this key when there is one, so the value is
    stable forever; otherwise mints one (fresh salt, current cost parameters) and
    migrates any identity previously recorded under the legacy unsalted digest.

    Holds _OWNER_KDF_LOCK across the whole read-derive-write so two callers
    cannot mint two different salts for the same key (see the lock's comment).
    Reentrant, so _hash_key may hold it already."""
    with _OWNER_KDF_LOCK:
        return _owner_digest_locked(key)


def _owner_digest_locked(key: str) -> str:
    """:func:`_owner_digest`'s body. The read-derive-write runs under the
    cross-process lock on the KDF file, so a second localm process cannot mint
    a different salt for the same key or lose a record; the legacy-identity
    migration runs after that lock is released. When the lock cannot be taken
    (its directory cannot be written, or another process holds it past the
    wait budget) a WARNING is logged and the record is read and written without
    it."""
    import contextlib

    from localm.storekit import store_lock
    path = owner_kdf_file()
    with contextlib.ExitStack() as stack:
        locked = False
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            stack.enter_context(store_lock(path))
            locked = True
        except (OSError, TimeoutError) as e:
            logger.warning("could not lock the owner key derivation record %s (%s); "
                           "reading and writing it without the cross-process lock",
                           path, e)
        digest, minted = _owner_digest_record(key, locked=locked)
    if minted:
        _migrate_legacy_owner_identity(_legacy_owner_identity(key), digest)
    return digest


def _owner_digest_record(key: str, *, locked: bool = False) -> tuple:
    """``(digest, minted)``: the digest of the persisted record matching *key*
    with minted False, or a freshly minted and saved record's digest with minted
    True. *locked* says whether the caller holds the cross-process lock on the
    file."""
    records = _load_owner_kdf()
    existing = _owner_kdf_record_for(key, records)
    if existing is not None:
        return str(existing["digest"]), False
    salt = secrets.token_bytes(16)
    rec = {
        "alg": _ALG_KDF, "salt": salt.hex(), "n": _SCRYPT_N, "r": _SCRYPT_R,
        "p": _SCRYPT_P, "dklen": _SCRYPT_DKLEN, "created": time.time(),
        "digest": _scrypt_derive(key, salt, _SCRYPT_N, _SCRYPT_R, _SCRYPT_P,
                                 _SCRYPT_DKLEN),
    }
    records.append(rec)
    try:
        _save_owner_kdf(records[-_OWNER_KDF_KEEP:], retrying=locked)
    except OSError as e:
        # Not fatal: the digest is still correct for THIS process, so auth keeps
        # working. But it is not persisted, so the next process mints a different
        # salt and any identity stored under this one stops matching. Say so -
        # a silent failure here would look like a stable identity that is not.
        logger.warning("could not persist the owner key derivation record %s "
                       "(%s); sessions and jobs stamped in this process may not "
                       "be recognised after a restart", owner_kdf_file(), e)
    return str(rec["digest"]), True


def _migrate_legacy_owner_identity(legacy: str, current: str) -> None:
    """Re-link anything recorded under the owner key's OLD unsalted digest.

    Runs once, when a key's KDF record is first minted, so an upgraded install
    migrates on the owner's next successful verify and an install that never
    re-authenticates is never touched. Best-effort: a failure here costs a
    re-login, never access, so it is surfaced rather than raised.

    jobs.json is NOT rewritten here - auth.py does not import a plugin's store,
    and that side has its own back-compat path that accepts the legacy digest and
    stamps the job as owner-owned the first time it matches (see jobs.runner)."""
    if not legacy or not current or legacy == current:
        return
    try:
        from localm import sessions
        n = sessions.relink_key_hash(legacy, current)
        if n:
            logger.debug("re-linked %d session(s) to the owner key's derived "
                         "identity", n)
    except Exception as e:
        logger.warning("could not re-link existing sessions to the owner key's "
                       "new derived identity (%s); those sessions stay valid, "
                       "but a job created from one may not be recognised as the "
                       "owner's until the next sign-in", e)


def _is_owner_key(key: str) -> bool:
    """True when *key* is the owner key currently in effect. An exact identity
    check against the live value, NOT a guess from the key's length or alphabet -
    a user-chosen owner key is indistinguishable from a token by shape."""
    return ct_equal(key, get_api_key())


def _hash_key(key: str) -> str:
    """The stable identity digest for *key*.

    The owner key (user-choosable, possibly human-memorable) gets a salted scrypt
    derivation; a generated keystore token gets the cheap unsalted digest, which
    is sound at 256 bits of CSPRNG entropy. The expensive path is memoised per
    process, so it costs one derivation per key rather than one per request.

    The memo is keyed by a per-process MAC (_memo_key), NOT by a fast hash of the
    secret: the fast digest is now computed only on the branch that actually
    returns one, so a possibly-user-chosen owner key never reaches an unsalted
    hash here."""
    ck = _memo_key(key) + "@" + _cache_scope()
    hit = _cache_get(ck)
    if hit is not None:
        return hit
    if not _is_owner_key(key):
        # A generated keystore token, or a token that matches nothing at all
        # (every wrong guess lands here). Cheap, and never cached, so an attacker
        # spraying tokens neither pays nor grows anything.
        return _fast_digest(key)
    with _OWNER_KDF_LOCK:
        # Re-check under the lock: a concurrent request may have minted the
        # record (and warmed the memo) while we waited, and deriving again here
        # would mint a SECOND salt for the same key.
        hit = _cache_get(ck)
        if hit is not None:
            return hit
        derived = _owner_digest(key)
        _cache_put(ck, derived)
    return derived


def _record_digest_for(record: dict, key: str, fast: Callable[[], str]) -> Optional[str]:
    """The digest *key* would produce under *record*'s DECLARED construction, or
    None when the record cannot be evaluated.

    *fast* is a CALLABLE, not a string, so the cheap digest is computed only on
    the branch that actually returns one.

    A record with no "alg" is a generated token on the cheap path (create_key was
    the only writer before the marker existed). An UNKNOWN alg returns None
    (refuse to match) rather than falling back to the cheap digest: guessing
    would let a future strong record be matched by a weak comparison."""
    alg = record.get("alg") or _ALG_FAST
    if alg == _ALG_FAST:
        return fast()
    if alg == _ALG_KDF:
        try:
            return _scrypt_derive(key, bytes.fromhex(str(record.get("salt", ""))),
                                  int(record["n"]), int(record["r"]),
                                  int(record["p"]), int(record["dklen"]))
        except (ValueError, KeyError, TypeError) as e:
            logger.debug("keystore record %s has unusable KDF parameters (%s); "
                         "it cannot match", record.get("id"), e)
            return None
    logger.warning("keystore record %s declares an unknown hash algorithm %r; "
                   "refusing to match it. A key written by a NEWER localm cannot "
                   "be verified by this one - upgrade rather than editing the "
                   "keystore by hand", record.get("id"), alg)
    return None


def _find_keystore_record(key: str, records: list) -> Optional[dict]:
    """The keystore record *key* authenticates against, or None.

    The cheap digest is computed LAZILY, on first use, rather than up front: the
    presented key here may be a human-chosen owner key, so it is not hashed
    unsalted unless a record actually declares the fast construction.

    Memoised, so a keystore holding many generated-token rows still hashes once
    per lookup rather than once per row."""
    _fast_memo: list = []

    def fast() -> str:
        if not _fast_memo:
            _fast_memo.append(_fast_digest(key))
        return _fast_memo[0]

    for r in records:
        cand = _record_digest_for(r, key, fast)
        if cand is None:
            continue
        # ct_equal, not compare_digest: both sides are normally hexdigests, but a
        # hand-edited or corrupted keystore row could hold a non-ASCII "hash" and
        # must fail to match, not 500 every request that reaches this loop.
        if ct_equal(str(r.get("hash", "")), cand):
            return r
    return None


def _mark_record_alg(key_id: Optional[str], alg: str) -> None:
    """Stamp the construction marker onto a legacy record, in place.

    A store written before the marker existed keeps verifying, and the first
    successful verify records what it actually is, so the ambiguity is resolved
    once instead of being re-guessed forever. Best-effort - a read-only store
    must not break authentication."""
    if not key_id:
        return
    try:
        from localm.config import ensure_dirs
        from localm.storekit import BEST_EFFORT_LOCK_TIMEOUT, store_lock
        ensure_dirs()
        with _KEYSTORE_LOCK, store_lock(keystore_file(), timeout=BEST_EFFORT_LOCK_TIMEOUT):
            records = _load_keystore_for_write()
            for r in records:
                if r.get("id") == key_id and not r.get("alg"):
                    r["alg"] = alg
                    _save_keystore(records)
                    return
    except Exception as e:
        logger.debug("could not stamp the hash-alg marker on key %s (%s); it "
                     "still verifies, the upgrade is retried next time",
                     key_id, e)


def _keystore_records(data: list) -> list:
    """The entries of a parsed keystore list that are JSON objects; any other
    entry (a string, number, null, nested list) is dropped."""
    return [r for r in data if isinstance(r, dict)]


def _load_keystore_checked() -> tuple:
    """``(records, read_ok)``. ``records`` holds only the object entries.
    ``read_ok`` is False when auth.json is PRESENT and either could not be read
    (even after ``storekit.read_json_checked``'s own bounded retry over a
    transient Windows sharing violation), parses to something other than a
    JSON list, or holds an entry that is not a JSON object - the states in
    which the returned list does not match what is on disk. See
    ``_load_keystore_for_write`` for the read-modify-write callers that must
    act on ``read_ok``."""
    from localm.storekit import read_json_checked
    data, read_ok = read_json_checked(keystore_file(), [])
    if not isinstance(data, list):
        return [], False
    records = _keystore_records(data)
    return records, read_ok and len(records) == len(data)


def keystore_readable() -> bool:
    """False when auth.json is present but could not be read, does not hold a
    JSON list, or holds an entry that is not a JSON object, so ``list_keys()``
    there does not show everything in the file. True when the file is absent or
    holds a list of objects. Reads auth.json itself, as ``list_keys`` does,
    never a ``.bak`` beside it."""
    path = keystore_file()
    if not path.exists():
        return True
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, RecursionError):
        return False
    return isinstance(data, list) and all(isinstance(r, dict) for r in data)


def _load_keystore() -> list:
    """The keystore's object entries (any other entry is skipped), or [] when
    the file is absent, corrupt, or unreadable. A read refused while the file is
    being replaced is retried. For a plain READ - key_grant(),
    list_keys(), key_hash_live(), scopes_for_key_hash() - failing toward
    "no match" is the safe direction, so this never needs ``read_ok`` and
    deliberately does NOT go through ``_load_keystore_checked()``/
    ``storekit.read_json_checked()``: that pre-checks ``Path.is_file()``, and
    ``verify()`` calls this on every bearer-token check. See
    test_the_gate_answer_does_not_depend_on_the_filesystem.
    A read-modify-write must use ``_load_keystore_for_write`` instead, which
    refuses rather than silently emptying the store."""
    from localm.storekit import _warn_unreadable_once, retry_refused
    path = keystore_file()
    try:
        data = json.loads(retry_refused(lambda: path.read_text(encoding="utf-8"), path=path))
    except FileNotFoundError:
        return []
    except PermissionError as e:
        _warn_unreadable_once(path, e)
        return []
    except (OSError, ValueError, RecursionError):
        return []
    return _keystore_records(data) if isinstance(data, list) else []


def _load_keystore_for_write() -> list:
    """The keystore records for a read-modify-write, RAISING ``ConfigUnreadable``
    instead of returning [] when auth.json exists but cannot be read, does
    not hold a JSON list, or holds an entry that is not a JSON object - the
    same refusal ``config.update_config``/``update_registry`` apply to
    config.json/registry.json, extended to this store. Silently returning []
    here is exactly the bug: the caller then appends/mutates and persists a
    near-empty list over every other key.

    Callers must hold both ``_KEYSTORE_LOCK`` and a cross-process lock on
    ``keystore_file()`` for their whole read-modify-write before calling this,
    so two writers (in this process or another) can never race the read."""
    from localm.storekit import ConfigUnreadable
    records, read_ok = _load_keystore_checked()
    if not read_ok:
        name = keystore_file().name
        raise ConfigUnreadable(
            f"{name} exists but could not be read as a JSON list, so saving "
            f"would replace every key in it with just this change; refused. Fix or remove "
            f"{name} (deleting it resets to no scoped keys).")
    return records


def _save_keystore(records: list) -> None:
    from localm.config import ensure_dirs
    ensure_dirs()
    path = keystore_file()
    path.parent.mkdir(parents=True, exist_ok=True)
    # Writers of this file are already serialized cross-process. See
    # test_keystore_two_process_create_key_no_lost_writes.
    _atomic_write_private(path, json.dumps(records, indent=2), retrying=True)


# Filesystem-access level a credential may reach on the SERVER HOST. A single
# graded dial (nested: host > shared > none), NOT a scope, so it can be set below
# host even on an owner's own device (the device just carries a key with a lower
# level). "none" = no host FS at all (device upload only); "host" = the whole
# server filesystem.
#
# "shared" is RESERVED scaffolding for a future "confined to owner-designated
# shared roots" tier. It is a recognised level (so a stored value normalises and
# fails safe) but is NOT enforced anywhere yet: require_fs_host() grants only
# "host", so a "shared" key currently reaches no more host FS than "none". It is
# kept OUT of the user-facing `localm key create --fs-access` choices until that
# confinement is built.
FS_ACCESS_LEVELS = ("none", "shared", "host")


def norm_fs_access(level: Optional[str]) -> str:
    """Coerce *level* to a known FS-access level; unknown/blank -> the safe
    default 'none' (least privilege)."""
    lv = (level or "none").strip().lower()
    return lv if lv in FS_ACCESS_LEVELS else "none"


def norm_rag_roots(roots) -> list:
    """Coerce *roots* to a clean, order-preserving, de-duplicated list of
    folder-path strings for a key's per-key RAG-indexing allowlist; anything
    that is not a non-empty string is dropped. None/blank -> [] (no per-key
    restriction - the key falls back to the global ``rag_allowed_roots`` policy,
    see rag/store.py's ``confine_index_path``).

    *roots* must be a list/tuple; a bare string is explicitly REJECTED (as [])
    rather than iterated - a plain Python string is itself iterable character by
    character, so without this guard a caller accidentally passing a single path
    string (instead of ``[path]``) would silently explode it into one
    single-character "root" per character."""
    if not roots or not isinstance(roots, (list, tuple)):
        return []
    out: list = []
    seen: set = set()
    for r in roots:
        if not isinstance(r, str):
            continue
        r = r.strip()
        if r and r not in seen:
            seen.add(r)
            out.append(r)
    return out


def can_chat(scope_list) -> bool:
    """Whether a key holding *scope_list* may chat."""
    from localm import scopes as S
    return S.grants(set(scope_list or ()), S.CHAT)


def _checked_name(name: str) -> str:
    """*name* as it is stored for a key; ValueError when it cannot be saved."""
    try:
        name.encode("utf-8")
    except UnicodeEncodeError as e:
        raise ValueError("The name holds a character that cannot be saved.") from e
    return name.strip()


def _printable(text: str) -> str:
    """*text* with a ``?`` for each character that UTF-8 cannot hold."""
    return text.encode("utf-8", "replace").decode("utf-8")


def list_keys() -> list:
    """Public metadata for every named key (never the hash); ``own_provider_keys``
    is the providers it saved a key for, or None when that file is unreadable. A
    character of a name or folder that UTF-8 cannot hold is a ``?`` here."""
    from localm import model_source_credentials
    saved, read_ok = model_source_credentials.own_credential_names()
    return [
        {"id": r.get("id"), "name": _printable(str(r.get("name") or "")),
         "scopes": r.get("scopes", []), "can_chat": can_chat(r.get("scopes", [])),
         "created": r.get("created"),
         "expires": r.get("expires"), "last_used": r.get("last_used"),
         "fs_access": norm_fs_access(r.get("fs_access", "none")),
         "rag_roots": [_printable(p) for p in norm_rag_roots(r.get("rag_roots", []))],
         "owner_provider_keys": r.get("owner_provider_keys") is True,
         "memory": "owner" if r.get("memory") == "owner" else "own",
         "own_provider_keys": saved.get(r.get("id"), []) if read_ok else None}
        for r in _load_keystore()
    ]


def create_key(name: str, scope_list, *, allow_privileged: bool = False,
               expires: Optional[float] = None, fs_access: str = "none",
               rag_roots: Optional[list] = None,
               plugin_scopes=(), owner_provider_keys: bool = False,
               memory: str = "own", by: Optional[str] = None) -> dict:
    """Mint a named key with *scope_list*, persist its hash, and return a record
    INCLUDING the plaintext key once - the caller must surface it now, it cannot
    be recovered. Raises ValueError on a name that cannot be saved and on a scope that is
    neither localm's own nor in *plugin_scopes*, the scopes of the installed plugins
    (``scopes.unknown_scope_refusal``).

    *fs_access* is the host-filesystem reach this key grants ("none" | "shared" |
    "host"); it defaults to the safe "none" so a new scoped key cannot browse the
    server disk unless the owner deliberately grants it. The owner/ADMIN key
    always resolves to "host" regardless of this field (see effective_fs_access).

    *rag_roots* is an optional per-key RAG-indexing folder allowlist, following
    the exact same shape as *fs_access*: empty/None (the default) grants no
    per-key restriction, so the key falls back to the global
    ``rag_allowed_roots`` policy that already applies to every caller
    (rag/store.py's ``confine_index_path``). A non-empty list instead CONFINES
    the key to exactly those folders: the home directory, the working directory
    and the global allowed-roots list are not implied on top of it, so a scoped
    key handed to an integration reaches only what it was explicitly given. The
    owner/ADMIN key is never confined by this field regardless of what is stored
    (see effective_rag_roots), exactly like fs_access.
    PRIVILEGED_SCOPES (admin / keys:admin / plugins:admin / config:write /
    coder:full) are refused with PermissionError unless *allow_privileged* is
    True. Callers must only set that for an owner/ADMIN principal, so a merely
    keys:admin-scoped key cannot mint itself owner-equivalent access (privilege
    self-escalation).

    *expires* is an optional epoch-seconds deadline after which verify() rejects
    the key; None (default) never expires.

    *owner_provider_keys* True lets this key's coder sessions and jobs use the
    owner's Claude and OpenAI keys (``may_use_owner_provider_keys``). Callers must only pass True for the owner, or for an
    admin key that has the permission itself.

    *memory*: "own", or "owner" for the owner's (:func:`memory_of`). Callers must
    only pass "owner" for the owner or an admin key.

    *by* is the hash of the keystore key that asks, None for the owner. PermissionError,
    and nothing is written, when that key may not make this one at the moment of writing
    (:func:`_may_make`)."""
    from localm import scopes as S
    name = _checked_name(name or "")
    clean = S.normalize(scope_list)
    refusal = S.unknown_scope_refusal(clean, plugin_scopes)
    if refusal:
        raise ValueError(refusal)
    if not allow_privileged:
        privileged = [s for s in clean if s in S.PRIVILEGED_SCOPES]
        if privileged:
            raise PermissionError(
                "Refusing to grant privileged scope(s): "
                f"{', '.join(privileged)}. Only the owner key may mint keys "
                "with these capabilities."
            )
    key = generate_key()
    record = {
        "id": secrets.token_hex(6),
        "name": name or "key",
        # _fast_digest, not _hash_key: this key was just generated by
        # generate_key(), so it is 256 bits of CSPRNG output by construction and
        # the cheap digest is sound. The "alg" marker RECORDS that on the row, so
        # the verify path reads it as a declared property instead of inferring it
        # from the key's length or alphabet - a user-chosen key is
        # indistinguishable from a token by shape.
        "hash": _fast_digest(key),
        "alg": _ALG_FAST,
        "scopes": clean,
        "created": time.time(),
        "expires": float(expires) if expires is not None else None,
        "fs_access": norm_fs_access(fs_access),
        "rag_roots": norm_rag_roots(rag_roots),
        "owner_provider_keys": owner_provider_keys is True,
        **({"memory": "owner"} if memory == "owner" else {}),
    }
    from localm.config import ensure_dirs
    from localm.storekit import store_lock
    ensure_dirs()
    with _KEYSTORE_LOCK, store_lock(keystore_file()):
        records = _load_keystore_for_write()
        if by is not None and not _may_make(record, by, records):
            raise PermissionError("The key that asked for this may not make such a key any "
                                  "more. Nothing was saved.")
        records.append(record)
        _save_keystore(records)
    _record_event("key_minted", principal=record["id"])
    return {"id": record["id"], "name": record["name"],
            "scopes": record["scopes"], "can_chat": can_chat(record["scopes"]),
            "expires": record["expires"],
            "fs_access": record["fs_access"],
            "rag_roots": [_printable(p) for p in record["rag_roots"]],
            "owner_provider_keys": record["owner_provider_keys"], "key": key}


def _may_make(new: dict, by: str, records: list) -> bool:
    """Whether the key with the hash *by* is live in *records* and may make a key with the
    record *new*: one with the scope ``keys:admin`` only scopes it holds itself, an admin
    key also a reach to the disk, folders of its own and the owner's memory, and one that
    may use the owner's provider keys only when it may itself."""
    from localm import scopes as S
    maker = next((r for r in records if r.get("hash") == by), None)
    if maker is None or not _is_live(maker):
        return False
    held = set(maker.get("scopes", []))
    if not all(S.grants(held, s) for s in [S.KEYS_ADMIN, *new["scopes"]]):
        return False
    if new["owner_provider_keys"] and maker.get("owner_provider_keys") is not True:
        return False
    return S.ADMIN in held or not (new["fs_access"] != "none" or new["rag_roots"]
                                   or new["owner_provider_keys"] or "memory" in new)


def _is_live(record: dict) -> bool:
    expires = record.get("expires")
    return expires is None or time.time() <= float(expires)


def _is_live_admin(record: dict) -> bool:
    from localm import scopes as S
    return S.ADMIN in record.get("scopes", []) and _is_live(record)


def _edit_key(key_id: str, edit: Callable[[dict, list], None],
              problems: Optional[list], by: Optional[str] = None) -> Optional[dict]:
    """Change the record of the named key *key_id* with *edit*, which gets it and all
    records and may raise to change nothing. Returns the record, or None when there is
    no such key. PermissionError when *by*, the hash of the keystore key that asks (None:
    the owner), is not a live admin key any more. The copy of the scopes in the session
    store is corrected as well; when that fails, a sentence for the caller is appended to
    *problems*."""
    from localm.config import ensure_dirs
    from localm.storekit import store_lock
    ensure_dirs()
    with _KEYSTORE_LOCK, store_lock(keystore_file()):
        records = _load_keystore_for_write()
        if by is not None and not any(r.get("hash") == by and _is_live_admin(r) for r in records):
            raise PermissionError("Only the owner or an admin key can change what another "
                                  "key may do.")
        target = next((r for r in records if r.get("id") == key_id), None)
        if target is None:
            return None
        before = dict(target)
        edit(target, records)
        if target != before:
            _save_keystore(records)
        # Under the keystore lock: the copies follow the order of the changes.
        copied = _session_store().set_scopes_by_key_hash(
            target.get("hash"), set(target.get("scopes", [])))
    if target != before:
        _record_event("key_changed", principal=key_id)
        _credentials_changed(notify=False)
    if copied is None:
        logger.warning("key %s was changed, but the copies of its scopes in the "
                       "session store were not", key_id)
        if problems is not None:
            problems.append("The change counts now, but a note of it for browsers that are "
                            "signed in with this key could not be saved. It only matters if "
                            "you go back to an older version of LocaLM.")
    return target


def set_key_chat(key_id: str, allowed: bool, problems: Optional[list] = None,
                 by: Optional[str] = None) -> Optional[dict]:
    """Give the named key *key_id* the scope ``chat``, or take it away; nothing else
    in its record changes. Returns ``{"id", "scopes", "can_chat"}``, or None when
    there is no such key.

    Counts for the key and for the browsers signed in with it from their next
    request on; a reply that is being written is finished. *problems*, *by*: ``_edit_key``.

    The caller checks that the owner or an admin key asks. Raises ValueError when
    *allowed* is False for a key that may chat through its scope ``admin``, and
    ConfigUnreadable when the keystore cannot be read; nothing is written then."""
    from localm import scopes as S

    def edit(record: dict, _records: list) -> None:
        held = set(record.get("scopes", []))
        wanted = held | {S.CHAT} if allowed else held - {S.CHAT}
        if can_chat(wanted) != allowed:
            raise ValueError("This key has the scope admin, which allows everything, "
                             "chatting included. Remove the key instead.")
        if wanted != held:
            record["scopes"] = S.normalize(wanted)

    record = _edit_key(key_id, edit, problems, by)
    return record and {"id": key_id, "scopes": S.normalize(record.get("scopes", [])),
                       "can_chat": allowed}


class KeyChangeConflict(ValueError):
    """The change was made for a state the key is not in, or must not get into."""


class LastAdminKey(KeyChangeConflict):
    """The change would leave an install without an owner key no admin key, or only ones
    that expire."""


def change_key(key_id: str, *, name: Optional[str] = None, scopes: Optional[list] = None,
               scopes_before: Optional[list] = None, expires: Any = UNCHANGED,
               memory: Optional[str] = None, fs_access: Optional[str] = None,
               rag_roots: Optional[list] = None, rag_roots_before: Optional[list] = None,
               owner_provider_keys: Optional[bool] = None, allow_privileged: bool = False, plugin_scopes=(), last_admin_ok: bool = False,
               problems: Optional[list] = None, by: Optional[str] = None) -> Optional[dict]:
    """Change the name, the scopes, the expiry (epoch seconds, None for never), the
    *memory* ("own" or "owner", :func:`memory_of`), the reach to the files of this computer
    (*fs_access*, "none" or "host"), the folders for Knowledge (*rag_roots*, [] for the
    general rule) or the use of the owner's Claude and OpenAI keys (*owner_provider_keys*)
    of the named key *key_id*; what is not given stays. Returns ``{"id", "name", "scopes",
    "can_chat", "expires"}``, or None when there is no such key.

    Counts from the next request on, also in browsers signed in with the key. What runs
    under it ends when it lost a right other than ``chat`` or reaches less than before: its
    record counts that (:func:`cuts_at_start`).

    The caller checks that the owner or an admin key asks. Nothing is written on a
    ValueError (an empty name, a scope the key does not have yet and nobody knows, an
    expiry that is over, a *fs_access* or a folder that is none), on a PermissionError (a
    privileged scope the key does not have yet, without *allow_privileged*; the use of the
    owner's keys, when *by* may not use them itself), on :class:`LastAdminKey` (unless *last_admin_ok*),
    on :class:`KeyChangeConflict` when the key does not hold just *scopes_before* or has not
    just the folders *rag_roots_before* (when given), and on ConfigUnreadable. *problems*, *by*: ``_edit_key``."""
    from localm import scopes as S

    def admins(records: list) -> int:
        """2 when an admin key lasts, 1 when all live ones expire, 0 without one."""
        live = [r for r in records if _is_live_admin(r)]
        return 2 if any(r.get("expires") is None for r in live) else min(1, len(live))

    def edit(record: dict, records: list) -> None:
        had, before = admins(records), dict(record)
        if scopes_before is not None and set(scopes_before) != set(record.get("scopes", [])):
            raise KeyChangeConflict("What this key may do was changed meanwhile. Nothing was "
                                    "saved.")
        if rag_roots_before is not None and (
                norm_rag_roots(rag_roots_before) != norm_rag_roots(record.get("rag_roots"))):
            raise KeyChangeConflict("The folders of this key were changed meanwhile. Nothing was "
                                    "saved.")
        if name is not None:
            if not name.strip():
                raise ValueError("A key needs a name.")
            record["name"] = _checked_name(name)
        if scopes is not None:
            held = set(record.get("scopes", []))
            wanted = S.normalize(scopes)
            new = [s for s in wanted if s not in held]
            refusal = S.unknown_scope_refusal(new, plugin_scopes)
            if refusal:
                raise ValueError(refusal)
            privileged = [s for s in new if s in S.PRIVILEGED_SCOPES]
            if privileged and not allow_privileged:
                raise PermissionError(f"Refusing to grant privileged scope(s): {', '.join(privileged)}.")
            if set(wanted) != held:
                record["scopes"] = wanted
                if any(not S.grants(set(wanted), s) for s in held - {S.CHAT}):
                    record["cuts"] = _cuts(record) + 1
        if expires is not UNCHANGED:
            if expires is not None and not time.time() < expires < float("inf"):
                raise ValueError("The expiry must be in the future.")
            record["expires"] = expires
        if memory == "owner":
            record["memory"] = "owner"
        elif memory is not None:
            record.pop("memory", None)
        if fs_access is not None:
            if fs_access not in ("none", "host"):
                raise ValueError("The reach to the files of this computer is \"none\" or \"host\".")
            record["fs_access"] = fs_access
        if rag_roots is not None:
            if any(not isinstance(r, str) or not r.strip() or r != _printable(r) for r in rag_roots):
                raise ValueError("A folder for Knowledge is empty or holds a character that cannot "
                                 "be saved.")
            record["rag_roots"] = norm_rag_roots(rag_roots)
        if owner_provider_keys is not None:
            asker = next((r for r in records if by is not None and r.get("hash") == by), None)
            if owner_provider_keys and asker is not None and asker.get("owner_provider_keys") is not True:
                raise PermissionError("Only the owner, or an admin key that may use them itself, can "
                                      "let a key use the owner's Claude and OpenAI keys.")
            record["owner_provider_keys"] = owner_provider_keys
        if _reaches_less(before, record) and _cuts(record) == _cuts(before):
            record["cuts"] = _cuts(record) + 1
        if admins(records) < had and not last_admin_ok and not _owner_key_present():
            raise LastAdminKey("There is no owner key, and no other admin key lasts as long as "
                               "this one. Without it nobody could manage this LocaLM over the page.")

    record = _edit_key(key_id, edit, problems, by)
    return record and {"id": key_id, "name": _printable(str(record.get("name") or "")),
                       "scopes": S.normalize(record.get("scopes", [])),
                       "can_chat": can_chat(record.get("scopes", [])), "expires": record.get("expires")}


def _reaches_less(before: dict, now: dict) -> bool:
    """Whether a key with the record *now* reaches less of this computer's files, of the
    folders for Knowledge or of the owner's provider keys than with *before*. Other folders
    are less unless each it had is one of the new ones or lies in one; so is the general
    rule in place of folders of its own, and the other way round."""
    had, has = _grant_of(before), _grant_of(now)

    def kept(folder: str) -> bool:
        path = os.path.join(os.path.normcase(folder), "")
        return any(path.startswith(os.path.join(os.path.normcase(new), "")) for new in has.rag_roots)

    return (had.fs_access != "none" and has.fs_access == "none"
            or had.rag_roots != has.rag_roots and not (had.rag_roots and all(map(kept, had.rag_roots)))
            or before.get("owner_provider_keys") is True and now.get("owner_provider_keys") is not True)


def _cuts(record: dict) -> int:
    """How often the key of *record* lost a right through :func:`change_key`."""
    cuts = record.get("cuts")
    return cuts if type(cuts) is int else 0


def cuts_at_start(key_hash: Optional[str]) -> Optional[int]:
    """How often the keystore key with this sha256 *key_hash* had lost a right when the
    request being handled was admitted, else by now. What is started under a key keeps
    the number for :func:`key_hash_live_checked`. None for a key that is not found."""
    for admitted in (REQUEST_RECORD.get() or {}).values():
        cuts = getattr(admitted, "cuts", None)
        if cuts is not None and admitted[1] == key_hash:
            return cuts
    record = _live_record(key_hash)
    return None if record is None else _cuts(record)


def is_owner_identity(key_hash: Optional[str]) -> bool:
    """True when *key_hash* is the identity of the owner key in force
    (``_hash_key``, or the unsalted one a session or job from before the salted
    derivation carries)."""
    owner = get_api_key()
    if not owner or not key_hash:
        return False
    return (ct_equal(key_hash, _hash_key(owner))
            or ct_equal(key_hash, _legacy_owner_identity(owner)))


def keys_for(scope: str) -> dict:
    """``{sha256: key}`` of all named keys, each as ``list_keys`` has it with ``holds``:
    whether it holds *scope*, but not everything (ADMIN)."""
    from localm import scopes
    hashes = {r.get("id"): r.get("hash") for r in _load_keystore()}
    return {hashes.get(k["id"]): {**k, "holds": scopes.grants(set(k["scopes"]), scope) and scopes.ADMIN not in k["scopes"]}
            for k in list_keys()}


def key_hash_of(key_id: str) -> Optional[str]:
    """The sha256 stored for the named key *key_id*, or None when there is none."""
    return next((r.get("hash") for r in _load_keystore() if r.get("id") == key_id),
                None)


def _session_store():
    """The module that keeps the browser sessions."""
    from localm import sessions
    return sessions


def revoke_key(key_id: str, problems: Optional[list] = None) -> bool:
    """Delete a named key by id. Returns True if it existed. The revoke listeners
    (:func:`add_revoke_listener`) end its coder sessions and running jobs.

    Also drops any browser SESSIONS minted from that key, so revoking a key cuts
    off a paired device immediately instead of leaving its cookie session valid
    until expiry. (The cookie auth path also re-validates a scoped session's key on
    every request via key_hash_live, so this is belt-and-suspenders cleanup that
    keeps the session store tidy rather than the sole enforcement.)"""
    from localm.config import ensure_dirs
    from localm.storekit import store_lock
    ensure_dirs()
    with _KEYSTORE_LOCK, store_lock(keystore_file()):
        records = _load_keystore_for_write()
        target = next((r for r in records if r.get("id") == key_id), None)
        remaining = [r for r in records if r.get("id") != key_id]
        if len(remaining) == len(records):
            return False
        _save_keystore(remaining)
    _record_event("key_revoked", principal=key_id)
    try:
        drop_dead_own_keys()
    except Exception as e:
        logger.warning("key %s was revoked, but the Claude and OpenAI keys saved "
                       "for it could not be deleted (%s)", key_id, type(e).__name__)
        if problems is not None:
            problems.append("The key is revoked, but the Claude and OpenAI keys its "
                            "holder saved could not be deleted: "
                            f"{type(e).__name__}: {e}")
    revoked_hash = (target or {}).get("hash") or None
    _credentials_changed(revoked_hash, notify=revoked_hash is not None)
    if target and target.get("hash"):
        try:
            if _session_store().revoke_by_key_hash(target["hash"]) is None:
                # WARNING, not debug: an ADMIN-scoped session is exempt from
                # the cookie path's per-request key re-check (so an owner-key
                # roll cannot sign the owner out), so for an ADMIN-scoped DEVICE
                # key this cleanup IS the enforcement and a failed write leaves
                # its cookie working. The key itself is genuinely revoked either
                # way, which is what this function reports, so the residue is
                # named in a warning rather than failing the revoke.
                logger.warning(
                    "key %s was revoked, but its browser sessions could not be "
                    "dropped; an admin-scoped session for it may still be "
                    "usable until the session store is writable again", key_id)
        except Exception as e:
            logger.warning(
                "key %s was revoked, but dropping its browser sessions failed "
                "(%s); an admin-scoped session for it may still be usable",
                key_id, e)
    return True


def removal_leaves_no_key(*, clear_all: bool = False,
                          revoke_id: Optional[str] = None) -> bool:
    """True when the removal would leave no API key configured, returning the
    server to open mode: ``clear_all`` is ``clear_api_key()``, ``revoke_id`` is
    ``revoke_key(revoke_id)``. False while a non-empty LOCALM_API_KEY env var is
    set (it survives both). For a revoke, False while an owner key exists,
    another keystore record remains, *revoke_id* names no record, or the
    keystore is unreadable, which
    ``revoke_key`` refuses (ConfigUnreadable) without removing anything."""
    env = os.environ.get(ENV_VAR)
    if env and env.strip():
        return False
    if clear_all:
        return True
    if revoke_id is None or _owner_key_present():
        return False
    records, read_ok = _load_keystore_checked()
    if not read_ok:
        return False
    ids = [r.get("id") for r in records]
    return revoke_id in ids and all(i == revoke_id for i in ids)


def key_hash_live(key_hash: Optional[str]) -> bool:
    """True when a keystore key with this sha256 *key_hash* still exists AND has not
    expired. Used to tie a scoped-key browser session to its key's lifecycle: the
    cookie path checks this every request so revoking or expiring the underlying key
    also invalidates the session, mirroring verify()'s per-request check for a
    bearer. (Owner/ADMIN sessions are NOT gated on this - the owner key
    is not in the keystore, and an owner session is decoupled from the key VALUE so a
    key roll does not log the owner out.)"""
    if not key_hash:
        return False
    now = time.time()
    for r in _load_keystore():
        if r.get("hash") == key_hash:
            exp = r.get("expires")
            return not (exp is not None and now > float(exp))
    return False


def key_hash_live_checked(key_hash: Optional[str], cuts: Optional[int] = None) -> Optional[bool]:
    """:func:`key_hash_live`, or None when the keystore could not be read
    (``_load_keystore_checked`` read_ok False), so a caller can tell "the key is
    gone" from "could not look". With *cuts*, the :func:`cuts_at_start` of something
    started under the key, also False when the key lost a right since."""
    if not key_hash:
        return False
    records, read_ok = _load_keystore_checked()
    if not read_ok:
        return None
    now = time.time()
    for r in records:
        if r.get("hash") == key_hash:
            exp = r.get("expires")
            return (not (exp is not None and now > float(exp))
                    and (cuts is None or _cuts(r) <= cuts))
    return False


def memory_of(key_hash: Optional[str], *, chosen: bool = True) -> Optional[str]:
    """Whose chat memory the key with this hash uses: its own (*key_hash*), or the owner's
    (None) for no key, a key with ADMIN and one that was set to the owner's (without
    *chosen* that setting is passed over). A key that cannot be read has its own."""
    from localm import scopes as S
    record = next((r for r in _load_keystore() if r.get("hash") == key_hash), {}) if key_hash else {}
    owners = key_hash is None or (chosen and record.get("memory") == "owner") or S.ADMIN in record.get("scopes", [])
    return None if owners else key_hash


def scopes_for_key_hash(key_hash: Optional[str]) -> Optional[set]:
    """The scopes a LIVE keystore key with this sha256 *key_hash* grants, or None.

    The by-hash sibling of ``verify()``: same liveness rules (a missing or expired
    record grants nothing), but keyed on the stored digest rather than a presented
    secret, so a background path that only ever recorded a principal id can still
    ask what that principal is allowed to do. ``verify()`` cannot serve that - it
    needs the plaintext key, which is exactly what is never persisted.

    Returns None (not an empty set) when nothing matches, so "no such key" stays
    distinguishable from "a key that grants nothing". A caller making a privilege
    decision must treat None as DENY.

    Does NOT resolve the owner key: it is not a keystore entry, so a caller that
    cares about the owner must compare against ``get_api_key()`` itself. Nor is it
    a substitute for ``key_hash_live``: a caller wanting only liveness should keep
    asking that, and this adds the scope question on top."""
    if not key_hash:
        return None
    now = time.time()
    # _load_keystore() fails OPEN (returns [] on OSError/ValueError), so a
    # transient unreadable auth.json makes this return None - which the contract
    # above requires callers to read as DENY, and is why the return is Optional
    # rather than a bare set.
    for r in _load_keystore():
        if r.get("hash") == key_hash:
            exp = r.get("expires")
            if exp is not None and now > float(exp):
                return None
            return set(r.get("scopes", []))
    return None


def may_use_owner_provider_keys(key_hash: Optional[str]) -> bool:
    """True when a LIVE keystore key with this sha256 *key_hash* was created with
    the permission to use the owner's Claude and OpenAI keys. False for a key
    without it, a missing or expired key, an unreadable keystore, and None. Does
    not resolve the owner key: a caller asks ``is_owner_identity`` for that."""
    return (_live_record(key_hash) or {}).get("owner_provider_keys") is True


def _live_record(key_hash: Optional[str]) -> Optional[dict]:
    """The keystore record of the LIVE key with this sha256 *key_hash*, or None."""
    if not key_hash:
        return None
    now = time.time()
    for r in _load_keystore():
        if r.get("hash") == key_hash:
            exp = r.get("expires")
            return None if exp is not None and now > float(exp) else r
    return None


def live_key_id(key_hash: Optional[str]) -> Optional[str]:
    """The record id of the LIVE named key with this sha256 *key_hash*, or None."""
    return (_live_record(key_hash) or {}).get("id")


def _live_key_ids() -> Optional[set]:
    """The ids of every live named key, or None when the keystore cannot be read."""
    records, read_ok = _load_keystore_checked()
    if not read_ok:
        return None
    now = time.time()
    return {r.get("id") for r in records
            if r.get("expires") is None or now <= float(r["expires"])}


def drop_dead_own_keys() -> int:
    """Delete the saved keys of revoked or expired LocaLM keys; returns how many
    entries went. Raises as ``model_source_credentials.drop_own_credentials``."""
    from localm import model_source_credentials
    return model_source_credentials.drop_own_credentials(_live_key_ids)


def rag_roots_for_key_hash(key_hash: Optional[str]) -> Optional[list]:
    """The per-key RAG folder allowlist of the LIVE keystore key with this sha256
    *key_hash*: its normalised ``rag_roots``, ``[]`` when it has none, or None
    when no live key matches (missing, expired, or an unreadable keystore). Same
    liveness rules as ``scopes_for_key_hash``; does not resolve the owner key."""
    if not key_hash:
        return None
    now = time.time()
    for r in _load_keystore():
        if r.get("hash") == key_hash:
            exp = r.get("expires")
            if exp is not None and now > float(exp):
                return None
            return norm_rag_roots(r.get("rag_roots", []))
    return None


def _keystore_configured() -> bool:
    """True when the scoped keystore should count as 'auth in effect'.

    A present-but-UNPARSEABLE or unreadable auth.json counts as configured, so a
    transient corruption fails CLOSED (every request still needs a key, and the
    damaged store verifies none, so access is locked) instead of silently
    dropping to open mode and exposing a scoped-keys-only install. A genuinely
    absent or empty (``[]``) keystore is NOT configured (a fresh or cleared
    install runs open, matching _load_keystore()'s empty result).
    """
    path = keystore_file()
    try:
        raw = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return False                       # absent -> no scoped keys
    except (OSError, UnicodeDecodeError):
        return True                        # exists but unreadable -> fail closed
    try:
        data = json.loads(raw)
    except (ValueError, RecursionError):
        return True                        # exists but corrupt -> fail closed
    return bool(data) if isinstance(data, list) else True


# One-shot latch for the empty-auth.key notice (see _owner_key_present). This runs
# on EVERY request via any_key_configured() -> require_auth, so an unthrottled
# warning would put one line per request in the log for a persistent state.
_empty_owner_key_warned = False
# The message logged for the current downgrade, or None when none is in effect.
# Read by owner_key_downgrade_warning().
_empty_owner_key_downgrade_message: Optional[str] = None


def _owner_key_present() -> bool:
    """True when an owner key is in effect: the LOCALM_API_KEY env var is set, OR
    the auth.key file exists AND is not readably empty.

    A present-but-UNREADABLE file counts as present so auth stays IN EFFECT (fail
    CLOSED) instead of silently dropping to open/keyless mode when a read glitch
    (a transient AV/indexer lock, or a persistent permissions/profile change)
    makes auth.key unreadable to the running process. Only a genuinely ABSENT
    file, or one we can READ and see holds no key, is "no owner key" -> open by
    design.

    That empty-means-no-key split is what _keystore_configured already does for
    the identical question (absent or empty ``[]`` -> not configured; unreadable
    or corrupt -> fail closed), and what get_api_key()/set_api_key() already do
    for an empty value. Fail-closed is for "we cannot TELL whether a key exists";
    a readable empty file is not that case - we can tell, and the answer is no.
    Treating it as a key would put auth in effect with nothing for verify() to
    match, 401ing every request and locking the owner out of their own server
    with no way back (POST /v1/keys needs auth, and keys.py's loopback auto-seed
    only fires when the server was_open). localm itself never writes one -
    set_api_key('') unlinks instead - so an empty file is always an anomaly, and
    it is surfaced once rather than silently changing the server's security
    posture.
    Distinct from get_api_key(), which returns the key VALUE (or None when it
    cannot be read): when the file is present but unreadable this returns True
    (auth in effect) while verify() matches nothing, so every request is rejected
    (401 / locked) rather than served open - the safe direction."""
    global _empty_owner_key_warned, _empty_owner_key_downgrade_message
    env = os.environ.get(ENV_VAR)
    if env and env.strip():
        return True
    status, text, _err = _read_owner_key_file()
    if status == _KEY_ABSENT:
        # Re-arm: the empty-file anomaly this latch tracks no longer holds once
        # the file is gone, and a later empty file is a fresh occurrence.
        _empty_owner_key_warned = False
        _empty_owner_key_downgrade_message = None
        return False                       # genuinely absent -> open by design
    if status == _KEY_UNREADABLE:
        # Present but we cannot read or decode it (a permission/profile change, a
        # parent-directory problem, a directory in its place, undecodable bytes):
        # we cannot tell whether a key exists, so fail CLOSED. Surfaced by
        # _read_key_file's own warning on the value path. Re-arm here too: auth
        # is back in effect, so a stale "server runs in OPEN mode" notice would
        # contradict this function's own return value.
        _empty_owner_key_warned = False
        _empty_owner_key_downgrade_message = None
        return True
    if _key_text_or_none(text) is not None:
        # Re-arm the notice: a server that later drops KEYED -> OPEN (the file is
        # truncated while running) must say so again, or the second downgrade
        # would be the silent one.
        _empty_owner_key_warned = False
        _empty_owner_key_downgrade_message = None
        return True
    if not _empty_owner_key_warned:
        _empty_owner_key_warned = True
        _empty_owner_key_downgrade_message = (
            f"owner key file {key_file()} exists but holds no key; treating it "
            f"as NO key, so the server runs in OPEN (keyless) mode - set a key "
            f"(the launcher, `localm key set`, or LOCALM_API_KEY) or delete the "
            f"file")
        logger.warning(_empty_owner_key_downgrade_message)
    return False


def owner_key_downgrade_warning() -> Optional[str]:
    """The current empty-owner-key-file downgrade notice, or None when no such
    downgrade is in effect. Reflects _owner_key_present()'s latch; calling this
    does not itself read the key file."""
    return _empty_owner_key_downgrade_message


def any_key_configured() -> bool:
    """True when auth is in effect: an owner key (env, or an auth.key file holding
    one - see _owner_key_present) OR a configured scoped keystore. When this is
    False the server runs open (unless require_auth_enabled()). A corrupt/
    unreadable keystore, and a present-but-unreadable owner key, both count as
    configured so they fail CLOSED rather than silently open: a keyed install must
    not lose its auth to a damaged or unreadable credential file. A credential
    file we CAN read and which holds no key (an empty auth.key, an empty ``[]``
    keystore) is not that case - it means exactly what it says, no key."""
    return _owner_key_present() or _keystore_configured()


# Throttle for last-used stamping: verify() runs on EVERY request, so it must not
# rewrite the keystore each time. Stamp a key's last_used at most once per this many
# seconds (per process), tracked in memory so the hot path stays lock-free until a
# write is actually due.
_LAST_USED_THROTTLE_S = 300
_last_used_writes: dict = {}
_LAST_USED_LOCK = threading.Lock()


def _touch_last_used(key_hash: str) -> None:
    """Best-effort: stamp a just-verified key's last_used (throttled). Never raises -
    a usage timestamp is non-essential and must not break verification."""
    if not key_hash:
        return
    now = time.monotonic()
    with _LAST_USED_LOCK:
        # Use dict-ABSENCE (not a 0.0 sentinel) for "never stamped this process":
        # time.monotonic()'s epoch is platform-defined and is seconds-since-boot
        # on Linux, so on a freshly-booted machine `now` can be < the throttle
        # window and `now - 0.0` would wrongly throttle the very FIRST stamp,
        # leaving last_used None until 5 min of uptime had passed.
        prev = _last_used_writes.get(key_hash)
        if prev is not None and now - prev < _LAST_USED_THROTTLE_S:
            return
        _last_used_writes[key_hash] = now
    try:
        from localm.config import ensure_dirs
        from localm.storekit import BEST_EFFORT_LOCK_TIMEOUT, store_lock
        ensure_dirs()
        with _KEYSTORE_LOCK, store_lock(keystore_file(), timeout=BEST_EFFORT_LOCK_TIMEOUT):
            records = _load_keystore_for_write()
            for r in records:
                # Plain == is fine here (not constant-time): the key is ALREADY
                # verified; this only locates its row to stamp, not authenticating.
                if r.get("hash") == key_hash:
                    r["last_used"] = time.time()
                    _save_keystore(records)
                    break
    except Exception as e:
        # Best-effort: a usage stamp must never break auth. The failure is
        # logged at debug level rather than swallowed by a bare pass.
        logger.debug("last_used stamp failed (non-fatal): %s", e)


class KeyGrant(NamedTuple):
    """What a presented key may do. *fs_access* is the host filesystem access
    level; *rag_roots* is the per-key folder limit, empty for no limit of the
    key's own. An ADMIN key has ``"host"`` and no limit. *cuts* is how often the key
    lost a right."""

    scopes: set
    fs_access: str
    rag_roots: list
    cuts: int = 0


def verify(presented: Optional[str], *, record_use: bool = True) -> Optional[set]:
    """The scopes of :func:`key_grant`, or None if the token matches nothing."""
    grant = key_grant(presented, record_use=record_use)
    return None if grant is None else grant.scopes


def key_grant(presented: Optional[str], *, record_use: bool = True) -> Optional[KeyGrant]:
    """Resolve a presented bearer token to what it grants, or None if it matches
    nothing. The owner key grants ADMIN (every scope). Scopes, filesystem access
    and folder limit all come from one read of the keystore, so a caller that
    needs more than the scopes asks here and never reads the key a second time.

    *record_use* stamps the key's last_used. Pass False for a check made by the
    key's own minter (not a device presenting it), so the key does not show as
    used before any device has used it."""
    if not presented or not presented.strip():
        return None
    from localm import scopes as S
    presented = presented.strip()
    owner = get_api_key()
    if ct_equal(presented, owner):
        return KeyGrant({S.ADMIN}, "host", [])
    rec = _find_keystore_record(presented, _load_keystore())
    if rec is None:
        return None
    exp = rec.get("expires")
    if exp is not None and time.time() > float(exp):
        return None               # matched a real key, but it has expired
    if not rec.get("alg"):
        # Legacy row: it verified on the cheap path. Record that now so the
        # construction is declared rather than assumed on every later verify.
        _mark_record_alg(rec.get("id"), _ALG_FAST)
    if record_use:
        _touch_last_used(str(rec.get("hash", "")))
    return _grant_of(rec)


def _grant_of(rec: dict) -> KeyGrant:
    from localm import scopes as S
    held = set(rec.get("scopes", []))
    if S.ADMIN in held:
        return KeyGrant(held, "host", [], _cuts(rec))
    return KeyGrant(held, norm_fs_access(rec.get("fs_access", "none")),
                    norm_rag_roots(rec.get("rag_roots", [])), _cuts(rec))


def grant_for_key_hash(key_hash: Optional[str]) -> Optional[KeyGrant]:
    """What the LIVE keystore key with this sha256 *key_hash* may do now, or None. Same
    rules as ``scopes_for_key_hash``."""
    rec = _live_record(key_hash)
    return None if rec is None else _grant_of(rec)
