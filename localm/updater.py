# SPDX-License-Identifier: AGPL-3.0-or-later
"""Self-updater: check the localm proxy for a newer release and (on explicit user
action ONLY) apply it.

Checking is automatic (a quiet startup check + a manual button/command); APPLYING is
never automatic - it runs only from ``localm update`` (confirmed) or the GUI "Update
now" button. This module checks, lists, downloads and verifies a release; the
install itself is the program the build ships (``localm.updater_handoff``,
``localm.update_mechanism``). It also restores the backup an update by an older
localm left (:func:`rollback_last`).
"""

from __future__ import annotations

import contextlib
import json as _json
import shutil
import sys
import time
import uuid
from pathlib import Path
from typing import Optional

from localm import _version

# ---------------------------------------------------------------------------
#  Update signing trust
# ---------------------------------------------------------------------------
# Each release build.zip is signed by the keys of the trusted RELEASE set. The
# RECOVERY set never signs a build; its keys only sign a replacement key set.
# The release's `.sig` asset is a JSON envelope:
#
#   {"format": "localm-update-sig/2",
#    "signatures": [{"key": "<public key hex>", "sig": "<base64 Ed25519 over the zip>"}],
#    "keyset": {"seq": 2, "release": {"threshold": 1, "keys": [...]},
#               "recovery": {"threshold": 2, "keys": [...]},
#               "signatures": [{"key": ..., "sig": <base64 over canonical_keyset_bytes()>}]}}
#
# "keyset" is optional. _verified_download() verifies the envelope BEFORE anything
# is extracted, and saves an accepted key set to <data dir>/updates/trust.json only
# after the whole update has verified.
_SIG_FORMAT = "localm-update-sig/2"
_SIG_MAX_CHARS = 4096
_TRUST_FILE = "trust.json"
_CHAIN_FILE = "trust-chain.json"

_PINNED_KEYSET: dict = {
    "seq": 1,
    "release": {
        "threshold": 1,
        "keys": [
            "4faca1439ff49ca9269580061f17d1847e079c35c82e8372b221bc3abba6db40",
        ],
    },
    "recovery": {
        "threshold": 2,
        "keys": [
            "d5357ae966ce0eecc687f40ca3a68b93c4d8e1c246b9af7006ee03905f5507ee",
            "090193021f42f8514b60676b38c0365034e3bf312d5f4946e1434e328f4a78e8",
            "1a9a3fc808a1e2ab207b71fd4b6eeb09860b5ef17281d6f13c73dcf66f73f334",
        ],
    },
}

# Public keys that must never be trusted again, in any role and from any source
# (built in, saved trust file, or a key set offered by a signature envelope).
_REVOKED_KEYS: frozenset = frozenset({
    "3501b23eb1ab6ec245b5e9d9c6a70b522ca89d6250d13060a9642ce1c8868ecf",
})

_HEX_DIGITS = frozenset("0123456789abcdef")


class _BadSignature(ValueError):
    """An envelope or key set that is structurally invalid."""


def _strict_json(text: str):
    """``json.loads`` that refuses duplicate object fields and NaN/Infinity."""
    def pairs(items):
        out = {}
        for k, v in items:
            if k in out:
                raise _BadSignature(f"duplicate field {k!r}")
            out[k] = v
        return out

    def constant(name):
        raise _BadSignature(f"{name} is not allowed")

    return _json.loads(text, object_pairs_hook=pairs, parse_constant=constant)


def _check_fields(obj, where: str, required: set, optional: frozenset = frozenset()) -> None:
    if not isinstance(obj, dict):
        raise _BadSignature(f"{where} is not an object")
    missing = required - obj.keys()
    if missing:
        raise _BadSignature(f"{where} lacks {', '.join(sorted(missing))}")
    extra = obj.keys() - required - optional
    if extra:
        raise _BadSignature(f"{where} has unknown field(s) {', '.join(sorted(map(str, extra)))}")


def _is_int(v) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _public_key(hexkey):
    """The Ed25519 public key for a 64-character lowercase hex string."""
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
    if not (isinstance(hexkey, str) and len(hexkey) == 64 and set(hexkey) <= _HEX_DIGITS):
        raise _BadSignature(f"{str(hexkey)[:20]!r} is not a 64-character lowercase hex key")
    try:
        return Ed25519PublicKey.from_public_bytes(bytes.fromhex(hexkey))
    except ValueError:
        raise _BadSignature(f"{hexkey[:16]}... is not an Ed25519 public key") from None


def _parse_role(obj, where: str, min_threshold: int) -> dict:
    _check_fields(obj, where, {"threshold", "keys"})
    threshold, keys = obj["threshold"], obj["keys"]
    if not _is_int(threshold) or threshold < min_threshold:
        raise _BadSignature(f"{where} threshold must be an integer of at least {min_threshold}")
    if not isinstance(keys, list) or not keys:
        raise _BadSignature(f"{where} keys must be a non-empty list")
    for k in keys:
        _public_key(k)
        if k in _REVOKED_KEYS:
            raise _BadSignature(f"{where} contains the revoked key {k[:8]}")
    if len(set(keys)) != len(keys):
        raise _BadSignature(f"{where} keys are not distinct")
    if len(keys) < threshold:
        raise _BadSignature(f"{where} has fewer keys than its threshold")
    return {"threshold": threshold, "keys": list(keys)}


def _parse_signatures(obj, where: str) -> list:
    """Validated ``[{"key", "sig"}]`` entries; a "sig" must be base64 of 64 bytes."""
    import base64
    if not isinstance(obj, list):
        raise _BadSignature(f"{where} is not a list")
    out = []
    for entry in obj:
        _check_fields(entry, f"an entry of {where}", {"key", "sig"})
        if not isinstance(entry["key"], str) or not isinstance(entry["sig"], str):
            raise _BadSignature(f"an entry of {where} is not a pair of strings")
        try:
            raw = base64.b64decode(entry["sig"], validate=True)
        except ValueError:
            raise _BadSignature(f"a signature in {where} is not valid base64") from None
        if len(raw) != 64:
            raise _BadSignature(f"a signature in {where} is not 64 bytes")
        out.append({"key": entry["key"], "sig": entry["sig"]})
    return out


def _parse_keyset(obj, *, signed: bool) -> dict:
    """Validate a key set: ``seq`` >= 1, release threshold >= 1, recovery threshold
    >= 2, keys distinct valid Ed25519 hex, no key in both roles. *signed* requires
    (and keeps) its "signatures" list. Raises _BadSignature."""
    _check_fields(obj, "the key set",
                  {"seq", "release", "recovery"} | ({"signatures"} if signed else set()))
    if not _is_int(obj["seq"]) or obj["seq"] < 1:
        raise _BadSignature("the key set seq must be a positive integer")
    ks = {
        "seq": obj["seq"],
        "release": _parse_role(obj["release"], "the release set", 1),
        "recovery": _parse_role(obj["recovery"], "the recovery set", 2),
    }
    if set(ks["release"]["keys"]) & set(ks["recovery"]["keys"]):
        raise _BadSignature("a key is in both the release and the recovery set")
    if signed:
        ks["signatures"] = _parse_signatures(obj["signatures"], "the key set signatures")
    return ks


def canonical_keyset_bytes(keyset: dict) -> bytes:
    """The bytes recovery keys sign for *keyset*: its seq, release and recovery
    fields (never its signatures) as compact JSON with sorted keys."""
    body = {k: keyset[k] for k in ("seq", "release", "recovery")}
    return _json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _count_signers(signatures: list, trusted_keys: list, message: bytes) -> int:
    """How many DISTINCT keys of *trusted_keys* validly signed *message*. Unknown
    keys, repeats and invalid signatures add nothing."""
    import base64

    from cryptography.exceptions import InvalidSignature
    trusted, valid = set(trusted_keys), set()
    for entry in signatures:
        key = entry["key"]
        if key not in trusted or key in valid:
            continue
        try:
            _public_key(key).verify(base64.b64decode(entry["sig"]), message)
        except InvalidSignature:
            continue
        valid.add(key)
    return len(valid)


def _trust_path() -> Path:
    return _updates_dir(create=False) / _TRUST_FILE


def _chain_path() -> Path:
    return _updates_dir(create=False) / _CHAIN_FILE


def _read_chain() -> list:
    """The signed key sets saved in the data dir's chain file (``[]`` when there
    is none). Raises :class:`~localm.bugreport.LocalmError` naming the file when
    it cannot be read or does not validate."""
    from localm.bugreport import LocalmError
    path = _chain_path()
    try:
        raw = path.read_bytes()
    except FileNotFoundError:
        return []
    except OSError as e:
        raise LocalmError("the saved update signing keys could not be read",
                          reason=f"{path}: {e}") from None
    try:
        obj = _strict_json(raw.decode("utf-8"))
        _check_fields(obj, "the key set chain", {"keysets"})
        if not isinstance(obj["keysets"], list):
            raise _BadSignature("the key set chain keysets is not a list")
        return [_parse_keyset(k, signed=True) for k in obj["keysets"]]
    except (ValueError, RecursionError) as e:
        raise LocalmError(
            "the saved update signing keys are corrupt",
            reason=f"{path}: {e}. Restore that file, or reinstall localm") from None


def _chains_to(pinned: dict, saved: dict, chain: list) -> bool:
    """Whether *saved* is reached from *pinned* through key sets of *chain* (and
    *saved* itself), each with a higher seq than the one before and signed by at
    least the recovery threshold of distinct recovery keys of the one before."""
    current = pinned
    for ks in sorted(chain + [saved], key=lambda k: k["seq"]):
        if ks["seq"] <= current["seq"]:
            continue
        recovery = current["recovery"]
        if _count_signers(ks["signatures"], recovery["keys"],
                          canonical_keyset_bytes(ks)) >= recovery["threshold"]:
            current = ks
    return canonical_keyset_bytes(current) == canonical_keyset_bytes(saved)


def _load_trusted() -> dict:
    """The trusted key set: the one saved in the data dir when its seq is higher
    than the pinned one's, else the pinned one. A saved set with a higher seq is
    trusted only when it chains to the pinned set (:func:`_chains_to`, through the
    sets in the chain file). A saved file that cannot be read, does not validate,
    has the pinned seq with different keys, or does not chain to the pinned set
    raises :class:`~localm.bugreport.LocalmError` naming the file; it is never
    replaced by the pinned set."""
    from localm.bugreport import LocalmError
    pinned = _parse_keyset(_PINNED_KEYSET, signed="signatures" in _PINNED_KEYSET)
    path = _trust_path()
    try:
        raw = path.read_bytes()
    except FileNotFoundError:
        return pinned
    except OSError as e:
        raise LocalmError("the saved update signing keys could not be read",
                          reason=f"{path}: {e}") from None
    try:
        saved = _parse_keyset(_strict_json(raw.decode("utf-8")), signed=True)
    except (ValueError, RecursionError) as e:
        raise LocalmError(
            "the saved update signing keys are corrupt",
            reason=f"{path}: {e}. Restore that file, or reinstall localm") from None
    if saved["seq"] == pinned["seq"] and (
            canonical_keyset_bytes(saved) != canonical_keyset_bytes(pinned)):
        raise LocalmError(
            "the saved update signing keys conflict with the built-in ones",
            reason=f"{path}: key set {saved['seq']} differs from the built-in key set "
                   f"{pinned['seq']}. Restore that file, or reinstall localm")
    if saved["seq"] <= pinned["seq"]:
        return pinned
    chain = _read_chain()
    if not _chains_to(pinned, saved, chain):
        raise LocalmError(
            "the saved update signing keys are not signed by the built-in recovery keys",
            reason=f"{path}: key set {saved['seq']} does not chain to the built-in key set "
                   f"{pinned['seq']} (through {_chain_path()}). Restore that file, or "
                   "reinstall localm")
    return saved


def _write_json_atomic(path: Path, obj) -> None:
    """Atomically write *obj* as JSON to *path*: it holds all of it, or what it
    held before. A swap another program refuses for a moment (a virus scanner on
    Windows) is tried again for one second. Raises OSError."""
    import os
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(_json.dumps(obj, indent=2, sort_keys=True) + "\n")
            f.flush()
            os.fsync(f.fileno())
        for attempt in range(20):
            try:
                os.replace(tmp, path)
                return
            except PermissionError:
                if attempt == 19:
                    raise
                time.sleep(0.05)
    except OSError:
        with contextlib.suppress(OSError):
            tmp.unlink()
        raise


def _save_keyset(keyset: dict) -> None:
    """Atomically write the signed *keyset* to the data dir's trust file, after
    adding it, and the signed set the trust file held before, to the chain file
    (:func:`_read_chain`) that :func:`_load_trusted` verifies it through. Raises
    :class:`~localm.bugreport.LocalmError` when a write fails or the existing
    chain file does not validate."""
    from localm.bugreport import LocalmError
    path = _updates_dir() / _TRUST_FILE
    chain = _read_chain()
    try:
        previous = [_parse_keyset(_strict_json(path.read_text(encoding="utf-8")),
                                  signed=True)]
    except (OSError, ValueError, RecursionError):
        previous = []
    kept: dict = {}
    for ks in chain + previous + [keyset]:
        if "signatures" in ks:
            kept[canonical_keyset_bytes(ks)] = {
                **{k: ks[k] for k in ("seq", "release", "recovery")},
                "signatures": ks["signatures"]}
    try:
        _write_json_atomic(path.with_name(_CHAIN_FILE),
                           {"keysets": sorted(kept.values(), key=lambda k: k["seq"])})
        _write_json_atomic(path, keyset)
    except OSError as e:
        raise LocalmError("could not save the update's new signing keys",
                          reason=f"{path}: {e}") from None


def verify_signature(data: bytes, signature, *, trusted: Optional[dict] = None):
    """Verify the signature envelope *signature* (the release's ``.sig`` text)
    over the build bytes *data*. Fails closed: every error raises.

    *trusted* is the key set to verify against; ``None`` loads it with
    :func:`_load_trusted`. An envelope "keyset" with a higher seq replaces it
    only when signed by at least the trusted recovery threshold of distinct
    trusted recovery keys; an equal seq must match it exactly; a lower seq is
    refused. The build then needs valid signatures from at least the release
    threshold of distinct keys of the (possibly replaced) release set.

    Returns the accepted replacement key set (with its signatures), or None when
    the envelope does not replace the trusted one. Never writes anything; the
    caller saves a returned key set with :func:`_save_keyset`.

    Raises :class:`~localm.bugreport.LocalmError` on a refusal, and
    ``ImportError`` when ``cryptography`` is not installed."""
    from localm.bugreport import LocalmError

    def refuse(reason):
        return LocalmError("refusing to apply the update: its signature does not verify",
                           reason=reason)

    if not isinstance(signature, str) or not signature.strip():
        raise LocalmError("refusing to apply an unsigned update",
                          reason="the release includes no signature")
    if len(signature) > _SIG_MAX_CHARS:
        raise refuse(f"the signature is longer than {_SIG_MAX_CHARS} characters")
    trusted = _load_trusted() if trusted is None else _parse_keyset(
        {k: trusted[k] for k in ("seq", "release", "recovery")}, signed=False)
    try:
        try:
            env = _strict_json(signature)
        except _BadSignature:
            raise
        except (ValueError, RecursionError):
            raise _BadSignature(
                f"it is not a {_SIG_FORMAT} signature; a release signed for localm "
                "0.2.0 or earlier is not accepted") from None
        _check_fields(env, "the signature", {"format", "signatures"}, frozenset({"keyset"}))
        if env["format"] != _SIG_FORMAT:
            raise _BadSignature(f"unsupported signature format {str(env['format'])[:40]!r}")
        build_sigs = _parse_signatures(env["signatures"], "the build signatures")
        offered = _parse_keyset(env["keyset"], signed=True) if "keyset" in env else None
    except _BadSignature as e:
        raise refuse(str(e)) from None

    effective, accepted = trusted, None
    if offered is not None:
        if offered["seq"] < trusted["seq"]:
            raise refuse(f"it carries key set {offered['seq']}, older than the trusted "
                         f"key set {trusted['seq']}")
        if offered["seq"] == trusted["seq"]:
            if canonical_keyset_bytes(offered) != canonical_keyset_bytes(trusted):
                raise refuse(f"it carries a different key set {offered['seq']} than the "
                             "trusted one")
        else:
            recovery = trusted["recovery"]
            if _count_signers(offered["signatures"], recovery["keys"],
                              canonical_keyset_bytes(offered)) < recovery["threshold"]:
                raise refuse(f"its new key set is not signed by {recovery['threshold']} "
                             "trusted recovery keys")
            effective = accepted = offered
    release = effective["release"]
    if _count_signers(build_sigs, release["keys"], data) < release["threshold"]:
        raise refuse("the build is not signed by a trusted release key; it may be "
                     "tampered with or signed with an unknown key")
    return accepted


# The oldest release signed by the current release key. Releases before it carry
# only signatures in a format this install does not accept.
_CURRENT_KEY_FLOOR = "0.3.0"


class UnverifiedBuild(Exception):
    """A selected build whose signature does not verify against the trusted key
    set, raised by :func:`_verified_download` before anything is extracted when the caller has
    not passed ``allow_unverified``. Carries the requested *version*, a
    user-facing *reason*, and the build's *sha256*, which the caller passes back as
    ``expect_sha256`` to install exactly that build after the user agreed."""

    def __init__(self, version: str, reason: str, sha256: str):
        super().__init__(f"the build of {version} is not verified: {reason}")
        self.version = version
        self.reason = reason
        self.sha256 = sha256


def assess_signature(data: bytes, signature) -> dict:
    """Verify *signature* over *data* with :func:`verify_signature`, but report a
    failure instead of raising it.

    Returns ``{"verified": True, "reason": None, "keyset": <replacement key set or
    None>}`` when it verifies, else ``{"verified": False, "reason": <user-facing
    text>, "keyset": None}``. The reason says the build is unsigned, or why its
    signature does not verify, or why the check could not run. Never raises for
    the signature itself."""
    from localm.bugreport import LocalmError
    if not isinstance(signature, str) or not signature.strip():
        return {"verified": False, "keyset": None,
                "reason": "the release has no signature, so nothing shows who built it"}
    try:
        return {"verified": True, "reason": None,
                "keyset": verify_signature(data, signature)}
    except ImportError:
        return {"verified": False, "keyset": None,
                "reason": "the signature could not be checked: the cryptography "
                          "package is not installed"}
    except LocalmError as e:
        return {"verified": False, "keyset": None,
                "reason": f"{e.reason or e.summary}. It may be signed with an unknown "
                          "or retired key, or altered after it was signed"}


def _check_selected_version(new_version: str, requested: str) -> None:
    """Raise unless the build's VERSION *new_version* is the *requested* release.

    A selected install may go to any version, older ones included, but only the
    one asked for: a build carrying a different VERSION is refused."""
    from localm.bugreport import LocalmError
    if not new_version:
        raise LocalmError(f"refusing to install {requested}: the build has no VERSION",
                          reason="cannot confirm it is the version you chose")
    if _version.normalize(new_version) != _version.normalize(requested):
        raise LocalmError(
            f"refusing to install the build served for {requested}: it is {new_version}",
            reason="the update server sent a different version than the one you chose")


def _refuse_downgrade(new_version: str) -> None:
    """Raise unless *new_version* is strictly newer than the running version,
    or when the running version cannot be read.

    The anti-rollback check: the signature proves authenticity, not freshness, and
    an OLD release's build.zip is still validly signed. This adds freshness."""
    from localm.bugreport import LocalmError
    current = _version.read_version()
    if not new_version:
        raise LocalmError("the update has no VERSION", reason="cannot confirm it is newer")
    if not _version._leading_digit(current):
        raise LocalmError(
            "cannot read the installed localm version",
            reason="without it an update cannot be confirmed as newer; choose the "
                   "version to install (Settings > System > Updates > Choose a version, "
                   "or 'localm update "
                   "--to <version>')")
    if not _version.is_newer(new_version, current):
        raise LocalmError(
            f"refusing to 'update' to {new_version}: not newer than the installed {current}",
            reason="anti-rollback blocked a downgrade or a replayed old build")


def endpoint() -> tuple:
    """(base_url, token) for the update channel: ``update_url``/``update_token`` if
    set, else the shared ``bugreport_upload_url``/``_token`` (one Worker hosts report
    + issues + update). (None, None) when not configured. Never raises."""
    try:
        from localm.config import load_config
        cfg = load_config()
        url = (cfg.get("update_url") or cfg.get("bugreport_upload_url") or "").strip() or None
        token = (cfg.get("update_token") or cfg.get("bugreport_upload_token") or "").strip() or None
        return url, token
    except Exception:
        return None, None


def available() -> bool:
    """True when an update endpoint is configured."""
    return endpoint()[0] is not None


def repo_root() -> Path:
    """The installed repo root (one level above the package dir)."""
    return Path(__file__).resolve().parents[1]


def is_site_packages_install(root=None) -> bool:
    """True when localm was pip-installed into a site-packages tree.

    An update replaces the release tree at :func:`repo_root`. For a pip
    install that root IS site-packages, shared with every other installed
    package, so the swap would write a release tree over unrelated packages and
    leave pip with no record of what is on disk. Such an install is updated
    with pip, not by localm.
    """
    import sysconfig
    target = Path(root or repo_root()).resolve()
    try:
        paths = sysconfig.get_paths()
    except Exception:
        return False
    for key in ("purelib", "platlib"):
        raw = paths.get(key)
        if not raw:
            continue
        try:
            if target == Path(raw).resolve():
                return True
        except OSError:
            continue
    return False


#: Set to "1" by the localm container image (``docker/Dockerfile``).
CONTAINER_IMAGE_ENV = "LOCALM_CONTAINER_IMAGE"

#: The ``stage`` of the LocalmError :func:`rollback_last` raises when a restore
#: failed partway.
ROLLBACK_INCOMPLETE = "rollback_incomplete"


def in_container_image() -> bool:
    """True when this localm runs from the localm container image
    (:data:`CONTAINER_IMAGE_ENV` is "1")."""
    import os
    return os.environ.get(CONTAINER_IMAGE_ENV, "").strip() == "1"


def refuse_in_container_image(what: str) -> None:
    """Raise LocalmError naming *what* ("update", "rollback", "repair") when
    :func:`in_container_image`; return otherwise."""
    if not in_container_image():
        return
    from localm.bugreport import LocalmError
    raise LocalmError(
        f"this localm runs from its container image, so no {what} was made: a change "
        "made inside a container is lost when the container is replaced",
        reason="pull the newer localm image and recreate the container instead; your "
               "models and settings stay in the /data volume")


def is_git_clone(root=None) -> bool:
    """True when the install at *root* (default the running one) is a git clone
    (a ``.git`` entry at its top level)."""
    return (Path(root or repo_root()) / ".git").exists()


def _prerelease_channel_enabled() -> bool:
    """Whether this install opted into the prerelease update channel
    (settings_schema.py's ``update_allow_prerelease``, admin_only, default
    False). Best-effort: an unreadable config falls back to stable-only."""
    try:
        from localm.config import load_config
        return bool(load_config().get("update_allow_prerelease", False))
    except Exception:
        return False


def _net_policy_allows_update_check() -> bool:
    """Whether the update check may reach the network: allowed whenever
    ``net_mode`` is not ``"off"``, or an admin explicitly exempted the update
    channel (settings_schema.py's ``update_ignore_net_policy``, admin_only,
    default False).

    Only the literal ``net_mode = off`` kill switch stops the check; "ask" and
    "allow" need no per-call confirmation here.

    Best-effort: an unreadable config resolves to blocked."""
    from localm.netpolicy import network_mode
    if network_mode() != "off":
        return True
    try:
        from localm.config import load_config
        return bool(load_config().get("update_ignore_net_policy", False))
    except Exception:
        return False


def check(*, opener=None) -> dict:
    """Ask the proxy for the latest release and compare to the running version.

    Returns ``{current, latest, newer, notes, published_at, asset}``. *latest* is
    None when there are no releases. Raises :class:`~localm.bugreport.LocalmError`
    when not configured, blocked by network policy, or the proxy fails - the
    caller decides whether to surface it (the manual command does) or swallow it
    (the startup check does).

    Network policy: gated on :func:`_net_policy_allows_update_check` BEFORE any
    request is built or attempted, so a blocked check never resolves DNS or
    opens a socket, and it RAISES rather than returning a dict.

    The request carries ``client=<running version>``; the proxy offers a request
    without it (a client from 0.3.1 or earlier) no release newer than its legacy
    ceiling. When the prerelease channel is opted into, it also carries
    ``channel=prerelease``; the PROXY (not this client) decides which single
    candidate release to return for that channel, and is_newer() below orders that
    one candidate against the running version."""
    from localm import _proxy
    from localm.bugreport import LocalmError
    base, token = endpoint()
    if not base:
        raise LocalmError("the updater is not configured",
                          reason="set bugreport_upload_url (or update_url) to enable it")
    if not _net_policy_allows_update_check():
        from localm import config
        raise LocalmError(config.net_off_lead("no update check was made"),
                          reason=config.NET_OFF_UPDATE_REMEDY,
                          stage="network_off",
                          hint=config.net_off_update_refusal("no update check was made"))
    import urllib.parse
    current = _version.read_version()
    query = {"client": current or "unknown"}
    if _prerelease_channel_enabled():
        query["channel"] = "prerelease"
    path = "/update?" + urllib.parse.urlencode(query)
    data = _proxy.request(base, path, token=token, opener=opener,
                          net_exempt=_net_policy_allows_update_check())
    latest = data.get("version") if isinstance(data, dict) else None
    newer = bool(latest) and _version.is_newer(latest, current)
    # Whether "not newer" means anything: is_newer() returns False both for a
    # genuine tie or older release and for a tag it could not parse as a version.
    comparable = (not latest) or _version.comparable(latest, current)
    return {
        "current": current,
        "latest": latest,
        "newer": newer,
        "comparable": comparable,
        "notes": (data.get("notes") or "") if isinstance(data, dict) else "",
        "published_at": data.get("published_at") if isinstance(data, dict) else None,
        "asset": data.get("asset") if isinstance(data, dict) else None,
        # The proxy serves the release's signature envelope text alongside the
        # asset; _verified_download() verifies the downloaded build with it.
        "signature": data.get("signature") if isinstance(data, dict) else None,
    }


# ---------------------- choosing a version to install ---------------------

def _selection_request(path: str, params: dict, *, opener=None) -> dict:
    """GET *path* with *params* on the update proxy, under the same configuration,
    network-policy and prerelease-channel rules as :func:`check`. A 404 means the
    proxy predates version selection and raises a LocalmError saying so."""
    import urllib.parse

    from localm import _proxy
    from localm.bugreport import LocalmError
    base, token = endpoint()
    if not base:
        raise LocalmError("the updater is not configured",
                          reason="set bugreport_upload_url (or update_url) to enable it")
    if not _net_policy_allows_update_check():
        from localm import config
        raise LocalmError(config.net_off_lead("no update check was made"),
                          reason=config.NET_OFF_UPDATE_REMEDY,
                          stage="network_off",
                          hint=config.net_off_update_refusal("no update check was made"))
    query = dict(params)
    if _prerelease_channel_enabled():
        query["channel"] = "prerelease"
    qs = urllib.parse.urlencode(query)
    try:
        data = _proxy.request(base, path + (f"?{qs}" if qs else ""), token=token,
                              opener=opener,
                              net_exempt=_net_policy_allows_update_check())
    except LocalmError as e:
        if str(e.reason).startswith("HTTP 404"):
            raise LocalmError(
                "the update server does not offer a choice of versions yet",
                reason="it needs the proxy version that serves /update/releases") from None
        raise
    if not isinstance(data, dict):
        raise LocalmError("the update server sent an unexpected reply", reason=str(data)[:200])
    return data


def _direction(version: str, current: str) -> str:
    """``"newer"``, ``"older"``, ``"same"`` or ``"unknown"`` (not comparable) for
    *version* relative to the running *current* version."""
    if not _version.comparable(version, current):
        return "unknown"
    if _version.is_newer(version, current):
        return "newer"
    if _version.is_newer(current, version):
        return "older"
    return "same"


def list_versions(*, opener=None) -> dict:
    """The releases a user can choose to install, newest first.

    Returns ``{current, releases}``; each release is ``{version, name,
    published_at, prerelease, notes, asset, signed, direction, installable,
    reason, warnings}``. ``direction`` is from :func:`_direction`. ``installable``
    is False only when the release has no build attached (``reason`` says so).
    ``warnings`` lists what the user should know before choosing it: a downgrade,
    a reinstall of the running version, an unrecognised version format, a release
    with no signature, or one from before ``_CURRENT_KEY_FLOOR`` (a signature
    format this version does not accept). The signature itself is checked when the build is installed, not
    here.

    Raises :class:`~localm.bugreport.LocalmError` like :func:`check`, and when the
    proxy has no version list."""
    data = _selection_request("/update/releases", {}, opener=opener)
    current = _version.read_version()
    out = []
    for rel in data.get("releases") or []:
        if not isinstance(rel, dict) or not isinstance(rel.get("version"), str):
            continue
        version = rel["version"]
        asset = rel.get("asset") if isinstance(rel.get("asset"), dict) else None
        signed = rel.get("signed") is True
        direction = _direction(version, current)
        warnings = []
        if direction == "older":
            warnings.append(f"older than the installed {current}: this is a downgrade")
        elif direction == "same":
            warnings.append("this is the installed version: it would be reinstalled")
        elif direction == "unknown":
            warnings.append("its version format is not recognised, so it cannot be "
                            "ordered against the installed one")
        pre_floor = (_version.comparable(version, _CURRENT_KEY_FLOOR)
                     and _version.is_newer(_CURRENT_KEY_FLOOR, version))
        if not signed:
            warnings.append("the release has no signature")
        elif pre_floor:
            warnings.append(f"released before {_CURRENT_KEY_FLOOR}: its signature is in a "
                            "format this version does not accept, so it will not verify")
        installable = bool(asset and asset.get("id"))
        out.append({
            "version": version, "name": rel.get("name"),
            "published_at": rel.get("published_at"),
            "prerelease": rel.get("prerelease") is True,
            "notes": str(rel.get("notes") or "")[:500],
            "asset": asset, "signed": signed, "direction": direction,
            "installable": installable,
            "reason": None if installable else "the release has no build attached",
            "warnings": warnings,
        })
    return {"current": current, "releases": out}


def fetch_release(version: str, *, opener=None) -> dict:
    """The proxy's meta for the release tagged *version* (with or without a leading
    ``v``): ``{version, notes, published_at, prerelease, asset, signature}``, the
    signature being the release's localm-update-sig/2 envelope when it has one.
    Raises :class:`~localm.bugreport.LocalmError` when there is no such release or
    the proxy answers with a different version than *version*, and like
    :func:`list_versions` otherwise."""
    from localm.bugreport import LocalmError
    want = str(version or "").strip()
    if not want:
        raise LocalmError("no version given", reason="name the version to install")
    data = _selection_request("/update/release", {"version": want}, opener=opener)
    if not data.get("found") or not data.get("version"):
        raise LocalmError(f"there is no release {want}",
                          reason="localm update --list shows the releases you can install")
    if _version.normalize(str(data["version"])) != _version.normalize(want):
        raise LocalmError(
            f"the update server answered {str(data['version'])[:40]} for {want}",
            reason="it sent a different release than the one you chose; nothing was installed")
    return {
        "version": data["version"],
        "notes": str(data.get("notes") or ""),
        "published_at": data.get("published_at"),
        "prerelease": data.get("prerelease") is True,
        "asset": data.get("asset") if isinstance(data.get("asset"), dict) else None,
        "signature": data.get("signature"),
    }


# ---------------------------- pyproject reading ---------------------------

def _read_toml(path: Path) -> dict:
    try:
        import tomllib
        with open(path, "rb") as f:
            return tomllib.load(f)
    except Exception:
        return {}


def setup_script() -> str:
    """The setup script of this platform: setup.bat on Windows, else setup.sh."""
    return "setup.bat" if sys.platform == "win32" else "setup.sh"


# ----------------------------- download ---------------------------------

def download(asset_id, dest, *, timeout: float = 120.0, opener=None) -> Path:
    """Stream the release asset (build zip) from the proxy to *dest*; return the path.

    Raises :class:`~localm.bugreport.LocalmError` on failure, and before any
    connection when network access is off and the update channel is not exempt
    (``update_ignore_net_policy``). *opener* is injectable for tests: it
    receives ``(url, headers, timeout, dest)`` and writes the file."""
    from localm.bugreport import LocalmError
    base, token = endpoint()
    if not base:
        raise LocalmError("the updater is not configured", reason="no update endpoint")
    try:
        aid = int(asset_id)
    except (TypeError, ValueError):
        raise LocalmError("bad asset id", reason=str(asset_id)) from None
    from localm.bugreport.transport import refuse_when_network_off
    refuse_when_network_off("the update was not downloaded",
                            exempt=_net_policy_allows_update_check(), update=True)
    url = base.rstrip("/") + f"/update/download?id={aid}"
    headers = {"User-Agent": "localm"}
    if token:
        headers["X-Localm-Token"] = token
    dest = Path(dest)
    if opener is not None:
        opener(url, headers, timeout, dest)
        return dest
    import urllib.error
    import urllib.parse
    import urllib.request
    # A code-update download stays on HTTPS end to end: a non-HTTPS endpoint is
    # refused, and so is a redirect that downgrades to http. Redirects that stay
    # https are followed. The signature is verified separately (_verified_download),
    # before the build is extracted.
    if urllib.parse.urlparse(url).scheme != "https":
        raise LocalmError("refusing a non-HTTPS update download",
                          reason="the update endpoint must be https")

    # verified_urlopen follows the 302 to the GitHub release CDN and verifies both
    # hops, native cert store first, certifi as fallback. The https-only-redirect
    # guard is http_ssl.HttpsOnlyRedirect, installed by default.
    from localm.http_ssl import RedirectDowngradeRefused, copy_bounded, verified_urlopen
    req = urllib.request.Request(url, headers=headers, method="GET")
    try:
        with verified_urlopen(req, timeout=timeout) as resp:
            if not (200 <= int(resp.status) < 300):
                raise LocalmError("the update download failed", reason=f"HTTP {resp.status}")
            dest.parent.mkdir(parents=True, exist_ok=True)
            with open(dest, "wb") as f:
                copy_bounded(resp, f)
    except urllib.error.HTTPError as e:
        raise LocalmError("the update download failed", reason=f"HTTP {e.code}") from None
    except RedirectDowngradeRefused as e:
        # Must stay ahead of the URLError clause below, which it subclasses.
        raise LocalmError("the update download tried to downgrade to http",
                          reason=str(getattr(e, "reason", e))) from None
    except (urllib.error.URLError, OSError) as e:
        raise LocalmError("could not download the update", reason=str(getattr(e, "reason", e))) from None
    return dest


# ------------------------- update data and lock --------------------------

def _updates_dir(*, create: bool = True) -> Path:
    """The data dir holding update scratch, the manifest, and the stable backup.

    ``create=False`` is for READ-ONLY probes (:func:`rollback_info`): a status poll
    must not bring an ``updates/`` tree into existence on an install that has never
    updated."""
    from localm.config import home_dir
    d = home_dir() / "updates"
    if create:
        d.mkdir(parents=True, exist_ok=True)
    return d


# Fallback-only threshold, used ONLY when a lock's holder PID could not be
# determined at all. Not the primary staleness signal - see _apply_lock_is_stale.
_APPLY_LOCK_STALE_S = 1800.0


def _lock_holder_pid(lock_dir: Path):
    """The PID recorded by whoever currently holds *lock_dir* (written by
    _apply_lock right after it acquires the lock), or None if unrecorded /
    unreadable - an older-format lock, or a crash in the gap between mkdir
    and the pid write."""
    try:
        return int((lock_dir / "pid").read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        return None


def _apply_lock_is_stale(lock_dir: Path) -> bool:
    """Whether *lock_dir* is an ORPHAN (its holder is gone) rather than a
    legitimately long-running apply.

    Primary signal: the PID _apply_lock recorded at acquisition. If
    instances.pid_alive() confirms it is dead, the lock is stale regardless of
    age. If the PID is alive, or pid_alive cannot tell (its own conservative
    default), the lock is NOT stale no matter how long it has been held.

    Fallback ONLY when no PID was recorded at all: age against
    _APPLY_LOCK_STALE_S."""
    from localm.instances import pid_alive
    pid = _lock_holder_pid(lock_dir)
    if pid is not None:
        return not pid_alive(pid)
    try:
        age = time.time() - lock_dir.stat().st_mtime
    except OSError:
        return True   # cannot even stat it -> treat as gone, do not block forever
    return age >= _APPLY_LOCK_STALE_S


@contextlib.contextmanager
def _apply_lock(what: str = "update"):
    """Cross-process, cross-thread single-flight guard for :func:`rollback_last`
    and the other callers that change the install tree (``updater_parts.repair``). ``mkdir`` is
    atomic, so two concurrent callers - two browser tabs' ``POST
    /api/update/apply`` (both landing in the SAME process via
    ``asyncio.to_thread``), or the CLI racing a live server in a SEPARATE
    process - cannot both proceed past this point.

    The SECOND caller fails FAST with a refusal rather than blocking. A lock
    whose holder is confirmed gone (see :func:`_apply_lock_is_stale`) is
    reclaimed."""
    import os
    lock_dir = _updates_dir() / "apply.lock"
    try:
        lock_dir.mkdir()
    except FileExistsError:
        if _apply_lock_is_stale(lock_dir):
            # Reclaim an orphaned lock. Losing the race to reclaim it makes our own
            # mkdir below raise FileExistsError again, reported like a live lock.
            with contextlib.suppress(OSError):
                shutil.rmtree(lock_dir)
        try:
            lock_dir.mkdir()
        except FileExistsError:
            from localm.bugreport import LocalmError
            raise LocalmError(
                f"another {what} is already being applied",
                reason="wait for it to finish, then try again") from None
    # Record who holds it, for a future caller's staleness check. Best-effort: a
    # failed write means the next check falls back to age.
    try:
        (lock_dir / "pid").write_text(str(os.getpid()), encoding="utf-8")
    except OSError:
        pass
    try:
        yield
    finally:
        with contextlib.suppress(OSError):
            shutil.rmtree(lock_dir)


# Data dir entries an older build may read without the fields a newer one added,
# and write back without them.
_DOWNGRADE_DATA = ("config.json", "registry.json", "checkpoints", "memory", "plugins",
                   "coder-hook-trust.json", "auth.json", "auth.kdf.json",
                   "sessions.json", "jobs", "rag")


def _limited_originals(home: Path) -> list:
    """The files among ``_DOWNGRADE_DATA`` in *home* that are limited to the
    current user, or whose permissions cannot be read (``is_owner_only``)."""
    from localm.storekit import is_owner_only
    found = []
    for name in _DOWNGRADE_DATA:
        src = home / name
        files = ([p for p in src.rglob("*") if p.is_file()] if src.is_dir()
                 else [src] if src.is_file() else [])
        found += [f for f in files if is_owner_only(f) is not False]
    return found


def _backup_data_for_downgrade(new_version: str, say=None) -> Path:
    """Copy the data dir entries in ``_DOWNGRADE_DATA`` that exist to
    ``<data dir>/updates/data-before-<new_version>-<stamp>/`` and return that
    directory. The directory is limited to the current user before anything is
    copied into it (``restrict_file_perms``), so every copy is owner-only like
    the credential files it copies.

    When the directory cannot be limited and none of the files it would hold is
    limited either (a FAT or exFAT volume), the copy goes ahead and a warning
    that the backup is as readable as the data dir is logged and passed to
    *say* (a callable taking one line of text, or None).

    Raises :class:`~localm.bugreport.LocalmError`, and removes the directory,
    when it cannot be created, a copy fails, or it cannot be limited to the
    current user while a file it would hold is, so the downgrade does not go
    ahead without it."""
    from localm.bugreport import LocalmError
    from localm.config import home_dir
    from localm.debuglog import logger
    from localm.storekit import filesystem_name, restrict_file_perms_why
    home = home_dir()
    safe = "".join(c if c.isalnum() or c in ".-_" else "_" for c in new_version)[:40]
    dest = (_updates_dir() / f"data-before-{safe}-{time.strftime('%Y%m%d-%H%M%S')}"
            f"-{uuid.uuid4().hex[:8]}")
    try:
        dest.mkdir(parents=True)
    except OSError as e:
        raise LocalmError("could not back up your data before the downgrade",
                          reason=f"{dest}: {e}") from None
    why = restrict_file_perms_why(dest, mode=0o700)
    if why is not None:
        cause = f"{why}; file system: {filesystem_name(dest) or 'unknown'}"
        limited = _limited_originals(home)
        if limited:
            shutil.rmtree(dest, ignore_errors=True)
            raise LocalmError(
                "could not back up your data before the downgrade",
                reason=(f"{dest} could not be limited to your user account ({cause}), "
                        f"but {limited[0]} is, and its copy would be readable by other "
                        f"accounts. Check that this account may change permissions in "
                        f"{dest.parent} (on Windows, icacls must be in the system "
                        "folder), then try again"))
        warning = (f"the backup in {dest} could not be limited to your user account "
                   f"({cause}); it is as readable as your data folder {home}, whose "
                   "files are not limited either")
        logger.warning(warning)
        if say is not None:
            say(f"Warning: {warning}.")
    try:
        for name in _DOWNGRADE_DATA:
            src = home / name
            if src.is_dir():
                shutil.copytree(src, dest / name, symlinks=True)
            elif src.is_file():
                shutil.copy2(src, dest / name)
    except OSError as e:
        shutil.rmtree(dest, ignore_errors=True)
        raise LocalmError("could not back up your data before the downgrade",
                          reason=f"{dest}: {e}") from None
    return dest


def _carry_trust_forward() -> None:
    """Save the key set this install trusts to the data dir's trust file when the
    file holds an older one (or none) and the trusted set is past the first, so an
    older build installed next reads it and can verify the releases this one can."""
    trusted = _load_trusted()
    if trusted["seq"] <= 1:
        return
    try:
        saved = _parse_keyset(_strict_json(_trust_path().read_text(encoding="utf-8")),
                              signed=True)
    except FileNotFoundError:
        saved = None
    if saved is not None and saved["seq"] >= trusted["seq"]:
        return
    _save_keyset({**{k: trusted[k] for k in ("seq", "release", "recovery")},
                  "signatures": trusted.get("signatures", [])})


_BRIDGE_MODULE = "_update_trust_bridge.py"
_PACKAGES = Path("localm") / "update_mechanism" / "packages.py"


def _needs_trust_bridge(root: Path) -> bool:
    """True when the build at *root* has an updater that cannot verify a
    localm-update-sig/2 envelope (localm before 0.3.0) or does not refuse the
    revoked keys (localm before 0.3.2)."""
    try:
        text = (root / "localm" / "updater.py").read_text(encoding="utf-8")
    except OSError:
        return False
    return _SIG_FORMAT not in text or "_REVOKED_KEYS" not in text


def _install_trust_bridge(root: Path) -> None:
    """Make the staged build at *root* verify its updates the way this build does.

    Writes this module's source to ``localm/_update_trust_bridge.py`` in *root*
    with ``_PINNED_KEYSET`` set to the key set trusted now, and appends to the
    staged ``localm/updater.py`` a rebinding of its ``verify_signature`` to the
    bridge's, which also saves a replacement key set an update carries. Raises
    :class:`~localm.bugreport.LocalmError` when a write fails."""
    from localm.bugreport import LocalmError
    trusted = _load_trusted()
    pinned = {k: trusted[k] for k in ("seq", "release", "recovery")}
    try:
        source = Path(__file__).read_text(encoding="utf-8")
    except OSError as e:
        raise LocalmError("could not prepare the older version to verify later updates",
                          reason=str(e)) from None
    bridge = (source.rstrip("\n")
              + "\n\n\n_PINNED_KEYSET = " + _json.dumps(pinned, sort_keys=True) + "\n")
    stanza = (
        "\n\n# Verifies updates with the update signing keys of the localm build that\n"
        "# installed this version (localm/_update_trust_bridge.py). A trusted= key\n"
        "# set passed in is not used: the bridge verifies against its own.\n"
        "def _localm_bridged_verify_signature(data, signature_b64=None, **_unused):\n"
        "    from localm import _update_trust_bridge as bridge\n"
        "    accepted = bridge.verify_signature(data, signature_b64)\n"
        "    if accepted is not None:\n"
        "        bridge._save_keyset(accepted)\n"
        "\n\n"
        "verify_signature = _localm_bridged_verify_signature\n")
    try:
        (root / "localm" / _BRIDGE_MODULE).write_text(bridge, encoding="utf-8")
        with open(root / "localm" / "updater.py", "a", encoding="utf-8") as f:
            f.write(stanza)
    except OSError as e:
        raise LocalmError("could not prepare the older version to verify later updates",
                          reason=str(e)) from None


def _needs_uv_bridge(root: Path) -> bool:
    """True when the build at *root* runs its dependency step with a ``uv``
    looked up on PATH (localm 0.3.1 and earlier)."""
    try:
        text = (root / "localm" / "_apply_update.py").read_text(encoding="utf-8")
    except OSError:
        return False
    return 'return ["uv", "pip"' in text


def _install_uv_bridge(root: Path, uv: str, target: Path) -> None:
    """Make the staged build at *root* run the dependency step of its later
    updates with *uv* instead of a ``uv`` looked up on PATH.

    Appends to the staged ``localm/updater.py`` a rebinding of
    ``_apply_update.post_swap_command`` that replaces a bare ``uv`` first argument
    with *uv*: relative to the install root when *uv* is inside the install
    *target*, else the absolute path. Raises :class:`~localm.bugreport.LocalmError`
    when the write fails."""
    import os

    from localm.bugreport import LocalmError
    uv_path = Path(uv)
    try:
        rel = uv_path.resolve().relative_to(Path(target).resolve())
        uv_expr = ("_localm_os.path.join(_localm_os.path.dirname(_localm_os.path.dirname("
                   "_localm_os.path.abspath(__file__))), " + repr(str(rel)) + ")")
    except ValueError:
        uv_expr = repr(os.path.abspath(str(uv_path)))
    stanza = (
        "\n\n# Runs the dependency step of later updates with the uv the localm build\n"
        "# that installed this version found, instead of a uv looked up on PATH.\n"
        "import os as _localm_os\n"
        "from localm import _apply_update as _localm_apply_update\n"
        "_localm_unbridged_post_swap_command = _localm_apply_update.post_swap_command\n"
        "\n\n"
        "def _localm_bridged_post_swap_command(*args, **kwargs):\n"
        "    cmd = _localm_unbridged_post_swap_command(*args, **kwargs)\n"
        "    if cmd and cmd[0] == \"uv\":\n"
        f"        cmd = [{uv_expr}] + list(cmd[1:])\n"
        "    return cmd\n"
        "\n\n"
        "_localm_apply_update.post_swap_command = _localm_bridged_post_swap_command\n")
    try:
        with open(root / "localm" / "updater.py", "a", encoding="utf-8") as f:
            f.write(stanza)
    except OSError as e:
        raise LocalmError("could not prepare the older version to install later updates",
                          reason=str(e)) from None


#: ``(what localm 0.3.4 to 0.3.7b2 have, what this build has)`` in
#: ``localm/update_mechanism/packages.py``: with the first of each pair an install that
#: holds decord cannot be updated on Linux, or its files count as the person's own.
_PACKAGES_REPAIR = (
    (
        '             "uv_build.json")\n',
        '             "uv_build.json")\n'
        '_READ = (*_METADATA, "RECORD", "entry_points.txt")\n'
        '\n'
        '\n'
        'def _as_listed(path, row: tuple) -> bool:\n'
        '    """Whether the file at *path* has the content *row* of its RECORD states, or is held."""\n'
        '    stated = _stated(row)\n'
        '    try:\n'
        '        return stated is not None and disk.same(path, stated)\n'
        '    except Held:\n'
        '        return True\n'),
    (
        '            found[rel] = (row[1] if len(row) > 1 else "",\n'
        '                          int(size) if size.isdecimal() and len(size) < 19 else None)\n',
        '            states = (row[1] if len(row) > 1 else "",\n'
        '                      int(size) if size.isdecimal() and len(size) < 19 else None)\n'
        '            own, _, file = rel.rpartition("/")\n'
        '            found[rel] = states if (own != f"{inner}/{folder}" or file in _READ\n'
        '                                    or _as_listed(site / folder / file, states)) else None\n'),
    (
        '        if removed or installed:\n'
        '            raise Refused("uv would still change packages: "\n'
        '                          + ", ".join(sorted({e[0] for e in removed + installed})))\n',
        '        left = {e[0] for e in {*removed} ^ {*installed}} | {e[0] for e in installed if e[2]}\n'
        '        if left:\n'
        '            raise Refused("uv would still change packages: " + ", ".join(sorted(left)))\n'),
)


def _needs_packages_bridge(root: Path) -> bool:
    """True when the build at *root* has an update program that stops at decord
    (localm 0.3.4 to 0.3.7b2)."""
    try:
        text = (root / _PACKAGES).read_text(encoding="utf-8")
    except OSError:
        return False
    return "\n_READ = " not in text and all(text.count(old) == 1 for old, _new in _PACKAGES_REPAIR)


def _install_packages_bridge(root: Path) -> None:
    """Give the update program of the staged build at *root* this build's handling of
    decord (:data:`_PACKAGES_REPAIR`). Raises :class:`~localm.bugreport.LocalmError`
    when the write fails."""
    from localm.bugreport import LocalmError
    try:
        text = (root / _PACKAGES).read_text(encoding="utf-8")
        for old, new in _PACKAGES_REPAIR:
            text = text.replace(old, new)
        (root / _PACKAGES).write_text(text, encoding="utf-8", newline="\n")
    except OSError as e:
        raise LocalmError("could not prepare the older version to replace the Python packages",
                          reason=str(e)) from None


def newer_version_installed() -> bool:
    """Whether the installed localm version (``VERSION`` now) is newer than the
    code this process runs (``_version.AT_START``), or differs from it in a way
    that cannot be ordered: an update was applied after this process started,
    by this process or another one. Never raises."""
    installed, running = _version.read_version(), _version.AT_START
    return installed != running and _direction(installed, running) in ("newer", "unknown")


def _verified_download(asset_id, zip_path: Path, *, signature, target_version,
                       allow_unverified: bool, expect_sha256, opener=None) -> tuple:
    """Download the build *asset_id* to *zip_path* and check its signature before any of
    its code can be extracted or run. Returns ``(key set it carries or None, verified,
    reason)``. Raises LocalmError or :class:`UnverifiedBuild` (with *target_version*, a
    build that does not verify unless *allow_unverified*)."""
    import hashlib

    from localm.bugreport import LocalmError
    download(asset_id, zip_path, opener=opener)
    data = zip_path.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if expect_sha256 is not None and digest != str(expect_sha256).strip().lower():
        raise LocalmError(
            "refusing to install: the build differs from the one you confirmed",
            reason="the update server sent different bytes this time; "
                   "choose the version again")
    if target_version is None:
        new_keyset = verify_signature(data, signature)
        verified, verify_reason = True, None
    else:
        assessed = assess_signature(data, signature)
        new_keyset = assessed["keyset"]
        verified, verify_reason = assessed["verified"], assessed["reason"]
        if not verified and not allow_unverified:
            raise UnverifiedBuild(str(target_version), verify_reason, digest)
    if hashlib.sha256(zip_path.read_bytes()).hexdigest() != digest:
        raise LocalmError(
            "refusing to install: the downloaded build changed after its "
            "signature was checked",
            reason="the file on disk no longer matches the verified bytes; "
                   "try the update again")
    return new_keyset, verified, verify_reason


def last_result(*, since: float = 0.0) -> Optional[dict]:
    """How the last update carried out by the program its build ships ended
    (``update_mechanism.applier.RESULT``): ``{state, from, to, version, note, notes,
    lines, at}``. None when none ended after *since* (seconds since the epoch)."""
    from localm.update_mechanism import applier
    try:
        raw = _json.loads((_updates_dir(create=False) / applier.RESULT).read_text(
            encoding="utf-8"))
    except (OSError, ValueError, RecursionError):
        return None
    if not isinstance(raw, dict) or float(raw.get("at") or 0) < since:
        return None
    return raw


def failed_update_output() -> str:
    """What uv printed when the last update failed (``output`` of :func:`last_result`),
    under the line that says how that update ended; "" when it succeeded, when uv was not
    what failed and when no update is recorded."""
    last = last_result()
    if not last or last.get("state") == "new" or not isinstance(last.get("output"), str):
        return ""
    return f"{last.get('note')}\n{last['output']}"


def log_applied_update(home) -> bool:
    """Append the ``update_applied`` line of the management log (``mgmt_events``) under
    the data folder *home* for the last update (:func:`last_result`) when it installed
    the running version and the log holds no ``update_applied`` line for that version
    written after it ended. Returns True when a line was written. Writes nothing in
    privacy mode (``mgmt_events.record``). Never raises."""
    from localm import audit, mgmt_events  # noqa: F401  (audit installs the write gate)
    try:
        last = last_result()
        if not last or last.get("state") != "new" or not last.get("to"):
            return False
        to, at = str(last["to"]), float(last.get("at") or 0)
        if _direction(to, _version.read_version()) != "same":
            return False
        path = mgmt_events.log_path(home)
        for name in (path.name + ".1", path.name):
            try:
                text = path.with_name(name).read_text(encoding="utf-8", errors="replace")
            except FileNotFoundError:
                continue
            for line in text.splitlines():
                try:
                    event = _json.loads(line)
                except (ValueError, RecursionError):
                    continue
                if (isinstance(event, dict) and event.get("kind") == "update_applied"
                        and event.get("version_to") == to
                        and float(event.get("ts") or 0) >= at):
                    return False
        return mgmt_events.record("update_applied", home=home,
                                  version_from=str(last.get("from") or "") or None,
                                  version_to=to)
    except (OSError, TypeError, ValueError) as e:
        _apply_warn("could not record the applied update in the management log: %s", e)
        return False


def retry_hint(root, args: str) -> str:
    """The sentence that tells the user how to run ``localm <args>`` again through the
    launcher script in the install at *root* (``localm.bat`` on Windows, ``localm.sh``
    elsewhere), which starts localm with its Python and holds no program file of the
    venv. Empty when the install has no such script."""
    name = "localm.bat" if sys.platform == "win32" else "localm.sh"
    if not (Path(root) / name).is_file():
        return ""
    run = name if sys.platform == "win32" else f"./{name}"
    return f"To try again, close localm and run {run} {args} in the localm install folder"


def with_retry_hint(reason: str, root, args: str) -> str:
    """*reason* followed by :func:`retry_hint` when there is one."""
    hint = retry_hint(root, args)
    return f"{reason}. {hint}" if hint else reason


def _require_runnable(cmd, klass: str) -> None:
    """Refuse, before anything is swapped, a post-swap command whose program is
    not a full path to a file that can run. Raises LocalmError naming the
    program and how to repair the install."""
    if not cmd:
        return
    from localm import uv_tool
    from localm.bugreport import LocalmError
    program = str(cmd[0] or "")
    if Path(program).is_absolute() and uv_tool.usable(program):
        return
    what = "is not a full path" if program and not Path(program).is_absolute() else "was not found"
    setup = setup_script()
    raise LocalmError(
        f"this update cannot run its {klass} step, so nothing was changed",
        reason=f"the program it needs ({program or 'none'}) {what}. Run {setup} in the "
               f"localm folder to repair the install, then update again")


def uv_download_refusal() -> Optional[str]:
    """Why the network policy keeps an update or a repair from downloading uv, else None.
    Under ``net_mode = off`` the update channel's own exemption
    (``update_ignore_net_policy``) and ``net_allow_model_downloads`` let it through."""
    from localm.netpolicy import NetworkPolicyError, check_url, network_mode
    if network_mode() == "off" and _net_policy_allows_update_check():
        return None
    try:
        check_url("https://github.com/astral-sh/uv/releases/", allow_when_off=True)
    except NetworkPolicyError as e:
        return f"uv was not downloaded: {e}"
    return None


def _require_deps_source(tree: Path) -> None:
    """Refuse, before anything is swapped, a dependency step the build at *tree*
    cannot run: it has no ``uv.lock``, or the network policy refuses the package
    index (``localm.pyinstall.check_network``; ``update_ignore_net_policy`` exempts
    it like the update itself). Raises LocalmError."""
    from localm import pyinstall
    from localm.bugreport import LocalmError
    if pyinstall.lock_file(tree) is None:
        raise LocalmError("this update cannot install its dependencies, so nothing was changed",
                          reason=f"the build has no {pyinstall.LOCK_NAME}")
    from localm.netpolicy import network_mode
    if network_mode() == "off" and _net_policy_allows_update_check():
        return
    try:
        pyinstall.check_network()
    except pyinstall.InstallRefused as e:
        raise LocalmError("this update cannot install its dependencies, so nothing was changed",
                          reason=str(e)) from None


def _uv_for_deps(target: Path) -> str:
    """The uv that reinstalls the dependencies of the install at *target*.

    Takes the uv the ``uv`` package installed into this environment
    (:func:`localm.uv_tool.bundled_uv`), else the install's own uv
    (:func:`localm.uv_tool.find_uv`); when there is neither, installs the pinned
    uv into ``<target>/.uv``. Raises LocalmError, naming every place looked at
    and why the install failed, when nothing works. Called before the swap, so
    a refusal changes nothing."""
    from localm import uv_tool
    from localm.bugreport import LocalmError
    found = uv_tool.own_uv(target)
    if found:
        return found
    searched = uv_tool.describe_search(target)
    refused = uv_download_refusal()
    if refused:
        raise LocalmError(
            "this update needs uv to reinstall the dependencies, and uv could not be found or installed",
            reason=f"looked for uv in: {searched}. {refused}")
    try:
        installed = uv_tool.bootstrap_uv(target)
        _record_contained_uv(target, installed)
        return str(installed)
    except uv_tool.UvBootstrapError as e:
        raise LocalmError(
            "this update needs uv to reinstall the dependencies, and uv could not be found or installed",
            reason=f"looked for uv in: {searched}. Installing the pinned uv into "
                   f"{target / uv_tool.CONTAINED_DIR} failed: {e}") from None


def _record_contained_uv(target: Path, installed) -> None:
    """Note the uv just installed in the install record, so uninstall removes it.
    A record that cannot be written is logged and does not fail the update."""
    try:
        from localm import install_manifest
        install_manifest.record(target, uv_dir=str(Path(installed).parent))
    except (OSError, ValueError) as e:
        _apply_warn("installed uv into %s but could not note it in the install record: %s; "
                    "uninstall will not remove that folder", Path(installed).parent, e)


def _deps_env(target: Path) -> dict:
    """The environment for the dependency step: ``restoring.environment`` of the
    install at *target*, without ``UV_PROJECT_ENVIRONMENT``."""
    from localm.update_mechanism import restoring
    env = restoring.environment(target)
    env.pop("UV_PROJECT_ENVIRONMENT", None)
    return env


def _installed_backend() -> str:
    """The backend for a runtime re-provision: whatever is ALREADY INSTALLED on
    this box, read from setup_llama's on-disk marker - never re-derived from
    the current hardware-recommendation policy. Falls back to
    recommended_install_backend() only when nothing is provisioned yet (no
    marker at all: a fresh install, or one predating the marker).

    An already-installed backend is preserved unconditionally, whether the user
    chose it deliberately or inherited it from an older default; an update never
    switches it."""
    try:
        from localm import setup_llama
        installed = setup_llama.installed_backend()
        if installed:
            return installed
    except Exception:
        pass
    try:
        from localm import hwdetect
        return hwdetect.recommended_install_backend() or "vulkan"
    except Exception:
        return "vulkan"


# ------------------------------ rollback ---------------------------------

def _apply_warn(msg, *args) -> None:
    """Best-effort WARNING for update and rollback bookkeeping. Never raises, even when the logger cannot be imported."""
    try:
        from localm.debuglog import logger
        logger.warning(msg, *args)
    except Exception:
        pass


def _backup_dir(*, create: bool = False) -> Path:
    """The ONE stable path an update by an older localm keeps its backup at and
    :func:`rollback_last` restores from."""
    return _updates_dir(create=create) / "backup"


def _backup_is_restorable(backup_dir: Path) -> bool:
    """True when *backup_dir* holds something :func:`rollback_last` could restore.

    ONE predicate, shared by the probe and the action. An unreadable directory
    answers False, and the action re-checks and reports the real reason if it is
    actually attempted."""
    try:
        return backup_dir.is_dir() and any(backup_dir.iterdir())
    except OSError:
        return False


def rollback_info() -> dict:
    """What :func:`rollback_last` would restore, WITHOUT restoring anything.

    Returns ``{available, backup, version, current, reinstall}``. ``available`` is False
    too when the backup's own list (``_apply_update.backup_problem``) shows it incomplete.
    ``version`` is the backed-up build's VERSION, or None when the backup predates that
    file or it is unreadable (reported as unknown, never guessed from the running version).

    An update carried out by the program its build ships keeps no backup once it is done;
    when the last such update installed the running version and ended after any backup an
    earlier update left (or there is none), the way
    back is to install the version it replaced as a chosen release: ``reinstall`` is True
    and ``version`` is that version.

    STRICTLY READ-ONLY: it restores nothing (:func:`rollback_last` MOVES THE
    INSTALL) and does not create ``updates/`` (see :func:`_updates_dir`), so a GUI
    status poll leaves an install that has never updated exactly as it was."""
    from localm import _apply_update as au
    backup_dir = _backup_dir()
    available = _backup_is_restorable(backup_dir) and au.backup_problem(
        backup_dir, au.backup_names(backup_dir) or []) is None
    version = None
    if available:
        try:
            version = (backup_dir / "VERSION").read_text(encoding="utf-8").strip() or None
        except (OSError, ValueError):
            version = None
    current = _version.read_version()
    reinstall = False
    last = last_result()
    if (last and last.get("state") == "new" and last.get("from")
            and _direction(str(last.get("to")), current) == "same"
            and _direction(str(last["from"]), current) != "same"
            and (not available or _later_than(last, backup_dir / au.BACKUP_RECORD))):
        available, reinstall, version = True, True, str(last["from"])
    return {"available": available,
            "backup": str(backup_dir) if available and not reinstall else None,
            "version": version,
            "current": current, "reinstall": reinstall}


def _later_than(result: dict, backup_record: Path) -> bool:
    """Whether the update *result* (:func:`last_result`) ended after the backup whose
    record is *backup_record* was made: that backup is then of an earlier update."""
    try:
        made = backup_record.stat().st_mtime
    except OSError:
        return True
    try:
        return float(result.get("at") or 0) > made
    except (TypeError, ValueError):
        return False


def _restore_all(target: Path, backup_dir: Path, names, *, say=None, components=None,
                 record: bool = True) -> None:
    """Put back every part of the install the update whose backup is
    *backup_dir* replaced: the components and the venv as it was before the
    dependency step (``updater_components.snapshot_dir``), the native runtime
    (``_apply_update.runtime_snapshot_dir``) and the code (*names*, from the
    update manifest). Caller must hold :func:`_apply_lock`.

    Both or neither: a component or the venv that cannot be restored, a
    runtime holder that is not this install's, or a runtime that cannot be
    restored raises LocalmError with nothing changed; a later failure puts
    the components and the runtime back as they were (RuntimeError when that
    fails too). Components kept for another backup than *backup_dir*
    (``updater_components.snapshot_is_for``) are not restored. Clears the
    pending runtime and component updates and records the rollback as their
    last status, with *record* False only over a status that is not a failure
    (:func:`_record_rollback`).
    *say* receives each step as one line. *components*, when given, restricts
    the kept components restored to those names (``apply`` passes only the
    venv: a component step that failed has put its components back itself)."""
    from localm import _apply_update as au
    from localm import updater_components, updater_runtime
    from localm.bugreport import LocalmError
    comp_snap = updater_components.snapshot_dir(backup_dir)
    if not updater_components.snapshot_readable(
            comp_snap, updater_components.backup_version(backup_dir)):
        raise LocalmError("the copy this update kept of the parts it replaced cannot be "
                          "read, so nothing was rolled back",
                          reason=f"{comp_snap / updater_components.STATE_FILE}; run "
                                 "localm update --repair to bring every part to the "
                                 "installed version")
    comp_names = updater_components.installed_names(
        [n for n in updater_components.snapshot_names(comp_snap)
         if components is None or n in components], target)
    if not updater_components.snapshot_is_for(comp_snap,
                                              updater_components.backup_version(backup_dir)):
        comp_names = []
    comp_keep = None
    if comp_names:
        comp_keep = comp_snap.with_name(comp_snap.name + "-current")
        try:
            updater_components.snapshot(comp_names, comp_keep, root=target)
        except OSError as e:
            raise LocalmError("could not keep a copy of the current components, so "
                              "nothing was rolled back", reason=str(e)) from None
        errors = updater_components.restore(comp_snap, root=target, say=say,
                                            names=comp_names)
        if errors:
            back = updater_components.restore(comp_keep, root=target, say=say)
            updater_components.discard(comp_keep)
            if back:
                raise RuntimeError("rollback incomplete: the components could not be "
                                   "restored nor put back: " + "; ".join(errors + back))
            raise LocalmError("a component could not be restored, so nothing was "
                              "rolled back", reason="; ".join(errors))
    try:
        lib = target / au.RUNTIME_LIB
        snapshot = au.runtime_snapshot_dir(backup_dir)
        keep = None
        if snapshot.is_dir() and au.runtime_differs(lib, snapshot):
            left = updater_runtime.stop_own_holders(lib, target, say=say)
            if left:
                raise LocalmError(
                    "the native llama.cpp runtime is in use, so nothing was rolled back",
                    reason=updater_runtime.in_use_message(left, "run the rollback again"))
            keep = snapshot.with_name(snapshot.name + "-current")
            try:
                au.snapshot_runtime(lib, keep)
            except OSError as e:
                raise LocalmError("could not keep a copy of the current native runtime, so "
                                  "nothing was rolled back", reason=str(e)) from None
            if say:
                say("Restoring the native runtime the update replaced...")
            errors = au.restore_runtime(snapshot, lib)
            if errors:
                back = au.restore_runtime(keep, lib)
                shutil.rmtree(keep, ignore_errors=True)
                if back:
                    raise RuntimeError("rollback incomplete: the native runtime could not be "
                                       "restored nor put back: " + "; ".join(errors + back))
                raise LocalmError("the native runtime could not be restored, so nothing was "
                                  "rolled back", reason="; ".join(errors))
        if say:
            say("Restoring the previous localm code...")
        try:
            au.rollback(backup_dir, target, names)
        except Exception as e:
            if keep is not None:
                back = au.restore_runtime(keep, lib)
                if back:
                    raise RuntimeError(f"{e}; putting the native runtime back failed too: "
                                       + "; ".join(back)) from None
            raise
        finally:
            if keep is not None:
                shutil.rmtree(keep, ignore_errors=True)
    except BaseException as e:
        if comp_keep is not None:
            back = updater_components.restore(comp_keep, root=target, say=say)
            if back:
                raise RuntimeError(f"{e}; putting the components back failed too: "
                                   + "; ".join(back)) from None
        raise
    finally:
        if comp_keep is not None:
            updater_components.discard(comp_keep)
    try:
        updater_components.clear_pending()
    except OSError as e:
        _apply_warn("could not clear a pending component update after the rollback: %s", e)
    try:
        updater_runtime.clear_pending()
    except OSError as e:
        _apply_warn("could not clear a pending runtime update after the rollback: %s", e)
    _record_rollback(target, backup_dir, keep_failures=not record)


def _record_rollback(target: Path, backup_dir: Path, *, keep_failures: bool = False) -> None:
    """Record, as the last runtime and component update status, that the
    update was rolled back, so ``localm doctor`` and the GUI do not report the
    state the rolled-back update left. A ``failed`` or ``waiting`` status written
    since this update's backup was made stays named in the new note as the reason,
    followed by what to do next; with *keep_failures* such a status stays, under the version the install is
    back on and with the rollback added to its note. Best-effort: a status that cannot
    be written is logged."""
    from localm import updater_components, updater_runtime
    version = _version.read_version()
    note = f"the update was rolled back to localm {version}"
    runtime_last, comp_last = updater_runtime.last_status(), updater_components.last_status()

    def failed_now(st) -> bool:
        if not st or st.get("state") not in ("failed", "waiting") or not st.get("note"):
            return False
        try:
            return float(st.get("at") or 0) >= backup_dir.stat().st_mtime
        except (OSError, TypeError, ValueError):
            return False
    if keep_failures:
        # A kept failure is listed under the version the install is back on, and says so.
        for name, st in ((updater_runtime.STATUS_FILE, runtime_last),
                         (updater_components.STATUS_FILE, comp_last)):
            if st and failed_now(st):
                try:
                    _write_json_atomic(_updates_dir() / name,
                                       {**st, "version": version, "note": f"{st['note']}; {note}"})
                except OSError as e:
                    _apply_warn("could not record the version of the kept update result: %s", e)
    why = [str((st or {}).get("why") or (st or {}).get("note"))
           for st in (runtime_last, comp_last) if failed_now(st)]
    if why:
        note += (" (" + "; ".join(why) + "). To try again, close anything else using this "
                 "install, then choose Settings > System > Updates > Update now")
    write_runtime = not keep_failures or (runtime_last is not None
                                          and not failed_now(runtime_last))
    write_comp = not keep_failures or (comp_last is not None and not failed_now(comp_last))
    try:
        from localm import _apply_update as au
        from localm import setup_llama as sl
        build = sl._provisioned_build(Path(target) / au.RUNTIME_LIB)
    except Exception:
        build = None
    if write_runtime:
        updater_runtime._write_status({"state": "rolled_back", "backend": None, "from": None,
                                       "to": build, "holders": [], "error": None, "note": note,
                                       "version": version})
    if not write_comp:
        return
    try:
        _write_json_atomic(
            _updates_dir() / updater_components.STATUS_FILE,
            {"state": "rolled_back", "components": [], "note": note, "error": None,
             "root": str(Path(target).resolve()), "version": version, "at": time.time()})
    except OSError as e:
        _apply_warn("could not record the rollback as the last component update: %s", e)


def rollback_last(*, installed=None, say=None) -> dict:
    """Restore the install from the most recent update backup. Returns
    ``{rolled_back, backup}``. Raises LocalmError when there is no backup, or, before
    anything is changed, when the backup does not hold what it should
    (``_apply_update.backup_problem``).

    The code and the native runtime the update replaced are restored both or
    neither. When the runtime differs from the one the update kept
    (``_apply_update.runtime_snapshot_dir``), this install's own processes that
    hold it are stopped first (``updater_runtime.stop_own_holders``); a holder
    that is not this install's, or a runtime that cannot be restored, raises
    LocalmError with nothing changed. The runtime is restored before the code,
    and put back as it was when the code restore fails. *say* receives each
    step as one line of text.

    The components the update replaced (``updater_components.snapshot_dir``)
    and that are still installed, and the venv as it was before the update's
    dependency step (every dependency and localm's own install record), are
    restored first, with the same guarantee: one that cannot be restored
    raises LocalmError with nothing changed, and a later failure of the runtime
    or code restore puts them back as they were. The rollback is recorded as
    the last runtime and component update status (:func:`_restore_all`).

    NOT signature- or freshness-checked; the owner gate on its HTTP callers
    (``inference/routes/admin.py``) is the control on this operation. Use
    :func:`rollback_info` to ask whether a rollback is possible; calling this one
    to find out performs it.

    A restore that fails partway raises LocalmError naming the kept backup,
    whatever the error was, with ``stage`` :data:`ROLLBACK_INCOMPLETE` (the
    install may be half-restored); every other LocalmError means nothing was
    changed. With *installed* None, refused inside the localm
    container image (:func:`refuse_in_container_image`)."""
    from localm import _apply_update as au
    from localm.bugreport import LocalmError
    if installed is None:
        refuse_in_container_image("rollback")
    target = Path(installed) if installed else repo_root()
    updir = _updates_dir()
    backup_dir = _backup_dir(create=True)
    if not _backup_is_restorable(backup_dir):
        raise LocalmError("no update backup to roll back to", reason=str(backup_dir))
    # The SAME single-flight lock updater_parts.repair takes: both mutate the SAME
    # install tree. Cross-PROCESS: the contender can be the CLI in a terminal,
    # which no in-process lock could see.
    with _apply_lock("update or rollback"):
        # Prefer the recorded full swap set (includes brand-new top-level entries the update
        # added, which are NOT in the backup dir) so those are removed too: the one inside
        # the backup, else the manifest of a backup made by an older build, else the
        # backup listing for one written before the manifest existed. au.rollback
        # removes each name then restores whatever the backup holds, so a manifest-only (new)
        # name is removed-not-restored and a backed-up name is removed-then-restored.
        names = au.backup_names(backup_dir)
        manifest = updir / "applied_names.json"
        if names is None and manifest.is_file():
            try:
                import json
                loaded = json.loads(manifest.read_text(encoding="utf-8"))
                if isinstance(loaded, list) and all(isinstance(x, str) for x in loaded):
                    names = loaded
            except (OSError, ValueError, RecursionError):
                names = None
            if names is None:
                # The manifest EXISTS but is unreadable or malformed (NOT the benign
                # never-written case): the rollback still runs from the backup dir,
                # but that listing lacks the brand-new top-level entries the update
                # ADDED, so those will not be removed.
                _apply_warn("applied_names.json at %s exists but is unreadable; new files "
                            "added by the update will not be removed by this rollback", manifest)
        if names is None:
            names = [p.name for p in backup_dir.iterdir()]
        problem = au.backup_problem(backup_dir, names)
        if problem:
            raise LocalmError("the backup is incomplete, so nothing was rolled back",
                              reason=f"{problem} in {backup_dir}; the next update replaces it")
        try:
            unpin = au.keep_running_code(target, updir / "running-code")
        except OSError as e:
            raise LocalmError("could not keep a copy of the running localm code, so nothing "
                              "was rolled back", reason=str(e)) from None
        try:
            _restore_all(target, backup_dir, names, say=say)
        except LocalmError:
            unpin()
            raise
        except Exception as e:
            unpin()
            raise LocalmError("the rollback did not finish, so the install may be "
                              "half-restored",
                              reason=f"{e}; the backup is kept at {backup_dir}",
                              stage=ROLLBACK_INCOMPLETE) from None
        except BaseException:
            unpin()
            raise
        return {"rolled_back": True, "backup": str(backup_dir)}
