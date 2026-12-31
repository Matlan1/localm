# SPDX-License-Identifier: AGPL-3.0-or-later
"""Indexing confinement: which paths a collection may index."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

from localm.models_folder import below, data_parts, former_parts, place_text, places
from localm.pathsafe import (is_mapped_network_drive, is_unc_or_device_path,
                             resolve_keeping_mapped_drive)

from localm.rag import store as _st

from ..extract import is_secret_index_name


# Third-party credential/secret folders that are never indexed, even when they
# sit inside an allowed root. Does NOT include ".localm".
_SENSITIVE_HOME_SUBDIRS = (
    ".ssh", ".aws", ".gnupg", ".kube", ".docker", ".azure",
)


# Lower-cased, and matched against a path component ANYWHERE in a resolved
# path, so a nested ~/proj/.ssh and a ".SSH" component both match.
_SENSITIVE_NAMES = frozenset(s.lower() for s in _SENSITIVE_HOME_SUBDIRS)


def is_credential_path(p) -> bool:
    """True when any component of *p* names a third-party credential folder
    (``.ssh``, ``.aws``, ...), compared case-insensitively."""
    return any(part.lower() in _SENSITIVE_NAMES for part in Path(p).parts)


class LocalmFolders:
    """The folders below which localm keeps files of its own: its data folder, those that
    entries of it are links to, and the one an update keeps its files in. Looks at each folder on
    the disk once, so make a new one for each answer: ``is_own_secret`` and ``is_localm_file``
    look anew from then on too."""

    def __init__(self) -> None:
        from localm.config import home_dir
        from localm.models_folder import data_folders, look_anew
        from localm.runtime_location import install_root
        from localm.update_mechanism import mover
        look_anew()
        folders = [*data_folders(home_dir()), install_root() / mover.FOLDER]
        self._named = {os.path.normcase(str(f)) for f in folders}
        self._ids = {self._id(str(f)) for f in folders} - {None}
        self._places = tuple(place_text(p) + "/" for p in places(home_dir()))
        self._holds: dict[str, bool] = {}

    @staticmethod
    def _id(folder: str) -> Optional[tuple]:
        try:
            st = os.stat(folder)
        except OSError:
            return None
        return st.st_dev, st.st_ino

    def hold(self, path) -> bool:
        """Whether *path* (resolved, or below no link) is or lies in one of them, however the
        folder is spelled, or in a place the data folder had (``models_folder.places``). When not, neither ``is_own_secret`` nor ``is_localm_file`` is so."""
        path = str(path)
        folder, looked, holds = os.path.dirname(path) or ".", [], False
        while folder not in self._holds:
            looked.append(folder)
            holds = self._id(folder) in self._ids
            above = os.path.dirname(folder) or "."
            if holds or above == folder:
                break
            folder = above
        else:
            holds = self._holds[folder]
        self._holds.update(dict.fromkeys(looked, holds))
        return holds or os.path.normcase(path) in self._named or place_text(path).startswith(self._places)


def is_own_secret(path) -> bool:
    """Whether *path* is one of localm's own files with keys, settings or jobs in its
    data folder (``models_folder.is_secret_entry``), or was one where that was before."""
    from localm.config import home_dir
    from localm.models_folder import is_secret_entry
    rel = below(path, home_dir())
    return bool(rel) and is_secret_entry(rel) or is_secret_entry("/".join(former_parts(path, home_dir())))


def is_localm_file(path) -> bool:
    """Whether *path* is something localm wrote for itself: an entry of its data folder
    (``models_folder.data_parts``), also where that was before (``former_parts``), or in the
    folder an update keeps its files in, in the install folder."""
    from localm.config import home_dir
    from localm.runtime_location import install_root
    from localm.update_mechanism import mover
    return bool(data_parts(path, home_dir()) or former_parts(path, home_dir())
                or below(path, install_root() / mover.FOLDER))


def owned_parts(path, top: Optional[os.stat_result] = None) -> tuple:
    """``data_parts`` of a file that can be a key's own; empty for any other, also one in a
    copy an update keeps. *top*: see ``data_parts``."""
    from localm.config import home_dir
    from localm.models_folder import in_data_copy
    parts = data_parts(path, home_dir(), top)
    return () if in_data_copy("/".join(parts)) else parts


def owned_former_parts(path, known: Optional[dict] = None) -> tuple:
    """``owned_parts`` of a file in a place the data folder had. *known*: see ``former_parts``."""
    from localm.config import home_dir
    from localm.models_folder import in_data_copy
    parts = former_parts(path, home_dir(), known)
    return () if in_data_copy("/".join(parts)) else parts


def is_senders_own(path, policy: dict) -> bool:
    """Whether the localm file *path* (``is_localm_file``) is one of the key of *policy* now:
    in what it may use (``DataFileOwners.reaches``, ``reaches_former``) or made by it."""
    sender, owners = policy.get("sender"), policy.get("owners")
    if not sender or owners is None or owners.reach(sender) is None:
        return False
    if parts := owned_parts(path):
        return owners.reaches(sender, parts) or owners.maker(parts) == sender
    parts = owned_former_parts(path)
    return bool(parts) and (owners.reaches_former(sender, path, parts) or owners.maker(parts) == sender)


def in_index_dir(p) -> bool:
    """Whether *p* (resolved, or below no link) is the folder that holds the
    collections, or lies in it, however it is spelled, or was that folder where the data
    folder was before."""
    from localm.config import home_dir
    return below(p, _st.rag_dir()) is not None or former_parts(p, home_dir())[:1] == ("rag",)


def _path_within(child: Path, parent: Path) -> bool:
    """True when *child* is *parent* or lives underneath it (both resolved)."""
    try:
        child, parent = child.resolve(), parent.resolve()
    except (OSError, ValueError):
        return False
    if child == parent:
        return True
    if hasattr(child, "is_relative_to"):
        return child.is_relative_to(parent)
    try:
        child.relative_to(parent)
        return True
    except ValueError:
        return False


class ConfinementError(ValueError):
    """A path may not be indexed. ``reason`` distinguishes a fixable whitelist
    miss (``outside_allowed``) from a hard refusal (``credential`` /
    ``secret_file`` / ``denied`` / ``invalid`` / ``unc_or_device``). Subclasses
    ``ValueError``."""

    def __init__(self, message: str, *, path: Path, reason: str):
        super().__init__(message)
        self.path = path
        self.reason = reason


_INDEX_MODES = ("whitelist", "blacklist")


def by_owner(policy: Optional[dict]) -> bool:
    """Whether an index run under *policy* is the owner's own: the local command
    line (no policy) or a policy made with ``indexing_policy(owner=True)``."""
    return policy is None or bool(policy.get("owner"))


def indexing_policy(cfg: Optional[dict] = None,
                    key_roots: Optional[list] = None, *,
                    owner: bool = False, sender: Optional[str] = None) -> dict:
    """The current RAG indexing confinement policy, read from config.

    ``mode`` is ``whitelist`` (index only your home folder, the working directory,
    and the ``rag_allowed_roots`` you added) or ``blacklist`` (index anywhere
    EXCEPT the ``rag_denied_roots`` you listed). In BOTH modes credential folders
    and UNC/device paths are still refused - a hard floor that
    ``confine_index_path`` enforces separately and no mode can turn off. The
    localm data directory is not part of that floor. Returns resolved ``Path``
    lists.

    *key_roots* is an optional PER-KEY folder allowlist (``auth.key_grant`` /
    ``http_server.effective_rag_roots`` - empty/None for the owner or a key that
    never had one set). When non-empty it OVERRIDES the config-driven policy
    entirely: the returned policy is forced to ``whitelist`` with ``allowed`` set
    to exactly the resolved *key_roots* and a ``key_scoped`` flag set, so
    ``confine_index_path`` does NOT also imply the home directory, the working
    directory, or the global ``rag_allowed_roots`` on top of it. The hard floor
    (credential folders, secret files, UNC/device paths) still applies underneath
    this exactly as it does for the global policy; only the whitelist SET changes.

    *owner* marks the caller as the owner (``caller_is_operator``), who may name
    a key or password file; for any other caller such a file is refused, and so is one
    localm wrote for itself, unless it is that of the key *sender* (``is_senders_own``).
    """
    from localm.models_folder import data_file_owners
    own = {"sender": sender, "owners": data_file_owners()} if sender else {}
    # Loaded once, before the key_roots branch, so a key-scoped caller also
    # reads the owner's allow_network_drives setting.
    if cfg is None:
        try:
            from localm.config import load_config
            cfg = load_config()
        except Exception as e:
            # A config we cannot load falls back to an EMPTY policy, which
            # confine_index_path treats as whitelist-with-no-extra-roots, and the
            # failure is logged.
            from localm.debuglog import logger as _dbg
            _dbg.debug("rag indexing_policy: could not load config, using an empty "
                       "fail-closed policy: %s", e)
            cfg = {}
    if key_roots:
        resolved: list[Path] = []
        for r in key_roots:
            try:
                resolved.append(Path(r).expanduser().resolve())
            except (OSError, ValueError):
                continue
        return {"mode": "whitelist", "allowed": resolved, "denied": [],
                "key_scoped": True, **own,
                "allow_network_drives": bool(cfg.get("allow_network_drives", True))}
    mode = cfg.get("rag_indexing_mode", "whitelist")
    if mode not in _INDEX_MODES:
        mode = "whitelist"

    def _resolve(key: str) -> list[Path]:
        out: list[Path] = []
        for r in cfg.get(key, []) or []:
            try:
                out.append(Path(r).expanduser().resolve())
            except (OSError, ValueError) as e:
                # A configured root we cannot resolve is DROPPED and logged; a
                # dropped DENIED root warns that a path inside it may now be
                # indexable.
                from localm.debuglog import logger as _dbg
                if key == "rag_denied_roots":
                    _dbg.warning(
                        "rag: denied root %r could not be resolved and is NOT being "
                        "enforced - a path inside it may now be indexable: %s", r, e)
                else:
                    _dbg.warning(
                        "rag: configured %s entry %r could not be resolved and is "
                        "being ignored: %s", key, r, e)
                continue
        return out

    return {"mode": mode, **({"owner": True} if owner else {}), **own,
            "allowed": _resolve("rag_allowed_roots"),
            "denied": _resolve("rag_denied_roots"),
            # confine_index_path applies this regardless of mode.
            "allow_network_drives": bool(cfg.get("allow_network_drives", True))}


def _network_drives_allowed_fresh() -> bool:
    """One-off config read for confine_index_path's ``policy=None`` callers
    (settings_schema.py's PATHLIST save-time validation, and the bare CLI),
    which have no ``indexing_policy()`` dict to read the value off. A config
    that cannot be loaded resolves to the True default."""
    try:
        from localm.config import load_config
        cfg = load_config()
    except Exception:
        cfg = {}
    return bool(cfg.get("allow_network_drives", True))


def hard_floor(p, allow_net: Optional[bool] = None) -> Path:
    """Resolve *p* and apply the checks no caller can switch off: a UNC or
    device path, a credential folder anywhere in the resolved path, and a mapped
    network drive when *allow_net* is False. Returns the resolved path (one on a
    mapped network drive keeps its drive letter), else raises ``ConfinementError``. *allow_net* None reads the
    ``allow_network_drives`` setting fresh."""
    try:
        rp = Path(p).expanduser()
    except (OSError, ValueError) as e:
        raise ConfinementError(f"Invalid path: {p}",
                               path=Path(str(p)), reason="invalid") from e
    # Refuse UNC/device syntax unconditionally, BEFORE the .resolve() below ever
    # runs, and on the EXPANDED string. Raised OUTSIDE the try/except above.
    if is_unc_or_device_path(str(rp)):
        raise ConfinementError(f"Refusing to index a UNC or device path: {p}",
                               path=Path(str(p)), reason="unc_or_device")
    if allow_net is None:
        allow_net = _network_drives_allowed_fresh()
    typed = os.path.abspath(str(rp))
    try:
        resolved = rp.resolve()
        rp = resolve_keeping_mapped_drive(rp)
    except (OSError, ValueError) as e:
        raise ConfinementError(f"Invalid path: {p}",
                               path=Path(str(p)), reason="invalid") from e

    if is_unc_or_device_path(str(rp)):
        raise ConfinementError(f"Refusing to index a UNC or device path: {p}",
                               path=rp, reason="unc_or_device")

    if is_credential_path(resolved) or is_credential_path(rp):
        raise ConfinementError(f"Refusing to index a credential directory: {p}",
                               path=rp, reason="credential")

    if not allow_net and (is_mapped_network_drive(typed) or is_mapped_network_drive(str(rp))):
        raise ConfinementError(f"Refusing to index a network drive: {p}",
                               path=rp, reason="network_drive_denied")
    return rp


def floor_refusal(p, allow_net: Optional[bool] = None) -> Optional[str]:
    """The ``hard_floor`` refusal message for *p*, or None when it passes."""
    try:
        hard_floor(p, allow_net)
    except ValueError as e:
        return str(e)
    return None


def confine_index_path(p, policy: Optional[dict] = None) -> Path:
    """Resolve *p* and verify it may be indexed, raising ``ConfinementError`` (a
    ``ValueError``) otherwise.

    The HARD FLOOR is enforced ALWAYS, even when *policy* is None: well-known
    credential folders (``.ssh``, ``.aws``, ...) are never indexable - wherever
    they appear in the resolved path, so a nested ``~/proj/.ssh`` or a symlink
    into one is caught too. A UNC/device path is refused unconditionally too
    (see the ``is_unc_or_device_path`` check below). A mapped Windows network
    drive (``Z:\\...``) is refused the same way, ALSO unconditionally by
    caller kind, but only when the ``allow_network_drives`` config setting is
    off (default on).

    What localm wrote for itself, in its data directory (LOCALM_HOME) or for an update
    (``is_localm_file``), is refused to every caller but the owner, with
    ``reason='secret_file'``, unless it is the caller's own (``is_senders_own``).

    With a *policy* (the HTTP API passes ``indexing_policy()``):
      - ``whitelist``: *p* must be within your home folder, the working directory,
        or a ``rag_allowed_roots`` entry, else ``reason='outside_allowed'`` - this
        applies to LOCALM_HOME exactly like any other folder outside the
        defaults, not as a special case;
      - ``blacklist``: *p* is allowed unless it is within a ``rag_denied_roots``
        entry, then ``reason='denied'``;
      - a KEY-SCOPED policy (``indexing_policy(key_roots=...)``, marked
        ``policy["key_scoped"]``) replaces the whitelist SET entirely: *p* must
        be within one of the key's own explicit roots, and the home
        directory/working directory/global ``rag_allowed_roots`` are NOT also
        allowed on top of it.

    ``policy=None`` means hard-floor only; the caller is otherwise unconfined.
    """
    # Read off *policy* when one is given, else read fresh; .get(), not [], so a
    # hand-built policy dict without the key defaults to True.
    allow_net = (bool(policy.get("allow_network_drives", True))
                 if policy is not None else None)
    rp = hard_floor(p, allow_net)

    if policy is None:
        return rp

    if not by_owner(policy):
        from .places import learn_places
        learn_places()
    # A key or password FILE is refused for every caller but the owner, by name
    # and BEFORE the mode branches. Guarded on "not a directory" rather than
    # is_file(): a directory merely NAMED like a secret stays walkable, and a
    # path that does not exist is refused here too.
    if not by_owner(policy) and not rp.is_dir() and (
            is_secret_index_name(rp.name) or is_secret_index_name(Path(p).name)
            or is_own_secret(rp)):
        raise ConfinementError(
            f"{rp.name} was not added: only the owner can add files that look "
            f"like keys, passwords or certificates.",
            path=rp, reason="secret_file")
    if not by_owner(policy) and in_index_dir(rp):
        raise ConfinementError(
            f"Only the owner can index the folder of the collections: {p}",
            path=rp, reason="index_dir")
    if (not by_owner(policy) and not rp.is_dir() and is_localm_file(rp)
            and not is_senders_own(rp, policy)):
        raise ConfinementError(
            f"{rp.name} was not added: only the owner can add files that LocaLM "
            f"keeps for itself.",
            path=rp, reason="secret_file")
    # A non-secret binary/media file (UNINDEXABLE_SUFFIXES: .mp4, .db, .7z, model
    # weights, ...) does NOT raise here. _add_paths_locked reports it as an
    # individual per-file failure instead, still BEFORE reading the bytes.

    if policy.get("mode") == "blacklist":
        # Allow anything not explicitly denied (the hard floor above still holds).
        # Path(d) coerces a policy hand-built with str entries.
        for d in policy.get("denied", []):
            if _path_within(rp, Path(d)):
                raise ConfinementError(
                    f"This folder is on your denied list, so it is not indexed: {p}",
                    path=rp, reason="denied")
        return rp

    # whitelist: home and the working dir are always allowed, plus the roots the
    # owner added. A KEY-SCOPED policy (indexing_policy(key_roots=...)) does NOT
    # imply home/cwd/the global rag_allowed_roots: only the key's own explicit
    # roots count. The hard floor above runs ahead of this branch either way.
    if policy.get("key_scoped"):
        roots: list[Path] = []
        for r in policy.get("allowed", []):
            try:
                roots.append(Path(r).resolve())
            except (OSError, ValueError):
                continue
    else:
        roots = []
        for r in [Path.home(), Path.cwd(), *policy.get("allowed", [])]:
            try:
                roots.append(Path(r).resolve())   # coerce str entries, then resolve
            except (OSError, ValueError):
                continue
    if any(_path_within(rp, r) for r in roots):
        return rp
    raise ConfinementError(
        f"This folder is outside the folders localm may index. Add it to your "
        f"allowed folders in Settings to index it: {p}",
        path=rp, reason="outside_allowed")
