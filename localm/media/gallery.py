# SPDX-License-Identifier: AGPL-3.0-or-later
"""Per-key ownership for the generated-media galleries (image/music/video).

Each media plugin's file/delete/move/rename/history routes serve artifacts off a
flat directory on disk with no per-request auth check of their own. This module
gives them the same stamp-at-creation + check-at-access pattern jobs uses
(`localm.plugins.builtin.jobs.plug`'s `job_owner_ok` / `owned_job` in
`localm.inference.http_server`), applied to filesystem artifacts instead of
JobStore records.

The owner index lives OUTSIDE the served gallery directory (a sibling file under
the data dir), so it is never reachable through the gallery's own confined
file-serve route and never appears in a directory listing / history glob.
"""

from __future__ import annotations

import json
import os
import shutil
import threading
import time
from pathlib import Path
from typing import Callable, Optional

from fastapi import HTTPException, Request

from localm.media import held as _held
from localm.storekit import atomic_write

_LOCK = threading.Lock()

_READ_ATTEMPTS = 5
_READ_RETRY_DELAY = 0.02

# Ownership changes not yet written to the on-disk index, keyed by the index
# file's path, then by artifact name. Each value is an owner, a _RenamedFrom, or
# _FORGOTTEN. Guarded by _LOCK. Applied on top of every read and written out by
# the next successful index write.
_PENDING: dict[str, dict[str, object]] = {}


class _RenamedFrom:
    """A held rename: the artifact takes the on-disk owner of *old*."""

    def __init__(self, old: str) -> None:
        self.old = old


_FORGOTTEN = object()


class GalleryIndexUnreadable(Exception):
    """The on-disk owner index EXISTS but could not be read or parsed (corrupt,
    truncated, locked, or a permission error), so ownership is INDETERMINATE.

    Callers must FAIL CLOSED - deny a non-owner - rather than treat every
    artifact as unowned/open. Distinct from a genuinely ABSENT index (the benign
    open/untracked case): collapsing "corrupt" into "empty dict" would be a
    fail-OPEN of an authorization gate."""


def _index_path(media_kind: str) -> Path:
    from localm.config import home_dir
    return home_dir() / "gallery_index" / f"{media_kind}.json"


def _read_index(media_kind: str) -> dict:
    """The owner map for *media_kind*. Returns {} ONLY when the index is
    genuinely absent (the benign open/untracked case). When the file EXISTS but
    cannot be read or parsed, raises GalleryIndexUnreadable instead of returning
    {}. The callers on the auth path translate the exception into a deny."""
    p = _index_path(media_kind)
    if not p.is_file():
        return {}
    try:
        data = json.loads(_read_text_retrying(p))
    except (OSError, ValueError, RecursionError) as e:
        from localm.debuglog import logger
        logger.warning(
            "gallery ownership index %s exists but is unreadable (%s); access "
            "checks deny non-owner keys %s media until it is repaired", p, e,
            media_kind)
        raise GalleryIndexUnreadable(f"{p}: {e}") from e
    if not isinstance(data, dict):
        # A file that parses to a list/null/scalar is still "exists but is not
        # a usable owner map", so it fails closed exactly like a truncated one.
        from localm.debuglog import logger
        logger.warning(
            "gallery ownership index %s parsed as %s, not an object; access "
            "checks deny non-owner keys %s media until it is repaired",
            p, type(data).__name__, media_kind)
        raise GalleryIndexUnreadable(f"{p}: not a JSON object")
    return data


def _read_text_retrying(p: Path) -> str:
    """``p.read_text()``, retried on ``PermissionError`` up to _READ_ATTEMPTS
    times, the same bound ``storekit.atomic_write`` gives the write side.
    Raises the last error when every attempt fails."""
    for _attempt in range(_READ_ATTEMPTS - 1):
        try:
            return p.read_text(encoding="utf-8")
        except PermissionError:
            time.sleep(_READ_RETRY_DELAY)
    return p.read_text(encoding="utf-8")


def _pending(media_kind: str) -> dict:
    """The held ownership changes for *media_kind* (the live dict). Caller must
    hold _LOCK."""
    return _PENDING.setdefault(str(_index_path(media_kind)), {})


def _apply_pending(idx: dict, pending: dict) -> dict:
    """A copy of the on-disk map *idx* with the held changes in *pending*
    applied: an owner sets the entry, a _RenamedFrom moves the old name's
    on-disk owner to the new name, _FORGOTTEN removes the entry."""
    out = dict(idx)
    for name, change in pending.items():
        if change is _FORGOTTEN:
            out.pop(name, None)
        elif isinstance(change, _RenamedFrom):
            owner = idx.get(change.old)
            out.pop(change.old, None)
            if owner is not None:
                out[name] = owner
        else:
            out[name] = change
    return out


def _read_effective(media_kind: str) -> dict:
    """The on-disk owner map with the held changes applied. Caller must hold
    _LOCK. Raises GalleryIndexUnreadable like _read_index."""
    return _apply_pending(_read_index(media_kind), _pending(media_kind))


def _write_with_pending(media_kind: str, idx: dict) -> None:
    """Write *idx* with the held changes applied, then clear them. Caller must
    hold _LOCK. Raises what _write_index raises, keeping the held changes."""
    pending = _pending(media_kind)
    _write_index(media_kind, _apply_pending(idx, pending))
    pending.clear()


def _unwritten_warning(name: str) -> str:
    """The user-facing warning for an artifact whose owner is held in memory
    only."""
    return (f"WARNING: the owner of {name} could not be recorded on disk. It stays "
            "private to your key while localm runs and is recorded with the next "
            "gallery change; if localm restarts first, every key can see it.")


def _log_held(media_kind: str, what: str, name: str, err: Exception) -> None:
    from localm.debuglog import logger
    logger.warning(
        "gallery: the %s of %s %s could not be written to the ownership index "
        "(%s); it is applied in memory and written with the next gallery change, "
        "and a restart before then loses it", what, media_kind, name, err)


def _write_index(media_kind: str, data: dict) -> None:
    """Persist the owner map ATOMICALLY (unique temp file + replace), so no
    half-written index the next read would have to reject is ever left behind.

    Delegates to ``storekit.atomic_write``, the shared kernel helper rag's and
    memory's stores also use. It rides out a transient external handle on the
    index at the swap instant (an AV mid-scan, the Search Indexer, a backup
    agent, the user's file browser), which a bare os.replace answers with
    PermissionError, and it cleans up its own temp file.
    """
    p = _index_path(media_kind)
    p.parent.mkdir(parents=True, exist_ok=True)
    atomic_write(p, json.dumps(data))


def stamp_owner(media_kind: str, name: str, owner: Optional[str]) -> Optional[str]:
    """Record *owner* (a `principal_id()`, or None in open mode) for a newly
    generated artifact *name*. A None owner writes no entry - `owner_of()`
    already defaults an untracked name to None, so open-mode installs never
    grow an index at all.

    Returns None when the stamp reached the on-disk index. When the index
    cannot be read (after the bounded retry) or written, the stamp is held in
    memory instead: every ownership check in this process applies it, and the
    next successful index write persists it. A corrupt index is never
    overwritten. The return value is then a user-facing warning that the
    caller must show with the generation result, because a restart before the
    stamp is written leaves the artifact with no recorded owner. Never raises
    for an index read or write failure."""
    if owner is None:
        return None
    with _LOCK:
        pending = _pending(media_kind)
        pending.pop(name, None)
        try:
            idx = _read_index(media_kind)
            idx[name] = owner
            _write_with_pending(media_kind, idx)
        except (GalleryIndexUnreadable, OSError) as e:
            pending[name] = owner
            _log_held(media_kind, "owner", name, e)
            return _unwritten_warning(name)
        return None


def record_owner(media_kind: str, path: Path, owner: Optional[str]) -> Optional[str]:
    """:func:`stamp_owner` for the generated file *path*; a held file
    (``localm.media.held``) gets its owner in memory only, and None is
    returned."""
    if _held.is_held(path):
        _held.set_owner(media_kind, path.name, owner)
        return None
    return stamp_owner(media_kind, path.name, owner)


HELD_NOTE = ("Privacy mode: this is not kept. It is removed when localm stops; save it "
             "to keep it.")


def settle(job, media_kind: str, path: Path, owner: Optional[str], kept: bool,
           private: bool) -> tuple[Path, str]:
    """Where the file *path* that *job* has just written stays, its *owner* recorded:
    *path* itself, or, when it is in the gallery and not *kept*, the held folder it is
    moved to. Its sidecar is deleted when *private*. Also returns "" or a WARNING naming
    the file that could not be deleted: it then belongs to *owner* and is removed when
    localm stops or next starts (``held.note_gallery_file``). Raises ``OSError`` when
    *path* cannot be moved; it is then deleted."""
    target, warning = path, ""
    sidecar = path.with_suffix(path.suffix + ".json")
    if private and not _held.is_held(path) and (not kept or sidecar.exists()):
        note = _held.note_gallery_file(media_kind, sidecar if kept else path)
        left = [] if _held.remove(sidecar) else [sidecar]
        try:
            if not kept:
                target = _held.folder(media_kind) / path.name
                _held.save_copy(path, target)
        except OSError as e:
            if not _held.remove(path):
                left.append(path)
            raise OSError(f"{e}{_left(job, media_kind, left, owner, note)}") from e
        if not kept and not _held.remove(path):
            left.append(path)
        warning = _left(job, media_kind, left, owner, note).strip()
    push_stamp_warning(job, record_owner(media_kind, target, owner))
    return target, warning


def _left(job, media_kind: str, left: list, owner: Optional[str],
          note: Optional[Path]) -> str:
    """Drop *note* when no file is *left* of it; else give them to *owner* and say in
    a WARNING line which stay."""
    if not left:
        if note is not None:
            _held.forget_note(note)
        return ""
    for path in left:
        push_stamp_warning(job, stamp_owner(media_kind, path.name.removesuffix(".json"), owner))
    return (f"\nWARNING: {' and '.join(map(str, left))} could not be deleted (another program "
            "may have it open). It is removed when localm stops or at its next start.")


def push_held(job) -> None:
    """Tell the followers of *job* that its result is not kept."""
    job.push({"type": "held"})
    job.push({"type": "line", "text": HELD_NOTE})


def job_output_path(job, media_kind: str, name: str, kept: bool) -> Optional[Path]:
    """The path *job* generates its *media_kind* file *name* into
    (``paths.output_dir``), or None after saying in *job* why that folder cannot
    be used."""
    from localm.media import paths
    try:
        return paths.output_dir(media_kind, kept) / name
    except OSError as e:
        job.push({"type": "line", "outcome": True, "text":
                  f"The folder for the generated {media_kind} cannot be used: {e}"})
        return None


def file_headers(path: Path) -> dict:
    """Extra response headers for serving the media file *path*: a held file is
    not to be stored by the browser."""
    return {"Cache-Control": "no-store"} if _held.is_held(path) else {}


def held_items(request: Request, media_kind: str, show_path) -> list[dict]:
    """The held files of *media_kind* the caller may see, newest first, in the
    history item shape with no settings. *show_path* formats a path for the
    caller."""
    items = []
    for p in _held.files(media_kind):
        if not (_held.tracks(media_kind, p.name)
                and _caller_may_see(request, _held.owner_of(media_kind, p.name))):
            continue
        try:
            st = p.stat()
        except FileNotFoundError:
            continue
        items.append({"name": p.name, "meta": {}, "path": show_path(p),
                      "size_bytes": st.st_size, "mtime": st.st_mtime, "held": True})
    return items


def held_stamp_warning(media_kind: str, name: str) -> Optional[str]:
    """The `stamp_owner` warning for *name* while its owner is held in memory
    only, else None."""
    with _LOCK:
        change = _pending(media_kind).get(name)
    if change is None or change is _FORGOTTEN:
        return None
    return _unwritten_warning(name)


def push_stamp_warning(job, warning: Optional[str]) -> None:
    """Show a `stamp_owner` warning as a line in *job*'s output; a no-op for
    None."""
    if warning:
        job.push({"type": "line", "text": warning})


def owner_of(media_kind: str, name: str) -> Optional[str]:
    """The recorded owner for *name*, or None when untracked (open mode, or a
    file that never went through `stamp_owner` - a legacy/manually-placed file).
    A settings file (``<media name>.json``) with no owner of its own has the owner
    of its media file.
    None is UNRESTRICTED, mirroring jobs' "no recorded owner" semantics. Reads
    under `_LOCK` so it never observes a concurrent writer's half-updated map.
    Includes changes held in memory after a failed index write (see
    `stamp_owner`); never writes. Raises GalleryIndexUnreadable when the index
    exists but cannot be read - `require_owner` turns that into a deny (fail
    closed)."""
    with _LOCK:
        entries = _read_effective(media_kind) if not _held.tracks(media_kind, _media_of(name)) else {}
    return _owner_in(media_kind, name, entries)


def _media_of(name: str) -> str:
    return name[:-len(".json")] if name.lower().endswith(".json") else name


def _owner_in(media_kind: str, name: str, entries: dict) -> Optional[str]:
    """``owner_of`` *name* with the owner map *entries*."""
    media = _media_of(name)
    if _held.tracks(media_kind, media):
        return _held.owner_of(media_kind, media)
    return entries.get(name) or entries.get(media)


class DataFileOwners:
    """Whose the files of the data folder are: the keys are read once, the list of a gallery
    again only when it was changed. A file is named by its parts below the data folder
    (``models_folder.data_parts``)."""

    def __init__(self) -> None:
        self._reach: dict = {}
        self._former: dict = {}
        self._made: dict = {}

    def reach(self, sender: str) -> Optional[tuple]:
        """What the key *sender* (``principal_id``) may use now: the parts of each folder it
        was given for Knowledge that is an entry of the data folder or lies in one, and
        ``(uploads,)`` when it may upload and delete there. None for a key that is gone."""
        if sender not in self._reach:
            from localm import auth, models_folder, scopes
            from localm.config import home_dir
            from localm.media import paths
            grant = auth.grant_for_key_hash(sender)
            self._reach[sender] = None if grant is None else tuple(filter(None, [
                *(tuple(map(os.path.normcase, models_folder.data_parts(
                    os.path.realpath(os.path.expanduser(root)), home_dir()))) for root in grant.rag_roots),
                (paths.UPLOADS_DIR_NAME,) if scopes.grants(grant.scopes, scopes.CONFIG_WRITE) else ()]))
        return self._reach[sender]

    def _given_before(self, sender: str) -> tuple:
        """The folders at places the data folder had (``models_folder.former_parts``) that the
        key *sender* was given for Knowledge, as ``place_text`` with "/" at the end."""
        if sender not in self._former:
            from localm import auth, models_folder
            from localm.config import home_dir
            grant = auth.grant_for_key_hash(sender)
            given = map(os.path.expanduser, grant.rag_roots if grant is not None else ())
            self._former[sender] = tuple(
                models_folder.place_text(root) + "/"
                for folder in given for root in {folder, os.path.realpath(folder)}
                if models_folder.former_parts(root, home_dir()))
        return self._former[sender]

    def _may_upload(self, sender: str) -> bool:
        from localm.media import paths
        return (paths.UPLOADS_DIR_NAME,) in (self.reach(sender) or ())

    def reaches_any_former(self, sender: str) -> bool:
        """Whether there can be a file for which ``reaches_former`` holds."""
        return self._may_upload(sender) or bool(self._given_before(sender))

    def reaches_former(self, sender: str, path: str, parts: tuple) -> bool:
        """Whether *path*, a file at *parts* of a place the data folder had, lies in a folder
        there that the key *sender* was given for Knowledge, or in the uploads and the key may
        upload and delete there."""
        from localm.media import paths
        from localm.models_folder import place_text
        return (parts[0] == paths.UPLOADS_DIR_NAME and self._may_upload(sender)
                or place_text(path).startswith(self._given_before(sender)))

    def reaches(self, sender: str, parts: tuple) -> bool:
        """Whether the file at *parts* lies in what ``reach`` names for *sender*."""
        parts = tuple(map(os.path.normcase, parts))
        return any(parts[:len(folder)] == folder
                   for folder in self.reach(sender) or ())

    def maker(self, parts: tuple) -> Optional[str]:
        """The key that made the gallery file at *parts*; None for any other file, one without
        an owner, and a gallery whose owners cannot be read."""
        from localm.media import paths
        kind = {paths.IMAGE_DIR_NAME: "image", paths.VIDEO_DIR_NAME: "video",
                paths.MUSIC_DIR_NAME: "music"}.get(parts[0]) if len(parts) == 2 else None
        if kind is None:
            return None
        try:
            st = os.stat(_index_path(kind))
            now = (st.st_mtime_ns, st.st_size, st.st_ino)
        except OSError:
            now = None
        if kind not in self._made or self._made[kind][0] != now:
            try:
                with _LOCK:
                    self._made[kind] = now, _read_effective(kind)
            except GalleryIndexUnreadable:
                self._made[kind] = now, {}
        return _owner_in(kind, parts[1], self._made[kind][1])


def rename_owner(media_kind: str, old_name: str, new_name: str) -> Optional[str]:
    """Carry an owner entry across a rename; a no-op when *old_name* was
    untracked (nothing to carry). Writes every held change out with it.

    Returns None when the index reflects the rename. When the index cannot be
    read or written, the rename is held in memory (applied by every ownership
    check, written with the next successful index write; a corrupt index is
    never overwritten) and the return value is the user-facing warning to show
    with the result. Never raises for an index read or write failure. A held
    file's owner moves in memory."""
    if _held.tracks(media_kind, old_name):
        _held.rename(media_kind, old_name, new_name)
        return None
    with _LOCK:
        pending = _pending(media_kind)
        if old_name in pending:
            pending[new_name] = pending.pop(old_name)
        else:
            pending.pop(new_name, None)
        try:
            idx = _read_index(media_kind)
        except GalleryIndexUnreadable as e:
            if new_name not in pending:
                pending[new_name] = _RenamedFrom(old_name)
            _log_held(media_kind, "rename to", new_name, e)
            return _unwritten_warning(new_name)
        owner = idx.pop(old_name, None)
        if owner is not None:
            idx[new_name] = owner
        if owner is None and not pending:
            return None
        try:
            _write_with_pending(media_kind, idx)
        except OSError as e:
            if owner is not None:
                pending[new_name] = owner
                pending[old_name] = _FORGOTTEN
            _log_held(media_kind, "rename to", new_name, e)
            return _unwritten_warning(new_name) if new_name in pending else None
        return None


def forget_owner(media_kind: str, name: str) -> None:
    """Drop the owner entry for *name* (delete, or move OUT of the gallery),
    including a change held in memory, and write every other held change out
    with it. When the index cannot be read or written, the removal is held in
    memory instead (a corrupt index is never overwritten). Never raises for an
    index read or write failure. A held file's owner is dropped from memory."""
    if _held.tracks(media_kind, name):
        _held.forget(media_kind, name)
    else:
        _forget_entry(media_kind, name)


def _forget_entry(media_kind: str, name: str) -> None:
    with _LOCK:
        pending = _pending(media_kind)
        pending.pop(name, None)
        try:
            idx = _read_index(media_kind)
            if idx.pop(name, None) is None and not pending:
                return
            _write_with_pending(media_kind, idx)
        except (GalleryIndexUnreadable, OSError) as e:
            pending[name] = _FORGOTTEN
            _log_held(media_kind, "removal", name, e)


def forget_never_kept(files: list) -> None:
    """Drop the owner entries of the held *files* (``(kind, name)`` pairs) an ended
    process left, except one that names a file of the gallery."""
    from localm.media import paths
    for kind, name in files:
        if not (paths.gallery(kind) / name).exists():
            _forget_entry(kind, name)


def move_out(request: Request, media_kind: str, path: Path, dest: str, show) -> dict:
    """The reply of a ``/move`` route: the generated file *path* (and its sidecar)
    moved to the folder *dest*; *show* formats a path for the caller. A held file is copied, compared and then deleted,
    so it gets the rights of its new folder. A file moved into a generated-media
    gallery keeps its owner there.

    The destination is checked BEFORE the mkdir: require_owner proves artifact
    ownership, not authority over the host filesystem. A settings file moved
    into a gallery that holds the file it is named for is a 409."""
    from localm.media import paths
    dest_dir = paths.confined_move_dest(request, dest)
    try:
        dest_dir.mkdir(parents=True, exist_ok=True)
    except OSError as e:
        raise HTTPException(400, f"Cannot create destination: {show(e)}") from e
    if not dest_dir.is_dir():
        raise HTTPException(400, f"Not a directory: {show(dest)}")
    target = dest_dir / path.name
    if target.exists():
        raise HTTPException(409, f"Already exists: {show(target)}")
    into = next((k for k in _held.KINDS if paths.gallery(k).resolve() == dest_dir), None)
    if into is not None:
        paths.refuse_settings_beside_media(target, paths.media_dirs(into))
    out = {"status": "moved", "path": show(target)}
    try:
        owner = owner_of(media_kind, path.name)
    except GalleryIndexUnreadable:
        owner = None
    stamped = None

    def stamp() -> None:
        nonlocal stamped
        stamped = into
        warning = stamp_owner(into, path.name, owner) if into is not None else None
        if warning:
            out["warning"] = warning
    was_held = _held.is_held(path)
    try:
        if was_held:
            _held.save_copy(path, target, stamp)
        elif into is None:
            shutil.move(str(path), str(target))
        else:
            open(target, "xb").close()
            try:
                stamp()
                shutil.move(str(path), str(target))
            except BaseException:
                if path.exists():
                    target.unlink(missing_ok=True)
                raise
    except OSError as e:
        if stamped is not None:
            _forget_entry(stamped, path.name)
        raise HTTPException(400, f"Cannot move: {show(e)}") from e
    if was_held:
        try:
            path.unlink()
        except OSError as e:
            from localm.debuglog import logger
            logger.warning("the original of a moved %s could not be deleted (%s); it is removed "
                           "when localm stops", media_kind, e)
            return out
    sidecar = path.with_suffix(path.suffix + ".json")
    if sidecar.is_file():
        shutil.move(str(sidecar), str(dest_dir / sidecar.name))
    if into != media_kind or _held.tracks(media_kind, path.name):
        forget_owner(media_kind, path.name)
    return out


def _privileged(request: Request) -> bool:
    """True for a caller that may still reach media when ownership CANNOT be
    determined: the open-mode loopback owner (no key configured anywhere) or an
    ADMIN/owner key. A scoped non-owner key is NOT privileged and is denied -
    fail closed."""
    from localm.inference.http_server import caller_is_operator
    return caller_is_operator(request)


def require_owner(media_kind: str):
    """FastAPI dependency factory: gate a route on ownership of the gallery
    artifact named by its ``name`` path param. Depends()-injectable (use as
    ``dependencies=[Depends(gallery.require_owner("image"))]``). Raises the SAME
    404 a missing artifact would (never 403), so a foreign key cannot even
    confirm another principal's media exists. Mirrors jobs' `owned_job` /
    http_server's `require_owner` factory pattern.

    If the owner index is unreadable (GalleryIndexUnreadable), ownership cannot
    be proven, so a non-privileged caller gets that same 404 (fail closed); a
    privileged caller (open-mode owner / ADMIN) still passes."""
    from localm.inference.http_server import require_owner as _require_owner

    def _resolve(request: Request, name: str):
        try:
            owner = owner_of(media_kind, name)
        except GalleryIndexUnreadable:
            if not _privileged(request):
                # Same 404 as a missing/foreign artifact; the real cause was
                # already logged by _read_index, so suppress the chain here.
                raise HTTPException(404, f"No such {media_kind}: {name}") from None
            owner = None                     # privileged: treat as unowned/allowed
        return name, owner, f"No such {media_kind}: {name}"
    return _require_owner(_resolve)


def owned_names(request: Request, media_kind: str, names: list[str]) -> list[str]:
    """Filter already-listed *names* down to the ones the caller may see - same
    rule as `require_owner`, applied to a whole history listing in one index read.

    An unreadable index fails closed: a scoped key sees NOTHING (not everything)
    until it is repaired, while a privileged caller still sees the full list."""
    try:
        with _LOCK:
            idx = _read_effective(media_kind)
    except GalleryIndexUnreadable:
        return list(names) if _privileged(request) else []
    return [n for n in names if _caller_may_see(request, idx.get(n))]


def may_use(request: Request) -> Callable[[Optional[str]], bool]:
    """Whether the caller may use a held file with a recorded owner, as a function
    of that owner."""
    return lambda owner: _caller_may_see(request, owner)


def _caller_may_see(request: Request, owner: Optional[str]) -> bool:
    from localm.inference.http_server import job_owner_ok
    return job_owner_ok(request, owner)


def read_sidecar(media_kind: str, path: Path) -> dict:
    """The settings sidecar (``<file>.json``) of the generated file *path*: its
    JSON object, or ``{}`` when there is none. One that cannot be read or is not
    a JSON object gives ``{}`` and a WARNING naming the file."""
    sidecar = path.with_suffix(path.suffix + ".json")
    if not sidecar.is_file():
        return {}
    try:
        meta = json.loads(sidecar.read_text(encoding="utf-8"))
    except (OSError, ValueError, RecursionError) as e:
        meta, why = None, str(e) or type(e).__name__
    else:
        why = "it is not a JSON object"
    if isinstance(meta, dict):
        return meta
    from localm.debuglog import logger
    logger.warning("%s: the settings file of %s could not be read (%s); it is listed "
                   "without them", media_kind, path.name, why)
    return {}

