# SPDX-License-Identifier: AGPL-3.0-or-later
"""What an add left out of a collection: the record kept per indexed folder, and
the files that look like keys, passwords or certificates, which go in only when
the owner chooses them."""

from __future__ import annotations

import os
import re
import time
from pathlib import Path
from typing import TYPE_CHECKING, Optional, Union

from localm.debuglog import logger as _log

from ..extract import (_ARCHIVE_SUFFIXES, AUDIO_SUFFIXES, EXTRACTABLE_SUFFIXES,
                       ArchiveKeys, ExtractError, _is_asciidoc,
                       archive_key_members, is_secret_index_name)
from .types import ProgressFn


# meta.json blocks: what was left out per folder, the key files left out per
# archive, and the chosen key files that hold no text (path to reason).
_LEFT_OUT = "left_out"
_ARCHIVE_KEYS = "archive_keys"
_CHOSEN_KEYS = "chosen_keys"
# Set while a run that was not the owner's met new key files.
_NEW_KEYS = "new_keys_for_owner"

# Set in the docs entry of a file a key other than the owner's uploaded.
_BY_KEY = "uploaded_by_key"

# Most key files recorded per folder, and most names recorded per other reason.
_MAX_KEYS = 5_000
_MAX_NAMES = 50

UNREADABLE_REASON = "could not be read"

# The line the archive extractors put before each member's text.
_MEMBER_RE = re.compile(r"^\[file: ([^\n]*)\]\n?", re.MULTILINE)


class FolderWalk:
    """What the folder walks of one run met: per folder every key file and every
    entry left out unread, and the refused entries only the owner is told of.
    *take* says whether a key file goes in."""

    def __init__(self, take=lambda _path: False):
        self.take = take
        self.keys: dict[str, list] = {}
        self.unread: dict[str, list] = {}
        self.refused: list = []


def maybe_archive(name: str) -> bool:
    """Whether a file named *name* can be read as an archive."""
    suffix = Path(name).suffix.lower()
    return (suffix in _ARCHIVE_SUFFIXES
            or suffix not in EXTRACTABLE_SUFFIXES and suffix not in AUDIO_SUFFIXES)


def _groups(items: list) -> dict:
    """*items* (``{"path", "reason"}``) as ``{reason: {"n", "names"}}`` with at
    most ``_MAX_NAMES`` names each."""
    out: dict = {}
    for item in items:
        group = out.setdefault(item["reason"], {"n": 0, "names": []})
        group["n"] += 1
        if len(group["names"]) < _MAX_NAMES:
            group["names"].append(item["path"])
    return out


def _block(meta: dict, name: str) -> dict:
    """The *name* block of *meta*, empty when it is absent or not an object."""
    block = meta.get(name)
    return block if isinstance(block, dict) else {}


class _CollectionLeftOut:
    """Mixin of ``Collection``: the record of what was left out, and which key
    files an archive holds."""

    if TYPE_CHECKING:
        _meta: dict
        _chunks: list

        def roots(self) -> list:
            """Provided by ``_CollectionIntrospection`` (introspect.py)."""
            ...

    def _own_block(self, name: str) -> dict:
        """The *name* block of this collection's meta for writing."""
        block = _block(self._meta, name)
        self._meta[name] = block
        return block

    def _drop_key(self, name: str, key: str) -> None:
        """Remove *key* from the *name* block of this collection's meta."""
        _block(self._meta, name).pop(key, None)

    def _keys_in_archives(self) -> dict:
        """``{source: members}``: the key files whose text this collection holds
        from archives, read from the stored text."""
        out: dict = {}
        for c in self._chunks:
            text, source = c.get("text") or "", str(c.get("source") or "")
            if "[file: " not in text or not maybe_archive(source):
                continue
            for m in _MEMBER_RE.finditer(text):
                name = Path(m.group(1)).name
                head = text[m.end():m.end() + 256].encode("utf-8", "ignore")
                if is_secret_index_name(name) and not _is_asciidoc(name, head):
                    out.setdefault(source, set()).add(m.group(1))
        return out

    def _closed_sources(self) -> set:
        """The documents only the owner may search: files that look like keys,
        passwords or certificates and archives holding some. A document another
        key uploaded is none."""
        docs = _block(self._meta, "docs")
        closed = set(self._keys_in_archives())
        seen = set()
        for c in self._chunks:
            source = str(c.get("source") or "")
            if source in seen:
                continue
            seen.add(source)
            name = Path(source.removeprefix("upload:")).name
            head = (c.get("text") or "")[:256].encode("utf-8", "ignore")
            if is_secret_index_name(name) and not _is_asciidoc(name, head):
                closed.add(source)
        return {s for s in closed if not _block(docs, s).get(_BY_KEY)}

    def _archive_choice(self, source: Union[Path, bytes], filename: str, held,
                        wanted) -> Optional[ArchiveKeys]:
        """Which key files of an archive go in: the ones the collection *held*
        already and the *wanted* ones (True: all). None for no archive. Raises
        ``ExtractError`` when the archive cannot be opened."""
        members = archive_key_members(source, filename)
        if members is None:
            return None
        taken = members if wanted is True else members & (set(held) | set(wanted))
        return ArchiveKeys(frozenset(taken), members - taken)

    def _wants_more(self, key: str, source: Union[Path, bytes], filename: str, held,
                    wanted) -> bool:
        """Whether the unchanged archive *key* has key files left out that are
        *wanted*. Records the ones left out when that is not known yet."""
        if key not in _block(self._meta, _ARCHIVE_KEYS):
            try:
                choice = self._archive_choice(source, filename, held, ())
            except ExtractError as e:
                _log.debug("rag: could not list the files in an archive: %s", e)
                return False
            if choice is None:
                return False
            self._note_archive(key, choice)
        left = _block(self._meta, _ARCHIVE_KEYS)[key]
        return bool(left) and (wanted is True or bool(set(left) & set(wanted)))

    def _note_archive(self, key: str, choice: Optional[ArchiveKeys]) -> None:
        if choice is not None:
            self._own_block(_ARCHIVE_KEYS)[key] = sorted(choice.left)

    def _record_left_out(self, walk: FolderWalk, read: Optional[list]) -> bool:
        """Store what *walk* and the reading after it left out, per folder.
        *read*: the ``{"path", "reason"}`` entries of the files that were read
        without success, or None to keep the stored ones. Returns whether a
        folder has a key file its record did not have before."""
        record = self._own_block(_LEFT_OUT)
        chosen = _block(self._meta, _CHOSEN_KEYS)
        new = False
        for root, keys in walk.keys.items():
            before = record.get(root)
            before = before if isinstance(before, dict) else {}
            new = new or bool(set(keys) - set(before.get("keys") or ()))
            top = os.path.normcase(os.path.join(root, ""))
            inside = [i for i in read or () if i["path"] not in chosen
                      and os.path.normcase(i["path"]).startswith(top)]
            record[root] = {
                "at": time.time(), "keys": sorted(keys)[:_MAX_KEYS],
                "unread": _groups(walk.unread.get(root, [])),
                "read": (_groups(inside) if read is not None
                         else _block(before, "read"))}
        return new

    def left_out(self) -> dict:
        """What the indexed folders and archives hold that this collection does
        not: ``keys``, the files that look like keys, passwords or certificates
        (``{"path"}``, plus ``members`` for the ones inside an archive);
        ``other``, ``{"reason", "n", "names"}`` per other reason with some of the
        names; ``at``, when the folder looked at longest ago was looked at; and
        ``recorded``, False when a folder was not looked at yet."""
        return self._left_out_from_meta(self._meta)

    @staticmethod
    def _left_out_from_meta(meta: dict) -> dict:
        roots = _block(meta, "roots")
        records = {r: rec for r, rec in _block(meta, _LEFT_OUT).items()
                   if r in roots and isinstance(rec, dict)}
        docs, chosen = _block(meta, "docs"), _block(meta, _CHOSEN_KEYS)
        keys = {k for rec in records.values() for k in rec.get("keys") or ()}
        listed = [{"path": k} for k in sorted(keys) if k not in docs and k not in chosen]
        listed += [{"path": source, "members": list(left)}
                   for source, left in sorted(_block(meta, _ARCHIVE_KEYS).items()) if left]
        other: dict = {}
        for rec in records.values():
            for part in ("unread", "read"):
                for reason, group in _block(rec, part).items():
                    into = other.setdefault(reason, {"reason": reason, "n": 0, "names": []})
                    into["n"] += group["n"]
                    into["names"] += group["names"]
        for path, reason in chosen.items():
            into = other.setdefault(reason, {"reason": reason, "n": 0, "names": []})
            into["n"] += 1
            into["names"].append(path)
        for group in other.values():
            group["names"] = sorted(set(group["names"]))[:_MAX_NAMES]
        return {"keys": listed,
                "other": sorted(other.values(), key=lambda g: (-g["n"], g["reason"])),
                "at": min((rec.get("at") or 0 for rec in records.values()), default=None),
                "recorded": len(records) == len(roots)}

    def _listed_members(self, key_files: Union[bool, list]) -> Union[bool, dict]:
        """*key_files* of ``add_paths`` as ``{path: key files wanted from that
        archive}``, or the bool it is."""
        if isinstance(key_files, bool):
            return key_files
        archives = _block(self._meta, _ARCHIVE_KEYS)
        return {path: frozenset(archives.get(path) or ()) for path in key_files}

    def check_listed_keys(self, entries: list) -> None:
        """Raises ``ValueError`` naming the first of *entries* that is not the
        path of a file ``left_out()`` lists under ``keys``, or is an upload."""
        listed = {k["path"] for k in self.left_out()["keys"]}
        for entry in entries:
            if entry not in listed:
                raise ValueError(f"Not in the list of files left out: {entry}")
            if entry.startswith("upload:"):
                raise ValueError(f"Uploaded files are not kept, upload it again: {entry}")

    def _forget_left_out_gone(self, is_gone) -> bool:
        """Drop the archive and chosen-file records of files *is_gone* says no
        longer exist; whether any was dropped."""
        dropped = False
        for name in (_ARCHIVE_KEYS, _CHOSEN_KEYS):
            block = _block(self._meta, name)
            for key in [k for k in block if is_gone(k)]:
                del block[key]
                dropped = True
        return dropped

    def _look_locked(self, walk: FolderWalk, files: list,
                     say: ProgressFn) -> dict:
        """Store what *walk* met and the key files in the archives among
        *files*, indexing nothing. MUST run under the write lock after a load."""
        held = self._keys_in_archives()
        for f in files:
            key = str(f)
            if not maybe_archive(f.name):
                continue
            known = _block(self._meta, "docs").get(key) or {}
            try:
                if key in _block(self._meta, _ARCHIVE_KEYS) and known.get("size") == f.stat().st_size:
                    continue
                self._note_archive(key, self._archive_choice(
                    f, f.name, held.get(key, ()), ()))
            except (ExtractError, OSError) as e:
                say(f"could not look into {f.name}: {e}")
        self._forget_left_out_gone(
            lambda k: not k.startswith("upload:") and not os.path.exists(k)
            and any(k.startswith(os.path.join(r, "")) for r in walk.keys))
        self._record_left_out(walk, None)
        return self.left_out()
