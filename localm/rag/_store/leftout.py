# SPDX-License-Identifier: AGPL-3.0-or-later
"""What an add left out of a collection: the record kept per indexed folder, and
the files that look like keys, passwords or certificates, which go in only when
the owner chooses them."""

from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Optional, Union

from localm.models_folder import secret_entries_in

from ..extract import (_ARCHIVE_SUFFIXES, AUDIO_SUFFIXES, EXTRACTABLE_SUFFIXES,
                       ArchiveKeys, ExtractError, NoTextToIndex,
                       archive_key_members, holds_no_key, is_secret_index_name,
                       member_parts)
from .confine import is_own_secret


# meta.json blocks: what was left out per folder, the key files of each archive
# ({"hash", "in", "left", "no_text"}), the chosen key files that hold no text
# (path to reason), and whether a run that was not the owner's met new key files.
_LEFT_OUT = "left_out"
_ARCHIVES = "archive_keys"
_CHOSEN_KEYS = "chosen_keys"
_NEW_KEYS = "new_keys_for_owner"

# Set in the docs entry of a file a key other than the owner's uploaded, and of
# one that went in as a key file.
_BY_KEY = "uploaded_by_key"
_KEY_FILE = "key_file"

# When each folder was last looked at. Not one of the files a snapshot is made of.
_LOOKED_FILE = "looked.json"

# Most names recorded per other reason.
_MAX_NAMES = 50

UNREADABLE_REASON = "could not be read"
NO_TEXT_IN_ARCHIVE_REASON = "key file in an archive, no text could be read"

# The line the archive extractors put before each member's text.
_MEMBER_RE = re.compile(r"^\[file: ([^\n]*)\]\n?", re.MULTILINE)


def maybe_archive(name: str) -> bool:
    """Whether a file named *name* can be read as an archive."""
    suffix = Path(name).suffix.lower()
    return (suffix in _ARCHIVE_SUFFIXES
            or suffix not in EXTRACTABLE_SUFFIXES and suffix not in AUDIO_SUFFIXES)


def names_key_file(path: str) -> bool:
    """Whether *path* names a key file, or one inside an archive as ``no_text``
    writes it."""
    return (is_secret_index_name(member_parts(path)[-1].rpartition(": ")[2])
            or is_own_secret(path))


def _below(path: str, root: str) -> bool:
    return os.path.normcase(path).startswith(os.path.normcase(os.path.join(root, "")))


def _is_key_name(name: str, text: str) -> bool:
    """Whether a file named *name* whose text starts with *text* is a key file."""
    return is_secret_index_name(name) and not holds_no_key(name, text)


def _strings(value) -> list:
    return [v for v in value if isinstance(v, str)] if isinstance(value, list) else []


def _dicts(value) -> dict:
    """The entries of *value* that are objects, by string key."""
    return ({k: v for k, v in value.items() if isinstance(v, dict)}
            if isinstance(value, dict) else {})


def _texts(value) -> dict:
    return ({k: v for k, v in value.items() if isinstance(v, str)}
            if isinstance(value, dict) else {})


def tidy_left_out(meta: dict) -> dict:
    """Bring the blocks of this module in *meta* into their shape, dropping what
    does not fit it. Absent blocks stay absent. Returns *meta*."""
    if _LEFT_OUT in meta:
        meta[_LEFT_OUT] = {root: {"keys": _strings(rec.get("keys")), **{
            part: {reason: {"n": g["n"], "names": _strings(g.get("names"))}
                   for reason, g in _dicts(rec.get(part)).items()
                   if type(g.get("n")) is int}
            for part in ("unread", "read")}}
            for root, rec in _dicts(meta[_LEFT_OUT]).items()}
    if _ARCHIVES in meta:
        meta[_ARCHIVES] = {
            source: {"hash": str(rec.get("hash")), "in": _strings(rec.get("in")),
                     "left": _strings(rec.get("left")), "no_text": _texts(rec.get("no_text"))}
            for source, rec in _dicts(meta[_ARCHIVES]).items()}
    if _CHOSEN_KEYS in meta:
        meta[_CHOSEN_KEYS] = _texts(meta[_CHOSEN_KEYS])
    return meta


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


class KeyRun:
    """The key files one add, upload, re-sync or look meets, and what becomes of
    them. *key_files*: True takes all of them, a dict ``{archive: members}`` these
    members. *owner* False takes none."""

    def __init__(self, coll: Optional[_CollectionLeftOut], owner: bool = True,
                 key_files: Union[bool, dict] = False):
        self.owner = owner
        self._meta = coll._meta if coll is not None else {}
        self._from_text = coll._keys_in_text if coll is not None else dict
        self._in_text: Optional[dict] = None
        self._key_files = key_files if owner else False
        # Per walked folder: every key file met, and every entry left out unread.
        self.keys: dict[str, list] = {}
        self.unread: dict[str, list] = {}
        # Entries left out unread that only the owner is told of.
        self.refused: list = []
        # The key files left out per archive this run met.
        self.archives: dict[str, list] = {}
        self._new = False
        self._key_paths: Optional[set] = None

    def _block(self, name: str) -> dict:
        return self._meta.get(name) or {}

    def folder(self, root: str) -> tuple:
        """The lists of the walked folder *root*: key files met, entries left out."""
        return self.keys.setdefault(root, []), self.unread.setdefault(root, [])

    def takes(self, path: Path) -> bool:
        """Whether a key file a folder walk meets goes in: *key_files* takes it, it
        is in the collection, or it was chosen before."""
        return self.owner and (
            self._key_files is True or str(path) in self._block("docs")
            or str(path) in self._block(_CHOSEN_KEYS))

    def is_key_document(self, source: str) -> bool:
        """Whether the file at *source* was met or listed as a key file. Ask only
        after the folders are walked."""
        if self._key_paths is None:
            self._key_paths = {k for found in self.keys.values() for k in found} | {
                k for rec in self._block(_LEFT_OUT).values() for k in rec["keys"]}
        return source in self._key_paths

    def held(self, source: str) -> frozenset:
        """The key files of the archive *source* that the collection holds, or was
        told to take: from its record while that is of the indexed content, else
        from the stored text."""
        rec = self._block(_ARCHIVES).get(source)
        known = self._block("docs").get(source)
        if rec and (known is None or known.get("hash") == rec["hash"]):
            return frozenset(rec["in"]) | frozenset(rec["no_text"])
        if self._in_text is None:
            self._in_text = self._from_text()
        return frozenset(self._in_text.get(source, ()))

    def _choice(self, source: str, name: str, data: bytes) -> Optional[ArchiveKeys]:
        """Which key files of the archive *data* go in, None for no archive. A
        member with a line break in its name never does. Raises ``ExtractError``
        when the archive cannot be opened."""
        members = archive_key_members(data, name)
        if members is None:
            return None
        taken = self.held(source)
        if self._key_files is True:
            taken = members
        elif self._key_files:
            taken = taken | self._key_files.get(source, frozenset())
        taken = frozenset(m for m in members & taken if "\n" not in m and "\r" not in m)
        return ArchiveKeys(taken, members - taken)

    def _record(self, source: str, digest: str, choice: ArchiveKeys, text: str,
                held: frozenset = frozenset()) -> None:
        """Store which key files of *choice* the collection holds: the ones *text*
        names, and the ones of *held* that gave text before."""
        before = self._block(_ARCHIVES).get(source) or {}
        got = frozenset(_MEMBER_RE.findall(text)) | (held - set(before.get("no_text") or ()))
        left = sorted(choice.left)
        self._new = self._new or bool(set(left) - set(before.get("left") or ()))
        self.archives[source] = left
        self._meta.setdefault(_ARCHIVES, {})[source] = {
            "hash": digest, "in": sorted(choice.taken & got), "left": left,
            "no_text": dict.fromkeys(sorted(choice.taken - got),
                                     NO_TEXT_IN_ARCHIVE_REASON)}

    def wanted_from_unchanged(self, source: str, name: str, digest: str,
                              read: Callable[[], bytes]) -> Optional[ArchiveKeys]:
        """For a document whose content did not change: how to read only the key
        files that are now wanted from it, or None when there are none. Records
        the key files of an archive that has no record of this content."""
        if not self.owner or not maybe_archive(name):
            return None
        rec = self._block(_ARCHIVES).get(source)
        if rec and rec["hash"] == digest and (
                not rec["left"] or not self._key_files or (
                    self._key_files is not True
                    and not self._key_files.get(source, frozenset()) & set(rec["left"]))):
            self.archives[source] = rec["left"]
            return None
        held = self.held(source)
        try:
            choice = self._choice(source, name, read())
        except (ExtractError, OSError):
            return None
        if choice is None:
            return None
        more = choice.taken - held
        if not more:
            self._record(source, digest, choice, "", held)
            return None
        return choice._replace(only=more)

    def read(self, source: str, name: str, digest: str, ready, only: Optional[ArchiveKeys],
             data: Callable[[], bytes], extract: Callable, *, whole: bool = False):
        """``(outcome, ArchiveKeys or None)`` of reading a document: its text or the
        ``ExtractError``. *only*: what ``wanted_from_unchanged`` returned. *ready*:
        a reading made before (``_Ready``), used when it was made with the same
        choice. *extract* gets the choice and, for an archive, its bytes. *whole*
        reads an archive with every key file and records none."""
        choice, content = only, None
        try:
            if not whole and maybe_archive(name):
                content = data()
                if choice is None:
                    choice = self._choice(source, name, content)
            if ready is not None and ready.outcome is not None and ready.keys == choice:
                return ready.outcome, choice
            return extract(choice, content), choice
        except OSError as e:
            return ExtractError(f"Cannot read {name}: {e}"), None
        except ExtractError as e:
            return e, choice

    def note(self, source: str, digest: str, outcome, choice: Optional[ArchiveKeys]) -> None:
        """Record the key files of an archive that was read (see ``read``), and drop
        the record of a document that is no archive any more."""
        opened = isinstance(outcome, (str, NoTextToIndex))
        if choice is not None and opened:
            self._record(source, digest, choice, outcome if isinstance(outcome, str) else "",
                         frozenset() if choice.only is None else choice.taken - choice.only)
        elif opened and source in self._block(_ARCHIVES):
            del self._meta[_ARCHIVES][source]

    def no_text(self) -> list:
        """``{"path", "reason"}`` for each chosen key file inside an archive of this
        run that gave no text."""
        return [{"path": f"{source}: {member}", "reason": reason}
                for source in self.archives
                for member, reason in self._block(_ARCHIVES)[source]["no_text"].items()]

    def tell(self, read: Optional[list]) -> dict:
        """Record what the walked folders hold that the collection does not, and
        return what the owner is told: ``left_out_keys``, ``new_left_out_keys`` and
        ``refused`` (see ``add_paths``); nothing for any other caller. *read*: the
        ``{"path", "reason"}`` entries of the files that were read without success,
        None to keep the recorded ones."""
        docs, chosen = self._block("docs"), self._block(_CHOSEN_KEYS)
        record = self._block(_LEFT_OUT)
        out = {k for found in self.keys.values() for k in found
               if k not in docs and k not in chosen}
        folders = set(record) | set(self.keys)
        for root, keys in self.keys.items():
            before = record.get(root) or {}
            self._new = self._new or bool((set(keys) & out) - set(before.get("keys") or ()))
            inner = [r for r in folders if _below(r, root)]

            def own(items, root=root, inner=inner):
                return [i for i in items if i["path"] not in chosen and _below(i["path"], root)
                        and not any(_below(i["path"], r) for r in inner)]

            self._meta.setdefault(_LEFT_OUT, {})[root] = {
                "keys": sorted(keys), "unread": _groups(own(self.unread.get(root, []))),
                "read": (_groups(own(read)) if read is not None
                         else before.get("read") or {})}
        if not self.owner:
            if self._new:
                self._meta[_NEW_KEYS] = True
            return {}
        self._new = bool(self._meta.pop(_NEW_KEYS, False)) or self._new
        return {"left_out_keys": [{"path": k} for k in sorted(out)] + [
                    {"path": s, "members": left} for s, left in self.archives.items() if left],
                "new_left_out_keys": self._new, "refused": self.refused}


    def look(self, coll: _CollectionLeftOut, archives: list) -> None:
        """Record in *coll*, loaded under its write lock, what this run's walks met.
        *archives*: ``(source, content hash, key files in it or None)`` each."""
        self._meta, self._from_text, self._in_text = coll._meta, coll._keys_in_text, None
        for source, digest, members in archives:
            rec = self._block(_ARCHIVES).get(source)
            if members is None:
                coll._drop_left_out(source)
            elif not rec or rec["hash"] != digest:
                held = self.held(source)
                self._record(source, digest,
                             ArchiveKeys(members & held, members - held), "", held)
        coll._forget_left_out_gone(lambda k: not os.path.exists(k)
                                   and any(_below(k, r) for r in self.keys))
        self.tell(None)


class _CollectionLeftOut:
    """Mixin of ``Collection``: the record of what was left out, and which
    documents hold key files."""

    if TYPE_CHECKING:
        dir: Path
        _meta: dict
        _chunks: list

        def _atomic_write(self, filename: str, content: str) -> None:
            """Provided by ``_CollectionFiles`` (files.py)."""
            ...

    def _keys_in_text(self) -> dict:
        """``{source: members}``: the key files whose text this collection holds
        from archives, read from the stored text."""
        out: dict = {}
        names: dict = {}
        for c in self._chunks:
            text, source = c.get("text") or "", str(c.get("source") or "")
            if "[file: " not in text or not maybe_archive(source):
                continue
            for m in _MEMBER_RE.finditer(text):
                names.setdefault(source, set()).add(m.group(1))
                if _is_key_name(member_parts(m.group(1))[-1], text[m.end():m.end() + 4096]):
                    out.setdefault(source, set()).add(m.group(1))
        for source, held in names.items():
            if own := secret_entries_in(held):
                out.setdefault(source, set()).update(own)
        return out

    def _closed_sources(self) -> set:
        """The documents only the owner may search: key files, and archives holding
        some. A document another key uploaded is none."""
        docs, run = self._meta.get("docs") or {}, KeyRun(self)
        closed: set = set()
        seen: set = set()
        for c in self._chunks:
            source = str(c.get("source") or "")
            if source in seen:
                continue
            seen.add(source)
            entry = docs.get(source) or {}
            if not entry.get(_BY_KEY) and (
                    entry.get(_KEY_FILE)
                    or _is_key_name(member_parts(source.removeprefix("upload:"))[-1],
                                    c.get("text") or "")
                    or (maybe_archive(source) and run.held(source))
                    or (not source.startswith("upload:") and is_own_secret(source))):
                closed.add(source)
        return closed

    def _left_out_state(self) -> list:
        """The blocks of this module as they are now, to compare with later."""
        return [json.dumps(self._meta.get(b)) for b in (
            _LEFT_OUT, _ARCHIVES, _CHOSEN_KEYS, _NEW_KEYS)]

    def _note_looked(self, roots) -> None:
        """Store that *roots* were looked at now."""
        if not roots:
            return
        at = {**self._looked(self.dir), **dict.fromkeys(roots, time.time())}
        self._atomic_write(_LOOKED_FILE, json.dumps(at))

    @staticmethod
    def _looked(coll_dir: Path) -> dict:
        """When each folder was last looked at; empty when that is not known."""
        try:
            at = json.loads((coll_dir / _LOOKED_FILE).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        return ({r: t for r, t in at.items() if isinstance(t, (int, float))}
                if isinstance(at, dict) else {})

    def left_out(self) -> dict:
        """What the indexed folders and archives hold that this collection does
        not: ``keys``, the files that look like keys, passwords or certificates
        (``{"path"}``, plus ``members`` for the ones inside an archive);
        ``other``, ``{"reason", "n", "names"}`` per other reason with some of the
        names; ``at``, when the folder looked at longest ago was looked at, None
        when that is not known; and ``recorded``, False when a folder was not
        looked at yet."""
        return self._left_out_from_meta(self._meta, self.dir)

    @classmethod
    def _left_out_from_meta(cls, meta: dict, coll_dir: Path) -> dict:
        roots = meta.get("roots") if isinstance(meta.get("roots"), dict) else {}
        docs = meta.get("docs") if isinstance(meta.get("docs"), dict) else {}
        meta = tidy_left_out({k: meta[k] for k in (_LEFT_OUT, _ARCHIVES, _CHOSEN_KEYS)
                              if k in meta})
        records = {r: rec for r, rec in (meta.get(_LEFT_OUT) or {}).items() if r in roots}
        chosen, archives = meta.get(_CHOSEN_KEYS) or {}, meta.get(_ARCHIVES) or {}
        keys = {k for root, rec in records.items() for k in rec["keys"]
                if k not in docs and k not in chosen
                and not any(_below(r, root) and _below(k, r) for r in records)}
        other: dict = {}

        def add(reason: str, n: int, names: list) -> None:
            into = other.setdefault(reason, {"reason": reason, "n": 0, "names": []})
            into["n"] += n
            into["names"] = sorted({*into["names"], *names})[:_MAX_NAMES]

        for rec in records.values():
            for reason, group in [*rec["unread"].items(), *rec["read"].items()]:
                add(reason, group["n"], group["names"])
        for path, reason in chosen.items():
            add(reason, 1, [path])
        for source, rec in archives.items():
            for member, reason in rec["no_text"].items():
                add(reason, 1, [f"{source}: {member}"])
        looked = cls._looked(coll_dir)
        return {"keys": [{"path": k} for k in sorted(keys)] + [
                    {"path": source, "members": rec["left"]}
                    for source, rec in sorted(archives.items()) if rec["left"]],
                "other": sorted(other.values(), key=lambda g: (-g["n"], g["reason"])),
                "at": min((looked[r] for r in records if r in looked), default=None),
                "recorded": len(records) == len(roots)}

    def _listed_members(self, key_files: Union[bool, list]) -> Union[bool, dict]:
        """*key_files* of ``add_paths`` as ``{path: key files wanted from that
        archive}``, or the bool it is."""
        if isinstance(key_files, bool):
            return key_files
        archives = self._meta.get(_ARCHIVES) or {}
        return {path: frozenset(archives[path]["left"] if path in archives else ())
                for path in key_files}

    def check_listed_keys(self, entries: list) -> None:
        """Raises ``ValueError`` naming the first of *entries* that is not the
        path of a file ``left_out()`` lists under ``keys``, or is an upload."""
        listed = {k["path"] for k in self.left_out()["keys"]}
        for entry in entries:
            if entry not in listed:
                raise ValueError(f"Not in the list of files left out: {entry}")
            if entry.startswith("upload:"):
                raise ValueError(f"Uploaded files are not kept, upload it again: {entry}")

    def _drop_left_out(self, source: str) -> bool:
        """Drop what is recorded about the document or file *source*; whether there
        was anything."""
        return any([(self._meta.get(name) or {}).pop(source, None) is not None
                    for name in (_ARCHIVES, _CHOSEN_KEYS)])

    def _forget_left_out_gone(self, is_gone) -> bool:
        """``_drop_left_out`` for the files *is_gone* says no longer exist."""
        known = {*(self._meta.get(_ARCHIVES) or ()), *(self._meta.get(_CHOSEN_KEYS) or ())}
        return any([self._drop_left_out(k) for k in known if is_gone(k)])
