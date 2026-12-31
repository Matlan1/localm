# SPDX-License-Identifier: AGPL-3.0-or-later
"""What an add left out of a collection: the record kept per indexed folder, and
the files that look like keys, passwords or certificates, which go in only when
the owner chooses them."""

from __future__ import annotations

import copy
import hashlib
import itertools
import json
import os
import re
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Iterable, Iterator, Optional

from localm.rag import store as _st
from localm.debuglog import logger as _log
from localm.models_folder import data_parts, in_data_copy, secret_entries_in

from ..extract import (_ARCHIVE_SUFFIXES, AUDIO_SUFFIXES, EXTRACTABLE_SUFFIXES,
                       ArchiveKeys, ExtractError, NoTextToIndex,
                       archive_key_members, holds_no_key, is_secret_index_name,
                       member_parts)
from .confine import LocalmFolders, is_credential_path, is_localm_file, is_own_secret, owned_parts
from .names import Names


# meta.json blocks: what was left out per folder, the key files of each archive
# ({"hash", "in", "left", "no_text"}), the chosen key files that hold no text
# (path to reason). ``"new"`` in a record of the first two: the key files left out
# there that the owner was not told of yet. The documents that were removed (path to
# {"at"}, with ``_KEY_FILE`` for a key file and ``"gone"`` while the file does not
# exist): a folder walk leaves them out until the file itself is named.
_LEFT_OUT = "left_out"
_ARCHIVES = "archive_keys"
_CHOSEN_KEYS = "chosen_keys"

_REMOVED = "removed"

# Set in the docs entry of a file a key other than the owner's uploaded, and of
# one that went in as a key file.
_BY_KEY = "uploaded_by_key"
_KEY_FILE = "key_file"

# In the docs entry of an upload only the owner may search: the keys (``principal_id``)
# that sent exactly this content too and may search it as well.
_SENT_BY = "sent_by"

# In a docs entry: the key (``principal_id``) that brought the document, whether that key
# may change only what it added, and the file name it was sent under when the document has
# another. In meta.json: the key that made the collection, and, of one that a key deleted
# or made although it was there with only documents that key is not shown, {"by": [the key
# that made it], empty when it was deleted, "at": when, "name": as typed}.
_BY = "by"
# In the docs entry of a file of a gallery: the key that had made it when it was read.
_FILE_OF = "file_of"
# In the docs entry of a file localm wrote for itself: its place in the data folder when it was
# read, with "/"; "" for one of the folder an update keeps its files in.
_LOCALMS = "localms"
_LIMITED = "limited"
_SENT_AS = "sent_as"
_MADE_BY = "made_by"
# In meta.json: ``note_places`` has gone through the documents.
_PLACES = "places_noted"
_OPENED = "opened"

# When each folder was last looked at. Not one of the files a snapshot is made of.
_LOOKED_FILE = "looked.json"

# Most names recorded per other reason.
_MAX_NAMES = 50

UNREADABLE_REASON = "could not be read"
NO_TEXT_IN_ARCHIVE_REASON = "file with credentials in an archive, no text could be read"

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


def only_owner_is_told(path: str, owner_only: set, shown: Iterable[str] = ()) -> bool:
    """Whether nobody but the owner is told of the file *path*: a document of *owner_only*
    (``Collection.owner_only``), one with the name of a key file or in a credential folder, or
    one localm wrote for itself, but for the documents *shown*, which the key is shown."""
    return (path in owner_only or names_key_file(path) or is_credential_path(path)
            or path not in shown and is_localm_file(path))


def localms_place(source: str, folders: LocalmFolders) -> Optional[str]:
    """What ``_LOCALMS`` is for the file *source* as the disk says now; None for a file that is
    not localm's own. *folders*: one for all files of the same run."""
    from localm.config import home_dir
    if not folders.hold(source) or not is_localm_file(source):
        return None
    return "/".join(data_parts(source, home_dir()))


def _moved_places(docs: dict, sources: list) -> dict:
    """``{source: place}`` of those of *sources* that were read while localm's data folder was
    elsewhere. The path of such a one ends in the place of a file that is in the data folder now;
    what stands before that is gone or was a data folder too; and the file there, or that of
    another of *sources* with the same beginning, has the content that was read. Raises
    ``OSError`` when a file there cannot be read."""
    from localm.config import home_dir
    from localm.models_folder import is_kept_entry, was_data_folder
    home, elsewhere, found, sure = home_dir(), {}, {}, set()
    for source in sources:
        for cut in re.finditer(r"[\\/]", source):
            before, place = source[:cut.end()], source[cut.end():].replace("\\", "/")
            if not is_kept_entry(place.partition("/")[0]) or not os.path.isfile(home / place):
                continue
            if before not in elsewhere:
                elsewhere[before] = not os.path.exists(before) or was_data_folder(before)
            if not elsewhere[before]:
                continue
            found[source] = before, place
            if before not in sure and docs[source].get("size") == os.path.getsize(home / place):
                with open(home / place, "rb") as f:
                    if hashlib.file_digest(f, "sha256").hexdigest() == docs[source].get("hash"):
                        sure.add(before)
            break
    return {source: place for source, (before, place) in found.items() if before in sure}


def note_places(meta: dict) -> bool:
    """Give the documents of *meta* that localm wrote for itself the note ``_LOCALMS``, those
    too that were read while its data folder was elsewhere (``_moved_places``). Goes through them
    once; returns whether it did so now, which it does not while the data folder or a file in it
    cannot be read."""
    from localm.config import home_dir
    docs = meta.get("docs")
    if meta.get(_PLACES) or not isinstance(docs, dict) or docs and not home_dir().is_dir():
        return False
    folders = LocalmFolders() if docs else None
    files = [s for s, e in docs.items() if isinstance(e, dict) and _LOCALMS not in e and not s.startswith("upload:")]
    places = {s: localms_place(s, folders) for s in files}
    try:
        moved = _moved_places(docs, [s for s, place in places.items() if place is None])
    except OSError as e:
        _log.info("RAG collection %r: could not look which documents are localm's own now: %s", meta.get("name"), e)
        moved = None
    for source, place in {**places, **(moved or {})}.items():
        if place is not None:
            docs[source][_LOCALMS] = place
    if moved is not None:
        meta[_PLACES] = True
    return moved is not None


def _own_localm(docs: Any, sender: Optional[str]) -> set:
    """The documents of *docs* (the docs block of meta.json) that localm wrote for itself and the
    key *sender* is shown: a file in what the key may use now (``DataFileOwners.reaches``), and a
    file of a gallery whose text was read while it was that key's (``_FILE_OF``; without that
    note one the key added and has now). One whose place is not in the data folder any more
    counts as lying where it was (``_LOCALMS``). Empty for a key that is gone."""
    from localm.config import home_dir
    from localm.models_folder import data_file_owners
    owners = data_file_owners() if sender and isinstance(docs, dict) else None
    reach = owners.reach(sender) if owners is not None else None
    if owners is None or reach is None:
        return set()

    def made(entry: dict) -> Optional[str]:
        return entry.get(_FILE_OF) or entry.get(_BY)

    maybe = [s for s, e in docs.items() if isinstance(e, dict) and not s.startswith("upload:")
             and (reach or made(e) == sender)]
    try:
        top = os.stat(home_dir()) if maybe else None
    except OSError:
        return set()

    def noted(entry: dict) -> tuple:
        place = entry.get(_LOCALMS)
        return tuple(place.split("/")) if place and isinstance(place, str) and not in_data_copy(place) else ()

    def own(source: str) -> bool:
        parts = owned_parts(source, top) or noted(docs[source])
        return bool(parts) and (owners.reaches(sender, parts) or made(docs[source]) == sender and (
            _FILE_OF in docs[source] or owners.maker(parts) == sender))

    return {s for s in maybe if own(s)}


def upload_name(up: dict) -> str:
    """The file name of the upload *up* (``add_uploads``), "upload" when it has none."""
    return str(up.get("filename") or "").strip() or "upload"


def _marked_name(filename: str, mark) -> str:
    """The document name of the upload *filename* with *mark* in brackets before its ending."""
    base, dot, suffix = filename.rpartition(".")
    if not base:
        base, dot, suffix = filename, "", ""
    return f"upload:{base} ({mark}){dot}{suffix}"


def _archive_told(source: str, members: list, docs: dict) -> dict:
    """What the owner is told of the archive *source* whose key files *members* are left out;
    ``sent_as`` is the name of the uploaded file when the document has another."""
    sent = (docs.get(source) or {}).get(_SENT_AS)
    return {"path": source, "members": members, **({"sent_as": sent} if sent else {})}


def _below(path: str, root: str) -> bool:
    return os.path.normcase(path).startswith(os.path.normcase(os.path.join(root, "")))


def is_key_name(name: str, text: str) -> bool:
    """Whether a file named *name* whose text starts with *text* is a key file."""
    return is_secret_index_name(name) and not holds_no_key(name, text)


def only_for_owner(source: str, entry: dict, archive: Optional[dict],
                   folders: Optional[LocalmFolders] = None) -> Optional[str]:
    """Why only the owner can search the indexed document *source*, as far as its docs
    *entry* and its record *archive* say: "key" for a key file, "localm" for a file localm
    wrote for itself, "inside" for an archive holding key files, None for any other document.
    *folders*: one for all documents that are asked for the same answer."""
    if entry.get(_BY_KEY):
        return None
    name = member_parts(source.removeprefix("upload:"))[-1]
    may_be_localms = not source.startswith("upload:") and (folders or LocalmFolders()).hold(source)
    if (entry.get(_KEY_FILE)
            or is_secret_index_name(name) and not name.lower().endswith(".asc")
            or may_be_localms and is_own_secret(source)):
        return "key"
    if _LOCALMS in entry or may_be_localms and is_localm_file(source):
        return "localm"
    return "inside" if archive and (archive["in"] or archive["no_text"]) else None


class NotThere(ValueError):
    """The collection is not there for the key that writes to it, or was deleted."""

    def __init__(self, name: str) -> None:
        super().__init__(f"No such collection: {name}")


class OnlyReads(ValueError):
    """A key that may only read a collection asked to change it."""

    def __init__(self) -> None:
        super().__init__("This key may only read this collection.")


class NameTaken(ValueError):
    """A key asked for a collection with the name of one it may not use."""

    def __init__(self) -> None:
        super().__init__("This name is not available.")


class NotYours(ValueError):
    """A key that may change only what it added asked to change something else."""

    def __init__(self) -> None:
        super().__init__("This was not added with this key.")


def senders(entry: dict) -> list:
    """The keys that may search the document of *entry* besides the owner (``_SENT_BY``)."""
    sent = entry.get(_SENT_BY)
    return sent if isinstance(sent, list) else []


def tidy_left_out(meta: dict) -> dict:
    """Drop the blocks of this module from *meta* that are not an object, and the
    records in them that are none. Returns *meta*."""
    for name in (_LEFT_OUT, _ARCHIVES, _CHOSEN_KEYS, _REMOVED):
        if name in meta and not isinstance(meta[name], dict):
            del meta[name]
        elif name != _CHOSEN_KEYS and any(not isinstance(r, dict) for r in meta.get(name, {}).values()):
            meta[name] = {p: rec for p, rec in meta[name].items() if isinstance(rec, dict)}
    return meta


def opened_block(meta: dict) -> dict:
    """The ``_OPENED`` block of *meta*; empty when there is none or it is damaged."""
    block = meta.get(_OPENED)
    if (isinstance(block, dict) and isinstance(block.get("by"), list)
            and isinstance(block.get("at"), (int, float)) and isinstance(block.get("name"), str)):
        return block
    return {}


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


def _known_names(meta: dict) -> Names:
    """The names of the documents, removed files, chosen key files and folders in *meta*."""
    roots = meta.get("roots")
    return Names([p for name in ("docs", _REMOVED, _CHOSEN_KEYS) for p in meta.get(name) or ()],
                 roots if isinstance(roots, dict) else ())


def _present(path: str, names: list, docs: dict, with_vectors: frozenset) -> str:
    """Which of *names*, spellings of the file *path*, has its present text: the one read
    from the file as it is now, else from the newest one. Of the same content one of
    *with_vectors* goes first."""
    try:
        stat = os.stat(path)
        now = (stat.st_size, stat.st_mtime)
    except OSError:
        now = None

    def rank(name: str) -> tuple:
        at = docs[name].get("mtime")
        return ((docs[name].get("size"), at) == now, at if isinstance(at, (int, float)) else 0)

    best = max(names, key=rank)
    content = docs[best].get("hash")
    return next((n for n in names if content and docs[n].get("hash") == content
                 and n in with_vectors), best)


class KeyRun:
    """The key files one add, upload, re-sync or look meets, and what becomes of them.
    *key_files* True takes all of them. *owner* False takes none. *named*: the
    resolved paths of files the caller named as key files (see ``add_paths``)."""

    def __init__(self, coll: Optional[_CollectionLeftOut], owner: bool = True,
                 key_files: bool = False, named: Iterable[str] = ()):
        self.owner = owner
        self._meta = coll._meta if coll is not None else {}
        self._from_text = coll._keys_in_text if coll is not None else dict
        self._in_text: Optional[dict] = None
        self._key_files = owner and key_files
        self._named = named
        # Per walked folder: every key file met, and every entry left out unread.
        self.keys: dict[str, list] = {}
        self.unread: dict[str, list] = {}
        # Entries left out unread that only the owner is told of.
        self.refused: list = []
        # The key files left out per archive this run met.
        self.archives: dict[str, list] = {}
        # The removed documents a walk met and left out, key files not among them.
        self.stay_out: set = set()
        # Whether a walk left out a file localm wrote for itself.
        self.localm_left = False
        # The key that may change only what it added, of whose run this is.
        self.limited_to: Optional[str] = None
        # Walked folders that are no root of the collection: what they hold is not recorded.
        # And the key files met in each.
        self.parts: set = set()
        self._part_keys: dict[str, list] = {}
        self._key_paths: Optional[set] = None
        self._names: Optional[Names] = None

    def _block(self, name: str) -> dict:
        return self._meta.get(name) or {}

    def _known(self) -> Names:
        if self._names is None:
            self._names = _known_names(self._meta)
        return self._names

    def known_file(self, path: Path) -> Path:
        """The file *path*, resolved, under the name the collection has it by."""
        return Path(self._known().file(str(path)))

    def known_folder(self, path: Path) -> Path:
        """The folder *path*, resolved, under the name the collection has it by."""
        return Path(self._known().folder(str(path)))

    def folder(self, root: str) -> tuple:
        """The lists of the walked folder *root*: key files met, entries left out."""
        if root in self.parts:
            return self._part_keys.setdefault(root, []), []
        return self.keys.setdefault(root, []), self.unread.setdefault(root, [])

    def takes(self, path: Path) -> bool:
        """Whether a key file a folder walk meets goes in: *key_files* takes it, it
        is in the collection, or it was chosen before."""
        return self.owner and (
            self._key_files or str(path) in self._block("docs")
            or str(path) in self._block(_CHOSEN_KEYS))

    def was_removed(self, path: Path) -> bool:
        """Whether the document *path* was removed and is not in the collection again. What
        a key removed that may change only what it added counts for that key alone."""
        rec = self._block(_REMOVED).get(str(path))
        return (rec is not None and rec.get(_BY) in (None, self.limited_to)
                and str(path) not in self._block("docs"))

    def kept_out_by_another(self, path: Path) -> bool:
        """Whether *path* was removed by somebody who may remove everything, so that the key
        ``limited_to`` may not take it in again."""
        rec = self._block(_REMOVED).get(str(path))
        return (rec is not None and _BY not in rec
                and str(path) not in self._block("docs"))

    def take_back(self, files: list) -> None:
        """Forget that *files*, which go in now, were removed; one that was a key file
        goes in as one. Call before ``is_key_document`` is asked."""
        records = {str(f): self._block(_REMOVED).pop(str(f), {}) for f in files}
        self._named = {*self._named, *(p for p, rec in records.items() if rec.get(_KEY_FILE))}
        self.stay_out.difference_update(records)

    def is_key_document(self, source: str) -> bool:
        """Whether the file at *source* was named, met, listed or chosen as a key
        file. Ask only after the folders are walked: of these the walk counts, not
        what was listed before."""
        if self._key_paths is None:
            self._key_paths = {str(self.known_file(Path(n))) for n in self._named}.union(
                self._block(_CHOSEN_KEYS), *self.keys.values(), *self._part_keys.values(),
                *([k for k in rec["keys"] if not any(_below(k, p) for p in self.parts)]
                  for root, rec in self._block(_LEFT_OUT).items() if root not in self.keys))
        return source in self._key_paths

    def mark_documents(self) -> bool:
        """Mark the documents of the collection that ``is_key_document`` names; whether
        one was not marked yet."""
        new = [entry for source, entry in self._block("docs").items()
               if self.is_key_document(source) and not entry.get(_KEY_FILE)]
        for entry in new:
            entry[_KEY_FILE] = True
        return bool(new)

    def is_kept_for_owner(self, source: str, name: str) -> bool:
        """Whether this run leaves the document *source* as it is because it is a key
        file or an archive holding some, and the run is not the owner's."""
        return not self.owner and bool(
            (self._block("docs").get(source) or {}).get(_KEY_FILE)
            or maybe_archive(name) and self.held(source))

    def is_owners_upload(self, source: str, digest: str) -> bool:
        """Whether the upload *source* with the content *digest* is one the collection has
        as the owner's, or as nobody's, and the run is another key's."""
        known = self._block("docs").get(source) or {}
        return not self.owner and known.get("hash") == digest and not known.get(_BY_KEY)

    def upload_marks(self, source: str, digest: str, text: str, closed: bool,
                     sender: Optional[str], sent_as: Optional[str] = None) -> dict:
        """The marks of the docs entry of the upload *source* that was read now. *sent_as*: the
        name it was sent under when the document has another. Who may
        search unchanged content stays as it is, plus *sender* when it is *closed*."""
        known = self._block("docs").get(source) or {}
        if known.get("hash") != digest:
            known = {}
        if not self.owner and not self.is_owners_upload(source, digest):
            return {_BY_KEY: True}
        sent = [*senders(known), *([sender] if closed and sender else [])]
        name = member_parts(sent_as or source.removeprefix("upload:"))[-1]
        return {**({_KEY_FILE: True} if known.get(_KEY_FILE)
                   or self.owner and is_key_name(name, text) else {}),
                **({_SENT_BY: list(dict.fromkeys(sent))} if sent else {})}

    def leaves_out(self, source: str) -> bool:
        """Whether the archive *source* holds key files the collection does not."""
        return bool((self._block(_ARCHIVES).get(source) or {}).get("left"))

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
        taken = members if self._key_files else members & self.held(source)
        taken = frozenset(m for m in taken if "\n" not in m and "\r" not in m)
        return ArchiveKeys(taken, members - taken)

    def _record(self, source: str, digest: str, choice: ArchiveKeys, text: str,
                held: frozenset = frozenset()) -> None:
        """Store which key files of *choice* the collection holds: the ones *text*
        names, and the ones of *held* that gave text before."""
        before = self._block(_ARCHIVES).get(source) or {}
        got = frozenset(_MEMBER_RE.findall(text)) | (held - set(before.get("no_text") or ()))
        left = sorted(choice.left)
        self.archives[source] = left
        self._meta.setdefault(_ARCHIVES, {})[source] = {
            "hash": digest, "in": sorted(choice.taken & got), "left": left,
            "no_text": dict.fromkeys(sorted(choice.taken - got),
                                     NO_TEXT_IN_ARCHIVE_REASON),
            **self._untold(set(left), before, "left")}

    @staticmethod
    def _untold(left: set, before: dict, name: str) -> dict:
        """``{"new": names}``, the key files *left* out of a folder or archive that the
        owner was not told of: not in the list *name* of its record *before*, or in its
        ``"new"``. Empty when there are none."""
        new = (left - set(before.get(name) or ())) | (left & set(before.get("new") or ()))
        return {"new": sorted(new)} if new else {}

    def wanted_from_unchanged(self, source: str, name: str, digest: str,
                              read: Callable[[], bytes]) -> Optional[ArchiveKeys]:
        """For a document whose content did not change: how to read only the key
        files that are now wanted from it, or None when there are none. Records
        the key files of an archive that has no record of this content."""
        if not self.owner or not maybe_archive(name):
            return None
        rec = self._block(_ARCHIVES).get(source)
        if rec and rec["hash"] == digest and not (rec["left"] and self._key_files):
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
        choice. *extract* gets the choice and, for an archive, its bytes; what it
        raises besides ``ExtractError``, as from a progress callback, is raised.
        *whole* reads an archive with every key file and records none."""
        choice, content = only, None
        try:
            if not whole and maybe_archive(name):
                try:
                    content = data()
                    if choice is None:
                        choice = self._choice(source, name, content)
                except OSError as e:
                    return ExtractError(f"Cannot read {name}: {e}"), None
            if ready is not None and ready.outcome is not None and ready.keys == choice:
                return ready.outcome, choice
            return extract(choice, content), choice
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
        return [{"path": f"{source}: {member}", "reason": NO_TEXT_IN_ARCHIVE_REASON}
                for source in self.archives
                for member in self._block(_ARCHIVES)[source]["no_text"]]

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
            inner = [r for r in folders if _below(r, root)]

            def own(items, root=root, inner=inner):
                return [i for i in items if i["path"] not in chosen and _below(i["path"], root)
                        and not any(_below(i["path"], r) for r in inner)]

            self._meta.setdefault(_LEFT_OUT, {})[root] = {
                "keys": sorted(keys), "unread": _groups(own(self.unread.get(root, []))),
                "read": _groups(own(read)) if read is not None else before.get("read") or {},
                **self._untold(set(keys) & out, before, "keys")}
        for path, rec in self._block(_REMOVED).items():
            if any(_below(path, root) for root in self.keys):
                rec.pop("gone", None)
                if not os.path.exists(path):
                    rec["gone"] = True
        if not self.owner:
            return {}
        told = [self._block(_LEFT_OUT)[r] for r in self.keys] + [
            self._block(_ARCHIVES)[s] for s in self.archives]
        new = any([rec.pop("new", None) for rec in told])
        return {"left_out_keys": [{"path": k} for k in sorted(out)] + [
                    _archive_told(s, left, docs) for s, left in self.archives.items() if left],
                "new_left_out_keys": new, "refused": self.refused}

    def look(self, coll: _CollectionLeftOut, archives: list) -> None:
        """Record in *coll*, loaded under its write lock, what this run's walks met.
        *archives*: ``(source, content hash, key files in it or None)`` each. The record
        of an indexed archive whose file changed stays: it is that of the indexed text."""
        self._meta, self._from_text, self._in_text = coll._meta, coll._keys_in_text, None
        self._names = None
        for source, digest, members in archives:
            rec = self._block(_ARCHIVES).get(source)
            known = self._block("docs").get(source)
            if known and known.get("hash") != digest:
                continue
            if members is None:
                self._block(_ARCHIVES).pop(source, None)
            elif not rec or rec["hash"] != digest:
                held = self.held(source)
                self._record(source, digest,
                             ArchiveKeys(members & held, members - held), "", held)
            else:
                self.archives[source] = rec["left"]
        coll._forget_left_out_gone(lambda k: not os.path.exists(k)
                                   and any(_below(k, r) for r in self.keys))
        self.tell(None)


class _CollectionLeftOut:
    """Mixin of ``Collection``: the record of what was left out, and which
    documents hold key files."""

    if TYPE_CHECKING:
        dir: Path
        name: str
        _base: Path
        _meta: dict
        _chunks: list

        def _atomic_write(self, filename: str, content: str) -> None:
            """Provided by ``_CollectionFiles`` (files.py)."""
            ...

        @classmethod
        def _peek_meta(cls, name: str, base: Optional[Path] = None) -> Optional[tuple]:
            """Provided by ``_CollectionIntrospection`` (introspect.py)."""
            ...

        def _sources_with_vectors(self) -> frozenset:
            """Provided by ``_CollectionIndexing`` (indexing.py)."""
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
                if is_key_name(member_parts(m.group(1))[-1], text[m.end():m.end() + 4096]):
                    out.setdefault(source, set()).add(m.group(1))
        for source, held in names.items():
            if own := secret_entries_in(held):
                out.setdefault(source, set()).update(own)
        return out

    def owner_only(self) -> set:
        """The indexed key files and files localm wrote for itself, as far as meta.json says
        (``only_for_owner``): documents nobody but the owner, and who sent them too, is told of."""
        return self._hidden_in(self._meta, "")

    def hidden_from(self, sender: Optional[str]) -> set:
        """The documents the key *sender* is not shown: those of ``owner_only`` it did not send too.
        None, the owner, is shown everything."""
        return self._hidden_in(self._meta, sender)

    @staticmethod
    def _each_hidden(meta: dict, sender: str) -> Iterator[tuple]:
        """``(source, whether the key *sender* is not shown it)`` of each document of *meta*,
        worked out one after another."""
        archives, docs = tidy_left_out(dict(meta)).get(_ARCHIVES) or {}, meta.get("docs")
        docs = docs if isinstance(docs, dict) else {}
        folders, own = LocalmFolders(), None
        for source, entry in docs.items():
            why = None
            if isinstance(entry, dict) and sender not in senders(entry):
                why = only_for_owner(source, entry, archives.get(source), folders)
            if why == "localm" and own is None:
                own = _own_localm(docs, sender)
            yield source, why == "key" or why == "localm" and source not in own

    @classmethod
    def _hidden_in(cls, meta: dict, sender: Optional[str]) -> set:
        return set() if sender is None else {source for source, hidden in cls._each_hidden(meta, sender) if hidden}

    def is_shown_to(self, sender: Optional[str]) -> bool:
        """Whether the collection is there for the key *sender*: not when only other keys
        may use it (``may_use``), not when it holds only
        documents that key is not shown, and not when it is empty and a key deleted it,
        unless a key made one of this name since."""
        return _st.may_use(self.name, sender, self._base) and self._shown_in(self._meta, sender)

    @classmethod
    def _shown_in(cls, meta: dict, sender: Optional[str]) -> bool:
        docs, opened = meta.get("docs"), opened_block(meta)
        if sender is None or not isinstance(docs, dict) or opened.get("by"):
            return True
        return not all(hidden for _source, hidden in cls._each_hidden(meta, sender)) if docs else not opened

    def _upload_key(self, filename: str, digest: str, sender: Optional[str],
                    limited: bool) -> str:
        """Under which name the upload *filename* of the key *sender* goes in: the one its
        own upload of that name has, ``upload:<filename>`` before one with a number unless
        just this content is there under that, else ``upload:<filename>``, also when just
        this content is there under it. Not that one, but the same with a number, when it is that of an
        upload the key sent under another name, or *limited* and another's document has it.
        A name of a key file, and one of a document the key is not shown, gets a code that
        follows from the key."""
        plain = f"upload:{filename}"
        docs = self._meta["docs"]
        renamed = [key for key, entry in docs.items()
                   if entry.get(_BY) == sender and entry.get(_SENT_AS) == filename]
        same = next((key for key in renamed if docs[key].get("hash") == digest), None)
        if same is not None and (docs.get(plain) or {}).get("hash") != digest:
            return same
        known = docs.get(plain) or {}
        own = known.get(_BY) == sender
        if sender is None or known and own and not known.get(_SENT_AS):
            return plain
        if known and known.get("hash") == digest:
            return plain
        if renamed:
            return renamed[0]
        hidden = plain in self.hidden_from(sender)
        if hidden or not known and is_secret_index_name(member_parts(filename)[-1]):
            code = hashlib.sha256(f"{sender}/{filename}".encode("utf-8", "replace")).hexdigest()
            return next(k for n in range(4, 65) for k in [_marked_name(filename, code[:n])] if k not in docs)
        if not known or not limited and not own:
            return plain
        return self._name_beside(filename)

    def _name_beside(self, filename: str) -> str:
        """The first name with a number, from 2 on, under which no upload *filename* is there."""
        docs = self._meta["docs"]
        return next(k for n in itertools.count(2) for k in [_marked_name(filename, n)] if k not in docs)

    def upload_conflicts(self, uploads: list, *, sender: Optional[str] = None,
                         limited: bool = False) -> dict:
        """``{document: content hash}`` of the documents whose text the *uploads*
        (``add_uploads``) of the key *sender* would replace with another. Reads meta.json
        alone; empty when it cannot be read."""
        found = self._peek_meta(self.name, self._base)
        if found is None or not isinstance(found[2].get("docs"), dict):
            return {}
        view = copy.copy(self)
        view._meta = found[2]
        docs, out = view._meta["docs"], {}
        for up in uploads:
            digest = hashlib.sha256(up.get("data") or b"").hexdigest()
            key = view._upload_key(upload_name(up), digest, sender, limited)
            if key in docs and docs[key].get("hash") != digest:
                out[key] = docs[key].get("hash")
        return out

    def _closed_sources(self, sender: Optional[str] = None) -> set:
        """The documents only the owner may search: key files, archives holding some, and
        files localm wrote for itself. A document another key uploaded is none, nor one the key *sender* sent too."""
        docs, run = self._meta.get("docs") or {}, KeyRun(self)
        own, folders = _own_localm(docs, sender), LocalmFolders()
        closed: set = set()
        seen: set = set()
        for c in self._chunks:
            source = str(c.get("source") or "")
            if source in seen:
                continue
            seen.add(source)
            entry = docs.get(source) or {}
            in_data = not source.startswith("upload:") and folders.hold(source)
            if not entry.get(_BY_KEY) and not (sender and sender in senders(entry)) and (
                    entry.get(_KEY_FILE)
                    or is_key_name(member_parts(source.removeprefix("upload:"))[-1],
                                    c.get("text") or "")
                    or (maybe_archive(source) and run.held(source))
                    or in_data and is_own_secret(source)
                    or source not in own and (_LOCALMS in entry or in_data and is_localm_file(source))):
                closed.add(source)
        return closed

    def _left_out_state(self) -> list:
        """The blocks of this module as they are now, to compare with later."""
        return [json.dumps(self._meta.get(b)) for b in (
            _LEFT_OUT, _ARCHIVES, _CHOSEN_KEYS, _REMOVED)]

    def _note_looked(self, roots) -> None:
        """Store that *roots* were looked at now. A write that fails is logged."""
        if not roots:
            return
        at = {**self._looked(self.dir), **dict.fromkeys(roots, time.time())}
        try:
            self._atomic_write(_LOOKED_FILE, json.dumps(at))
        except OSError as e:
            _log.warning("RAG collection %r: could not store when its folders were "
                         "looked at: %s", self.dir.name, e)

    @staticmethod
    def _looked(coll_dir: Path) -> dict:
        """When each folder was last looked at; empty when that is not known."""
        try:
            at = json.loads((coll_dir / _LOOKED_FILE).read_text(encoding="utf-8"))
        except (OSError, ValueError, RecursionError):
            return {}
        return ({r: t for r, t in at.items() if type(t) in (int, float)}
                if isinstance(at, dict) else {})

    def left_out(self) -> dict:
        """What the indexed folders and archives hold that this collection does
        not: ``keys``, the files that look like keys, passwords or certificates
        (``{"path"}``, plus ``members`` for the ones inside an archive);
        ``other``, ``{"reason", "n", "names"}`` per other reason with some of the
        names; ``removed``, the paths of the documents that were removed and stay out,
        but for the ones in ``keys`` and the files that do not exist; ``at``, when the folder looked at longest ago was looked at, None
        when that is not known of every folder; and ``recorded``, False when a folder was not
        looked at yet."""
        return self._left_out_from_meta(self._meta, self.dir)

    @classmethod
    def _left_out_from_meta(cls, meta: dict, coll_dir: Path) -> dict:
        roots, docs = (block if isinstance(block, dict) else {}
                       for block in (meta.get("roots"), meta.get("docs")))
        meta = tidy_left_out({k: meta[k] for k in (_LEFT_OUT, _ARCHIVES, _CHOSEN_KEYS, _REMOVED)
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
            for member in rec["no_text"]:
                add(NO_TEXT_IN_ARCHIVE_REASON, 1, [f"{source}: {member}"])
        looked = cls._looked(coll_dir)
        return {"keys": [{"path": k} for k in sorted(keys)] + [
                    _archive_told(source, rec["left"], docs)
                    for source, rec in sorted(archives.items()) if rec["left"]],
                "other": sorted(other.values(), key=lambda g: (-g["n"], g["reason"])),
                "removed": sorted(p for p, rec in (meta.get(_REMOVED) or {}).items()
                                  if _BY not in rec and p not in docs and p not in keys and not rec.get("gone")),
                "at": min(looked[r] for r in roots) if roots and set(roots) <= set(looked) else None,
                "recorded": len(records) == len(roots)}

    def _join_doubles(self) -> bool:
        """Make one document of those that are one file under several spellings (``Names``),
        under the first; whether there were any. It is a key file when one of them was. A
        document wins over the record that it was removed. Caller must hold the locks and,
        when True, save text and records."""
        docs, removed, chosen = (self._meta.get(k) or {} for k in ("docs", _REMOVED, _CHOSEN_KEYS))
        names, roots, run = _known_names(self._meta), self._meta.get("roots"), KeyRun(self)
        roots = roots if isinstance(roots, dict) else {}
        doubled = [r for r in roots if names.folder(r) != r]
        for root in doubled:
            del roots[root]
            (self._meta.get(_LEFT_OUT) or {}).pop(root, None)
        text_from: dict[str, str] = {}
        gone: set[str] = set()
        doubles = [group for group in names.doubles()
                   if all(isinstance(docs.get(n, {}), dict) for n in group)]
        with_vectors = self._sources_with_vectors() if doubles else frozenset()
        for first, *others in doubles:
            both = [n for n in (first, *others) if n in docs]
            is_key = any(rec.get(n, {}).get(_KEY_FILE) for rec in (docs, removed) for n in (first, *others))
            if len(both) > 1:
                text = _present(first, both, docs, with_vectors)
                self._join_archives(run, first, both, text)
                same = len({docs[n].get(_BY) for n in both}) == 1
                docs[first] = {k: v for k, v in docs[text].items()
                               if k != "missing" and (same or k not in (_BY, _LIMITED))}
                text_from[text] = first
                gone.update(both)
            for other in others:
                docs.pop(other, None)
                removed.pop(other, None)
                self._drop_left_out(other)
            if is_key:
                (docs if first in docs else removed)[first][_KEY_FILE] = True
        gone.difference_update(text_from)
        if text_from:
            keep = [i for i, c in enumerate(self._chunks) if c.get("source") not in gone]
            self._chunks = [{**c, "source": text_from.get(c.get("source"), c.get("source"))}
                            for c in (self._chunks[i] for i in keep)]
            if self._vectors is not None:
                self._vectors = [self._vectors[i] for i in keep]
        return bool(doubled or doubles)

    def _join_archives(self, run: KeyRun, first: str, both: list, text: str) -> None:
        """Record for *first*, one of the spellings *both* of a file, the key files that the
        collection holds of the archive in any of them. When the *text* that stays has not
        all of them, the archive is read again."""
        archives, docs = self._meta.setdefault(_ARCHIVES, {}), self._meta["docs"]
        held = frozenset().union(*(run.held(n) for n in both))
        record = archives.get(text)
        if held - run.held(text):
            record = {"hash": None, "in": sorted(held), "left": [], "no_text": {}}
            docs[text]["hash"] = None
        if record is not None:
            archives[first] = record
        else:
            archives.pop(first, None)

    def _note_removed(self, source: str, by: Optional[str] = None) -> None:
        """Record that the document *source* is taken out now, so that it stays out, for the
        key *by* alone when given. Not for an upload. Call while it is still in the
        collection."""
        if source.startswith("upload:"):
            return
        entry = self._meta["docs"][source]
        missing = isinstance(entry, dict) and entry.get("missing")
        self._meta.setdefault(_REMOVED, {})[source] = {
            "at": time.time(), **({_BY: by} if by else {}),
            **({_KEY_FILE: True} if isinstance(entry, dict)
               and only_for_owner(source, entry, None) == "key" else {}),
            **({"gone": True} if missing else {})}

    def _forget_removed(self, folder: str) -> None:
        """Drop the records of the removed documents in *folder*."""
        removed = self._meta.get(_REMOVED) or {}
        for path in [p for p in removed if _below(p, folder)]:
            del removed[path]

    def _drop_left_out(self, source: str) -> bool:
        """Drop what is recorded about the document or file *source*; whether there
        was anything."""
        return any([(self._meta.get(name) or {}).pop(source, None) is not None
                    for name in (_ARCHIVES, _CHOSEN_KEYS)])

    def _forget_left_out_gone(self, is_gone) -> bool:
        """``_drop_left_out`` for the files *is_gone* says no longer exist. Of an archive
        still indexed with key files the record says only which, until it is read again."""
        docs, archives = self._meta.get("docs") or {}, self._meta.get(_ARCHIVES) or {}
        changed = False
        for k in {*archives, *(self._meta.get(_CHOSEN_KEYS) or ())}:
            rec = archives.get(k)
            if not is_gone(k) or rec and rec["hash"] is None:
                continue
            changed = True
            if rec and k in docs and (rec["in"] or rec["no_text"]):
                archives[k] = {**rec, "hash": None, "left": [], "new": []}
            else:
                self._drop_left_out(k)
        return changed
