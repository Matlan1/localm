# SPDX-License-Identifier: AGPL-3.0-or-later
"""
Persistent document collections ("knowledge bases").

Layout - one directory per collection under ``<data dir>/rag/``, or under
``<data dir>/rag/closed.d/`` when only some keys, or only the owner, may use it.
``<data dir>/rag/<name>.keys`` names these keys and what each may do (``only_keys``).
In the directory:

    rag/<name>/meta.json      {"name", "created",
                               "docs": {path: {mtime, size, chunks}},
                               "roots": {folder: {"added": ts}},
                               "left_out": see ``_store/leftout.py``}
    rag/<name>/chunks.jsonl   one chunk per line: {"source", "pos", "text"}
    rag/<name>/vectors.json   optional: {"dim", "vectors": [[...]|null, ...]}
                              aligned with chunks.jsonl line order

    The three are saved as one change; see ``_store/commit.py``.

``roots`` records the FOLDERS that were indexed, alongside the per-file ``docs``
entries the folder walk produced. ``resync()`` re-walks these roots through the
ordinary incremental path.

Collections are explicit user data (like generated images): indexing writes
to disk in every session mode. Rewrites are whole-file + atomic rename.

Retrieval is hybrid: BM25 always; when vectors exist for (almost) all chunks
and the caller can embed the query, scores become an equal blend of
max-normalised BM25 and cosine similarity. Those scores are relative to the
best chunk; ``query(relevant_only=True)`` additionally drops hits below an
absolute relevance floor, so an unrelated query returns nothing.
"""

from __future__ import annotations

import contextlib
import errno
import hashlib
import itertools
import json
import logging
import os  # noqa: F401
import re
import secrets
import shutil
import time
import weakref
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Optional

from localm.jsonl import split_jsonl  # noqa: F401
from localm.pathsafe import is_unc_or_device_path
from localm.storekit import NamespaceLockRegistry, atomic_write as _storekit_atomic_write, retry_refused
from .bm25 import BM25
from .collection_lock import (CollectionLockedError, collection_write_lock,
                              lock_path_for, wait_budget)
from .extract import ExtractError, archive_key_members, extract_bytes  # noqa: F401
from ._store.cache import (  # noqa: F401
    _COLLECTION_CACHE, _COLLECTION_CACHE_MAX_BYTES, _FLOAT_BYTES, _INT_BYTES,
    _JSON_CONTAINERS, _MAX_CACHED_COLLECTIONS, _POSTING_BYTES, _PROXY_BYTES,
    _Snapshot, _SnapshotCache, _bm25_nbytes, _cache_key,
    _collection_cache_fingerprint, _copy_json, _files_changing, _freeze_rows,
    _freeze_snapshot, _get_cached_collection_data, _invalidate_collection_cache,
    _json_nbytes)
from ._store.commit import finish_save
from ._store.confine import (  # noqa: F401
    _INDEX_MODES, _SENSITIVE_HOME_SUBDIRS, _SENSITIVE_NAMES, ConfinementError,
    _network_drives_allowed_fresh, _path_within, confine_index_path,
    floor_refusal, indexing_policy)
from ._store.embedding import _CollectionEmbedding
from ._store.files import (  # noqa: F401
    _STATS_CACHE_KEY, _WARNED_DEGRADES, _CollectionFiles, _plain_chunks,
    _plain_rows)
from ._store.indexing import (  # noqa: F401
    _MAX_WALK_DEPTH, _SKIP_DIRS, _CollectionIndexing, _walk_files)
from ._store.introspect import _CollectionIntrospection
from ._store.shown import namer, shared_names
from ._store.leftout import (_BY, _MADE_BY, _OPENED, KeyRun, NameTaken,
                             NotThere, NotYours, OnlyReads, _below,
                             _CollectionLeftOut, maybe_archive, opened_block)
from ._store.provenance import (  # noqa: F401
    _provenance_excludable, collection_provenance_note,
    collection_provenance_report, lexical_only_collection_names)
from ._store.resync import _CollectionResync
from ._store.search import (  # noqa: F401
    _CONVERSATION_REF_RE, LEXICAL_RELEVANCE_COVERAGE, RELEVANCE_FLOORS,
    _CollectionSearch, refers_to_conversation)
from ._store.sidecar import (  # noqa: F401
    _MAX_REJECTED_KEPT, _REJECTED_VECTORS, _CollectionSidecar)
from ._store.types import (  # noqa: F401
    ClassifyFn, DescribeImageFn, EmbedFn, EmbeddingLossRefused,
    EmbedTextRefused, ProgressFn, TranscribeAudioFn,
    left_out_sentence, not_indexed_summary, removed_sentence)
from ._store.vectors import (  # noqa: F401
    _NUMPY_DEGRADE_LOGGED, _NUMPY_IS_STUB, _cosine, _first_dim, _maxnorm, _numpy,
    _vectors_finite, _warn_numpy_degrade, _well_formed_vectors)


_log = logging.getLogger(__name__)

# Printable, 1-64 characters, no control chars, no path separators, no
# Windows-reserved punctuation, and no ".". See
# test_dot_rejected_would_collide_with_lock_sibling.
_NAME_RE = re.compile(r'\A[^\x00-\x1f\x7f./\\:*?"<>|]{1,64}\Z')


# Windows reserved device names: they match _NAME_RE but mkdir raises on them.
_RESERVED_NAMES = {"con", "prn", "aux", "nul",
                   *(f"com{i}" for i in range(1, 10)),
                   *(f"lpt{i}" for i in range(1, 10))}


def rag_dir() -> Path:
    from localm.config import home_dir
    return home_dir() / "rag"


# The folder below rag/ in which the collections that not every key may use lie: no name a
# collection can have, and one Windows gives no second, short name to.
_CLOSED_DIR = "closed.d"


def collection_dir(name: str, base: Optional[Path] = None) -> Path:
    """Where the collection *name* (a checked name) lies: in ``_CLOSED_DIR`` when it has a
    folder there, else directly below *base*, whether it exists or not."""
    base = base or rag_dir()
    closed = base / _CLOSED_DIR / name
    return closed if closed.is_dir() else base / name


def _keys_file(name: str, base: Optional[Path]) -> Path:
    return (base or rag_dir()) / f"{name}.keys"


READ, WRITE = "read", "write"


def only_keys(name: str, base: Optional[Path] = None) -> Optional[dict]:
    """``{key: READ or WRITE}``: the keys (``principal_id``) that may use the collection *name*
    (its own name) besides the owner, and whether each may only read it or change it as well;
    None: every key with Knowledge. Empty when the file that says so cannot be
    read, or is missing for a collection in ``_CLOSED_DIR``. In the file a key that may write
    stands as its id, one that may only read as ``[id, "read"]``; READ holds for one that
    stands there as both, and an entry of any other form is left out."""
    path = _keys_file(name, base)
    try:
        keys = json.loads(retry_refused(lambda: path.read_text(encoding="utf-8")))
    except FileNotFoundError:
        keys = [] if _lies_closed(name, base) else None
    except (OSError, ValueError, RecursionError):
        keys = []
    if keys is None:
        return None
    entries = keys if isinstance(keys, list) else []
    return {**{k: WRITE for k in entries if isinstance(k, str)},
            **{k[0]: READ for k in entries
               if isinstance(k, list) and len(k) == 2 and isinstance(k[0], str) and k[1] == READ}}


def may_use(name: str, sender: Optional[str], base: Optional[Path] = None) -> bool:
    """Whether the key *sender* is among those that may use the collection *name* (its own
    name); None, the owner, may use all."""
    keys = None if sender is None else only_keys(name, base)
    return keys is None or sender in keys


def may_write(name: str, sender: Optional[str], base: Optional[Path] = None) -> bool:
    """Whether the key *sender* is among those that may change the collection *name* (its own
    name) as far as its own right goes; None, the owner, may change all."""
    keys = None if sender is None else only_keys(name, base)
    return keys is None or keys.get(sender) == WRITE


def _lies_closed(name: str, base: Optional[Path]) -> bool:
    return collection_dir(name, base).parent.name == _CLOSED_DIR


def check_collection_name(name: str) -> str:
    """Validate a collection name, returning it, or raise ``ValueError``."""
    name = name or ""
    if not _NAME_RE.match(name):
        raise ValueError(
            'Collection names must be 1-64 characters and cannot contain '
            '. / \\ : * ? " < > | or control characters')
    if name != name.strip():
        raise ValueError("Collection names cannot start or end with whitespace")
    if name.lower() in _RESERVED_NAMES:
        raise ValueError(f"'{name}' is a reserved device name and cannot be used")
    return name


# Internal alias for the call sites here and in localm/rag/_store/.
_check_name = check_collection_name


def _own_name(name: str, base: Optional[Path] = None) -> str:
    """``check_collection_name``; of a short name Windows gives a collection's folder
    (``HOLIDA~1``), the collection's own name."""
    name = check_collection_name(name)
    folder = collection_dir(name, base) if "~" in name else None
    if folder and folder.is_dir() and name.casefold() not in {p.name.casefold() for p in folder.parent.iterdir()}:
        return check_collection_name(os.path.basename(os.path.realpath(folder)))
    return name


# How the name of a folder below rag/ begins that was a collection until it was deleted: no
# name a collection can have.
_DELETED = ".deleted-"


class InUse(PermissionError):
    """A collection could not be deleted because a file of it is being read; it is there whole."""

    def __init__(self, name: str) -> None:
        super().__init__(f"Nothing deleted, the file is in use: {name}")


def _remove_deleted(base: Path) -> None:
    """Remove what deleted collections left on the disk, as far as it goes now."""
    for folder in base.glob(f"{_DELETED}*"):
        shutil.rmtree(folder, ignore_errors=True)


def collection_names(base: Optional[Path] = None) -> list[str]:
    base = base or rag_dir()
    if not base.is_dir():
        return []
    _remove_deleted(base)
    here = [p for p in base.iterdir() if not p.name.startswith(_DELETED)]
    open_ = {p.name for p in here if p.is_dir() and (p / "meta.json").is_file()}
    twice = {n for n in open_ if _lies_closed(n, base)}
    # Read after ``twice``, so a collection that is moved meanwhile is in one of the sets.
    listed = {p.stem for p in here if p.suffix == ".keys" and _NAME_RE.match(p.stem)}
    if (base / _CLOSED_DIR).is_dir():
        listed |= {p.name for p in (base / _CLOSED_DIR).iterdir()}
    found = {*(open_ - twice), *listed, *filter(None, [_name_apart(n, base) for n in twice])}
    for name in found:
        if (only_keys(name, base) is not None) != _lies_closed(name, base):
            _settle(name, base)
    return sorted(n for n in found if (collection_dir(n, base) / "meta.json").is_file())


def _if_free(name: str, base: Path, step: Callable[[], Any]) -> Any:
    """``step()`` with the locks of the collection *name* held; None when a run holds them
    now, or the disk refuses it, which is logged."""
    local = _collection_lock(name)
    if not local.acquire(blocking=False):
        return None
    try:
        with collection_write_lock(lock_path_for(base / name), collection=name, op="a change", timeout=0):
            return step()
    except CollectionLockedError:
        return None
    except OSError as e:
        _log.info("RAG collection %r: its folder could not be moved now: %s", name, e)
        return None
    finally:
        local.release()


def _name_apart(name: str, base: Path) -> Optional[str]:
    """Give the open collection *name*, beside a closed one of that name, the next free
    name with a number, and return that. None when its folder cannot be moved now, or no
    such pair is there any more."""
    def apart():
        if not _lies_closed(name, base):
            return None
        other = next(n for i in itertools.count(2) for n in [f"{name[:58]} ({i})"]
                     if not (base / n).exists() and not _lies_closed(n, base))
        os.rename(base / name, base / other)
        return other
    return _if_free(name, base, apart)


def _settle(name: str, base: Path) -> None:
    """``Collection._settle`` of the collection *name*, unless a run holds it now."""
    _if_free(name, base, lambda: Collection(name, base, load=False)._settle())


def _name_on_disk(folder: Path) -> str:
    """The name of *folder* as it stands on the disk, where upper and lower case are one."""
    return next((p.name for p in folder.parent.iterdir()
                 if p.name.casefold() == folder.name.casefold() and p.samefile(folder)), folder.name)


def set_access(name: str, keys: Optional[Mapping[str, str]], base: Optional[Path] = None) -> None:
    """Let the owner and only *keys* use the collection *name*, each (``principal_id``) as
    READ or WRITE says; with None
    every key with Knowledge. It holds when this returns, for every process, also while a run
    is on; a run of a key that may not write to it any more ends at its next step.

    The folder is moved to where it belongs now, or by the run that holds it when that ends.
    Raises ``NotThere``, and ``OSError`` when the choice cannot be saved: then the one before
    holds."""
    coll = Collection(name, base, load=False)
    if not coll.exists():
        raise NotThere(name)
    text = json.dumps(None if keys is None else [
        key if may == WRITE else [key, READ] for key, may in sorted(keys.items())])
    name = _name_on_disk(coll.dir)
    retry_refused(lambda: _storekit_atomic_write(_keys_file(name, base), text))
    _settle(name, coll._base)


def delete_collection(name: str, base: Optional[Path] = None,
                      on_wait: Optional[Callable[[str], None]] = None, *,
                      sender: Optional[str] = None, limited: bool = False,
                      on_left: Optional[Callable[[], None]] = None) -> bool:
    """Delete a collection, waiting for any in-flight write to finish first.
    Returns False when there is none. It goes whole or not at all: raises ``InUse`` when a file
    of it stays in use, and ``OSError`` for any other refusal of the disk.

    *on_left* is called when it is deleted and files of it are still on the disk; the next
    delete or list of the collections tries again to remove them.

    *sender*: the key that asks, None for the owner. What that key is not shown
    (``Collection.hidden_from``) stays, and the collection with it. *limited*: it may
    delete only a collection it made in which all it is shown is its own; raises
    ``NotYours`` for any other. Raises ``OnlyReads`` for a key that may only read it.

    Deleting takes the same locks a write does. Raises ``CollectionLockedError``
    if another process's run does not finish in time, rather than deleting
    underneath it."""
    base = base or rag_dir()
    name = _own_name(name, base)
    if not (collection_dir(name, base) / "meta.json").is_file():
        return False
    # Bounds the in-process half too: refuses after the same budget instead of
    # queueing behind a re-sync.
    budget = wait_budget()
    local = _collection_lock(name)
    if not local.acquire(timeout=budget):
        raise CollectionLockedError(name, None, budget, same_process=True)
    try:
        with collection_write_lock(lock_path_for(base / name), collection=name,
                                   op="a delete", on_wait=on_wait):
            path = collection_dir(name, base)
            if not (path / "meta.json").is_file():
                return False      # someone else deleted it while we waited
            if sender is not None:
                coll = Collection(name, base, cache=False)
                if not coll.is_shown_to(sender):
                    return False
                if not may_write(name, sender, base):
                    raise OnlyReads
                if coll.keep_hidden(sender, limited):
                    return True
            if path.is_symlink() or path.is_junction():
                raise OSError("it is a link to another folder")
            gone = base / f"{_DELETED}{secrets.token_hex(8)}"
            with _files_changing(path):
                try:
                    retry_refused(lambda: os.rename(path, gone))
                except PermissionError as e:
                    if os.name == "nt":
                        raise InUse(name) from e
                    raise
            Collection(name, base, load=False)._settle()
            for _ in range(10):
                _remove_deleted(base)
                if not gone.exists():
                    break
                time.sleep(0.1)
            else:
                _log.warning("RAG collection %r is deleted; files of it are still in %s", name, gone)
                if on_left:
                    on_left()
    finally:
        local.release()
    return True


def current_embedding_label(meta: Any) -> Optional[str]:
    """The current name of the embedding model a collection's *meta* records, or
    None when it records none."""
    from localm.config import model_index
    from localm.model_ids import REFS_KEY, stored_to_current
    return stored_to_current(meta.get("embedding_model"), meta.get(REFS_KEY), model_index())


def meta_json(meta: Any) -> str:
    """*meta* as the text of meta.json, its embedding model label current and its
    ``model_refs`` rebuilt. Updates *meta* in place."""
    from localm.config import model_index
    from localm.model_ids import attach_refs
    label = current_embedding_label(meta)
    if label:
        meta["embedding_model"] = label
    attach_refs(meta, (label,), model_index())
    return json.dumps(meta, indent=2)


def record_embedding_model_refs(base: Optional[Path] = None) -> list:
    """Rewrite meta.json of every collection that records an embedding model, so
    it carries ``model_refs``.

    Only meta.json is read and rewritten, under the same two locks every writer
    takes, each waited on for at most ``wait_budget()``. A collection whose
    meta.json cannot be parsed has no readable label and is left alone. Returns the
    collections skipped because another write held them past the wait budget."""
    base = base or rag_dir()
    busy: list = []
    for name in collection_names(base):
        found = Collection._peek_meta(name, base)
        if found is None or not found[2].get("embedding_model"):
            continue
        local = _collection_lock(name)
        if not local.acquire(timeout=wait_budget()):
            busy.append(name)
            continue
        try:
            with collection_write_lock(lock_path_for(base / name), collection=name,
                                       op="recording a model ID"):
                coll_dir = collection_dir(name, base)
                try:
                    finish_save(coll_dir)
                except OSError:
                    busy.append(name)
                    continue
                found = Collection._peek_meta(name, base)
                if found is None or not found[2].get("embedding_model"):
                    continue
                with _files_changing(coll_dir):
                    _storekit_atomic_write(coll_dir / "meta.json", meta_json(found[2]))
        except CollectionLockedError:
            busy.append(name)
        finally:
            local.release()
    return busy


# Per-collection-NAME locks: concurrent writes to one collection serialise
# process-wide across separate Collection instances. Keyed by name, so the map
# is bounded by the number of collections. RLock, so a locked method may call
# another.
#
# PER PROCESS: it does not reach a CLI invocation. That half is covered by
# collection_lock.collection_write_lock, a lock FILE beside the collection
# directory, which is always held INSIDE this lock.
_COLLECTION_LOCKS = NamespaceLockRegistry()


#: A vectors.json at least this large is announced before a load.
_REPORT_VECTORS_BYTES = 32 << 20


def _collection_lock(name: str):
    # Keyed case-INSENSITIVELY: Collection("Docs") and Collection("docs") are
    # two names but the same directory and the same lock file on Windows and
    # macOS, so folding them means two threads meet here rather than at the
    # lock file.
    return _COLLECTION_LOCKS.get(name.casefold())


# The constructor and the entry points that take a collection's locks; the rest
# of Collection's behaviour is in the mixins under localm/rag/_store/.
class Collection(_CollectionFiles, _CollectionSidecar, _CollectionIndexing,
                 _CollectionResync, _CollectionSearch, _CollectionEmbedding,
                 _CollectionIntrospection, _CollectionLeftOut):
    def __init__(self, name: str, base: Optional[Path] = None, *,
                 cache: bool = True, load: bool = True) -> None:
        """*cache* False loads straight from disk and never stores the result
        in the process-wide collection cache. *load* False reads nothing: the
        instance is empty until a method that loads under the collection's
        lock (``add_paths``, ``add_uploads``, ...) runs."""
        self.name = _own_name(name, base)
        self._base = base or rag_dir()
        self.dir = collection_dir(self.name, self._base)
        # The key whose request or job writes to it, None for the owner (``_write_lock``).
        self.for_key: Optional[str] = None
        self._use_cache = cache
        self._meta: dict = {}
        self._chunks: list[dict] = []
        self._vectors: Optional[list] = None     # aligned with _chunks, or None
        self._vec_dim: Optional[int] = None       # dimensionality of stored vectors
        self._bm25: Optional[BM25] = None
        # The chunks list self._bm25 was built from, and its length then.
        self._bm25_source: Optional[list] = None
        self._bm25_size = 0
        self._norm_matrix: Any = None
        # The vectors list self._norm_matrix was built from.
        self._norm_source: Optional[list] = None
        # Weak reference to the cached snapshot this instance was served from.
        self._snapshot_ref: Optional[weakref.ref] = None
        # True when _load() could not read or parse meta.json.
        self._meta_unreadable: bool = False
        self.corrupt: bool = False
        # How many lines of chunks.jsonl _load() had to skip as unparseable or
        # wrong-shape; 0 whenever the file is clean or absent. Exposed via
        # stats().
        self.chunks_bad_lines: int = 0
        # Why semantic (vector) scoring is unavailable when it should be present.
        # None = vectors are used, or legitimately absent (no embeddings indexed).
        # A non-None string means a corrupt/stale/mismatched vectors index was
        # detected and scoring fell back to BM25 lexical. Exposed via stats() and
        # logged once.
        self.vector_degrade_reason: Optional[str] = None
        # Why the last query() asked to rerank did not: None when it reranked or
        # was not asked to.
        self.rerank_degrade_reason: Optional[str] = None
        # True when the last query() searched with its context argument.
        self.context_applied: bool = False
        # True when _load() found a vectors.json on disk and REFUSED to use it;
        # _save() then sets that file aside instead of deleting it. Distinct from
        # vector_degrade_reason, which is also set by query-time degrades (a
        # failed query embedding, partial coverage).
        self._vectors_file_rejected: bool = False
        if load and self.exists():
            self._load()

    def exists(self) -> bool:
        return (self.dir / "meta.json").is_file()

    def _load_reporting(self, on_progress: Optional[ProgressFn]) -> None:
        """``_load(use_cache=False)``, first telling *on_progress* that a
        collection whose vectors.json is at least ``_REPORT_VECTORS_BYTES`` is
        being loaded."""
        if on_progress is not None:
            try:
                size = (self.dir / "vectors.json").stat().st_size
            except OSError:
                size = 0
            if size >= _REPORT_VECTORS_BYTES:
                on_progress(f"loading the collection ({size // (1 << 20)} MB of vectors)...")
        self._load(use_cache=False)


    @contextlib.contextmanager
    def _write_lock(self, op: str, on_progress: Optional[ProgressFn] = None):
        """The CROSS-PROCESS write lock for this collection.

        Every read-modify-write entry point takes it INSIDE the per-process
        ``_collection_lock``, never the other way round, so at most one thread
        of this process is ever at the lock file.

        The two halves have DIFFERENT waiting rules. Writers inside one process
        QUEUE for as long as it takes. A writer in ANOTHER process is bounded
        and ends in a refusal. ``delete_collection`` is the one caller that
        bounds both (see its docstring).

        The wait is reported through the caller's existing progress channel.

        Once held, where the collection lies is looked up again, a save an earlier
        writer left pending is finished, and ``NotThere`` is raised when the key ``for_key``
        may not use the collection any more, ``OnlyReads`` when it may only read it. At the end its folder is moved to where it
        belongs (``_settle``).
        """
        with collection_write_lock(
                lock_path_for(self._base / self.name), collection=self.name, op=op,
                on_wait=on_progress):
            self.dir = collection_dir(self.name, self._base)
            finish_save(self.dir)
            if not may_use(self.name, self.for_key, self._base):
                raise NotThere(self.name)
            if not may_write(self.name, self.for_key, self._base):
                raise OnlyReads
            try:
                yield
            finally:
                self._settle()

    def _settle(self) -> None:
        """Move the folder to where it belongs: into ``_CLOSED_DIR`` when not every key may use
        the collection; without a folder, remove the list of these keys. When the disk refuses
        it now it stays, and who may use the collection holds all the same. Caller must hold
        the locks."""
        try:
            if not self.dir.exists():
                retry_refused(lambda: _keys_file(self.name, self._base).unlink(missing_ok=True))
                return
            closed = only_keys(self.name, self._base) is not None
            to = (self._base / _CLOSED_DIR if closed else self._base) / _name_on_disk(self.dir)
            if to == self.dir or to.exists() or not self.exists():
                return
            to.parent.mkdir(exist_ok=True)
            with _files_changing(self.dir), _files_changing(to):
                os.rename(self.dir, to)
            self.dir = to
        except OSError as e:
            _log.info("RAG collection %r: its folder or list could not be moved now: %s", self.name, e)

    def create(self, sender: Optional[str] = None) -> Collection:
        """Create the collection if it does not exist yet, for the key *sender* (None:
        the owner). One that exists and is not shown to that key is opened to it, or
        ``NameTaken`` raised when that key may not write to it.

        Takes the write lock and re-checks existence inside it. The fast path
        (already exists) takes no lock at all."""
        if not may_write(self.name, sender, self._base):
            raise NameTaken
        if self.exists() and self.is_shown_to(sender):
            return self
        with _collection_lock(self.name), self._write_lock("a create"):
            if not may_write(self.name, sender, self._base):
                raise NameTaken
            if self.exists():
                self._load(use_cache=False)
                if not self.is_shown_to(sender):
                    self._meta[_OPENED] = {"at": time.time(), "name": self.name, "by": [sender]}
                    self._save_meta()
                return self
            self._settle()
            self.dir.mkdir(parents=True, exist_ok=True)
            self._meta = {"name": self.name, "created": time.time(), "docs": {},
                          **({_MADE_BY: sender} if sender else {})}
            self._save()
        return self

    def keep_hidden(self, sender: str, limited: bool) -> bool:
        """Take out what the key *sender* is shown, for a delete by that key; whether
        something is left. Then the collection stays, for the owner alone (``_OPENED``), with
        its records of removed documents and its folders, except those with nothing but
        documents that go. Raises ``NotYours`` (see ``delete_collection``), changing nothing.
        Caller must hold the locks."""
        docs, hidden = self._meta["docs"], self.hidden_from(sender)
        shown, opened = set(docs) - hidden, opened_block(self._meta)
        if limited and (any(docs[d].get(_BY) != sender for d in shown)
                        or sender not in opened.get("by", [self._meta.get(_MADE_BY)])):
            raise NotYours
        if not hidden and not opened:
            return False
        for root in () if opened else self.roots():
            if any(_below(d, root) for d in shown) and not any(_below(d, root) for d in hidden):
                del self._meta["roots"][root]
        self._drop_docs(shown)
        self._meta.pop(_MADE_BY, None)
        self._meta[_OPENED] = {"at": time.time(), "name": self.name, "by": []}
        self._save()
        return True

    def add_paths(self, paths: list, *, embed_fn: Optional[EmbedFn] = None,
                  classify_fn: Optional[ClassifyFn] = None,
                  describe_image_fn: Optional[DescribeImageFn] = None,
                  transcribe_audio_fn: Optional[TranscribeAudioFn] = None,
                  on_progress: Optional[ProgressFn] = None,
                  policy: Optional[dict] = None,
                  force: bool = False,
                  allow_vector_loss: bool = False,
                  model_name: Optional[str] = None,
                  key_files: bool = False, named_keys: Iterable[str] = (),
                  known_only: bool = False, sender: Optional[str] = None,
                  limited: bool = False) -> dict:
        """
        Index files/folders. Unchanged files (same size and content hash,
        whatever the mtime) are skipped; changed ones are re-indexed in place.
        Pass ``force=True`` to re-index every file regardless
        (``localm rag add --force`` / repair). Returns counters plus per-file
        failures, and ``not_found``: the named paths that are neither a file
        nor a folder any more. embed_fn failures degrade to lexical-only,
        never abort, except under ``force``: re-indexing a document that has
        vectors without being able to recompute them raises
        ``EmbeddingLossRefused`` (a ``ValueError``) before anything is saved,
        unless *allow_vector_loss* says the caller chose that loss.

        When *policy* is given (the HTTP API passes ``indexing_policy()``), an
        out-of-bounds top-level path raises ``ValueError`` and nested escapes are
        dropped. CLI callers omit it: only the hard floor (credential folders, UNC or
        device paths, and mapped network drives when that setting is off) applies. Indexing with an
        embedding model whose dimensionality differs from the collection's also
        raises ``ValueError``.

        Files a folder or an archive holds that look like keys, passwords or
        certificates are left out, unless this collection has them already or
        *key_files* takes them. A key file named in *paths* is indexed; a link counts
        as one by its own name or by that of the file it leads to. *named_keys*: the
        ones of *paths*, resolved, that the caller was given by such a link. A caller
        other than the owner (see ``by_owner``) never adds one, and an archive that
        key files went into is left as it is for it. From an archive that did not change only the key files
        now wanted are read, and added to what it has. The owner's result carries
        ``left_out_keys`` (as ``left_out()``'s ``keys``), ``new_left_out_keys``
        (whether there is one the owner's runs did not meet before) and ``refused``
        (``{"path", "reason"}`` of credential folders and refused files); every
        result carries ``key_files_kept_for_owner``, the number of indexed files
        left as they are.

        A document that was removed (``remove_doc``) is left out of a folder and named in
        ``stay_out``, unless it is a key file (``left_out_keys`` names it); a file named in
        *paths* goes in again. *known_only* takes only what is in the collection when the
        locks are held.

        *sender*: the key (``principal_id``) that asks, None for the owner; a new document
        keeps it. With *limited* that key may change only what it added: other documents
        are left as they are and counted as skipped.

        *model_name*, like ``reembed()``'s, is the EMBEDDING model's name, only
        recorded (as ``embedding_model()``) the first time this collection is
        actually embedded - passing it when *embed_fn* is None is harmless, it is
        simply never reached.
        """
        # Files read with a model are read before the locks are taken; the
        # read-modify-write is serialised per collection, re-reading the latest
        # committed state INSIDE both locks.
        prepared = self._prepare_model_reads(
            paths, describe_image_fn=describe_image_fn,
            transcribe_audio_fn=transcribe_audio_fn, on_progress=on_progress,
            policy=policy, force=force, key_files=key_files)
        with _collection_lock(self.name), self._write_lock("an index", on_progress):
            self._load_reporting(on_progress if sender is None else None)
            with self._unchanged_on_refusal():
                return self._add_paths_locked(
                    paths, embed_fn=embed_fn, classify_fn=classify_fn,
                    describe_image_fn=describe_image_fn,
                    transcribe_audio_fn=transcribe_audio_fn,
                    on_progress=on_progress, policy=policy, force=force,
                    allow_vector_loss=allow_vector_loss, model_name=model_name,
                    prepared=prepared, key_files=key_files,
                    named_keys=named_keys, known_only=known_only, sender=sender,
                    limited=limited)

    def look(self, *, policy: Optional[dict] = None,
             on_progress: Optional[ProgressFn] = None) -> dict:
        """Look through the indexed folders again and record what they hold that
        this collection does not, indexing nothing. *policy* decides per file as in
        ``add_paths``; a folder it refuses as a whole is looked through without it.
        A folder that is not available keeps its record. Returns ``left_out()``. Raises
        ``ValueError`` when the collection was deleted meanwhile."""
        say = on_progress or (lambda _t, **_: None)
        self._load()
        run, archives = KeyRun(self), []
        for root in self._partition_roots(None, say)[0]:
            try:
                confine_index_path(root, policy)
                files = self._expand([root], policy, None, run)
            except ConfinementError:
                files = self._expand([root], None, None, run)
            for f in files:
                if maybe_archive(f.name):
                    say("")
                    try:
                        data = f.read_bytes()
                        archives.append((str(f), hashlib.sha256(data).hexdigest(),
                                         archive_key_members(data, f.name)))
                    except (ExtractError, OSError) as e:
                        say(f"could not look into {f.name}: {e}")
        with _collection_lock(self.name), self._write_lock("a look", on_progress):
            if not self.exists():
                raise ValueError(f"No such collection: {self.name}")
            self._load_reporting(on_progress)
            before = self._left_out_state()
            run.look(self, archives)
            if run.mark_documents() or self._left_out_state() != before:
                self._save_meta()
            self._note_looked(run.keys)
            return self.left_out()

    @contextlib.contextmanager
    def _unchanged_on_refusal(self):
        """Run a write that may raise ``EmbeddingLossRefused``; on that refusal
        this instance is re-read from disk, so the documents the write had
        already replaced in memory are not left behind."""
        try:
            yield
        except EmbeddingLossRefused:
            self._load(use_cache=False)
            raise

    def resync(self, *, embed_fn: Optional[EmbedFn] = None,
               classify_fn: Optional[ClassifyFn] = None,
               describe_image_fn: Optional[DescribeImageFn] = None,
               transcribe_audio_fn: Optional[TranscribeAudioFn] = None,
               on_progress: Optional[ProgressFn] = None,
               policy: Optional[dict] = None,
               force: bool = False,
               prune_missing: bool = False,
               allow_vector_loss: bool = False,
               model_name: Optional[str] = None,
               sender: Optional[str] = None) -> dict:
        """Bring the index back in line with the folders it was built from.

        Re-walks every persisted root through the ORDINARY incremental path
        (``add_paths``): a file ADDED to an indexed folder since the last run is
        picked up, a CHANGED file is re-indexed, an unchanged file is skipped by
        content hash. Individually indexed files are re-checked too. This is what
        a scheduled ``rag`` job calls; it is also ``localm rag resync``.

        DELETION SEMANTICS. A document whose file has VANISHED is FLAGGED
        (``missing: True`` + ``missing_since``), not dropped: its chunks stay
        indexed and stay searchable. The flag CLEARS by itself when the file
        comes back. Actual deletion happens only when the caller passes
        ``prune_missing=True``.

        A root that is not currently an available directory (deleted, unmounted,
        unreadable, or replaced by a file) is REPORTED and skipped whole, and
        every document underneath it is left alone - not indexed, not flagged,
        not pruned - except a document under a credential folder (``.ssh``,
        ``.aws``, ...), which is always pruned. A root the current ``policy``
        refuses is reported too and not walked, so no new file comes in from it; a
        document underneath it whose own file the policy allows is re-read, every
        other one is left alone.

        *policy* is applied exactly as in ``add_paths``, including to a root that
        was legal when it was added but is outside the owner's allowed folders
        now. Callers that run unattended (the jobs runner) always pass one.

        *model_name*, *sender*: see ``add_paths()`` - the first is forwarded to the same first-embed
        recording. *allow_vector_loss*: see ``add_paths()``.

        Returns the ``add_paths`` counters plus ``missing`` (newly flagged),
        ``still_missing`` (flagged by an earlier run and still gone),
        ``missing_total``, ``restored``, ``pruned``, ``roots``,
        ``unavailable_roots`` and ``blocked_roots`` (each ``{root, reason}``),
        ``vector_degrade_reason`` (why semantic search is degraded after this run,
        None when it is fine), and ``owner_only`` (``owner_only()`` before anything was
        pruned; empty for the owner's own run).
        """
        prepared, scan = self._prepare_resync_reads(
            describe_image_fn=describe_image_fn,
            transcribe_audio_fn=transcribe_audio_fn, on_progress=on_progress,
            policy=policy, force=force)
        with _collection_lock(self.name), self._write_lock("a re-sync", on_progress):
            self._load_reporting(on_progress if sender is None else None)
            with self._unchanged_on_refusal():
                return self._resync_locked(
                    embed_fn=embed_fn, classify_fn=classify_fn,
                    describe_image_fn=describe_image_fn,
                    transcribe_audio_fn=transcribe_audio_fn, on_progress=on_progress,
                    policy=policy, force=force, prune_missing=prune_missing,
                    allow_vector_loss=allow_vector_loss, model_name=model_name,
                    prepared=prepared, scan=scan, sender=sender)

    def add_uploads(self, uploads: list, *, embed_fn: Optional[EmbedFn] = None,
                    classify_fn: Optional[ClassifyFn] = None,
                    describe_image_fn: Optional[DescribeImageFn] = None,
                    transcribe_audio_fn: Optional[TranscribeAudioFn] = None,
                    on_progress: Optional[ProgressFn] = None,
                    force: bool = False,
                    allow_vector_loss: bool = False,
                    model_name: Optional[str] = None,
                    owner: bool = True, key_files: bool = False,
                    sender: Optional[str] = None, limited: bool = False,
                    may_replace: Optional[dict] = None, into: Optional[str] = None) -> dict:
        """Index documents UPLOADED from the caller's own device (the per-device
        path for a client that cannot browse the server disk).

        Each item is ``{"filename": str, "data": bytes}``. Extraction runs in
        memory (``extract_bytes`` - same zip-bomb / encoding guards as chat
        attachments); the resulting chunks and optional vectors ARE persisted.
        There is NO filesystem confinement here: nothing on the server disk is
        read, so the whitelist/blacklist policy does not apply. Docs are keyed
        ``upload:<filename>`` and deduped by content hash, so re-uploading an
        unchanged file is skipped. Returns the same counters as ``add_paths``.

        The uploaded BYTES are not retained (only the extracted chunks/vectors), so
        an ``upload:<name>`` doc cannot be re-read from disk: ``localm rag repair``
        simply skips these keys (Path('upload:x') is not a file) - their chunks
        persist, they just cannot be re-embedded from source.

        An uploaded file goes in whatever its name. For the *owner* the key
        files inside an uploaded archive are left out unless *key_files* is True
        or the collection has them already, and the result carries
        ``left_out_keys``; for any other caller they go in.

        *sender*: the key (``principal_id``) of a caller that is not the owner. When it
        sends exactly the content of a document only the owner may search, that key may
        search it too from then on (``open_view``); re-indexing such a document changes
        nothing else about who may search it. *limited*: it may change only what it added.
        A file that goes in under another name than its own (``_upload_key``) is in
        ``saved_as``: ``{"name", "saved", "taken"}``, *taken* when the key is shown another
        document of that name.

        *may_replace*: ``{document: content hash}`` (``upload_conflicts``) of the documents
        whose text may be replaced by another; a file whose name another document has, or
        one of these that has changed since, goes in under a name with a number, also the
        second of two files of one name in *uploads*. None: every one may be.

        *into*: the document that the one file in *uploads* is another reading of, whatever
        the name of that file is; without it, or when it is not there any more, its name decides.
        ``belongs_to_another`` says beforehand whether the file is that of another document.

        *model_name*: see ``add_paths()`` - the embedding model's name, recorded
        the first time this collection is actually embedded. *force* and
        *allow_vector_loss*: see ``add_paths()``.
        """
        prepared = self._prepare_model_uploads(
            uploads, describe_image_fn=describe_image_fn,
            transcribe_audio_fn=transcribe_audio_fn, on_progress=on_progress,
            force=force, owner=owner, key_files=key_files)
        with _collection_lock(self.name), self._write_lock("an upload", on_progress):
            self._load_reporting(on_progress if sender is None else None)
            with self._unchanged_on_refusal():
                return self._add_uploads_locked(
                    uploads, embed_fn=embed_fn, classify_fn=classify_fn,
                    describe_image_fn=describe_image_fn,
                    transcribe_audio_fn=transcribe_audio_fn,
                    on_progress=on_progress, force=force,
                    allow_vector_loss=allow_vector_loss, model_name=model_name,
                    prepared=prepared, owner=owner, key_files=key_files, sender=sender,
                    limited=limited, may_replace=may_replace, into=into)

    def reembed(self, *, embed_fn: EmbedFn, model_name: Optional[str] = None,
                on_progress: Optional[ProgressFn] = None,
                batch: int = 32) -> dict:
        """Recompute EVERY vector from the stored chunk text, with a new model.

        The chunk text is already on disk in chunks.jsonl, so nothing needs
        re-reading, re-chunking, or even to still exist: a collection whose
        sources moved, were deleted, or arrived as uploads re-embeds exactly the
        same as one whose files are all present. ``rag repair --embed`` differs
        in that it re-indexes FROM THE ORIGINAL SOURCE FILES.

        Every vector is computed into a LOCAL list first, and ``self._vectors``
        is only replaced once the whole set is in hand and validated, so a
        failing embedder leaves the previous index exactly as it was. One full
        vector set is held in memory during the run.
        """
        with _collection_lock(self.name), self._write_lock("reembed", on_progress):
            self._load_reporting(on_progress)
            return self._reembed_locked(
                embed_fn=embed_fn, model_name=model_name,
                on_progress=on_progress, batch=batch)

    def detail(self, *, left_out: bool = True, sender: Optional[str] = None) -> dict:
        """``stats()`` plus the docs list and, with *left_out*, ``left_out()``. For the key
        *sender* what that key is shown (``_for_key``)."""
        if not may_use(self.name, sender, self._base):
            return {}
        stats = self.stats()
        if sender is not None and self.owner_only():
            stats.update(self._vectors_for_others())
        return self._detail(stats, self._meta, self.dir, left_out, sender)

    def folders_for(self, sender: Optional[str]) -> list:
        """``roots()`` as far as the key *sender* is told of them (``_folders_for``)."""
        return self._folders_for(self._meta, sender)

    def _vectors_for_others(self) -> dict:
        """``has_vectors`` and ``vector_dim`` of ``stats()`` without the documents only the
        owner is shown."""
        hidden = self.owner_only()
        return {"has_vectors": self._has_vectors(self._chunks, self._vectors,
                                                 self._meta.get("docs"), hidden),
                "vector_dim": self._vec_dim if self._sources_with_vectors() - hidden else None}

    def _stored_doc_key(self, source: str) -> Optional[str]:
        """The key under which *source* is indexed, or None. Accepts the stored
        spelling, the path resolved the way ``add_paths`` stores it, or a
        spelling that differs only in separators and (on Windows) case. A UNC or
        device path is compared as text and never opened."""
        docs = self._meta.get("docs", {})
        if source in docs:
            return source
        try:
            path = Path(source).expanduser()
            resolved = str(path if is_unc_or_device_path(str(path)) else path.resolve())
        except (OSError, RuntimeError, ValueError):
            resolved = source
        if resolved in docs:
            return resolved
        wanted = os.path.normcase(os.path.normpath(resolved))
        for key in docs:
            if os.path.normcase(os.path.normpath(key)) == wanted:
                return key
        return None

    def _sent_doc_keys(self, sources: list, sender: str) -> dict:
        """``{source: stored key or None}`` for what the key *sender* sent: one of the names
        it can use (``sendable_names``), or the path of a document it added, which may differ
        in separators and (on Windows) case. No *source* is looked up on the disk."""
        names, docs = self.sendable_names(sender), self._meta.get("docs", {})
        own = {os.path.normcase(os.path.normpath(d)): d for d, entry in docs.items() if entry.get(_BY) == sender}
        return {source: names.get(source) or own.get(os.path.normcase(os.path.normpath(source)))
                for source in sources}

    def remove_doc(self, source: str, *, sender: Optional[str] = None,
                   limited: bool = False) -> bool:
        """Take the document *source* out; whether it was in. Its file stays out of every
        later walk of a folder until it is named itself (``add_paths``). *sender*: the key
        that asks, None for the owner; a document it is not shown is not in. *limited*: it
        may remove only what it added (raises ``NotYours``), and the file stays out of its
        own walks only."""
        # Same per-collection lock and re-load as add_paths, and the same
        # cross-process lock.
        with _collection_lock(self.name), self._write_lock("a document removal"):
            self._load(use_cache=False)
            key = self._stored_doc_key(source) if sender is None else self._sent_doc_keys([source], sender)[source]
            if key is None or key in self.hidden_from(sender):
                return False
            if limited and self._meta["docs"][key].get(_BY) != sender:
                raise NotYours
            self._note_removed(key, sender if limited else None)
            self._drop_docs({key})
            self._save()
            return True

    def _drop_docs(self, keys: set) -> None:
        """Take the documents *keys* out of the loaded collection. Caller must hold the locks and save."""
        keep = [i for i, c in enumerate(self._chunks) if c.get("source") not in keys]
        self._chunks = [self._chunks[i] for i in keep]
        if self._vectors is not None:
            self._vectors = [self._vectors[i] for i in keep]
        for key in keys:
            del self._meta["docs"][key]
            self._drop_left_out(key)

    def folder_is_gone(self, folder: str) -> Optional[bool]:
        """:func:`is_gone` for one of :meth:`roots`: True for a file in its place and for an
        empty folder with documents in the collection too."""
        state = is_gone(folder)
        if state is False:
            return os.path.isfile(folder) or bool(self._unmounted_reason(Path(folder))) and (bool(emptied(folder)) or None)
        return state

    def gone_folders(self, states: dict) -> tuple[dict, list, list]:
        """``({folder: its documents}, folders that could not be looked at, documents to look at)``
        from *states*, the :meth:`folder_is_gone` answer for each of :meth:`roots`. The documents to look at
        are those a re-sync flagged as missing, without the ones under the folders named before. A
        folder inside one that is gone is not named again."""
        docs = [d for d in self._meta.get("docs", {}) if not d.startswith("upload:")]
        gone, unsure = {}, []
        for root, state in states.items():
            if state is False or any(_under(root, g) for g in gone):
                continue
            under = {d for d in docs if _under(d, root)}
            docs = [d for d in docs if d not in under]
            if state:
                gone[root] = sorted(under)
            else:
                unsure.append(root)
        return gone, unsure, sorted(d for d in docs if self._meta["docs"][d].get("missing"))

    def _gone_now(self, paths: list) -> set:
        """Those of *paths*, documents and folders of this collection, that are gone. An uploaded
        document never is, and nothing that _GONE_LOOK_S leaves no time for."""
        end, roots = time.monotonic() + _GONE_LOOK_S, self.roots()
        known = {d for d in self._meta.get("docs", {}) if not d.startswith("upload:")}.union(roots)
        return {p for p in dict.fromkeys(paths) if p in known and time.monotonic() < end
                and (self.folder_is_gone(p) if p in roots else is_gone(p))}

    def remove_gone(self, docs: list, folders: list, *, sender: Optional[str] = None,
                    limited: bool = False) -> dict:
        """Take *docs* and the records of *folders* out, each only when it is gone before and behind
        the locks. Returns ``{"removed": number of documents, "kept": the others}``; the record of a folder
        with something kept in it stays. *sender*, *limited*: see ``remove_doc``; what a limited key did
        not add is kept. Raises :class:`CollectionLockedError` after _GONE_WAIT_S."""
        unknown = []
        if sender is not None:
            found = self._sent_doc_keys(docs, sender)
            docs = [key for key in found.values() if key is not None]
            # A name that two documents now have is reported as kept; one that names none is not.
            alike = shared_names(map(namer(self.roots()), self._paths_shown(self._meta, sender)))
            unknown = [source for source, key in found.items() if key is None and source in alike]
        gone = self._gone_now([*docs, *folders])
        lock = _collection_lock(self.name)
        if not lock.acquire(timeout=_GONE_WAIT_S):
            raise CollectionLockedError(self.name, None, _GONE_WAIT_S, same_process=True)
        try:
            with self._write_lock("a document removal"):
                self._load(use_cache=False)
                hidden = self.hidden_from(sender)
                here = [d for d in dict.fromkeys(docs) if d in self._meta["docs"] and d not in hidden]
                if limited:
                    gone = {d for d in gone if (self._meta["docs"].get(d) or {}).get(_BY) == sender}
                away = [f for f in dict.fromkeys(folders) if f in self.roots()]
                gone = self._gone_now([p for p in [*here, *away] if p in gone])
                kept = [p for p in [*here, *away] if p not in gone]
                name = self.told_for(sender)[0]
                self._drop_docs(gone.intersection(here))
                inside = [r for r in self.roots() if any(_under(r, f) for f in away)
                          and not any(_under(k, r) for k in kept)]
                for root in inside:
                    del self._meta["roots"][root]
                    self._forget_removed(root)
                if gone:
                    self._save()
                return {"removed": len(gone.intersection(here)), "kept": [*map(name, kept), *unknown]}
        finally:
            lock.release()


#: Seconds a removal waits for another run on the collection, and seconds it looks at the files.
_GONE_WAIT_S = 3.0
_GONE_LOOK_S = 10.0


def _under(path: str, folder: str) -> bool:
    return Path(os.path.normcase(path)).is_relative_to(os.path.normcase(folder))


def emptied(path: str) -> Optional[str]:
    """The nearest folder at or above *path* that is there, when nothing is in it, as in a mount point
    without its drive. None for any other, and when that cannot be told."""
    try:
        near = next(p for p in (Path(path), *Path(path).parents) if is_gone(str(p)) is not True)
        return None if any(near.iterdir()) else str(near)
    except (OSError, StopIteration):
        return None


def is_gone(path: str) -> Optional[bool]:
    """True when nothing is at *path*, False when something is, None when that cannot be told
    (a share that does not answer, no right to look). Blocks as long as the system does."""
    try:
        os.stat(path)
        return False
    except OSError as e:
        # Windows gives a server that is not reachable the errno of a missing file, with another winerror.
        code = getattr(e, "winerror", None)
        missing = code in (2, 3) if code else e.errno in (errno.ENOENT, errno.ENOTDIR)
        return True if missing else None
