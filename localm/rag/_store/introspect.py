# SPDX-License-Identifier: AGPL-3.0-or-later
"""Reading a collection's state: stats, documents and roots, the
meta.json-only path that answers without a full load, and confinement
checks."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Optional

from localm.rag import store as _st

from ..collection_lock import (CollectionLockedError, collection_write_lock,
                               lock_path_for)
from .cache import _files_changing
from .commit import finish_save, read_current
from .confine import _path_within
from .files import _STATS_CACHE_KEY
from .shown import namer, sendable, shown_names, told_a_key
from .leftout import (_ARCHIVES, _BY, _LIMITED, _MADE_BY, _below, _CollectionLeftOut,
                      only_for_owner, opened_block, senders, tidy_left_out)

# What a key other than the owner's gets of a document: no hash, size or time.
_OPEN_DOC_FIELDS = ("path", "chunks", "missing", "missing_since", "uploaded")

if TYPE_CHECKING:
    from localm.rag.store import Collection


class _CollectionIntrospection:
    """Mixin of ``Collection``: stats, documents, roots, the meta.json-only path and
    confinement checks."""

    if TYPE_CHECKING:
        _meta: dict

        def exists(self) -> bool:
            """Provided by ``Collection`` (store.py)."""
            ...

        def hidden_from(self, sender: Optional[str]) -> set:
            """Provided by ``_CollectionLeftOut`` (leftout.py)."""
            ...

        def _closed_sources(self, sender: Optional[str] = None) -> set:
            """Provided by ``_CollectionLeftOut`` (leftout.py)."""
            ...

    def roots(self) -> list:
        """The folders indexed into this collection, resolved and sorted.

        These are what ``resync`` re-walks. Empty for a collection built only
        from individually named files or uploads, and for one whose meta.json was
        corrupt; re-add the folder to restore them."""
        return self._roots_from_meta(self._meta)

    @staticmethod
    def _roots_from_meta(meta: dict) -> list:
        roots = meta.get("roots")
        return sorted(roots) if isinstance(roots, dict) else []

    def documents(self) -> list:
        """The source paths currently indexed in this collection (for repair)."""
        return list(self._meta.get("docs", {}).keys())

    @staticmethod
    def _has_vectors(chunks: list, vectors: Optional[list], docs: Optional[dict] = None,
                     hidden: frozenset | set = frozenset()) -> bool:
        """"Has vectors" = whether query() will actually blend embeddings: at least 80% of
        the chunks have one, NOT "every chunk embedded". Of a document in *docs* that a key
        brought which may change only what it added, a chunk without one does not count. *hidden*:
        documents to leave out.

        Shared with _save(), which caches the same value into meta.json, and with
        _raw_cosines."""
        docs = docs if isinstance(docs, dict) else {}
        have = lack = 0
        for i, chunk in enumerate(chunks):
            source = chunk.get("source")
            if source in hidden:
                continue
            if vectors and i < len(vectors) and vectors[i]:
                have += 1
            elif not (isinstance(docs.get(source), dict) and docs[source].get(_LIMITED)):
                lack += 1
        return have > 0 and have >= 0.8 * (have + lack)

    def stats(self) -> dict:
        docs = self._meta.get("docs", {})
        return {
            "name": self.name,
            "created": self._meta.get("created"),
            "n_docs": len(docs),
            # Indexed documents whose source file was gone at the last resync.
            # Still counted in n_docs and still searchable: the flag says the
            # index is ahead of the disk, it does not remove anything.
            "n_missing": sum(1 for e in docs.values()
                             if isinstance(e, dict) and e.get("missing")),
            "n_roots": len(self.roots()),
            "n_chunks": len(self._chunks),
            "has_vectors": self._has_vectors(self._chunks, self._vectors, docs),
            "corrupt": self.corrupt,
            # Count of chunks.jsonl lines _load() had to skip (0 if none), so a
            # caller can name a count instead of a generic "index damaged".
            "chunks_bad_lines": self.chunks_bad_lines,
            # Why semantic search fell back to BM25 (None when vectors are used or
            # legitimately absent).
            "vector_degrade_reason": self.vector_degrade_reason,
            "vector_dim": self._vec_dim,
        }

    def vector_dim(self) -> Optional[int]:
        """The dimensionality of THIS collection's currently stored vectors, or
        None when it cannot be established: no usable vectors are stored at all
        (see ``stats()["has_vectors"]``), or ``_load()`` found the file present
        but unusable for a reason ``vector_degrade_reason`` names.

        Reads the same ``_vec_dim`` the add-time consistency guard trusts.
        ``_load()`` computes it as ``data.get("dim") or _first_dim(vectors)``,
        so a legacy vectors.json without a "dim" field still resolves it from
        the first stored vector; only an unusable/empty index gives None."""
        return self._vec_dim

    def docs(self) -> list[dict]:
        return self._docs_from_meta(self._meta)

    @classmethod
    def _detail(cls, stats: dict, meta: dict, coll_dir: Path, left_out: bool = True,
                sender: Optional[str] = None) -> dict:
        if sender is not None:
            return cls._for_key(stats, meta, sender)
        docs, archives = cls._docs_from_meta(meta), tidy_left_out(dict(meta)).get(_ARCHIVES) or {}
        for doc in docs:
            if why := only_for_owner(doc["path"], doc, archives.get(doc["path"])):
                doc["only_for_owner"] = why
            if "sent_by" in doc:
                doc["sent_by"] = senders(doc)
        return {**stats, "docs": docs, **({
            "left_out": _CollectionLeftOut._left_out_from_meta(meta, coll_dir)} if left_out else {})}

    @classmethod
    def _for_key(cls, stats: dict, meta: dict, sender: str) -> dict:
        """``detail()`` as the key *sender* is shown it: without the documents
        ``_hidden_in`` names, which its numbers do not count either, of every other one
        only ``_OPEN_DOC_FIELDS`` with ``path`` as its name (``_shown_names``), without
        ``left_out``, and with ``own`` for what that key added or made. Empty for a collection it is not shown (``_shown_in``)."""
        if not _CollectionLeftOut._shown_in(meta, sender):
            return {}
        hidden = _CollectionLeftOut._hidden_in(meta, sender)
        docs = cls._docs_from_meta(meta)
        shown = [d for d in docs if d["path"] not in hidden]
        kept_back = [d for d in docs if d["path"] in hidden]
        opened = opened_block(meta)
        names = cls._shown_names(meta, sender, hidden)
        told = {**stats, "docs": [{**{k: d[k] for k in _OPEN_DOC_FIELDS if k in d}, "path": names[d["path"]],
                                   "own": d.get(_BY) == sender} for d in shown],
                "own": sender in opened.get("by", ()) or not opened and meta.get(_MADE_BY) == sender,
                "n_docs": len(shown),
                "n_missing": stats["n_missing"] - sum(1 for d in kept_back if d.get("missing")),
                "n_chunks": stats["n_chunks"] - sum(d.get("chunks") or 0 for d in kept_back),
                "n_roots": len(cls._folders_for(meta, sender))}
        if opened:
            told.update(created=opened["at"], name=opened["name"], corrupt=False,
                        chunks_bad_lines=0, vector_degrade_reason=None)
        return told

    @classmethod
    def _shown_names(cls, meta: dict, sender: Optional[str], hidden: Optional[set] = None) -> dict:
        """``{stored path: name}`` of the documents the key *sender* is shown and of the
        indexed folders (``shown.shown_names``); {} for the owner (None), who is given
        paths."""
        if sender is None:
            return {}
        roots = cls._roots_from_meta(meta)
        return {**shown_names(roots, roots), **shown_names(cls._paths_shown(meta, sender, hidden), roots)}

    @classmethod
    def _paths_shown(cls, meta: dict, sender: str, hidden: Optional[set] = None) -> list:
        """The stored paths of the documents the key *sender* is shown."""
        docs = meta.get("docs")
        hidden = _CollectionLeftOut._hidden_in(meta, sender) if hidden is None else hidden
        return [d for d in (docs if isinstance(docs, dict) else {}) if d not in hidden]

    def names_for(self, sender: Optional[str]) -> dict:
        """``_shown_names`` of this collection for the key *sender*."""
        return self._shown_names(self._meta, sender)

    def sendable_names(self, sender: str) -> dict:
        """``{name: stored path}`` of the names by which the key *sender* can mean a
        document it is shown (``shown.sendable``)."""
        return sendable(self._paths_shown(self._meta, sender), self._roots_from_meta(self._meta))

    def told_for(self, sender: Optional[str]) -> tuple:
        """``(name, text)`` for what the key *sender* is told: ``name`` gives the name of a
        stored document or folder path, ``text`` an error or progress text without any path
        on the disk. Both give the owner (None) what they are given."""
        if sender is None:
            return (lambda path: path), (lambda said: said)
        names, fallback = self.names_for(sender), namer(self._roots_from_meta(self._meta))
        return (lambda path: names.get(path) or fallback(path)), (lambda said: told_a_key(said, names))

    def as_shown(self, hits: list, sender: Optional[str]) -> list:
        """The search *hits* as the key *sender* is given them: ``source`` as its name."""
        if sender is None or not hits:
            return hits
        name = self.told_for(sender)[0]
        return [{**hit, "source": name(str(hit.get("source")))} for hit in hits]

    @classmethod
    def _folders_for(cls, meta: dict, sender: Optional[str]) -> list:
        """The folders of the collection the key *sender* is told of (None: the owner, all):
        those with a document it is shown, and those without any document, but not of a
        collection that was opened."""
        docs = meta.get("docs")
        if sender is None or not isinstance(docs, dict):
            return cls._roots_from_meta(meta)
        hidden, opened = _CollectionLeftOut._hidden_in(meta, sender), opened_block(meta)
        return [r for r in cls._roots_from_meta(meta)
                if any(_below(d, r) for d in docs if d not in hidden)
                or not opened and not any(_below(d, r) for d in hidden)]

    @classmethod
    def is_there_for(cls, name: str, sender: Optional[str], base: Optional[Path] = None) -> bool:
        """``is_shown_to(sender)`` of the collection *name* without loading it; True for a name
        no collection can have, and what ``may_use`` says when its meta.json cannot be read."""
        if sender is None:
            return True
        try:
            name = _st._own_name(name, base)
        except ValueError:
            return True
        found = cls._peek_meta(name, base)
        return _st.may_use(name, sender, base) and (
            found is None or _CollectionLeftOut._shown_in(found[2], sender))

    @staticmethod
    def _docs_from_meta(meta: dict) -> list[dict]:
        return [
            {"path": path, **info}
            for path, info in sorted(meta.get("docs", {}).items()) if isinstance(info, dict)
        ]

    @staticmethod
    def _fingerprint_matches(coll_dir: Path, recorded) -> bool:
        """True when *recorded* (the cache's "fingerprint" value) still
        matches chunks.jsonl and vectors.json on disk RIGHT NOW. Duplicates
        the same two os.stat() calls as _file_fingerprint(); this one runs from
        peek_stats() BEFORE any Collection exists."""
        if not isinstance(recorded, dict):
            return False
        def _stat(name: str) -> list[int] | None:
            try:
                st = (coll_dir / name).stat()
            except OSError:
                return None
            return [st.st_mtime_ns, st.st_size]
        return (_stat("chunks.jsonl") == recorded.get("chunks")
                and _stat("vectors.json") == recorded.get("vectors"))

    @classmethod
    def _peek_meta(cls, name: str, base: Optional[Path] = None
                    ) -> tuple[str, Path, dict] | None:
        """(checked name, collection dir, parsed meta.json), or None when
        there is nothing here the lazy path can trust enough to skip the full
        load: an invalid name, no meta.json, or one that fails to parse. On None
        the caller falls back to the real ``Collection(name)``, which carries
        the corrupt-meta.json recovery."""
        try:
            checked_name = _st._own_name(name, base)
        except ValueError:
            return None
        coll_dir = _st.collection_dir(checked_name, base)
        meta_path = coll_dir / "meta.json"
        if not meta_path.is_file():
            return None
        try:
            meta = json.loads(read_current(
                coll_dir, "meta.json", lambda p: p.read_text(encoding="utf-8")))
        except (ValueError, OSError, RecursionError):
            return None
        if not isinstance(meta, dict):
            return None
        return checked_name, coll_dir, meta

    @classmethod
    def _stats_from_meta(cls, checked_name: str, coll_dir: Path,
                         meta: dict) -> Optional[dict]:
        """stats()-shaped dict from an already-parsed meta.json, using ONLY the
        cache _save() writes - never a re-derivation of
        has_vectors/vector_degrade_reason from a partial read of chunks.jsonl /
        vectors.json. None when the cache is absent, its recorded file
        fingerprint no longer matches chunks.jsonl / vectors.json on disk (see
        ``_fingerprint_matches``), or it does not look like this class wrote it;
        the caller must then fall back to the full, authoritative
        Collection(name).stats()."""
        cache = meta.get(_STATS_CACHE_KEY)
        if not isinstance(cache, dict) or not isinstance(cache.get("n_chunks"), int):
            return None
        if not cls._fingerprint_matches(coll_dir, cache.get("fingerprint")):
            return None
        docs = meta.get("docs", {})
        if not isinstance(docs, dict):
            return None
        return {
            "name": checked_name,
            "created": meta.get("created"),
            "n_docs": len(docs),
            "n_missing": sum(1 for e in docs.values()
                             if isinstance(e, dict) and e.get("missing")),
            "n_roots": len(cls._roots_from_meta(meta)),
            "n_chunks": cache["n_chunks"],
            "has_vectors": bool(cache.get("has_vectors")),
            "corrupt": bool(cache.get("corrupt")),
            # 0 when the cache does not carry this field; the caller then
            # falls back to generic "index damaged" wording instead of a count.
            "chunks_bad_lines": cache.get("chunks_bad_lines", 0),
            "vector_degrade_reason": cache.get("vector_degrade_reason"),
            # Absent when the cache does not carry this field; the collection
            # then falls back to the cold load-and-backfill path below once.
            "vector_dim": cache.get("vector_dim"),
        }

    @classmethod
    def peek_stats(cls, name: str, base: Optional[Path] = None) -> Optional[dict]:
        """``stats()`` without constructing a full ``Collection`` - reads
        meta.json alone and trusts its cached derived fields, never
        chunks.jsonl or vectors.json. None means "cannot answer cheaply and
        correctly" (see ``_stats_from_meta``); the caller MUST fall back to
        the real ``Collection(name).stats()`` in that case."""
        found = cls._peek_meta(name, base)
        if found is None:
            return None
        checked_name, coll_dir, meta = found
        return cls._stats_from_meta(checked_name, coll_dir, meta)

    @classmethod
    def peek_detail(cls, name: str, base: Optional[Path] = None, *,
                    left_out: bool = True, sender: Optional[str] = None) -> Optional[dict]:
        """``detail(left_out=left_out, sender=sender)`` without a load, for the collection routes;
        meta.json is read once. Same None contract as peek_stats()."""
        found = cls._peek_meta(name, base)
        if found is None:
            return None
        checked_name, coll_dir, meta = found
        if not _st.may_use(checked_name, sender, base):
            return {}
        stats = cls._stats_from_meta(checked_name, coll_dir, meta)
        if stats and sender is not None and _CollectionLeftOut._hidden_in(meta, ""):
            others = meta[_STATS_CACHE_KEY].get("others")
            stats = {**stats, **others} if isinstance(others, dict) else None
        return None if stats is None else cls._detail(stats, meta, coll_dir, left_out, sender)

    @staticmethod
    def _doc_is_host_path(doc_key: str) -> bool:
        """False for a doc key ``add_uploads`` records (``upload:<filename>``,
        no host filesystem path behind it); True for a doc key ``add_paths``
        records (an absolute, resolved host path)."""
        return not doc_key.startswith("upload:")

    @classmethod
    def _docs_within_roots(cls, doc_keys, key_roots: list) -> bool:
        """True when every host-filesystem doc key in *doc_keys* resolves
        under one of *key_roots* (``_path_within``, both sides resolved).
        Upload-recorded keys (see ``_doc_is_host_path``) are skipped. An
        empty *key_roots*, or one whose entries all fail to resolve to a
        real path, returns True and False respectively."""
        if not key_roots:
            return True
        roots: list[Path] = []
        for r in key_roots:
            try:
                roots.append(Path(r).expanduser().resolve())
            except (OSError, ValueError):
                continue
        if not roots:
            return False
        for key in doc_keys:
            if not cls._doc_is_host_path(key):
                continue
            if not any(_path_within(Path(key), r) for r in roots):
                return False
        return True

    @classmethod
    def confined_to(cls, name: str, key_roots: list, base: Optional[Path] = None, *,
                    sender: Optional[str] = None) -> Optional[bool]:
        """Whether every host-filesystem document indexed into collection
        *name*, as far as the key *sender* is shown it, resolves under one of
        *key_roots*. Reads meta.json only, the
        same cheap path ``peek_stats``/``peek_detail`` use.

        An empty *key_roots* always returns True. Otherwise: True/False from
        ``_docs_within_roots`` over the collection's recorded doc keys, or
        None when meta.json cannot be read or parsed (missing, invalid JSON,
        or a "docs" field that is not an object). A caller enforcing
        confinement treats None the same as False."""
        if not key_roots:
            return True
        found = cls._peek_meta(name, base)
        if found is None:
            return None
        _checked_name, _coll_dir, meta = found
        docs = meta.get("docs", {})
        if not isinstance(docs, dict):
            return None
        return cls._docs_within_roots(
            docs.keys() - _CollectionLeftOut._hidden_in(meta, sender), key_roots)

    def is_confined_to(self, key_roots: list, sender: Optional[str] = None) -> bool:
        """Whether every host-filesystem document THIS loaded instance can
        serve resolves under one of *key_roots*: every key of its docs map and
        the source of every chunk it holds, so the answer describes exactly
        what ``query()`` returns from this instance. Without what neither a list shows
        nor a search finds for the key *sender*.

        An empty *key_roots* returns True. False when this instance's meta.json
        could not be read or its "docs" field is not an object, the cases
        ``confined_to`` answers None."""
        if not key_roots:
            return True
        docs = self._meta.get("docs", {})
        if self._meta_unreadable or not isinstance(docs, dict):
            return False
        sources = set(docs)
        sources.update(str(c["source"]) for c in self._chunks if c.get("source"))
        if sender is not None:
            sources -= self.hidden_from(sender) & self._closed_sources(sender)
        return self._docs_within_roots(sources, key_roots)

    @classmethod
    def load_and_maybe_backfill(cls, name: str, base: Optional[Path] = None
                                ) -> Collection:
        """The COLD-fallback path for ``peek_stats()``/``peek_detail()``: a
        full, authoritative load of *name* straight from disk (``Collection(
        name, base, cache=False)``, so it never fills the collection cache),
        with an opportunistic attempt to backfill its ``_stats_cache`` so
        future listings of this SAME collection stop paying the full-load cost.

        ORDERING: the write lock is acquired FIRST and the load happens INSIDE
        it - never load-then-lock. Nothing else can write to this collection
        while the lock is held (every real writer takes the SAME file lock
        before touching disk), so what ``_load()`` reads is current and the
        fingerprint taken from that same held state describes exactly what was
        read.

        Takes ONLY the cross-process file lock, not the in-process
        ``_collection_lock``: this method never mutates anything, it only
        re-derives a cache from bytes it read under the file lock.

        ``timeout=0``: an opportunistic path serving a READ. On a busy lock this
        returns a fully loaded, fully correct ``Collection`` without writing a
        cache."""
        base = base or _st.rag_dir()
        checked_name = _st._own_name(name, base)
        try:
            with collection_write_lock(
                    lock_path_for(base / checked_name), collection=checked_name,
                    op="a stats-cache backfill", timeout=0):
                coll_dir = _st.collection_dir(checked_name, base)
                try:
                    finish_save(coll_dir)
                    finished = True
                except OSError:
                    finished = False
                # _load() runs INSIDE the lock, from disk.
                coll = cls(checked_name, base, cache=False)
                if finished and coll.exists():
                    coll._meta[_STATS_CACHE_KEY] = coll._stats_cache_block()
                    with _files_changing(coll.dir):
                        coll._atomic_write("meta.json", _st.meta_json(coll._meta))
                return coll
        except CollectionLockedError:
            # Busy: full load from disk, no stats-cache write.
            return cls(checked_name, base, cache=False)
