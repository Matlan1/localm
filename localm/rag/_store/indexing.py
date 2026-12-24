# SPDX-License-Identifier: AGPL-3.0-or-later
"""Indexing documents into a collection: the folder walk, files named
on disk, and uploaded documents."""

from __future__ import annotations

import hashlib
import os
from collections import namedtuple
import stat as _stat
import time
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Optional, Union

from localm.debuglog import logger as _log
from localm.pathsafe import resolve_keeping_mapped_drive
from localm.rag import store as _st

from .. import audio_split
from ..chunk import chunk_text
from ..extract import (_ARCHIVE_SUFFIXES, _IMAGE_SUFFIXES, AUDIO_DECODER_BROKEN_REASON,
                       AUDIO_NO_TRANSCRIBER_REASON,
                       AUDIO_SUFFIXES, AUDIO_TOO_LARGE_REASON,
                       MAX_TRANSCRIBE_BYTES, UNINDEXABLE_SUFFIXES, ArchiveKeys,
                       ExtractError, NoTextToIndex, binary_skip_reason,
                       classify_format, extract_text, is_key_file)
from .confine import by_owner, in_index_dir, is_credential_path
from .leftout import (_ARCHIVE_KEYS, _BY_KEY, _CHOSEN_KEYS, _NEW_KEYS,
                      UNREADABLE_REASON, FolderWalk, maybe_archive)
from .types import (ClassifyFn, DescribeImageFn, EmbedFn, EmbeddingLossRefused,
                    TranscribeAudioFn,
                    EmbedTextRefused, ProgressFn, count_noun)
from .vectors import _first_dim, _vectors_finite


# Directories never worth indexing when a folder is added
_SKIP_DIRS = {".git", ".venv", "venv", "node_modules", "__pycache__",
              ".pytest_cache", ".mypy_cache", "dist", "build", ".idea",
              ".vscode"}


# Folder names a walk never enters because they hold program runtimes:
# localm's llama.cpp runtime package and a Python environment's installed packages.
_RUNTIME_DIRS = {"localm_llama_runtime", "site-packages"}

# The sub-folders that mark a "runtimes" folder as a localm home's runtime store.
_HOME_RUNTIMES = ("sdcpp", "koboldcpp")


_HASH_BLOCK = 1 << 20

# A file read with a model, before the collection locks are taken: its size,
# mtime_ns and content hash when read, and its text or the ExtractError reading
# it raised (None when it needed no reading: unchanged, or tried before), and
# the ``ArchiveKeys`` an archive was read with.
_Ready = namedtuple("_Ready", "size mtime_ns digest outcome keys", defaults=(None,))


def _sha256_file(path: Path) -> str:
    """The SHA-256 of *path*'s content, read in blocks. Raises ``OSError``."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(_HASH_BLOCK), b""):
            h.update(block)
    return h.hexdigest()


def _checked(fn, say):
    """*fn* calling ``say("")`` before each call, so a cancel *say* raises ends
    the work between two model calls; None for None."""
    if fn is None:
        return None

    def call(*args):
        say("")
        return fn(*args)
    return call


def _model_suffixes(describe_image_fn, transcribe_audio_fn) -> frozenset:
    """The suffixes of the files whose reading asks a model, given which of
    the two model functions an add has."""
    out: set = set()
    if describe_image_fn is not None:
        out |= _IMAGE_SUFFIXES | {".pdf"} | _ARCHIVE_SUFFIXES
    if transcribe_audio_fn is not None:
        out |= AUDIO_SUFFIXES
    return frozenset(out)


def _audio_not_read(path: Path, size: int, transcribe_audio_fn) -> Optional[str]:
    """The skip reason of an audio *path* of *size* bytes that is not read at
    all: no transcriber, PyAV installed but unable to load, or over
    ``MAX_TRANSCRIBE_BYTES`` when the audio cannot be transcribed in pieces.
    None for any other file."""
    if path.suffix.lower() not in AUDIO_SUFFIXES:
        return None
    if transcribe_audio_fn is None:
        return AUDIO_NO_TRANSCRIBER_REASON
    if audio_split.can_split():
        return AUDIO_DECODER_BROKEN_REASON if audio_split.decoder_error() else None
    if size > MAX_TRANSCRIBE_BYTES:
        return AUDIO_TOO_LARGE_REASON
    return None


def _is_runtime_dir(path: str, name: str) -> bool:
    """True for a folder of program runtimes a folder walk does not enter: a name
    in ``_RUNTIME_DIRS``, or a ``runtimes`` folder holding a localm runtime
    (``_HOME_RUNTIMES``)."""
    if name in _RUNTIME_DIRS:
        return True
    if name != "runtimes":
        return False
    for r in _HOME_RUNTIMES:
        sub = os.path.join(path, r)
        try:
            if _stat.S_ISDIR(os.stat(sub).st_mode):
                return True
        except FileNotFoundError:
            continue
        except OSError as exc:
            _log.debug("rag: could not check %s for a localm runtime: %s", sub, exc)
    return False


def runtime_dir_reason(path) -> str:
    """The ``not_indexed`` reason for a runtime folder a walk did not enter."""
    return f"runtime folder not searched: {path}"


def skip_dir_reason(name: str) -> str:
    """The ``not_indexed`` reason for a ``_SKIP_DIRS`` folder a walk did not enter."""
    return f"{name} folder (not searched)"


def credential_dir_reason(name: str) -> str:
    """The reason recorded for a credential folder a walk did not enter."""
    return f"{name} folder (never searched)"


# The reason recorded for the folder with localm's own collections.
INDEX_DIR_REASON = "folder of the Knowledge collections (never searched)"


# The reason recorded for a file of a walked folder that confine_index_path
# refuses, by ``ConfinementError.reason``.
_REFUSED_REASONS = {
    "outside_allowed": "link to a file outside the allowed folders",
    "denied": "in a folder on the denied list",
    "credential": "link into a credential folder",
}


# Cap the folder-walk recursion depth, bounding a pathological directory cycle.
_MAX_WALK_DEPTH = 50

# Least seconds between two done/total reports of one add_paths run; the last
# file is always reported.
_PROGRESS_EVERY_S = 0.25


def _is_file_or_dir(p) -> bool:
    """False when *p* is neither a file nor a folder now (gone, or unreadable)."""
    try:
        return Path(p).is_file() or Path(p).is_dir()
    except OSError:
        return False


def _walk_files(root: Path, *, max_depth: int = _MAX_WALK_DEPTH,
                on_pruned_dir: Optional[Callable[[Path, str], None]] = None):
    """Yield files under *root* without following linked DIRECTORIES, bounded by
    depth and a visited-realpath set.

    Never descends into a linked directory (junction OR bind-mount OR symlink)
    and refuses to revisit a resolved directory, so no directory cycle can hang
    indexing. ``_SKIP_DIRS``, credential folders (``is_credential_path``),
    the folder of the collections themselves (``in_index_dir``, unless
    *root* lies in it) and runtime folders (``_is_runtime_dir``) below *root* are pruned during descent; *root* itself and its parents are never
    matched against them. *on_pruned_dir*, when given, is called with each
    pruned folder and its ``not_indexed`` reason.

    A linked FILE **is** yielded. Confinement (a link escaping an allowed root)
    is enforced by ``_expand``'s confine loop, not here."""
    reparse_flag = getattr(_stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)
    seen: set = set()
    in_index = in_index_dir(root)
    stack: list = [(root, 0)]
    while stack:
        d, depth = stack.pop()
        if depth > max_depth:
            continue
        try:
            real = os.path.realpath(d)
        except OSError:
            continue
        if real in seen:
            continue
        seen.add(real)
        try:
            entries = list(os.scandir(d))
        except OSError:
            continue
        for e in entries:
            try:
                attrs = getattr(e.stat(follow_symlinks=False), "st_file_attributes", 0)
                if e.is_symlink() or (attrs & reparse_flag):
                    # Branch on the RESOLVED type: a linked DIRECTORY is not
                    # followed, a linked FILE is yielded.
                    try:
                        if e.is_dir(follow_symlinks=True):
                            _log.debug("rag: not following linked directory during "
                                       "index walk: %s", e.path)
                            continue
                        if e.is_file(follow_symlinks=True):
                            yield Path(e.path)
                            continue
                        # Neither: a dangling or unresolvable link.
                        _log.debug("rag: skipping unresolvable link during index "
                                   "walk: %s", e.path)
                    except OSError as exc:
                        _log.debug("rag: could not resolve link during index walk: "
                                   "%s (%s)", e.path, exc)
                    continue
                if e.is_dir(follow_symlinks=False):
                    if e.name in _SKIP_DIRS:
                        if on_pruned_dir is not None:
                            on_pruned_dir(Path(e.path), skip_dir_reason(e.name))
                        continue
                    if is_credential_path(e.name):
                        if on_pruned_dir is not None:
                            on_pruned_dir(Path(e.path), credential_dir_reason(e.name))
                        continue
                    if not in_index and in_index_dir(e.path):
                        if on_pruned_dir is not None:
                            on_pruned_dir(Path(e.path), INDEX_DIR_REASON)
                        continue
                    if _is_runtime_dir(e.path, e.name):
                        if on_pruned_dir is not None:
                            on_pruned_dir(Path(e.path), runtime_dir_reason(e.path))
                        continue
                    stack.append((Path(e.path), depth + 1))
                elif e.is_file(follow_symlinks=False):
                    yield Path(e.path)
            except OSError:
                continue


class _CollectionIndexing:
    """Mixin of ``Collection``: indexing files, folders and uploads, chunking and
    embedding each document."""

    if TYPE_CHECKING:
        name: str
        _meta: dict

        def _load(self, *, use_cache: Optional[bool] = None) -> None:
            """Provided by ``_CollectionFiles`` (files.py)."""
            ...

        def _keys_in_archives(self) -> dict:
            """Provided by ``_CollectionLeftOut`` (leftout.py)."""
            ...

        def _archive_choice(self, source, filename: str, held,
                            wanted) -> Optional[ArchiveKeys]:
            """Provided by ``_CollectionLeftOut`` (leftout.py)."""
            ...

        def _wants_more(self, key: str, source, filename: str, held, wanted) -> bool:
            """Provided by ``_CollectionLeftOut`` (leftout.py)."""
            ...

        def _note_archive(self, key: str, choice: Optional[ArchiveKeys]) -> None:
            """Provided by ``_CollectionLeftOut`` (leftout.py)."""
            ...

        def _record_left_out(self, walk: FolderWalk, read: Optional[list]) -> bool:
            """Provided by ``_CollectionLeftOut`` (leftout.py)."""
            ...

        def _drop_key(self, name: str, key: str) -> None:
            """Provided by ``_CollectionLeftOut`` (leftout.py)."""
            ...

        def _own_block(self, name: str) -> dict:
            """Provided by ``_CollectionLeftOut`` (leftout.py)."""
            ...

    @staticmethod
    def _expand(paths: list,
                policy: Optional[dict] = None,
                not_indexed: Optional[list] = None,
                walk: Optional[FolderWalk] = None) -> list[Path]:
        """Resolve files + recursive folder contents to indexable files.

        When *policy* is given, files that fail confinement (system paths,
        credential dirs, denied roots, symlinks escaping an allowed folder, or a
        model-weight / binary / credential FILE) are dropped by the confine loop
        below. With no policy (the CLI) only files under a credential folder
        are dropped; other explicit picks are unfiltered.

        A file a folder walk leaves out for its binary, media or model-weight
        extension, and a skipped or runtime folder it does not enter, is appended to
        *not_indexed*, when given, as ``{"path", "reason"}``.

        A file a folder walk meets that looks like a key, a password file or a
        certificate (``is_key_file``) is left out unless ``walk.take`` says it
        goes in. *walk*, when given, collects all of those per folder, and in
        ``refused`` the credential folders and refused files, which are not put
        into *not_indexed*."""
        walk = FolderWalk() if walk is None else walk
        refused = walk.refused
        out: list[Path] = []
        for p in paths:
            p = Path(p).expanduser()
            if p.is_file():
                out.append(resolve_keeping_mapped_drive(p))
            elif p.is_dir():
                # _walk_files (NOT rglob): it bounds directory-link loops, branches
                # on the resolved type of a link, and prunes _SKIP_DIRS during
                # descent.
                pruned: list[tuple[Path, str]] = []
                keys = walk.keys.setdefault(str(p), [])
                unread = walk.unread.setdefault(str(p), [])
                for f in sorted(_walk_files(
                        p, on_pruned_dir=lambda d, why, _p=pruned: _p.append((d, why)))):
                    if f.suffix.lower() in UNINDEXABLE_SUFFIXES:
                        unread.append({
                            "path": str(f),
                            "reason": binary_skip_reason(f.suffix.lower())})
                        continue
                    target = resolve_keeping_mapped_drive(f)
                    if is_key_file(f) or is_key_file(target):
                        keys.append(str(target))
                        if not walk.take(target):
                            continue
                    out.append(target)
                for d, why in sorted(pruned):
                    unread.append({"path": str(d), "reason": why})
                hidden = [i for i in unread if is_credential_path(Path(i["path"]).name)]
                refused.extend(hidden)
                if not_indexed is not None:
                    not_indexed.extend(i for i in unread if i not in hidden)
        # de-dup, keep order
        seen: set = set()
        deduped = [p for p in out if not (p in seen or seen.add(p))]
        kept: list[Path] = []
        for p in deduped:
            try:
                if policy is not None:
                    _st.confine_index_path(p, policy)
                elif is_credential_path(p):
                    raise _st.ConfinementError(str(p), path=p, reason="credential")
            except ValueError as e:
                # Nested escape (symlink / credential / denied), or a key file
                # under another caller's policy.
                why = _REFUSED_REASONS.get(getattr(e, "reason", ""))
                if why:
                    refused.append({"path": str(p), "reason": why})
                continue
            kept.append(p)
        return kept

    def _key_file_choice(self, key_files) -> Callable[[Path], bool]:
        """Whether a key file a walk meets goes in: it is in the collection, was
        chosen before, or *key_files* is True."""
        docs, chosen = self._meta.get("docs") or {}, self._meta.get(_CHOSEN_KEYS) or {}
        return lambda path: key_files is True or str(path) in docs or str(path) in chosen

    def _record_roots(self, paths: list) -> bool:
        """Persist the FOLDER roots among *paths*. Returns True if anything new
        was recorded.

        Only directories are recorded. An individually added FILE is already
        tracked by its own ``docs`` entry, which ``resync`` re-checks directly.

        Called from ``_add_paths_locked`` AFTER the confinement check.
        """
        roots = self._meta.setdefault("roots", {})
        if not isinstance(roots, dict):
            # An externally written meta.json could hold anything here. The bad
            # value is replaced and the collection is flagged corrupt.
            _log.warning("RAG collection %r: meta.json 'roots' was not an object "
                         "(%s); starting a fresh roots map", self.name,
                         type(roots).__name__)
            roots = {}
            self._meta["roots"] = roots
            self.corrupt = True
        changed = False
        for p in paths:
            try:
                rp = Path(p).expanduser()
                if not rp.is_dir():
                    continue
                key = str(resolve_keeping_mapped_drive(rp))
            except (OSError, ValueError) as e:
                # Already skipped by _expand; logged rather than dropped silently.
                _log.debug("rag: could not record %s as an index root: %s", p, e)
                continue
            if key not in roots:
                roots[key] = {"added": time.time()}
                changed = True
        return changed

    def _add_paths_locked(self, paths: list, *, embed_fn: Optional[EmbedFn] = None,
                          classify_fn: Optional[ClassifyFn] = None,
                          describe_image_fn: Optional[DescribeImageFn] = None,
                          transcribe_audio_fn: Optional[TranscribeAudioFn] = None,
                          on_progress: Optional[ProgressFn] = None,
                          policy: Optional[dict] = None,
                          force: bool = False,
                          allow_vector_loss: bool = False,
                          model_name: Optional[str] = None,
                          prepared: Optional[dict] = None,
                          key_files: Union[bool, dict] = False) -> dict:
        """The add_paths read-modify-write body. MUST run under
        _collection_lock(self.name) after a fresh _load() (see add_paths).
        *key_files*: see ``add_paths``.

        *prepared* is ``_prepare_model_reads``' answer: a file in it whose size
        and mtime are unchanged takes its hash and reading from there instead
        of being read again."""
        say = on_progress or (lambda _t: None)
        guarded = (self._sources_with_vectors()
                   if force and not allow_vector_loss else frozenset())
        # confine_index_path returns the RESOLVED path it validated, and that is
        # what the walk below starts from, rather than the caller's original
        # string. With no policy it enforces only the hard floor.
        paths = [_st.confine_index_path(p, policy) for p in paths]  # raises ValueError
        # Persist the FOLDER roots now that confinement has accepted them, and
        # before the expand, so an add that finds no indexable file still records
        # the folder.
        roots_changed = self._record_roots(paths)
        not_found = [str(p) for p in paths if not _is_file_or_dir(p)]
        not_indexed: list = []
        owner = by_owner(policy)
        walk = FolderWalk(self._key_file_choice(key_files))
        files = self._expand(paths, policy, not_indexed, walk)
        n_unread = len(not_indexed)
        archive_keys: dict = {}
        archives_before = dict(self._meta.get(_ARCHIVE_KEYS) or {})
        if not files:
            told = self._told_left_out(owner, walk, [], [], not_indexed, {}, {})
            if roots_changed or walk.keys:
                self._save_meta()   # metadata only: this add indexed nothing
            return {"added": 0, "updated": 0, "skipped": 0, "failed": [],
                    "not_indexed": not_indexed, "truncated": [],
                    "not_found": not_found, "chunks": len(self._chunks),
                    "key_files_kept_for_owner": 0, **told}

        added = updated = skipped = 0
        meta_dirty = False
        failed: list = []
        truncated: list = []
        prepared = prepared or {}
        describe = _checked(describe_image_fn, say)
        transcribe = _checked(transcribe_audio_fn, say)
        embed_broken = embed_fn is None
        n_total = len(files)
        last_report = [float("-inf")]
        in_archives = self._keys_in_archives()
        kept_for_owner = 0

        def _finished(n: int, text: str = "") -> None:
            """Report file *n* of *n_total* done, whatever its outcome, with
            *text* as its line: with done/total when ``_PROGRESS_EVERY_S`` has
            passed since the last such report or *n* is the last file, else the
            line alone (nothing for an empty *text*)."""
            if on_progress is None:
                return
            now = time.monotonic()
            if n == n_total or now - last_report[0] >= _PROGRESS_EVERY_S:
                last_report[0] = now
                on_progress(text, phase="indexing", done=n, total=n_total,
                            unit="files")
            elif text:
                on_progress(text)

        for index, f in enumerate(files, 1):
            key = str(f)
            # An EXPLICITLY-NAMED non-secret binary (a folder walk records these
            # in _expand), skipped before stat/read_bytes.
            if f.suffix.lower() in UNINDEXABLE_SUFFIXES:
                reason = binary_skip_reason(f.suffix.lower())
                not_indexed.append({"path": key, "reason": reason})
                _finished(index, f"skip {f.name}: {reason}")
                continue
            held = in_archives.get(key, frozenset())
            if held and not owner:
                kept_for_owner += 1
                _finished(index, f"skip {f.name}: only the owner can index it again")
                continue
            try:
                stat = f.stat()
            except OSError as e:
                failed.append({"path": key, "error": str(e)})
                _finished(index, f"failed {f.name}: {e}")
                continue
            known = self._meta["docs"].get(key)
            wanted = self._wanted_members(key, key_files)
            unread = _audio_not_read(f, stat.st_size, transcribe_audio_fn)
            if unread is not None and known is None:
                not_indexed.append({"path": key, "reason": unread})
                _finished(index, f"skip {f.name}: {unread}")
                continue
            ready = prepared.get(key)
            if ready is not None and (ready.size, ready.mtime_ns) != (stat.st_size,
                                                                      stat.st_mtime_ns):
                ready = None
            # Size and content hash decide, not mtime: a same-size edit with an
            # unchanged mtime is re-indexed, and a touched file with the same
            # content is skipped. Legacy entries lacking "hash" compare unequal
            # and self-heal on the next add.
            try:
                digest = ready.digest if ready is not None else _sha256_file(f)
            except OSError as e:
                failed.append({"path": key, "error": str(e)})
                _finished(index, f"failed {f.name}: {e}")
                continue
            if not force and known \
                    and known.get("size") == stat.st_size \
                    and known.get("hash") == digest \
                    and not (owner and maybe_archive(f.name) and self._wants_more(
                        key, f, f.name, held, wanted)):
                if known.pop("missing", None) is not None:
                    known.pop("missing_since", None)
                    meta_dirty = True
                left = (self._meta.get(_ARCHIVE_KEYS) or {}).get(key)
                if left:
                    archive_keys[key] = left
                meta_dirty |= left != archives_before.get(key)
                skipped += 1
                _finished(index)
                continue
            if unread is not None:
                not_indexed.append({"path": key, "reason": unread})
                _finished(index, f"skip {f.name}: {unread}")
                continue
            tried = None if force else self._tried_before(key, stat.st_size, digest)
            if tried is not None:
                self._report_tried(tried, key, f.name, not_indexed, failed,
                                   lambda line, i=index: _finished(i, line))
                continue
            choice = None
            try:
                if maybe_archive(f.name):
                    choice = self._archive_choice(f, f.name, held, wanted)
                if (ready is not None and ready.outcome is not None
                        and ready.keys == choice):
                    outcome = ready.outcome
                else:
                    say(f"[{index}/{len(files)}] reading {f.name}...")
                    outcome = extract_text(f, describe_image_fn=describe,
                                           transcribe_audio_fn=transcribe,
                                           on_progress=say, archive_keys=choice)
            except ExtractError as e:
                outcome = e
            if choice is not None:
                self._note_archive(key, choice)
                archive_keys[key] = sorted(choice.left)
                meta_dirty = True
            if isinstance(outcome, ExtractError):
                if outcome.remember:
                    self._remember_tried(key, stat.st_size, digest, outcome)
                    meta_dirty = True
                if isinstance(outcome, NoTextToIndex):
                    not_indexed.append({"path": key, "reason": outcome.reason})
                    _finished(index, f"skip {f.name}: {outcome.reason}")
                    if owner and known is None and is_key_file(f):
                        self._own_block(_CHOSEN_KEYS)[key] = outcome.reason
                        meta_dirty = True
                else:
                    failed.append({"path": key, "error": str(outcome)})
                    _finished(index, f"failed {f.name}: {outcome}")
                continue
            text = outcome
            meta_dirty |= self._forget_tried(key)
            self._drop_key(_CHOSEN_KEYS, key)
            self._note_cut_short(text, key, f.name, truncated, say)
            new_chunks = chunk_text(text)
            # Heuristic-first format label; the LLM tie-break is consulted only
            # for an unknown extension whose structure is unclear AND a chat model
            # loaded (classify_fn short-circuits otherwise).
            fmt = classify_format(text, f.name, classify_fn=classify_fn)
            for c in new_chunks:
                c["source"] = key
                c["format"] = fmt

            vectors, embed_broken = self._embed_doc(
                new_chunks, f"[{index}/{len(files)}]", f.name, embed_fn=embed_fn,
                embed_broken=embed_broken, model_name=model_name, say=say,
                keep_vectors=key in guarded)

            # Replace any previous chunks (and vectors) for this document
            if known:
                updated += 1
            else:
                added += 1
            self._put_doc_chunks(key, bool(known), new_chunks, vectors)
            self._meta["docs"][key] = {
                "mtime": stat.st_mtime, "size": stat.st_size,
                "hash": digest,
                "chunks": len(new_chunks),
            }
            _finished(index, f"indexed {f.name} ({count_noun(len(new_chunks), 'chunk')})")

        told = self._told_left_out(owner, walk, not_indexed[n_unread:], failed,
                                   not_indexed, archive_keys, archives_before)
        if added or updated:
            self._save(on_progress)
        elif roots_changed or meta_dirty or walk.keys or self.corrupt:
            # Nothing was indexed (every file skipped as unchanged, or every one
            # failed), so chunks and vectors are exactly as _load() read them.
            # Persist metadata only, and only when there is something to persist:
            # a newly recorded root, or a meta.json that _load() flagged corrupt
            # and rebuilt a docs map for. Mirrors the no-indexable-files early
            # return above.
            self._save_meta()
        return {"added": added, "updated": updated, "skipped": skipped,
                "failed": failed, "not_indexed": not_indexed, "truncated": truncated,
                "not_found": not_found, "chunks": len(self._chunks),
                "key_files_kept_for_owner": kept_for_owner, **told}

    @staticmethod
    def _wanted_members(key: str, key_files) -> Union[bool, frozenset]:
        """The *key_files* argument of ``add_paths`` for the archive *key*: True
        for all of its key files, else the names of the wanted ones."""
        if key_files is True:
            return True
        return frozenset((key_files or {}).get(key, ()))

    def _told_left_out(self, owner: bool, walk: FolderWalk, read: list,
                       failed: list, not_indexed: list, archive_keys: dict,
                       archives_before: dict) -> dict:
        """Record what this run left out, and return the result fields that tell
        the owner about it: ``left_out_keys`` (as ``left_out()``'s ``keys``) and
        ``new_left_out_keys``. *archive_keys*: the key files left out per archive
        of this run, *archives_before* the ones recorded before it. A new one another
        caller's run met is kept for the owner's next run. For the owner the refused entries go into
        *not_indexed*. Any other caller gets no field."""
        for entry in walk.refused:
            for root, unread in walk.unread.items():
                if entry not in unread and entry["path"].startswith(os.path.join(root, "")):
                    unread.append(entry)
        new = self._record_left_out(walk, read + [
            {"path": f["path"], "reason": UNREADABLE_REASON} for f in failed])
        new = new or any(set(left or ()) - set(archives_before.get(k) or ())
                         for k, left in archive_keys.items())
        if not owner:
            if new:
                self._meta[_NEW_KEYS] = True
            return {}
        new = bool(self._meta.pop(_NEW_KEYS, False)) or new
        not_indexed.extend(walk.refused)
        docs, chosen = self._meta.get("docs") or {}, self._meta.get(_CHOSEN_KEYS) or {}
        keys = sorted({k for found in walk.keys.values() for k in found
                       if k not in docs and k not in chosen})
        return {"left_out_keys": [{"path": k} for k in keys] + [
                    {"path": k, "members": left}
                    for k, left in archive_keys.items() if left],
                "new_left_out_keys": new}

    def _tried_before(self, key: str, size: int, digest: str) -> Optional[dict]:
        """The recorded outcome of an earlier reading of document *key* when it
        had this *size* and content *digest*, else None."""
        entry = (self._meta.get("tried") or {}).get(key)
        if isinstance(entry, dict) and entry.get("size") == size \
                and entry.get("hash") == digest:
            return entry
        return None

    def _remember_tried(self, key: str, size: int, digest: str,
                        error: ExtractError) -> None:
        """Record that reading document *key* (*size* bytes, content *digest*)
        ended in *error*, so the unchanged file is not read again."""
        entry: dict = {"size": size, "hash": digest}
        if isinstance(error, NoTextToIndex):
            entry["reason"] = error.reason
        else:
            entry["error"] = str(error)
        self._meta.setdefault("tried", {})[key] = entry

    def _forget_tried(self, key: str) -> bool:
        """Drop the recorded outcome of document *key*; whether there was one."""
        tried = self._meta.get("tried")
        return isinstance(tried, dict) and tried.pop(key, None) is not None

    @staticmethod
    def _report_tried(entry: dict, key: str, name: str, not_indexed: list,
                      failed: list, finished) -> None:
        """Report a document whose unchanged content was read before, with the
        outcome recorded then (*entry*, from ``_tried_before``)."""
        again = "unchanged since it was last read; a repair reads it again"
        if "reason" in entry:
            not_indexed.append({"path": key, "reason": entry["reason"]})
            finished(f"skip {name}: {entry['reason']} ({again})")
        else:
            error = f"{entry.get('error') or 'reading failed'} ({again})"
            failed.append({"path": key, "error": error})
            finished(f"failed {name}: {error}")

    @staticmethod
    def _note_cut_short(text: str, key: str, name: str, truncated: list,
                        say) -> None:
        """Add document *key* to *truncated* and say so when its *text* names
        parts a model's output limit cut short (``ExtractedText.cut_short``)."""
        cut = list(getattr(text, "cut_short", ()))
        if cut:
            truncated.append({"path": key, "parts": cut})
            say(f"note {name}: the description of {', '.join(cut[:5])}"
                + (f" and {len(cut) - 5} more" if len(cut) > 5 else "")
                + " was cut short by the vision model's output limit")

    def _prepare_model_reads(self, paths: list, *, describe_image_fn=None,
                             transcribe_audio_fn=None,
                             on_progress: Optional[ProgressFn] = None,
                             policy: Optional[dict] = None,
                             force: bool = False,
                             key_files: Union[bool, dict] = False) -> dict:
        """Read, WITHOUT the collection locks, the files under *paths* whose
        reading asks a model (images, PDFs and archives with
        *describe_image_fn*, audio with *transcribe_audio_fn*), so a long
        description or transcription never holds a writer lock. Unchanged files
        and files read before with the same content are only hashed.

        Returns ``{path: _Ready}`` for ``_add_paths_locked(prepared=)``, empty
        when neither model function is given. Reads the collection without a
        lock, as a search does. Raises ``ValueError`` as ``_add_paths_locked``'s
        confinement does, and ``Cancelled`` as a model function or
        *on_progress* raises it."""
        slow = _model_suffixes(describe_image_fn, transcribe_audio_fn)
        if not slow:
            return {}
        self._load()
        confined = [_st.confine_index_path(p, policy) for p in paths]
        walk = FolderWalk(self._key_file_choice(key_files))
        todo = [f for f in self._expand(confined, policy, [], walk)
                if f.suffix.lower() in slow]
        if not todo:
            return {}
        say = on_progress or (lambda _t, **_: None)
        describe = _checked(describe_image_fn, say)
        transcribe = _checked(transcribe_audio_fn, say)
        docs = self._meta.get("docs") or {}
        ready: dict = {}
        owner, in_archives = by_owner(policy), self._keys_in_archives()
        for n, f in enumerate(todo, 1):
            key = str(f)
            held = in_archives.get(key, frozenset())
            if held and not owner:
                continue
            wanted = self._wanted_members(key, key_files)
            try:
                stat = f.stat()
                if _audio_not_read(f, stat.st_size, transcribe_audio_fn) is not None:
                    continue
                digest = _sha256_file(f)
            except OSError:
                continue
            known = docs.get(key) if isinstance(docs, dict) else None
            unchanged = (isinstance(known, dict) and known.get("size") == stat.st_size
                         and known.get("hash") == digest
                         and not (owner and maybe_archive(f.name) and self._wants_more(
                             key, f, f.name, held, wanted)))
            outcome = choice = None
            if force or not (unchanged
                             or self._tried_before(key, stat.st_size, digest)):
                say(f"reading {f.name} ({n} of {len(todo)} read with a model)...",
                    phase="reading with a model", done=n - 1, total=len(todo),
                    unit="files")
                try:
                    if maybe_archive(f.name):
                        choice = self._archive_choice(f, f.name, held, wanted)
                    outcome = extract_text(f, describe_image_fn=describe,
                                           transcribe_audio_fn=transcribe,
                                           on_progress=say, archive_keys=choice)
                except ExtractError as e:
                    outcome = e
            ready[key] = _Ready(stat.st_size, stat.st_mtime_ns, digest, outcome, choice)
        return ready

    def _prepare_model_uploads(self, uploads: list, *, describe_image_fn=None,
                               transcribe_audio_fn=None,
                               on_progress: Optional[ProgressFn] = None,
                               force: bool = False, owner: bool = True,
                               key_files: bool = False) -> dict:
        """``_prepare_model_reads`` for *uploads*: ``{content hash: _Ready}``
        for each upload whose reading asks a model, read without the collection
        locks. Unchanged uploads are left out."""
        slow = _model_suffixes(describe_image_fn, transcribe_audio_fn)
        todo = [u for u in uploads
                if Path(str(u.get("filename") or "")).suffix.lower() in slow]
        if not todo:
            return {}
        self._load()
        say = on_progress or (lambda _t, **_: None)
        describe = _checked(describe_image_fn, say)
        transcribe = _checked(transcribe_audio_fn, say)
        docs = self._meta.get("docs") or {}
        ready: dict = {}
        in_archives = self._keys_in_archives() if owner else {}
        for n, up in enumerate(todo, 1):
            filename = (str(up.get("filename") or "").strip() or "upload")
            data = up.get("data") or b""
            digest = hashlib.sha256(data).hexdigest()
            key = f"upload:{filename}"
            known = docs.get(key) if isinstance(docs, dict) else None
            held = in_archives.get(key, frozenset())
            if (not force and isinstance(known, dict) and known.get("hash") == digest
                    and not (owner and maybe_archive(filename) and self._wants_more(
                        key, data, filename, held, key_files or ()))):
                continue
            choice = None
            say(f"reading {filename} ({n} of {len(todo)} read with a model)...",
                phase="reading with a model", done=n - 1, total=len(todo), unit="files")
            try:
                if owner and maybe_archive(filename):
                    choice = self._archive_choice(data, filename, held, key_files or ())
                outcome = _st.extract_bytes(data, filename, describe_image_fn=describe,
                                            transcribe_audio_fn=transcribe,
                                            on_progress=say, archive_keys=choice)
            except ExtractError as e:
                outcome = e
            ready[digest] = _Ready(len(data), None, digest, outcome, choice)
        return ready

    def _add_uploads_locked(self, uploads: list, *,
                            embed_fn: Optional[EmbedFn] = None,
                            classify_fn: Optional[ClassifyFn] = None,
                            describe_image_fn: Optional[DescribeImageFn] = None,
                            transcribe_audio_fn: Optional[TranscribeAudioFn] = None,
                            on_progress: Optional[ProgressFn] = None,
                            force: bool = False,
                            allow_vector_loss: bool = False,
                            model_name: Optional[str] = None,
                            prepared: Optional[dict] = None,
                            owner: bool = True, key_files: bool = False) -> dict:
        """The add_uploads body. MUST run under _collection_lock after _load().
        *prepared* is ``_prepare_model_uploads``' answer. *owner*, *key_files*:
        see ``add_uploads``.

        Mirrors the per-document body of _add_paths_locked (chunk -> embed ->
        replace-prior-chunks -> record meta), but sourced from in-memory bytes with
        a hash-only dedup (no fs mtime/size)."""
        # The no-op accepts **_ because _finished below passes the structured
        # keywords ProgressFn carries.
        say = on_progress or (lambda _t, **_: None)
        added = updated = skipped = 0
        failed: list = []
        not_indexed: list = []
        truncated: list = []
        prepared = prepared or {}
        describe = _checked(describe_image_fn, say)
        transcribe = _checked(transcribe_audio_fn, say)
        embed_broken = embed_fn is None
        in_archives = self._keys_in_archives() if owner else {}
        archive_keys: dict = {}
        n_total = len(uploads)
        guarded = (self._sources_with_vectors()
                   if force and not allow_vector_loss else frozenset())

        def _finished(n: int, text: str) -> None:
            """Report one item DONE, whatever its outcome.

            Called on every exit from the loop body, including the two that
            `continue`, so the done-SEQUENCE is exactly 1..n_total. Progress is
            about how far the LOOP got, not how many succeeded.
            """
            say(text, phase="indexing uploads", done=n, total=n_total,
                unit="files")

        for n_done, up in enumerate(uploads, start=1):
            filename = (str(up.get("filename") or "").strip() or "upload")
            data = up.get("data") or b""
            key = f"upload:{filename}"
            digest = hashlib.sha256(data).hexdigest()
            known = self._meta["docs"].get(key)
            held = in_archives.get(key, frozenset())
            if (not force and known and known.get("hash") == digest
                    and not (owner and maybe_archive(filename) and self._wants_more(
                        key, data, filename, held, key_files or ()))):
                skipped += 1
                if owner:
                    archive_keys[key] = (self._meta.get(_ARCHIVE_KEYS) or {}).get(key)
                _finished(n_done, f"skip {filename} (unchanged)")
                continue
            tried = None if force else self._tried_before(key, len(data), digest)
            if tried is not None:
                self._report_tried(tried, key, filename, not_indexed, failed,
                                   lambda line, n=n_done: _finished(n, line))
                continue
            choice = None
            try:
                if owner and maybe_archive(filename):
                    choice = self._archive_choice(data, filename, held, key_files or ())
                if digest in prepared and prepared[digest].keys == choice:
                    outcome = prepared[digest].outcome
                else:
                    say(f"[{n_done}/{n_total}] reading {filename}...")
                    outcome = _st.extract_bytes(data, filename, describe_image_fn=describe,
                                                transcribe_audio_fn=transcribe,
                                                on_progress=say, archive_keys=choice)
            except ExtractError as e:
                outcome = e
            if choice is not None:
                self._note_archive(key, choice)
                archive_keys[key] = sorted(choice.left)
            if isinstance(outcome, ExtractError):
                if outcome.remember:
                    self._remember_tried(key, len(data), digest, outcome)
                if isinstance(outcome, NoTextToIndex):
                    not_indexed.append({"path": key, "reason": outcome.reason})
                    _finished(n_done, f"skip {filename}: {outcome.reason}")
                else:
                    failed.append({"path": key, "error": str(outcome)})
                    _finished(n_done, f"failed {filename}: {outcome}")
                continue
            text = outcome
            self._forget_tried(key)
            self._note_cut_short(text, key, filename, truncated, say)
            new_chunks = chunk_text(text)
            # Same heuristic-first labeling as add_paths (see there).
            fmt = classify_format(text, filename, classify_fn=classify_fn)
            for c in new_chunks:
                c["source"] = key
                c["format"] = fmt

            vectors, embed_broken = self._embed_doc(
                new_chunks, f"[{n_done}/{n_total}]", filename, embed_fn=embed_fn,
                embed_broken=embed_broken, model_name=model_name, say=say,
                keep_vectors=key in guarded)

            if known:
                updated += 1
            else:
                added += 1
            self._put_doc_chunks(key, bool(known), new_chunks, vectors)
            self._meta["docs"][key] = {
                "size": len(data), "hash": digest,
                "chunks": len(new_chunks), "uploaded": True,
                **({} if owner else {_BY_KEY: True}),
            }
            _finished(n_done, f"indexed {filename} "
                              f"({count_noun(len(new_chunks), 'chunk')})")

        self._save(on_progress)
        return {"added": added, "updated": updated, "skipped": skipped,
                "failed": failed, "not_indexed": not_indexed, "truncated": truncated,
                "chunks": len(self._chunks),
                **({"left_out_keys": [{"path": k, "members": left}
                                      for k, left in archive_keys.items() if left]}
                   if owner else {})}

    def _embed_doc(self, new_chunks: list, position: str, label: str, *,
                   embed_fn: Optional[EmbedFn], embed_broken: bool,
                   model_name: Optional[str], say: ProgressFn,
                   keep_vectors: bool = False) -> tuple[list, bool]:
        """Vectors for one document's *new_chunks*, all None when embedding is
        unavailable, fails, or yields non-finite values, and whether embedding is
        now broken for the rest of the batch. A refusal of this document's text
        (``EmbedTextRefused``) breaks nothing for the next. *position* (``[i/n]``) and *label*
        (the document's name) go into the progress messages.

        Raises ``ValueError``, after saving the documents this call already
        finished, when the vectors' dimensionality differs from the
        collection's.

        *keep_vectors* is set for a forced re-index of a document that has
        vectors: when they cannot be recomputed, ``EmbeddingLossRefused`` is
        raised instead of indexing it lexical-only, and the caller saves
        nothing.

        The vectors are labelled with the model *embed_fn*'s result names
        (``EmbeddedVectors.model``), else with *model_name*."""
        vectors: list = [None] * len(new_chunks)
        if keep_vectors and new_chunks and (embed_fn is None or embed_broken):
            raise self._loss_refusal(label, "no embedding model was available")
        if not embed_broken and new_chunks:
            say(f"{position} embedding {label} "
                f"({count_noun(len(new_chunks), 'chunk')})...")
            try:
                vecs = embed_fn([c["text"] for c in new_chunks])
            except Exception as e:
                if keep_vectors:
                    raise self._loss_refusal(label, f"embedding failed: {e}") from e
                if isinstance(e, EmbedTextRefused):
                    say(f"the embedding model refused {label} ({e}) - indexing it "
                        "lexical-only")
                else:
                    embed_broken = True
                    say(f"embeddings unavailable ({e}) - indexing lexical-only")
            else:
                if len(vecs) != len(new_chunks):
                    if keep_vectors:
                        raise self._loss_refusal(
                            label, f"the embedder returned {len(vecs)} vectors "
                                   f"for {count_noun(len(new_chunks), 'chunk')}")
                    say(f"embeddings unavailable (the embedder returned "
                        f"{count_noun(len(vecs), 'vector')} for "
                        f"{count_noun(len(new_chunks), 'chunk')}) - indexing "
                        f"{label} lexical-only")
                else:
                    if not _vectors_finite(vecs):
                        # A NaN/inf component: no vectors are stored for this
                        # doc (lexical-only) and the degrade is reported.
                        if keep_vectors:
                            raise self._loss_refusal(
                                label, "the embedder returned non-finite "
                                       "(NaN/inf) values")
                        say(f"embeddings had non-finite (NaN/inf) values for "
                            f"{label} - indexing it lexical-only")
                    else:
                        new_dim = _first_dim(vecs)
                        # A different embedding dimensionality means a
                        # different model: refused rather than stored as
                        # mixed-dim vectors.
                        if (self._vec_dim is not None and new_dim is not None
                                and new_dim != self._vec_dim):
                            # Persist every file this call already finished
                            # before raising: the exception HALTS the batch,
                            # and add_paths()/add_uploads() otherwise _save()
                            # only once at the very end.
                            self._save()
                            raise ValueError(self._dim_mismatch_message(new_dim))
                        vectors = vecs
                        model_name = getattr(vecs, "model", None) or model_name
                        if self._vec_dim is None and new_dim is not None:
                            self._vec_dim = new_dim
                            # Record which model built this index, the same
                            # key reembed() writes.
                            if model_name:
                                self._meta["embedding_model"] = str(model_name)
                        elif (new_dim is not None and model_name
                                and model_name != _st.current_embedding_label(self._meta)):
                            # Same dimension as before but a different named
                            # model: the recorded label above still names
                            # only the first model, so mark the vectors as
                            # spanning more than one.
                            self._meta["embedding_model_mixed"] = True
        return vectors, embed_broken

    def _sources_with_vectors(self) -> frozenset:
        """The sources that have at least one stored vector."""
        if not self._vectors:
            return frozenset()
        return frozenset(c.get("source")
                         for c, v in zip(self._chunks, self._vectors, strict=False)
                         if v)

    def _loss_refusal(self, label: str, why: str) -> EmbeddingLossRefused:
        """The refusal for a forced re-index that could not keep *label*'s
        vectors."""
        return EmbeddingLossRefused(
            f"{label}: {why}. Re-indexing it would remove the embeddings "
            f"'{self.name}' has for it, so nothing was changed.")

    def _put_doc_chunks(self, key: str, replace: bool, new_chunks: list,
                        vectors: list) -> None:
        """Append document *key*'s *new_chunks* and their *vectors*, first
        dropping the chunks (and vectors) it already has when *replace*."""
        if replace:
            keep = [i for i, c in enumerate(self._chunks)
                    if c.get("source") != key]
            self._chunks = [self._chunks[i] for i in keep]
            if self._vectors is not None:
                self._vectors = [self._vectors[i] for i in keep]
        if self._vectors is None:
            self._vectors = [None] * len(self._chunks)
        self._chunks.extend(new_chunks)
        self._vectors.extend(vectors)

    def _dim_mismatch_message(self, new_dim: int) -> str:
        """The refusal a user sees when they change embedding model.

        Names the collection, both models where known, and the command that
        re-embeds in place without touching the source files.
        """
        was = self.embedding_model()
        built = f" with {was}" if was else ""
        return (
            f"Embedding dimension changed ({self._vec_dim} -> {new_dim}): "
            f"collection {self.name!r} was built{built} and its stored vectors "
            f"cannot be mixed with a different model's. Re-embed it in place from "
            f"the text already stored (no source files needed, nothing deleted):\n"
            f"    localm rag reembed {self.name}\n"
            f"or use 'Re-embed' on the Knowledge page. To keep the existing index "
            f"instead, switch the embedding model back{built}.")
