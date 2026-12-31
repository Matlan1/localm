# SPDX-License-Identifier: AGPL-3.0-or-later
"""Re-syncing a collection with the folders it was indexed from."""

from __future__ import annotations

import time
from pathlib import Path
from typing import TYPE_CHECKING, Optional

from localm.rag import store as _st

from .confine import (ConfinementError, _network_drives_allowed_fresh, _path_within, by_owner,
                      floor_refusal, is_credential_path, is_senders_own)
from .leftout import _CollectionLeftOut
from .types import ProgressFn


class _Skipped:
    """Where a re-sync does not look: in what is *unavailable*, and in the roots *blocked* for it
    but for the folders *parts* in them (each root as ``_partition_roots`` names it)."""

    def __init__(self, unavailable: list, blocked: list, parts: list) -> None:
        self._gone, self._blocked = ([Path(r["root"]) for r in found] for found in (unavailable, blocked))
        self._parts = parts

    def gone(self, path: Path) -> bool:
        """Whether *path* lies in what is unavailable."""
        return any(_path_within(path, r) for r in self._gone)

    def hold(self, path: Path) -> bool:
        """Whether *path* lies where the re-sync does not look."""
        return self.gone(path) or (
            any(_path_within(path, r) for r in self._blocked)
            and not any(_path_within(path, p) for p in self._parts))


class _CollectionResync(_CollectionLeftOut):
    """Mixin of ``Collection``: re-walking the indexed folders and reconciling
    vanished documents."""

    if TYPE_CHECKING:
        _meta: dict

        def _load(self, *, use_cache: Optional[bool] = None) -> None:
            """Provided by ``_CollectionFiles`` (files.py)."""
            ...

        def _save_meta(self) -> None:
            """Provided by ``_CollectionFiles`` (files.py)."""
            ...

        def roots(self) -> list:
            """Provided by ``_CollectionIntrospection`` (introspect.py)."""
            ...

        def _prepare_model_reads(self, paths: list, *, describe_image_fn=None,
                                 transcribe_audio_fn=None,
                                 on_progress: Optional[ProgressFn] = None,
                                 policy: Optional[dict] = None,
                                 force: bool = False) -> dict:
            """Provided by ``_CollectionIndexing`` (indexing.py)."""
            ...

    def _resync_targets(self, policy, say, partition=None, kept=None):
        """``(targets, unavailable, blocked, parts, refused)`` of a re-sync: the available
        roots, *parts* (``_own_parts``) and the re-indexable document files, the roots that are
        unavailable or refused, what of which is left alone says ``_Skipped``, and *refused*
        (``_own_parts``).
        *partition*: a ``_partition_roots`` answer to use instead of probing
        the roots again. *kept*: see ``_resyncable_files``. Reads the loaded
        collection only."""
        available, unavailable, blocked = (partition if partition is not None
                                           else self._partition_roots(policy, say))
        parts, lost, refused = self._own_parts(policy, available, blocked, say)
        unavailable = unavailable + lost
        targets: list = [*available, *parts]
        targets.extend(self._resyncable_files([Path(r["root"]) for r in unavailable], policy, say,
                                              kept, tuple(Path(r["root"]) for r in blocked)))
        return targets, unavailable, blocked, parts, refused

    def _own_parts(self, policy, available, blocked, say) -> tuple:
        """``(parts, lost, refused)``: the folders of a key with folders of its own
        (``key_scoped``) that lie in a root *blocked* for it, not the ones an *available* root
        holds; and those of them that are unavailable or refused, as in ``_partition_roots`` and
        with that root as ``own``."""
        if not (policy or {}).get("key_scoped"):
            return [], [], []
        inside = {str(f): b["root"] for f in policy["allowed"] for b in blocked if _path_within(Path(f), Path(b["root"]))
                  and not any(_path_within(Path(f), a) for a in available)}
        parts, lost, refused = self._look_at(list(inside), policy, say)
        return parts, *([{**r, "own": inside[r["root"]]} for r in found] for found in (lost, refused))

    def _prepare_resync_reads(self, *, describe_image_fn=None, transcribe_audio_fn=None,
                              on_progress=None, policy=None, force=False) -> tuple:
        """``(prepared, scan)``: ``_prepare_model_reads`` for what a re-sync
        would index, without the collection locks, and the root probe it made
        (None when nothing was probed). Both are for ``_resync_locked``'s
        *prepared* and *scan*."""
        if not (describe_image_fn or transcribe_audio_fn):
            return {}, None
        self._load()
        lines: list = []
        roots = tuple(self.roots())
        partition = self._partition_roots(policy, lambda *a, **k: lines.append((a, k)))
        scan = (roots, partition, lines)
        targets = self._resync_targets(policy, lambda *_a, **_k: None, partition)[0]
        if not targets:
            return {}, scan
        return self._prepare_model_reads(
            targets, describe_image_fn=describe_image_fn,
            transcribe_audio_fn=transcribe_audio_fn, on_progress=on_progress,
            policy=policy, force=force), scan

    def _resync_locked(self, *, embed_fn, classify_fn, describe_image_fn,
                       on_progress, policy, force, prune_missing,
                       allow_vector_loss=False, model_name=None,
                       transcribe_audio_fn=None, prepared=None, scan=None,
                       sender=None) -> dict:
        """The resync body. MUST run under _collection_lock after _load(). *sender*:
        see ``_add_paths_locked``.
        *prepared*: see ``_add_paths_locked``. *scan*: the root probe of
        ``_prepare_resync_reads``, used (and its progress lines repeated) when
        the collection's roots are still the ones it probed."""
        say = on_progress or (lambda _t: None)
        partition = None
        if scan is not None and scan[0] == tuple(self.roots()):
            partition = scan[1]
            for args, kwargs in scan[2]:
                say(*args, **kwargs)
        kept_for_owner: list = []
        targets, unavailable, blocked, parts, refused = self._resync_targets(
            policy, say, partition, kept_for_owner)
        # What it holds is not flagged this run, and only credential-folder documents are pruned.
        skipped = _Skipped(unavailable, blocked, parts)

        # Snapshot the flagged-missing set BEFORE indexing: re-indexing a document
        # REPLACES its docs entry wholesale (_add_paths_locked), dropping the
        # flag.
        docs_before = self._meta.get("docs", {})
        was_missing = {k for k, e in docs_before.items()
                       if isinstance(e, dict) and e.get("missing")}

        if targets:
            result = self._add_paths_locked(
                targets, embed_fn=embed_fn, classify_fn=classify_fn,
                describe_image_fn=describe_image_fn,
                transcribe_audio_fn=transcribe_audio_fn, on_progress=on_progress,
                policy=policy, force=force, allow_vector_loss=allow_vector_loss,
                model_name=model_name, prepared=prepared, sender=sender, parts=parts)
        else:
            result = {"added": 0, "updated": 0, "skipped": 0, "failed": [],
                      "not_indexed": [], "truncated": [], "not_found": [],
                      "chunks": len(self._chunks), "key_files_kept_for_owner": 0}
        result["key_files_kept_for_owner"] += len(kept_for_owner)
        if parts:
            # One of *parts* can lie in another and is walked twice then.
            result["not_indexed"] = list({i["path"]: i for i in result["not_indexed"]}.values())
        if self._forget_tried_gone(skipped):
            self._save_meta()

        owner_only = set() if by_owner(policy) else self.hidden_from(sender or "")
        shown = {} if by_owner(policy) else {"shown": set(self._meta.get("docs", {})) - owner_only | {
            i["path"] for i in (*result["failed"], *result["not_indexed"]) if is_senders_own(i["path"], policy)}}
        missing, restored, pruned = self._reconcile_missing(
            skipped, was_missing=was_missing,
            prune_missing=prune_missing, say=say)
        if pruned:
            self._save(on_progress)  # chunks and vectors changed
        elif missing or restored:
            self._save_meta()       # only flags changed - see _save_meta

        docs = self._meta.get("docs", {})
        result.update({
            # Re-read AFTER the reconcile: pruning drops chunks, so the count
            # _add_paths_locked returned is stale by then.
            "chunks": len(self._chunks),
            "roots": self.roots(),
            "unavailable_roots": unavailable,
            "blocked_roots": [*(self._blocked_told(b, parts, skipped, targets) for b in blocked), *refused]
                             if (policy or {}).get("key_scoped") else blocked,
            "missing": missing,
            "still_missing": sorted(
                k for k, e in docs.items()
                if isinstance(e, dict) and e.get("missing") and k not in missing),
            "restored": restored,
            "pruned": pruned,
            # For a run that is not the owner's: the documents only the owner is told of, and
            # what of localm's own files the key is told of.
            "owner_only": owner_only, **shown,
            "missing_total": sum(
                1 for e in docs.values()
                if isinstance(e, dict) and e.get("missing")),
            # Why semantic search is degraded, AFTER this run (None when it is
            # fine).
            "vector_degrade_reason": self.vector_degrade_reason,
        })
        return result

    def _blocked_told(self, blocked: dict, parts: list, skipped: _Skipped, targets: list) -> dict:
        """The root *blocked* as a key with folders of its own is told of it: with ``parts``,
        those of *parts* in it, and ``not_looked``, the documents in it that this run left alone."""
        root, read = Path(blocked["root"]), [t for t in targets if t.is_dir() and t not in parts]
        singly = {str(t) for t in targets}
        return {**blocked, "parts": [str(p) for p in parts if _path_within(p, root)], "not_looked": [
            d for d in self._meta.get("docs", {}) if not str(d).startswith("upload:") and d not in singly and _path_within(Path(d), root)
            and (skipped.gone(Path(d)) or skipped.hold(Path(d)) and not any(_path_within(Path(d), r) for r in read))]}

    def _partition_roots(self, policy: Optional[dict], say: ProgressFn):
        """Split the persisted roots into (available, unavailable, blocked).

        Availability is checked FIRST and reported, never assumed. ``is_dir()``
        answers most of that; see ``_unmounted_reason`` for the case it cannot
        see."""
        return self._look_at(self.roots(), policy, say)

    def _look_at(self, folders: list, policy: Optional[dict], say: ProgressFn) -> tuple:
        """``_partition_roots`` for *folders*."""
        available: list = []
        unavailable: list = []
        blocked: list = []
        for raw in folders:
            root = Path(raw)
            if not root.is_dir():
                # is_dir() is False for gone, unreadable, AND replaced-by-a-file.
                # The response is the same for all three (skip whole, touch
                # nothing); this branches only to report the right reason.
                reason = ("the indexed folder is now a file, not a directory"
                          if root.exists() else
                          "the indexed folder is not available (deleted, "
                          "unmounted, or unreadable)")
                unavailable.append({"root": raw, "reason": reason})
                say(f"skipping {raw}: {reason} - nothing under it was changed")
                continue
            reason = self._unmounted_reason(root)
            if reason:
                unavailable.append({"root": raw, "reason": reason})
                say(f"skipping {raw}: {reason} - nothing under it was changed")
                continue
            try:
                _st.confine_index_path(root, policy)
            except ValueError as e:
                blocked.append({"root": raw, "reason": str(e)})
                say(f"skipping {raw}: {e}")
                continue
            available.append(root)
        return available, unavailable, blocked

    def _unmounted_reason(self, root: Path) -> Optional[str]:
        """Why *root* looks like an UNMOUNTED mount point, or None if it is fine.

        ``is_dir()`` cannot see this on POSIX: unmounting leaves the mount point
        behind as an ordinary, existing, EMPTY directory, no mount any more.

        Both are required: *root* is empty, and this collection holds documents
        indexed under it.
        """
        try:
            if next(root.iterdir(), None) is not None:
                return None
        except OSError:
            # Could not look inside at all: reported as unavailable, so nothing
            # under this root is touched.
            return ("the indexed folder could not be read (disconnected, or "
                    "permission denied)")
        if not self._has_docs_under(root):
            return None
        return "the indexed folder is empty, so its drive or share may be unmounted"

    def _has_docs_under(self, root: Path) -> bool:
        """True when at least one indexed document's source lives under *root*.

        Uploads are excluded: an ``upload:`` key is not a filesystem path, so it
        can neither be under a root nor be evidence that one lost its contents."""
        return any(
            not str(key).startswith("upload:") and _path_within(Path(key), root)
            for key in self._meta.get("docs", {})
        )

    def _forget_tried_gone(self, skipped: _Skipped) -> bool:
        """Drop the recorded reading outcomes, archive key files and chosen key
        files of files that no longer exist, leaving those that *skipped* holds
        alone; whether any was dropped."""
        def is_gone(key) -> bool:
            p = Path(key)
            if str(key).startswith("upload:") or skipped.hold(p):
                return False
            try:
                return not p.is_file()
            except OSError:
                return False

        dropped = self._forget_left_out_gone(is_gone)
        tried = self._meta.get("tried")
        if not isinstance(tried, dict):
            return dropped
        gone = [key for key in tried if is_gone(key)]
        for key in gone:
            del tried[key]
        return dropped or bool(gone)

    def _resyncable_files(self, skipped_roots: list, policy: Optional[dict],
                          say: ProgressFn, kept: Optional[list] = None, blocked: tuple = ()) -> list:
        """Existing document source files that are safe to re-index this run.

        Uploads have no source file (``upload:`` keys) and are skipped. So is
        anything under a skipped root, and anything the current policy refuses;
        the last of those is filtered HERE rather than handed to
        ``_add_paths_locked``, whose top-level confinement check raises. With no
        policy the hard floor alone applies. *kept* collects the key files left
        out because the run is not the owner's. *blocked*: the roots the policy
        refuses, already reported; what it refuses under them is not reported again."""
        out: list = []
        allow_net = _network_drives_allowed_fresh() if policy is None else None
        for key in sorted(self._meta.get("docs", {})):
            if str(key).startswith("upload:"):
                continue
            p = Path(key)
            if any(_path_within(p, r) for r in skipped_roots):
                continue
            try:
                if not p.is_file():
                    continue        # gone: the missing pass decides what to do
            except OSError:
                continue
            if policy is not None:
                try:
                    _st.confine_index_path(p, policy)
                except ValueError as e:
                    if not any(_path_within(p, r) for r in blocked):
                        say(f"skipping {key}: {e}")
                    if (kept is not None and isinstance(e, ConfinementError)
                            and e.reason == "secret_file"):
                        kept.append(key)
                    continue
            else:
                reason = floor_refusal(p, allow_net)
                if reason:
                    say(f"skipping {key}: {reason}")
                    continue
            out.append(p)
        return out

    def _reconcile_missing(self, skipped: _Skipped, *, was_missing: set,
                           prune_missing: bool, say: ProgressFn):
        """Flag documents whose file has vanished, clear the flag on ones that
        came back, and prune only when explicitly asked. A document whose source
        lies under a credential folder is always pruned, whether or not the file
        or its root still exists. Returns
        (newly_missing, restored, pruned) as lists of doc keys.

        *was_missing* is the flagged set as it stood BEFORE this run indexed
        anything; a document that came back CHANGED has already been re-indexed,
        which rewrites its entry and drops the flag.

        Mutates ``self._meta`` / ``self._chunks`` in place; the caller saves."""
        docs = self._meta.get("docs", {})
        newly_missing: list = []
        restored: list = []
        pruned: list = []
        for key in sorted(docs):
            entry = docs.get(key)
            if not isinstance(entry, dict) or str(key).startswith("upload:"):
                continue
            p = Path(key)
            if is_credential_path(p):
                pruned.append(key)
                continue
            if skipped.hold(p):
                continue        # unreachable root: no verdict, no change
            try:
                present = p.exists()
            except (OSError, ValueError):
                # Could not ask at all: treated as present, so an unanswerable
                # question is never resolved in the destructive direction.
                present = True
            if present:
                entry.pop("missing", None)
                entry.pop("missing_since", None)
                if key in was_missing:
                    restored.append(key)
                    say(f"back: {key}")
                continue
            if prune_missing:
                pruned.append(key)
            elif not entry.get("missing"):
                entry["missing"] = True
                entry["missing_since"] = time.time()
                newly_missing.append(key)
                say(f"missing: {key} (kept in the index, flagged)")
        if pruned:
            drop = set(pruned)
            keep = [i for i, c in enumerate(self._chunks)
                    if c.get("source") not in drop]
            self._chunks = [self._chunks[i] for i in keep]
            if self._vectors is not None:
                self._vectors = [self._vectors[i] for i in keep]
            for key in pruned:
                docs.pop(key, None)
                self._drop_left_out(key)
                say(f"pruned: {key}")
        return newly_missing, restored, pruned
