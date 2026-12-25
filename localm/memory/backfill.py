# SPDX-License-Identifier: AGPL-3.0-or-later
"""Fill in missing memory vectors across every namespace, to completion.

Walks every namespace under the memory root and drives the bounded
``MemoryStore.backfill_vectors`` (64 records per call) until nothing is left to
embed, so a caller that needs completion - `setup-embeddings` - gets it.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Optional

# A namespace can be large, and each pass re-saves the whole store. This caps the
# total work one invocation does; the remainder is picked up by the next run. It
# is a stop, not a budget.
_MAX_PASSES_PER_NS = 400


def _namespaces(root: Path):
    """Every namespace store file under *root*.

    Layout is ``<root>/<agent>/<ns_hash>.jsonl`` (see store.namespace_file). The
    files that live beside a store have a second part in their name
    (``<ns_hash>.forgotten.jsonl``, ``<ns_hash>.corrections.jsonl``) and are none.
    """
    if not root.is_dir():
        return []
    return sorted(p for p in root.glob("*/*.jsonl") if "." not in p.stem)


def drop_sidecar_vectors(root: Path) -> None:
    """Delete the vector files older versions made for the archives of dropped facts
    and for the pending corrections under *root*. Never raises; a file that cannot be
    deleted is logged."""
    from localm.memory.store import SIDECAR_VECTORS
    for suffix in SIDECAR_VECTORS:
        for path in root.glob(f"*/*{suffix}"):
            try:
                path.unlink(missing_ok=True)
            except OSError as e:
                from localm.debuglog import logger as _dbg
                _dbg.warning("memory: could not delete the leftover file %s (%s)", path.name, e)


def backfill_all(root: Path, embed_fn: Optional[Callable], *,
                 on_progress: Optional[Callable] = None,
                 allowed: Optional[Callable] = None,
                 waiting: Optional[Callable] = None,
                 later: Optional[Callable] = None) -> dict:
    """Embed every vectorless record in every namespace under *root*. *allowed*,
    when given, is asked before each embedding and each write (see
    ``MemoryStore.backfill_vectors``); a False answer ends the run. *waiting* is asked, too.
    With *later*, the long records are not embedded here: it is called with each store that
    has one without vectors, and ``remaining`` does not count them.

    Returns ``{"namespaces": n, "embedded": n, "remaining": n, "unreadable": n}``.
    ``remaining`` is non-zero only when a namespace hit ``_MAX_PASSES_PER_NS`` or
    an embed call kept failing, so a caller can report a shortfall instead of
    claiming completion. ``unreadable`` counts namespaces that could not even be
    opened (corrupt JSONL, a locked file); it is separate from ``remaining``
    because such a namespace's true vectorless count is unknown, not zero.
    """
    if embed_fn is None:
        return {"namespaces": 0, "embedded": 0, "remaining": 0, "unreadable": 0}

    from localm.memory.store import MemoryStore

    drop_sidecar_vectors(root)
    embedded = 0
    remaining = 0
    unreadable = 0
    seen = 0
    for path in _namespaces(root):
        if allowed is not None and not allowed():
            break
        try:
            store = MemoryStore.open_file(path)
        except Exception as e:
            unreadable += 1
            from localm.debuglog import logger as _dbg
            _dbg.warning("memory backfill: could not open namespace %s (%s)",
                         path, e)
            continue
        seen += 1
        failed: set = set()
        for _ in range(_MAX_PASSES_PER_NS):
            try:
                filled = store.backfill_vectors(embed_fn, allowed=allowed, failed=failed, waiting=waiting,
                                                long=later is None)
            except Exception:
                # One namespace failing must not abandon the rest; the shortfall
                # shows up in "remaining" rather than as a silent success.
                break
            if not filled:
                break
            embedded += filled
            if on_progress:
                on_progress(embedded)
        if later is not None and store.vectorless_count() > store.vectorless_count(long=False):
            later(store)
        remaining += store.vectorless_count(long=later is None)
    return {"namespaces": seen, "embedded": embedded, "remaining": remaining,
            "unreadable": unreadable}


def vectorless_scan(root: Path) -> tuple[int, int]:
    """Count vectorless records across every namespace under *root*, and count
    namespaces that could not even be opened (corrupt JSONL, a locked or
    unreadable file). Returns ``(total, unreadable)``.

    An unreadable namespace contributes 0 to ``total``, exactly as a fully
    embedded namespace does, so the two counts are returned separately and a
    caller can tell them apart.
    """
    from localm.memory.store import MemoryStore

    total = 0
    unreadable = 0
    for path in _namespaces(root):
        try:
            total += MemoryStore.open_file(path).vectorless_count()
        except Exception as e:
            unreadable += 1
            from localm.debuglog import logger as _dbg
            _dbg.warning("memory backfill: could not open namespace %s (%s)",
                         path, e)
    return total, unreadable


def vectorless_total(root: Path) -> int:
    """How many records across every namespace still lack a vector. Used to
    decide whether a backfill is worth announcing, and to report honestly."""
    total, _unreadable = vectorless_scan(root)
    return total
