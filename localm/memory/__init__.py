# SPDX-License-Identifier: AGPL-3.0-or-later
"""localm agent-memory: a local-first, privacy-gated, scoped memory layer.

Semantic (facts/preferences) + episodic (past interactions) memory that lets an
agent recall across sessions with no cloud dependency. A small, auditable store
(JSONL + BM25 + optional on-device embeddings, mirroring ``localm/rag``) with:
  - recency + importance + relevance retrieval (Generative-Agents blend),
  - an ADD/UPDATE/DELETE/NO_OP consolidation loop + decay/forgetting on the write
    path,
  - hard ``(principal, agent, scope_key)`` namespacing (never leak across users or
    projects),
  - a privacy gate on EVERY durable write (``writes_allowed``), and
  - poisoning defence: every recalled memory is neutralised (``localm.textguard``)
    and injected inside a fenced, labelled data-not-instructions block.

Consumers: the memory plugin (server-side recall inlet, consolidation outlet and
/api/memory routes) and the ``localm memory`` CLI.
"""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Optional

from . import position, wordings

from .consolidate import (ConsolidationModelError, ConsolidationReplyError, extract, judge_episode,
                          run_consolidation, summarize_session)
from .corrections import PendingCorrection
from .explicit import explicit_fact, explicit_facts, explicit_request
from .gating import writes_allowed
from .longrecall import model_of
from .passages import SMALL_CHARS, Fit, Match, fit_facts, room_for
from .record import MemoryRecord
from .store import (K_CAP, MAX_TEXT_LEN, N_MAX, TRUSTED_SOURCES, DeferredEmbed,
                    EmbedderUnavailable, FactTooLong, MemoryStore, check_length, namespace_file,
                    namespace_hash)

__all__ = [
    "MemoryRecord", "MemoryStore", "PendingCorrection", "open_store",
    "fit_facts", "Fit", "Match", "room_for", "run_consolidation", "extract", "summarize_session", "judge_episode",
    "ConsolidationModelError", "ConsolidationReplyError", "explicit_fact", "explicit_facts",
    "explicit_request", "FactTooLong", "check_length", "writes_allowed", "principal_of",
    "namespace_hash", "namespace_file", "key_code", "one_pass", "entries_of_key", "MAX_TEXT_LEN", "N_MAX", "K_CAP",
    "TRUSTED_SOURCES", "DeferredEmbed", "EmbedderUnavailable", "MAX_INJECT", "SMALL_CHARS",
    "model_of", "wordings",
]

# How many memories to inject per turn (passages.py says how much of them). A module
# constant, not a config key.
MAX_INJECT = 6


def principal_of(ctx_principal: Optional[str]) -> str:
    """Map a chat-hook principal (sha256 of the bearer key, or None in owner/open
    mode) to a namespace component. Single-user localm collapses to "owner"."""
    return ctx_principal or "owner"


def open_store(principal: Optional[str], agent: str, scope_key: str = "", *,
               root=None) -> MemoryStore:
    """Open (or create-on-first-write) the store for one namespace."""
    return MemoryStore(principal_of(principal), agent, scope_key, root=root)


_PASS_LOCKS: dict[str, threading.RLock] = {}


def one_pass(path: Path) -> threading.RLock:
    """Held by whoever reads conversations for the chat memory in the file *path*, from the
    look at what is new until it is kept as read, and by whoever erases it."""
    return _PASS_LOCKS.setdefault(str(path), threading.RLock())


def key_code(key_hash: Optional[str]) -> str:
    """What a line of a session log names the chat memory of the key with this hash by: ""
    for the owner's (None), else the name of its file. It does not give the key away."""
    return "" if key_hash is None else namespace_hash(key_hash, "chat", "")


def entries_of_key(key_hash: str, *, forget: bool = False) -> int:
    """How many entries the key's own chat memory holds; with *forget* they are erased for
    good, with everything kept beside them, and what was said up to now is not learned
    again by itself. Waits for a pass that learns for it. OSError naming what could not be
    erased or kept, CollectionLockedError while another program holds the memory."""
    with one_pass(namespace_file(key_hash, "chat", "")):
        store = open_store(key_hash, "chat")
        count = len(store.all())
        if forget:
            now = time.time() * 1000
            position.read_up_to(store.path, "logs", now)
            store.clear(include_forgotten=True)
            if left := open_store(key_hash, "chat").remnants():
                raise OSError(f"{', '.join(left)} could not be erased from {store.path}")
            if position.cleared(store.path) < now:
                raise OSError("The memory is empty, but it could not be saved that what was said "
                              f"before is not to be learned again: {store.path}")
        return count
