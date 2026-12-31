# SPDX-License-Identifier: AGPL-3.0-or-later
"""Memory plugin: durable chat memory (extracted from the chat plugin).

A small structured store of durable facts about the user (localm/memory), recalled
by recency + importance + relevance and injected server-side into the system
message by the inlet hook, plus unattended background consolidation that grows the
store after a turn. Owns:

  GET/PUT/POST/PATCH/DELETE /api/memory[...]   - the memory manager surface
  POST /api/memory/consolidate                 - manual "distil now" trigger
  GET /api/memory/forgotten                    - list archived/forgotten records
  POST /api/memory/forgotten/{id}/restore       - recover one back into the store
  POST /api/memory/back                         - undo a delete: the caller sends the fact
  POST /api/memory/{id}/both                    - an earlier wording becomes a fact of its own

This is an OPT-IN plugin (off by default): install + enable it to turn memory on.
Disabling it removes the recall + consolidation hooks and 404s the routes, so chat
runs fine without it - the only effect of "memory off" is no recall and no growth.

Privacy: memory is FULLY OFF in privacy mode - no recall AND no writes. This is a
stronger contract than the rest of the app ("no new traces"): in privacy mode the
inlet injects nothing at all, so past-session facts never reach the model. Every
write (add/edit/consolidation/migration) is gated too, except deleting a fact. The two knobs
`memory_enabled` (recall) and `memory_auto_consolidate` (auto-grow) are the finer
controls beneath the plugin's own enable/disable master switch.

Chat memory is OWNER-scoped in v1: the kernel chat pipeline carries no principal
and localm is single-user, so all chat turns share the "owner" namespace (matching
the old global chat-memory.md). The memory library supports full (principal, agent,
scope_key) isolation, exercised by the coder and the library tests.
"""

from __future__ import annotations

import asyncio
import functools
import json
import re
import threading as _threading
import weakref as _weakref
import time as _time
from collections import Counter
from collections.abc import Callable, Set as AbstractSet
from contextvars import ContextVar
from pathlib import Path
from typing import Annotated, Literal, NamedTuple

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, Field

from localm import textfile
from localm.cancellation import Cancelled

#: Whether what is answered now may name files on this computer; only the owner's request.
_MAY_NAME_FILES: ContextVar[bool] = ContextVar("memory_may_name_files", default=False)


async def _note_caller(request: Request) -> None:
    import localm.inference.http_server as _hs
    _MAY_NAME_FILES.set(_hs.caller_is_operator(request))


_router = APIRouter(dependencies=[Depends(_note_caller)])

_OWNER = "owner"

# The plugin host, stashed at register(). The manual POST /api/memory/consolidate
# route and the auto-consolidate pass resolve a LIVE engine handle on every use via
# host.engine(), so a later model switch is picked up instead of pinning to whatever
# was loaded at register() time. None until wired (headless / api-mode).
_HOST = None


def _live_engine():
    """The inference engine, resolved LIVE via the stashed host on every call - see
    _HOST above. None when no plugin host is wired, or no engine is currently live."""
    return _HOST.engine() if _HOST is not None else None


# ------------------------------------------------------------------ #
#  Memory store helper                                               #
# ------------------------------------------------------------------ #

def _chat_store(principal: str | None = None):
    from localm import memory as _mem
    return _mem.open_store(principal, "chat", "", root=_memory_root())


def _chat_path(principal: str | None = None) -> Path:
    """The file of ``_chat_store`` without opening it."""
    from localm import memory as _mem
    return _mem.namespace_file(_mem.principal_of(principal), "chat", "", root=_memory_root())


def _ctx_principal(ctx) -> str | None:
    """Whose memory the caller of a chat-pipeline ctx uses (``auth.memory_of``)."""
    from localm.auth import memory_of
    return memory_of(_ctx_key(ctx))


def _ctx_key(ctx) -> str | None:
    """The memory-namespace principal for a chat-pipeline ctx, mirroring
    memory_principal() on the request-based paths: an ADMIN-scoped (owner) caller
    collapses to the shared "owner" namespace (None -> principal_of maps to
    "owner"); a non-owner scoped key keeps its own key-hash namespace.

    Every WRITE path (memory_get/put/append/patch/delete + memory_consolidate) and
    the auto-consolidate OUTLET collapse ADMIN->owner, so the recall INLET MUST
    resolve the SAME namespace here: reading the raw ctx.principal (the key hash)
    would, in protected mode, have the owner write into "owner" while recall reads
    the per-key-hash namespace and injects none of the owner's saved memories.
    Tolerates a missing/None ctx: getattr defaults keep it owner-scoped."""
    from localm import scopes as _scopes
    if _scopes.ADMIN in (getattr(ctx, "scopes", ()) or ()):
        return None
    return getattr(ctx, "principal", None)


def _request_principal(request: Request | None) -> str | None:
    """The principal-resolution half of the request/store snippet shared by
    every /api/memory* route."""
    from localm.auth import memory_of
    from localm.inference.http_server import memory_principal
    return memory_of(memory_principal(request)) if request is not None else None


def _request_store(request: Request | None):
    """The principal-resolution + store-open snippet shared verbatim by every
    mutating /api/memory* route."""
    return _chat_store(_request_principal(request))


def _require_writable() -> None:
    """The shared '_persist_enabled() guard -> 403' check every mutating
    /api/memory* route applies, with one wording for all five."""
    if not _persist_enabled():
        raise HTTPException(
            403, "Memory writes are off in privacy mode (no new traces). "
            "Set mode/chat_mode to 'log' or 'full' to enable them.")


class MemoryUpdate(BaseModel):
    text: str
    # The text the edit started from (GET /api/memory "text").
    base: str


class MemoryAppend(BaseModel):
    text: str


class MemoryConsolidate(BaseModel):
    """Body of POST /api/memory/consolidate: the conversation the client holds,
    as ``{role, content}`` rows. Optional: without it the pass reads the session
    logs on disk. *read* are the marks of the user turns that were read, from the answers
    before. With *again* only these are left out, and what LocaLM read by itself is read
    once more."""
    messages: list[dict] | None = None
    read: list[str] = Field(default_factory=list, max_length=20_000)
    again: bool = False


class MemoryBack(BaseModel):
    """A deleted fact with the fields ``DELETE /api/memory/{id}`` gave for it, and the id of
    the fact that stood after it."""
    id: str = Field(pattern=r"^[0-9a-f]{16}$")
    text: str = Field(pattern=r"\S", max_length=200_000)
    source: Literal["user", "synth", "import"] = "user"
    kind: Literal["semantic", "episodic"] = "semantic"
    importance: float = Field(0.8, ge=0, le=1)
    uses: int = Field(0, ge=0)
    created: float = Field(0, ge=0, le=4e9)
    updated: float = Field(0, ge=0, le=4e9)
    last_used: float = Field(0, ge=0, le=4e9)
    meta: dict[str, bool | float | None | Annotated[str, Field(max_length=2000)]] = Field(default_factory=dict, max_length=20)
    next: str | None = None


class MemoryBoth(BaseModel):
    """The earlier wording that is true beside what the fact says now."""
    text: str = Field(max_length=2000)


class MemoryAccept(BaseModel):
    """*base* is what the fact said when the suggestion was shown."""
    base: str | None = None


class MemoryPatch(BaseModel):
    """What to change. *base*, when given, is the text the change started from: a fact that
    has another one by now is left as it is."""
    text: str | None = None
    importance: float | None = None
    base: str | None = None


# ------------------------------------------------------------------ #
#  Shared helpers (paths resolved at request time)                    #
# ------------------------------------------------------------------ #

def _home() -> Path:
    from localm.config import home_dir
    return home_dir()


def _persist_enabled() -> bool:
    """Memory recall AND writes are off in privacy mode (the default). Unlike the
    rest of the app, memory treats privacy as FULLY off: this gates recall too, so
    no past facts are injected in privacy mode (not just "no new traces"). A
    request that carries privacy mode to a server in another mode
    (``audit.request_is_privacy``) counts as privacy mode, unless it is a chat of
    the owner that its own mode keeps (``audit.request_chat_is_kept``)."""
    from localm.audit import (SessionMode, effective_mode, request_chat_is_kept,
                              request_is_privacy)
    if request_is_privacy() and not request_chat_is_kept():
        return False
    return effective_mode("chat") != SessionMode.PRIVACY


def _recall_enabled() -> bool:
    """The `memory_enabled` knob: recall on/off while the plugin is enabled."""
    try:
        from localm.config import load_config
        return bool(load_config().get("memory_enabled", True))
    except Exception:
        return True                                # config could not be loaded -> default on


def _recall_in_privacy(surface: str) -> bool:
    """Whether the user opted into READ-ONLY memory recall in privacy mode for
    *surface* ('chat' or 'coder'). Off by default so privacy stays fully inert; the
    master switch AND the per-surface switch must both be on. Never permits a
    WRITE - only reading existing memories into the prompt."""
    try:
        from localm.config import load_config
        cfg = load_config()
        return bool(cfg.get("memory_recall_in_privacy")
                    and cfg.get(f"memory_recall_in_privacy_{surface}", True))
    except Exception:
        return False


def _memory_root() -> Path:
    return _home() / "memory"




def _embed_fn():
    """The embedding callable memory uses for semantic (vector) recall, or None
    when no embedding model is available (recall + consolidation then fall back to
    lexical BM25). Cheap after the first call - the embedder is a cached, shared
    singleton (localm.inference.embedder)."""
    try:
        from localm.inference.embedder import get_embedder
        emb = get_embedder()
        return emb.embed if emb is not None else None
    except Exception as e:
        from localm.debuglog import logger
        from localm.inference.load_lease import LoadBusyError
        if isinstance(e, LoadBusyError):
            logger.warning("memory: the embedding model is not loaded yet (%s); "
                           "this pass runs lexical-only", e)
        else:
            logger.debug("memory _embed_fn resolution failed: %s", e)
        return None


def _deferred_embed():
    """An embed callable for a write pass that resolves the shared embedder on
    its first use, so a pass that stores nothing never downloads or loads it.
    With no embedder available a write stores the record without a vector."""
    from localm.memory import DeferredEmbed

    def _resolve():
        fn = _embed_fn()
        if fn is None:
            from localm.debuglog import logger
            logger.debug("memory: no embedder resolved, this pass's records "
                         "will have no vector")
        return fn
    return DeferredEmbed(_resolve)


def _ensure_embedder(embed_fn) -> None:
    """Resolve a deferred embedder now, before the store lock is taken. A plain
    callable or None is left alone."""
    from localm.memory import DeferredEmbed
    if isinstance(embed_fn, DeferredEmbed):
        embed_fn.ensure()


def _foreign(text: str) -> bool:
    """Whether *text* is told as German, French or Spanish: by several of their small words, or
    by one and no English one."""
    from localm.textlang import SMALL_WORDS, foreign_language, has_foreign_word, telling_words
    if foreign_language(telling_words(text)):
        return True
    return has_foreign_word(text) and not SMALL_WORDS["en"] & set(re.findall(r"\w+", text.lower()))


def _embedder_download_status(request: Request | None, texts: list[str] | None = None) -> dict:
    """Whether semantic (vector) recall is degraded to lexical-only for lack of
    an installed embedding model, and whether THIS caller could fetch it with
    one click via the SAME one-time action the Knowledge page offers (POST
    /api/rag/embedding/download - reused here, not duplicated). Mirrors
    rag.plug.rag_embedding_status's can_download gate (a known internal key,
    not yet on disk, the network policy accepts the download, caller holds
    config:write) so the two surfaces never disagree about
    whether the button would work - the policy is read without resolving the host
    and only for a caller the answer is shown to - PLUS two checks that gate is not itself
    exposed to: the download route lives on the rag PLUGIN's router, which
    is (a) absent entirely (404) whenever rag is not installed/enabled, and
    (b) gated on the "rag" SCOPE at the router-mount level, checked before
    the route's own config:write check ever runs - a caller scoped to
    "memory"+"config:write" but not "rag" would 403 there regardless of
    holding config:write. Withholds the model name (returns embedder_model:
    None) whenever can_download is False, so a caller who could not act on
    it is not told what it is either. ``embedder_missing`` names the missing
    model for whoever gets the button and for the owner even when the button
    cannot be offered (the owner can run ``localm setup-embeddings``); None
    otherwise. ``knowledge`` says what the owner can do about a missing button:
    "install" or "enable" the Knowledge plugin, "" when it is there. Nothing is offered with
    ``memory_search_offer`` off, nor when every one of *texts*, the memories, is in a language
    the model does not understand."""
    try:
        from localm import scopes
        from localm.config import load_config
        from localm.inference.embedder import (
            DEFAULT_EMBEDDING_MODEL, EMBEDDING_FILE_BYTES, KNOWN_EMBEDDING_MODELS,
            configured_model_path, embedding_download_refusal, is_english_only, partial_download_bytes)
        import localm.inference.http_server as _hs
        rag_mounted = False
        if request is not None:
            from starlette.routing import NoMatchFound
            try:
                request.app.router.url_path_for("rag_embedding_download")
                rag_mounted = True
            except NoMatchFound:
                rag_mounted = False
        button = (request is not None and rag_mounted and _hs.caller_grants(request, "rag")
                  and _hs.caller_grants(request, scopes.CONFIG_WRITE))
        if button or (request is not None and _hs.caller_is_operator(request)):
            model = str(load_config().get("embedding_model") or DEFAULT_EMBEDDING_MODEL)
            if (load_config().get("memory_search_offer", True)
                    and model in KNOWN_EMBEDDING_MODELS and not configured_model_path()
                    and not (texts and is_english_only(model) and all(map(_foreign, texts)))
                    and embedding_download_refusal() is None):
                manager = None if rag_mounted or request is None else getattr(request.app.state, "plugin_manager", None)
                knowledge = "" if manager is None else "enable" if manager.is_installed("rag") else "install"
                return {"can_download_embedder": button,
                        "embedder_partial": partial_download_bytes(model) if button else 0,
                        "embedder_bytes": EMBEDDING_FILE_BYTES.get(model, 0) if button else 0,
                        "embedder_model": model if button else None,
                        "embedder_missing": model, "knowledge": knowledge}
    except Exception as e:
        from localm.debuglog import logger
        logger.debug("memory embedder-download hint skipped: %s", e)
    return {"can_download_embedder": False, "embedder_partial": 0, "embedder_bytes": 0,
            "embedder_model": None, "embedder_missing": None, "knowledge": ""}


async def _off_loop(fn, *, embedder_bound: bool = True):
    """Run a blocking store operation OFF the server event loop, mapping a
    contended namespace to 409.

    Memory writes take a cross-process lock, so another process (a `localm memory
    ...` command, another instance) can legitimately hold the namespace. That is a
    recoverable conflict - the store refused and changed NOTHING - so it surfaces
    as 409 with the holder named, the same way the rag routes surface it.

    A memory write resolves the shared embedder (via _embed_fn -> get_embedder),
    which can trigger a VRAM swap (vram.evict_chat_for_embedder). That swap must
    NOT run on the event-loop thread: it blocks on a coroutine the loop itself has
    to execute. Offloading to the default executor keeps the loop free and lets the
    eviction complete while the store write / embedder load runs.

    When *embedder_bound* (default True), the call holds
    http_server._get_embedder_sem() for its whole duration, the same bound the
    dedicated /v1/embeddings route uses: with N concurrent callers otherwise, N
    default-pool workers can end up parked inside evict_chat_for_embedder at
    once, leaving none free to run unload_all_models()'s own executor-bound
    steps, so the unload never completes and every caller sits the full
    timeout. Pass embedder_bound=False only for a call that never resolves the
    embedder (e.g. memory_delete), so it never queues behind an unrelated
    embedder load. See test_dedicated_embed_path_holds_one_pool_worker_at_a_time.

    *fn* runs inside the caller's ``audit.request_privacy`` scope, if any.
    """
    from localm.audit import carry_request_privacy
    from localm.rag.collection_lock import CollectionLockedError, without_lock_file
    loop = asyncio.get_running_loop()
    fn = carry_request_privacy(fn)
    try:
        if embedder_bound:
            from localm.inference import http_server as _hs
            async with _hs._get_embedder_sem():
                return await loop.run_in_executor(None, fn)
        return await loop.run_in_executor(None, fn)
    except CollectionLockedError as e:
        raise HTTPException(409, str(e) if _MAY_NAME_FILES.get() else without_lock_file(str(e))) from e


def _legacy_memory_file() -> Path:
    return _home() / "chat-memory.md"


def _read_memory() -> str:
    """The legacy flat chat-memory.md text (migration source).

    Returns "" ONLY when the file is genuinely ABSENT. Raises OSError when it
    EXISTS but cannot be read (locked / IO error): the caller MUST distinguish
    the two, or ``_migrate_legacy`` would write its permanent
    ``.legacy-imported`` marker having imported nothing."""
    p = _legacy_memory_file()
    if not p.is_file():
        return ""
    try:
        data = p.read_bytes()
        # A line another program appended in UTF-16 leaves NUL bytes in a text file.
        loaded = textfile.load(data) or textfile.load(data.replace(b"\0", b""))
        if loaded is None:
            raise OSError(f"{p} is not a text file")
        return textfile.line_feeds(loaded.text)
    except OSError as e:
        from localm.debuglog import logger
        logger.warning(
            "legacy chat-memory.md exists but could not be read (%s); NOT treating "
            "it as empty - migration retries next start, recall falls back", e)
        raise


def _fact_key(text: str) -> str:
    """*text* compared as a fact: case and runs of whitespace ignored."""
    return " ".join(text.casefold().split())


def _strip_bullet(line: str) -> str:
    """Strip any leading list markers (a model may emit '- ', '* ', or even a
    nested '- - ') and surrounding whitespace, leaving the bare fact. A dash or star
    with no space after it belongs to the fact ("-5 C", "**never** nuts"); a line of
    nothing else ("---") holds no fact."""
    if not line.strip("-* \t\r\n"):
        return ""
    return re.sub(r"^\s*(?:[-*]\s+)*", "", line).strip()


def _line_feeds(text: str) -> str:
    """*text* with every line break as a line feed, as a browser's text box has it."""
    return text.replace("\r\n", "\n").replace("\r", "\n")


def _parse_list(text: str) -> list:
    """The facts of a list as ``_rendered_text`` writes it: one mark is taken off each,
    and a line that begins with two spaces belongs to the fact above it."""
    facts: list = []
    for line in _line_feeds(text).split("\n"):
        if facts and line.startswith("  "):
            facts[-1] += "\n" + line[2:]
        elif line.strip():
            facts.append(re.sub(r"^\s?[-*] ", "", line, count=1))
    return [f for f in facts if _strip_bullet(f)]


def _owns_legacy_file(store) -> bool:
    """True when *store* is the owner's chat namespace, the only namespace the
    legacy chat-memory.md (written before memory had namespaces) belongs to."""
    return (store.principal == _OWNER and store.agent == "chat"
            and not store.scope_key)


def _legacy_text(store) -> str:
    """The legacy chat-memory.md text when *store* owns it (see
    ``_owns_legacy_file``), else "". Raises OSError as ``_read_memory`` does."""
    return _read_memory() if _owns_legacy_file(store) else ""


def _legacy_bullets(store) -> list:
    """Bare fact lines parsed out of the legacy chat-memory.md (bullets stripped),
    or [] when *store* does not own that file."""
    return [_strip_bullet(ln) for ln in _legacy_text(store).splitlines()
            if _strip_bullet(ln)]


def _legacy_marker(store) -> Path:
    """The file whose presence records that the legacy chat-memory.md was imported
    into *store*."""
    return store.path.with_suffix(".legacy-imported")


def _migrate_legacy(store, before_embed=None, *, embed: bool = True) -> bool:
    """Import the legacy flat chat-memory.md into the structured store ONCE.
    Returns True when records were imported. *before_embed*, when given, is called
    once just before the embedder is resolved; it must not block. With *embed* False
    the records are stored without a vector, for a caller that must not wait for the
    embedder (it calls ``_fill_vectors_later``).

    Gated on the chat session mode (privacy skips - a migration materialises new
    durable records, which is a write) and on a per-namespace marker file so it
    never re-imports. Best-effort: a failure is logged, never fatal, and never
    reported as a success it did not perform. A switch to privacy mode while the
    bullets are embedded imports nothing.

    This batches several ``add(..., save=False)`` calls into ONE save, so it must
    hold the namespace lock across the WHOLE batch (a reload + loop + one final
    save). The per-call add()/delete() lock is not enough: it serialises each
    individual append, not the read-then-decide-then-write-once shape of a
    batch.

    The embedder is resolved, and the bullets embedded, before the lock is taken and
    only when a bullet actually needs embedding: an absent, empty or already-imported
    legacy file loads no model.

    A bullet is imported whole, whatever its length.

    Only the owner's chat namespace imports the file (``_owns_legacy_file``);
    for any other namespace this does nothing and writes nothing."""
    if not _owns_legacy_file(store):
        return False
    marker = _legacy_marker(store)
    if marker.exists() or not _persist_enabled():
        return False
    try:
        from localm.memory import MemoryRecord
        bullets = _legacy_bullets(store)
        known = {r.text.casefold() for r in store.all()}
        missing = [b for b in bullets if b.casefold() not in known]
        ef = None
        if missing and embed:
            if before_embed is not None:
                before_embed()
            ef = store.embed_ahead(_embed_fn(), missing)
        added = False
        with store.lock():
            if not _persist_enabled():
                return False
            store._load()
            existing = {r.text.casefold() for r in store.all()}
            for bullet in bullets:
                if bullet.casefold() in existing:
                    continue
                store.add(MemoryRecord(text=bullet, kind="semantic",
                                       source="import", importance=0.7),
                          embed_fn=ef, save=False, any_length=True)
                existing.add(bullet.casefold())
                added = True
            if added:
                store._save()                    # one batch write
    except Exception as e:                        # never break chat on migration
        from localm.debuglog import logger
        logger.debug("chat memory legacy migration failed: %s", e)
        return False                              # do NOT mark done - retry next start
    # The import ran (or there was nothing new). Mark it done so it is not re-scanned
    # every start. A marker-write failure is logged rather than reported as 'skipped';
    # the casefold dedup above makes a re-run next start harmless.
    try:
        marker.parent.mkdir(parents=True, exist_ok=True)
        marker.write_text("1", encoding="utf-8")
    except OSError as e:
        from localm.debuglog import logger
        logger.debug(
            "chat memory legacy migration %s but its completion marker could not "
            "be written (%s); it will re-run harmlessly (dedup) until it persists",
            "imported records" if added else "found nothing new", e)
    return added


def _item(rec) -> dict:
    from localm.memory.wordings import told
    return {"id": rec.id, "text": rec.text, "earlier": told(rec), "importance": rec.importance,
            "source": rec.source, "kind": rec.kind, "uses": rec.uses,
            "created": rec.created, "updated": rec.updated}


def _correction_item(c, target) -> dict:
    """A pending supersede proposal rendered for the memory modal: what it wants to
    change and how stale the targeted fact is (its last-confirmed timestamp), so the
    user can accept or reject it."""
    return {"id": c.id, "action": c.action, "proposed_text": c.proposed_text,
            "target_id": c.target_id, "target_text": c.target_text,
            "confidence": c.confidence, "created": c.created,
            "target_updated": getattr(target, "updated", None)}


def _corrections_payload(store) -> list:
    """Pending corrections for GET /api/memory, each paired with its (still-present)
    target record so the modal can show the was/now and the fact's staleness."""
    corrs = store.corrections()                 # already filtered to live targets
    by_id = {r.id: r for r in store.all()}
    return [_correction_item(c, by_id.get(c.target_id)) for c in corrs]


def _forgotten_item(entry: dict) -> dict:
    """A forgotten/archived record rendered for the recovery surface."""
    return {"id": entry.get("id"), "text": entry.get("text", ""),
            "importance": entry.get("importance"), "source": entry.get("source"),
            "kind": entry.get("kind"), "forgotten_at": entry.get("forgotten_at")}


def _rendered_text(store) -> str:
    """The store's facts as a markdown bullet list (what the memory modal textarea
    shows), further lines of a fact indented by two spaces. Falls back to the legacy flat file only for the namespace that owns
    it (``_owns_legacy_file``), while the structured store is empty and that file
    has not been imported into it yet."""
    recs = store.all()
    if recs:
        return "\n".join("- " + _line_feeds(r.text).replace("\n", "\n  ") for r in recs)
    if _legacy_marker(store).exists():
        return ""
    try:
        return _legacy_text(store).strip()
    except OSError:
        # Unreadable legacy file (already WARN-logged in _read_memory): show an
        # empty textarea rather than 500 the memory modal. The migration path still
        # refuses to mark done.
        return ""


# ------------------------------------------------------------------ #
#  Memory manager routes (/api/memory*)                               #
# ------------------------------------------------------------------ #

@_router.get("/api/memory")
async def memory_get(request: Request = None):
    from localm.inference.http_server import memory_principal, path_formatter as _path_formatter
    from localm.memory import MAX_TEXT_LEN
    writable = _persist_enabled()

    # Off the loop (opening a store waits for the namespace lock) and never queued
    # behind the embedder: nothing here embeds, so a legacy import's vectors are
    # filled in the background.
    def _read():
        store = _request_store(request)
        if writable:
            store.settle_replaced()
        if writable and _migrate_legacy(store, embed=False):
            _fill_vectors_later(store)
        # Corrections are only surfaced when writes are allowed: accept/reject need a
        # write, and store.corrections() prunes stale entries as a side effect, which
        # must never run in privacy mode. Privacy mode returns an empty list without
        # touching the sidecar.
        return {"text": _rendered_text(store), "writable": writable,
                "recall": _recall_enabled() and (writable or _recall_in_privacy("chat")),
                "learning": learning_from(memory_principal(request) if request is not None else None),
                "items": [_item(r) for r in store.all()], "limit": MAX_TEXT_LEN,
                "corrections": _corrections_payload(store) if writable else [],
                "path": _path_formatter(request)(store.path),
                **_embedder_download_status(request, [r.text for r in store.all()])}

    return await _off_loop(_read, embedder_bound=False)


def _is_shortened(text: str, before: str) -> bool:
    """Whether *text* is *before* with something left out or changed: not longer, and at
    least three of four of its words stand in *before* in the same order. A script
    without spaces between words is compared by characters."""
    if len(text) > len(before):
        return False
    from difflib import SequenceMatcher
    parts = str.split if len(text.split()) * 20 > len(text) else list
    words = parts(text)
    same = SequenceMatcher(None, words, parts(before), autojunk=False).get_matching_blocks()
    return sum(block.size for block in same) * 4 >= len(words) * 3


@_router.put("/api/memory")
async def memory_put(req: MemoryUpdate, request: Request = None):
    """Bulk-edit from the memory dialog: *text* is the edited list and *base* the
    list the edit started from, both as ``_rendered_text`` writes them. A fact that is
    in both, word for word, is not touched, and a list saved without a change writes
    nothing. A fact in *base* that is no longer in *text* is deleted. A fact only in
    *text* that matches a record with case and spacing ignored, as ``add_user_fact``
    matches them, gives that record its text (which then counts as a user record); one
    that repeats a kept fact is dropped; any other becomes a new user record. A record
    that is in neither (added after *base* was read, by another tab, the background
    pass, the CLI or an MCP client) is kept, so a dialog opened earlier never deletes
    it. A new or changed fact over MAX_TEXT_LEN refuses the whole list and changes
    nothing, unless it is a longer one from *base* made shorter (``_is_shortened``).

    The existing/records diff below is a snapshot-then-decide-then-write sequence,
    so this route holds the namespace lock across the whole thing: a concurrent
    POST /api/memory/append (e.g. a second browser tab) landing between the
    snapshot and store.replace() would otherwise be discarded by replace()'s
    whole-namespace overwrite."""
    _require_writable()
    from difflib import SequenceMatcher
    from localm.memory import MAX_TEXT_LEN, N_MAX, MemoryRecord, check_length, wordings
    facts, base = _parse_list(req.text), _parse_list(req.base)
    # Over the cap, a list is accepted only when it is no longer than the one that was
    # opened; _do_put checks the same against the store.
    if len(facts) > max(N_MAX, len(base)):
        raise HTTPException(
            413, f"Too many memory records ({len(facts)}); the store keeps at "
            f"most {N_MAX}. Trim the list before saving.")

    # The whole snapshot-decide-write block runs off the loop, in one executor call:
    # migrate + lock + diff + replace keeps the atomicity the lock provides (a
    # concurrent append cannot land mid-diff). New and changed lines are saved
    # without a vector, which the background fill adds, so the answer does not wait
    # for the embedder and nothing embeds under the lock.
    def _do_put():
        store = _request_store(request)
        _migrate_legacy(store, embed=False)
        with store.lock():
            store._load()
            current = store.all()
            free = list(current)
            opened = Counter(base)
            slots: list = []                   # a record, or the text of a changed line
            for f in facts:
                same = next((r for r in free if _line_feeds(r.text) == f), None)
                if same is not None:
                    free.remove(same)
                    slots.append(same)
                elif not opened[f]:
                    slots.append(f.strip())
                opened[f] -= opened[f] > 0
            gone = {_fact_key(f) for f, left in opened.items() if left}
            seen = {_fact_key(s.text) for s in slots if not isinstance(s, str)}
            # One line gone and one like it new: the fact was edited and keeps its earlier wordings.
            typed = [s for s in slots if isinstance(s, str)]
            left_out = [r for r in free if _fact_key(r.text) in gone]
            edited = left_out[0] if (len(typed) == len(left_out) == 1 and wordings.earlier(left_out[0])
                                     and SequenceMatcher(None, typed[0], left_out[0].text).ratio() > 0.6) else None
            records: list = []
            retexted: list = []
            for s in slots:
                if not isinstance(s, str):
                    records.append(s)
                    continue
                key = _fact_key(s)
                if key in seen:
                    continue                  # collapse duplicate lines
                seen.add(key)
                keep = next((r for r in free if _fact_key(r.text) == key), edited)
                if keep is None and len(s) > MAX_TEXT_LEN:
                    keep = next((r for r in free if _fact_key(r.text) in gone
                                 and _is_shortened(s, r.text)), None)
                check_length(s, keep.text if keep else "")
                if keep is None:
                    records.append(MemoryRecord(
                        text=s, kind="semantic", source="user", importance=0.8))
                    continue
                free.remove(keep)
                if keep.text != s:
                    keep.text = s
                    wordings.tidy(keep)
                    keep.source = "user"
                    keep.importance = max(keep.importance, 0.8)
                    retexted.append(keep.id)
                records.append(keep)
            newer = [r for r in free if _fact_key(r.text) not in gone]
            records.extend(newer)
            if len(records) > max(N_MAX, len(current)):
                raise HTTPException(
                    413, f"Too many memory records ({len(records)}, with "
                    f"{len(newer)} added since this list was opened); the store "
                    f"keeps at most {N_MAX}. Trim the list before saving.")
            if facts != base:
                store.drop_suggestions({r.id for r in current} - {r.id for r in records})
                store.replace(records, invalidate_ids=retexted)
        if store.lacks_vector():
            _fill_vectors_later(store)
        return records, len(newer), store.suggestions_lost

    records, kept_newer, lost = await _off_loop(_do_put, embedder_bound=False)
    return {"status": "saved", "count": len(records), "kept_newer": kept_newer,
            **({"suggestions_lost": True} if lost else {})}


_fill_lock = _threading.Lock()
_fill_pending = False
_fill_stores: dict = {}


# Records one store gets per turn of the fill, so the newest fact is written first
# and several stores take turns.
_FILL_STEP = 8

# Long facts (id and text) by store and model whose embedding failed: they are not tried
# again by this process.
_fill_failed: dict[tuple, set] = {}


def _fill_allowed() -> bool:
    """Whether a background vector write may go on: the plugin is still loaded and
    the mode still keeps memory."""
    return not _stop.is_set() and _persist_enabled()


def _embedder_waited_for() -> bool:
    """Whether another call uses or waits for the embedding model right now."""
    from localm.inference.embedder import active_requests
    return active_requests() > 0


def _fill_vectors_later(store) -> None:
    """Embed the records of *store* that have no vector yet on a background thread,
    newest first (one thread at a time; stores that asked, of any principal, take
    turns until none of them gains a vector), so a write need not wait for the
    embedder. It stops at an unload and at a switch to privacy mode, and one store's
    failure does not end the others' fill. A thread that cannot be started is
    logged; the hourly sweep then fills the records."""
    global _fill_pending
    with _fill_lock:
        if _stop.is_set():
            return
        _fill_stores[str(store.path)] = store.path
        if _fill_pending:
            return
        _fill_pending = True
    from localm.config import home_bound
    try:
        _threading.Thread(target=home_bound(_fill_run, name="memory vector fill"),
                          name="memory vector fill", daemon=True).start()
    except RuntimeError as e:
        from localm.debuglog import logger
        logger.warning("memory: could not start the vector fill: %s", e)
        with _fill_lock:
            _fill_stores.clear()
            _fill_pending = False


def _fill_run() -> None:
    global _fill_pending
    from localm.debuglog import logger
    failed: dict = {}
    while True:
        try:
            allowed = _fill_allowed()
        except Exception as e:
            logger.warning("memory: the vector fill stopped: %s", e)
            allowed = False
        with _fill_lock:
            if not _fill_stores or not allowed:
                _fill_stores.clear()
                _fill_pending = False
                return
            key, path = next(iter(_fill_stores.items()))
            del _fill_stores[key]
        try:
            if _fill_one(path, failed.setdefault(key, set())):
                with _fill_lock:
                    _fill_stores.setdefault(key, path)
        except Exception as e:
            logger.warning("memory: could not embed the new facts of %s: %s",
                           path.name, e)


def _fill_one(path, failed: set) -> bool:
    """Give up to _FILL_STEP records of the store at *path* their vector, leaving out
    the ones in *failed*, whose embedding failed earlier in this run. True when it
    went well and records without one are left."""
    from localm.memory import MemoryStore
    embed_fn = _embed_fn()
    if embed_fn is None:
        from localm.debuglog import logger
        logger.debug("memory: no embedder resolved, the new facts stay without a "
                     "vector for now")
        return False
    from localm.memory import model_of
    from localm.memory.longtext import SHORT_TEXT_LEN
    known = _fill_failed.setdefault((str(path), model_of(embed_fn)), set())
    failed |= known
    store = MemoryStore.open_file(path)
    filled = store.backfill_vectors(embed_fn, limit=_FILL_STEP, allowed=_fill_allowed,
                                    failed=failed, waiting=_embedder_waited_for)
    known |= {(mem_id, text) for mem_id, text in failed if len(text) > SHORT_TEXT_LEN}
    return bool(filled) and store.lacks_vector()


@_router.post("/api/memory/append")
async def memory_append(req: MemoryAppend, request: Request = None):
    _require_writable()
    fact = _strip_bullet(req.text)
    if not fact:
        raise HTTPException(400, "Nothing to remember")

    from localm.memory.store import N_MAX

    # Off the loop, and never queued behind the embedder: the fact is stored without
    # a vector and answered at once, and the background fill adds the vector.
    def _do_append():
        store = _request_store(request)
        imported = _migrate_legacy(store, embed=False)
        status, rec = add_user_fact(store, fact, None)
        if imported or status == "saved":
            _fill_vectors_later(store)
        return status, rec

    status, rec = await _off_loop(_do_append, embedder_bound=False)
    if status == "full":
        raise HTTPException(
            413, f"Memory is at its {N_MAX}-record cap; delete a fact before "
                 "adding another.")
    if status == "exists":
        return {"status": "exists", "id": rec.id}
    return {"status": "appended", "id": rec.id}


@_router.patch("/api/memory/{mem_id}")
async def memory_patch(mem_id: str, req: MemoryPatch, request: Request = None):
    _require_writable()

    fields = {}
    if req.text is not None:
        fields["text"] = req.text
    if req.importance is not None:
        fields["importance"] = req.importance
    if isinstance(fields.get("text"), str) and not _strip_bullet(fields["text"]):
        raise HTTPException(400, "Nothing to remember")

    # A changed text loses its vector and the background fill adds the new one. It counts
    # as the words of the person who changed it.
    def _do_patch():
        store = _request_store(request)
        with store.lock():
            store._load()
            before = store.get(mem_id)
            if not fields or before is None:
                return before, True
            if req.base is not None and before.text != req.base:
                return before, False
            if isinstance(fields.get("text"), str) and fields["text"].strip() != before.text:
                fields.update(source="user", importance=fields.get("importance", max(before.importance, 0.8)))
            rec = store.update(mem_id, **fields)
        if rec is not None and store.lacks_vector([rec]):
            _fill_vectors_later(store)
        return rec, True

    rec, done = await _off_loop(_do_patch, embedder_bound=False)
    if not done:
        from starlette.responses import JSONResponse
        return JSONResponse({"detail": "This memory was changed meanwhile. Nothing was changed now.",
                             "changed": _item(rec)}, status_code=409)
    if rec is None:
        raise HTTPException(404, "No such memory")
    return {"status": "saved", "item": _item(rec)}


@_router.post("/api/memory/back")
async def memory_back(req: MemoryBack, request: Request):
    """Put a fact back that was just deleted, as it was and in its place."""
    _require_writable()
    from localm.memory import MemoryRecord, wordings
    from localm.memory.store import N_MAX

    def _do_back():
        store = _request_store(request)
        with store.lock():
            store._load()
            records, key = store.all(), _fact_key(req.text)
            back = MemoryRecord(**req.model_dump(exclude={"next"}))
            same = next((r for r in records if r.id == req.id or _fact_key(r.text) == key), None)
            # Learned again meanwhile: it gets the earlier wordings, when it has room for them.
            if same is not None and (not wordings.earlier(back) or wordings.adopt(same, back)):
                store._save()
                return "exists", same
            if len(records) >= N_MAX:
                return "full", None
            if any(r.id == back.id for r in records):
                back.id = MemoryRecord(text="").id
            place = next((i for i, r in enumerate(records) if r.id == req.next), None)
            if place is None and req.next:
                place = next((i for i, r in enumerate(records) if r.created > back.created), None)
            place = len(records) if place is None else place
            store.add(back, any_length=True)
            store.replace([*records[:place], back, *records[place:]])
        _fill_vectors_later(store)
        return "back", back

    status, rec = await _off_loop(_do_back, embedder_bound=False)
    if status == "full":
        raise HTTPException(413, f"Memory is at its {N_MAX}-record cap; delete a fact before adding another.")
    return {"status": status, "item": _item(rec)}


@_router.post("/api/memory/{mem_id}/both")
async def memory_both(mem_id: str, req: MemoryBoth, request: Request):
    """Make the earlier wording ``text`` of a fact a fact of its own, because both are true.
    Learning does not put the two together again."""
    _require_writable()
    from localm.memory.store import N_MAX

    def _do_split():
        store = _request_store(request)
        status, new = store.split(mem_id, req.text)
        if new is not None:
            _fill_vectors_later(store)
        return status, new

    status, new = await _off_loop(_do_split, embedder_bound=False)
    if status == "full":
        raise HTTPException(413, f"Memory is at its {N_MAX}-record cap; delete a fact before adding another.")
    if new is None:
        raise HTTPException(404, "No such memory or earlier wording")
    return {"status": status, "item": _item(new)}


@_router.delete("/api/memory/{mem_id}")
async def memory_delete(mem_id: str, request: Request = None):
    """Delete one fact. Works in privacy mode, too: nothing new is kept by it. The answer
    holds the whole fact and the id of the one after it, for ``/api/memory/back``."""
    # Off the loop like every other mutating route here: the write waits on a
    # cross-process lock, which must not be awaited on the event-loop thread.
    # store.delete never resolves the embedder, so it is not embedder_bound -
    # it must not queue behind an unrelated embedder load.
    def _do_delete():
        store = _request_store(request)
        with store.lock():
            store._load()
            ids = [r.id for r in store.all()] + [None]
            after = ids[ids.index(mem_id) + 1] if mem_id in ids else None
            gone = store.get(mem_id)
            item = gone.to_dict() if gone else None
            return item if store.delete(mem_id) else None, after, store.suggestions_lost

    item, after, lost = await _off_loop(_do_delete, embedder_bound=False)
    return {"status": "deleted" if item else "absent", "id": mem_id,
            **({"item": item, "next": after} if item else {}),
            **({"suggestions_lost": True} if lost else {})}


@_router.post("/api/memory/corrections/{cid}/accept")
async def memory_correction_accept(cid: str, request: Request = None, req: MemoryAccept | None = None):
    """Apply a proposed supersession of a trusted fact: replace its text (or delete
    it), archiving the old value to the recoverable .forgotten sidecar. Only this
    route applies one - a synth candidate never auto-overwrites a user fact. A fact that
    no longer says what was shown (``base``) stays as it is (409)."""
    return await _off_loop(lambda: _apply_correction(cid, True, request, req.base if req else None),
                           embedder_bound=False)


@_router.post("/api/memory/corrections/{cid}/reject")
async def memory_correction_reject(cid: str, request: Request = None):
    """Dismiss a proposed supersession: keep the fact as-is, reset its
    last-confirmed staleness, and remember the dismissal so consolidation does not
    re-propose the same change on the next pass."""
    return await _off_loop(lambda: _apply_correction(cid, False, request),
                           embedder_bound=False)


@_router.get("/api/memory/forgotten")
async def memory_forgotten(request: Request = None):
    """List archived (forgotten) records for the caller's own namespace, read back
    from the recoverable archive ``_archive_forgotten()`` writes. Read-only (no
    side effect), so available in privacy mode too, matching how memory_get returns
    existing records regardless of mode."""
    entries = await _off_loop(lambda: _request_store(request).forgotten(),
                              embedder_bound=False)
    return {"items": [_forgotten_item(e) for e in entries]}


@_router.post("/api/memory/forgotten/{mem_id}/restore")
async def memory_forgotten_restore(mem_id: str, request: Request = None):
    """Recover one archived record back into the live store."""
    _require_writable()

    def _do_restore():
        store = _request_store(request)
        rec = store.restore_forgotten(mem_id)
        if rec is not None:
            _fill_vectors_later(store)
        return rec

    rec = await _off_loop(_do_restore, embedder_bound=False)
    if rec is None:
        raise HTTPException(
            404, "No such forgotten record (or it is already restored)")
    return {"status": "restored", "item": _item(rec)}


def _apply_correction(cid: str, accept: bool, request, base: str | None = None):
    _require_writable()
    store = _request_store(request)
    out = store.resolve_correction(cid, accept, base=base)
    if out is None:
        raise HTTPException(404, "No such correction")
    if out.get("status") == "changed":
        raise HTTPException(409, "This memory was changed meanwhile. Nothing was changed now.")
    if out.get("status") in ("updated", "added"):
        _fill_vectors_later(store)
    if out.get("status") == "archive_failed":
        # The old value could not be archived; resolve_correction left the record and
        # the correction intact. Surfaced as an error, never as an applied correction.
        raise HTTPException(
            500, "Could not archive the old value, so the correction was not "
            "applied (your saved fact is unchanged). Please try again.")
    return out


@_router.post("/api/memory/consolidate")
async def memory_consolidate(req: MemoryConsolidate | None = None,
                             request: Request = None):
    """Manually distil durable facts into the store (the opt-in consolidation
    trigger). Reads what is new in the conversation in *req* when it holds one, else
    in the session logs on disk, the oldest first and at most about 8,000 characters:
    ``more`` in the answer says that some is left, and ``read`` holds the marks of the user
    turns that were read now. When nothing is new, the status is ``ask`` and the caller
    repeats the request with ``again`` to have the old read once more. Gated on privacy;
    needs a loaded model, which is reloaded first when it is selected but its worker died.
    A reply the model gave that holds no fact list answers 500, never "no new facts"."""
    _require_writable()
    principal = _request_principal(request)
    req = req or MemoryConsolidate()
    from localm.inference.protocol import user_turns
    said = user_turns(req.messages)
    if req.messages and not said:
        return {"status": "skipped", "reason": "nothing_new", "added": 0}
    nothing_new = {"status": "ask", "reason": "already_read", "added": 0}
    from localm.inference.http_server import memory_principal
    from localm.memory import key_code
    owner = request is None or memory_principal(request) is None

    def _look() -> list:
        with _one_pass(principal):
            return _unread(_chat_store(principal), said, set(req.read), req.again, owner,
                           key_code(principal))

    if said and not await _off_loop(_look, embedder_bound=False):
        return nothing_new
    await _reload_if_unloaded()

    # Off the loop: synthesize_memory drives a full blocking LLM generation per
    # candidate (complete(), below) plus _embed_fn() resolution, which can itself
    # trigger a VRAM swap lasting minutes.
    #
    # eng is resolved HERE, inside the offloaded call, so complete() closes over a
    # live engine, and the whole request uses that one resolution throughout.
    def _do_consolidate():
        eng = _live_engine()
        if eng is None or not getattr(eng, "loaded", False):
            return None

        def complete(prompt: str) -> str:
            # strip_think: memory must never ingest the reasoning channel.
            from localm.textnorm import strip_think
            from localm.debuglog import log_content
            log_content("memory consolidate prompt:\n%s", prompt)
            from localm.inference.background_generation import (
                REASONING_MAX_TOKENS, background_complete)
            out = strip_think(background_complete(
                eng, prompt, max_tokens=REASONING_MAX_TOKENS, thinking=None)).strip()
            log_content("memory consolidate response:\n%s", out)
            return out

        # driving_engine pins the engine busy and touches its activity clock for the
        # WHOLE synthesis pass, not per-completion, so idle-unload cannot evict the
        # model in a gap between candidates.
        from localm.inference.http_server import driving_engine
        from localm.memory import position
        left = _look()
        if said and not left:
            return nothing_new
        conversation, n = _portion([turn for _mark, turn in left])
        taken = left[:n]
        requested = _add_requested_facts(principal, [
            {"role": "user", "content": p} for _mark, turn in taken for p in turn.parts], again=req.again)
        with driving_engine(eng):
            res = synthesize_memory(complete, principal=principal,
                                    conversation=conversation, again=req.again,
                                    owner_chats=owner)
        if res.get("reason") == "nothing_new":
            return {**res, "status": "ask", "reason": "already_read"}
        path, read = _chat_path(principal), [mark for mark, _turn in taken]
        if read and res.get("status") == "ok":
            _was_learned(principal, read)
            position.move(path, "button", 0.0)
            res.update(read=read, more=len(taken) < len(left))
        elif read and res.get("status") == "error" and position.failed(path, "button"):
            from localm.debuglog import logger
            logger.warning("memory synthesis: %d characters of a conversation are left out, the model gave "
                           "no readable answer to them in %d tries", len(conversation), position.MAX_TRIES)
            _was_learned(principal, read)
            position.move(path, "button", 0.0)
        if requested:
            res["added"] = res.get("added", 0) + len(requested)
            res["facts"] = requested + (res.get("facts") or [])
        if res.get("status") == "error":
            raise HTTPException(500, _model_failed_detail(res))
        return res

    def _one_consolidate():
        with _one_pass(principal):
            return _do_consolidate()

    res = await _off_loop(_one_consolidate)
    if res is None:
        from starlette.responses import JSONResponse
        return JSONResponse({"detail": "Load a model first, then LocaLM can learn from your conversations.",
                             "no_model": True}, status_code=503)
    return res


async def _reload_if_unloaded() -> None:
    """Reload the selected model when it is still selected but no longer loaded
    (its worker died), through ``http_server.get_engine``, the path a chat
    request takes, so the load is admission-checked like one.

    No-op when no model is selected (nothing was loaded, or it was unloaded on
    request: the caller then answers "Load a model first") or when it is loaded.
    Raises the HTTPException ``get_engine`` raises when the reload fails."""
    eng = _live_engine()
    if eng is None or getattr(eng, "loaded", False):
        return
    name = getattr(eng, "display_name", None)
    if not name:
        return
    from localm.inference.http_server import get_engine
    await get_engine(name)


def _model_failed_detail(res: dict) -> str:
    """The user-facing message for a synthesize_memory result whose model call
    failed or whose reply could not be read, naming the new facts saved before the
    failure, followed by its ``warning``."""
    added = res.get("added", 0)
    saved = f" {added} new fact(s) were saved before it failed." if added else ""
    if res.get("warning"):
        saved += f" {res['warning']}"
    if res.get("reason") == "unreadable_reply":
        return (f"The model answered, but its reply could not be read as a list of "
                f"facts ({res.get('error')}), so nothing was saved.{saved}")
    return f"The model call failed ({res.get('error')}), so this run did not finish.{saved}"


# ------------------------------------------------------------------ #
#  Consolidation (distil durable facts from finished sessions)        #
# ------------------------------------------------------------------ #
# Read recent session logs and fold durable user facts into the store via the
# ADD/UPDATE/DELETE/NO_OP consolidation loop. Runs out of band (the jobs "memory"
# task, POST /api/memory/consolidate, or the debounced auto pass), never in the chat
# hot path. Only log/full sessions exist to read, and the write path is gated on
# _persist_enabled().

_CONVERSATION_ROW_CHARS = 50_000
_CONVERSATION_USER_CHARS = 2000


def _message_text(message: dict) -> str:
    """The text of one ``{role, content}`` chat row: a string content whole, a
    parts list as its text parts joined by a space; "" for anything else."""
    content = message.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(p.get("text", "") for p in content
                        if isinstance(p, dict) and p.get("type") == "text"
                        and isinstance(p.get("text"), str))
    return ""


def _turn(who: str, text: str) -> str:
    """One turn of a transcript. A line of *text* that looks like the start of a turn is
    indented, so a pasted transcript stays part of the turn it was pasted into."""
    return f"{who}: " + "\n".join(re.sub(r"^(?=(?:User|Assistant): )", " ", line) for line in text.splitlines())


#: The tools of a web search. Any other call stays: the coding agent asks its questions with one.
_WEB_CALLS = {"web_search", "fetch_url"}
#: A call of one of them that has no end or cannot be read, the opening left over from one, its short
#: form, and the facts of the memory when the model repeats them.
_CALL_REST = re.compile(r"(?:<\|?tool_call\|?>|<\|python_tag\|>|```[ \t]*tool_call)\s*"
                        r"(?:$|(?:\{|<function|call:)[^<\w]*(?:name\W*)?(?:web_|fetch_|\w{0,8}$).*?(?:</tool_call>|$))"
                        r"|<(?:web_search|fetch_url)\b[^<>]*/>"
                        r"|<remembered_facts>.*?(?:</remembered_facts>|$)", re.DOTALL)


def _answered(reply: str) -> str:
    """What the assistant says in *reply*: without its reasoning and without the calls of a web
    search, so a round that only asks for a page says nothing."""
    from localm.plugins.coder.parser import parse_tool_calls, split_response
    from localm.textnorm import strip_think
    said = strip_think(reply)
    calls = [c for c in parse_tool_calls(said, tool_names=_WEB_CALLS) if c.name in _WEB_CALLS]
    return _CALL_REST.sub("", "".join(s for s in split_response(said, calls) if isinstance(s, str))).strip()


def _is_turn(rec, whose: str = "") -> bool:
    """Whether *rec*, a line of a session log, is a message or a reply the memory may read:
    one for the memory *whose* (``memory.key_code``), not one of another program's web page
    (``page``) and none a server wrote for the coding agent (``coder``), whose own log holds what was typed."""
    if not isinstance(rec, dict) or rec.get("type") not in ("user", "llm"):
        return False
    data = rec.get("data")
    data = data if isinstance(data, dict) else {}
    return (data.get("by") or "") == whose and not (data.get("page") or data.get("coder"))


def _was_learned(principal: str | None, marks: list) -> None:
    """The button learned from the turns with these *marks*. What is kept holds the same
    words: the next pass does not read them again."""
    from localm.memory import position
    store = _chat_store(principal)
    position.add_marks(store.path, "logs", marks, _LOADED_MS)
    if principal is not None:
        return
    unread, talks = _saved_chats(store, position.UNREAD, position.OFF)
    read: list = []
    turn: list = []
    for _chat, rows, _parked in talks:
        for name, _text, _reply, mark, nth in _said_in(rows):
            turn = [name] if nth == 1 else [*turn, name]
            read += turn if mark in marks else []
    position.note(store.path, unread.keys() & set(read), position.READ, anew=True)


def _unread(store, turns: list, read: set, again: bool, owner: bool = False,
            whose: str = "") -> list[tuple]:
    """``(mark, turn)`` for those of the user *turns* (``protocol.user_turns``) whose mark is
    not in *read* and, unless *again*, that the memory has not learned from: neither the button
    nor a pass over the session logs and, for the *owner*, the saved chats. Of a turn that was read before the user went on in it,
    only the messages after that are left."""
    from localm.memory import position
    if not again:
        read = read | position.marks(store.path, "logs") | _read_in_logs(store, whose=whose)
        if owner:
            read |= _marks_in_chats(store, position.READ)
    left = []
    for turn in turns:
        marks = [position.mark("\n\n".join(turn.parts[:n + 1]), turn.reply) for n in range(len(turn.parts))]
        known = max((n + 1 for n, m in enumerate(marks) if m in read), default=0)
        if known < len(marks):
            left.append((marks[-1], turn._replace(parts=turn.parts[known:], reply="" if known else turn.reply)))
    return left


def _read_in_logs(store, *, or_silent: bool = False, whose: str = "") -> set:
    """The marks of the user turns for the memory *whose* in the session logs which a pass has read, and with
    *or_silent* also of those said while the memory did not learn by itself. A log that
    cannot be read now counts as not read."""
    from localm.jsonl import split_jsonl
    from localm.memory import position
    position.read_up_to(store.path, "logs", _LOADED_MS)
    start, was_read = position.begun(store.path, "logs"), position.was_read(store.path, "logs")
    marks: set = set()
    logs = _home() / "sessions"
    for path in logs.glob("*.jsonl") if logs.is_dir() else ():
        try:
            if path.stat().st_mtime * 1000 <= start:
                continue
            lines = split_jsonl(path.read_bytes().decode("utf-8", "replace"))
        except OSError as e:
            from localm.debuglog import logger
            logger.debug("memory: session %s cannot be read now: %s", path, e)
            continue
        for line in lines:
            try:
                rec = json.loads(line)
                if rec["type"] != "user" or not _is_turn(rec, whose):
                    continue
                learn = rec["data"].get("learn") is not False
                if was_read(rec["t"], learn) or (or_silent and not learn):
                    marks.add(rec["data"].get("mark") or position.mark(rec["data"]["content"]))
            except (ValueError, TypeError, KeyError, AttributeError, RecursionError):
                continue
    return marks


def _stay_silent(messages, by: str = "") -> None:
    """A message that is sent again stays (``learn``) what the newest line of the session logs
    with its mark for the memory *by* says; when a log cannot be read, the memory does not learn from it again."""
    from localm.inference.protocol import is_user_written, user_turns
    from localm.jsonl import split_jsonl
    from localm.memory.position import mark
    last = next((m for m in reversed(messages or []) if is_user_written(m)), {})
    if not last.get("again") or last.get("learn") is False or _only_chats_are_kept():
        return
    try:
        known = mark((turn := user_turns(messages)[-1]).text, turn.reply)
        for path in sorted((_home() / "sessions").glob("*.jsonl"), key=lambda p: p.stat().st_mtime, reverse=True):
            for line in reversed(split_jsonl(path.read_bytes().decode("utf-8", "replace"))):
                if known in line and (data := json.loads(line)["data"]).get("mark") == known \
                        and not data.get("page") and (data.get("by") or "") == by:
                    last["learn"] = data.get("learn") is not False
                    return
    except (OSError, ValueError, LookupError, AttributeError, RecursionError) as e:
        from localm.debuglog import logger
        logger.debug("memory: a session log cannot be read now: %s", e)
        last["learn"] = False


def _only_chats_are_kept() -> bool:
    """True while the server writes no log of its own: the session logs then hold what was
    said in the terminal, and the saved chats of the owner what was said on the page."""
    from localm.audit import automatic_write_allowed
    return not automatic_write_allowed("server")


def _saved_chats(store, *states: int, to_sum: bool = False) -> tuple[dict, list]:
    """``({name: when it was said}, talks)``: the messages noted with one of *states*, and
    ``owner_talks`` of the chat plugin for the chats that can hold them; with *to_sum*, only
    for those that can hold one that is in no summary yet."""
    from localm.memory import position
    from localm.plugins.lookup import plugin_api
    try:
        known = position.noted(store.path)
    except OSError as e:
        from localm.debuglog import logger
        logger.warning("memory: which messages to read from the saved chats cannot be read now: %s", e)
        return {}, []
    names = {n: at for n, (at, state, _summed) in known.items() if state in states}
    wanted = [at for n, at in names.items() if not (to_sum and known[n][2])]
    if not wanted:
        return {}, []
    # A chat can have been stored for the last time before the end of the answer.
    return names, plugin_api("chat", "plug").owner_talks(min(wanted) - _LONGEST_ANSWER_MS)


def _said_in(rows: list):
    """``(name, text, reply, mark, nth)`` of each user message in the *rows* of a saved chat,
    the *nth* one without a reply between them; only the first has the reply before it."""
    from localm.memory.position import mark
    reply, parts = "", []
    for name, role, text in rows:
        if role == "assistant":
            reply, parts = text, []
            continue
        parts.append(text)
        yield name, text, "" if parts[1:] else reply, mark("\n\n".join(parts), reply), len(parts)


def _marks_in_chats(store, *states: int) -> set:
    """The marks of the messages in the saved chats that are noted with one of *states*."""
    names, talks = _saved_chats(store, *states)
    return {mark for _chat, *both in talks for rows in both for name, _t, _r, mark, _n in _said_in(rows)
            if name in names}


def _portion(turns: list, max_chars: int = 8000) -> tuple:
    """``(transcript, how many)``: the first of the user *turns* that fit into *max_chars*,
    each with the end of the reply before it, without its reasoning."""
    pieces: list[str] = []
    size = 0
    for turn in turns:
        said = _answered(turn.reply[:_CONVERSATION_ROW_CHARS])[-_BEFORE_A_TURN_CHARS:]
        piece = "\n".join([_turn("Assistant", said)] * bool(said)
                          + [_turn("User", p[:_CONVERSATION_USER_CHARS]) for p in turn.parts])
        if pieces and size + len(piece) + 1 > max_chars:
            break
        pieces.append(piece)
        size += len(piece) + 1
    return "\n".join(pieces), len(pieces)


def _recent_sessions_text(max_chars: int = 8000, whose: str = "") -> str:
    """User+assistant content from the newest session JSONL logs (written only in
    log/full mode) for the memory *whose*, newest file first, capped to *max_chars*.
    Empty when none.
    Prioritises the most recent turns within each file."""
    from localm.jsonl import split_jsonl
    sdir = _home() / "sessions"
    if not sdir.is_dir():
        return ""
    files = sorted(sdir.glob("*.jsonl"),
                   key=lambda p: p.stat().st_mtime, reverse=True)
    out: list[str] = []
    total = 0
    stop = False
    for f in files:
        if stop:
            break
        try:
            raw = f.read_text(encoding="utf-8", errors="replace")
        except OSError as e:
            from localm.debuglog import logger
            logger.debug("memory consolidation: skipping unreadable session %s: %s",
                         f, e)
            continue
        file_pieces = []
        for line in reversed(split_jsonl(raw)):
            try:
                rec = json.loads(line)
            except (ValueError, TypeError, RecursionError):
                continue
            if not _is_turn(rec, whose):
                continue
            data = rec.get("data") or {}
            content = data.get("content", "") if isinstance(data, dict) else ""
            if not isinstance(content, str) or not content.strip():
                continue
            who = "User" if rec.get("type") == "user" else "Assistant"
            if who == "Assistant":
                # Session logs keep the assistant's reasoning channel; the fact
                # extractor sees only the visible answer.
                content = _answered(content)
                if not content:
                    continue
            piece = _turn(who, content.strip())
            if file_pieces[:1] == [piece]:
                continue                             # the question of the next round once more
            added_len = len(piece) + (1 if out or file_pieces else 0)
            if total + added_len > max_chars:
                stop = True
                break
            file_pieces.insert(0, piece)
            total += added_len
        if file_pieces:
            out = file_pieces + out
    return "\n".join(out)


# When this process loaded the plugin, in ms since 1970.
_LOADED_MS = _time.time() * 1000
# So long a pass waits for a log that cannot be read at the moment.
_UNREADABLE_WAIT_MS = 3_600_000
# The end of the reply before a user turn, for what the turn answers.
_BEFORE_A_TURN_CHARS = 300
_LONGEST_ANSWER_MS = 6 * 3_600_000
# Room for one user turn with the end of the reply before it.
_LONGEST_TURN_CHARS = _CONVERSATION_USER_CHARS + _BEFORE_A_TURN_CHARS + 100


def _unread_sessions_text(after: float, max_chars: int = 8000, known: AbstractSet = frozenset(),
                          earlier: Callable[[], AbstractSet] = frozenset, by_itself: bool = False,
                          whose: str = "", times: list | None = None) -> tuple:
    """``(text, at, more)``: the oldest user turns for the memory *whose* in the session logs that were written after
    *after* (ms since 1970) and not in the future, each with the end of the reply right before
    it, at most *max_chars* together, the turns of a log beside each other; the time up to which
    that is everything; and whether more is left. The text is "" when the user said nothing new.
    A user turn is cut to ``_CONVERSATION_USER_CHARS``; one whose mark is in *known*
    is left out, and one that was sent again when its mark is among what *earlier* returns or
    it is in the text already.
    *by_itself* leaves out what was said while the memory did not learn by itself, too, and
    the replies to it. *times*, when given, gets when each of the turns was said."""
    from localm.jsonl import split_jsonl
    from localm.memory.position import mark
    rows: list = []
    logs, now, seen = _home() / "sessions", _time.time() * 1000, after
    before: AbstractSet | None = None
    taken: set = set()
    for path in logs.glob("*.jsonl") if logs.is_dir() else ():
        changed = now
        try:
            changed = path.stat().st_mtime * 1000
            lines = split_jsonl(path.read_bytes().decode("utf-8", "replace")) if changed > after else []
        except OSError as e:
            from localm.debuglog import logger
            logger.debug("memory consolidation: session %s cannot be read now: %s", path, e)
            if now - changed < _UNREADABLE_WAIT_MS:
                return "", after, False              # its turns would be skipped over
            continue
        reply, silent = None, False
        for n, line in enumerate(lines):
            try:
                rec = json.loads(line)
            except (ValueError, TypeError, RecursionError):
                continue
            if not _is_turn(rec, whose):
                continue
            t, data = rec.get("t"), rec.get("data")
            at = float(t) if isinstance(t, (int, float)) and not isinstance(t, bool) else min(changed, now)
            if not isinstance(data, dict) or not isinstance(text := data.get("content"), str):
                continue
            if rec["type"] == "user":
                silent = by_itself and data.get("learn") is False
            if not after < at <= now:
                continue
            if rec["type"] == "llm":
                reply = None if silent else (at, path.name, n, None, text)
                continue
            seen = max(seen, at)
            if silent:
                continue
            left_out = known
            if data.get("again"):
                before = earlier() if before is None else before
                left_out = before | taken
            name = data.get("mark") or mark(text)
            if name not in left_out and (text := text[:_CONVERSATION_USER_CHARS].strip()):
                taken.add(name)
                rows += [reply] if reply else []
                rows.append((at, path.name, n, _turn("User", text)))
            reply = None
    return _oldest(rows, seen, max_chars, times)


def _unread_chats_text(store, max_chars: int = 8000, by_itself: bool = False, times: list | None = None) -> tuple:
    """``(text, names, more)``: the oldest messages that *store* has not read yet in the
    owner's saved chats, at most *max_chars* together, their names, and whether more is left.
    One whose chat is not stored yet waits. *by_itself* leaves out what was said while the
    memory did not learn by itself. *times*: :func:`_unread_sessions_text`."""
    from localm.memory import position
    names, talks = _saved_chats(store, position.UNREAD, *([] if by_itself else [position.OFF]))
    rows: list = []
    found: dict = {}
    for chat, said in [(chat, rows) for chat, *both in talks for rows in both]:
        for n, (name, text, reply, _mark, _nth) in enumerate(_said_in(said)):
            if name in names and name not in found:
                at = found[name] = names[name]
                rows += [(at, chat, 2 * n, None, reply)] if reply else []
                rows.append((at, chat, 2 * n + 1, _turn("User", text[:_CONVERSATION_USER_CHARS])))
    text, up_to, more = _oldest(rows, float("inf"), max_chars, times)
    return text, [name for name, at in found.items() if at <= up_to], more


def _oldest(rows: list, seen: float, max_chars: int, times: list | None = None) -> tuple:
    """``(text, at, more)`` of :func:`_unread_sessions_text` from the *rows* ``(at, name of the
    conversation, number, turn)``; the turn of a reply is None, and its text comes after it.
    *seen* is the time of the last row there is; *times*, when given, gets those of the turns taken."""
    rows.sort(key=lambda r: r[:3])
    taken, size = 0, 0
    for n, row in enumerate(rows):
        if row[3] is None:
            said = _answered(row[4][:_CONVERSATION_ROW_CHARS])[-_BEFORE_A_TURN_CHARS:]
            rows[n] = row = (*row[:3], _turn("Assistant", said) if said else "")
        size += len(row[3]) + 1
        if taken and size > max_chars:
            break
        taken += 1
    # Turns of the same moment are read together, or all of them next time.
    while 0 < taken < len(rows) and rows[taken - 1][0] == rows[taken][0] and rows[0][0] != rows[taken][0]:
        taken -= 1
    read = rows[:taken]
    if times is not None:
        times += [row[0] for row in read if row[3].startswith("User: ")]
    begins = {name: at for at, name, _n, _piece in reversed(read)}
    text = "\n".join(r[3] for r in sorted(read, key=lambda r: (begins[r[1]], r[1], r[0], r[2])) if r[3])
    more = taken < len(rows)
    return text[:max_chars], read[-1][0] if more else seen, more


def synthesis_skip_reason() -> str | None:
    """Why a synthesis pass would do nothing right now ("privacy"), or None when it
    may run. Lets a caller decide BEFORE it loads a model for the pass."""
    return None if _persist_enabled() else "privacy"


def skipped_because(reason: str | None) -> str:
    """The sentence for a pass that did nothing for *reason*."""
    why = {"privacy": "in privacy mode LocaLM keeps no chats to learn from",
           "no_sessions": "nothing is saved that this job may read"}.get(reason or "", reason)
    return f"Nothing was learned: {why}."


def _one_pass(principal: str | None) -> _threading.RLock:
    """Held by whoever reads conversations for the memory of *principal*, from the look at
    what is new until it is kept as read: the button, the automatic pass and a job."""
    from localm.memory import one_pass
    return one_pass(_chat_path(principal))


def _one_at_a_time(run):
    @functools.wraps(run)
    def waiting(complete, *, principal: str | None = None, **more) -> dict:
        with _one_pass(principal):
            return run(complete, principal=principal, **more)
    return waiting


@_one_at_a_time
def synthesize_memory(complete, *, principal: str | None = None, max_facts: int = 12,
                      max_chars: int = 8000, conversation: str = "",
                      again: bool = False, by_itself: bool = False, owner_chats: bool = False) -> dict:
    """Distil durable user facts from the recent conversation into the structured
    store.

    *conversation* is the transcript of the chat the caller holds (see
    ``_portion``); it is read in place of the session logs, which exist
    only in log/full mode and can lag what the user sees. Without one the session logs
    are read on from where the last pass ended (``localm.memory.position``), with *again*
    the newest ones whether they were read before or not. A pass whose model call or reply
    fails is tried again at the same place, three times at most. *by_itself* is True for the
    automatic pass, and for a job while the memory learns by itself: what was said while it
    did not is left out then. *owner_chats* says that the caller is the owner: after the
    session logs, what only the owner's saved chats hold is read.

    *complete* is an injected ``(prompt: str) -> str`` model call (the jobs runner
    binds it to the engine; tests pass a fake). Delegates to the memory
    consolidation loop (ADD/UPDATE/DELETE/NO_OP + decay).

    Privacy: gated on _persist_enabled(); in privacy mode returns
    ``{"status": "skipped", "reason": "privacy", "added": 0}`` and NEVER calls the
    model; the reason is ``no_sessions`` without any log. When the user said nothing new, no
    fact is asked for and ``reason`` is ``nothing_new``, with status ``ok``. A switch to privacy mode during the pass ends it before the next model
    call and the next write. Returns ``{status, added, updated, deleted, facts}``, the
    shape the jobs "memory" runner consumes. When a model call raised in the fact pass
    or the episodic pass, ``status`` is ``"error"`` with ``reason: "model_failed"`` and
    the failure in ``error``; the counts then describe only what was written before
    it."""
    from localm.debuglog import logger
    if not _persist_enabled():
        logger.debug("memory synthesis skipped: privacy mode active")
        return {"status": "skipped", "reason": "privacy", "added": 0}
    from localm.memory import key_code, position, run_consolidation
    store, whose = _chat_store(principal), key_code(principal)
    sessions, places, more = (conversation or "").strip()[-max_chars:], [], False
    times: list = []
    if not sessions and again:
        sessions = _recent_chats_text(store, max_chars) if owner_chats else ""
        older = _recent_sessions_text(max_chars=max_chars - len(sessions) - 1, whose=whose)
        sessions = "\n".join(filter(None, (older, sessions)))
    elif not sessions:
        sessions, read_to, more = _unread_sessions_text(
            position.read_up_to(store.path, "logs", _LOADED_MS), max_chars=max_chars,
            known=(known := position.marks(store.path, "logs")),
            earlier=lambda: known | _read_in_logs(store, or_silent=by_itself, whose=whose) | (
                _marks_in_chats(store, position.UNREAD, position.READ, position.OFF) if owner_chats else set()),
            by_itself=by_itself, whose=whose, times=times)
        places.append(("logs", sessions, read_to, more))
        room = max_chars - len(sessions) - 1
        if owner_chats and room > _LONGEST_TURN_CHARS:
            said, names, left = _unread_chats_text(store, max_chars=room, by_itself=by_itself, times=times)
            places.append(("chats", said, names, left))
            sessions, more = "\n".join(filter(None, (sessions, said))), more or left
        elif owner_chats:
            more = True
    kept = [(_home() / "sessions", "*.jsonl"), *([(_home() / "chats", "*.json")] if owner_chats else [])]
    if not sessions.strip() and not any(d.is_dir() and any(d.glob(kind)) for d, kind in kept):
        logger.debug("memory synthesis skipped: no session history found")
        return {"status": "skipped", "reason": "no_sessions", "added": 0}
    _migrate_legacy(store)
    # Newly added facts come from diffing record ids: store.replace reuses the same
    # record objects, so an UPDATE keeps its id and only true ADDs appear.
    before = {r.id for r in store.all()}
    embed_fn = _deferred_embed()
    if sessions:
        logger.info("memory synthesis: analyzing session history (%d chars)...", len(sessions))
    res = run_consolidation(store, sessions, complete, embed_fn=embed_fn,
                            surface="chat", max_candidates=max_facts, again=again,
                            said=(min(times) / 1000, max(times) / 1000) if times else None)
    new_facts = [r.text for r in store.all() if r.id not in before]
    # Episodic capture is per-session and watermarked: one episode per NEW session,
    # not one blob summary over all of them.
    model_errors: list[str] = []
    notes = {k: res[k] for k in ("warning", "archive_failed", "evicted_user") if k in res}
    if res.get("status") == "skipped":
        reason = res.get("reason") or "privacy"
        logger.debug("memory synthesis stopped: %s", reason)
        return {"status": "skipped", "reason": reason, "added": 0, **notes}
    if res.get("status") == "error":
        model_errors.append(res.get("error") or "the model call failed")
    for source, text, read, left in places if _persist_enabled() else ():
        if text and res.get("status") == "error":
            if not position.failed(store.path, source):
                continue
            logger.warning("memory synthesis: %d characters of %s are left out, the model gave no readable "
                           "answer to them in %d passes", len(text),
                           "the session logs" if source == "logs" else "the saved chats", position.MAX_TRIES)
        if source == "logs":
            position.move(store.path, "logs", read, keep_marks=left, asked=not by_itself)
        elif read:
            position.note(store.path, read, position.READ, anew=True)
            position.move(store.path, "chats", 0.0)
        if source == "chats" and by_itself and not left:
            position.pass_over(store.path, position.OFF)
    episodic = sum(_store_episodes(store, complete, embed_fn=embed_fn, errors=model_errors,
                                   model_answered=bool(sessions) and (
                                       res.get("status") != "error"
                                       or res.get("reason") == "unreadable_reply"),
                                   allowed=_persist_enabled, by_itself=by_itself, chats=saved, whose=whose)
                   for saved in ((False, True) if owner_chats else (False,)))
    pruned = _prune_trivial_episodes(store, complete, allowed=_persist_enabled)
    # Backfill vectors for records stored before an embedder was available, so
    # semantic recall turns on retroactively. Bounded per pass; a large store fills
    # over several passes. No-op when no embedder.
    if store.lacks_vector():
        try:
            embed_fn.ensure()
            filled = store.backfill_vectors(embed_fn, allowed=_fill_allowed, waiting=_embedder_waited_for,
                                            long=False)
            if filled:
                res["backfilled"] = filled
            if store.lacks_vector():
                _fill_vectors_later(store)
        except Exception as e:
            from localm.debuglog import logger
            logger.debug("memory vector backfill skipped: %s", e)
    out = {"status": res.get("status", "ok"), "added": res.get("added", 0),
           "updated": res.get("updated", 0), "deleted": res.get("deleted", 0),
           "proposed": res.get("proposed", 0),
           # TOTAL pending corrections awaiting review, not just this run's new ones,
           # so outstanding earlier suggestions are still reported.
           "pending": len(store.corrections()),
           "episodic": episodic, "pruned": pruned, "facts": new_facts, **notes,
           **({"more": True} if more else {})}
    if model_errors:
        reason = res.get("reason") if res.get("status") == "error" else None
        out.update(status="error", reason=reason or "model_failed", error=model_errors[0])
    elif not sessions:
        logger.debug("memory synthesis: nothing new was said")
        out["reason"] = "nothing_new"
    return out


def _episodic_watermark_path(store, chats: bool = False) -> Path:
    """Sidecar next to the episodic store holding the newest session mtime already
    turned into an episode, so a processed session is never re-summarised. The saved
    *chats* have one of their own."""
    p = store.path
    return p.with_name(p.stem + (".chats" if chats else "") + ".episodic-watermark.json")


def _read_episodic_watermark(store, chats: bool = False) -> float:
    try:
        data = json.loads(_episodic_watermark_path(store, chats).read_text(encoding="utf-8"))
        return float(data.get("last_mtime", 0.0))
    except (OSError, ValueError, TypeError, AttributeError, RecursionError):
        return 0.0                               # absent/corrupt -> process from scratch


def _read_episodic_stems(store, chats: bool = False) -> set:
    """The session stems already summarised AT EXACTLY last_mtime. mtime alone is
    not a unique cursor: a bulk LOCALM_HOME restore, or a coarse-granularity volume
    (FAT/exFAT/SMB, 1-2s mtime resolution), gives many files one identical mtime, so
    a strict `st_mtime > watermark` filter would permanently skip the tied files the
    per-run cap left unprocessed. Pairing the watermark mtime with the stems already
    done at that mtime makes the cursor tie-safe: a tied file is re-picked iff its
    stem is not yet recorded. Absent/old sidecar -> empty set."""
    try:
        data = json.loads(_episodic_watermark_path(store, chats).read_text(encoding="utf-8"))
        stems = data.get("stems", [])
        return set(stems) if isinstance(stems, list) else set()
    except (OSError, ValueError, TypeError, AttributeError, RecursionError):
        return set()


def _read_episodic_failures(store, chats: bool = False) -> dict:
    """``{session stem: failed attempts}`` from the watermark sidecar; empty when
    absent, old or unreadable."""
    try:
        data = json.loads(_episodic_watermark_path(store, chats).read_text(encoding="utf-8"))
        failures = data.get("failures", {})
    except (OSError, ValueError, TypeError, AttributeError, RecursionError):
        return {}
    if not isinstance(failures, dict):
        return {}
    return {k: v for k, v in failures.items()
            if isinstance(k, str) and isinstance(v, int) and not isinstance(v, bool)}


def _write_episodic_watermark(store, mtime: float, stems=(), failures=None, chats: bool = False) -> None:
    p = _episodic_watermark_path(store, chats)
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_name(p.name + ".tmp")
        record = {"last_mtime": float(mtime), "stems": sorted(stems)}
        if failures:
            record["failures"] = failures
        tmp.write_text(json.dumps(record), encoding="utf-8")
        tmp.replace(p)
    except OSError as e:
        from localm.debuglog import logger
        logger.warning("episodic watermark write failed, so this run's sessions are "
                       "checked again next run: %s", e)


def _session_text(path: Path, max_chars: int = 6000, *, by_itself: bool = False,
                  whose: str = "", after: float = 0.0) -> str:
    """User+assistant content of ONE session file for the memory *whose*, said after *after* (ms),
    chronological, capped (keeping the most recent turns). Assistant reasoning (<think>) is
    stripped so a summary never ingests scratchpad. Empty when the file has no usable turns. *by_itself* leaves out what
    was said while the memory did not learn by itself, and the replies to it."""
    try:
        raw = path.read_text(encoding="utf-8", errors="replace")
    except OSError as e:
        from localm.debuglog import logger
        logger.debug("memory consolidation: unreadable session %s skipped "
                     "(excluded from this summary): %s", path, e)
        return ""
    from localm.jsonl import split_jsonl
    turns, learned = [], True
    for line in split_jsonl(raw):
        try:
            rec = json.loads(line)
        except (ValueError, TypeError, RecursionError):
            continue
        if not _is_turn(rec, whose) or after and not (isinstance(rec.get("t"), (int, float)) and rec["t"] > after):
            continue
        data = rec.get("data")
        data = data if isinstance(data, dict) else {}
        if rec["type"] == "user":
            learned = not by_itself or data.get("learn") is not False
        if learned and isinstance(content := data.get("content", ""), str):
            turns.append((rec["type"] == "user", content))
    return _newest_text(reversed(turns), max_chars)     # newest-first, so the cap keeps recent


def _newest_text(rows, max_chars: int) -> str:
    """The transcript of the *rows* ``(said by the user, text)``, which come newest first, in
    the order they were said; as many as fit into *max_chars*, replies without reasoning."""
    pieces: list[str] = []
    total = 0
    for by_user, content in rows:
        content = content.strip() if by_user else _answered(content)
        piece = f"{'User' if by_user else 'Assistant'}: {content}"
        if not content or pieces[:1] == [piece]:     # the latter: the question of the next round
            continue
        if total + len(piece) + 1 > max_chars:
            break
        pieces.insert(0, piece)                    # rebuild chronological order
        total += len(piece) + 1
    return "\n".join(pieces)


def _learned_chats(store, by_itself: bool = False, to_sum: bool = False) -> list[tuple]:
    """``(when something was last said, chat, rows, names)`` of the owner's saved chats: the
    messages that *store* learns from, with the replies to them; ``(said by the user, text)``,
    the newest first; and their names. *to_sum*: :func:`_saved_chats`; *by_itself*: :func:`_unread_chats_text`."""
    from localm.memory import position
    names, talks = _saved_chats(store, position.UNREAD, position.READ, *([] if by_itself else [position.OFF]),
                                to_sum=to_sum)
    out = []
    for chat, said, _parked in talks:
        rows, last, kept, held = [], 0.0, False, []
        for name, role, text in said:
            if role == "user" and (kept := name in names):
                last = max(last, names[name])
                held.append(name)
            if kept:
                rows.insert(0, (role == "user", text))
        if rows:
            out.append((last, chat, rows, held))
    return out


def _recent_chats_text(store, max_chars: int = 8000) -> str:
    """The newest that is learned from in the owner's saved chats, read before or not."""
    talks = sorted(_learned_chats(store), key=lambda talk: talk[0], reverse=True)
    return _newest_text((row for _last, _chat, rows, _names in talks for row in rows), max_chars)


class _Talk(NamedTuple):
    """A conversation to summarise: its name in the memory, when something was last said in
    it (seconds since 1970), its text, and the names of its messages in a saved chat."""
    stem: str
    last: Callable[[], float]
    text: Callable[[], str]
    names: list = []


def _logged_talks(by_itself: bool, whose: str = "", after: float = 0.0) -> list[_Talk]:
    logs = _home() / "sessions"
    return [_Talk(f.stem, lambda f=f: f.stat().st_mtime, lambda f=f: _session_text(
        f, by_itself=by_itself, whose=whose, after=after))
            for f in (logs.glob("*.jsonl") if logs.is_dir() else ())]


def _saved_talks(store, by_itself: bool) -> list[_Talk]:
    from localm.memory import position
    talks = _learned_chats(store, by_itself, to_sum=True)
    known = position.noted(store.path) if talks else {}
    return [_Talk("chat:" + chat, lambda last=last: last / 1000, lambda rows=rows: _newest_text(rows, 6000), names)
            for last, chat, rows, names in talks if not all(known[n][2] for n in names if n in known)]


_UNSET = object()

# A session whose user turns carry fewer distinct content words than this is
# greeting/acknowledgement traffic and never gets an episode.
EPISODIC_MIN_USER_CONTENT_WORDS = 3
# Greeting and acknowledgement words that carry no topic; not counted toward it.
_FILLER_WORDS = frozenset(
    "hi hello hey thanks thank please ok okay yes yeah yep nope sure bye goodbye "
    "cool great good nice lot thx ty welcome sorry".split())


def _is_substantive_session(text: str) -> bool:
    """True when the User turns of a `_session_text` transcript carry at least
    EPISODIC_MIN_USER_CONTENT_WORDS distinct content (non-stopword) tokens."""
    from localm.memory.store import _content_tokens
    user_lines: list[str] = []
    in_user = False
    for line in text.splitlines():
        if line.startswith("User: "):
            in_user = True
            line = line[len("User: "):]
        elif line.startswith("Assistant: "):
            in_user = False
        if in_user:
            user_lines.append(line)
    user_text = "\n".join(user_lines)
    words = _content_tokens(user_text) - _FILLER_WORDS
    return len(words) >= EPISODIC_MIN_USER_CONTENT_WORDS


# Cap on real model generations per episodic pass. The backlog drains over several
# runs; the watermark advances only past files actually processed.
EPISODIC_MAX_PER_RUN = 5
# Only a SETTLED session (untouched for at least this long) is summarised. Matches
# the auto-consolidate debounce cadence (MEMORY_AUTO_MIN_INTERVAL).
EPISODIC_SETTLE_SECONDS = 900.0
# Runs in which a session's summary call may raise, while the model answered
# another call in the same run, before that session is skipped.
EPISODIC_MAX_ATTEMPTS = 3


# Cap on model judgements per pass over already-stored episodes.
EPISODIC_JUDGE_MAX_PER_RUN = 5


def _prune_trivial_episodes(store, complete, allowed=lambda: True) -> int:
    """Ask the model once about each stored synth episode that was never judged,
    at most EPISODIC_JUDGE_MAX_PER_RUN per call. An episode judged DROP is archived
    to the recoverable sidecar and removed; every other one is stamped judged.
    Returns the number removed. Best-effort. *allowed* is asked before each model
    call and each write; a False answer ends the run with nothing more written."""
    from localm.debuglog import logger
    from localm.memory.consolidate import judge_episode
    from localm.memory.longtext import SHORT_TEXT_LEN
    try:
        pending = [r for r in store.all()
                   if r.kind == "episodic" and r.source == "synth"
                   and not (r.meta or {}).get("judged") and len(r.text) <= SHORT_TEXT_LEN][:EPISODIC_JUDGE_MAX_PER_RUN]
        removed = 0
        for r in pending:
            if not allowed():
                break
            keep = judge_episode(complete, r.text)
            if not allowed():
                break
            if not keep:
                with store.lock():
                    # False: the archive failed or the user changed it; leave it, retry next run.
                    removed += _own_summary(store, r) and store.forget(r.id)
                continue
            store.update(r.id, meta={**(r.meta or {}), "judged": True})
        if removed:
            logger.info("memory consolidation: removed %d trivial episodic record(s)", removed)
        return removed
    except Cancelled:
        raise
    except Exception as e:
        logger.debug("episodic prune skipped: %s", e)
        return 0


def _own_summary(store, record) -> bool:
    """Whether *record* is, read anew, still a summary that LocaLM wrote. One that the user
    changed, or that is a long text by now, is theirs and stays."""
    from localm.memory import TRUSTED_SOURCES
    from localm.memory.longtext import SHORT_TEXT_LEN
    with store.lock():
        store._load()
        now = store.get(record.id)
        return now is not None and now.source not in TRUSTED_SOURCES and len(now.text) <= SHORT_TEXT_LEN


def _store_episodes(store, complete, embed_fn=_UNSET, now=None, errors=None,
                    model_answered=False, allowed=lambda: True, by_itself=False, chats=False,
                    whose: str = "") -> int:
    """Store one EPISODIC summary PER NEW session file (past the watermark), or, with
    *chats*, per saved chat of the owner in which something was said since, so N
    sessions become N episodes instead of collapsing into <=1 blob summary. Each
    episode is tagged with its source session id + mtime. Deduped against existing
    episodics (0.85). Best-effort; the caller confirmed writes are allowed
    (privacy). Returns the number of episodes stored.

    BOUNDED + SETTLED + ONE-PER-SESSION:
      - at most EPISODIC_MAX_PER_RUN real summaries per run, so a large first-pass
        backlog drains over several runs instead of one unbounded serial burst;
      - only SETTLED sessions (idle >= EPISODIC_SETTLE_SECONDS) are summarised, so a
        conversation is never distilled mid-flight from partial content;
      - the watermark advances only past a file actually processed (summarised, or
        seen-but-empty), never past an unsettled file nor past files the cap deferred;
      - a session that is RESUMED (grows after being summarised, so its mtime
        re-crosses the watermark) SUPERSEDES its own earlier episode via the
        meta["session"] stem tag, instead of accumulating a second record for the
        same conversation. Net: exactly ONE episode per session stem, always the
        fullest summary of it. An episode the user changed stays beside it.

    *embed_fn*: reuse an already-resolved embedder (synthesize_memory calls this
    right after run_consolidation, in the same round, and passes its own
    embed_fn). Omit to resolve get_embedder() independently.

    *now*: injected wall-clock for the settle check (defaults to time.time()).

    A model call that raises stops the run at that session without advancing the
    watermark past it, so the session is summarised by a later run. *errors*: when
    a list, that failure's message is appended to it. When the model answered
    another call in the same run (*model_answered*, or an earlier summary in this
    pass), the failure is counted against the session in the watermark sidecar,
    and after EPISODIC_MAX_ATTEMPTS counted failures the session is skipped with
    a warning and the pass continues. *allowed* is asked before each model call and
    each write; a False answer ends the run with nothing more written, the watermark
    included."""
    ef = _deferred_embed() if embed_fn is _UNSET else embed_fn
    try:
        import time as _time
        from difflib import SequenceMatcher

        from localm.inference.background_generation import BackgroundYield
        from localm.memory import ConsolidationModelError, MemoryRecord, position, summarize_session
        now = _time.time() if now is None else now
        watermark = _read_episodic_watermark(store, chats)
        wm_stems = _read_episodic_stems(store, chats)     # stems already done AT watermark (tie-safe)
        failures = _read_episodic_failures(store, chats)
        answered = model_answered
        # A file is unprocessed if it is strictly newer than the watermark, or ties the
        # watermark mtime but its stem was not yet summarised. Sorted by (mtime, stem)
        # for a total, stable oldest-first order even when mtimes tie.
        new_files = sorted(
            (f for f in (_saved_talks(store, by_itself) if chats
                          else _logged_talks(by_itself, whose, position.cleared(store.path)))
             if chats or f.last() > watermark
             or (f.last() == watermark and f.stem not in wm_stems)),
            key=lambda p: (p.last(), p.stem))
        if not new_files:
            return 0
        from localm.debuglog import logger
        logger.info("memory consolidation: checking %d session file(s) for episodic capture", len(new_files))
        stored = 0
        gens = 0                                   # real model generations this run (bounded)
        newest = watermark
        newest_stems = set(wm_stems)               # carry forward stems recorded at `watermark`
        summed: list = []                          # messages of saved chats that are done
        # This session's OWN existing episodes, keyed by source stem, so a resumed
        # session supersedes its earlier record instead of adding a duplicate. A stem
        # can map to several records, so this keeps a list and the supersede branch
        # collapses them. Built once: each run sees each stem at most once (glob yields
        # distinct paths), and add/update/delete reload internally.
        prior_by_stem: dict = {}
        for _r in store.all():
            if getattr(_r, "kind", None) != "episodic":
                continue
            _meta = getattr(_r, "meta", None)
            if isinstance(_meta, dict) and _meta.get("session"):
                prior_by_stem.setdefault(_meta["session"], []).append(_r)

        def _advance(mt: float, stem: str) -> None:
            """Move the (mtime, stems-at-mtime) cursor past a processed file. A
            file that ties `newest` ADDS its stem; a strictly-newer file resets the
            stem set to just itself (nothing else at that new mtime is done yet)."""
            nonlocal newest, newest_stems
            summed.extend(next(f.names for f in new_files if f.stem == stem))
            if mt > newest:
                newest, newest_stems = mt, {stem}
            elif mt == newest:
                newest_stems.add(stem)

        def _keep_place() -> None:
            if summed:
                position.summed(store.path, summed)
            _write_episodic_watermark(store, newest, newest_stems, failures, chats)

        for f in new_files:
            mt = f.last()
            # Only summarise a SETTLED session, and do NOT advance the watermark past
            # an unsettled one, so it is summarised exactly once after it goes quiet.
            # Files are oldest-first, so the first unsettled one means every later file
            # is unsettled too.
            if now - mt < EPISODIC_SETTLE_SECONDS:
                break
            text = f.text()
            if not text.strip() or not _is_substantive_session(text):
                _advance(mt, f.stem)               # no usable turns / chatter: seen, skip forever
                continue
            # Bound real generations per run. At the cap, leave this file, the rest,
            # and the cursor for the next run.
            if gens >= EPISODIC_MAX_PER_RUN:
                break
            if not allowed():
                return stored
            logger.info("memory consolidation: summarizing session %s (%d chars)...", f.stem, len(text))
            try:
                summ = summarize_session(complete, text)
            except BackgroundYield:
                if allowed():
                    _keep_place()
                raise
            except ConsolidationModelError as e:
                if errors is not None:
                    errors.append(str(e))
                if answered:
                    failures[f.stem] = failures.get(f.stem, 0) + 1
                if failures.get(f.stem, 0) >= EPISODIC_MAX_ATTEMPTS:
                    logger.warning("memory consolidation: the model call failed while "
                                   "summarizing session %s in %d runs (%s); the session "
                                   "is skipped", f.stem, failures[f.stem], e)
                    failures.pop(f.stem, None)
                    gens += 1
                    _advance(mt, f.stem)
                    continue
                logger.warning("memory consolidation: the model call failed while "
                               "summarizing session %s (%s); it is retried next run",
                               f.stem, e)
                break
            if not allowed():
                return stored
            answered = True
            failures.pop(f.stem, None)
            gens += 1
            _advance(mt, f.stem)                    # a real attempt was made -> advance past it
            if not summ:
                continue
            summ = summ.strip()
            lo = summ.lower()
            # ONE episode PER SESSION: a resumed session's later summary supersedes its
            # earlier record rather than adding a second one. _session_text reads the
            # whole file, so the later summary is the fuller record and the earlier one
            # is the partial.
            priors = [r for r in prior_by_stem.get(f.stem) or [] if _own_summary(store, r)]
            if priors:
                # Collapse to ONE record for this conversation, keeping the newest and
                # deleting the rest. Only the stem being processed is collapsed, never
                # a global sweep of the store.
                priors.sort(key=lambda r: (getattr(r, "meta", None) or {}).get(
                    "session_mtime") or 0.0)
                keep = priors[-1]
                for extra in priors[:-1]:
                    store.delete(extra.id)
                if SequenceMatcher(None, lo, keep.text.lower()).ratio() > 0.85:
                    # Substantively the same story: keep the text, re-stamp which state
                    # of the session it reflects (no re-embed needed).
                    store.update(keep.id, meta={
                        **(keep.meta or {}), "session": f.stem, "session_mtime": mt})
                    continue
                # update() re-embeds on a text change, so the vector cannot go stale
                # against the superseded text.
                _ensure_embedder(ef)
                ahead = store.embed_ahead(ef, [summ])
                if not allowed():
                    return stored
                with store.lock():
                    if _own_summary(store, keep):
                        store.update(keep.id, text=summ, embed_fn=ahead,
                                     meta={"session": f.stem, "session_mtime": mt,
                                           "judged": True})
                        continue
            # Cross-stem dedup: a DIFFERENT session whose summary near-duplicates an
            # existing episode adds nothing.
            if any(r.kind == "episodic"
                   and SequenceMatcher(None, lo, r.text.lower()).ratio() > 0.85
                   for r in store.all()):
                continue                           # already have this episode
            _ensure_embedder(ef)
            ahead = store.embed_ahead(ef, [summ])
            if not allowed():
                return stored
            store.add(MemoryRecord(text=summ, kind="episodic", source="synth",
                                   importance=0.4,
                                   meta={"session": f.stem, "session_mtime": mt,
                                         "judged": True}),
                      embed_fn=ahead)
            stored += 1
        if not allowed():
            return stored
        _keep_place()
        if stored > 0:
            logger.info("memory consolidation: stored %d episodic summary record(s)", stored)
        return stored
    except Cancelled:
        raise
    except Exception as e:
        from localm.debuglog import logger
        logger.debug("episodic capture skipped: %s", e)
        return 0


# ------------------------------------------------------------------ #
#  Automatic (unattended) memory formation                            #
# ------------------------------------------------------------------ #
# After a turn completes (log/full mode only), a debounced background pass distils
# durable facts into the store. Writes stay gated, so nothing runs in privacy mode.

MEMORY_AUTO_MIN_INTERVAL = 900.0     # >= 15 min between auto-consolidation runs
MEMORY_AUTO_RETRY_AFTER = 60.0       # a pass that yielded to a chat request or found nothing new may run again after this


def _auto_interval() -> float:
    """Seconds between auto-consolidation runs: LOCALM_MEMORY_AUTO_INTERVAL when it
    parses as a number, else MEMORY_AUTO_MIN_INTERVAL."""
    import os
    try:
        return float(os.environ.get("LOCALM_MEMORY_AUTO_INTERVAL", MEMORY_AUTO_MIN_INTERVAL))
    except (TypeError, ValueError):
        return MEMORY_AUTO_MIN_INTERVAL
_auto_lock = _threading.Lock()       # guards the marker read + in-progress flag
_auto_running = False                 # True while a background pass is in flight
_stop = _threading.Event()            # set on unload: no new background pass starts


def _request_stop() -> None:
    """Stop scheduling background passes; a pass already running finishes."""
    _stop.set()


def _auto_marker(principal: str | None = None) -> Path:
    """Holds when the memory of *principal* last learned by itself."""
    from localm.memory import key_code
    return _memory_root() / "-".join(filter(None, (".auto_consolidate", key_code(principal))))


def _auto_last_run(principal: str | None = None) -> float:
    """Epoch of the last auto-consolidation, persisted so the debounce survives a
    restart. 0.0 when never run or unreadable (treated as 'due')."""
    try:
        return float(_auto_marker(principal).read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        return 0.0


def _auto_stamp(now: float, principal: str | None = None) -> None:
    try:
        m = _auto_marker(principal)
        m.parent.mkdir(parents=True, exist_ok=True)
        m.write_text(str(now), encoding="utf-8")
    except OSError as e:
        # Non-fatal: a failed stamp just means the next turn may re-run sooner.
        from localm.debuglog import logger
        logger.debug("memory auto-consolidate: could not stamp marker: %s", e)


def _auto_consolidate_bg(principal: str | None = None) -> None:
    """Run one consolidation pass in the background, binding the model to the
    stashed engine. Never raises (a daemon thread); clears the in-progress flag and
    stamps the marker when done."""
    global _auto_running
    from localm.debuglog import log_content, logger
    deferred = False
    try:
        if _stop.is_set():
            return
        # Resolved once here, at thread start, and reused for the whole pass, so the
        # engine cannot swap out from under consolidation while it is mid-run.
        eng = _live_engine()
        if eng is None or not getattr(eng, "loaded", False):
            return
        logger.info("memory auto-consolidate: starting background memory synthesis pass")
        from localm.inference.background_generation import (
            BackgroundYield, background_complete)
        from localm.textnorm import strip_think

        def complete(prompt: str) -> str:
            log_content("memory auto-consolidate prompt:\n%s", prompt)
            out = strip_think(background_complete(
                eng, prompt, yield_to_foreground=True)).strip()
            log_content("memory auto-consolidate response:\n%s", out)
            return out

        # Pin for the whole pass, not per-completion, so a gap between candidates
        # cannot be evicted into.
        from localm.inference.http_server import driving_engine
        try:
            with driving_engine(eng):
                res = synthesize_memory(complete, principal=principal, by_itself=True, owner_chats=principal is None)
            # The log gets a turn only after the hook that starts this pass.
            deferred = res.get("reason") == "nothing_new" and not (res.get("episodic") or res.get("pruned"))
        except BackgroundYield:
            deferred = True
            logger.info("memory auto-consolidate: a chat request is waiting for the "
                        "model, so this pass stopped and will run again shortly")
            return
        added = res.get("added", 0)
        updated = res.get("updated", 0)
        deleted = res.get("deleted", 0)
        proposed = res.get("proposed", 0)
        episodic = res.get("episodic", 0)
        status = res.get("status", "ok")
        warning = res.get("warning")
        log = logger.warning if status == "error" or warning else logger.info
        log(
            "memory auto-consolidate: pass complete (status=%s, added=%d, updated=%d, deleted=%d, proposed=%d, episodic=%d%s%s)",
            status, added, updated, deleted, proposed, episodic,
            f", error={res.get('error')}" if status == "error" else "",
            f", {warning}" if warning else "",
        )
    except Exception as e:
        logger.warning("memory auto-consolidate failed: %s", e)
    finally:
        import time as _time
        now = _time.time()
        _auto_stamp(now - (_auto_interval() - MEMORY_AUTO_RETRY_AFTER)
                    if deferred else now, principal)
        with _auto_lock:
            _auto_running = False


def learning_from(principal: str | None) -> str:
    """What the memory of the key *principal* learns from by itself: "logs" (all that is said to this
    server) or "saved" (the owner's saved chats, the terminal and the coder); or why it does
    not: "privacy", "recall_off", "grow_off", "not_kept" (what this key says is not kept)."""
    if not _persist_enabled():
        return "privacy"
    from localm.audit import memory_learns
    if not memory_learns():
        return "grow_off" if _recall_enabled() else "recall_off"
    if not _only_chats_are_kept():
        return "logs"
    return "saved" if principal is None else "not_kept"


# What the log last said a memory learns from, by its file.
_LEARNING_LOGGED: dict[str, str] = {}


def _begin_to_read(principal: str | None) -> None:
    """Keep for the memory of *principal* from when on the session logs are read."""
    if not _persist_enabled():
        return
    source = learning_from(principal)
    from localm.debuglog import logger
    from localm.memory import position
    path = _chat_path(principal)
    if _LEARNING_LOGGED.get(str(path)) != source:
        _LEARNING_LOGGED[str(path)] = source
        logger.info("memory: what is learned from by itself: %s", source)
    position.read_up_to(path, "logs", _LOADED_MS)


# The name the page gives a message.
_TURN_NAME = re.compile(r"[A-Za-z0-9._-]{1,40}\Z")


def chat_deleted(names: list) -> None:
    """The owner deleted the saved chat that held the messages *names*. Those that another
    chat holds, too, stay."""
    from localm.memory import position
    store = _chat_store(None)
    known, talks = _saved_chats(store, position.UNREAD, position.READ, position.OFF)
    gone = known.keys() & set(names) - {row[0] for _chat, *both in talks for rows in both for row in rows}
    position.note(store.path, gone, None, anew=True)


def _note_said(messages, ctx, *, at_the_end: bool = False) -> None:
    """Note for what the owner says in *messages*, by the names the page gave, where it is
    learned from: when the message comes, and once more *at_the_end* of its answer, when the
    server's log is written. Whether the memory learned by itself is said in the message
    (``learn``), as it was when it came."""
    from localm.memory import key_code
    try:
        if not at_the_end:
            _stay_silent(messages, key_code(_ctx_principal(ctx)))
        if getattr(ctx, "state", None) is not None and _ctx_key(ctx) is None \
                and ctx.state.get("client_id") != "coder" and _persist_enabled():
            _note_where(messages, ctx, at_the_end)
    except Exception as e:
        from localm.debuglog import logger
        logger.warning("memory: could not note where a message is learned from: %s", e)


def _note_where(messages, ctx, at_the_end: bool) -> None:
    from localm.inference.protocol import is_user_written
    from localm.memory import position
    if at_the_end:
        names, learned, before = ctx.state.get("said") or ((), True, None)
    else:
        last = next((m for m in reversed(messages or []) if is_user_written(m)), {})
        names, learned, before = [n for n in last.get("turns") or [] if isinstance(n, str) and
                                  _TURN_NAME.match(n)], last.get("learn") is not False, None
        known = position.noted(_chat_path(None)) if names and learned else {}
        if any(known.get(n, (0, None))[1] in (position.OFF, position.SILENT) for n in names):
            last["learn"] = False                    # the log's line holds these words, too
    state = ((position.UNREAD if learned else position.OFF) if _only_chats_are_kept()
             else position.LOGGED if learned else position.SILENT)
    if names and state != before:
        names = position.note(_chat_path(None), names, state, anew=at_the_end)
    if not at_the_end:
        ctx.state["said"] = (names, learned, state)


def _maybe_auto_consolidate(principal: str | None = None) -> None:
    """Best-effort trigger for the debounced background consolidation. Cheap when
    not due (a timestamp compare under a lock); spawns at most one daemon thread.
    Gated on config + privacy + model-loaded so it never runs a write the mode
    forbids and never blocks the turn."""
    global _auto_running
    try:
        from localm.config import load_config
        cfg = load_config()
        if not cfg.get("memory_auto_consolidate", True):
            return
        if not cfg.get("memory_enabled", True):
            return
    except Exception as e:
        # Config unreadable: stay disabled this turn, and log why, so a persistently
        # broken config is not an invisible "consolidation never runs".
        from localm.debuglog import logger
        logger.debug("memory auto-consolidate: config read failed, skipping this "
                     "turn: %s", e)
        return
    if not _persist_enabled():
        return                                # privacy: no new traces
    if not getattr(_live_engine(), "loaded", False):
        # This outlet only fires after a completed chat turn, so no loaded engine here
        # means memory is fully off, or a swap landed between generation and this
        # point. Logged rather than skipped silently.
        from localm.debuglog import logger
        logger.debug("memory auto-consolidate: no engine currently loaded, "
                     "skipping this turn")
        return                                # no model to distil with
    import time as _time
    interval = _auto_interval()
    now = _time.time()
    with _auto_lock:
        if _auto_running or _stop.is_set():
            return
        if now - _auto_last_run(principal) < interval:
            return
        _auto_running = True
        # Stamp immediately so a burst of concurrent turns cannot each spawn a pass
        # before the first finishes (the finally-stamp refreshes it).
        _auto_stamp(now, principal)
    from localm.config import home_bound
    _threading.Thread(target=home_bound(lambda: _auto_consolidate_bg(principal),
                                        name="memory auto-consolidate"),
                      daemon=True).start()


# ------------------------------------------------------------------ #
#  Automatic (unattended) vector backfill                             #
# ------------------------------------------------------------------ #
# backfill_all (memory.backfill) walks EVERY namespace under the memory root to
# completion; the manual `setup-embeddings` CLI command calls it too. The
# debounced auto-consolidate pass above only backfills the ONE store for
# whichever principal just chatted, bounded to 64 records per pass
# (MemoryStore.backfill_vectors), so an unrelated namespace, or a backlog
# bigger than that bound, does not converge through that path. A record with no
# vector is invisible to the semantic gate and recall falls back to the
# importance-ordered path. This sweep needs only the EMBEDDER, not a loaded
# chat model, and runs independently of memory_auto_consolidate and of whether
# a model is currently loaded.

BACKFILL_SWEEP_MIN_INTERVAL = 3600.0  # >= 1h between full-root backfill sweeps
_sweep_lock = _threading.Lock()       # guards the marker read + in-progress flag
_sweep_running = False                 # True while a background sweep is in flight


def _sweep_marker() -> Path:
    return _memory_root() / ".backfill_sweep"


def _sweep_last_run() -> float:
    """Epoch of the last backfill sweep, persisted so the debounce survives a
    restart. 0.0 when never run or unreadable (treated as 'due')."""
    try:
        return float(_sweep_marker().read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        return 0.0


def _sweep_stamp(now: float) -> None:
    try:
        m = _sweep_marker()
        m.parent.mkdir(parents=True, exist_ok=True)
        m.write_text(str(now), encoding="utf-8")
    except OSError as e:
        # Non-fatal: a failed stamp just means the next turn may re-check sooner.
        from localm.debuglog import logger
        logger.debug("memory backfill sweep: could not stamp marker: %s", e)


def _backfill_sweep_bg() -> None:
    """Run one backfill_all pass over EVERY namespace in the background,
    mirroring _auto_consolidate_bg's shape. Never raises (a daemon thread);
    clears the in-progress flag and stamps the marker when done. A missing
    embedder is a normal, expected outcome (backfill_all(..., None) is a
    documented no-op), not an error."""
    global _sweep_running
    from localm.debuglog import logger
    try:
        if _stop.is_set():
            return
        from localm.memory.backfill import backfill_all
        res = backfill_all(_memory_root(), _embed_fn(), allowed=_fill_allowed, waiting=_embedder_waited_for,
                           later=_fill_vectors_later)
        if res["embedded"]:
            logger.info("memory backfill sweep: embedded %d record(s) across "
                        "%d namespace(s)", res["embedded"], res["namespaces"])
        if res["remaining"] or res["unreadable"]:
            logger.warning(
                "memory backfill sweep: %d record(s) still lack a vector, %d "
                "namespace(s) unreadable - will retry next sweep",
                res["remaining"], res["unreadable"])
    except Exception as e:
        logger.warning("memory backfill sweep failed: %s", e)
    finally:
        import time as _time
        _sweep_stamp(_time.time())
        with _sweep_lock:
            _sweep_running = False


def _maybe_sweep_backfill() -> None:
    """Best-effort trigger for the debounced full-root vector backfill sweep.
    Cheap when not due or nothing is pending (a local vectorless scan - no
    embedder/network touch on this thread; that stays deferred to the
    background pass, same discipline _maybe_auto_consolidate uses to keep
    engine work off the calling turn); spawns at most one daemon thread."""
    global _sweep_running
    try:
        from localm.config import load_config
        if not load_config().get("memory_enabled", True):
            return
    except Exception as e:
        from localm.debuglog import logger
        logger.debug("memory backfill sweep: config read failed, skipping "
                     "this turn: %s", e)
        return
    if not _persist_enabled():
        return                                # privacy: nothing to fill in
    import os
    import time as _time
    try:
        interval = float(os.environ.get(
            "LOCALM_MEMORY_BACKFILL_INTERVAL", BACKFILL_SWEEP_MIN_INTERVAL))
    except (TypeError, ValueError):
        interval = BACKFILL_SWEEP_MIN_INTERVAL
    now = _time.time()
    with _sweep_lock:
        if _sweep_running or _stop.is_set():
            return
        if now - _sweep_last_run() < interval:
            return
        from localm.memory.backfill import vectorless_scan
        pending, unreadable_ns = vectorless_scan(_memory_root())
        if not pending and not unreadable_ns:
            _sweep_stamp(now)         # checked and clean: don't rescan every
            return                    # turn until the interval elapses again
        _sweep_running = True
        # Stamp immediately, same burst guard as auto-consolidate above; the
        # finally-stamp in _backfill_sweep_bg refreshes it on completion.
        _sweep_stamp(now)
    from localm.config import home_bound
    _threading.Thread(target=home_bound(_backfill_sweep_bg, name="memory backfill sweep"),
                      daemon=True).start()


# ------------------------------------------------------------------ #
#  Chat hooks: recall injection (inlet) + consolidation/backfill outlet
# ------------------------------------------------------------------ #

def _recall_query(messages, *, max_chars: int = 400, max_user_turns: int = 3) -> str:
    """The recall QUERY: the most recent user message plus a short window of prior
    user turns, so an anaphoric follow-up ("yes, do that") still carries the earlier
    turn's topic. Newest-first and truncated to max_chars so the latest turn is
    never dropped. Only steers
    relevance ranking + the eligibility gate; recalled memories are neutralised before
    injection. A user-role row the client marked with an ``origin`` (a GUI web
    tool event: search results, a page read, a control note; or a prompt the
    client wrote itself, such as the compaction summarise request) is not the
    user's words and neither enters the query nor counts toward max_user_turns;
    a merged row with ``user_spans`` enters with those ranges only.
    A request holding only marked rows gets an empty query and recalls nothing."""
    from localm.inference.protocol import is_user_written, user_written_text
    texts = []
    for m in reversed(messages):
        if not is_user_written(m):
            continue
        t = user_written_text(m).strip()
        if t:
            texts.append(t)
        if len(texts) >= max_user_turns:
            break
    if not texts:
        return ""
    return "\n".join(texts)[:max_chars].strip()      # texts[0] is the newest turn


def _message_end(messages, *, max_chars: int = 400) -> str:
    """The last *max_chars* characters of the newest message the user wrote, for one that is
    longer than that, else "". ``_recall_query`` searches for its beginning."""
    from localm.inference.protocol import is_user_written, user_written_text
    newest = next((m for m in reversed(messages) if is_user_written(m)
                   and user_written_text(m).strip()), None)
    text = user_written_text(newest).strip() if newest else ""
    if len(text) <= max_chars:
        return ""
    end = text[-max_chars:]
    cut = re.search(r"\s", end[:40])
    return end[cut.end():] if cut else end


def _of_another_page(ctx) -> bool:
    """Whether the turn comes from another program's web page (``http_server.other_page``)."""
    return bool((getattr(ctx, "state", None) or {}).get("other_page"))


def _ctx_outcome(ctx) -> str:
    """The turn's terminal outcome from a chat-pipeline ctx ("success" when the
    ctx carries none, so a pipeline-less caller counts as a completed turn)."""
    outcome = getattr(ctx, "outcome", None)
    return outcome if isinstance(outcome, str) and outcome else "success"


def _memory_outlet(text, messages, ctx):
    """After a completed turn, opportunistically grow the memory in the background
    (debounced). Side-effect only: returns the text unchanged. Any failure is
    contained so it can never affect the reply. A turn whose generation failed
    (ctx.outcome "error") or that never completed ("abort") triggers nothing, nor
    does one of another program's web page."""
    if _ctx_outcome(ctx) in ("error", "abort") or _of_another_page(ctx):
        return text
    try:
        # Owner (ADMIN scope) collapses to the shared "owner" namespace, matching
        # memory_principal on the request-based paths and the recall inlet. Shared with
        # _memory_inlet via _ctx_principal, so reads and writes use one namespace.
        # A pass reads what is kept: of a private request, only a chat of the owner's that is saved.
        from localm.audit import request_chat_is_kept, request_is_privacy
        if not request_is_privacy() or request_chat_is_kept():
            _begin_to_read(_ctx_principal(ctx))
            _note_said(messages, ctx, at_the_end=True)
            _maybe_auto_consolidate(_ctx_principal(ctx))
    except Exception as e:
        from localm.debuglog import logger
        logger.debug("memory outlet skipped: %s", e)
    try:
        # A separate try/except from the consolidation trigger above: the two
        # are independent capabilities, so a failure in one must not skip the
        # other.
        _maybe_sweep_backfill()
    except Exception as e:
        from localm.debuglog import logger
        logger.debug("memory backfill sweep trigger skipped: %s", e)
    return text


def _degrade_reason(reason):
    """*reason* as the client is told it: "embedder_failed" in place of
    "no_embedder" when the configured embedding model's file is there, so it is
    installed and could not be loaded."""
    if reason != "no_embedder":
        return reason
    from localm.inference.embedder import configured_model_path
    return "embedder_failed" if configured_model_path() else reason


def _stash_memory_used(ctx, sent, diag) -> None:
    """Record, in the per-request ``ctx.state``, *sent* (WHICH memories the inlet injected,
    ``fit_facts``' list) and WHY recall degraded, so the chat route can surface a
    "used N memories" affordance + the degrade reason in a response header. Only
    metadata + the already-injected memory text is stashed (in-memory, per request,
    returned to the same authenticated user) - never written to any log; the debug
    line carries the COUNT and reason only, no memory content (privacy). Best-effort
    and side-effect free: a stash failure never affects the reply. No-op without a
    ctx (e.g. a pipeline-less test call)."""
    if ctx is None:
        return
    try:
        reason = _degrade_reason(diag.get("degrade_reason"))
        ctx.state["memory_used"] = sent
        ctx.state["memory_degrade_reason"] = reason
        from localm.debuglog import logger
        logger.debug("memory recall: injected %d record(s), degrade=%s",
                     len(sent), reason)
    except Exception as e:
        from localm.debuglog import logger
        logger.debug("memory stash skipped: %s", e)


def _note_unsaved_request(messages, ctx) -> None:
    """Record in ``ctx.state["memory_saved"]`` (status "off") that the latest user
    message asked to remember something while memory is off (privacy mode or the
    memory switch), so the reply says nothing was saved. Stores nothing."""
    if ctx is None:
        return
    try:
        from localm.memory import asked, explicit_facts
        text = _last_own_text(messages)
        facts = explicit_facts(text)
        if not facts and ctx.state.get("client_id") == "chat":
            piece = asked.loose_piece(text)
            facts = [piece] if piece else [""] if asked.refers_back(text) else []
        if facts:
            ctx.state["memory_saved"] = _saved_header(facts, ["off"] * len(facts))
    except Exception as e:
        from localm.debuglog import logger
        logger.debug("memory: could not check for a remember request: %s", e)


def _add_requested_facts(principal: str | None, messages, *, again: bool = False) -> list[str]:
    """Store every fact a user row of *messages* asked to remember ("remember that
    ...") that the store does not hold yet, before the model pass, so the pass
    compares what it extracts against them. Returns the facts newly stored. With *again*, one
    that a fact said before it changed is left out. Nothing is stored in privacy mode."""
    from localm.inference.protocol import is_user_written, user_written_text
    from localm.memory import explicit_facts
    if not _persist_enabled():
        return []
    requested: list[str] = []
    for m in messages or []:
        if isinstance(m, dict) and m.get("role") == "user" and is_user_written(m):
            for fact in explicit_facts(user_written_text(m)):
                if fact not in requested:
                    requested.append(fact)
    if not requested:
        return []
    store = _chat_store(principal)
    _migrate_legacy(store)
    if again:
        from localm.memory import wordings
        said = [w.text for r in store.all() for w in wordings.earlier(r)]
        requested = [fact for fact in requested if not any(wordings.same_words(fact, text) for text in said)]
    embed_fn = _embed_fn()
    return [fact for fact in requested
            if _add_explicit_fact(store, fact, embed_fn) == "saved"]


def _add_explicit_fact(store, fact: str, embed_fn) -> str:
    """Add *fact* as a user-typed record unless the store already holds it or is at
    its cap. Returns "saved", "exists", "full", "too_long", or "failed" when it could
    not be written, so one fact's failure never hides the others. Blocking (embedder)."""
    from localm.memory import FactTooLong
    try:
        return add_user_fact(store, fact, embed_fn)[0]
    except FactTooLong:
        return "too_long"
    except Exception as e:
        from localm.debuglog import logger
        logger.warning("memory: could not store a remember request: %s", e)
        return "failed"


def add_user_fact(store, fact: str, embed_fn, *, kind: str = "semantic",
                  importance: float = 0.8) -> tuple:
    """Add *fact* as a user-typed record unless the store already holds the same
    text (case and spacing ignored) or is at its cap. Returns ``(status, record)``:
    ``("saved", the new record)``, ``("exists", the stored record)`` or
    ``("full", None)``. A stored record with the same text that a person did not
    add (synthesised, imported) becomes a user record, and the answer is
    ``("saved", that record)``. Raises FactTooLong, and stores nothing, for a new
    *fact* over MAX_TEXT_LEN. Blocking (embedder). Every place a person adds a
    fact (the chat's "remember that", ``/remember``, ``localm memory add``) goes
    through here."""
    from localm.memory import MemoryRecord
    from localm.memory import store as _store_mod
    key = _fact_key(fact)
    if len(store) < _store_mod.N_MAX and not any(_fact_key(r.text) == key for r in store.all()):
        _store_mod.check_length(fact)
        embed_fn = store.embed_ahead(embed_fn, [fact])
    with store.lock():
        store._load()
        same = next((r for r in store.all() if _fact_key(r.text) == key), None)
        if same is not None:
            if same.source == "user":
                return "exists", same
            return "saved", store.update(same.id, source="user",
                                         importance=max(same.importance, importance))
        if len(store) >= _store_mod.N_MAX:
            return "full", None
        rec = store.add(MemoryRecord(text=fact, kind=kind, source="user",
                                     importance=importance), embed_fn=embed_fn)
        return "saved", rec


def _saved_header(facts: list, statuses: list, rest: str = "") -> dict:
    """The ``memory_saved`` outcome of the remember requests *facts* with their
    *statuses*: ``{"text", "status"}`` for one fact, and for several
    ``{"status", "facts": [{"text", "status"}...]}`` with every fact in order, where
    "status" is "saved" when any of them was saved, else the first one's. A fact with
    the status "too_long" also has "chars", its length, and "limit". *rest*, the part of
    the message that belongs to the request and is in no fact, is added as
    ``"rest": {"text"}`` when there is one."""
    from localm.memory import MAX_TEXT_LEN
    each = [{"text": f, "status": s,
             **({"chars": len(f), "limit": MAX_TEXT_LEN} if s == "too_long" else {})}
            for f, s in zip(facts, statuses, strict=True)]
    out = each[0] if len(each) == 1 else {
        "status": "saved" if "saved" in statuses else statuses[0], "facts": each}
    return {**out, "rest": {"text": rest}} if rest else out


class _ClientGone(BaseException):
    """The person stopped or left while the model was asked. Not an ``Exception``, so that it is
    not taken for a model that failed."""


def _is_gone(ctx) -> bool:
    gone = getattr(ctx, "gone", None)
    return gone is not None and gone.is_set()


def _ask(ctx, prompt: str, grammar: str, announce) -> str:
    """The answer to *prompt* by the model that answers this request, thinking off. Raises
    RuntimeError when there is none that can, _ClientGone when the client left."""
    from localm.inference.backends.base import stream_stop_check
    from localm.inference.http_server import _engine_is_encoder_decoder, driving_engine
    from localm.inference.protocol import CHECKING_MEMORY_STATUS
    from localm.memory import asked
    from localm.textnorm import strip_think
    eng = ctx.state.get("engine") or _live_engine()
    if eng is None or not getattr(eng, "loaded", False):
        raise RuntimeError("no chat model is loaded")
    if _engine_is_encoder_decoder(eng) or getattr(getattr(eng, "_backend", None), "is_diffusion", False) is True:
        raise RuntimeError("this kind of model is not asked")
    if announce is not None:
        announce(CHECKING_MEMORY_STATUS)
    extra = {"grammar": grammar} if getattr(eng, "supports_grammar", False) else {}
    parts: list[str] = []
    with driving_engine(eng), stream_stop_check(lambda: _is_gone(ctx)):
        stream = eng.chat_stream([{"role": "user", "content": prompt}], max_tokens=asked.MAX_ANSWER_TOKENS,
                                 temperature=0.0, thinking=False, **extra)
        try:
            for chunk in stream:
                if _is_gone(ctx):
                    raise _ClientGone()
                parts.append(chunk)
        finally:
            close = getattr(stream, "close", None)
            if close is not None:
                close()
    return strip_think("".join(parts))


def _asked_of_the_model(messages, ctx, text: str, announce=None) -> list:
    """What the message *text* of the chat page or ``localm run`` wants remembered where the
    rules find no fact, by the judgement of the chat model: ``[fact]``, [] when nothing is asked,
    ``[""]`` when something is and it cannot be told what, or is too long. *announce*, when given,
    gets ``CHECKING_MEMORY_STATUS`` before the model is asked. A model that fails leaves the
    result to the rules: a piece without a sentence is kept whole. Blocking."""
    from localm.debuglog import logger
    from localm.inference.protocol import user_turns
    from localm.memory import asked
    back = asked.refers_back(text)
    if not back and not asked.worth_asking(text):
        return []

    def complete(prompt: str, grammar: str) -> str:
        return _ask(ctx, prompt, grammar, announce)

    try:
        if back:
            *before, turn = user_turns(messages)
            if len(turn.parts) > 1:              # sent right after a message without a reply
                said, reply = turn.parts[-2], ""
            else:
                said, reply = before[-1].text if before else "", turn.reply
            return [asked.ask_back(text, said, reply)]
        kept = asked.ask(complete, text)
        return [] if kept is None else [kept]
    except _ClientGone:
        return []
    except Exception as e:
        logger.warning("memory: the model could not say what to remember: %s", e)
        piece = asked.loose_piece(text)
        return [piece] if piece else []


def _last_own_text(messages) -> str:
    """What the person wrote in the last user message, "" when it is not theirs."""
    from localm.inference.protocol import is_user_written, user_written_text
    last = next((m for m in reversed(messages) if m.get("role") == "user"), None)
    return user_written_text(last) if last is not None and is_user_written(last) else ""


def _asks_the_model(messages, ctx) -> bool:
    """True when this turn's message is one for :func:`_asked_of_the_model`."""
    from localm.memory import asked
    if getattr(ctx, "state", None) is None or ctx.state.get("client_id") != "chat" or not (
            _recall_enabled() and _persist_enabled()):
        return False
    text = _last_own_text(messages)
    return bool(asked.refers_back(text)) or asked.worth_asking(text)


def _all_kept(turn, fact: str) -> bool:
    """True when *turn* says nothing besides *fact* and the words that ask to keep it."""
    own = " ".join(turn.text.split())
    at = own.find(fact)
    if at < 0:
        return False
    from localm.memory.explicit import only_asks
    left = f"{own[:at]} {own[at + len(fact):]}"
    return not any(ch.isalnum() for ch in left) or only_asks(left)


def _remember_explicit(messages, ctx, before_embed=None, announce=None) -> None:
    """Store the fact the latest user message asks to remember ("remember that
    ...", "merk dir ..."), without the model. The outcome goes to
    ``ctx.state["memory_saved"]`` for the response header: ``{"text", "status"}``
    with status "saved", "exists" (the same fact is already stored), "full" (the
    store is at its cap), "too_long" or "failed", or, with several facts, each one's own status
    (see _saved_header); "off" is set by the caller. Only the user's
    own words count; a user row the client marked with an ``origin`` is not
    examined. Where the rules find no fact, the chat model is asked (see _asked_of_the_model), or what
    it said is taken from ``ctx.state["memory_asked"]``. Of the model's answer
    nothing is stored when the client left.
    Blocking (embedder, model); the caller runs it off the loop. Nothing is
    stored in privacy mode. *before_embed*, when given, is called before the
    embedder is first resolved; it must not block."""
    if ctx is None or not _persist_enabled():
        return
    from localm.inference.protocol import is_user_written, user_turns, user_written_text
    from localm.memory import explicit_request
    last = next((m for m in reversed(messages) if m.get("role") == "user"), None)
    if last is None or not is_user_written(last):
        return
    facts, rest = explicit_request(user_written_text(last))
    by_model = not facts and ctx.state.get("client_id") == "chat"
    if by_model:
        facts = ctx.state.pop("memory_asked", None)
        if facts is None:
            facts = _asked_of_the_model(messages, ctx, user_written_text(last), announce)
    if not facts or by_model and _is_gone(ctx):
        return
    ctx.state["memory_saved"] = _saved_header(facts, ["failed"] * len(facts))
    if facts == [""]:
        return
    store = _chat_store(_ctx_principal(ctx))
    if before_embed is not None:
        before_embed()
    _migrate_legacy(store)
    embed_fn = _embed_fn()
    statuses = [_add_explicit_fact(store, fact, embed_fn) for fact in facts]
    ctx.state["memory_saved"] = _saved_header(facts, statuses, rest)
    if (not rest and set(statuses) <= {"saved", "exists"}
            and (not by_model or _all_kept(user_turns(messages)[-1], facts[0]))
            and all(line.strip() for line in user_written_text(last).strip().splitlines())):
        # All of the message is stored: a pass does not learn it a second time.
        from localm.memory import position
        turn = user_turns(messages)[-1]
        position.add_marks(store.path, "logs", [position.mark(turn.text, turn.reply)], _LOADED_MS)
    status = ctx.state["memory_saved"]["status"]
    from localm.debuglog import logger
    logger.debug("memory: explicit remember request handled (%s)", status)


def _memory_inlet(messages, ctx, announce=None):
    """Inject recalled memories into the system message. Off when the `memory_enabled`
    recall knob is off. In privacy mode it is off too UNLESS the user opted into
    read-only recall for chat (`memory_recall_in_privacy` + ..._chat) - and even
    then it only READS: no reinforcement, no migration, no write. Best-effort: any
    failure is logged at debug and skipped (the pipeline also isolates it).
    *announce*, when given, is called with ``DOWNLOADING_EMBEDDER_STATUS``
    before the turn's first embedder resolution that downloads the embedding
    model (storing a remember request, importing the legacy file, or the
    recall), and with ``RECALLING_MEMORY_STATUS`` just before the recall itself."""
    if ctx is not None and ctx.state.get("client_id") == "coder":
        return None
    recall_on = _recall_enabled()
    writes_ok = _persist_enabled()
    if not (recall_on and writes_ok):
        _note_unsaved_request(messages, ctx)
    if not recall_on:
        return None
    # Privacy mode: fully off unless the user opted into read-only recall for chat.
    if not writes_ok and not _recall_in_privacy("chat"):
        return None
    download_announced = []

    def before_embed() -> bool:
        """True when the next embedder resolution downloads the model. The first
        such call of the turn announces DOWNLOADING_EMBEDDER_STATUS."""
        if announce is None:
            return False
        try:
            from localm.inference.embedder import will_download_on_first_use
            from localm.inference.protocol import DOWNLOADING_EMBEDDER_STATUS
            if not will_download_on_first_use():
                return False
            if not download_announced:
                download_announced.append(True)
                announce(DOWNLOADING_EMBEDDER_STATUS)
        except Exception as e:
            from localm.debuglog import logger
            logger.debug("memory: could not announce the embedder download: %s", e)
            return False
        return True

    if writes_ok:
        try:
            _remember_explicit(messages, ctx, before_embed=before_embed, announce=announce)
        except Exception as e:
            from localm.debuglog import logger
            logger.warning("memory: could not store a remember request: %s", e)
            if ctx is not None:
                ctx.state.setdefault("memory_saved", {"text": "", "status": "failed"})
    try:
        from localm import memory as _mem
        query = _recall_query(messages)
        if not query.strip():
            return None
        from localm.inference.protocol import RECALLING_MEMORY_STATUS
        # Resolve the SAME namespace the write path and the outlet write to
        # (ADMIN/owner -> "owner"), so an owner's saved memories are recalled in
        # protected mode.
        store = _chat_store(_ctx_principal(ctx))

        if writes_ok:
            _migrate_legacy(store, before_embed=before_embed)  # migration is a write
        embed_fn = None
        if store.all():
            downloading = before_embed()
            if announce is not None and not downloading:
                announce(RECALLING_MEMORY_STATUS)
            embed_fn = _embed_fn()
            if announce is not None and downloading:
                announce(RECALLING_MEMORY_STATUS)
        diag: dict = {}
        end = _message_end(messages)
        block_records = store.recall(query, also=end, k=_mem.MAX_INJECT,
                                     embed_fn=embed_fn, reinforce=writes_ok,
                                     diagnostics=diag)
        if writes_ok and embed_fn is not None:
            model = _mem.model_of(embed_fn)
            if store.lacks_parts(model, _fill_failed.get((str(store.path), model), ())):
                _fill_vectors_later(store)
        if not block_records and not writes_ok:
            # Privacy-recall opt-in with an un-migrated store: read the legacy flat
            # file, strictly read-only (no migration, no write).
            block_records = [{"text": b}
                             for b in _legacy_bullets(store)[:_mem.MAX_INJECT]]

        def fitted(room):
            return _mem.fit_facts(block_records, [t for t in (query, end) if t], diag.get("matches"),
                                  common=diag.get("common", frozenset()), room=room)
        fit = fitted(_mem.room_for(ctx.state.get("window") if ctx is not None else None))
        # Stash what the model gets and why recall degraded BEFORE the empty-block early
        # return, so a zero-recall or degraded turn is still visible to the client.
        block: str = fit.block
        _stash_memory_used(ctx, fit.sent, diag)
        if not block:
            return None
        if ctx is not None and len(block) > _mem.SMALL_CHARS:
            ctx.state["less_memory"] = _swap_block(ctx, block, lambda: fitted(_mem.SMALL_CHARS), diag)
        from localm.textguard import compose
        for m in messages:
            if m.get("role") == "system" and isinstance(m.get("content"), str):
                m["content"] = compose(block, "\n\n", m["content"])
                return messages
        messages.insert(0, {"role": "system", "content": block})
        return messages
    except Exception as e:
        from localm.debuglog import logger
        logger.debug("memory inlet skipped: %s", e)
        return None


def _swap_block(ctx, block, smaller, diag):
    """A function of the prompt's messages that puts the block of *smaller* in the place of
    *block* and says so in the mark. False when *block* is not in them."""
    def swap(messages) -> bool:
        from localm.textguard import compose, slice_guarded
        for m in messages:
            text = m.get("content") if isinstance(m, dict) else None
            if isinstance(text, str) and (at := text.find(block)) >= 0:
                less, sent = smaller()
                m["content"] = compose(slice_guarded(text, 0, at), less,
                                       slice_guarded(text, at + len(block), len(text)))
                _stash_memory_used(ctx, sent, diag)
                return True
        return False
    return swap


async def _memory_inlet_hook(messages, ctx):
    """The REGISTERED inlet hook: runs _memory_inlet OFF the event loop.

    _memory_inlet's body is blocking, on the highest-frequency path there is (every
    chat turn): it _load()s the records JSONL AND the .vec.json embedding sidecar,
    re-_save()s both under the namespace lock when reinforcing (store.py's
    recall(reinforce=True)), and resolves the shared embedder. chat.py awaits
    run_inlet, which calls a hook INLINE (chat_pipeline.py), so a sync hook would do
    all of that ON the uvicorn event loop - multiple MB of JSON parsed and rewritten
    per turn once embeddings are on, stalling every other request.

    _embed_fn -> get_embedder can also trigger a VRAM swap, and vram.py SKIPS the
    guarded chat-model eviction when it detects it is running on the loop thread,
    because completing it there would deadlock. Off-loop, that eviction can run.

    A thin wrapper, so _memory_inlet stays sync and directly unit-testable;
    run_inlet awaits an awaitable hook.

    A recall that runs is reported through ``ctx.on_status`` as
    ``RECALLING_MEMORY_STATUS``. ``DOWNLOADING_EMBEDDER_STATUS`` is reported
    before the turn first downloads the embedding model (for a remember request,
    a legacy import or the recall).

    A turn of another program's web page neither uses nor changes the memory.
    """
    if _of_another_page(ctx):
        from localm.debuglog import logger
        logger.debug("memory: not used for a web page of another program")
        return None
    announce = None
    on_status = getattr(ctx, "on_status", None)
    if on_status is not None:
        loop = asyncio.get_running_loop()

        def announce(status: str) -> None:
            loop.call_soon_threadsafe(on_status, status)

    def first() -> bool:
        _note_said(messages, ctx)
        try:
            return _asks_the_model(messages, ctx)
        except Exception as e:
            from localm.debuglog import logger
            logger.warning("memory: could not look for a remember request: %s", e)
            return False

    if await _off_loop(first, embedder_bound=False):
        # Outside the embedder's bound: a question can wait for another chat's reply.
        async with _questions():
            ctx.state["memory_asked"] = await _off_loop(
                lambda: _asked_of_the_model(messages, ctx, _last_own_text(messages), announce), embedder_bound=False)
    return await _off_loop(lambda: _memory_inlet(messages, ctx, announce=announce))


_MAX_QUESTIONS = 4                     # at a time, so that waiting ones leave pool workers free
_question_slots: _weakref.WeakKeyDictionary = _weakref.WeakKeyDictionary()


def _questions() -> asyncio.Semaphore:
    """The bound on questions to the model at a time, one for each event loop."""
    loop = asyncio.get_running_loop()
    return _question_slots.setdefault(loop, asyncio.Semaphore(_MAX_QUESTIONS))


def register(host) -> None:
    global _HOST
    _stop.clear()
    host.track(_request_stop)
    host.mount_router(_router)
    host.register_chat_hook("inlet", _memory_inlet_hook)
    # Outlet: after each turn, grow the memory unattended (debounced, background,
    # log/full mode only). Disabling this plugin removes both hooks.
    host.register_chat_hook("outlet", _memory_outlet)
    # Stash the HOST, not host.engine()'s current return value: the engine is resolved
    # fresh via _live_engine() at every use site, so a later model switch is picked up
    # rather than pinned to whatever was loaded at register() time.
    _HOST = host
    from localm.memory.backfill import drop_sidecar_vectors
    drop_sidecar_vectors(_memory_root())
    try:
        _begin_to_read(None)
    except Exception as e:
        from localm.debuglog import logger
        logger.warning("memory: could not keep from when on it learns: %s", e)


def unregister() -> None:
    _request_stop()
