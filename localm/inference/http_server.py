# SPDX-License-Identifier: AGPL-3.0-or-later
"""
OpenAI-compatible HTTP inference server built with FastAPI + uvicorn.

Endpoints:
  GET  /health
  GET  /v1/models
  POST /v1/chat/completions  (streaming + non-streaming, multimodal-capable)

Start programmatically:
    from localm.inference.http_server import serve
    serve(engine, host="127.0.0.1", port=8642)
"""

from __future__ import annotations

import asyncio
import collections
import contextvars
import dataclasses
import functools
import hashlib
import hmac
import itertools
import json
import os
import re
import secrets
import sys
import threading
import time
import weakref
from contextlib import asynccontextmanager, contextmanager
from typing import Any, AsyncGenerator, AsyncIterator, Callable, NamedTuple, Optional

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from fastapi.security import HTTPBearer

from localm import __version__ as _LOCALM_VERSION
from localm import scopes
from localm.audit import carry_request_privacy
from localm.inference.backends.base import carry_stall_limits
from localm.bindhost import is_loopback_host as _is_loopback_host  # noqa: F401  (re-export for back-compat)
from localm.inference.backends.base import (
    AudioInputError,
    ChatTemplateMissingError,
    ContextCapacityExceededError,
    EmbedBatchTooLargeError,
    GrammarUnsupportedError,
    ImageDecodeUnavailable,
    ImageLimitError,
    AudioDecodeUnavailable,
    InvalidGrammarError,
    ModelLoadCancelled,
    PretokenizerUnsafeInputError,
    TriggerValidatorUnavailableError,
    UnsupportedInputError,
    VisionInputError,
)
from localm.inference import load_lease, residency, switch_admission
from localm.inference import load_notices
from localm.inference.load_lease import LoadBusyError
from localm.inference.compact import CompactionCache
from localm.inference.engine import Engine
from localm.inference.inference_gate import InferenceGate, exclusively, set_capacity
from localm.inference.routing_latch import RoutingLatch
from localm.inference.stop_sequences import StopFilter, apply_stop_matched
from localm.inference.tool_calling import RunWatch, ToolCallStream
from localm.inference.tool_request import ToolRequest
from localm.inference.protocol import (
    COMPACTING_STATUS, GROWING_CONTEXT_STATUS, LOADING_MODEL_STATUS, ChatChunk, ChatResponse, ChoiceDelta,
    FullChoice, Message, MtpUsage, PROCESSING_PROMPT_STATUS, REPLACING_RUNTIME_STATUS, SpeculationUsage,
    StatusText, StreamChoice, UsageInfo, WAITING_FOR_MODEL_STATUS, make_chunk_id,
    is_warn_status, status_code_of, grammar_field, repeating_field,
)

# Models whose last load failed; capability routing leaves them out of its
# candidates (see localm.inference.routing_latch).
_routing_latch = RoutingLatch()


class RouteRefused(HTTPException):
    """503 raised instead of a load capability routing chose when, measured
    again under the load lease, the model would run in a way routing must ask
    about first (``capability_routing.Fit.needs_ask``). ``fit`` is that
    measurement and ``reason`` its ``ask_reason``."""

    def __init__(self, name: str, fit) -> None:
        self.model = name
        self.fit = fit
        self.reason = fit.ask_reason()
        super().__init__(503, f"'{name}' was not loaded: {self.reason}")


class SwitchRefused(HTTPException):
    """A 503 or 404 of ``switch_engine`` that refuses a load for a reason the switch
    itself decided (the model's files are missing, a static GPU split is short of
    VRAM, the VRAM probe stays inconclusive, a backend plugin was disabled while the
    load ran). ``switch_engine`` keeps one as the model's load notice unless the load
    was capability-routed. ``momentary`` is False on one whose cause the model's
    files and settings hold (the notice is then not forgotten when another model loads).
    ``notice_code`` and ``notice_detail`` name the reason the notice shows."""

    momentary = True
    notice_code = "refused"
    notice_detail = ""


class LoadSkipped(HTTPException):
    """503 raised instead of a load that was refused because the model's last
    load failed and that failure still applies. ``skipped`` is the latch's
    record for the model."""

    def __init__(self, skipped) -> None:
        super().__init__(503, skipped.describe())
        self.skipped = skipped


# Map of display name -> Engine instance
_engines: dict[str, Engine] = {}
# Resident models capability routing loaded for a request, not ones the user
# chose. A routed load, or a reload of one of these, never unloads a model
# outside this set (switch_engine's ``routed``).
_routing_loaded: set[str] = set()
# Order of model usage (display names, MRU at the end)
_engines_lru: list[str] = []
# Display names currently mid-eviction: detached from _engines/_engines_lru
# already (so a fast-path lookup correctly sees them as gone), but the native
# free (evict_engine.unload(), an executor call the eviction loop awaits) has
# not completed yet. A concurrent switch_engine/get_engine call for THIS SAME
# name has no other way to see that a free is in flight for it: it would
# otherwise construct-and-load a brand-new engine for the name while the stale
# eviction is still running, race it, and (once the stale unload() finally
# completes) end up pinning an engine that gets freed out from under it.
# switch_engine consults this before constructing/loading *name* and refuses
# (503, honest backpressure) rather than racing it.
_evicting_names: set[str] = set()
# Default/startup model name
_default_model_name: str | None = None
# The engine the server was started with when its model is a file or folder that is
# not in the model registry, else None. Kept when another model takes its place.
_start_file_engine: Optional[Engine] = None
# Names this process has seen in the model registry (the startup model when it
# was registered, and every model a load resolved through the registry). A name
# in here that the registry no longer lists was removed, whether or not its
# file is still on disk; a startup model that was never registered (a direct
# path) is not in here and is kept while its file exists.
_registered_seen: set[str] = set()
# Active model name (most recently used/loaded)
_active_model_name: str | None = None
# The name _active_model_name held immediately before a full eviction
# (unload_all_models) cleared it. That eviction KEEPS the Engine in _engines so
# it reloads lazily, and _default_model_name is write-once at startup
# (create_app) and never updated by a model switch, so without this nothing
# would still NAME the model actually in use. Only ever consulted via
# _resolve_unnamed_model_name, AFTER _active_model_name; cleared by
# switch_engine on every successful activation, so a later eviction on a
# DIFFERENT path (idle-unload, a single-model unload) can never resolve it to a
# stale name from an unrelated, long-past eviction.
_last_active_model_name: str | None = None

# The server's SessionRecorder (audit log + transcript), published by
# create_app(). None until create_app() runs.
_session_recorder = None

# Per-model admission, display name -> InferenceGate: generations share it up
# to the model's parallel slots, loads and unloads hold it alone.
_inference_sems: dict[str, InferenceGate] = {}

# Bounds the dedicated-embedder /v1/embeddings path to ONE default-pool worker
# at a time. Not an _inference_sems entry: those follow the chat engines'
# lifecycle (popped on evict, renamed on rename). Cleared with them in
# create_app. See test_dedicated_embed_path_holds_one_pool_worker_at_a_time.
_embedder_sem: asyncio.Semaphore | None = None


def _get_embedder_sem() -> asyncio.Semaphore:
    """The dedicated-embedder semaphore, created on first use on the serving loop."""
    global _embedder_sem
    if _embedder_sem is None:
        _embedder_sem = asyncio.Semaphore(1)
    return _embedder_sem

# Backward compatibility references
_engine: Engine | None = None
_inference_sem: InferenceGate | None = None

# The server's running event loop, captured once at lifespan startup so an OFF-loop
# worker thread (notably the jobs runner, which runs on a run_in_executor thread) can
# submit a coroutine back ONTO it via asyncio.run_coroutine_threadsafe. Used to route
# a shared-engine unload through the guarded unload_one_model ON the loop, where
# get_engine and the synchronous request _pin also run - the event loop is the
# serialization point that makes eviction safe (a bare off-loop engine.unload() races
# get_engine's fast path and ignores the in-flight pin). None until a real server
# lifespan runs (a bare create_app() test app / headless import never sets it), so an
# off-loop caller detects "no loop" and degrades safely instead of racing the registry.
_server_loop: asyncio.AbstractEventLoop | None = None

# Set when the runtime has been replaced; None while nobody replaces it (runtime_exchange).
_runtime_hold: asyncio.Event | None = None
# The chat model loaded again once the runtime is replaced.
_reload_after: str | None = None
# True in the context of a request that has pinned a model; _runtime_hold does not stop it.
_answering_here: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "localm_answering_here", default=False)

# Preemptive model switching (see switch_engine). _switch_desired = most-recent
# switch request; _switch_loading = model whose load is in flight; _switch_cancel
# aborts it. Touched only on the event-loop thread inside switch_engine and its
# _switch_load helper, except the cancel event, which the loader-thread
# load-progress callback reads (threading.Event is thread-safe).
_switch_desired: Optional[str] = None
_switch_loading: Optional[str] = None
# Explicit switches are numbered in the order they are made (_switch_picks);
# _switch_claimed is the number of the newest one that passed its preflight and
# became _switch_desired.
_switch_picks = itertools.count(1)
_switch_claimed = 0
# Model names a switch_engine call is making resident right now (making room
# included), with the number of calls for each. Read by /health.
_loads_in_flight: dict[str, int] = {}
# Those of them that become the active model once they are resident.
_switches_in_flight: dict[str, int] = {}
# Per model a switch_engine call is making resident: when the oldest such call
# started (``time.monotonic()``) and the last status line it reported. Read by
# the stall watch from its own thread.
_load_started: dict[str, float] = {}
_load_stage: dict[str, str] = {}
_switch_cancel: Optional[threading.Event] = None

# Cross-install GPU/VRAM coordination (multi-instance, see localm.gpu_registry).
# None until lifespan startup populates it, and ONLY for a real, non-isolated,
# instances.advertise()'d server (app.state.instance_id set, instance_isolated
# falsy). A plain create_app() test app or an --isolated run never sets it, so it
# is invisible to sibling instances. Shape: {"instance_id", "port", "host", "scheme"}.
_gpu_coord: Optional[dict] = None

# The coder plugin's SessionManager, published as a module global (mirroring
# _gpu_coord above) so a free function like unload_one_model can ask "is any
# live coder session bound to this model" without needing app/request
# threaded through it. None until attach_gui() has added the GUI (a bare
# create_app() test app or an API-only instance never does, so this stays None
# on those). The same object as app.state.coder_sessions.
_coder_session_manager: Any = None

# The running server's HangAlarm instance (see localm.inference._hang_alarm),
# None until lifespan startup constructs one, None again once that lifespan
# shuts down, and None whenever recovery is disabled
# (LOCALM_HANG_RECOVERY=off) or the process is under pytest. Read by
# switch_engine to trigger the same seamless self-restart the loop-freeze and
# transport-death detectors use, for a GPU probe still wedged after its own
# in-request retries.
_hang_alarm_instance = None

# Hang watchdog: a monotonic heartbeat bumped every _HEARTBEAT_INTERVAL_S by
# _hang_heartbeat_loop (an async task ON the loop) and read by the off-loop
# watchdog thread + the debug request log + GET /debug/stacks. A growing (now
# - _hb_monotonic) means the single event loop has stopped making progress,
# i.e. something is blocking it - the off-loop watchdog thread compares this
# raw gap against its own multi-second threshold (hang_watchdog_threshold(),
# 10s by default).
#
# The heartbeat TASK's own startup (lifespan, below) is gated only on
# "pytest" not in sys.modules - NOT on the watchdog thread's privacy/env gate.
# It is pure in-memory bookkeeping (no I/O, nothing persisted or observable
# outside this process), so every reader below needs it regardless of which of
# them is actually active.
#
# None (not a time.monotonic() value) UNTIL THE HEARTBEAT TASK'S OWN FIRST
# TICK, and never seeded at import time: an import-time seed would make
# "now - _hb_monotonic" grow with wall-clock time across the cold-start window.
# Every reader treats None as "no reading yet".
#
# Loop stalls are measured by the tick that ran late: a tick that wakes more
# than _STALL_RECORD_MIN_S after its expected time appends the interval
# (expected wake, actual wake) to _hb_stalls. Timer wake-up jitter on a healthy
# loop is a few milliseconds, up to ~16 ms with the Windows timer resolution, so
# lateness below _STALL_RECORD_MIN_S is not recorded. 0.1 s ticks cost ten
# trivial wakeups per second.
_HEARTBEAT_INTERVAL_S = 0.1
_STALL_RECORD_MIN_S = 0.05
_LOOP_LAG_WINDOW_S = 60.0
_hb_monotonic: Optional[float] = None
_hb_stalls: collections.deque[tuple[float, float]] = collections.deque(maxlen=512)


def _loop_stall_between(start: float, end: float) -> Optional[float]:
    """Longest event-loop stall, in seconds, that overlapped the monotonic
    interval [start, end]; only the overlapping part of a stall counts. 0.0 when
    the loop kept ticking on time, None before the heartbeat's first tick.

    Includes the tick still overdue at ``end``: while the loop is blocked, the
    late tick has not run yet, so it is not in _hb_stalls. Call on the event
    loop (the heartbeat appends to _hb_stalls there)."""
    hb = _hb_monotonic
    if hb is None:
        return None
    worst = max(0.0, end - max(hb + _HEARTBEAT_INTERVAL_S, start))
    for expected, actual in tuple(_hb_stalls):
        overlap = min(actual, end) - max(expected, start)
        if overlap > worst:
            worst = overlap
    return worst


def _loop_lag_seconds() -> Optional[float]:
    """Longest event-loop stall in the last _LOOP_LAG_WINDOW_S seconds (see
    _loop_stall_between); None before the heartbeat's first tick. Reported by
    GET /debug/stacks."""
    now = time.monotonic()
    return _loop_stall_between(now - _LOOP_LAG_WINDOW_S, now)

def _default_engine_factory(name: str) -> Engine:
    from localm.config import load_registry
    from localm.model_manager import get_model_info, get_model_mmproj
    info = get_model_info(name)
    if info is None:
        raise ValueError(f"Model not found: {name}")
    m_path, m_hint = info
    mmproj = get_model_mmproj(name)
    return Engine(
        str(m_path),
        display_name=name if name in load_registry() else m_hint,
        mmproj_path=mmproj,
    )

_engine_factory = _default_engine_factory
# The --device of the engines _engine_factory builds, None without one.
_factory_device: Optional[str] = None


def _start_file_of(name: str) -> Optional[Engine]:
    """The engine this server was started with when *name* is its model, the model
    registry does not list it and its file or folder is still there; else None."""
    from pathlib import Path
    from localm.config import load_registry
    start = _start_file_engine
    if start is None or start.display_name != name or name in load_registry():
        return None
    return start if Path(str(start.model_path)).exists() else None


def _model_file(name: str):
    """The file or folder of model *name*: the registered one, or the one this server
    was started with (``_start_file_of``). None when it cannot be resolved."""
    from pathlib import Path
    from localm.model_manager import get_model_info
    info = get_model_info(name)
    if info is not None:
        return info[0]
    start = _start_file_of(name)
    return None if start is None else Path(str(start.model_path))


def _build_engine(name: str, factory) -> Engine:
    """A new unloaded engine for *name*: *factory*'s, or for the model this server was
    started with by its file (``_start_file_of``) one like the engine it started with."""
    start = _start_file_of(name)
    return factory(name) if start is None else start.anew()


def set_engine_factory(factory, *, device: Optional[str] = None) -> None:
    """Make *factory* (``name -> Engine``) build every engine this server loads
    from now on, request-time loads included. The launcher installs its own
    before the first request so the command-line --ctx, --gpu-layers, --mmproj
    and --device apply to a model loaded later over the API too; until then the
    default factory carries none of them. *device* is the --device *factory*
    builds its engines with."""
    global _engine_factory, _factory_device
    _engine_factory = factory
    _factory_device = device


def _model_file_size(name: str) -> Optional[int]:
    """Best-effort on-disk size for model *name*, or None when not
    resolvable (e.g. under pytest with no registry). Mirrors switch_engine's
    own file_size computation (residency.model_footprint_bytes) for the
    single-file-vs-directory STAT LOGIC, so the VRAM estimate this instance
    reports in its GPU status (``vram_estimate_bytes``, see _gpu_status) is
    consistent with the number switch_engine itself used to decide whether
    eviction was needed - but NOT for the empty-directory return value:
    model_footprint_bytes returns int (never None) because its caller always
    needs a numeric eviction-admission input, even a 0 one, while this function
    feeds a status field other instances treat as "how much VRAM does this
    peer hold", where a 0 is read as a REAL
    measurement (see gpu_registry.py's vram_estimate_bytes and its one
    consumer's `isinstance(e, int) and e > 0` guard). rglob() matching no
    files - an empty directory, or one whose real weights sit somewhere
    rglob does not look - means the size genuinely was not measured, so this
    returns None rather than a suspiciously-precise 0."""
    try:
        from pathlib import Path as _Path
        m_path = _model_file(name)
        if not m_path:
            return None
        p = _Path(m_path)
        if p.is_file():
            return p.stat().st_size
        if p.is_dir():
            skipped = residency.alternate_layout_files(p)
            total = sum(f.stat().st_size for f in p.rglob("*")
                        if f.is_file() and f not in skipped)
            return total if total > 0 else None
    except (OSError, TypeError, ValueError):
        return None
    return None


def _current_gpu_index() -> int:
    """The device the next GGUF load reads its VRAM from (0 when nothing
    selects one) - ``discover.resolve_load_gpu_index``, the same resolution
    ``vram_info()`` and the GGUF backend's own VRAM check use, validated
    against ``discover.last_gpu_reading()`` so it never probes."""
    try:
        from localm.config import load_config
        from localm.discover import last_gpu_reading, resolve_load_gpu_index
        return resolve_load_gpu_index(load_config(), gpus=last_gpu_reading() or [],
                                      quiet=True)
    except Exception as e:
        from localm.debuglog import logger as _dbg
        _dbg.warning("could not resolve the load GPU index, assuming device 0: %s",
                     e, exc_info=True)
        return 0


def _loaded_gpu_index(name: Optional[str]) -> Optional[int]:
    """The device loaded model *name* runs on alone (its backend's
    ``load_gpu_index``), or None when it is not loaded on one device or that
    is not recorded."""
    engine = _engines.get(name) if name else None
    idx = getattr(getattr(engine, "_backend", None), "load_gpu_index", None)
    return idx if isinstance(idx, int) and not isinstance(idx, bool) else None


def loaded_card(name: Optional[str]) -> Optional[dict]:
    """``{"index", "name"}`` of the one card loaded model *name* lies on, on a computer with
    several; None on one card, also beside graphics inside the processor, and when it is not
    recorded. ``name`` is "" when the runtime or
    the last reading numbers the cards its own way."""
    from localm.discover import _native_gpu_index_space_is_opaque, _own_numbering, last_known_gpus
    index, cards = _loaded_gpu_index(name), last_known_gpus()
    if index is None or sum(g.get("integrated") is not True for g in cards) < 2:
        return None
    card = next((g for g in cards if g.get("index") == index), {})
    other = _native_gpu_index_space_is_opaque() or any(_own_numbering(g) for g in cards)
    return {"index": index, "name": "" if other else card.get("name") or ""}


def _loaded_gpu_indices() -> Optional[list]:
    """Every GPU the loaded chat models lie on, [] when all of them lie on the CPU, or
    None when one of them does not say where it lies or none is loaded."""
    cards: set = set()
    loaded = [e for e in list(_engines.values()) if getattr(e, "loaded", False)]
    for engine in loaded:
        backend = getattr(engine, "_backend", None)
        split = getattr(backend, "applied_gpu_split", None)
        alone = getattr(backend, "load_gpu_index", None)
        placement = getattr(engine, "gpu_placement", None)
        if isinstance(placement, dict) and placement.get("gpu_layers_offloaded") == 0:
            continue
        if isinstance(split, dict):
            cards.update(d["index"] for d in split["devices"])
        elif type(alone) is int:
            cards.add(alone)
        else:
            return None
    return sorted(cards) if loaded else None


def _loaded_model_identities() -> list:
    """Every loaded chat model as ``{"name", "path", "size", "sha256"}`` for this
    instance's GPU status (``models``, see _gpu_status). ``path`` is the resolved model file or
    directory, ``size`` its byte size when it is a file, ``sha256`` the
    registry-recorded digest; each is None when unknown. Best-effort: an entry
    that cannot be resolved is listed by name alone."""
    from localm import peer_routing
    try:
        from localm.config import load_registry
        reg = load_registry()
    except Exception as e:
        from localm.debuglog import logger as _dbg
        _dbg.debug("gpu-registry: registry unreadable for model identities: %s", e)
        reg = {}
    return [{"name": name, **peer_routing.local_identity(reg, name)}
            for name, eng in list(_engines.items()) if getattr(eng, "loaded", False)]


def _gpu_status() -> Optional[dict]:
    """This instance's live coordination status, served to sibling instances on
    ``GET /v1/instances/status`` and read by the in-process VRAM-holder hint:
    ``{instance_id, pid, port, host, scheme, root_dir, model, models,
    vram_estimate_bytes, gpu_index, gpu_indices, media}``: ``gpu_index`` the card of the
    active model or the main one, ``gpu_indices`` every card the loaded models lie on (all this
    instance may load on when a model does not say where it lies, ``gpu_index`` alone when they
    lie on the CPU). None when this instance does not
    coordinate (``_gpu_coord`` unset: a plain test app or an ``--isolated`` run).

    Blocking: sizes the loaded model files and may probe the GPU driver for the
    device index, so call it off the event loop. Never raises."""
    coord = _gpu_coord
    if not coord:
        return None
    try:
        import os as _os
        from localm.vram import loaded_native_media_runtimes
        loaded = [n for n, e in list(_engines.items()) if getattr(e, "loaded", False)]
        model = _active_model_name or (loaded[0] if loaded else None)
        vram_bytes = None
        sizes = [_model_file_size(n) for n in (loaded or ([model] if model else []))]
        if sizes and all(sz is not None for sz in sizes):
            vram_bytes = int(sum(sizes) * 1.2)
        gpu_index = _loaded_gpu_index(model)
        if gpu_index is None:
            gpu_index = _current_gpu_index()
        cards = _loaded_gpu_indices()
        if cards is None:
            cards = sorted(_load_gpu_indices(gpus=[]))
        return {
            "instance_id": coord["instance_id"],
            "pid": _os.getpid(),
            "port": coord.get("port"),
            "host": coord.get("host") or "127.0.0.1",
            "scheme": coord.get("scheme") or "http",
            "root_dir": coord.get("root_dir"),
            "model": model,
            "models": _loaded_model_identities(),
            "vram_estimate_bytes": vram_bytes,
            "gpu_index": gpu_index,
            "gpu_indices": cards or [gpu_index],
            "media": loaded_native_media_runtimes(),
        }
    except Exception as e:
        from localm.debuglog import logger as _dbg
        _dbg.debug("gpu status unavailable (continuing): %s", e)
        return None


def _load_gpu_indices(gpus: Optional[list] = None) -> set:
    """Every device whose free VRAM this instance's next model load can actually
    USE - the whole configured split when one resolves to 2+ devices, else the
    GPUs llama.cpp's default split spreads a GGUF load over
    (``discover.implicit_split_gpus`` on the last reading, the devices
    ``_switch_probe_vram`` sums), else the one device ``_current_gpu_index``
    names. Never probes beyond ``resolve_gpu_split``'s own reading, which *gpus* replaces
    ([]: the configured numbers are taken unchecked, without a probe).

    NOT ``{_current_gpu_index()}``: that is an IDENTITY answer ("which one device
    is primary"), and resolve_main_gpu_index(None) returns 0 for an unconfigured
    main_gpu_index even on a box whose split spans 0 AND 1. Weighing peers
    against that single index while weighing VRAM against vram_capacity()'s
    COMBINED split total contradicts itself, and drops a sibling holding VRAM on
    this instance's own second split device, turning a cooperative unload into a
    503. This is the capacity-vs-identity distinction the raw-accessor guard in
    scripts/check_hygiene.py enforces.
    """
    try:
        from localm.config import load_config
        from localm.discover import implicit_split_gpus, llama_settings, resolve_gpu_split
        cfg = llama_settings(load_config())
        pairs = resolve_gpu_split(cfg.get("gpu_split_indices"),
                                  cfg.get("gpu_split_ratios"), gpus=gpus)
        if len(pairs) >= 2:
            return {idx for idx, _ratio in pairs}
        kept = implicit_split_gpus(cfg)
        if kept is not None:
            return {d.get("index") for d in kept}
    except Exception as e:
        from localm.debuglog import logger as _dbg
        _dbg.debug("could not resolve the configured GPU split for the "
                   "cooperative-unload peer filter (%s); using the main device "
                   "only", e)
    return {_current_gpu_index()}


def _attempt_cooperative_unload(*, needed_bytes: Optional[int] = None,
                                free_bytes: Optional[int] = None,
                                asked: Optional[set] = None) -> bool:
    """Best-effort: ask a live sibling localm instance (found live by
    ``localm.gpu_registry.list_gpu_peers``) to release its own VRAM, so this
    instance does not have to give up and 503 just because ITS OWN local
    eviction candidates are all busy. Returns True once a peer confirms it
    freed its model.

    Cooperating COSTS the sibling every model it has loaded (the peer runs its
    own ``unload_all_models``), so this is conservative about when it is worth
    it:

    - *asked* (a set of instance_ids, per load attempt) makes each peer
      answerable at most ONCE. The caller re-probes VRAM and calls back on
      success, and a peer that has already released advertises no new VRAM -
      but its entry can keep listing a model anyway (its own post-unload
      registry write is best-effort and may have failed, or it reloaded), and
      ``request_cooperative_unload`` reports success for "already_unloaded"
      too. Without this the caller's ``while True`` would keep re-asking the
      same peer forever, holding the per-model semaphore and re-probing VRAM,
      never progressing.
    - *needed_bytes*/*free_bytes* gate the yank on whether it could actually
      help: if every candidate advertises a VRAM estimate and freeing ALL of
      them still leaves this load short (a model far bigger than the card, or
      a third-party app such as ComfyUI holding the bulk of VRAM), the peers
      would lose their models for nothing and this load would 503 anyway. The
      pre-existing 503 is the honest answer; do not take the sibling down with
      us. An unknown estimate is not proof it cannot help, so it does not veto.

    Only a peer on a device THIS load can use is considered (see
    _load_gpu_indices - the whole configured split, not one index): freeing an
    unrelated card's VRAM cannot make this load fit.

    Only runs when THIS instance itself is registered for coordination
    (``_gpu_coord`` set - never for a plain test app or an ``--isolated`` run,
    so tests and isolated runs never probe or call another instance). Fully
    advisory: ANY failure (no live peer, request timeout/refusal) is logged and
    returns False - the caller's pre-existing 503 remains the unchanged
    fallback (RULE 5: a failed cooperation attempt must never become a HARDER
    failure than today's baseline, and must never be silenced)."""
    global _gpu_coord
    from localm.debuglog import logger as _dbg
    if not _gpu_coord:
        return False
    try:
        from localm import gpu_registry
    except Exception as e:
        _dbg.debug("gpu_registry unavailable, skipping cooperative unload: %s", e)
        return False
    try:
        peers = gpu_registry.list_gpu_peers(exclude_self_id=_gpu_coord.get("instance_id"))
    except Exception as e:
        _dbg.warning("gpu-registry peer lookup failed (falling back to local-only "
                     "eviction): %s", e)
        return False
    # Only a peer actually holding a model has anything to free.
    holders = [p for p in peers if p.get("model")]
    if asked is not None:
        holders = [p for p in holders if p.get("instance_id") not in asked]
    my_gpus = _load_gpu_indices()
    holders = [p for p in holders if gpu_registry.lies_on(p, my_gpus)]
    if not holders:
        return False

    if needed_bytes is not None and free_bytes is not None:
        estimates = [p.get("vram_estimate_bytes") for p in holders]
        if all(isinstance(e, int) and e > 0 for e in estimates):
            reclaimable = sum(estimates)
            if free_bytes + reclaimable < needed_bytes:
                _dbg.info(
                    "cooperative unload skipped: freeing all %d peer(s) on GPU(s) "
                    "%s would reclaim only ~%d MB on top of %d MB free, still short "
                    "of the ~%d MB this load needs - leaving their models alone",
                    len(holders), sorted(my_gpus), reclaimable // 1024 ** 2,
                    free_bytes // 1024 ** 2, needed_bytes // 1024 ** 2)
                return False

    for peer in holders:
        if asked is not None:
            asked.add(peer.get("instance_id"))
        try:
            ok = gpu_registry.request_cooperative_unload(peer)
        except Exception as e:
            _dbg.warning("cooperative-unload request to peer %s failed: %s",
                        peer.get("instance_id"), e)
            continue
        if ok:
            _dbg.info("cooperative unload: peer %s (port %s) released its model "
                      "to free VRAM for this load", peer.get("instance_id"), peer.get("port"))
            return True
        _dbg.warning("peer %s declined/failed cooperative unload", peer.get("instance_id"))
    return False


def _gpu_placement_fields(engine) -> dict:
    """{"gpu_layers_offloaded", "gpu_layers_total", "degraded"} for *engine*'s
    current load, or {} when the backend cannot report placement (no load
    yet, or a backend without a layer-count knob - see Engine.gpu_placement),
    plus the ``Engine.mmap_state`` fields (``use_mmap``, ``mmap``,
    ``mmap_from_disk``, ``mmap_note``) when the load reported them, plus
    ``adapters`` (``Engine.applied_adapters``) when LoRA adapters are applied,
    plus ``parallel_slots`` when the model answers more than one request at once.
    Merged into every switch_engine()/load-route success payload so a caller
    can tell a full GPU load from a silent CPU fallback instead of a bare
    "loaded"/"already_active" that hides it."""
    placement = getattr(engine, "gpu_placement", None)
    fields = dict(placement) if placement else {}
    mmap_state = getattr(engine, "mmap_state", None)
    if isinstance(mmap_state, dict):
        fields.update(mmap_state)
    adapters = getattr(engine, "applied_adapters", None)
    if isinstance(adapters, list) and adapters:
        fields["adapters"] = adapters
    slots = _engine_parallel_slots(engine)
    if slots > 1:
        fields["parallel_slots"] = slots
    return fields


# How many more probe attempts an inconclusive VRAM reading with nothing left
# to evict gets in switch_engine, and the pause between them, before the load
# is refused with a 503.
_INCONCLUSIVE_LOAD_RETRIES = 2
_INCONCLUSIVE_LOAD_RETRY_DELAY = 1.5

# How long a load that is not an explicit switch waits for a busy resident
# model to finish its requests, so that model can be evicted instead of the new
# one loading beside it on whatever VRAM is left.
_BUSY_VICTIM_IDLE_WAIT_S = 30.0

# Status for a load that goes ahead beside resident models because none could be
# evicted for it (``pinned_models``, or a model still busy): the load then takes
# whatever VRAM is left and the rest runs on the CPU.
LOADING_BESIDE_STATUS = ("Loading '{model}' beside {resident}, which could not be "
                         "unloaded: not enough GPU memory is free, so part of it "
                         "will run on the CPU (slower)...")


# Status while capability routing loads another model for one request.
LOADING_ROUTED_STATUS = "Loading '{model}' for this request: '{current}' lacks {needs}..."


def loading_routed_status(model: str, current: Optional[str], needs: list[str]) -> StatusText:
    """LOADING_ROUTED_STATUS for routing loading *model* because *current*
    lacks *needs* (capability names), as a StatusText with code
    ``loading_routed`` and args ``model``, ``current``, ``needs`` (the words)
    and ``caps`` (the names)."""
    words = {"vision": "image input", "audio_input": "audio input",
             "tool_use": "tool calls", "context_length": "a long enough context window"}
    args = {"model": model, "current": current or "",
            "needs": ", ".join(words.get(n, n) for n in needs) or "what this request needs",
            "caps": ",".join(needs)}
    return StatusText(LOADING_ROUTED_STATUS.format(**args), "loading_routed", args)


def loading_beside_status(model: str, resident: list[str]) -> StatusText:
    """LOADING_BESIDE_STATUS for *model* loading beside the *resident* models,
    as a StatusText with code ``loading_beside`` and args ``model`` and
    ``resident`` (the quoted names, comma separated)."""
    args = {"model": model, "resident": ", ".join(f"'{n}'" for n in resident)}
    return StatusText(LOADING_BESIDE_STATUS.format(**args), "loading_beside", args)


# How often that wait checks whether a busy native media runtime's job ended.
_BUSY_MEDIA_POLL_S = 0.25

# How much longer _switch_free_victim waits for an evicted model's VRAM when
# the first wait_for_vram_release saw no release.
_VICTIM_RELEASE_EXTRA_WAIT_S = 25.0


async def _refuse_non_chat_model(name: str, registry: dict | None = None, *,
                                 allow_embedding: bool = False) -> None:
    """Raise HTTPException 422 when *name* is a registered entry the chat engine
    can never load (a vision projector, an image or video component, a
    text-to-speech model, an embedding model, a reranker, a media text encoder,
    an unknown-typed file no backend runs). Runs before any eviction or
    cancellation, so the resident model stays loaded. The check of an
    unknown-typed or embedding-typed entry reads the file system on a worker
    thread. *registry* defaults to the current registry. *allow_embedding*
    admits an embedding-typed entry (/v1/embeddings loading a Hugging Face
    embedding folder)."""
    from localm.model_manager.registry import chat_load_refusal_off_loop
    if registry is None:
        from localm.config import load_registry
        registry = load_registry()
    msg = await chat_load_refusal_off_loop(name, registry, allow_embedding=allow_embedding)
    if msg is not None:
        raise HTTPException(422, msg)


class _FirstPassReading:
    """The GPU reading switch_engine's first admission pass takes, shared with
    the GGUF load that pass admits.

    ``state`` is a ``discover.new_shared_gpu_reading()`` (None once closed);
    ``mark`` is ``engine.load_lock_mark()`` when it was opened, or None when a
    GPU probe was already running then (a reading joined from it can predate
    the mark)."""

    def __init__(self, state: Optional[dict], mark: Optional[int]) -> None:
        self.state = state
        self.mark = mark

    @classmethod
    def open(cls) -> _FirstPassReading:
        """A new, empty reading marked with the load lock's current mark. The
        mark is read before the in-flight check."""
        from localm import discover
        from localm.inference.engine import load_lock_mark
        mark = load_lock_mark()
        if discover.gpu_probe_in_flight():
            mark = None
        return cls(discover.new_shared_gpu_reading(), mark)

    def close(self) -> None:
        """Stop sharing: later calls under it read the GPUs again."""
        self.state = None

    @staticmethod
    async def run(loop, reading: Optional[_FirstPassReading], fn):
        """``fn()`` in an executor, under *reading*'s shared GPU reading when
        *reading* is given and open (``discover.using_shared_gpu_reading``)."""
        from localm import discover
        state = reading.state if reading is not None else None
        if state is None:
            return await loop.run_in_executor(None, fn)
        return await loop.run_in_executor(
            None, discover.using_shared_gpu_reading, state, fn)


def _load_for_switch(engine, reading: Optional[_FirstPassReading]) -> None:
    """``engine.load()`` for switch_engine, on an executor thread. A GGUF
    load's after-load VRAM line is printed after it returns
    (``gguf.vram_report_after_return``).

    When *reading* holds a reading and no thread has taken the engine's
    ``_LOAD_LOCK`` since *reading* was opened, the load runs under that
    reading, so its sizing reads the GPUs no further. The check and the load
    hold ``_LOAD_LOCK`` (re-entered by ``Engine.load``), so no other load can
    start between them. See
    test_a_load_that_waited_for_another_load_reads_the_gpus_again."""
    from localm import discover
    from localm.inference import engine as engine_mod
    from localm.inference.backends.gguf import vram_report_after_return

    # The last point before the native load: a stop that began since the
    # checks on the event loop ends the load here.
    _refuse_while_stopping()
    with vram_report_after_return():
        if (reading is None or reading.mark is None
                or not discover.shared_gpu_reading_taken(reading.state)):
            engine.load()
            return
        lock = engine_mod._LOAD_LOCK
        with load_lease.bounded(lock, what=f"loading {getattr(engine, 'display_name', 'a model')}"):
            fresh = getattr(lock, "generation", None) == reading.mark + 1
            discover.using_shared_gpu_reading(
                reading.state if fresh else None, engine.load)


async def switch_engine(name: str, make_engine, *, on_active=None, preempt: bool = True,
                        force: bool = False, activate: bool = True,
                        skip_if_latched: bool = False, routed: bool = False,
                        on_status: Optional[Callable[[str], None]] = None,
                        allow_embedding: bool = False,
                        reserve_ctx: Optional[int] = None,
                        keep_others: bool = False, own_pins: int = 0,
                        claim: bool = False, ram_ok: bool = False,
                        spare_busy: bool = False) -> dict:
    """Make model *name* resident and, with *activate*, the active model.
    An embedding-typed *name* (an embedding model, a reranker, a media text
    encoder) is refused with a 422 unless *allow_embedding*.

    *make_engine*, when not None, becomes the engine factory used to build an
    engine for a name not registered in ``_engines``. *on_active* is called
    with *name* when it becomes the active model. *preempt* marks an explicit
    user switch: it supersedes an earlier explicit switch that is still
    loading, and asks before evicting a busy resident model or loading
    degraded. *force* skips those confirmations and cancels the busy model's
    generations before evicting it. With *activate* False the model
    becomes active only when nothing else would answer an unnamed request.
    With *skip_if_latched* (a load that capability routing chose, not one the
    user asked for) a model that is not resident is not loaded when its last
    load failed and that failure still applies once the model's semaphore is
    held; ``LoadSkipped`` is raised instead. With *routed* (a load capability routing
    chose) and for any reload of a model in ``_routing_loaded``, only models in
    ``_routing_loaded`` may be unloaded to make room, and when the load, measured
    again under the lease, would need the user's yes (``Fit.needs_ask``),
    ``RouteRefused`` is raised before anything loads; a routed load that loads
    or reuses a model no user chose adds it to ``_routing_loaded``; such a call
    never unloads another model to reload a resident *name* for a better
    placement. An explicit switch (*preempt*) and *claim* (a request that names
    *name* and makes it active) remove *name* from it, again once its semaphore
    is held. *on_status*, when given, is called
    on the event loop thread with ``WAITING_FOR_MODEL_STATUS`` while the load
    waits for a busy model to finish and with ``LOADING_MODEL_STATUS`` when it
    goes on.

    With *spare_busy*, no model answering a request when the load is sized is
    unloaded or waited for to make room; the load goes ahead beside it.

    Before a load is sized, this process's idle native media runtimes are
    stopped (``_switch_free_own_media``). A load that is not an explicit switch
    waits up to ``_BUSY_VICTIM_IDLE_WAIT_S`` for a busy resident model that
    stands in its way to go idle, then evicts it
    (``_switch_wait_for_busy_victim``), and as long again for a media runtime
    that is running a job (``_switch_wait_for_busy_media``). A resident model left partly on the CPU
    by an earlier load is reloaded instead of reused, once, when a model that
    held the VRAM it lacked is idle or gone (``_placement_heal_due``) and a
    fresh VRAM reading is conclusive; an explicit switch reuses it as it is.
    During that reload an unnamed request still resolves to it. With
    *reserve_ctx*, a resident model whose context window is smaller and that
    no request other than the caller's own *own_pins* holds
    (``_context_grow_due``) is reloaded the same way with that window reserved
    (``Engine.reserve_context``), and *on_status* gets
    ``GROWING_CONTEXT_STATUS``; when its files cannot be resolved it is used
    as loaded.

    The ``unload_for_room`` setting decides whether other models are unloaded
    to make room (``_switch_unload_policy_step``): "always" unloads this
    instance's idle models without asking, "ask" asks an explicit switch
    first, "never" loads beside them with the VRAM that is left (an explicit
    switch that does not fit is offered the choice). *keep_others* loads
    beside the other models for this call, whatever the setting. Another
    localm instance's model is unloaded only for an explicit switch the user
    confirmed.

    Returns a dict whose ``status`` is one of:

    - ``already_active``: *name* was already loaded; merged with
      ``_gpu_placement_fields``.
    - ``loaded``: *name* was loaded by this call; merged with
      ``_gpu_placement_fields``.
    - ``superseded``: a newer explicit switch, named in ``by``, replaced this one.
    - ``cancelled``: the load was cancelled for another ``reason``.
    - ``confirm_required``: an explicit switch without *force* would have to
      evict a model still in use, or load below the whole-model VRAM
      estimate; ``detail`` says which. When the free VRAM expected after
      evicting every evictable model and freeing the shared embedding,
      reranker and speech models can be estimated and is too small, this is
      returned before anything is evicted or freed.

    When the call ends without loading *name* after evicting the active
    model, that model becomes ``_last_active_model_name``
    (``_remember_evicted_active``).

    Raises 404 when *name* is not registered or its files are not found (for a
    registered model a ``SwitchRefused``, an HTTPException recorded as the model's
    load notice unless *routed*), and 503 when a static split device is short of VRAM, the VRAM probe
    stays inconclusive, *name* is still being freed by another request, or the
    backend fails to load it. ``LoadSkipped`` (a 503) is raised for
    *skip_if_latched*.

    From its first VRAM reading until its load has returned or failed the call
    holds the GPU load lease (``localm.inference.load_lease``), so another
    localm process reads free VRAM only after this load allocated it; a lease
    still held elsewhere after ``load_lease.LOAD_WAIT_TIMEOUT_S`` raises
    ``LoadBusyError`` (a 503 with Retry-After).

    Loads of one model are serialized by its ``_inference_sems`` semaphore.
    The admission decisions come from ``localm.inference.switch_admission``;
    the ``_switch_*`` helpers below perform the effects.
    """
    lease = _SwitchLease(name)
    _loads_in_flight[name] = _loads_in_flight.get(name, 0) + 1
    if activate and not routed:
        _switches_in_flight[name] = _switches_in_flight.get(name, 0) + 1
    _load_started.setdefault(name, time.monotonic())

    caller_status = on_status

    def _note_stage(status: str) -> None:
        _load_stage[name] = str(status)
        if caller_status is not None:
            caller_status(status)
    try:
        global _reload_after
        result = await _switch_engine_leased(
            name, make_engine, lease, on_active=on_active, preempt=preempt,
            force=force, activate=activate, skip_if_latched=skip_if_latched, routed=routed,
            on_status=_note_stage, allow_embedding=allow_embedding,
            reserve_ctx=reserve_ctx, keep_others=keep_others, own_pins=own_pins,
            claim=claim, ram_ok=ram_ok, spare_busy=spare_busy)
        if (preempt and _runtime_hold is not None
                and result.get("status") in ("loaded", "already_active")):
            _reload_after = name
    except SwitchRefused as exc:
        if not routed:
            from localm.inference.backends.base import ModelRefusedError
            refused = ModelRefusedError(str(exc.detail), detail=exc.notice_detail)
            refused.notice_code = exc.notice_code
            load_notices.record_now(name, refused, momentary=exc.momentary)
        raise
    finally:
        _forget_routing_reading()
        if activate and not routed:
            switches = _switches_in_flight.pop(name, 1) - 1
            if switches > 0:
                _switches_in_flight[name] = switches
        left = _loads_in_flight.get(name, 1) - 1
        if left > 0:
            _loads_in_flight[name] = left
        else:
            _loads_in_flight.pop(name, None)
            _load_started.pop(name, None)
            _load_stage.pop(name, None)
        await lease.drop(asyncio.get_running_loop())
    status = result.get("status")
    if activate and not routed and (status == "loaded" or (preempt and status == "already_active")):
        from localm.model_manager.start_model import note_loaded
        await asyncio.get_running_loop().run_in_executor(None, note_loaded, name)
    return result


def stall_server_activity(jobs=None) -> dict:
    """What this server is working on, for a stall record: ``loads`` (model,
    seconds running, last status line), ``jobs`` (running jobs: kind, phase,
    pct; never a label or detail, which can carry what the user typed), ``engines`` (each loaded model and whether it has
    requests in flight) and ``requests`` (``METHOD /path`` and age in seconds
    of every request in flight). *jobs* is the ``JobManager``. Read from the
    stall watch's thread; no request body, query string or chat text."""
    now = time.monotonic()
    out: dict = {
        "loads": [{"model": n, "running_s": round(now - _load_started.get(n, now), 1),
                   "stage": _load_stage.get(n)} for n in list(_loads_in_flight)],
        "engines": {n: ("serving a request" if _has_requests_in_flight(e) else "idle")
                    for n, e in list(_engines.items()) if e.loaded},
    }
    if jobs is not None:
        out["jobs"] = [{k: j.get(k) for k in ("kind", "phase", "pct")}
                       for j in jobs.snapshot() if j.get("status") == "running"]
    from localm.inference import _hang_alarm
    entries, _ = _hang_alarm._TRACKER.observe()
    out["requests"] = [{"label": label, "age_s": round(age, 1)}
                       for age, label in sorted(entries, reverse=True)]
    return out


def loading_model_name() -> Optional[str]:
    """A model a ``switch_engine`` call is making resident right now, the most
    recently started one, or None."""
    names = list(_loads_in_flight)
    return names[-1] if names else None


class _SwitchLease:
    """The GPU load lease one ``switch_engine`` call holds from its first VRAM
    reading until its load has returned or failed."""

    def __init__(self, name: str) -> None:
        self.name = name
        self.keys: Optional[tuple] = None

    async def take(self, loop, *, timeout: Optional[float] = None) -> None:
        """Take the lease of the current config's keys, once, waiting at most
        *timeout* seconds (default ``load_lease.LOAD_WAIT_TIMEOUT_S``); raises
        ``LoadBusyError`` past it. A take whose caller is cancelled while it
        waits releases the lease once the wait ends."""
        if self.keys is not None:
            return
        purpose = f"loading {self.name}"
        fut = loop.run_in_executor(
            None, lambda: load_lease.acquire(load_lease.lease_keys(), purpose=purpose,
                                             timeout=timeout))
        try:
            self.keys = await asyncio.shield(fut)
        except asyncio.CancelledError:
            fut.add_done_callback(_release_late_lease)
            raise

    async def try_take(self, loop) -> bool:
        """``take`` with a single attempt; False when another process holds
        the lease."""
        try:
            await self.take(loop, timeout=0)
        except LoadBusyError:
            return False
        return True

    async def drop(self, loop) -> None:
        """Release the lease when it was taken."""
        keys, self.keys = self.keys, None
        if keys:
            await loop.run_in_executor(None, load_lease.release, keys)


def _release_late_lease(fut) -> None:
    """Release the keys an abandoned ``_SwitchLease.take`` acquired."""
    if fut.cancelled() or fut.exception() is not None:
        return
    load_lease.release(fut.result())


def _stopping() -> bool:
    """Whether this process is stopping, restarting or ending (see
    ``_refuse_while_stopping``)."""
    from localm.vram import MEDIA_CLOSING, PROCESS_ENDING
    return MEDIA_CLOSING.is_set() or PROCESS_ENDING.is_set()


def _refuse_while_stopping() -> None:
    """Raise a 503 when this process is stopping or restarting (``MEDIA_CLOSING``,
    set first by ``held.end_private_runs`` in the stop and restart sequences).
    From then on no model load, reload, context growth or placement upgrade
    starts: the sequence unloads every engine, and a load it did not ask for
    would take the VRAM the unload just freed and hold the exit up."""
    if _stopping():
        raise HTTPException(503, "localm is stopping; no model is loaded.")


def _load_failure_http(name: str, exc: BaseException, fingerprint: Optional[str]) -> HTTPException:
    """Record *exc* as the failed load of *name* in ``_routing_latch`` and return the
    503 that tells the caller; the one mapping for a load or a preflight that raised."""
    _routing_latch.record_failure(name, exc, fingerprint=fingerprint)
    return HTTPException(503, f"Failed to load '{name}': {exc}")


def _in_routed_scope(routed: bool, fn):
    """*fn* as a callable that runs inside ``load_notices.routed_scope(routed)`` on
    whichever thread calls it."""
    def run(*args, **kwargs):
        with load_notices.routed_scope(routed):
            return fn(*args, **kwargs)
    return run


async def _switch_require_card(loop, engine) -> None:
    """Raise HTTPException 409 when *engine* needs a chosen graphics card and none is there
    (``Engine.require_card``). An engine without that method is skipped."""
    from localm.inference.backends.base import ChosenCardMissingError
    require = getattr(engine, "require_card", None)
    if not callable(require):
        return
    try:
        await loop.run_in_executor(None, require)
    except ChosenCardMissingError as exc:
        raise HTTPException(409, str(exc)) from exc


async def _switch_preflight(loop, name: str, engine, *, record: bool = True,
                            routed: bool = False) -> None:
    """Run ``engine.preflight()`` on an executor thread: the refusals decided from
    the model's files and the config alone. A refusal (``RuntimeError`` or
    ``OSError``) is recorded as a failed load and raised as the 503 a failed load
    raises. With *record* False (a model that is loaded already) any exception is
    raised as that 503 and recorded nowhere. An engine without ``preflight`` is
    skipped. A chosen graphics card that is missing (``Engine.require_card``) is
    refused first with a 409 and recorded nowhere. Reads no VRAM and takes no lease,
    so nothing is evicted, cancelled or held for a refused model."""
    await _switch_require_card(loop, engine)
    run = getattr(engine, "preflight", None)
    if not callable(run):
        return
    fingerprint = await loop.run_in_executor(None, _routing_latch.fingerprint, name) if record else None
    try:
        await loop.run_in_executor(None, carry_request_privacy(_in_routed_scope(routed, run)))
    except (ModelLoadCancelled, LoadBusyError, HTTPException):
        raise
    except (RuntimeError, OSError) as exc:
        if not record:
            raise HTTPException(503, f"Failed to load '{name}': {exc}") from exc
        raise _load_failure_http(name, exc, fingerprint) from exc
    except Exception as exc:
        if not record:
            raise HTTPException(503, f"Failed to load '{name}': {type(exc).__name__}: {exc}") from exc
        _routing_latch.record_failure(name, f"{type(exc).__name__}: {exc}",
                                      fingerprint=fingerprint)
        raise


async def _switch_preflight_first(name: str, factory, *, routed: bool = False,
                                  skip_if_latched: bool = False):
    """Preflight of *name* before this switch claims anything: no cancel of another
    switch, no stop of media runtimes, no GPU lease. Returns ``(engine, fingerprint)``:
    the engine it built for the check and the load fingerprint it was built under
    (``(None, None)`` when the model is loaded already, a resident engine was
    checked, or the model is not registered), so the load does not build a second
    one. An engine that cannot be built is recorded as a failed load and raised as
    the 503 a failed load raises. With *skip_if_latched*, a model routing's latch
    still skips raises ``LoadSkipped`` before anything else. *routed* marks the engine as loaded for
    capability routing, not by the user's choice."""
    loop = asyncio.get_running_loop()
    resident = _engines.get(name)
    if resident is not None and _is_reusable(resident):
        return None, None
    if skip_if_latched and _routing_latch.failure(name) is not None:
        latched = await loop.run_in_executor(None, _routing_latch.skipped, [name])
        if name in latched:
            raise LoadSkipped(latched[name])
    if resident is not None:
        await _switch_preflight(loop, name, resident, routed=routed)
        return None, None
    from localm.config import load_registry
    if await loop.run_in_executor(None, _model_file, name) is None:
        registry = await loop.run_in_executor(None, load_registry)
        if registry:
            raise _missing_files_refusal(name, registry)
        return None, None
    fingerprint = await loop.run_in_executor(None, _routing_latch.fingerprint, name)
    try:
        built = await loop.run_in_executor(None, _build_engine, name, factory)
    except HTTPException:
        raise
    except Exception as exc:
        if not routed:
            load_notices.record_now(name, exc)
        raise _load_failure_http(name, exc, fingerprint) from exc
    await _switch_preflight(loop, name, built, routed=routed)
    return built, fingerprint


def _missing_files_refusal(name: str, registry: dict) -> HTTPException:
    """The 404 for *name* whose files cannot be resolved while *registry* is not
    empty: a ``SwitchRefused`` (kept as the model's load notice) for a registered name,
    a plain ``HTTPException`` for any other."""
    exc = (SwitchRefused if name in registry else HTTPException)(
        404, f"Model files not found: {name}")
    if isinstance(exc, SwitchRefused):
        exc.momentary = False
        exc.notice_code = "files_missing"
    return exc


async def _switch_reload_allowed(loop, name: str, resident) -> bool:
    """True when *resident*, a loaded model about to be unloaded to reload it, passes
    ``preflight`` again. A refusal (a setting or file changed since it loaded) keeps
    the model as loaded: it is logged and False is returned."""
    try:
        await _switch_preflight(loop, name, resident, record=False)
    except HTTPException as exc:
        from localm.debuglog import logger as _dbg
        _dbg.info("switch_engine: not reloading '%s', it is used as loaded: %s", name, exc.detail)
        return False
    return True


async def _switch_engine_leased(name: str, make_engine, lease: _SwitchLease, *,
                                on_active=None, preempt: bool = True,
                                force: bool = False, activate: bool = True,
                                skip_if_latched: bool = False, routed: bool = False,
                                on_status: Optional[Callable[[str], None]] = None,
                                allow_embedding: bool = False,
                                reserve_ctx: Optional[int] = None,
                                keep_others: bool = False, own_pins: int = 0,
                                claim: bool = False, ram_ok: bool = False,
                                spare_busy: bool = False) -> dict:
    """``switch_engine``'s body; takes *lease* before its first VRAM reading."""
    global _engine_factory, _switch_desired, _switch_claimed

    pick = next(_switch_picks) if preempt else 0
    _refuse_while_stopping()
    await _refuse_non_chat_model(name, allow_embedding=allow_embedding)

    pre_built, pre_fingerprint = await _switch_preflight_first(
        name, make_engine if make_engine is not None else _engine_factory,
        routed=routed and not preempt, skip_if_latched=skip_if_latched)

    if preempt:
        if pick > _switch_claimed:
            _switch_claimed = pick
            _switch_desired = name
            if _switch_cancel is not None and _switch_loading != name:
                _switch_cancel.set()
        elif _switch_desired != name:
            return _superseded_result(name)
        _routing_loaded.discard(name)

    if make_engine is not None:
        _engine_factory = make_engine

    sem = _inference_sems.setdefault(name, InferenceGate())

    loop = asyncio.get_running_loop()
    async with exclusively(sem):
        _refuse_while_stopping()
        if preempt and _switch_desired != name:
            return {"status": "superseded", "model": name, "by": _switch_desired}
        if preempt or claim:
            _routing_loaded.discard(name)
        if pre_built is not None and pre_fingerprint != await loop.run_in_executor(
                None, _routing_latch.fingerprint, name):
            pre_built = None

        users_resident = (_is_reusable(_engines.get(name))
                          and name not in _routing_loaded)
        restricted = not preempt and (routed or name in _routing_loaded)
        guarded = (not preempt and not users_resident
                   and (routed or (reserve_ctx is not None and name in _routing_loaded)))
        newly_routed = routed and not preempt and not _is_reusable(_engines.get(name))

        healing = None
        was_active = False
        heal_budget = heal_probe = None
        resident = _engines.get(name)
        moving = _is_reusable(resident) and _cards_moved(resident, own_pins)
        if resident is not None and moving:
            await _switch_require_card(loop, resident)
        if resident is not None and moving and await lease.try_take(loop):
            allowed = await _switch_reload_allowed(loop, name, resident)
            try:
                heal_budget = await loop.run_in_executor(None, _switch_load_budget, name)
            except HTTPException as exc:
                from localm.debuglog import logger as _dbg
                _dbg.info("switch_engine: not moving '%s' to the chosen graphics cards, it is used as "
                          "loaded: %s", name, exc.detail)
                allowed = False
            if not allowed:
                from localm import card_use
                resident.move_refused = card_use.choice()      # not tried again for this choice
            elif heal_budget is not None:
                heal_budget = await _switch_with_backend_need(loop, heal_budget, resident)
                heal_probe = await _switch_probe_vram(loop, heal_budget)
            if (allowed and _engines.get(name) is resident and _is_reusable(resident)
                    and _cards_moved(resident, own_pins) and (own_pins or residency.begin_unload(resident))):
                if reserve_ctx is not None and _context_grow_due(resident, reserve_ctx, own_pins):
                    resident.reserve_context(reserve_ctx)
                healing = resident
                was_active = _switch_detach_victim(name, resident, activate=False,
                                                   keep_sem=True)
        moving = healing is not None
        if not moving:
            heal_budget = heal_probe = None
        growing = (not moving and reserve_ctx is not None and _is_reusable(resident)
                   and _context_grow_due(resident, reserve_ctx, own_pins))
        previous_reserve = getattr(resident, "ctx_reserve", 0)
        if growing:
            try:
                heal_budget = await loop.run_in_executor(None, _switch_load_budget, name)
            except HTTPException as exc:
                from localm.debuglog import logger as _dbg
                _dbg.info("switch_engine: not reloading '%s' with a larger context "
                          "window, it is used as loaded: %s", name, exc.detail)
                growing = False
        if growing and resident is not None and reserve_ctx is not None:
            if on_status is not None:
                on_status(GROWING_CONTEXT_STATUS)
            resident.reserve_context(reserve_ctx)
            if heal_budget is not None:
                try:
                    await lease.take(loop)
                except LoadBusyError:
                    resident.reserve_context(previous_reserve)
                    raise
                heal_budget = await _switch_with_backend_need(loop, heal_budget, resident)
                heal_probe = await _switch_probe_vram(loop, heal_budget)
            reload_allowed = await _switch_reload_allowed(loop, name, resident)
            if (reload_allowed and _engines.get(name) is resident and _is_reusable(resident)
                    and _context_grow_due(resident, reserve_ctx, own_pins)):
                from localm.debuglog import logger as _dbg
                _dbg.info("switch_engine: reloading '%s' with a %s-token context "
                          "window (it has %s)", name, reserve_ctx,
                          resident.context_capacity())
                healing = resident
                was_active = _switch_detach_victim(name, resident, activate=False,
                                                   keep_sem=True)
            else:
                resident.reserve_context(previous_reserve)
                growing = False
                heal_budget = heal_probe = None
        if healing is None and _is_reusable(resident):
            if not preempt and _placement_heal_due(
                    name, resident, _users_models(name) if restricted else frozenset()):
                try:
                    heal_budget = await loop.run_in_executor(
                        None, _switch_load_budget, name)
                except HTTPException as exc:
                    from localm.debuglog import logger as _dbg
                    _dbg.info("switch_engine: not reloading '%s' for a better placement, "
                              "it is used as loaded: %s", name, exc.detail)
                    _postpone_placement_recheck(resident)
            if heal_budget is not None and not await lease.try_take(loop):
                from localm.debuglog import logger as _dbg
                _dbg.info("switch_engine: not reloading '%s' for a better placement while "
                          "another load holds the GPU, it is used as loaded", name)
                _postpone_placement_recheck(resident)
                heal_budget = None
            if heal_budget is not None and not await _switch_reload_allowed(loop, name, resident):
                _postpone_placement_recheck(resident)
                heal_budget = None
            if heal_budget is not None:
                heal_budget = await _switch_with_backend_need(loop, heal_budget, resident)
                heal_probe = await _switch_probe_vram(loop, heal_budget)
                fits = (heal_probe.probe_ok and heal_probe.measurable
                        and _is_reusable(resident)
                        and await _placement_recheck_fits(
                            loop, name, resident, heal_probe, heal_budget.needed_bytes))
                if not fits:
                    _postpone_placement_recheck(resident)
                if not (fits and _engines.get(name) is resident
                        and _placement_heal_due(
                            name, resident,
                            _users_models(name) if restricted else frozenset())):
                    heal_budget = None
            if heal_budget is None and _engines.get(name) is resident and _is_reusable(resident):
                if newly_routed:
                    _routing_loaded.add(name)
                _switch_reuse_resident(name, sem, activate=activate, on_active=on_active)
                return {"status": "already_active", "model": name,
                        **_gpu_placement_fields(resident)}
            if heal_budget is not None:
                # No await since _placement_heal_due read active_requests == 0.
                healing = resident
                was_active = _switch_detach_victim(name, resident, activate=False,
                                                   keep_sem=True)

        if healing is None and skip_if_latched and _routing_latch.failure(name) is not None:
            latched = await loop.run_in_executor(None, _routing_latch.skipped, [name])
            if name in latched:
                raise LoadSkipped(latched[name])

        await _switch_free_own_media(loop, name)

        built = pre_built
        reading = None
        if healing is not None:
            budget = heal_budget
        else:
            await lease.take(loop)
            budget = await loop.run_in_executor(None, _switch_load_budget, name)
            if budget is not None and (budget.check_split_fit or budget.plugin_backend):
                sized = _engines.get(name)
                if sized is None:
                    sized = built if built is not None else await loop.run_in_executor(
                        None, _build_engine, name, _engine_factory)
                    built = sized
                _apply_requested_context(name, sized, reserve_ctx)
                reading = _FirstPassReading.open()
                budget = await _switch_with_backend_need(loop, budget, sized,
                                                         reading=reading)
        if restricted and budget is not None:
            budget = dataclasses.replace(
                budget, pinned=budget.pinned | _users_models(name))
        if spare_busy and budget is not None:
            budget = dataclasses.replace(
                budget, pinned=budget.pinned | frozenset(_busy_model_names(exclude=name)))
        prior_active = _active_model_name
        loaded = False
        try:
            attempt = switch_admission.EvictionAttempt(started=time.monotonic())
            evictions: list[VictimRelease] = []
            if healing is not None:
                release = await _switch_free_for_reload(
                    loop, name, healing,
                    heal_probe if heal_probe is not None else _UNMEASURED_PROBE,
                    heal_budget.needed_bytes if heal_budget is not None else None,
                    why="its context window is too small for a request" if growing
                    else "other graphics cards were chosen" if moving else None)
                attempt.release_wait_extended = release.extended
                evictions.append(release)
            if (healing is None or moving) and budget is not None:
                ask = await _switch_ram_gate(
                    loop, name, healing or _engines.get(name) or built, budget, preempt=preempt,
                    force=force, keep_others=keep_others, ram_ok=ram_ok, reading=reading)
                if ask is not None:
                    if preempt and _switch_desired != name:
                        return _superseded_result(name)
                    return ask
            if budget is not None:
                early = await _switch_make_room(loop, budget, preempt=preempt,
                                                force=force, activate=activate,
                                                attempt=attempt, evictions=evictions,
                                                on_status=on_status, reading=reading,
                                                keep_others=keep_others)
                if early is not None:
                    if preempt and _switch_desired != name:
                        return _superseded_result(name)
                    return early

            # *name* may itself be a victim another call detached and is still freeing.
            if name in _evicting_names:
                raise HTTPException(
                    503, f"'{name}' is currently being freed by another request; "
                    f"retry shortly.")

            if healing is not None:
                new_engine = healing
            elif name in _engines:
                new_engine = _engines[name]
            else:
                new_engine = built if built is not None else await loop.run_in_executor(
                    None, _build_engine, name, _engine_factory)
            if healing is None:
                _apply_requested_context(name, new_engine, reserve_ctx)
            if guarded and healing is None:
                fit = await loop.run_in_executor(None, _routed_load_fit, name, new_engine)
                if fit.needs_ask:
                    from localm.debuglog import logger as _dbg
                    _dbg.info("capability routing: not loading %s: %s", name,
                              fit.ask_reason())
                    raise RouteRefused(name, fit)
            _refuse_while_stopping()
            load_started = time.monotonic()
            interrupted = await _switch_load(loop, name, new_engine, preempt=preempt,
                                             reading=reading, routed=routed and not preempt)
            if interrupted is not None:
                return interrupted
            _record_load_seconds(new_engine, time.monotonic() - load_started)
            if _stopping():
                # A stop began while this load ran: the stop's unload loop may
                # have passed before this engine was registered, so free it here.
                await loop.run_in_executor(None, new_engine.unload)
                raise HTTPException(503, "localm is stopping; no model is loaded.")

            if healing is not None:
                healing.unloading = False
            backend_plugin = getattr(new_engine, "backend_plugin", None)
            if isinstance(backend_plugin, str) and backend_plugin:
                from localm.inference import backend_registry
                if not backend_registry.has_plugin(backend_plugin):
                    await loop.run_in_executor(None, new_engine.unload)
                    raise SwitchRefused(
                        503, f"'{name}' was not kept loaded: plugin "
                        f"{backend_plugin!r}, whose backend runs it, was disabled "
                        f"while it loaded.")
            if newly_routed:
                _routing_loaded.add(name)
            _switch_commit(name, new_engine, sem, activate=activate or was_active,
                           on_active=on_active)
            loaded = True
            _log_switch_placement(name, new_engine, evictions)
            _announce_load_degraded(name, new_engine, on_status)
            _record_placement_heal(name, new_engine,
                                   budget.pinned if budget is not None else frozenset(),
                                   evictions, allowed=healing is None or moving,
                                   deferred=attempt.deferred_to_backend)
            return {"status": "loaded", "model": name,
                    **_gpu_placement_fields(new_engine)}
        finally:
            if not loaded:
                _remember_evicted_active(prior_active, name)
                if name not in _engines:
                    _routing_loaded.discard(name)


def _eviction_order() -> list[str]:
    """``_engines_lru`` with the models in ``_routing_loaded`` first, each part
    least recently used first: the order eviction considers residents in."""
    lru = list(_engines_lru)
    return ([n for n in lru if n in _routing_loaded]
            + [n for n in lru if n not in _routing_loaded])


def _users_models(name: str) -> frozenset:
    """The resident models other than *name* that capability routing did not
    load (not in ``_routing_loaded``)."""
    return frozenset(n for n in list(_engines) if n != name and n not in _routing_loaded)


def _remember_evicted_active(prior: Optional[str], name: str) -> None:
    """After a switch to *name* that did not load *name*: when *prior* (the
    active model when the switch began making room) is no longer resident
    and no model is active or remembered, keep *prior* as
    ``_last_active_model_name``, the name an unnamed request resolves to,
    instead of the startup model."""
    global _last_active_model_name
    if (prior and prior != name and _active_model_name is None
            and _last_active_model_name is None and prior not in _engines):
        _last_active_model_name = prior


def mark_routing_loaded(name: str) -> None:
    """Record resident *name* in ``_routing_loaded``: loaded by capability
    routing for a request, not chosen by the user. Nothing when *name* is not
    resident or is the active model. Call on the event loop thread."""
    if _is_reusable(_engines.get(name)) and _active_model_name != name:
        _routing_loaded.add(name)


def _is_reusable(engine) -> bool:
    """Whether *engine* is a loaded resident model that is not being unloaded."""
    return (engine is not None and engine.loaded
            and getattr(engine, "unloading", False) is not True)


def _cards_moved(engine, own_pins: int = 0) -> bool:
    """``Engine.cards_moved`` of *engine*, False for one without it (another instance's model)."""
    asked = getattr(engine, "cards_moved", None)
    return callable(asked) and asked(own_pins) is True


def _switch_reuse_resident(name: str, sem, *, activate: bool, on_active) -> None:
    """Move resident *name* to the most-recently-used end of ``_engines_lru``
    and, with *activate*, make it the active model: ``_active_model_name``,
    ``_engine`` and ``_inference_sem`` point at it, ``_last_active_model_name``
    is cleared and *on_active* is called."""
    global _active_model_name, _last_active_model_name, _engine, _inference_sem
    if name in _engines_lru:
        _engines_lru.remove(name)
    _engines_lru.append(name)
    if activate:
        _active_model_name = name
        _last_active_model_name = None
        _engine = _engines[name]
        _inference_sem = sem
        if on_active is not None:
            on_active(name)


def _switch_load_budget(name: str) -> switch_admission.LoadBudget | None:
    """The VRAM budget a load of *name* has to fit, read from the model
    registry, the model's on-disk footprint and the residency settings.
    Does blocking file IO (registry and config reads, a walk over the model
    directory); an async caller runs it in an executor.

    Returns None for an empty registry (single-model or direct-path startup):
    no eviction runs then. Raises HTTPException 404 when the registry is not
    empty and *name*'s files cannot be resolved."""
    from localm.config import load_config, load_registry

    registry = load_registry()
    m_path = _model_file(name)
    file_size = 0
    if m_path is not None:
        if name in registry:
            _registered_seen.add(name)
        file_size = residency.model_footprint_bytes(m_path)
    elif registry:
        raise _missing_files_refusal(name, registry)
    if not registry:
        return None

    from localm.inference import backend_registry
    from localm.inference.backends._hf_expert_files import worth_using
    from localm.inference.engine import _is_gguf
    vram_required = residency.required_vram_bytes(file_size)
    cfg = load_config()
    return switch_admission.LoadBudget(
        name=name,
        vram_required=vram_required,
        headroom=residency.DEFAULT_HEADROOM_BYTES,
        resident_cap=residency.resident_cap(cfg),
        pinned=residency.pinned_model_names(cfg),
        check_split_fit=_is_gguf(m_path),
        plugin_backend=(m_path is not None
                        and backend_registry.backend_for(str(m_path)) is not None),
        unload_policy=switch_admission.unload_policy(cfg),
        experts_on_disk=m_path is not None and worth_using(str(m_path), 0),
        elsewhere=residency.on_other_cards(_engines) - {name},
    )


async def _switch_with_backend_need(loop, budget: switch_admission.LoadBudget,
                                    engine, *, reading: Optional[_FirstPassReading] = None
                                    ) -> switch_admission.LoadBudget:
    """*budget* with ``backend_need`` and ``min_need`` set from *engine*'s
    ``gpu_offload_needs()`` (or ``backend_need`` from its
    ``full_offload_vram_bytes()`` when it has only that), read off the event
    loop under *reading* when given, and ``backend_sized`` set for a GGUF load
    (``budget.check_split_fit``), whose figure includes the compute overhead.
    *budget* is returned unchanged when *engine* has neither method or it
    answers None. An exception from it is logged at WARNING and *budget* is
    returned unchanged."""
    needs = getattr(engine, "gpu_offload_needs", None)
    size = getattr(engine, "full_offload_vram_bytes", None)
    if not callable(needs) and not callable(size):
        return budget
    from localm.debuglog import logger as _dbg
    try:
        if callable(needs):
            answer = await _FirstPassReading.run(loop, reading, needs)
        else:
            full = await _FirstPassReading.run(loop, reading, size)
            answer = (full, full) if full else None
    except Exception as exc:
        _dbg.warning("switch_engine: could not size a full GPU offload of '%s' "
                     "(%s: %s); admitting it on the whole-model estimate",
                     budget.name, type(exc).__name__, exc)
        return budget
    if not answer or not answer[0]:
        return budget
    need, low = int(answer[0]), int(answer[1] or answer[0])
    sized = dataclasses.replace(budget, backend_need=need,
                                backend_sized=budget.check_split_fit,
                                min_need=low if low < need else None)
    mb = 1024 ** 2
    _dbg.debug("switch_engine: '%s' needs ~%s MB free for every layer and expert on "
               "the GPU, ~%s MB for every layer on the GPU; admission bar %s MB "
               "(file estimate %s MB + headroom %s MB, used only when the backend "
               "cannot size the load)", budget.name, need // mb, sized.plan_bytes // mb,
               sized.needed_bytes // mb, budget.vram_required // mb, budget.headroom // mb)
    return sized


async def _switch_make_room(loop, budget: switch_admission.LoadBudget, *,
                            preempt: bool, force: bool, activate: bool,
                            attempt: Optional[switch_admission.EvictionAttempt] = None,
                            evictions: Optional[list] = None,
                            on_status: Optional[Callable[[str], None]] = None,
                            reading: Optional[_FirstPassReading] = None,
                            keep_others: bool = False
                            ) -> Optional[dict]:
    """Run the eviction loop until ``budget.name`` may load.

    Each iteration takes a VRAM reading, asks
    ``switch_admission.decide_admission`` what it allows, and then loads,
    evicts the idle victim it named, or walks the exhaustion ladder
    (``_switch_exhaustion_ladder``). An evicted victim is detached from every
    live registry, natively unloaded, and the loop re-probes; a victim that is
    no longer registered, is being unloaded or is serving a request by then is
    skipped and the loop re-probes. The ``VictimRelease`` of each eviction is
    appended to *evictions* when given. *attempt* is the load attempt's
    ``EvictionAttempt`` (a fresh one when None). *on_status* is passed to
    ``_switch_exhaustion_ladder``. The first iteration's VRAM reading is taken
    under *reading* when given; *reading* is closed when that iteration does
    not admit the load, so every later iteration reads the GPUs again.

    Under an unload policy other than "always" for this call
    (``switch_admission.effective_unload_policy`` of ``budget.unload_policy``,
    *force* and *keep_others*), ``_switch_unload_policy_step`` decides instead
    of the eviction.

    Before each eviction for an explicit switch without *force* that VRAM
    (not the resident cap) asks for, ``_switch_confirm_before_eviction`` may
    return its ``confirm_required`` result with nothing evicted or freed,
    after ``_switch_wait_busy_before_asking``.

    Returns None when the load may proceed, or a ``confirm_required`` result
    for switch_engine to return. Raises HTTPException 503 when a static split
    device is short or the probe stays inconclusive.

    There is no await between looking up a victim, re-checking its pin and
    detaching it. See test_eviction_victim_not_pinnable_during_native_free.
    """
    from localm.inference import embedder as _embedder_mod

    if attempt is None:
        attempt = switch_admission.EvictionAttempt(started=time.monotonic())
    while True:
        if preempt and _switch_desired != budget.name:
            return _superseded_result(budget.name)
        probe = await _switch_probe_vram(loop, budget, reading=reading)
        decision = switch_admission.decide_admission(
            probe, budget, _eviction_order(), _engines)
        if decision.action == switch_admission.ADMIT:
            return None
        if reading is not None and decision.action != switch_admission.ADMIT_OVER_CAP:
            reading.close()
            reading = None
        if decision.action == switch_admission.ADMIT_OVER_CAP:
            from localm.debuglog import logger as _dbg
            _dbg.warning(
                "max_resident_models=%s wanted room for %s but no "
                "resident model could be evicted (resident=%s, "
                "pinned=%s); free VRAM is sufficient, so loading it "
                "anyway over the cap",
                budget.resident_cap, budget.name, list(_engines_lru),
                sorted(budget.pinned))
            return None

        mode = switch_admission.effective_unload_policy(
            budget.unload_policy, preempt=preempt, force=force, keep_others=keep_others)
        if mode != switch_admission.UNLOAD_ALWAYS:
            held = await _switch_unload_policy_step(
                loop, probe, budget, decision, mode, preempt=preempt,
                keep_others=keep_others, attempt=attempt)
            if held is not _KEEP_FREEING:
                return held

        victim, force_busy = decision.victim, False
        if decision.action == switch_admission.EXHAUSTED:
            step = await _switch_exhaustion_ladder(
                loop, probe, budget, attempt, _embedder_mod,
                preempt=preempt, force=force, on_status=on_status)
            if step.kind == switch_admission.REPROBE:
                continue
            if step.kind == switch_admission.PROCEED_TO_LOAD:
                return None
            if step.kind == switch_admission.RETURN_RESULT:
                return step.result
            victim, force_busy = step.victim, step.force_busy

        if (preempt and not force and not decision.vram_ok and victim is not None
                and _is_reusable(_engines.get(victim))):
            ask = await _switch_confirm_before_eviction(
                loop, probe, budget,
                reprobe=decision.action == switch_admission.EXHAUSTED)
            if ask is not None:
                ask = await _switch_wait_busy_before_asking(loop, probe, budget, ask)
            if ask is not None:
                return ask

        if preempt and _switch_desired != budget.name:
            return _superseded_result(budget.name)
        victim_engine = _engines.get(victim)
        if victim_engine is None or getattr(victim_engine, "unloading", False) is True:
            continue
        # Re-check the pin without taking the victim's semaphore: holding the
        # target's semaphore while taking the victim's can deadlock two
        # concurrent switches. A pinned victim is skipped and the loop
        # re-probes; force_busy evicts it anyway.
        if not force_busy and getattr(victim_engine, "active_requests", 0) != 0:
            continue
        _switch_detach_victim(victim, victim_engine, activate=activate)
        release = await _switch_free_victim(
            loop, victim, victim_engine, probe, needed=budget.needed_bytes,
            extra_wait=not attempt.release_wait_extended)
        attempt.release_wait_extended = attempt.release_wait_extended or release.extended
        if evictions is not None:
            evictions.append(release)


def _superseded_result(name: str) -> dict:
    """The ``superseded`` result for a switch to *name* that a later selection
    (``_switch_desired``) replaced."""
    return {"status": "superseded", "model": name, "by": _switch_desired}


def _discover_module():
    """``localm.discover``, imported on first use."""
    from localm import discover
    return discover


# The last planning reading: (monotonic time taken, VramReading). Dropped when a
# switch_engine call ends (see _forget_routing_reading).
_routing_reading_cache: Optional[tuple] = None
ROUTING_READING_MAX_AGE_S = 10.0


def _forget_routing_reading() -> None:
    """Drop the cached planning reading, so the next plan measures again."""
    global _routing_reading_cache
    _routing_reading_cache = None


def planning_vram_reading():
    """``routing_vram_reading()`` reused for up to ``ROUTING_READING_MAX_AGE_S``
    seconds and until a load ends, for planning a route only; a load capability
    routing chose is measured again under the load lease
    (``_routed_load_fit``). Blocking; must not run on the event loop thread."""
    global _routing_reading_cache
    cached = _routing_reading_cache
    now = time.monotonic()
    if cached is not None and now - cached[0] <= ROUTING_READING_MAX_AGE_S:
        return cached[1]
    reading = routing_vram_reading()
    _routing_reading_cache = (time.monotonic(), reading)
    return reading


def routing_vram_reading():
    """One GPU reading for capability routing, as a ``routing_fit.VramReading``:
    the same ``vram_capacity`` and implicit-split readings ``switch_engine``
    takes. Blocking; must not run on the event loop thread."""
    from localm.inference import routing_fit
    discover = _discover_module()
    info, status = discover.vram_capacity(
        return_status=True, deadline=discover._GPU_PROBE_CLI_DEADLINE,
        wait_for_inflight=True, llama=True)
    ok = status == discover.GPU_PROBE_OK
    free, total = info.get("free"), info.get("total")
    scoped = info.get("free_scope") == discover.FREE_SCOPE_PROCESS
    devices = 1
    if ok:
        implicit = discover.implicit_split_free()
        if implicit is not None:
            free = implicit["free"]
            devices = int(implicit.get("devices") or 1)
            scoped = implicit.get("free_scope") == discover.FREE_SCOPE_PROCESS
    split = discover.llama_settings().get("gpu_split_indices")
    if isinstance(split, (list, tuple)) and len(split) >= 2:
        devices = max(devices, len(split))
    present = not (ok and not total)
    return routing_fit.VramReading(
        free=free if isinstance(free, int) else None,
        total=total if isinstance(total, int) else None,
        usable=ok and not scoped and isinstance(free, int), devices=devices,
        gpu_present=present)


def _routing_residents(exclude: str = "") -> dict:
    """The resident chat models as ``routing_fit.Resident`` records, *exclude*
    left out. Blocking (reads each model's VRAM hold); must not run on the
    event loop thread."""
    from localm.config import load_config
    from localm.inference import routing_fit
    pinned = residency.pinned_model_names(load_config())
    out = {}
    for name, engine in list(_engines.items()):
        if name == exclude or not getattr(engine, "loaded", False):
            continue
        mmap = getattr(engine, "mmap_state", None)
        out[name] = routing_fit.Resident(
            name=name, hold=_resident_vram_hold(engine),
            user_chosen=name not in _routing_loaded,
            evictable=(name not in pinned
                       and getattr(engine, "unloading", False) is not True),
            reads_from_disk=bool(isinstance(mmap, dict) and mmap.get("mmap_cpu_from_disk")))
    return out


def routing_fit_assessor(peers=()):
    """The ``fit`` argument ``capability_routing.plan_route`` needs: sizes each
    candidate against a fresh GPU and RAM reading, the resident models and
    the ``unload_for_room`` setting (``routing_fit.assess``). Models in
    *peers* are answered by a peer and load nothing here. Blocking when
    called; must not run on the event loop thread."""
    def assess(names):
        from localm.config import load_config
        from localm.inference import routing_fit
        from localm.inference.backends.llamacpp._sizing import ram_reading
        reading = planning_vram_reading()
        ram_total, ram_available = ram_reading()
        return routing_fit.assess(
            names, residents=_routing_residents(), build=_routing_engine_for,
            reading=reading, ram_available=ram_available, ram_total=ram_total,
            unload_policy=switch_admission.unload_policy(load_config()), peers=peers)
    return assess


def _routing_engine_for(name: str):
    """An engine for *name* to size, without loading it: the tracked one when
    there is one, else a fresh one from the engine factory."""
    return _engines.get(name) or _build_engine(name, _engine_factory)


def _routed_load_fit(name: str, engine):
    """The ``Fit`` of loading *engine* as *name* now, for a routed load: a
    fresh GPU and RAM reading of the state the load will meet, unloading
    nothing more. Blocking; must not run on the event loop thread."""
    from localm.inference import routing_fit
    from localm.inference.backends.llamacpp._sizing import ram_reading
    reading = routing_vram_reading()
    ram_total, ram_available = ram_reading()
    fits = routing_fit.assess(
        [name], residents={}, build=lambda _n: engine, reading=reading,
        ram_available=ram_available, ram_total=ram_total,
        unload_policy=routing_fit.UNLOAD_NEVER)
    return fits[name]


class _LlamaProbe(switch_admission.VramProbe):
    """A reading for a GGUF load: free VRAM of the cards llama.cpp uses."""


async def _switch_probe_vram(loop, budget: switch_admission.LoadBudget, *,
                             reading: Optional[_FirstPassReading] = None
                             ) -> switch_admission.VramProbe:
    """Take one VRAM reading off the event loop: ``vram_capacity()`` and, when
    ``budget.check_split_fit``, the configured split's
    ``gpu_split_shortfall()`` for ``budget.split_share_bytes``. With *reading*,
    each step runs under it (``_FirstPassReading.run``).

    ``vram_capacity`` is given the full CLI deadline on this first call and
    joins a probe already in flight (``wait_for_inflight``); joining is only
    safe because the call runs in an executor thread.

    For a GGUF load (``budget.check_split_fit``) with no configured split, a
    fresh reading of the GPUs llama.cpp's default split spreads over (2+, or
    the one discrete GPU beside integrated ones) is judged by their summed
    free VRAM (``discover.implicit_split_free``, the budget the backend sizes
    the load against), and the probe is marked ``implicit_split``."""
    discover = _discover_module()
    gpu_split_shortfall = discover.gpu_split_shortfall
    implicit_split_free = discover.implicit_split_free
    vram_capacity = discover.vram_capacity

    run = _FirstPassReading.run
    v_info, probe_status = await run(loop, reading, functools.partial(
        vram_capacity, return_status=True,
        deadline=discover._GPU_PROBE_CLI_DEADLINE,
        wait_for_inflight=True, llama=budget.check_split_fit))
    free = v_info.get("free")
    process_scoped = v_info.get("free_scope") == discover.FREE_SCOPE_PROCESS
    implicit = None
    if budget.check_split_fit and probe_status == discover.GPU_PROBE_OK:
        implicit = await run(loop, reading, implicit_split_free)
    if implicit is not None:
        free = implicit["free"]
        process_scoped = implicit.get("free_scope") == discover.FREE_SCOPE_PROCESS
    shortfall, shares_adaptive = (
        await run(loop, reading, functools.partial(
            gpu_split_shortfall, budget.split_share_bytes,
            return_shares_adaptive=True))
        if budget.check_split_fit else ([], False))
    return (_LlamaProbe if budget.check_split_fit else switch_admission.VramProbe)(
        free=free, probe_ok=probe_status == discover.GPU_PROBE_OK,
        process_scoped=process_scoped, shortfall=shortfall,
        shares_adaptive=shares_adaptive, implicit_split=implicit is not None)


# Context windows callers asked the next load of a model to keep usable
# (request_context_window), by model name.
_requested_context: dict = {}


def request_context_window(name: str, tokens: int) -> None:
    """Ask the next load of model *name* to keep a context window of at least
    *tokens* usable. A resident model is not reloaded for this; a request that
    needs the window grows it (``grow_context_window``)."""
    _requested_context[name] = max(int(tokens), _requested_context.get(name, 0))


def _apply_requested_context(name: str, engine, reserve_ctx: Optional[int]) -> None:
    """Before *engine* loads as model *name*: reserve the larger of
    *reserve_ctx* and the window ``request_context_window`` asked for, and
    forget that request. No effect on an engine that cannot reserve a window."""
    tokens = max(reserve_ctx or 0, _requested_context.pop(name, 0))
    can = getattr(engine, "can_reserve_context", None)
    if tokens > 0 and callable(can) and can() is True:
        engine.reserve_context(tokens)


# A reading that carries no free-VRAM figure: a reload freed against it does not
# wait for the VRAM release.
_UNMEASURED_PROBE = switch_admission.VramProbe(
    free=None, probe_ok=False, process_scoped=False, shortfall=[], shares_adaptive=False)


def _context_grow_due(engine, tokens: int, own_pins: int = 0) -> bool:
    """Whether resident *engine* should be reloaded so its context window holds
    *tokens*: its backend reserves context windows (``Engine.can_reserve_context``),
    its window (``Engine.context_capacity``) is smaller, and no request other
    than the caller's own *own_pins* holds it. Reads state only."""
    if getattr(engine, "active_requests", 0) > own_pins:
        return False
    can = getattr(engine, "can_reserve_context", None)
    if not callable(can) or can() is not True:
        return False
    capacity = engine.context_capacity()
    if isinstance(capacity, int) and 0 < capacity < tokens:
        return True
    return _eviction_reload_due(engine)


def _eviction_reload_due(engine) -> bool:
    """Whether *engine*'s loaded model had memory pushed out of VRAM by a
    context creation (``Engine.live_context`` ``evicted`` above 0) and no
    reload for that eviction failed (``eviction_reload_failed``). Reads state
    only."""
    live = getattr(engine, "live_context", None)
    evicted = live.get("evicted") if isinstance(live, dict) else None
    return (isinstance(evicted, int) and evicted > 0
            and not getattr(engine, "eviction_reload_failed", False))


def _probe_free_reader(probe: switch_admission.VramProbe):
    """A callable re-reading free VRAM as the same quantity as ``probe.free``:
    the summed free of llama.cpp's default-split GPUs for an
    ``implicit_split`` probe (None when a fresh reading of them is not
    available), else ``vram_capacity()``'s free."""
    from localm import discover

    if not probe.implicit_split:
        def _free() -> Optional[int]:
            info = discover.vram_capacity(llama=isinstance(probe, _LlamaProbe))
            return info.get("free") if isinstance(info, dict) else None
        return _free

    def _read() -> Optional[int]:
        gpus, status = discover._list_gpus_reading()
        if status != discover.GPU_PROBE_OK:
            return None
        info = discover.implicit_split_free(gpus=gpus)
        return info.get("free") if info is not None else None
    return _read


async def _switch_exhaustion_ladder(loop, probe: switch_admission.VramProbe,
                                    budget: switch_admission.LoadBudget,
                                    attempt: switch_admission.EvictionAttempt,
                                    embedder_mod, *, preempt: bool,
                                    force: bool,
                                    on_status: Optional[Callable[[str], None]] = None
                                    ) -> switch_admission.EvictionStep:
    """Find room once no idle chat model is evictable, in this order: load at
    once when the model fits with its routed experts in system RAM
    (``switch_admission.experts_in_ram_fit``); free the idle shared embedder; act on the probe verdict (load best-effort when the
    box cannot measure, retry or refuse when the probe was inconclusive); stop
    or wait for this process's native media runtimes
    (``_switch_wait_for_busy_media``); for an explicit switch, ask the user
    before another localm instance's model is unloaded
    (``switch_admission.unload_ask_confirm`` naming it, unless *force*), then
    ask that instance to free its VRAM (a load that is not an explicit switch
    never asks it); claim a busy resident model
    (explicit switch, ``_switch_claim_busy_victim``) or wait for it to go idle
    (``_switch_wait_for_busy_victim``, any other load); then refuse, ask, or
    defer to the backend's own sizing
    (``switch_admission.final_exhaustion_verdict``).

    For an explicit switch without *force* on a usable reading,
    ``_switch_confirm_before_eviction`` runs first. When it would ask, nothing
    is freed and no peer is asked: ``_switch_wait_busy_before_asking`` waits
    for the replies of busy resident models first and its result is
    returned.

    Returns the loop's next ``switch_admission.EvictionStep``. Raises
    HTTPException 503 when a static split device is short or the probe stayed
    inconclusive through every retry."""
    step = switch_admission.EvictionStep
    if preempt and not force and switch_admission.exhausted_probe_verdict(
            probe, retries_used=attempt.inconclusive_retries,
            max_retries=_INCONCLUSIVE_LOAD_RETRIES) == switch_admission.KEEP_FREEING:
        ask = await _switch_confirm_before_eviction(loop, probe, budget)
        if ask is not None:
            ask = await _switch_wait_busy_before_asking(loop, probe, budget, ask)
        if ask is not None:
            return step(switch_admission.RETURN_RESULT, result=ask)
    if switch_admission.experts_in_ram_fit(probe, budget):
        from localm.debuglog import logger as _dbg
        _dbg.info("switch_engine: '%s' loads with some of its experts in system RAM "
                  "(every layer on the GPU needs ~%s MB free, %s MB free; ~%s MB "
                  "for every expert on the GPU too)", budget.name,
                  budget.plan_bytes // 1024 ** 2, (probe.free or 0) // 1024 ** 2,
                  budget.needed_bytes // 1024 ** 2)
        return step(switch_admission.PROCEED_TO_LOAD)

    if not attempt.embedder_attempted:
        if await _switch_evict_embedder(loop, probe, attempt, embedder_mod):
            return step(switch_admission.REPROBE)

    verdict = switch_admission.exhausted_probe_verdict(
        probe, retries_used=attempt.inconclusive_retries,
        max_retries=_INCONCLUSIVE_LOAD_RETRIES)
    if verdict == switch_admission.LOAD_BEST_EFFORT:
        return step(switch_admission.PROCEED_TO_LOAD)
    if verdict == switch_admission.RETRY_PROBE:
        attempt.inconclusive_retries += 1
        await asyncio.sleep(_INCONCLUSIVE_LOAD_RETRY_DELAY)
        return step(switch_admission.REPROBE)
    if verdict == switch_admission.GIVE_UP_PROBE:
        raise _switch_inconclusive_failure(budget.name, attempt)

    media = await _switch_wait_for_busy_media(loop, budget, attempt, preempt=preempt,
                                              force=force, on_status=on_status)
    if media is not None:
        return media

    if preempt and not force:
        peers = await loop.run_in_executor(None, _peer_model_names)
        if peers:
            return step(switch_admission.RETURN_RESULT,
                        result=switch_admission.unload_ask_confirm(
                            budget.name, [], 0, peers=peers))
    if preempt and await _switch_ask_peers(loop, probe, budget, attempt):
        return step(switch_admission.REPROBE)

    busy = await _switch_claim_busy_victim(budget, attempt, preempt=preempt, force=force)
    if busy is not None:
        return busy

    idle = await _switch_wait_for_busy_victim(budget, attempt, preempt=preempt,
                                              on_status=on_status)
    if idle is not None:
        return idle

    final = switch_admission.final_exhaustion_verdict(probe, preempt=preempt, force=force)
    if final == switch_admission.REFUSE_SPLIT_SHORTFALL:
        refused = SwitchRefused(
            503, switch_admission.split_shortfall_refusal(budget.name, probe.shortfall))
        refused.notice_code = "no_memory"
        refused.notice_detail = str(refused.detail)
        raise refused
    if final == switch_admission.CONFIRM_DEGRADED_LOAD:
        return step(switch_admission.RETURN_RESULT,
                    result=switch_admission.degraded_load_confirm(
                        budget.name, budget, probe.free or 0))
    from localm.debuglog import logger as _dbg
    _dbg.info(
        "switch_engine: '%s' does not fit the free VRAM after eviction "
        "(every layer on the GPU needs ~%s MB free, %s MB free) - deferring "
        "to the backend's own load-time sizing instead of refusing",
        budget.name, budget.plan_bytes // 1024 ** 2, (probe.free or 0) // 1024 ** 2)
    attempt.deferred_to_backend = True
    beside = [n for n, e in list(_engines.items())
              if n != budget.name and getattr(e, "loaded", False)]
    if beside and on_status is not None:
        on_status(loading_beside_status(budget.name, beside))
    return step(switch_admission.PROCEED_TO_LOAD)


class _ReleaseWatch(NamedTuple):
    """How the VRAM release of models that are about to be unloaded is seen: ``read`` for the free bytes, what it
    gave ``before``, whether it counts this process only (``process_scoped``), whether the cards it reads
    are among those the next load goes on (``serves_load``) and whether they are exactly what the
    probe of that load reads (``of_load``)."""

    read: Callable[[], Optional[int]]
    before: Optional[int]
    process_scoped: bool
    serves_load: bool = True
    of_load: bool = True


async def _watch_release(loop, probe: switch_admission.VramProbe, *models) -> _ReleaseWatch:
    """The ``_ReleaseWatch`` of *models*, taken before they are unloaded: the cards they lie on, of
    those the ones the next load needs (``localm.vram.cards_of``), where these are known and answer,
    else what *probe* read."""
    from localm.vram import cards_of, free_on, live_free_on
    if cards_of(*models) is not None:
        wanted = await loop.run_in_executor(None, _load_gpu_indices)
        cards = cards_of(*models, among=wanted)
        free, fresh, scope = await loop.run_in_executor(None, free_on, cards)
        if cards is not None and free is not None and fresh:
            serves = bool(cards & wanted)
            return _ReleaseWatch(live_free_on(cards), free,
                                 scope == _discover_module().FREE_SCOPE_PROCESS, serves, False)
    return _ReleaseWatch(_probe_free_reader(probe), probe.free, probe.process_scoped)


async def _switch_evict_embedder(loop, probe: switch_admission.VramProbe,
                                 attempt: switch_admission.EvictionAttempt,
                                 embedder_mod) -> bool:
    """Free the shared embedder (``localm.inference.embedder``) when it is
    loaded and no request is using it. Returns True when it was freed, after
    waiting for the VRAM release when *probe* was measurable; the wait's
    outcome is logged at DEBUG.

    Sets ``attempt.embedder_attempted`` once a loaded embedder is found, so it
    is tried at most once per load attempt. ``reset_embedder(force=False)``
    checks for in-flight requests and clears in one locked step."""
    from localm.debuglog import logger as _dbg
    from localm.vram import wait_for_vram_release

    from localm.inference import reranker as _reranker_mod
    from localm.inference import speech as _speech_mod
    embedder_dim = await loop.run_in_executor(None, embedder_mod.loaded_dim)
    reranker_loaded = await loop.run_in_executor(None, _reranker_mod.is_loaded)
    speech_loaded = await loop.run_in_executor(None, _speech_mod.is_loaded)
    if embedder_dim is None and not reranker_loaded and not speech_loaded:
        return False
    attempt.embedder_attempted = True
    cleared = False
    watch = await _watch_release(loop, probe, *_side_models()) if probe.measurable else None
    if embedder_dim is not None:
        cleared = await loop.run_in_executor(
            None, functools.partial(embedder_mod.reset_embedder, force=False))
    if reranker_loaded:
        cleared = await loop.run_in_executor(
            None, functools.partial(_reranker_mod.reset_reranker, force=False)
        ) or cleared
    if speech_loaded:
        cleared = await loop.run_in_executor(
            None, functools.partial(_speech_mod.reset_speech, force=False)
        ) or cleared
    if not cleared:
        return False
    if watch is not None:
        released, after = await loop.run_in_executor(
            None, lambda: wait_for_vram_release(watch.read, before_bytes=watch.before))
        _dbg.debug("switch_engine: freed the embedder; VRAM release %s (%s -> %s MB free)",
                   {True: "confirmed", False: "not seen"}.get(released, "not verifiable"),
                   (watch.before or 0) // 1024 ** 2,
                   after // 1024 ** 2 if after is not None else "?")
    return True


def _load_cards(name: str) -> Optional[frozenset]:
    """The numbers of the graphics cards a load of chat model *name* is to go on
    (``discover.load_card_numbers``, with the --device of its engine), None when
    that is not known. Reads the registry: not for the event loop."""
    from localm import vram as _vram
    from localm.inference.engine import _is_gguf
    args = getattr(_engines.get(name), "_backend_args", None)
    device = args.get("device") if isinstance(args, dict) else _factory_device
    return _vram.load_card_numbers(device, gguf=_is_gguf(str(_model_file(name))))


async def _stop_idle_media_for(loop, name: str) -> tuple[bool, list]:
    """Stop this process's native media runtimes that no job is using and that
    may lie on a card the load goes on (``localm.vram.stop_idle_native_media``)
    for chat model *name*, logging each stop at INFO. Returns ``(stopped_any, busy)``, *busy* being the
    runtimes left running because a job is using them."""
    from localm import vram as _vram
    from localm.debuglog import logger as _dbg

    cards = await loop.run_in_executor(None, _load_cards, name)
    outcomes = await loop.run_in_executor(
        None, functools.partial(_vram.stop_idle_native_media, cards=cards))
    stopped = False
    busy = []
    for kind, outcome in outcomes.items():
        if outcome == _vram.MEDIA_STOPPED:
            stopped = True
            _dbg.info("switch_engine: stopped the idle %s to make room for the "
                      "chat model '%s'", kind, name)
        elif outcome == _vram.MEDIA_BUSY:
            busy.append(kind)
    return stopped, busy


async def _switch_free_own_media(loop, name: str) -> None:
    """Before chat model *name* is sized and loaded: stop every native media
    runtime this process holds loaded that no job is using and that may lie on
    a card the load goes on (``_stop_idle_media_for``), then wait for the VRAM
    release when a fresh, device-wide free reading was taken before the stop.
    A runtime that is running a job is left running (``_switch_wait_for_busy_media`` handles it
    when the load does not fit). Never raises for a runtime that cannot be
    stopped; that is logged at WARNING."""
    from localm import vram as _vram
    from localm.debuglog import logger as _dbg
    from localm.discover import FREE_SCOPE_DEVICE

    cards = await loop.run_in_executor(None, _load_cards, name)
    loaded = await loop.run_in_executor(
        None, functools.partial(_vram.loaded_native_media_runtimes, cards=cards))
    if not loaded:
        return
    before, fresh, scope = await loop.run_in_executor(None, _vram._vram_free_reading)
    stopped, _busy = await _stop_idle_media_for(loop, name)
    if not (stopped and fresh and scope == FREE_SCOPE_DEVICE and before is not None):
        return
    released, after = await loop.run_in_executor(
        None, lambda: _vram.wait_for_vram_release(_vram._live_free_vram_bytes,
                                                  before_bytes=before))
    _dbg.debug("switch_engine: VRAM release after stopping the media runtime %s "
               "(%s -> %s MB free)",
               {True: "confirmed", False: "not seen"}.get(released, "not verifiable"),
               before // 1024 ** 2, after // 1024 ** 2 if after is not None else "?")


async def _switch_wait_for_busy_media(loop, budget: switch_admission.LoadBudget,
                                      attempt: switch_admission.EvictionAttempt, *,
                                      preempt: bool, force: bool,
                                      on_status: Optional[Callable[[str], None]] = None
                                      ) -> switch_admission.EvictionStep | None:
    """Once per load attempt (``attempt.media_attempted``), for chat model
    ``budget.name`` that does not fit while this process holds a native media
    runtime loaded: stop the runtimes no job is using, and for one a job is
    using, ask (an explicit switch without *force*) or wait up to
    ``_BUSY_VICTIM_IDLE_WAIT_S`` for the job to end and then stop it (any
    other load; *on_status* is called with ``WAITING_FOR_MODEL_STATUS`` before
    the wait and ``LOADING_MODEL_STATUS`` after it). A job is never cut off.

    Returns a REPROBE step once a runtime stopped or went away, a RETURN_RESULT
    step with ``switch_admission.busy_media_confirm`` when asking, else None
    (nothing loaded, *force*, or the job still running when the wait ended,
    which is logged at WARNING)."""
    from localm import vram as _vram
    from localm.debuglog import logger as _dbg

    step = switch_admission.EvictionStep
    if attempt.media_attempted:
        return None
    cards = await loop.run_in_executor(None, _load_cards, budget.name)
    if not await loop.run_in_executor(
            None, functools.partial(_vram.loaded_native_media_runtimes, cards=cards)):
        return None
    attempt.media_attempted = True
    stopped, busy = await _stop_idle_media_for(loop, budget.name)
    if stopped or not busy:
        return step(switch_admission.REPROBE)
    if preempt and not force:
        return step(switch_admission.RETURN_RESULT,
                    result=switch_admission.busy_media_confirm(budget.name, busy))
    if not force:
        _dbg.info("switch_engine: '%s' needs the VRAM the %s holds; waiting up to "
                  "%.0fs for its job to finish", budget.name, " and the ".join(busy),
                  _BUSY_VICTIM_IDLE_WAIT_S)
        if on_status is not None:
            on_status(WAITING_FOR_MODEL_STATUS)
        deadline = time.monotonic() + _BUSY_VICTIM_IDLE_WAIT_S
        try:
            while time.monotonic() < deadline:
                await asyncio.sleep(_BUSY_MEDIA_POLL_S)
                stopped, busy = await _stop_idle_media_for(loop, budget.name)
                if stopped or not busy:
                    return step(switch_admission.REPROBE)
        finally:
            if on_status is not None:
                on_status(LOADING_MODEL_STATUS)
    _dbg.warning("switch_engine: the %s is still running a job; the chat model '%s' "
                 "loads beside it and may not fit on the GPU entirely",
                 " and the ".join(busy), budget.name)
    return None


def _switch_inconclusive_failure(name: str,
                                 attempt: switch_admission.EvictionAttempt
                                 ) -> HTTPException:
    """The 503 for a VRAM probe still inconclusive after every retry. First
    asks the hang alarm (``_hang_alarm_instance``) for a self-restart; the
    detail says whether one was triggered. See
    TestSwitchEngineEscalatesToSelfRestartWhenStillInconclusive."""
    attempts = attempt.inconclusive_retries + 1
    elapsed = time.monotonic() - attempt.started
    restarting = (
        _hang_alarm_instance.trigger_restart(
            switch_admission.inconclusive_restart_reason(name, attempts))
        if _hang_alarm_instance is not None else False)
    if restarting:
        return SwitchRefused(503, switch_admission.inconclusive_restarting_refusal(name))
    return SwitchRefused(503, switch_admission.inconclusive_refusal(name, attempts, elapsed))


# _switch_unload_policy_step's answer when the normal eviction loop goes on
# (compared by identity).
_KEEP_FREEING: dict = {}


def _unloaded_for_the_number(budget: switch_admission.LoadBudget) -> list:
    """The idle models on other graphics cards that a load may unload because more than
    ``max_resident_models`` would be loaded; [] while the number is kept."""
    if not residency.exceeds_resident_cap(_engines_lru, budget.name, budget.resident_cap):
        return []
    return [n for n in _engines_lru if n in budget.elsewhere - budget.pinned
            and _is_reusable(_engines.get(n)) and not _has_requests_in_flight(_engines[n])]


async def _switch_unload_policy_step(loop, probe: switch_admission.VramProbe,
                                     budget: switch_admission.LoadBudget,
                                     decision: switch_admission.AdmissionDecision,
                                     mode: str, *, preempt: bool, keep_others: bool,
                                     attempt: switch_admission.EvictionAttempt
                                     ) -> Optional[dict]:
    """What a load that does not fit beside the loaded models does under the
    "ask" or "never" unload policy (*mode*), instead of evicting.

    Returns None to load now: when only the resident cap wanted room, under
    "never" when a Mixture-of-Experts model fits with its experts in system RAM
    (``switch_admission.experts_in_ram_fit``), or under "never" for a load
    that is not an explicit switch, for *keep_others*, or on a reading with
    no free figure (``attempt.deferred_to_backend`` is set: the backend sizes
    the load with what is left; logged at INFO). Returns
    ``switch_admission.unload_choice_confirm`` under "never" for an explicit
    switch, and under "ask" for a model that fits beside the loaded chat models
    with its experts in system RAM (unloading them would keep more experts on
    the GPU). Under "ask" otherwise: the ``_switch_confirm_before_eviction``
    result when the load would not fit even after unloading everything, else
    ``switch_admission.unload_ask_confirm`` naming every chat model it may
    unload (a busy one marked so, since a confirmed switch stops its reply),
    the loaded shared models and other instances' models, or
    ``_KEEP_FREEING`` when nothing is there to unload. Unloads nothing."""
    from localm.debuglog import logger as _dbg
    if decision.vram_ok:
        _dbg.info("switch_engine: unload_for_room=%s, loading '%s' beside the "
                  "resident models over max_resident_models", mode, budget.name)
        return None
    others = [n for n in _engines_lru
              if n != budget.name and n not in budget.elsewhere and _is_reusable(_engines.get(n))]
    if switch_admission.experts_in_ram_fit(probe, budget):
        if mode == switch_admission.UNLOAD_ASK and others:
            return switch_admission.unload_choice_confirm(
                budget.name, budget, probe.free or 0, others)
        _dbg.info("switch_engine: unload_for_room=%s, '%s' loads beside the resident "
                  "models with some of its experts in system RAM (~%s MB needed, "
                  "%s MB free)", mode, budget.name, budget.plan_bytes // 1024 ** 2,
                  (probe.free or 0) // 1024 ** 2)
        return None
    if mode == switch_admission.UNLOAD_NEVER:
        if preempt and not keep_others and probe.measurable and others:
            return switch_admission.unload_choice_confirm(
                budget.name, budget, probe.free or 0, others)
        _dbg.info("switch_engine: unload_for_room=never%s: loading '%s' beside %s with "
                  "the VRAM that is left", " (chosen for this load)" if keep_others else "",
                  budget.name, others or "nothing")
        attempt.deferred_to_backend = True
        return None
    ask = await _switch_confirm_before_eviction(loop, probe, budget)
    if ask is not None:
        return await _switch_wait_busy_before_asking(loop, probe, budget, ask)
    models = [n for n in switch_admission.evictable_residents(budget, _engines_lru, _engines)
              if n in _engines]
    for_number = _unloaded_for_the_number(budget)
    busy = [n for n in models if getattr(_engines[n], "active_requests", 0) != 0]
    shared = await loop.run_in_executor(None, _shared_vram_holds, budget.name)
    peers = await loop.run_in_executor(None, _peer_model_names)
    if not (models or for_number or shared.holds or shared.unknown or peers):
        return _KEEP_FREEING
    engines = [_engines[n] for n in models]
    holds = await loop.run_in_executor(
        None, lambda: [_resident_vram_hold(e) for e in engines])
    freed = sum(h for h in holds if h > 0) + sum(h for h in shared.holds if h > 0)
    _dbg.info("switch_engine: unload_for_room=ask, asking before unloading %s%s%s for '%s'",
              models + for_number, " and the shared models" if shared.holds or shared.unknown else "",
              f" and {peers}" if peers else "", budget.name)
    return switch_admission.unload_ask_confirm(
        budget.name, models + for_number, freed, shared=bool(shared.holds or shared.unknown),
        peers=peers, busy=busy)


def _peer_model_names() -> list:
    """``"'<model>' (port <port>)"`` for every live sibling localm instance
    holding a model on a GPU this load can use (the peers
    ``_attempt_cooperative_unload`` could ask); [] when this instance is not
    registered for coordination, no such peer is live, or the lookup fails
    (logged at INFO). Blocking network IO; must not run on the event loop
    thread."""
    if not _gpu_coord:
        return []
    try:
        from localm import gpu_registry
        peers = gpu_registry.list_gpu_peers(exclude_self_id=_gpu_coord.get("instance_id"))
    except Exception as exc:
        from localm.debuglog import logger as _dbg
        _dbg.info("switch_engine: could not list peer instances (%s: %s)",
                  type(exc).__name__, exc)
        return []
    my_gpus = _load_gpu_indices()
    return [f"'{peer.get('model')}' (port {peer.get('port')})" for peer in peers
            if peer.get("model") and gpu_registry.lies_on(peer, my_gpus)]


def _same_model_peer_names(name: str) -> list:
    """``"'<model>' (port <port>)"`` for a live sibling localm instance that
    already has the same model as *name* loaded (matched by file, as
    ``peer_routing.find_offer`` does); [] when this instance is not registered
    for coordination, no such peer is live, or the lookup fails (logged at
    INFO). Blocking network IO; must not run on the event loop thread."""
    if not _gpu_coord:
        return []
    try:
        from localm import peer_routing
        from localm.config import load_registry
        registry = load_registry()
        canonical, aliases = peer_routing.registry_name_and_aliases(registry, name)
        peer = peer_routing.find_offer(
            canonical, aliases, exclude_self_id=_gpu_coord.get("instance_id"),
            identity=peer_routing.local_identity(registry, canonical))
    except Exception as exc:
        from localm.debuglog import logger as _dbg
        _dbg.info("switch_engine: could not look for a peer instance holding '%s' (%s: %s)",
                  name, type(exc).__name__, exc)
        return []
    if peer is None:
        return []
    return [f"'{peer.get('matched_model') or peer.get('model')}' (port {peer.get('port')})"]


async def _switch_planned_free_vram(loop, budget: switch_admission.LoadBudget,
                                    probe: switch_admission.VramProbe, mode: str
                                    ) -> Optional[int]:
    """The free VRAM *budget*'s load would see once the eviction loop has freed
    what it plans to, without evicting anything: *probe*'s free VRAM plus the
    VRAM held by each idle resident model the loop would evict, in its order,
    until the whole model fits and the resident cap is met. Only under the
    "always" unload policy (*mode*) is anything evicted; a victim whose hold is
    unknown counts as 0. None when *probe* carries no trusted device-wide
    reading. Blocking reads run off the event loop."""
    if not probe.probe_ok or probe.free is None or probe.process_scoped:
        return None
    free = probe.free
    if mode != switch_admission.UNLOAD_ALWAYS:
        return free
    remaining = list(_eviction_order())
    engines = dict(_engines)
    while remaining:
        over_cap = residency.exceeds_resident_cap(remaining, budget.name, budget.resident_cap)
        if free >= budget.needed_bytes and not over_cap:
            break
        victim = residency.pick_victim_for_room(
            remaining, engines, requested=budget.name, pinned=budget.pinned, elsewhere=budget.elsewhere,
            short=free < budget.needed_bytes, over_cap=over_cap)
        if victim is None:
            break
        remaining.remove(victim)
        if victim in budget.elsewhere:
            continue
        hold = await loop.run_in_executor(None, _resident_vram_hold, engines[victim])
        free += max(0, hold)
    return free


async def _switch_ram_gate(loop, name: str, engine, budget: switch_admission.LoadBudget, *,
                           preempt: bool, force: bool, keep_others: bool, ram_ok: bool,
                           reading: Optional[_FirstPassReading]) -> Optional[dict]:
    """The RAM check of an explicit switch (*preempt*), made before the eviction
    loop frees or unloads anything: the placement *engine* would get once the
    planned evictions have freed their VRAM
    (``_switch_planned_free_vram``; ``engine.predict_placement`` read under
    *reading*) against the available system RAM. Returns
    ``switch_admission.ram_short_confirm`` when the weights the CPU would read
    while generating do not fit available RAM with ``HOST_RAM_HEADROOM_BYTES`` to
    spare (the backend's own mmap threshold, so the question and the load's
    warning agree) and the user has not answered it (*ram_ok*, a flag of its own:
    *force* and *keep_others* answer other questions and are not read here, but
    *force* and *keep_others* set the unload policy the plan follows); the result
    names a sibling instance that holds the same model. None otherwise: for a
    load that is not an explicit switch (it has nobody to ask; the backend warns
    when the load runs), an engine that cannot predict its placement, RAM that
    cannot be read, a placement that cannot be computed (logged at WARNING) and
    an answered question (logged at WARNING with the figures)."""
    predict = getattr(engine, "predict_placement", None)
    if not preempt or not callable(predict):
        return None
    from localm.debuglog import logger as _dbg
    mode = switch_admission.effective_unload_policy(
        budget.unload_policy, preempt=preempt, force=force, keep_others=keep_others)
    try:
        probe = await _switch_probe_vram(loop, budget, reading=reading)
        planned = await _switch_planned_free_vram(loop, budget, probe, mode)
        read = (predict if planned is None or planned == probe.free or probe.implicit_split
                else functools.partial(predict, planned))
        placement = await _FirstPassReading.run(loop, reading, read)
    except Exception as exc:
        _dbg.warning("switch_engine: could not predict where '%s' keeps its weights (%s: %s); "
                     "free RAM is not checked for this load", name, type(exc).__name__, exc)
        return None
    from localm.inference.backends.llamacpp._sizing import HOST_RAM_HEADROOM_BYTES
    short = switch_admission.ram_shortfall(placement, HOST_RAM_HEADROOM_BYTES)
    if short is None:
        if (isinstance(placement, dict) and placement.get("ram_available") is None
                and placement.get("cpu_read_bytes")):
            _dbg.info("switch_engine: available RAM could not be read; admitting '%s' "
                      "without a RAM check", name)
        return None
    mb = 1024 ** 2
    if ram_ok:
        _dbg.warning("switch_engine: loading '%s' on the user's confirmation although the "
                     "~%s MB of weights the CPU reads need ~%s MB of RAM free and ~%s MB is "
                     "free", name, short.read_bytes // mb, short.need_bytes // mb,
                     short.available // mb)
        return None
    peers = await loop.run_in_executor(None, _same_model_peer_names, name)
    _dbg.info("switch_engine: asking before loading '%s': ~%s MB of RAM needed, ~%s MB free%s",
              name, short.need_bytes // mb, short.available // mb,
              f", already held by {peers}" if peers else "")
    return switch_admission.ram_short_confirm(name, short, peers)


async def _switch_ask_peers(loop, probe: switch_admission.VramProbe,
                            budget: switch_admission.LoadBudget,
                            attempt: switch_admission.EvictionAttempt):
    """Ask a sibling localm instance to release its VRAM
    (``_attempt_cooperative_unload``, off the event loop, each peer at most once
    per load attempt via ``attempt.asked_peers``). Returns its truthy result
    when a peer released its model.

    Not attempted when ``pinned_models`` is the only reason no local model
    could be evicted: that logs a warning and returns False."""
    if switch_admission.pin_blocks_peer_cooperation(budget, _engines_lru, _engines):
        from localm.debuglog import logger as _dbg
        _dbg.warning(
            "pinned_models=%s is the only reason no local model "
            "could be evicted for %s; NOT asking a peer instance "
            "to unload - deferring to the backend's own sizing",
            sorted(budget.pinned), budget.name)
        return False
    return await loop.run_in_executor(
        None,
        lambda: _attempt_cooperative_unload(
            needed_bytes=budget.needed_bytes,
            free_bytes=probe.free, asked=attempt.asked_peers))


async def _switch_claim_busy_victim(budget: switch_admission.LoadBudget,
                                    attempt: switch_admission.EvictionAttempt,
                                    *, preempt: bool, force: bool
                                    ) -> switch_admission.EvictionStep | None:
    """Claim a busy resident model as the eviction victim, for an explicit
    switch only and once per load attempt
    (``switch_admission.busy_victim_candidate``).

    Returns None when there is no candidate. Without *force*, nothing is
    cancelled: waits for its requests to finish on their own
    (``_wait_for_pin_clear``) and returns an EVICT step when they do, else a
    ``confirm_required`` result step, leaving the model loaded and its
    generations running. With *force*, cancels every generation on it
    (``residency.cancel_all``) and returns an EVICT step with ``force_busy``:
    evicted even if a pin is still held. See
    TestBusyVictim.test_explicit_switch_never_cancels_a_busy_model_before_asking."""
    busy_name = switch_admission.busy_victim_candidate(
        budget, _eviction_order(), _engines, preempt=preempt,
        already_attempted=attempt.busy_attempted)
    if busy_name is None:
        return None
    attempt.busy_attempted = True
    busy_engine = _engines[busy_name]
    if not force:
        if not await _wait_for_pin_clear(busy_engine):
            return switch_admission.EvictionStep(
                switch_admission.RETURN_RESULT,
                result=switch_admission.busy_victim_confirm(
                    budget.name, busy_name, _in_use_description(busy_name, busy_engine)))
        return switch_admission.EvictionStep(switch_admission.EVICT, victim=busy_name)
    residency.cancel_all(busy_name)
    return switch_admission.EvictionStep(
        switch_admission.EVICT, victim=busy_name, force_busy=True)


async def _switch_wait_for_busy_victim(budget: switch_admission.LoadBudget,
                                       attempt: switch_admission.EvictionAttempt,
                                       *, preempt: bool,
                                       on_status: Optional[Callable[[str], None]] = None
                                       ) -> switch_admission.EvictionStep | None:
    """For a load that is not an explicit switch, wait up to
    ``_BUSY_VICTIM_IDLE_WAIT_S`` for the busy resident model
    ``switch_admission.idle_wait_candidate`` names to finish its requests,
    once per load attempt. Nothing is cancelled.

    Returns an EVICT step for that model when it went idle, a REPROBE step when
    another request removed it or began unloading it during the wait, else None
    (no candidate, or still busy when the wait ended). *on_status* is called
    with ``WAITING_FOR_MODEL_STATUS`` before the wait and
    ``LOADING_MODEL_STATUS`` after it."""
    from localm.debuglog import logger as _dbg
    busy_name = switch_admission.idle_wait_candidate(
        budget, _eviction_order(), _engines, preempt=preempt,
        already_waited=attempt.busy_waited)
    if busy_name is None:
        return None
    attempt.busy_waited = True
    busy_engine = _engines[busy_name]
    _dbg.info("switch_engine: '%s' needs the VRAM '%s' holds; waiting up to %.0fs "
              "for '%s' to finish its request(s) so it can be evicted",
              budget.name, busy_name, _BUSY_VICTIM_IDLE_WAIT_S, busy_name)
    if on_status is not None:
        on_status(WAITING_FOR_MODEL_STATUS)
    try:
        idle = await _wait_for_pin_clear(busy_engine, timeout=_BUSY_VICTIM_IDLE_WAIT_S,
                                         poll_interval=0.25)
    finally:
        if on_status is not None:
            on_status(LOADING_MODEL_STATUS)
    if not idle:
        _dbg.info("switch_engine: '%s' is still busy after %.0fs; '%s' loads beside "
                  "it", busy_name, _BUSY_VICTIM_IDLE_WAIT_S, budget.name)
        return None
    if _engines.get(busy_name) is not busy_engine or not _is_reusable(busy_engine):
        _dbg.info("switch_engine: '%s' was freed by another request while '%s' "
                  "waited for it", busy_name, budget.name)
        return switch_admission.EvictionStep(switch_admission.REPROBE)
    return switch_admission.EvictionStep(switch_admission.EVICT, victim=busy_name)


def _switch_detach_victim(victim: str, engine, *, activate: bool,
                          keep_sem: bool = False) -> bool:
    """Mark eviction victim *victim* ``unloading`` and remove it from
    ``_engines``, ``_engines_lru``, ``_inference_sems`` (unless *keep_sem*) and
    the active-model pointers, before its native unload. A request then misses
    get_engine's fast path for it, and a concurrent switch to *victim* builds a
    fresh engine. With *activate* False, an active victim is kept in
    ``_last_active_model_name`` as the name an unnamed request resolves to.
    Returns whether *victim* was the active model.

    *keep_sem* is for a caller that holds *victim*'s own semaphore and reloads
    it: a request for *victim* then waits on that semaphore instead of building
    a second engine.

    Must run with no await since the victim's pin was last checked. See
    test_eviction_victim_not_pinnable_during_native_free."""
    global _active_model_name, _last_active_model_name, _engine, _inference_sem
    was_active = _active_model_name == victim
    engine.unloading = True
    _engines.pop(victim, None)
    _forget_routing_reading()
    if not keep_sem:
        _routing_loaded.discard(victim)
    if victim in _engines_lru:
        _engines_lru.remove(victim)
    if not keep_sem:
        _inference_sems.pop(victim, None)
    if _active_model_name == victim:
        if not activate:
            _last_active_model_name = victim
        _active_model_name = None
    if _engine is engine:
        _engine = None
        _inference_sem = None
    return was_active


class VictimRelease(NamedTuple):
    """The outcome of freeing one eviction victim (``_switch_free_victim``).

    ``released`` is ``wait_for_vram_release``'s verdict: True once free VRAM
    rose, False when it did not rise before the wait ended, None when it could
    not be verified (no measurable reading, or a process-scoped one that did
    not see a rise). ``before`` and ``after`` are the free-VRAM readings around
    the free in bytes (None when unmeasurable), ``seconds`` the time from the
    start of the unload to the verdict, ``expected`` whether the victim was
    expected to free enough VRAM for the wait to see it and ``extended``
    whether the longer second wait ran."""

    victim: str
    released: Optional[bool]
    before: Optional[int]
    after: Optional[int]
    seconds: float
    expected: bool = True
    extended: bool = False
    held_nothing: bool = False

    def describe(self) -> str:
        """``evicting '<victim>': <outcome>`` for a log line. A CPU-only
        victim (``held_nothing``) held no VRAM, so no release was waited for."""
        if self.held_nothing:
            return f"evicting '{self.victim}': held no VRAM, nothing to wait for"
        if self.released is True:
            outcome = "VRAM release confirmed"
        elif self.released is False and not self.expected:
            outcome = "no VRAM release seen, none expected"
        elif self.released is False:
            outcome = "VRAM release NOT confirmed"
        else:
            outcome = "VRAM release could not be verified"
        if self.before is not None and self.after is not None:
            outcome += (f" ({self.before // 1024 ** 2} -> {self.after // 1024 ** 2} MB free"
                        f" in {self.seconds:.1f}s)")
        else:
            outcome += f" (after {self.seconds:.1f}s)"
        return f"evicting '{self.victim}': {outcome}"


def _holds_no_vram(engine) -> bool:
    """True when *engine*'s loaded model is a CPU-only load (0 GPU layers),
    so unloading it frees no VRAM and there is nothing to wait for. False for
    any engine that does not report it."""
    return getattr(engine, "cpu_only_load", False) is True


async def _only_cpu_only_chat_loaded(loop, cpu_only_names: set, media: bool) -> bool:
    """True when every loaded chat engine is in *cpu_only_names* and no
    embedding, reranker or speech model is loaded, nor, with *media*, a native
    media runtime: an unload of everything then frees no VRAM. False when no
    chat engine is loaded. Reads the non-chat models off the event loop."""
    if not cpu_only_names:
        return False
    if any(e.loaded and n not in cpu_only_names for n, e in list(_engines.items())):
        return False
    from localm.inference import embedder as _embedder_mod
    from localm.inference import reranker as _reranker_mod
    from localm.inference import speech as _speech_mod
    if await loop.run_in_executor(None, _embedder_mod.loaded_dim) is not None:
        return False
    if await loop.run_in_executor(None, _reranker_mod.is_loaded):
        return False
    if await loop.run_in_executor(None, _speech_mod.is_loaded):
        return False
    if media:
        from localm.vram import loaded_native_media_runtimes
        if await loop.run_in_executor(None, loaded_native_media_runtimes):
            return False
    return True


def _victim_vram_estimate(engine) -> int:
    """Bytes of VRAM *engine*'s current load is expected to hold: the
    ``residency.required_vram_bytes`` of its model files, scaled by the share
    of its layers on the GPU when ``gpu_placement`` reports it. 0 when its
    model path is unknown, does not exist or cannot be read (logged at DEBUG).
    Reads the filesystem; never raises OSError."""
    from pathlib import Path
    path = getattr(engine, "model_path", None)
    try:
        if not path or not Path(path).exists():
            return 0
        size = residency.model_footprint_bytes(path)
    except OSError as exc:
        from localm.debuglog import logger as _dbg
        _dbg.debug("switch_engine: could not size %s for its VRAM release: %s", path, exc)
        return 0
    placement = getattr(engine, "gpu_placement", None)
    if isinstance(placement, dict) and placement.get("gpu_layers_total"):
        size = size * placement.get("gpu_layers_offloaded", 0) // placement["gpu_layers_total"]
    return residency.required_vram_bytes(size)


def _resident_vram_hold(engine) -> int:
    """Bytes of VRAM resident *engine* is expected to hold: the dedicated VRAM
    its worker process holds now (``Engine.worker_vram_bytes``, which counts a
    context grown since the load); else the free VRAM its load took as
    measured (``Engine.vram_load_bytes``); else, for a load the backend sized
    itself (``Engine.gpu_sizing`` mode "auto") with every layer on the GPU
    (``gpu_placement`` not degraded), its sized model, KV cache and overhead
    bytes; else 0 (unknown). Blocking; must not run on the event loop thread."""
    live = getattr(engine, "worker_vram_bytes", None)
    if callable(live):
        try:
            held = live()
        except Exception as exc:
            from localm.debuglog import logger as _dbg
            _dbg.debug("switch_engine: worker VRAM reading failed (%s: %s)",
                       type(exc).__name__, exc)
            held = None
        if type(held) is int and held > 0:
            return held
    measured = getattr(engine, "vram_load_bytes", None)
    if type(measured) is int and measured > 0:
        return measured
    sizing = getattr(engine, "gpu_sizing", None)
    placement = getattr(engine, "gpu_placement", None)
    if (isinstance(sizing, dict) and sizing.get("mode") == "auto"
            and isinstance(placement, dict) and placement.get("degraded") is False):
        model, kv, overhead = (sizing.get(k) for k in (
            "model_bytes", "kv_bytes", "overhead_bytes"))
        if (type(model) is int and type(kv) is int and type(overhead) is int
                and model > 0 and kv >= 0 and overhead >= 0):
            return model + kv + overhead
    return 0


class SharedVramHolds(NamedTuple):
    """The VRAM this process holds outside its chat models
    (``_shared_vram_holds``).

    ``holds`` are the bytes ``_switch_evict_embedder`` is expected to free
    from each loaded shared embedder, reranker or speech model (0 for one on
    the CPU or one a request is using, which it leaves loaded). ``unknown`` names the kinds of those
    models whose hold cannot be estimated, and each loaded native media
    runtime that is not running a job (idle, or its state unreadable).
    ``busy_media`` names the native media runtimes running a job, which a
    switch never stops."""

    holds: tuple = ()
    unknown: tuple = ()
    busy_media: tuple = ()


def _shared_vram_holds(name: Optional[str] = None) -> SharedVramHolds:
    """The ``SharedVramHolds`` of the shared embedder, reranker and speech
    model (each module's ``resident_vram_hold``) and of this process's native
    media runtimes (``vram.native_media_runtime_states``), with the chat model
    *name* only those that may lie on a card its load goes on. Takes their locks;
    must not run on the event loop thread."""
    from localm import vram as _vram
    holds, unknown = [], []
    for resident in residency.shared_residents():
        if resident.hold is None:
            unknown.append(resident.kind)
        else:
            holds.append(resident.hold)
    busy = []
    cards = None if name is None else _load_cards(name)
    for runtime, state in _vram.native_media_runtime_states(cards=cards).items():
        (busy if state == "busy" else unknown).append(runtime)
    return SharedVramHolds(tuple(holds), tuple(unknown), tuple(busy))


def _peer_vram_holds() -> Optional[list]:
    """The ``vram_estimate_bytes`` (0 when a peer gives none) of every live
    sibling localm instance holding a model on a GPU this load can use, the
    peers ``_attempt_cooperative_unload`` could ask. [] when this instance is
    not registered for coordination or no such peer is live; None when the
    peer lookup fails. Blocking network IO; must not run on the event loop
    thread."""
    if not _gpu_coord:
        return []
    try:
        from localm import gpu_registry
        peers = gpu_registry.list_gpu_peers(exclude_self_id=_gpu_coord.get("instance_id"))
    except Exception as exc:
        from localm.debuglog import logger as _dbg
        _dbg.info("switch_engine: could not list peer instances (%s: %s); not "
                  "estimating the VRAM free after eviction", type(exc).__name__, exc)
        return None
    my_gpus = _load_gpu_indices()
    out = []
    for peer in peers:
        if not peer.get("model"):
            continue
        if not gpu_registry.lies_on(peer, my_gpus):
            continue
        estimate = peer.get("vram_estimate_bytes")
        out.append(estimate if type(estimate) is int and estimate > 0 else 0)
    return out


async def _switch_confirm_before_eviction(loop, probe: switch_admission.VramProbe,
                                          budget: switch_admission.LoadBudget,
                                          *, reprobe: bool = False
                                          ) -> Optional[dict]:
    """The ``confirm_required`` result for an explicit switch, decided before
    anything is evicted or freed: returned when the free VRAM expected after
    evicting every evictable resident chat model
    (``switch_admission.evictable_residents``, each sized by
    ``_resident_vram_hold``), freeing the shared embedder, reranker and speech
    model (``_shared_vram_holds``) and every peer instance's model
    (``_peer_vram_holds``) is still below ``budget.plan_bytes`` (the load would
    move layers to the CPU). It is the
    busy-media ``switch_admission.busy_media_confirm`` when a native media
    runtime is running a job (its VRAM is not counted as freed), else the
    degraded-load ``switch_admission.degraded_load_confirm``.

    None when the load would fit after that, or when it cannot be estimated
    (logged at INFO): a chat model's or shared model's hold is unknown, an
    idle native media runtime is loaded, ``switch_admission.free_after_eviction``
    cannot estimate from the reading, a peer lookup fails or a peer gives no
    estimate, or the evictable residents changed while it awaited. With
    *reprobe*, a fresh VRAM reading replaces *probe* once every resident's hold
    is known. Blocking reads run off the event loop. Evicts, frees, asks and
    cancels nothing."""
    from localm.debuglog import logger as _dbg

    def _cannot(why: str) -> None:
        _dbg.info("switch_engine: cannot estimate the VRAM free after eviction for "
                  "'%s' (%s); evicting and measuring instead of asking first",
                  budget.name, why)
        return None

    names = switch_admission.evictable_residents(budget, _engines_lru, _engines)
    engines = [_engines[n] for n in names]
    holds = await loop.run_in_executor(
        None, lambda: [_resident_vram_hold(e) for e in engines])
    unsized = [n for n, h in zip(names, holds, strict=True) if h <= 0]
    if unsized:
        return _cannot(f"no VRAM figure for {unsized}")
    if reprobe:
        probe = await _switch_probe_vram(loop, budget)
    after = switch_admission.free_after_eviction(probe, holds)
    if after is None:
        return _cannot("the VRAM reading cannot be used for an estimate")
    if after >= budget.plan_bytes:
        return None
    shared = await loop.run_in_executor(None, _shared_vram_holds, budget.name)
    if shared.unknown:
        return _cannot(f"no VRAM figure for the {' and the '.join(shared.unknown)}")
    peers = await loop.run_in_executor(None, _peer_vram_holds)
    if peers is None:
        return _cannot("the peer instances could not be listed")
    if any(h <= 0 for h in peers):
        return _cannot("a peer instance gives no VRAM estimate")
    after = switch_admission.free_after_eviction(
        probe, holds + [h for h in shared.holds if h > 0] + peers)
    if after is None or after >= budget.plan_bytes:
        return None
    now = switch_admission.evictable_residents(budget, _engines_lru, _engines)
    if [_engines[n] for n in now] != engines:
        return _cannot("the resident models changed while estimating")
    _dbg.info("switch_engine: '%s' does not fit even after evicting %s and the "
              "shared models (every layer on the GPU needs ~%s MB free, ~%s MB "
              "expected free%s); asking before evicting anything", budget.name, names,
              budget.plan_bytes // 1024 ** 2, after // 1024 ** 2,
              f", the {' and the '.join(shared.busy_media)} running a job"
              if shared.busy_media else "")
    if shared.busy_media:
        return switch_admission.busy_media_confirm(budget.name, list(shared.busy_media))
    return switch_admission.degraded_load_confirm(
        budget.name, budget, after, names + _unloaded_for_the_number(budget),
        shared=any(h > 0 for h in shared.holds), peers=bool(peers))


async def _switch_wait_busy_before_asking(loop, probe: switch_admission.VramProbe,
                                          budget: switch_admission.LoadBudget,
                                          ask: dict) -> Optional[dict]:
    """Before *ask* (a ``_switch_confirm_before_eviction`` result) is returned:
    wait for each evictable resident model with requests in flight to finish
    them (``_wait_for_pin_clear``; nothing is cancelled). Returns
    ``switch_admission.busy_victim_confirm`` for the first one still busy
    after its wait; *ask* when none was busy; else a fresh
    ``_switch_confirm_before_eviction`` (None when the target now fits).
    Evicts and frees nothing."""
    waited = False
    for name in switch_admission.evictable_residents(budget, _engines_lru, _engines):
        engine = _engines.get(name)
        if engine is None or getattr(engine, "active_requests", 0) == 0:
            continue
        waited = True
        if not await _wait_for_pin_clear(engine):
            return switch_admission.busy_victim_confirm(
                budget.name, name, _in_use_description(name, engine))
    if not waited:
        return ask
    return await _switch_confirm_before_eviction(loop, probe, budget, reprobe=True)


async def _switch_free_victim(loop, victim: str, engine,
                              probe: switch_admission.VramProbe,
                              needed: Optional[int] = None,
                              extra_wait: bool = True) -> VictimRelease:
    """Natively unload detached victim *victim* off the event loop, then wait
    for its VRAM to be released on the cards it lies on (``_watch_release``) when
    *probe* was measurable, so the next reading is not stale. *victim* is in ``_evicting_names`` for the whole
    free, and is removed again even when ``unload()`` raises.

    A release is expected when ``_victim_vram_estimate`` is at least the rise
    ``wait_for_vram_release`` looks for. When the first wait sees none, a
    release was expected, *extra_wait* is True, the reading is device-global,
    the pending load goes on one of those cards and its own cards have less free than
    *needed* (the bytes it needs), it waits up to ``_VICTIM_RELEASE_EXTRA_WAIT_S`` more. A process-scoped reading
    that saw no rise reports the release as not verifiable.

    Returns the ``VictimRelease``. An expected release that was not confirmed
    is logged at WARNING, one that could not be verified or needed the extra
    wait at INFO, any other outcome at DEBUG."""
    from localm.debuglog import logger as _dbg
    from localm.vram import _MIN_RELEASE_RISE, wait_for_vram_release

    started = time.monotonic()
    released, after = None, None
    extended = False
    held_nothing = False
    watch = _ReleaseWatch(lambda: None, probe.free, probe.process_scoped)
    _evicting_names.add(victim)
    try:
        expected = await loop.run_in_executor(None, _victim_vram_estimate, engine)
        expect_rise = expected >= _MIN_RELEASE_RISE
        held_nothing = _holds_no_vram(engine)
        if probe.measurable and not held_nothing:
            watch = await _watch_release(loop, probe, engine)
        await loop.run_in_executor(None, engine.unload)
        if probe.measurable and not held_nothing:
            released, after = await loop.run_in_executor(
                None, lambda: wait_for_vram_release(watch.read, before_bytes=watch.before))
            if (released is False and expect_rise and extra_wait
                    and not watch.process_scoped and watch.serves_load
                    and needed is not None and after is not None):
                room = (after if watch.of_load
                        else await loop.run_in_executor(None, _probe_free_reader(probe)))
                if room is not None and room < needed:
                    extended = True
                    released, after = await loop.run_in_executor(
                        None, lambda: wait_for_vram_release(
                            watch.read, before_bytes=watch.before,
                            timeout_s=_VICTIM_RELEASE_EXTRA_WAIT_S))
            if released is False and watch.process_scoped:
                released = None
    finally:
        _evicting_names.discard(victim)
    result = VictimRelease(victim, released, watch.before, after,
                           time.monotonic() - started, expect_rise, extended,
                           held_nothing)
    if held_nothing:
        _dbg.debug("switch_engine: %s", result.describe())
    elif released is False and expect_rise:
        _dbg.warning("switch_engine: %s; free VRAM did not rise, so the next "
                     "reading may still count its memory", result.describe())
    elif released is None or extended:
        _dbg.info("switch_engine: %s%s", result.describe(),
                  " after an extended wait" if extended else "")
    else:
        _dbg.debug("switch_engine: %s", result.describe())
    return result


async def _switch_load(loop, name: str, engine, *, preempt: bool,
                       reading: Optional[_FirstPassReading] = None,
                       routed: bool = False) -> Optional[dict]:
    """Run ``engine.load()`` off the event loop with a fresh cancel event,
    through ``_load_for_switch`` with *reading*.

    Returns None when the load succeeded, a ``superseded`` result when a newer
    explicit switch cancelled it or was selected before the load began, or a
    ``cancelled`` result for any other ``ModelLoadCancelled``. Raises
    HTTPException 503 with the backend's message when ``load()`` raises
    RuntimeError, 409 for a chosen graphics card that is missing.

    Every load installs a new event on the engine, which may still hold the
    set event of an earlier superseded switch. See
    test_api_load_of_reused_engine_after_preempted_switch_succeeds. Only an
    explicit switch (*preempt*) publishes it as ``_switch_cancel`` for the
    duration of the load, so only a newer explicit switch can abort it.

    A load that raises is recorded in ``_routing_latch`` (a cancelled or
    superseded one is not) and a load that succeeds clears the model's record.
    The load fingerprint the record is made under is computed off the event
    loop, before ``engine.load`` starts. Called inside an
    ``audit.request_privacy`` block, the load runs inside one too."""
    from localm.inference.backends.base import ChosenCardMissingError
    global _switch_cancel, _switch_loading
    fingerprint = None
    cancel = threading.Event()
    if hasattr(engine, "set_load_cancel"):
        engine.set_load_cancel(cancel)
    if preempt:
        _switch_cancel = cancel
        _switch_loading = name
    try:
        if preempt and _switch_desired != name:
            return {"status": "superseded", "model": name, "by": _switch_desired}
        fingerprint = await loop.run_in_executor(
            None, _routing_latch.fingerprint, name)
        await loop.run_in_executor(None, carry_request_privacy(_in_routed_scope(
            routed, functools.partial(_load_for_switch, engine, reading))))
    except ModelLoadCancelled as e:
        if preempt and _switch_desired != name:
            return {"status": "superseded", "model": name, "by": _switch_desired}
        return {"status": "cancelled", "model": name, "reason": str(e)}
    except (LoadBusyError, HTTPException):
        raise
    except ChosenCardMissingError as exc:
        raise HTTPException(409, str(exc)) from exc
    except RuntimeError as exc:
        raise _load_failure_http(name, exc, fingerprint) from exc
    except Exception as exc:
        _routing_latch.record_failure(name, f"{type(exc).__name__}: {exc}",
                                      fingerprint=fingerprint)
        raise
    finally:
        if preempt and _switch_cancel is cancel:
            _switch_cancel = None
            _switch_loading = None
    _routing_latch.record_success(name)
    return None


def _switch_commit(name: str, engine, sem, *, activate: bool, on_active) -> None:
    """Register freshly loaded *engine* as resident model *name*: seed its
    ``_last_activity_per_model`` idle clock, append it to ``_engines_lru`` and,
    with *activate* or when nothing else would answer an unnamed request, make
    it the active model (``_last_active_model_name`` cleared, *on_active*
    called)."""
    global _active_model_name, _last_active_model_name, _engine, _inference_sem
    _engines[name] = engine
    _last_activity_per_model[name] = time.monotonic()
    _engines_lru.append(name)
    if activate or _resolve_unnamed_model_name() is None:
        _active_model_name = name
        _last_active_model_name = None
        _engine = engine
        _inference_sem = sem
        if on_active is not None:
            on_active(name)


class PlacementHeal(NamedTuple):
    """Why a load left partly on the CPU may get a full placement later
    (``_record_placement_heal``): ``blockers`` are the resident models, other
    than the loaded one and the ``pinned_models``, that held VRAM when it
    loaded beside them; ``release_unconfirmed`` is True when an eviction made
    for it did not see the VRAM release it expected. ``recheck`` is True when
    neither applies: free VRAM is read again from ``recheck_at`` (a
    ``time.monotonic()`` value) on, and the model is reloaded once the
    reading plus what its current load holds covers a full placement."""

    blockers: frozenset
    release_unconfirmed: bool
    recheck: bool = False
    recheck_at: float = 0.0


# Seconds between two free-VRAM readings for a ``PlacementHeal.recheck``, and
# from the load to the first one.
_PLACEMENT_RECHECK_S = 30.0


def _record_placement_heal(name: str, engine, pinned, evictions, *,
                           allowed: bool, deferred: bool) -> None:
    """Set ``engine.placement_heal`` after switch_engine committed a load of
    *name*: a ``PlacementHeal`` when the load landed partly on the CPU with its
    layer count sized from free VRAM (``Engine.gpu_sizing`` mode "auto") and
    that sizing put the part there: fewer layers than all on the GPU, or routed
    experts it chose to keep in system RAM (``n_cpu_moe_auto``), and *allowed*
    is True; None otherwise. The heal names its blockers or an unconfirmed
    release (from *evictions*), or is a ``recheck`` heal when it has neither.
    Resident models are blockers only when *deferred* (the load went ahead
    below the whole-model estimate because nothing more could be evicted);
    models in *pinned* never are. No ``recheck`` heal is recorded when the
    sizing's full placement (weights, KV cache and overhead) exceeds the total
    VRAM it was sized against (``_full_placement_exceeds_total``)."""
    placement = getattr(engine, "gpu_placement", None)
    sizing = getattr(engine, "gpu_sizing", None)
    heal = None
    if (allowed and isinstance(placement, dict) and placement.get("degraded")
            and isinstance(sizing, dict) and sizing.get("mode") == "auto"
            and (placement.get("gpu_layers_offloaded", 0) < placement.get("gpu_layers_total", 0)
                 or sizing.get("n_cpu_moe_auto"))):
        blockers = (frozenset(n for n in _engines_lru if n != name and n not in pinned)
                    if deferred else frozenset())
        unconfirmed = any(e.released is False and e.expected for e in evictions)
        if blockers or unconfirmed:
            heal = PlacementHeal(blockers, unconfirmed)
        elif not _full_placement_exceeds_total(sizing):
            heal = PlacementHeal(frozenset(), False, True,
                                 time.monotonic() + _PLACEMENT_RECHECK_S)
    engine.placement_heal = heal


def _full_placement_exceeds_total(sizing: dict) -> bool:
    """Whether auto sizing record *sizing* (``Engine.gpu_sizing``) shows that
    its ``model_bytes + kv_bytes + overhead_bytes`` exceed its
    ``total_bytes``, the total VRAM of the devices the load spreads over.
    False when any of them is missing or not an int, or when ``total_bytes``
    or ``model_bytes`` is not positive."""
    total, model, kv, overhead = (sizing.get(k) for k in (
        "total_bytes", "model_bytes", "kv_bytes", "overhead_bytes"))
    if not (type(total) is int and type(model) is int and type(kv) is int
            and type(overhead) is int):
        return False
    return total > 0 and model > 0 and model + kv + overhead > total


def _placement_heal_due(name: str, engine, protected: frozenset = frozenset()) -> bool:
    """Whether resident *engine* (model *name*) should be reloaded before it
    serves a request: it is still placed partly on the CPU, no request holds
    it, and its ``placement_heal`` names an unconfirmed release or a blocker
    that is now gone, unloaded or idle, or is a ``recheck`` heal whose
    ``recheck_at`` has passed. A loaded blocker in *protected* (models the
    reload may not unload) never makes the heal due. Reads state only."""
    heal = getattr(engine, "placement_heal", None)
    if not isinstance(heal, PlacementHeal):
        return False
    placement = getattr(engine, "gpu_placement", None)
    if not (isinstance(placement, dict) and placement.get("degraded")):
        return False
    if getattr(engine, "active_requests", 0) != 0:
        return False
    if heal.release_unconfirmed:
        return True
    if heal.recheck:
        return time.monotonic() >= heal.recheck_at
    for blocker in heal.blockers:
        other = _engines.get(blocker)
        if other is None or not other.loaded:
            return True
        if blocker in protected:
            continue
        if (getattr(other, "active_requests", 0) == 0
                and getattr(other, "unloading", False) is not True):
            return True
    return False


async def _placement_recheck_fits(loop, name: str, engine,
                                  probe: switch_admission.VramProbe,
                                  needed: int) -> bool:
    """Whether a reload of resident *engine* (model *name*) for a full GPU
    placement may go ahead. True unless its ``placement_heal`` is a
    ``recheck`` heal. For one, True when *probe*'s free VRAM plus what the
    current load really holds (``_resident_vram_hold``) covers *needed*; otherwise
    False. A reading that counts only this process's allocations
    (``probe.process_scoped``) is not used and answers False."""
    heal = getattr(engine, "placement_heal", None)
    if not (isinstance(heal, PlacementHeal) and heal.recheck):
        return True
    if not _is_reusable(engine):
        # Unloaded since the probe: the free VRAM already counts what its load
        # held, so adding it again would call the same bytes free twice.
        return False
    from localm.debuglog import logger as _dbg
    held = 0
    if not probe.process_scoped and isinstance(probe.free, int):
        held = await loop.run_in_executor(None, _resident_vram_hold, engine)
        if probe.free + held >= needed:
            _dbg.info("switch_engine: '%s' is partly on the CPU and %d MB VRAM is free "
                      "beside the %d MB its load holds, enough for a full GPU placement "
                      "(%d MB)", name, probe.free // 1024 ** 2, held // 1024 ** 2,
                      needed // 1024 ** 2)
            return True
    _dbg.debug("switch_engine: '%s' stays partly on the CPU: free %s MB + held %d MB "
               "< %d MB needed (process-scoped reading: %s); next check in %.0fs",
               name, None if probe.free is None else probe.free // 1024 ** 2,
               held // 1024 ** 2, needed // 1024 ** 2, probe.process_scoped,
               _PLACEMENT_RECHECK_S)
    _postpone_placement_recheck(engine)
    return False


def _postpone_placement_recheck(engine) -> None:
    """Move the next reading of *engine*'s ``recheck`` heal
    ``_PLACEMENT_RECHECK_S`` on. Leaves any other ``placement_heal`` as it is."""
    heal = getattr(engine, "placement_heal", None)
    if isinstance(heal, PlacementHeal) and heal.recheck:
        engine.placement_heal = heal._replace(
            recheck_at=time.monotonic() + _PLACEMENT_RECHECK_S)


async def _switch_free_for_reload(loop, name: str, engine,
                                  probe: switch_admission.VramProbe,
                                  needed: Optional[int],
                                  why: Optional[str] = None) -> VictimRelease:
    """Unload resident *engine* (model *name*, already detached with its
    semaphore kept) so switch_engine can load it again at a better placement,
    or with a larger context window when *why* says so.
    Logs why at INFO, frees it like an eviction victim (``_switch_free_victim``
    against *probe*, the VRAM reading taken before the detach, for a load that
    needs *needed* bytes) and clears its ``placement_heal``. Its ``unloading``
    flag stays set until switch_engine commits it as resident again, so a
    heal that never reaches the commit leaves an engine outside ``_engines``
    that no ``try_pin_engine`` accepts. Returns the ``VictimRelease``.
    See test_a_heal_that_never_recommits_leaves_the_engine_unpinnable."""
    from localm.debuglog import logger as _dbg
    heal = getattr(engine, "placement_heal", None)
    placement = getattr(engine, "gpu_placement", None) or {}
    from localm.inference.engine import describe_gpu_placement
    if why is not None:
        _dbg.info("switch_engine: reloading '%s' (%s): %s", name,
                  describe_gpu_placement(placement) if placement else "placement unknown",
                  why)
    else:
        if heal is not None and heal.release_unconfirmed:
            why = "its earlier eviction's VRAM release was not confirmed"
        elif heal is not None and heal.recheck:
            why = "enough VRAM is free now"
        else:
            why = "a model that held the VRAM it lacked is idle or gone"
        _dbg.info("switch_engine: reloading '%s' (%s) for a full GPU placement: %s",
                  name, describe_gpu_placement(placement), why)
    try:
        return await _switch_free_victim(loop, name, engine, probe, needed=needed)
    finally:
        engine.placement_heal = None


def _describe_load_placement(name: str, engine, evictions=()) -> str:
    """One line naming where *engine*'s load of *name* placed its layers
    (``Engine.gpu_placement``), how the layer count was chosen
    (``Engine.gpu_sizing``), the mmap note when the load has one
    (``Engine.mmap_state``) and the outcome of each eviction that made room
    for it (``VictimRelease.describe``)."""
    placement = getattr(engine, "gpu_placement", None)
    sizing = getattr(engine, "gpu_sizing", None)
    placement = placement if isinstance(placement, dict) else None
    sizing = sizing if isinstance(sizing, dict) else None
    if placement:
        from localm.inference.engine import describe_gpu_placement, placement_moves_layers
        where = describe_gpu_placement(placement)
        if placement_moves_layers(placement):
            where += " (slower)"
    else:
        where = "GPU layer placement not reported by this backend"
    parts = [f"loaded '{name}': {where}"]
    if sizing:
        detail = f"n_ctx {sizing.get('n_ctx')}"
        mb = 1024 ** 2
        if sizing.get("devices"):
            detail += ", planned " + ", ".join(
                f"GPU {d['index']} ({d['name']}): {d['layers']} layers"
                f"{' and the output' if d['output'] else ''}, ~{d['need_bytes'] // mb} of "
                f"{d['free_bytes'] // mb} MB free" for d in sizing["devices"])
            if sizing.get("cause"):
                detail += f" - {sizing['cause']}"
        elif sizing.get("mode") == "auto" and sizing.get("free_bytes") is not None:
            need = (sizing.get("model_bytes", 0) + sizing.get("kv_bytes", 0)
                    + sizing.get("overhead_bytes", 0))
            detail += (f", sized against {sizing['free_bytes'] // mb} MB free VRAM"
                       f" (full offload needs ~{need // mb} MB: weights "
                       f"{sizing.get('model_bytes', 0) // mb} + KV "
                       f"{sizing.get('kv_bytes', 0) // mb} + overhead "
                       f"{sizing.get('overhead_bytes', 0) // mb}")
            if sizing.get("projector_bytes"):
                detail += f", of which projector {sizing['projector_bytes'] // mb}"
            detail += ")"
            if sizing.get("cause"):
                detail += f" - {sizing['cause']}"
        elif sizing.get("mode") == "unmeasurable":
            detail += f", free VRAM not measurable, n_gpu_layers {sizing.get('layers')}"
        elif sizing.get("mode") == "configured":
            detail += f", n_gpu_layers {sizing.get('layers')} as configured"
        else:
            detail += f", n_gpu_layers {sizing.get('layers')}"
        parts.append(detail)
    mmap_state = getattr(engine, "mmap_state", None)
    if isinstance(mmap_state, dict) and mmap_state.get("mmap_note"):
        parts.append(mmap_state["mmap_note"])
    parts.extend(e.describe() for e in evictions)
    return "; ".join(parts)


def _placement_as_configured(placement: dict, sizing) -> bool:
    """Whether *placement* (``Engine.gpu_placement``) is exactly what the
    configuration asked for: *sizing* (``Engine.gpu_sizing``) has mode
    ``"configured"`` (auto off or an explicit n_gpu_layers), at least
    ``min(configured layers, total)`` layers (every layer for a negative or
    "everything" value) were offloaded, and any routed experts in system RAM
    come from a configured n_cpu_moe, not one auto sizing chose."""
    if not (isinstance(sizing, dict) and sizing.get("mode") == "configured"):
        return False
    offloaded = placement.get("gpu_layers_offloaded")
    total = placement.get("gpu_layers_total")
    layers = sizing.get("layers")
    if not (isinstance(offloaded, int) and isinstance(total, int)
            and isinstance(layers, int)):
        return False
    if offloaded < (total if layers < 0 else min(layers, total)):
        return False
    moe = placement.get("moe_cpu_layers", 0)
    if moe and (sizing.get("n_cpu_moe_auto")
                or moe > int(sizing.get("n_cpu_moe") or 0)):
        return False
    return True


def _log_switch_placement(name: str, engine, evictions=()) -> None:
    """Log ``_describe_load_placement`` for a load switch_engine just
    committed: at WARNING when fewer than all layers landed on the GPU and
    that is not the configured placement (``_placement_as_configured``), else
    at INFO (a Mixture-of-Experts load with routed experts in system RAM
    included)."""
    from localm.debuglog import logger as _dbg
    line = "switch_engine: " + _describe_load_placement(name, engine, evictions)
    if _layers_moved_off_gpu(engine):
        _dbg.warning(line)
    else:
        _dbg.info(line)


def _layers_moved_off_gpu(engine) -> bool:
    """Whether fewer than all layers of *engine*'s load landed on the GPU
    and that is not the configured placement (``_placement_as_configured``)."""
    from localm.inference.engine import placement_moves_layers
    placement = getattr(engine, "gpu_placement", None)
    return (isinstance(placement, dict) and placement_moves_layers(placement)
            and not _placement_as_configured(placement,
                                             getattr(engine, "gpu_sizing", None)))


def _experts_chosen_in_ram(engine) -> int:
    """How many layers keep their routed experts in system RAM although the
    configuration did not ask for it (``Engine.gpu_placement``'s
    ``moe_cpu_layers`` with an auto-chosen ``n_cpu_moe``), else 0."""
    placement = getattr(engine, "gpu_placement", None)
    if not isinstance(placement, dict):
        return 0
    moe = placement.get("moe_cpu_layers")
    if not (isinstance(moe, int) and moe > 0):
        return 0
    sizing = getattr(engine, "gpu_sizing", None)
    if isinstance(sizing, dict) and sizing.get("mode") == "configured" \
            and not sizing.get("n_cpu_moe_auto") \
            and moe <= int(sizing.get("n_cpu_moe") or 0):
        return 0
    return moe


_GB = 1024 ** 3


def _announce_load_degraded(name: str, engine, on_status) -> None:
    """Tell the waiting caller, through *on_status*, that the load of *name*
    just committed runs partly on the CPU (``_layers_moved_off_gpu``, or the
    routed experts of layers in system RAM, ``_experts_chosen_in_ram``;
    ``offloaded`` then counts the layers wholly on the GPU) or reads
    its weights from disk (``Engine.mmap_state``: ``mmap_cpu_from_disk``,
    ``mmap_ram_short`` or ``mmap_read_failed``), as a ``load_degraded`` status. Nothing for a load
    that is not degraded or without *on_status*. A failure building or
    sending the status is logged at debug and never fails the load."""
    if on_status is None:
        return
    from localm.debuglog import logger as _dbg
    try:
        mmap_state = getattr(engine, "mmap_state", None)
        mmap_state = mmap_state if isinstance(mmap_state, dict) else {}
        from_disk = bool(mmap_state.get("mmap_cpu_from_disk")
                         or mmap_state.get("mmap_ram_short")
                         or mmap_state.get("mmap_read_failed"))
        moe = _experts_chosen_in_ram(engine)
        if not (_layers_moved_off_gpu(engine) or moe > 0 or from_disk):
            return
        placement = getattr(engine, "gpu_placement", None)
        placement = placement if isinstance(placement, dict) else {}
        offloaded = placement.get("gpu_layers_offloaded")
        if moe and isinstance(offloaded, int):
            offloaded = max(0, offloaded - moe)
        read = mmap_state.get("mmap_cpu_read_bytes")
        free = mmap_state.get("mmap_ram_available_bytes")
        read_gb = (read / _GB if from_disk and isinstance(read, int)
                   and isinstance(free, int) else None)
        free_gb = free / _GB if read_gb is not None and isinstance(free, int) else None
        from localm.inference.protocol import load_degraded_status
        on_status(load_degraded_status(
            name, offloaded, placement.get("gpu_layers_total"), read_gb, free_gb))
    except Exception as exc:
        _dbg.debug("switch_engine: the load_degraded status for '%s' was not "
                   "sent (%s: %s)", name, type(exc).__name__, exc)


def _announce_window_short(name: Optional[str], have, wanted, on_status) -> None:
    """Tell the waiting caller, through *on_status*, that the context window
    of *name* (None when it is not known) holds *have* tokens although *wanted* are needed, as a
    ``window_short`` status. A failure building or sending it is logged at
    debug and never fails the request."""
    if on_status is None:
        return
    from localm.debuglog import logger as _dbg
    try:
        from localm.inference.protocol import window_short_status
        on_status(window_short_status(int(have), int(wanted)))
    except Exception as exc:
        _dbg.debug("context: the window_short status for '%s' was not sent "
                   "(%s: %s)", name, type(exc).__name__, exc)


def _resolve_unnamed_model_name() -> str | None:
    """The model name an unnamed (or ``"localm"``-named) request currently
    resolves to - read-only, no loading or registry validation.

    Shared by get_engine's own fallback below and by ``GET /health``, so both
    agree on what "recoverable" means: /health must not report "no model" for
    a state chat already knows how to fix on the next request, and it must not
    duplicate this chain and risk the two silently drifting apart.
    ``_last_active_model_name`` covers the gap ``_default_model_name`` alone
    cannot: that one is write-once at startup (create_app) and never updated
    by a model switch, so a model switched to after boot and then evicted
    (unload_all_models keeps its Engine in _engines for lazy reload, but used
    to lose its name) would otherwise silently resolve back to the STARTUP
    model instead of the one actually in use."""
    return _active_model_name or _last_active_model_name or _default_model_name


def switch_under_way() -> Optional[str]:
    """The model that is being made the active one right now, or None."""
    under_way = list(_switches_in_flight)
    return under_way[-1] if under_way else None


def model_to_follow() -> Optional[str]:
    """The model a client that keeps to the server's choice asks for: the active one;
    while there is none, the one being made active; else the one an unnamed request
    gets. Reads names only."""
    return _active_model_name or switch_under_way() or _resolve_unnamed_model_name()


def model_loaded_last() -> Optional[str]:
    """The model in use, or the one that was until it was unloaded. None when there is none,
    when its load has not ended or failed, and for one that capability routing chose."""
    name = _active_model_name
    if name and not _is_reusable(_engines.get(name)):
        name = None
    name = name or _last_active_model_name
    return None if name in _routing_loaded else name


def load_registry_checked() -> tuple[dict, bool]:
    """``(registry, read_ok)``: the registry and whether an empty one is a
    genuine empty file rather than an unreadable one. Blocking file IO; never
    call it on the event loop thread."""
    from localm.config import REGISTRY_FILE, load_registry
    from localm.storekit import read_json_checked
    registry = load_registry()
    if registry:
        return registry, True
    return registry, read_json_checked(REGISTRY_FILE, {})[1]


def _holds_registered_name() -> bool:
    """Whether any model name this process holds (startup, active, last-active)
    was seen registered, so an empty registry could mean it was removed."""
    return any(n in _registered_seen for n in (
        _default_model_name, _active_model_name, _last_active_model_name) if n)


def prune_removed_models(registry: dict, read_ok: bool = False) -> bool:
    """Forget every model name this process still holds (the startup, active
    and last-active names) that *registry* no longer lists
    (:func:`_forget_removed_model`). An empty *registry* drops only a name this
    process saw registered, and only when *read_ok* says the empty registry was
    read successfully (:func:`load_registry_checked`). Never reads a file.
    Returns whether anything was dropped."""
    if not registry and not read_ok:
        return False
    dropped = False
    for held in {_default_model_name, _active_model_name, _last_active_model_name}:
        if (held and held not in registry and (registry or held in _registered_seen)
                and _forget_removed_model(held)):
            dropped = True
    return dropped


def _model_is_pinned(model_name: str | None) -> bool:
    """Whether the request named a model EXPLICITLY.

    The one discriminator behind the never-swap-an-explicit-pin rule, and the
    same test get_engine already uses to decide whether to resolve an unnamed
    request (peer_routing in routes/chat.py derives the same one independently).
    It lives here as a named function so capability routing cannot drift from
    the resolution path it gates: an empty/absent model, or the "localm"
    sentinel, is "no preference"; anything else is the user's choice."""
    name = (model_name or "").strip()
    return bool(name) and name != "localm"


def plan_capability_route(model_name: str | None, messages: list,
                          required_capabilities=None, *, pin_model=None,
                          min_context=None, autoswitch=None, resident_only=False):
    """The capability-routing decision for one request, without applying it.

    Blocking (registry read plus per-candidate capability probes), so an async
    caller must run it in an executor.

    Returns a ``RoutingDecision``. Its ``resolved`` differs from ``current``
    only when the request is not pinned: *pin_model* decides that when set,
    otherwise ``_model_is_pinned`` does, and ``plan_route`` refuses to move a
    pinned one, so a pinned request gets a decision that reports the gap and
    changes nothing. With ``pin_model=False`` a named *model_name* is the
    request's preferred model and is ``current``.

    Needs are derived from the request wherever the request already states them
    - an image part means vision, the prompt's estimated size means a context
    window - plus *required_capabilities* and *min_context* for what nothing in
    an OpenAI-shaped request can express. *autoswitch*, one of the autoswitch
    modes, replaces the ``model_autoswitch`` setting for this request; None
    leaves the setting in force. With *resident_only* the decision moves only
    to a resident model (``fit_resident_only``). A loaded engine confirmed to
    accept images does not count vision as a gap, whatever the registry records.

    Models with an accepted peer route count as resident, since answering with
    one loads nothing here.

    A model whose last load failed is left out of the candidates while
    ``_routing_latch`` holds it, and the decision's ``skipped`` names it. The
    model the request names, the active one and a model with an accepted peer
    route are never affected. The latch is read only once the request has a
    gap and is not pinned."""
    from localm import peer_routing
    from localm.inference import capability_routing as _cr
    from localm.model_manager import capabilities as _caps

    needs = _cr.request_needs(messages or [], required=required_capabilities or (),
                              min_context=min_context)
    named = (model_name or "").strip()
    if named == "localm":
        named = ""
    pinned = bool(pin_model) if pin_model is not None else _model_is_pinned(model_name)
    current = named or _resolve_unnamed_model_name()
    # list() first: this runs in an executor thread while the event loop can
    # be adding or evicting engines, and iterating the live dict would raise.
    live = list(_engines.items())
    resident = [n for n, e in live if getattr(e, "loaded", False)]
    peer_routes = peer_routing.list_routes()
    resident += [n for n in peer_routes if n not in resident]
    known = {}
    cur_engine = dict(live).get(current) if current else None
    if cur_engine is not None and getattr(cur_engine, "loaded", False):
        if getattr(cur_engine, "supports_images", False) is True:
            known[_caps.VISION] = True
        if getattr(cur_engine, "supports_audio", False) is True:
            known[_caps.AUDIO] = True

    def skip_set():
        return {n: s for n, s in _routing_latch.skipped().items()
                if n not in peer_routes}

    return _cr.plan_route(current, needs, pinned=pinned, resident=resident,
                          fit=(_cr.fit_resident_only(resident) if resident_only
                               else routing_fit_assessor(peers=peer_routes)),
                          current_known=known, skip=skip_set,
                          mode=_cr.coerce_autoswitch_mode(autoswitch) or _cr.configured_mode())


def _forget_removed_model(name: str) -> bool:
    """Drop this process's state for *name* when it left the registry
    (``localm rm`` ran in another process). A model that is loaded, whose path
    is not an absolute file path (a hub repo id), or that this process never saw
    registered and whose file still exists (a startup model given by path) is
    kept. Returns whether anything was dropped. Synchronous and in-memory only,
    like :func:`rekey_loaded_model`."""
    global _active_model_name, _default_model_name, _last_active_model_name, _engine, _inference_sem
    from pathlib import Path
    engine = _engines.get(name)
    if engine is not None and engine.loaded:
        return False
    if engine is None:
        if name not in _registered_seen:
            return False
    else:
        path = getattr(engine, "model_path", None)
        if not path or not Path(str(path)).is_absolute():
            return False
        if name not in _registered_seen and Path(str(path)).exists():
            return False
    _registered_seen.discard(name)
    _engines.pop(name, None)
    _routing_loaded.discard(name)
    if name in _engines_lru:
        _engines_lru.remove(name)
    _inference_sems.pop(name, None)
    _last_activity_per_model.pop(name, None)
    _last_request_per_model.pop(name, None)
    if _active_model_name == name:
        _active_model_name = None
        _engine = None
        _inference_sem = None
    if _last_active_model_name == name:
        _last_active_model_name = None
    if _default_model_name == name:
        _default_model_name = None
    return True


async def get_engine(model_name: str | None, *, load: bool = True,
                     activate: bool = True, skip_if_latched: bool = False,
                     routed: bool = False,
                     on_status: Optional[Callable[[str], None]] = None,
                     allow_embedding: bool = False,
                     spare_busy: bool = False,
                     caller: Optional[Request] = None,
                     only_loaded: bool = False,
                     keep_active: bool = False) -> Engine:
    """Resolve the engine for *model_name*, loading it if necessary. The 404 for
    an unknown name lists the registered ones only when *caller* is a request that
    may list models. An
    embedding-typed *model_name* (an embedding model, a reranker, a media text
    encoder) is refused with a 422 unless *allow_embedding*, which only
    /v1/embeddings sets.

    With ``load=False`` the resolved engine is returned WITHOUT forcing a load -
    for callers like /v1/embeddings whose backend may not need the model resident
    at all (a GGUF backend embeds via the dedicated embedder). The
    caller decides whether to load. Registration/resolution (and its 404) still
    apply.

    With ``activate=False`` the engine serves this one request without becoming
    the model an unnamed request resolves to: the active/default model is left
    as it was (see ``switch_engine``). Capability routing uses this.

    With ``skip_if_latched`` a model that is not resident is not loaded when its
    last load failed and that failure still applies: ``LoadSkipped`` is raised.
    Capability routing sets it for the models it chose, and ``routed`` (see
    ``switch_engine``; a resident model is returned as it is). A request that
    names the model and makes it active removes it from ``_routing_loaded``.

    A resident model left partly on the CPU whose ``_placement_heal_due`` holds, and one
    whose cards are no longer the chosen ones (``_cards_moved``), is passed to switch_engine,
    which reloads it, instead of being returned as it is. *on_status* and *spare_busy* are passed to switch_engine.

    With *only_loaded* (a request's ``load_model: false``) nothing is loaded or reloaded:
    a resident model is returned as it is, and any other name gets a 409.

    With *keep_active* (a request with ``FOLLOW_MODEL_HEADER``) *model_name* must be
    None: the model is ``model_to_follow()`` and the request never changes which
    model is active while one is.
    """
    global _engines, _engines_lru, _active_model_name, _default_model_name, _last_active_model_name, _inference_sems, _engine, _inference_sem

    if _runtime_hold is not None and not _answering_here.get():
        if on_status is not None:
            on_status(REPLACING_RUNTIME_STATUS)
        await _runtime_hold.wait()

    # Back-compat: if a test or script set _engine directly, import it into the multi-model dicts
    if _engine is not None and _engine.display_name not in _engines:
        _engines[_engine.display_name] = _engine
        _inference_sems[_engine.display_name] = _inference_sem or InferenceGate()
        if _engine.display_name not in _engines_lru:
            _engines_lru.append(_engine.display_name)
        if not _active_model_name:
            _active_model_name = _engine.display_name

    name = (model_name or "").strip()
    if not name or name == "localm":
        name = _resolve_unnamed_model_name()

    from localm.config import load_registry
    from localm.executor import get_plugin_executor
    registry = load_registry()
    read_ok = bool(registry)
    if not registry and _holds_registered_name():
        registry, read_ok = await asyncio.get_running_loop().run_in_executor(
            get_plugin_executor(), load_registry_checked)
    if prune_removed_models(registry, read_ok) and (not (model_name or "").strip() or (model_name or "").strip() == "localm"):
        name = _resolve_unnamed_model_name()

    # If no registry is populated, route all requests to the active/loaded engine (classic single-model mode)
    if not registry:
        active = _active_model_name or (_engine.display_name if _engine else None)
        if active:
            name = active
        else:
            name = name or _default_model_name
            if name != _default_model_name and name not in _engines:
                raise HTTPException(503, "No model loaded. Please load a model first.")

    if registry:
        unnamed = not (model_name or "").strip() or (model_name or "").strip() == "localm"
        while name and name not in registry and _forget_removed_model(name):
            name = _resolve_unnamed_model_name() if unnamed else name

    # Only enforce registration check if the registry is not empty
    if registry:
        if (name not in registry and name != _default_model_name
                and name != _active_model_name and name != _last_active_model_name):
            registered = (sorted(registry.keys()) if caller is not None
                          and caller_grants(caller, scopes.MODELS_READ) else [])
            msg = f"Model '{name}' is not registered."
            if registered:
                msg += f" Registered models in your library: {', '.join(registered)}. Use 'localm pull' to add a new model."
            raise HTTPException(404, msg)

    # A name that resolved to nothing (an empty/"localm" request with no active,
    # no remembered last-active, AND no default model - e.g. `gui --no-model`
    # with a populated registry and nothing ever loaded) must be an honest
    # 503, not fall through to switch_engine(None) -> get_model_info(None) ->
    # Path(None) TypeError -> HTTP 500.
    if not name:
        raise HTTPException(503, "No model is loaded and none was specified. "
                            "Load a model first or name one explicitly.")

    await _refuse_non_chat_model(name, registry, allow_embedding=allow_embedding)

    # Read again here: nothing below is awaited before the engine is taken.
    if keep_active:
        name = model_to_follow() or name
        activate = activate and (not _active_model_name or _active_model_name == name)

    # `not unloading`: never hand back (and let the caller pin) an engine that an
    # eviction/unload path is mid-freeing - that is the pin-arrives-during-the-
    # unload-await race. An engine flagged unloading falls through to switch_engine
    # below, which reloads it cleanly under its per-model semaphore (the unloader
    # holds that semaphore for the native free, so the reload serializes AFTER it).
    claim = activate and not routed and (model_name or "").strip() == name
    if claim:
        _routing_loaded.discard(name)
    protected = (_users_models(name) if routed or name in _routing_loaded
                 else frozenset())

    if (name in _engines and _engines[name].loaded
            and getattr(_engines[name], "unloading", False) is not True
            and not (load and not only_loaded
                     and (_placement_heal_due(name, _engines[name], protected)
                          or _cards_moved(_engines[name])))):
        if name in _engines_lru:
            _engines_lru.remove(name)
        _engines_lru.append(name)
        if activate:
            _active_model_name = name
            _engine = _engines[name]
            _inference_sem = _inference_sems.setdefault(name, InferenceGate())
        return _engines[name]

    if only_loaded:
        raise HTTPException(
            409, f"'{name}' does not answer now: it is not loaded in this LocaLM, and no "
            "other LocaLM answers with it. Nothing was loaded for this request.")

    if not load:
        # Return the engine object WITHOUT loading it: reuse a tracked (possibly
        # unloaded) engine, else build a fresh one via the factory. Does NOT go
        # through switch_engine, so no model is loaded and nothing is evicted.
        return _engines.get(name) or _build_engine(name, _engine_factory)

    res = await switch_engine(name, _engine_factory, preempt=False,
                              activate=activate, skip_if_latched=skip_if_latched,
                              routed=routed, on_status=on_status,
                              allow_embedding=allow_embedding, claim=claim,
                              spare_busy=spare_busy)
    if res.get("status") == "superseded":
        raise HTTPException(503, f"Model load was superseded by a newer request: {res.get('by')}")
    if res.get("status") == "cancelled":
        raise HTTPException(503, f"Model load was cancelled: {res.get('reason')}")

    return _engines[name]


def _add_vram_fields(result: dict, *, before, released, after, before_fresh: bool,
                     before_scope=None, before_status: str | None = None) -> None:
    """Add vram_freed/vram_before_bytes/vram_after_bytes to *result* when
    measurable (unchanged from before), plus an honest flag when the reading
    cannot be presented as current fact, rather than asserting a wrong
    number.

    ``before is None`` returns early and adds NOTHING - the benign case (a
    CPU-only box, or the Windows registry tier, which reports total but never
    free) where a completed probe simply has no free reading to give. That is not
    the fault this guards, and must not be dressed up as one: no VRAM telemetry is
    the normal, permanent state there, so saying nothing is the honest answer.

    THREE independent ways this reading can be wrong, and they are not the same bug:

    - NOT FRESH (``before_fresh`` false): the probe timed out, was busy or was
      inconclusive, so the 'before' value is a stale cached one (see
      _vram_free_reading). The note names which when ``before_status`` (the
      reading's ``discover.GPU_PROBE_*`` status) says.
    - AFTER UNVERIFIABLE (``released is None``): wait_for_vram_release() could not
      verify the outcome (the 'after' reading went unmeasurable), so ``vram_freed``
      is null rather than a false "VRAM did not drop", a claim a reading that
      never refreshed cannot support.
    - NOT DEVICE-SCOPED (``before_scope`` is FREE_SCOPE_PROCESS): the probe was
      perfectly fresh, but on this platform the driver reports only the CALLING
      process's own allocations. Since every GGUF load runs in an isolated worker
      subprocess (backends/gguf.py), the model's VRAM is in another process and
      simply absent from the number, so before/after read byte-identical, and
      vram_freed false, across a load/unload cycle that did free VRAM.

    All three are reported through the same flag because they mean the same thing to
    a caller (do not trust this number), but the note says which, so a bug report
    points at the right one."""
    if before is None:
        return
    from localm.discover import (FREE_SCOPE_PROCESS, GPU_PROBE_BUSY,
                                 GPU_PROBE_INCONCLUSIVE, GPU_PROBE_TIMEOUT)
    result.update(vram_freed=released, vram_before_bytes=before, vram_after_bytes=after)
    reasons = []
    if not before_fresh:
        notes: dict[str | None, str] = {
            GPU_PROBE_TIMEOUT: "the GPU probe timed out",
            GPU_PROBE_BUSY: "another GPU probe was still running (probe status busy)",
            GPU_PROBE_INCONCLUSIVE: ("the GPU probe could not ask every GPU source "
                                     "(probe status inconclusive)"),
        }
        what = notes.get(before_status, "the GPU probe timed out or was busy")
        reasons.append(
            f"{what} when this reading was taken, so it may reflect a stale "
            "cached value rather than the current state")
    if released is None:
        reasons.append(
            "the free-VRAM reading went unmeasurable after the unload, so whether "
            "VRAM was actually reclaimed could not be verified")
    if before_scope == FREE_SCOPE_PROCESS:
        reasons.append(
            "this GPU's driver reports only THIS process's own VRAM allocations, "
            "and the model is loaded in a separate worker process, so its memory "
            "is not counted in these figures")
    if reasons:
        result["vram_reading_uncertain"] = True
        result["vram_note"] = (
            "vram_before_bytes/vram_after_bytes/vram_freed may be wrong: "
            + "; ".join(reasons))


async def _unload_engine_off_loop(loop, engine, on_unloaded) -> None:
    """Run ``engine.unload()`` on the loop's default executor and call
    ``on_unloaded()`` on the loop once it has completed.

    Cancellation of the awaiting task: an unload still queued behind other
    executor work is cancelled and never runs; an unload already running is
    waited for (the caller's ``engine.unloading`` flag and per-model semaphore
    stay held), ``on_unloaded()`` still runs when it succeeded, and the
    CancelledError is then re-raised. A failure of a waited-for unload is
    reported at WARNING. See test_cancelling_a_running_unload_keeps_its_bookkeeping."""
    started = threading.Event()
    abandoned = threading.Event()
    finished = asyncio.Event()
    outcome: dict = {}

    def _run():
        started.set()
        try:
            if abandoned.is_set():
                return
            engine.unload()
            outcome["unloaded"] = True
        except BaseException as e:
            outcome["exc"] = e
            raise
        finally:
            _forget_routing_reading()
            try:
                loop.call_soon_threadsafe(finished.set)
            except RuntimeError:
                # The loop is closed: no coroutine is left to wake.
                pass

    try:
        await loop.run_in_executor(None, _run)
    except asyncio.CancelledError:
        abandoned.set()
        if started.is_set():
            # Further cancellation requests arriving while the native unload
            # runs are absorbed; the one caught above is re-raised afterwards.
            while True:
                try:
                    await finished.wait()
                    break
                except asyncio.CancelledError:
                    continue
            if "exc" in outcome:
                from localm.debuglog import logger as _dbg
                _dbg.warning("unloading %s failed after its caller stopped waiting: %s",
                             getattr(engine, "display_name", engine), outcome["exc"])
            if outcome.get("unloaded"):
                on_unloaded()
        raise
    if outcome.get("unloaded"):
        on_unloaded()


async def _wait_for_pin_clear(engine, *, timeout: float = 2.0,
                              poll_interval: float = 0.05) -> bool:
    """Poll ``engine.active_requests`` every *poll_interval* seconds until it
    reads 0, or *timeout* seconds elapse. Cancels nothing. Returns whether the
    pin is clear."""
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while loop.time() < deadline:
        active = getattr(engine, "active_requests", 0)
        if not (isinstance(active, int) and active > 0):
            return True
        await asyncio.sleep(poll_interval)
    active = getattr(engine, "active_requests", 0)
    return not (isinstance(active, int) and active > 0)


def _coder_sessions_using(name: str) -> list[str]:
    """Labels for live coder sessions currently BUSY and bound to model
    *name* - informational only, for a confirm_required message. Empty when
    no GUI is mounted (an API-only instance never sets
    _coder_session_manager) or none match. Never raises: a best-effort
    attribution probe must not turn an unload into a 500."""
    mgr = _coder_session_manager
    if mgr is None:
        return []
    try:
        mgr.reap_idle_in_background()
        infos = mgr.list(is_owner=True, reap=False)
    except Exception:
        return []
    return [f"a coder session in {info.get('cwd') or info.get('id')}"
           for info in infos if info.get("busy") and info.get("model") == name]


def _in_use_description(name: str, engine) -> str:
    """Human-readable "who is using this" for a confirm_required response.
    Best-effort: names what is KNOWN (a busy coder session bound to this
    model) and folds whatever residency can only see as a bare pin count
    into a generic remainder, rather than double-counting a coder session's
    own request against the raw active_requests total."""
    users = _coder_sessions_using(name)
    active = getattr(engine, "active_requests", 0)
    remaining = active if isinstance(active, int) else 0
    other = max(0, remaining - len(users))
    parts = list(users)
    if other:
        parts.append(f"{other} other active request{'s' if other != 1 else ''}")
    return " and ".join(parts) if parts else "still in use"


def _has_requests_in_flight(engine) -> bool:
    """Whether *engine* has requests in flight: an int ``active_requests``
    above 0 (anything else, such as a bare test double, reads as idle)."""
    active = getattr(engine, "active_requests", 0)
    return isinstance(active, int) and active > 0


def _unload_busy_confirm_detail(name: str, engine) -> str:
    """The ``confirm_required`` detail for unloading model *name* while
    *engine* still has requests in flight."""
    return (f"'{name}' is in use ({_in_use_description(name, engine)}); "
            "unloading it anyway stops it and cuts off the reply it is writing")


def user_unloads(model: str | None) -> None:
    """A request unloads *model*, or every model (None): it is not loaded again after a
    replacement of the runtime."""
    global _reload_after
    if model is None or model == _reload_after:
        _reload_after = None


def _side_models() -> list:
    """The loaded embedding, rerank and speech models of this process. Takes no lock."""
    from localm.inference import embedder, reranker, speech
    return [m for m in (getattr(embedder, "_EMBEDDER", None), getattr(reranker, "_RERANKER", None),
                        getattr(speech, "_ENGINE", None)) if m is not None]


def _release_reader_of_all() -> Callable[[], Optional[int]]:
    """What reads the free bytes of the cards every loaded model lies on now
    (``localm.vram.cards_of``), of the cards chosen now where those are not known."""
    from localm.vram import cards_of, live_free_on
    loaded = [e for e in (*_engines.values(), _engine) if getattr(e, "loaded", False) and not _holds_no_vram(e)]
    return live_free_on(cards_of(*loaded, *_side_models()))


async def unload_all_models(*, force: bool = False, media: bool = False,
                            keep: frozenset = frozenset()) -> dict:
    """Release every currently-loaded model from GPU/CPU memory and wait until
    VRAM is actually reclaimed (see ``localm.vram.wait_for_vram_release`` - the
    driver-hang guard: otherwise a media model can load on top of a
    not-yet-freed LLM and exceed total VRAM).

    Extracted from the ``POST /v1/models/unload`` route so it has exactly ONE
    implementation, reused by two callers with two different auth models: the
    owner-scoped ``/v1/models/unload`` route (``MODELS_WRITE``), and the
    requester-vouched ``POST /v1/instances/cooperate-unload`` (a
    sibling localm instance asking THIS one to free VRAM - multi-instance GPU
    coordination, see ``localm.gpu_registry``).

    Without *force*, nothing is cancelled: a chat model with requests in
    flight gets up to ``_wait_for_pin_clear``'s timeout (one wait shared by
    every busy model) to finish on its own, and one still in use after that
    stays loaded with its requests running, listed in ``skipped_in_use`` and
    described in ``confirm_required``; a busy embedding, reranker or speech
    model is skipped and described the same way, under its kind. With
    *force*, every generation on a busy chat model is cancelled
    (``residency.cancel_all``) and it is unloaded, and a busy embedding,
    reranker or speech model is stopped and unloaded.
    See test_unload_all_never_cancels_a_busy_model_before_asking.

    The chat models named in *keep* stay loaded and are named nowhere in the result.

    With *media*, this process's native media runtimes (the image/video worker
    and the music runtime, ``localm.vram.stop_idle_native_media``) are stopped
    too when no job is using them. One that a job is using is left running,
    with or without *force*, and listed in ``skipped_in_use`` and
    ``media_left_running``, never in ``confirm_required``.

    Returns ``{"status", "model", "unloaded_models", "unloaded_other",
    "embedder_unloaded", ...vram fields}``: *status* is ``"unloaded"``,
    ``"in_use"`` (nothing released, something skipped) or
    ``"already_unloaded"``; ``unloaded_models`` names the chat models
    released, ``unloaded_other`` the kinds of the other models and runtimes
    released (``"embedding model"``, ``"reranker model"``, ``"speech model"``,
    ``"native image/video worker"``, ``"native music runtime"``), and
    ``embedder_unloaded`` is whether an embedding, reranker or speech model was
    released. ``skipped_in_use`` (names and kinds left loaded) is present only
    when something was skipped; ``confirm_required`` (each skipped model that
    *force* would stop, mapped to what is using it) only when there is one; and
    ``media_left_running`` (each media runtime left running, mapped to
    ``"busy"`` when a job is using it or ``"failed"`` when the stop did not
    take) only when there is one."""
    global _active_model_name, _last_active_model_name, _engine, _inference_sem
    loop = asyncio.get_running_loop()
    from localm.vram import (cards_of, free_on, free_reading_status, live_free_on,
                             wait_for_vram_release)
    from localm.inference import embedder as _embedder_mod

    cpu_only_names = {n for n, e in list(_engines.items())
                      if e.loaded and _holds_no_vram(e)}
    cards = cards_of(*_side_models(), *([None] if media else []),
                     *(e for n, e in list(_engines.items())
                       if e.loaded and n not in cpu_only_names and n not in keep))
    reading: list = []
    if not await _only_cpu_only_chat_loaded(loop, cpu_only_names, media):
        reading.append(await loop.run_in_executor(None, free_on, cards))

    async def _before_vram_release() -> None:
        # Takes the free-VRAM reading before the first release that can free
        # VRAM, when the CPU-only check skipped it. See
        # test_a_model_holding_vram_loaded_during_the_check_still_waits.
        if not reading:
            reading.append(await loop.run_in_executor(None, free_on, cards))

    unloaded_models = []
    skipped_in_use = []
    unloaded_other: list[str] = []
    confirm_required: dict[str, str] = {}

    def _reset_active_pointers():
        global _active_model_name, _last_active_model_name, _engine, _inference_sem
        if _active_model_name:
            # The Engine stays in _engines above for exactly this: a lazy
            # reload on the next request. Keep its NAME alive too, or nothing
            # can resolve an unnamed request back to it (see
            # _last_active_model_name / _resolve_unnamed_model_name).
            _last_active_model_name = _active_model_name
        _active_model_name = None
        _engine = None
        _inference_sem = None

    try:
        embedder_was_loaded = await _unload_engines_and_embedder(
            loop, _embedder_mod, unloaded_models, skipped_in_use,
            confirm_required=confirm_required, unloaded_other=unloaded_other,
            force=force, cpu_only_names=cpu_only_names,
            before_vram_release=_before_vram_release, keep=keep)
    except asyncio.CancelledError:
        # The caller stopped waiting: an engine already unloaded above still
        # gets the pointer reset the normal path does below.
        if _active_model_name in unloaded_models:
            _reset_active_pointers()
        raise

    # Update compatibility pointers - but NOT if the active engine was a pinned
    # one left loaded above, since clearing it would strand the in-flight
    # request's active model.
    if _active_model_name not in skipped_in_use and _active_model_name not in keep:
        _reset_active_pointers()

    media_left_running: dict[str, str] = {}
    media_stopped = False
    if media:
        from localm.vram import (MEDIA_STOPPED, loaded_native_media_runtimes,
                                 stop_idle_native_media)
        if not reading and await loop.run_in_executor(None, loaded_native_media_runtimes):
            await _before_vram_release()
        outcomes = await loop.run_in_executor(None, stop_idle_native_media)
        for kind, outcome in outcomes.items():
            if outcome == MEDIA_STOPPED:
                unloaded_other.append(kind)
                media_stopped = True
            else:
                skipped_in_use.append(kind)
                media_left_running[kind] = outcome

    released_anything = bool(unloaded_models) or embedder_was_loaded or media_stopped
    freed_vram = (embedder_was_loaded or media_stopped
                  or any(n not in cpu_only_names for n in unloaded_models))
    before_reading = reading[0] if reading else (None, True, None)
    before, before_fresh, before_scope = before_reading
    if before is not None and freed_vram:
        released, after = await loop.run_in_executor(
            None, lambda: wait_for_vram_release(live_free_on(cards), before_bytes=before))
    else:
        released, after = 0, before

    if released_anything:
        status = "unloaded"
    elif skipped_in_use:
        status = "in_use"          # nothing freed: every loaded model is pinned
    else:
        status = "already_unloaded"
    result = {
        "status": status,
        "model": unloaded_models[0] if unloaded_models else "none",
        "unloaded_models": unloaded_models,
        "unloaded_other": unloaded_other,
        "embedder_unloaded": embedder_was_loaded,
    }
    if skipped_in_use:
        result["skipped_in_use"] = skipped_in_use
    if confirm_required:
        # A model still in use after the wait, described for the caller to
        # show before it retries with force=True.
        result["confirm_required"] = confirm_required
    if media_left_running:
        result["media_left_running"] = media_left_running
    _add_vram_fields(result, before=before, released=released, after=after,
                     before_fresh=before_fresh, before_scope=before_scope,
                     before_status=free_reading_status(before_reading))
    return result


async def _unload_engines_and_embedder(loop, _embedder_mod, unloaded_models,
                                       skipped_in_use, *,
                                       confirm_required: dict,
                                       unloaded_other: list,
                                       force: bool = False,
                                       cpu_only_names: frozenset | set = frozenset(),
                                       before_vram_release=None,
                                       keep: frozenset = frozenset()) -> bool:
    """The releasing half of ``unload_all_models``: unload every loaded chat
    engine not named in *keep* that is idle, or every one with *force* (appending to
    *unloaded_models* / *skipped_in_use* / *confirm_required*), then the
    shared embedding model, the resident reranker and the resident speech
    model (appending their kinds, such as ``"embedding model"``, to
    *unloaded_other* / *skipped_in_use* / *confirm_required*). Without
    *force*, cancels nothing: first waits once, for every busy engine at the
    same time, for its requests to finish on their own, then skips any engine
    that has requests in flight when its turn comes, and skips a busy
    embedding, reranker or speech model at once. With *force*, cancels a busy
    engine's generations (``residency.cancel_all``) before unloading it, and
    stops a busy embedding, reranker or speech model (``reset_*(force=True)``:
    its worker is stopped and its requests in flight fail). Returns whether
    anything other than a chat engine was released.

    *before_vram_release*, when given, is awaited before each release that can
    free VRAM: a chat engine not named in *cpu_only_names*, and the embedding,
    reranker and speech models."""
    if not force:
        busy = [e for n, e in list(_engines.items())
                if n not in keep and e.loaded and _has_requests_in_flight(e)]
        if busy:
            await asyncio.gather(*(_wait_for_pin_clear(e) for e in busy))
    for name in list(_engines.keys()):
        engine = _engines[name]
        if name in keep or not engine.loaded:
            continue
        if before_vram_release is not None and name not in cpu_only_names:
            await before_vram_release()
            if not engine.loaded:
                continue
        if _has_requests_in_flight(engine):
            if not force:
                skipped_in_use.append(name)
                confirm_required[name] = _in_use_description(name, engine)
                continue
            residency.cancel_all(name)
        sem = _inference_sems.setdefault(name, InferenceGate())
        # Flag BEFORE acquiring the semaphore so no request that arrives after the
        # pin check above can take get_engine's fast path and pin this engine while
        # we free it (the pin-arrives-during-the-unload-await window); such a
        # request then blocks on the same semaphore and reloads cleanly afterwards.
        # Cleared in finally so the kept-in-_engines engine reloads lazily.
        engine.unloading = True
        try:
            async with exclusively(sem):
                def _unloaded(name=name):
                    unloaded_models.append(name)
                    if name in _engines_lru:
                        _engines_lru.remove(name)
                await _unload_engine_off_loop(loop, engine, _unloaded)
        finally:
            engine.unloading = False

    # Release the shared embedder too - a separate lifecycle from _engines (see
    # localm.inference.embedder's module docstring): it is loaded independently
    # by RAG/memory/coder-episode callers via get_embedder(), never through
    # switch_engine, so nothing else in "Unload all" would reach it.
    #
    # loaded_dim()/active_requests() MUST run in the executor, not directly on
    # this coroutine: get_embedder() can hold embedder._LOCK for the full
    # duration of an IsolatedEmbedder native/subprocess load (up to its load
    # timeout), and both of those accessors block on that same lock. A
    # synchronous call here would freeze the WHOLE event loop - every other
    # request this server is serving - for that entire window, not just this
    # coroutine. Executor-offloading them, like every other blocking call in
    # this function, keeps the wait local to this one coroutine instead.
    async def _release(kind: str, active_fn, reset_fn) -> None:
        if before_vram_release is not None:
            await before_vram_release()
        if await loop.run_in_executor(
                None, functools.partial(reset_fn, force=force)):
            unloaded_other.append(kind)
            return
        skipped_in_use.append(kind)
        active = await loop.run_in_executor(None, active_fn)
        detail = (f"{active} active request{'s' if active != 1 else ''}" if active > 0
                  else "still in use")
        confirm_required[kind] = (f"{confirm_required[kind]} and {detail}"
                                  if kind in confirm_required else detail)

    # reset_embedder(force=False) checks active_requests()==0 and clears the
    # embedder in ONE locked step: IsolatedEmbedder.embed() pins
    # active_requests without taking embedder._LOCK. Every embedder, reranker
    # and speech reader runs in the executor: each blocks on its module lock,
    # which a load holds for its whole duration.
    if await loop.run_in_executor(None, _embedder_mod.loaded_dim) is not None:
        await _release("embedding model", _embedder_mod.active_requests,
                       _embedder_mod.reset_embedder)
    from localm.inference import reranker as _reranker_mod
    if await loop.run_in_executor(None, _reranker_mod.is_loaded):
        resident = await loop.run_in_executor(None, _reranker_mod.reranker_info)
        await _release(resident["kind"] if resident else "reranker model",
                       _reranker_mod.active_requests, _reranker_mod.reset_reranker)
    from localm.inference import speech as _speech_mod
    if await loop.run_in_executor(None, _speech_mod.is_loaded):
        await _release("speech model", _speech_mod.active_requests,
                       _speech_mod.reset_speech)
    return bool(unloaded_other)


async def _unload_embedder_if_matches(name: str, loop, *,
                                      force: bool = False) -> Optional[dict]:
    """If *name* is a registered model whose path matches the currently-loaded
    shared embedder, release it and report the freed VRAM - the targeted-unload
    counterpart to ``unload_all_models``'s embedder release above.

    The embedder is a separate lifecycle from ``_engines`` (see
    ``localm.inference.embedder``'s module docstring): ``unload_one_model``'s
    own ``_engines.get(name)`` lookup can never find it, so without this a
    resident embedding model registered under its own name (the common case:
    a `localm pull`-ed GGUF selected as the embedding model) showed as
    "loaded" on the Models page yet its per-row Unload button was a silent
    no-op. Matched by resolved PATH, not by name/config, so it is correct
    regardless of how ``embedding_model`` was originally resolved (an explicit
    path, a registered name, or a known key) - what matters is which file is
    actually resident. Returns None when *name* is not the embedder, so the
    caller falls back to its normal "already_unloaded" outcome for a genuinely
    untracked/never-loaded chat model; ``{"status": "in_use"}`` while an embed
    request is in flight, unless *force*, which stops the embedder and fails
    its requests in flight (``reset_embedder(force=True)``)."""
    from localm.inference import embedder as _embedder_mod
    # Executor-offloaded, not a direct call: get_embedder() can hold
    # embedder._LOCK for the full duration of an IsolatedEmbedder
    # native/subprocess load, and loaded_path() blocks on that same lock. A
    # synchronous call here would freeze the WHOLE event loop for that window
    # (same hazard as unload_all_models's loaded_dim() call - see its comment).
    emb_path = await loop.run_in_executor(None, _embedder_mod.loaded_path)
    if emb_path is None:
        return None
    from pathlib import Path
    from localm.config import load_registry
    from localm.model_manager import _entry_path
    entry_path = _entry_path(load_registry().get(name))
    if entry_path is None:
        return None
    try:
        if Path(entry_path).resolve() != Path(emb_path).resolve():
            return None
    except OSError:
        return None

    # Honor the in-flight-request pin: a request mid-embed() must not have its
    # embedder freed out from under it. Report it as still in use instead of a
    # lying "unloaded", matching unload_one_model's own pinned-chat-engine check
    # just below.
    #
    # TWO layers, mirroring switch_engine's own chat-engine eviction (its LRU
    # scan's active_requests==0 check, THEN a synchronous defensive re-check
    # right before it commits): the cheap active_requests() precheck here runs
    # before the free_on() hardware probe below, which runs in an
    # executor and can take up to discover._GPU_PROBE_DEADLINE seconds.
    # reset_embedder(force=False) is what actually authorizes the close,
    # atomically re-checking active_requests()==0 under embedder._LOCK in the
    # SAME step as the close - never a separate unlocked active_requests() call
    # ahead of an unconditional reset_embedder(), which would leave a TOCTOU
    # window since IsolatedEmbedder.embed() pins active_requests without taking
    # embedder._LOCK - so a pin arriving in the gap between this precheck and
    # the actual close is still caught. Both calls are executor-offloaded for
    # the same reason as loaded_path() above: each blocks on embedder._LOCK,
    # which get_embedder() can hold for the length of an IsolatedEmbedder load,
    # and a synchronous call here would freeze the whole event loop.
    embedder_active = await loop.run_in_executor(None, _embedder_mod.active_requests)
    if embedder_active > 0 and not force:
        return {"status": "in_use", "model": name, "vram_freed": 0}

    from localm.vram import (cards_of, free_on, free_reading_status, live_free_on,
                             wait_for_vram_release)

    cards = cards_of(getattr(_embedder_mod, "_EMBEDDER", None))
    before_reading = await loop.run_in_executor(None, free_on, cards)
    before, before_fresh, before_scope = before_reading
    cleared = await loop.run_in_executor(
        None, functools.partial(_embedder_mod.reset_embedder, force=force))
    if not cleared:
        return {"status": "in_use", "model": name, "vram_freed": 0}
    if before is not None:
        released, after = await loop.run_in_executor(
            None, lambda: wait_for_vram_release(live_free_on(cards), before_bytes=before))
    else:
        released, after = 0, before
    result = {"status": "unloaded", "model": name, "was_active": False}
    _add_vram_fields(result, before=before, released=released, after=after,
                     before_fresh=before_fresh, before_scope=before_scope,
                     before_status=free_reading_status(before_reading))
    return result


async def _unload_reranker_if_matches(name: str, loop, *,
                                      force: bool = False) -> Optional[dict]:
    """If *name* is a registered model whose path matches the resident reranker,
    release it and report the freed VRAM - the reranker counterpart to
    ``_unload_embedder_if_matches``. Matched by resolved PATH. Returns None when
    *name* is not the resident reranker; ``{"status": "in_use"}`` while a rerank
    request is in flight, unless *force*, which stops it and fails its requests
    in flight (``reset_reranker(force=True)``).

    Every reranker reader runs in an executor: each takes the reranker lock,
    which a load holds for its whole duration. ``active_requests()`` is checked
    before the VRAM probe, and ``reset_reranker(force=False)`` re-checks it
    atomically with the release."""
    from localm.inference import reranker as _reranker_mod
    info = await loop.run_in_executor(None, _reranker_mod.reranker_info)
    if info is None:
        return None
    from pathlib import Path
    from localm.config import load_registry
    from localm.model_manager import _entry_path
    entry_path = _entry_path(load_registry().get(name))
    if entry_path is None:
        return None
    try:
        if Path(entry_path).resolve() != Path(info["path"]).resolve():
            return None
    except OSError:
        return None

    if not force and await loop.run_in_executor(None, _reranker_mod.active_requests) > 0:
        return {"status": "in_use", "model": name, "vram_freed": 0}

    from localm.vram import (cards_of, free_on, free_reading_status, live_free_on,
                             wait_for_vram_release)

    cards = cards_of(getattr(_reranker_mod, "_RERANKER", None))
    before_reading = await loop.run_in_executor(None, free_on, cards)
    before, before_fresh, before_scope = before_reading
    cleared = await loop.run_in_executor(
        None, functools.partial(_reranker_mod.reset_reranker, force=force))
    if not cleared:
        return {"status": "in_use", "model": name, "vram_freed": 0}
    if before is not None:
        released, after = await loop.run_in_executor(
            None, lambda: wait_for_vram_release(live_free_on(cards), before_bytes=before))
    else:
        released, after = 0, before
    result = {"status": "unloaded", "model": name, "was_active": False}
    _add_vram_fields(result, before=before, released=released, after=after,
                     before_fresh=before_fresh, before_scope=before_scope,
                     before_status=free_reading_status(before_reading))
    return result


async def _unload_speech_if_matches(name: str, loop, *,
                                    force: bool = False) -> Optional[dict]:
    """If *name* is a registered model whose path matches the resident speech
    model, release it and report the freed VRAM. Returns None when *name* is not
    the resident speech model; ``{"status": "in_use"}`` while a synthesis is in
    flight, unless *force*, which stops it and fails its requests in flight
    (``reset_speech(force=True)``). Every speech reader runs in an executor: each takes the speech lock,
    which a load holds for its whole duration."""
    from localm.inference import speech as _speech_mod
    info = await loop.run_in_executor(None, _speech_mod.speech_info)
    if info is None:
        return None
    from pathlib import Path
    from localm.config import load_registry
    from localm.model_manager import _entry_path
    entry_path = _entry_path(load_registry().get(name))
    if entry_path is None:
        return None
    try:
        if Path(entry_path).resolve() != Path(info["path"]).resolve():
            return None
    except OSError:
        return None

    if not force and await loop.run_in_executor(None, _speech_mod.active_requests) > 0:
        return {"status": "in_use", "model": name, "vram_freed": 0}

    from localm.vram import (cards_of, free_on, free_reading_status, live_free_on,
                             wait_for_vram_release)

    cards = cards_of(getattr(_speech_mod, "_ENGINE", None))
    before_reading = await loop.run_in_executor(None, free_on, cards)
    before, before_fresh, before_scope = before_reading
    cleared = await loop.run_in_executor(
        None, functools.partial(_speech_mod.reset_speech, force=force))
    if not cleared:
        return {"status": "in_use", "model": name, "vram_freed": 0}
    if before is not None:
        released, after = await loop.run_in_executor(
            None, lambda: wait_for_vram_release(live_free_on(cards), before_bytes=before))
    else:
        released, after = 0, before
    result = {"status": "unloaded", "model": name, "was_active": False}
    _add_vram_fields(result, before=before, released=released, after=after,
                     before_fresh=before_fresh, before_scope=before_scope,
                     before_status=free_reading_status(before_reading))
    return result


async def unload_one_model(name: str, *, force: bool = False) -> dict:
    """Release ONE currently-loaded model from GPU/CPU memory, leaving any
    other loaded models untouched - the targeted counterpart to
    ``unload_all_models()`` (same VRAM-release wait, just scoped to a single
    engine). Clears the active-model
    pointers only when *name* was the active model, so unloading a background
    (loaded-but-not-active) model never disturbs the one actually serving
    requests. A *name* that is registered but not currently loaded is a
    no-op success (idempotent, matching unload_all_models()'s "nothing to do"
    case), not an error - callers that need to reject an unknown model name
    outright should check the registry themselves before calling this.

    An engine with requests in flight: without *force*, nothing is
    cancelled; waits for its requests to finish on their own
    (``_wait_for_pin_clear``) and unloads it when they do, else returns
    ``{"status": "confirm_required", "model": name, "detail": ...}`` with the
    model loaded and its requests running, for the caller to confirm before
    retrying with *force*. With *force*, cancels every generation on it
    (``residency.cancel_all``) and unloads it at once (``engine.unload()``
    kills the isolated worker if it does not exit within its own grace
    period). See test_unload_one_never_cancels_a_busy_model_before_asking.

    A busy embedding, reranker or speech model named by *name*: without
    *force*, returns ``{"status": "in_use", "model": name, "vram_freed": 0}``
    with it loaded; with *force*, stops it (its requests in flight fail) and
    unloads it."""
    global _active_model_name, _last_active_model_name, _engine, _inference_sem
    loop = asyncio.get_running_loop()
    from localm.vram import (cards_of, free_on, free_reading_status, live_free_on,
                             wait_for_vram_release)

    engine = _engines.get(name)
    if engine is None or not engine.loaded:
        embedder_result = await _unload_embedder_if_matches(name, loop, force=force)
        if embedder_result is not None:
            return embedder_result
        reranker_result = await _unload_reranker_if_matches(name, loop, force=force)
        if reranker_result is not None:
            return reranker_result
        speech_result = await _unload_speech_if_matches(name, loop, force=force)
        if speech_result is not None:
            return speech_result
        return {"status": "already_unloaded", "model": name}
    if _has_requests_in_flight(engine):
        if force:
            residency.cancel_all(name)
        elif not await _wait_for_pin_clear(engine):
            return {"status": "confirm_required", "model": name,
                    "detail": _unload_busy_confirm_detail(name, engine)}

    sem = _inference_sems.setdefault(name, InferenceGate())
    # Flag BEFORE acquiring the semaphore so no request that arrives after the pin
    # check above can fast-path-pin this engine while we free it (the pin-arrives-
    # during-the-unload-await window); such a request blocks on the same
    # semaphore and reloads cleanly afterwards. Cleared in finally so the
    # kept-in-_engines engine reloads lazily. No await may come between this
    # flag and taking the semaphore; the VRAM reading is taken under it.
    engine.unloading = True
    try:
        async with exclusively(sem):
            cards = cards_of(engine)
            if _holds_no_vram(engine):
                before_reading = (None, True, None)
            else:
                before_reading = await loop.run_in_executor(None, free_on, cards)
            before, before_fresh, before_scope = before_reading
            await loop.run_in_executor(None, engine.unload)
            if name in _engines_lru:
                _engines_lru.remove(name)
    finally:
        engine.unloading = False

    was_active = _active_model_name == name
    if was_active:
        if _active_model_name:
            # The Engine stays in _engines above for exactly this: a lazy
            # reload on the next request. Keep its NAME alive too, same as
            # unload_all_models, or nothing can resolve an unnamed request
            # back to it (see _last_active_model_name / _resolve_unnamed_model_name).
            _last_active_model_name = _active_model_name
        _active_model_name = None
        _engine = None
        _inference_sem = None

    if before is not None:
        released, after = await loop.run_in_executor(
            None, lambda: wait_for_vram_release(live_free_on(cards), before_bytes=before))
    else:
        released, after = 0, before

    result = {"status": "unloaded", "model": name, "was_active": was_active}
    _add_vram_fields(result, before=before, released=released, after=after,
                     before_fresh=before_fresh, before_scope=before_scope,
                     before_status=free_reading_status(before_reading))
    return result


async def unload_models_of_backend_plugin(plugin_name: str) -> list[dict]:
    """Unload every loaded model whose backend was built by an inference
    backend that *plugin_name* registered (``Engine.backend_plugin``). Each
    goes through ``unload_one_model``: it first waits for its requests in
    flight to finish, and is unloaded with *force* when they do not. Returns
    one ``unload_one_model`` result per model, in ``_engines`` order; an
    unload that raises is logged at WARNING and reported as
    ``{"status": "error", "model": name, "detail": ...}``, and the remaining
    models are still unloaded."""
    results = []
    for name, engine in list(_engines.items()):
        if not getattr(engine, "loaded", False):
            continue
        if getattr(engine, "backend_plugin", None) != plugin_name:
            continue
        try:
            result = await unload_one_model(name)
            if result.get("status") == "confirm_required":
                result = await unload_one_model(name, force=True)
        except Exception as e:
            from localm.debuglog import logger as _dbg
            _dbg.warning("plugin %s: unloading model %s, which runs on its "
                           "inference backend, failed (%s: %s)",
                           plugin_name, name, type(e).__name__, e)
            result = {"status": "error", "model": name,
                      "detail": f"{type(e).__name__}: {e}"}
        results.append(result)
    return results


# Monotonic timestamp of the last inference request, for the optional idle-unload
# loop (config "idle_unload_seconds"). Touched at the start of each inference
# endpoint, like Ollama's keep_alive (measured from the last request).
_last_activity: float = time.monotonic()
_last_activity_per_model: dict[str, float] = {}
_last_request_per_model: dict[str, float] = {}


_IN_USE_RECENT_S = 120.0
MODEL_IN_USE_RETRY_S = 15


def _busy_model_names(*, exclude: str = "") -> list[str]:
    """Names of the resident models other than *exclude* that are answering a
    request now."""
    out = []
    for n, e in list(_engines.items()):
        active = getattr(e, "active_requests", 0)
        if n != exclude and isinstance(active, int) and active > 0:
            out.append(n)
    return out


def models_in_use(names) -> list[str]:
    """Those of *names* that are resident and answering a request, or whose
    last request started or ended less than ``_IN_USE_RECENT_S`` seconds ago.
    Loading a model is not a request."""
    now = time.monotonic()
    busy = set(_busy_model_names())
    out = []
    for n in names:
        if n not in _engines:
            continue
        last = _last_request_per_model.get(n)
        if n in busy or (last is not None and now - last < _IN_USE_RECENT_S):
            out.append(n)
    return out


def models_in_use_unloaded_by(name: str) -> list[str]:
    """The models in use (``models_in_use``) that loading *name* would unload,
    as routing measures it (``routing_fit_assessor``); empty when *name* is
    already resident. Blocking; must not run on the event loop thread."""
    if _is_reusable(_engines.get(name)):
        return []
    fit = routing_fit_assessor()([name]).get(name)
    return models_in_use(fit.evicts_user if fit is not None else ())


def model_in_use_refusal(model: str, in_use) -> HTTPException:
    """The 503 for a request that would load *model* and unload the models in
    *in_use*: ``Retry-After`` and ``X-Localm-Model-In-Use`` naming them."""
    names = ", ".join(in_use)
    return HTTPException(
        503, f"{model} is not loaded now: loading it unloads {names}, which is in use. "
        "Retry later.",
        headers={"Retry-After": str(MODEL_IN_USE_RETRY_S),
                 "X-Localm-Model-In-Use": ",".join(in_use)})


def _touch_activity(name: str | None = None) -> None:
    """Record that an inference request just arrived (resets the idle timer)."""
    global _last_activity, _last_activity_per_model
    now = time.monotonic()
    _last_activity = now
    if name:
        _last_activity_per_model[name] = now
        _last_request_per_model[name] = now


def rekey_loaded_model(old_name: str, new_name: str) -> bool:
    """Re-key every in-memory record of a loaded model's identity after its
    registry entry was renamed *old_name* -> *new_name*, so a still-loaded/
    serving engine is not orphaned under its old name.

    This is load-bearing, not cosmetic: ``active_model()`` reads
    ``_engine.display_name``, and the GUI's remove-model guard is exactly
    ``req.model == active_model()`` - without this re-key, renaming the
    active model would leave that guard comparing the NEW registry name
    against the engine's stale OLD display_name, so it would never match and
    the GUI could delete the file out from under the model still serving
    requests.

    A synchronous, in-memory-only op (dict/list mutation, no I/O, no
    ``await``), so it is safe to call directly from an async route body: on
    a single-threaded event loop nothing else can interleave between the pop
    and the re-insert. Returns whether an ENGINE was re-keyed: False when
    *old_name* had none, which is the common case, since renaming a model
    that was never loaded in this process needs no engine bookkeeping.

    The startup and last-active POINTERS are corrected either way, before
    that early return, because they are wrong the moment the registry moves
    regardless of what is in the engine map. Measured live, on a server
    started with the renamed model: a stale ``_default_model_name`` puts a
    ghost row for the old name into ``GET /v1/models`` (list_models adds the
    startup name when the registry lacks it) and makes ``get_engine``'s
    registration check at ``name != _default_model_name`` accept a request
    for a name the registry no longer has, instead of answering the honest
    404. ``_last_active_model_name`` is the same shape one step along:
    ``_resolve_unnamed_model_name`` falls back to it after a full eviction,
    so an unnamed request would resolve to a name that no longer exists."""
    global _active_model_name, _default_model_name, _last_active_model_name
    if old_name in _registered_seen:
        _registered_seen.discard(old_name)
        _registered_seen.add(new_name)
    if _default_model_name == old_name:
        _default_model_name = new_name
    if _last_active_model_name == old_name:
        _last_active_model_name = new_name
    engine = _engines.pop(old_name, None)
    if engine is None:
        return False
    if old_name in _routing_loaded:
        _routing_loaded.discard(old_name)
        _routing_loaded.add(new_name)
    engine.display_name = new_name
    _engines[new_name] = engine
    if old_name in _engines_lru:
        _engines_lru[_engines_lru.index(old_name)] = new_name
    if _active_model_name == old_name:
        _active_model_name = new_name
    sem = _inference_sems.pop(old_name, None)
    if sem is not None:
        _inference_sems[new_name] = sem
    ts = _last_activity_per_model.pop(old_name, None)
    if ts is not None:
        _last_activity_per_model[new_name] = ts
    ts = _last_request_per_model.pop(old_name, None)
    if ts is not None:
        _last_request_per_model[new_name] = ts
    return True


async def rename_registered_model(model: str, new_name_raw: str) -> dict:
    """Change a model's display name AND re-key the live engine, in that order,
    in ONE process. The single entry point every rename route uses.

    The re-key is not bookkeeping that can be added later by whoever remembers:
    until it runs, the registry holds the new name while the engine map is
    still keyed on the old one, and every name-keyed check downstream then asks
    about a name nothing is under. Pairing the two here means a route cannot
    perform half of it. Renaming from OUTSIDE this process cannot do the second
    half at all, which is why ``localm rename`` asks a running server to call
    this rather than moving the registry entry behind its back.

    Raises HTTPException (404 unregistered, 400 no usable name or the write
    failed, 409 name taken) so both the /v1 and the GUI route answer identically.
    Returns the response body: status, the old name, the sanitized new name, and
    notes (empty unless first-time reference recording could not finish).
    """
    from localm import model_ids
    from localm.config import load_registry
    from localm.executor import get_plugin_executor
    from localm.model_manager import rename_model_with_notes
    from localm.model_manager.registry import _sanitized_or_empty

    registry = load_registry()
    if model not in registry:
        raise HTTPException(404, f"Model not registered: {model}")
    # Sanitizing happens server-side, so the collision check and the eventual
    # response must both speak the sanitized name, not the raw text the caller
    # sent: prechecking the raw name would let a collision through, and
    # answering with the raw name would name an entry that does not exist.
    new_name = _sanitized_or_empty(new_name_raw)
    if not new_name:
        raise HTTPException(400, "A model name needs at least one letter or digit.")
    if new_name != model and new_name in registry:
        raise HTTPException(409, f"Name already taken: {new_name}")
    loop = asyncio.get_running_loop()
    try:
        renamed, notes = await loop.run_in_executor(
            get_plugin_executor(), rename_model_with_notes, model, new_name_raw)
    except Exception as e:
        raise HTTPException(400, f"Rename failed: {e}") from e
    if not renamed:
        # rename_model_with_notes distinguishes "vanished" from "name taken" in
        # its own console output, but only the bool crosses the executor
        # boundary - re-derive which race it lost.
        if model not in load_registry():
            raise HTTPException(404, f"Model not registered: {model}")
        raise HTTPException(409, f"Name already taken: {new_name}")
    # Synchronous, in-memory only (no await) - safe to call directly on the
    # event loop right after the executor call above returns.
    rekey_loaded_model(model, new_name)
    if new_name != model:
        model_ids.notify_renamed(model, new_name)
    return {"status": "renamed", "model": model, "new_name": new_name,
            "notes": notes}


def loaded_engine_holding_model_file(model: str, registry: dict | None = None,
                                     going=(), delete_file: bool | None = None):
    """Whether removing registry entry *model* would delete a file that a LOADED
    engine in THIS PROCESS is holding. Returns None only when that is
    POSITIVELY RULED OUT; otherwise a
    :class:`~localm.model_manager.registry.ModelFileHold` naming the engine
    responsible.

    Turns this process's residents (``_engines`` plus the ``_engine``
    singleton, which can hold a startup engine outside the map) into
    ``(key, model_path)`` pairs and delegates the actual hold policy to
    :func:`localm.model_manager.registry.engine_holding_model_file` - the
    single implementation shared with the MCP server's own ``EngineCache``,
    so the two processes cannot independently drift on the same question.

    Pass *registry* to reuse a load the caller has already done. *going* and
    *delete_file* go to that function. Does filesystem I/O, so callers on the event loop
    run it in the executor.
    """
    from localm.config import load_registry
    from localm.model_manager.registry import engine_holding_model_file

    reg = load_registry() if registry is None else registry
    # Snapshot: _engines is mutated by loads/evictions on the event loop while
    # this runs in a worker thread, and iterating it live would raise.
    engines = [(k, e) for k, e in list(_engines.items())
               if getattr(e, "loaded", False)]
    # _engine is normally the same object as _engines[active], but a startup
    # (`localm serve <path.gguf>`) or test-injected engine can sit outside the
    # map - and it is holding the file just as hard.
    if (_engine is not None and getattr(_engine, "loaded", False)
            and not any(e is _engine for _, e in engines)):
        engines.append((getattr(_engine, "display_name", "") or model, _engine))
    candidates = [(k, getattr(e, "model_path", None)) for k, e in engines]
    return engine_holding_model_file(model, reg, candidates, going, delete_file)


def _sanitize_client_context(raw) -> dict:
    """Reduce an untrusted GUI ``client`` payload to a safe, bounded dict for a bug
    report: only known string fields (capped) plus a capped list of console-error
    strings. Anything else is dropped. Returns {} for non-dict / empty input."""
    if not isinstance(raw, dict):
        return {}
    out: dict = {}
    for field in ("userAgent", "page", "viewport", "appVersion"):
        val = raw.get(field)
        if isinstance(val, (str, int, float)) and str(val).strip():
            out[field] = str(val)[:500]
    console = raw.get("console")
    if isinstance(console, list):
        errs = [str(e)[:1000] for e in console if isinstance(e, (str, int, float))]
        if errs:
            out["console"] = errs[-40:]
    return out


def _idle_unload_ttl() -> int:
    """Configured idle-unload TTL in seconds (0 = disabled), read live so a
    Settings change applies without a restart. A bad value falls back to 0, and
    so does a settings read too slow to finish on the event loop
    (``ConfigReadSlow``, logged at debug): the caller checks again later."""
    from localm.config import ConfigReadSlow, load_config
    try:
        return max(0, int(load_config().get("idle_unload_seconds", 0) or 0))
    except (TypeError, ValueError):
        return 0
    except ConfigReadSlow as e:
        from localm.debuglog import logger as _dbg
        _dbg.debug("idle-unload: skipping this check: %s", e)
        return 0


async def _idle_unload_once(ttl: int) -> bool:
    """One idle check: unload the model if it has been idle for >= ttl seconds.
    Returns True if it unloaded. Does NO sleeping (the loop owns cadence), so the
    decision is unit-testable without waiting.

    The unload runs UNDER the inference semaphore so it can never free the native
    context mid-decode (that crashes the GPU driver), and the idle time is
    re-checked inside the lock so a request that arrived while we waited for the
    lock cancels the unload. The next inference reloads the model lazily."""
    global _active_model_name, _last_active_model_name, _engine, _inference_sem
    if ttl <= 0:
        return False
        
    targets = dict(_engines)
    if _engine is not None and _engine.display_name not in targets:
        targets[_engine.display_name] = _engine
        
    if not targets:
        return False
        
    loop = asyncio.get_running_loop()
    unloaded_any = False
    
    for name, engine in list(targets.items()):
        if engine is None or not engine.loaded:
            continue

        # The _last_activity fallback below is intentional, not a leftover: it is
        # only ever reached for an engine that was assigned to `_engine` directly
        # without going through switch_engine's registration (a test/script
        # setting _engine, or a genuinely single-model/direct-path startup with
        # an empty registry - see _switch_load_budget's docstring).
        # In that mode there is only ONE model, ever, so "the last activity of
        # any request" and "the last activity of THIS model" are the same fact -
        # falling back to it is correct, not a cross-model leak. A model loaded
        # via switch_engine always has its OWN entry from the instant it is
        # registered (seeded there), so in the multi-model case this fallback is
        # never reached at all.
        last_act = _last_activity_per_model.get(name, _last_activity)
        if (time.monotonic() - last_act) < ttl:
            continue
            
        if getattr(engine, "active_requests", 0) > 0:
            continue
            
        sem = _inference_sems.get(name) or _inference_sem or InferenceGate()
        async with exclusively(sem):
            # Recheck under the lock
            last_act = _last_activity_per_model.get(name, _last_activity)
            if not (engine.loaded and (time.monotonic() - last_act) >= ttl):
                continue
            if getattr(engine, "active_requests", 0) > 0:
                continue
                
            idle_s = int(time.monotonic() - last_act)
            # Flag for the duration of the native free so no request that slips in
            # after the active_requests recheck above can take get_engine's fast
            # path and pin this engine while it is being freed (the pin-arrives-
            # during-the-unload-await window). Cleared in finally so the
            # kept-in-_engines engine reloads lazily on the next request.
            engine.unloading = True
            try:
                await loop.run_in_executor(None, engine.unload)
            finally:
                engine.unloading = False

            # Keep the (now-unloaded) Engine in _engines so the next request
            # reloads it lazily with its ORIGINAL constructor settings (n_ctx /
            # n_gpu_layers / device / mmproj), and so a direct-path served model
            # (display name not in the registry, unbuildable by the factory) is
            # not lost. Only drop it from the LRU (no VRAM
            # while unloaded); keep its inference semaphore for a concurrent reload.
            if name in _engines_lru:
                _engines_lru.remove(name)

            if _engine is engine:
                _engine = None
            if _active_model_name == name:
                if _active_model_name:
                    # Same reasoning as unload_one_model/unload_all_models: capture
                    # the name before it is possibly cleared below, so a still-idle
                    # server with nothing left in _engines_lru can still resolve an
                    # unnamed request (see _last_active_model_name /
                    # _resolve_unnamed_model_name). Harmless when the LRU fallback
                    # below keeps a real active model instead, since that value
                    # wins over _last_active_model_name automatically.
                    _last_active_model_name = _active_model_name
                _active_model_name = _engines_lru[-1] if _engines_lru else None
                _engine = _engines[_active_model_name] if _active_model_name else None
                _inference_sem = _inference_sems.get(_active_model_name) if _active_model_name else None
                
            from localm.debuglog import logger as _dbg
            _dbg.info("idle-unload: freed %s after %ds idle (ttl=%ds); it reloads "
                      "on the next request", engine.display_name, idle_s, ttl)
            unloaded_any = True

    return unloaded_any


async def _idle_unload_loop() -> None:
    """Free the model from VRAM after `idle_unload_seconds` of no inference.

    Opt-in (default 0 = disabled). Runs as a lifespan background task; the actual
    decision lives in `_idle_unload_once`. A transient error is logged (RULE 5:
    surface, do not swallow) instead of killing the loop."""
    from localm import auth
    while True:
        try:
            await asyncio.get_running_loop().run_in_executor(None, auth.drop_dead_own_keys)
        except Exception as e:
            from localm.debuglog import logger as _dbg
            _dbg.warning("saved keys of ended LocaLM keys not removed (%s)", type(e).__name__)
        ttl = _idle_unload_ttl()
        if ttl <= 0:
            # Disabled: poll occasionally so enabling it at runtime takes effect.
            await asyncio.sleep(30)
            continue
        # Check within the TTL, but not too hot and not too slow.
        await asyncio.sleep(max(5, min(ttl, 30)))
        try:
            await _idle_unload_once(ttl)
        except Exception:
            from localm.debuglog import logger as _dbg
            _dbg.warning("idle-unload check failed (continuing)", exc_info=True)


_found_checker_lock = threading.Lock()


def offer_found_models(app, registry: dict) -> None:
    """Start the check of the models of *registry* that were found in a folder and not
    checked since (``found_scan.Checker``). Does nothing without a job manager; a failure is
    logged."""
    from localm.debuglog import logger as _dbg
    try:
        jobs = getattr(app.state, "jobs", None)
        if jobs is None:
            return
        from localm.model_manager.found_scan import Checker
        with _found_checker_lock:
            if getattr(app.state, "found_checker", None) is None:
                app.state.found_checker = Checker(jobs, _loads_or_answers)
        app.state.found_checker.offer(registry)
    except Exception:  # noqa: BLE001 - logged; the models stay marked as not checked.
        _dbg.warning("the check of new models did not start", exc_info=True)


def _loads_or_answers() -> bool:
    """Whether a chat model loads or answers, or this server is ending."""
    engines = [*_engines.values(), *([_engine] if _engine is not None else [])]
    return _stopping() or bool(_loads_in_flight) or any(
        getattr(e, "loading", False) or getattr(e, "active_requests", 0) > 0 for e in engines)


_MODEL_LIST_RETRY_S = 5.0


async def _read_model_list_until_read() -> None:
    """While the start left the model list unread (start note "model_list_unread"),
    read the models folder again every _MODEL_LIST_RETRY_S, setting a damaged list
    aside; once a read succeeds the note goes. Returns at once without that note."""
    from localm import startnotes
    from localm.debuglog import logger as _dbg
    if not any(n["kind"] == "model_list_unread" for n in startnotes.notes()):
        return
    from localm.config import ConfigUnreadable, set_aside_damaged_registry
    from localm.model_manager import sync_models_dir

    def read() -> None:
        try:
            sync_models_dir(backfill_mmproj=False)
        except ConfigUnreadable:
            if not set_aside_damaged_registry():
                raise
            sync_models_dir(backfill_mmproj=False)

    loop = asyncio.get_running_loop()
    while True:
        await asyncio.sleep(_MODEL_LIST_RETRY_S)
        try:
            await loop.run_in_executor(None, read)
        except Exception as e:  # tried again; the page keeps its note
            _dbg.debug("the model list still cannot be read: %s", e)
            continue
        startnotes.drop("model_list_unread")
        return


async def _mmproj_backfill_once(app) -> None:
    """Run ``model_manager.sync_models_dir()`` (its default
    ``backfill_mmproj=True``) exactly once, off the event loop - a bounded
    one-shot, not a loop like its lifespan siblings - and then start the check of
    models it found. Any outcome is logged, never printed to a console."""
    loop = asyncio.get_running_loop()
    from localm.debuglog import logger as _dbg
    try:
        from localm.model_manager import sync_models_dir
        result = await loop.run_in_executor(None, sync_models_dir)
        if result.mmproj_backfilled:
            _dbg.info("vision-projector backfill: %d model(s) backfilled",
                      result.mmproj_backfilled)
        if result.note:
            _dbg.debug("model sync note: %s", result.note)
        from localm.config import load_registry
        await loop.run_in_executor(None, lambda: offer_found_models(app, load_registry()))
    except Exception as e:
        _dbg.debug("vision-projector backfill failed (continuing): %s", e)



async def _hang_heartbeat_loop() -> None:
    """Bump _hb_monotonic every _HEARTBEAT_INTERVAL_S so the off-loop watchdog
    thread can tell when the single event loop has stopped making progress (a
    hang), and records every late tick in _hb_stalls so a request can report the
    loop stall that overlapped it. The ONLY steady-state cost is one wakeup per
    interval."""
    global _hb_monotonic
    expected = None
    while True:
        now = time.monotonic()
        if expected is not None and now - expected > _STALL_RECORD_MIN_S:
            _hb_stalls.append((expected, now))
        _hb_monotonic = now
        expected = now + _HEARTBEAT_INTERVAL_S
        await asyncio.sleep(_HEARTBEAT_INTERVAL_S)


def _trace_gate(ask):
    """A callable giving *ask*'s answer, asked again only when config.json was
    written since the last call. Between two writes a call reads no config, so a
    thread that holds the config does not hold up the caller."""
    seen: list = []

    def _allowed() -> bool:
        from localm import config
        try:
            st = os.stat(config.CONFIG_FILE)
            stamp = (st.st_mtime_ns, st.st_size, st.st_ino)
        except OSError:
            stamp = None
        if not seen or seen[0][0] != stamp:
            seen[:] = [(stamp, ask())]
        return seen[0][1]
    return _allowed


def _stall_trace_writer(path_fn, may_write=None):
    """A ``StallWatch`` trace sink appending each stall record to one hang trace
    file, ``path_fn()`` called once, on the first record written. *may_write*,
    when given, is asked for each record; a record it refuses is not written."""
    state: dict = {}

    def _write(text: str) -> None:
        if may_write is not None and not may_write():
            return
        path = state.get("path")
        if path is None:
            path = state["path"] = path_fn()
        from localm.debuglog import open_log_stream
        with open_log_stream(path) as fh:
            fh.write(f"\n{text}\n")
    return _write


# The event loop thread's ident, set at lifespan startup; None before that and
# after shutdown.
_hang_loop_thread: Optional[int] = None


def _write_thread_stacks(fh, loop_thread: Optional[int]) -> None:
    """Write every thread's stack to *fh*: first a line naming what the event
    loop thread (*loop_thread*, else ``_hang_loop_thread``) was in, then each
    thread with its name, ident and daemon flag, the event loop thread first
    (``_stall_watch.format_stacks``). Falls back to
    ``faulthandler.dump_traceback`` when that fails."""
    import faulthandler
    try:
        from localm.inference import _stall_watch as _sw
        loop = loop_thread if loop_thread is not None else _hang_loop_thread
        stacks = _sw.live_frames()
        stacks.pop(threading.get_ident(), None)
        entries = _sw.thread_entries(stacks, loop)
        text = f"{_sw.loop_summary(entries)}\n{_sw.format_stacks(entries)}"
    except Exception:
        fh.write("(thread stack formatting failed; raw dump follows)\n")
        faulthandler.dump_traceback(file=fh, all_threads=True)
        return
    fh.write(text)


def _start_hang_watchdog(threshold: float, trace_path, *, poll: float = 1.0,
                         loop_thread: Optional[int] = None, may_write=None):
    """Start a plain (NON-async) daemon thread that watches the heartbeat. When
    the event loop has not ticked in `threshold`s it is blocked, so dump ALL
    thread stacks to `trace_path` via faulthandler - the only way to see what a
    fully-wedged loop is stuck in, because this thread runs OUTSIDE the loop.
    Polls every `poll`s (tests lower it for speed). Returns (stop_event, thread)
    for teardown; the thread OWNS its file and closes it on exit. *may_write*,
    when given, is asked at each stall; while it answers False nothing is
    written. Each dump
    names what the event loop thread (`loop_thread`, else `_hang_loop_thread`)
    was in and lists that thread first (see _write_thread_stacks).

    The trace file is opened LAZILY, only when the first stall is detected, so a
    healthy run (the overwhelming common case, since this is on by default) never
    creates a file at all. Never blocks: it only waits on an Event, subtracts two
    numbers, and appends to a file."""
    import traceback

    stop = threading.Event()

    def _run() -> None:
        fh = None
        last_dump = None
        write_failed = False
        try:
            while not stop.wait(poll):
                if _hb_monotonic is None:
                    # Cold start: the heartbeat task has not ticked even once
                    # yet (see the comment above _hb_monotonic's declaration).
                    # There is no prior tick to measure a stall AGAINST, so
                    # skip rather than dump against a fabricated baseline -
                    # the same "no reading yet, never a fake one" choice
                    # _loop_lag_seconds() makes.
                    #
                    # NOT COSMETIC: proven by reverting this guard and running
                    # this loop against a real cold start. Without it, `lag =
                    # time.monotonic() - _hb_monotonic` raises an uncaught
                    # TypeError (subtracting from None) on the very first
                    # poll, which crashes this daemon thread outright - a dead
                    # thread looks identical to a healthy quiet one from the
                    # outside, so hang detection would be silently disabled
                    # for the rest of the process with no signal to anyone.
                    # Do not remove this check as redundant.
                    continue
                lag = time.monotonic() - _hb_monotonic
                if lag < threshold or (may_write is not None and not may_write()):
                    continue
                now = time.monotonic()
                # Throttle: a long freeze yields a handful of snapshots, not one/sec.
                # `is not None` (not a 0.0 sentinel): time.monotonic() is boot-relative,
                # so a real 0.0 baseline would wrongly suppress the FIRST dump within
                # the first ~30s of uptime.
                if last_dump is not None and now - last_dump < max(30.0, threshold * 3):
                    continue
                last_dump = now
                try:
                    if fh is None:   # lazy: create the file only on a real stall
                        from localm.debuglog import open_log_stream
                        fh = open_log_stream(trace_path)
                    fh.write(
                        f"\n===== LOCALM HANG WATCHDOG: event loop stalled {lag:.1f}s "
                        f"(pid {os.getpid()}, {time.strftime('%Y-%m-%d %H:%M:%S')}) =====\n")
                    try:
                        _write_thread_stacks(fh, loop_thread)
                    except Exception:
                        # Fallback: pure-Python walk of every thread's frames.
                        for tid, frame in sys._current_frames().items():
                            fh.write(f"\n--- thread {tid} ---\n")
                            fh.write("".join(traceback.format_stack(frame)))
                    fh.flush()
                except Exception as e:
                    # The watchdog must never crash the process it is diagnosing.
                    if not write_failed:
                        write_failed = True
                        try:
                            from localm.debuglog import logger as _dbg
                            _dbg.warning("hang watchdog: could not write the stall "
                                         "trace to %s: %s", trace_path, e)
                        except Exception:
                            pass
        finally:
            if fh is not None:
                try:
                    fh.close()
                except Exception:
                    pass

    t = threading.Thread(target=_run, name="localm-hang-watchdog", daemon=True)
    t.start()
    return stop, t


# Human-facing hooks for the hang ALARM (localm/inference/_hang_alarm.py -
# the detect/surface/recover pipeline, distinct from the forensic stack-dump
# thread above). The GUI replaces these with the native
# status window's own red-error/ready transitions via set_hang_surface();
# headless serve keeps the console default so the terminal running the
# server still shows the state change. logger.critical is already emitted by
# the alarm itself before calling these, so the hooks only need to be the
# human-visible half.
def _default_hang_surface(text: str) -> None:
    try:
        from localm.console import console
        console.print(f"[bold red]HANG ALARM:[/bold red] {text}")
    except Exception:
        pass


def _default_hang_recovered() -> None:
    try:
        from localm.console import console
        console.print("[green]Hang alarm cleared - server responding again.[/green]")
    except Exception:
        pass


_hang_surface_hooks: dict = {
    "surface": _default_hang_surface,
    "recovered": _default_hang_recovered,
}


def set_hang_surface(surface, recovered) -> None:
    """Route hang-alarm surfacing somewhere a user actually looks (the GUI
    wires the native status window here). Must be thread-safe callables: the
    alarm invokes them from its own daemon thread."""
    _hang_surface_hooks["surface"] = surface
    _hang_surface_hooks["recovered"] = recovered


# The running event loop, captured at lifespan startup for _hang_dump's
# async-task section (a plain thread cannot resolve it on its own).
_hang_dump_loop = None


def _hang_dump(reason: str) -> None:
    """Forensic stack snapshot on a NEW hang incident, into the same
    per-run trace file the stall watchdog uses - under the same privacy gate
    (_diagnostics_allowed), because it writes stack frames to disk. The alarm
    calls this once per distinct incident; detection/surfacing themselves are
    NOT gated on this (they write nothing sensitive anywhere).

    Two sections: every THREAD, the event loop thread first
    (_write_thread_stacks - where a wedged executor job is visible), then every asyncio TASK with its await stack, because a
    purely-async wedge (a coroutine parked
    on an await that never completes) does not exist on any thread and is
    invisible to faulthandler. The task section is gathered ON the loop
    (call_soon_threadsafe) with a short wait: in the starvation class the
    loop is healthy by definition so it returns instantly, and in the
    frozen-loop class it times out and is skipped - the thread section
    already shows the freeze itself."""
    if not _diagnostics_allowed():
        return
    from localm.debuglog import hang_trace_path
    with open(hang_trace_path(), "a", encoding="utf-8",
              errors="backslashreplace") as fh:
        fh.write(f"\n===== LOCALM HANG ALARM: {reason} (pid {os.getpid()}, "
                 f"{time.strftime('%Y-%m-%d %H:%M:%S')}) =====\n")
        _write_thread_stacks(fh, None)
        loop = _hang_dump_loop
        if loop is None or loop.is_closed():
            return
        lines: list = []
        done = threading.Event()

        def _capture_tasks() -> None:
            # Task.get_stack() reports only the OUTERMOST coroutine's
            # suspension frame (it never follows cr_await), which for a
            # wedged request shows the middleware wrapper and hides the
            # handler line that actually matters. Walk the await chain by
            # hand so the record ends at the exact line the coroutine is
            # parked on, plus the primitive it is awaiting.
            try:
                for task in asyncio.all_tasks(loop):
                    lines.append(f"\n--- task {task.get_name()} ---\n")
                    obj = task.get_coro()
                    depth = 0
                    while obj is not None and depth < 40:
                        frame = (getattr(obj, "cr_frame", None)
                                 or getattr(obj, "gi_frame", None)
                                 or getattr(obj, "ag_frame", None))
                        if frame is not None:
                            code = frame.f_code
                            lines.append('  File "%s", line %d, in %s\n' % (
                                code.co_filename, frame.f_lineno,
                                code.co_name))
                        nxt = (getattr(obj, "cr_await", None)
                               or getattr(obj, "gi_yieldfrom", None)
                               or getattr(obj, "ag_await", None))
                        if nxt is None and frame is None:
                            lines.append(f"  awaiting: {obj!r}\n")
                        obj = nxt
                        depth += 1
            except Exception:
                lines.append("    (task capture failed)\n")
            finally:
                done.set()

        try:
            loop.call_soon_threadsafe(_capture_tasks)
        except RuntimeError:
            return   # loop shutting down
        if done.wait(2.0):
            fh.write("\n----- asyncio tasks (await stacks) -----\n")
            fh.writelines(lines)
        else:
            fh.write("\n----- asyncio tasks: NOT CAPTURED (loop did not "
                     "respond in 2s - consistent with a frozen loop; see "
                     "the thread section above) -----\n")


def _hang_restart_action(app) -> None:
    """Recovery action for the hang alarm: the same in-place re-exec restart
    as the tray Restart button (_do_restart), hardened for a process that is
    currently misbehaving. The graceful path (engine unloads, embedder
    release, VRAM-release wait) is lock-free and bounded by design, but
    "bounded" is a claim about code on a box that is provably wedged, so it
    gets a hard window, after which the re-exec happens anyway with only the
    steps that cannot block: the lock-free embedder-worker release (an
    orphaned worker survives execv holding VRAM), the crash-marker disarm (so
    the next boot does not misreport this recovery as a crash), a log flush,
    and the same fd non-inheritance marking (_mark_fds_noninheritable) the
    graceful path uses before its own os.execv."""
    port = getattr(app.state, "instance_port", None)
    instance_id = getattr(app.state, "instance_id", None)

    from localm import bugreport as _guard_state
    armed = instance_id is not None and _guard_state.armed_instance_id() == instance_id
    ran: list = []

    def _graceful() -> None:
        try:
            ran.append(_do_restart(port=port, instance_id=instance_id, frozen=True))
        except Exception:
            _dbg_swallow("graceful restart during hang recovery failed; "
                         "forcing re-exec", level="warning")

    t = threading.Thread(target=_graceful, name="localm-hang-restart",
                         daemon=True)
    t.start()
    t.join(45.0)
    # Another restart is under way or keeps trying, or a stop ended this one.
    if (card_restart.is_set() or ran == [False] or restart_waiting
            or _stopped_meanwhile(instance_id, armed)):
        return
    # _do_restart ends in os.execv, which never returns - so reaching this
    # line at all means the graceful path raised or wedged. Force it.
    from localm.debuglog import logger as _dbg
    _dbg.critical("graceful restart did not complete in 45s; forcing re-exec")
    try:
        from localm.inference import embedder as _embedder_mod
        _embedder_mod.release_for_exit()
    except Exception:
        _dbg_swallow("embedder release during forced restart failed")
    try:
        from localm.inference import reranker as _reranker_mod
        _reranker_mod.release_for_exit()
    except Exception:
        _dbg_swallow("reranker release during forced restart failed")
    try:
        from localm.inference import speech as _speech_mod
        _speech_mod.release_for_exit()
    except Exception:
        _dbg_swallow("speech worker release during forced restart failed")
    watched = instance_id is not None and _same_version()
    if not watched:
        try:
            from localm import bugreport
            bugreport.disarm_crash_guard(instance_id=instance_id)
        except Exception:
            _dbg_swallow("crash-guard disarm during forced restart failed")
    try:
        from localm.debuglog import flush_log_handlers
        flush_log_handlers()
    except Exception:
        pass
    _mark_fds_noninheritable()
    _set_restart_env()
    _execv_restart(port, instance_id, watched=watched, armed=armed)


def _diagnostics_allowed() -> bool:
    """Whether localm may write an AUTOMATIC diagnostic trace right now: the
    log/full session modes, or privacy mode with ``keep_diagnostics`` on.
    Alias of :func:`localm.audit.diagnostics_allowed`, which also gates the
    crash guard's trace file and crash report (localm.bugreport)."""
    from localm.audit import diagnostics_allowed
    return diagnostics_allowed()


# Optional bearer-token auth - enabled when LOCALM_API_KEY is set.
_bearer_scheme = HTTPBearer(auto_error=False)

# The browser GUI authenticates with an HttpOnly session cookie whose value is
# an OPAQUE session id (localm.sessions), NOT the API key - page JS cannot read it,
# and rolling the key does not invalidate it. Cookie-sourced auth on a state change
# must also carry a CSRF token in this header, an HMAC DERIVED from the session
# (csrf_token_for / _csrf_ok) fetched via GET /api/session, so it is always in
# lockstep with the session and cannot desync (there is NO separate CSRF cookie).
# The Authorization-header path (CLI / SDK / coder) cannot be forged cross-site and
# is therefore CSRF-exempt.
SESSION_COOKIE = "localm_session"


# An unqualified or port-named session cookie, as older builds set them.
_OLDER_SESSION_COOKIE = re.compile(rf"{SESSION_COOKIE}(_[0-9]{{1,5}})?")


def _session_cookie_names(request) -> tuple[str, str]:
    """This install's session cookie name for *request*'s scheme, and the one for
    the other scheme (http, https)."""
    from localm import sessions
    from localm.config import instance_id
    tag = hashlib.sha256(
        f"localm-session-cookie:{instance_id()}:{sessions.data_folder_id()}".encode(
            "utf-8", "surrogatepass")).hexdigest()[:12]
    plain = f"{SESSION_COOKIE}_{tag}"
    tls = f"{plain}_tls"
    return (tls, plain) if request.url.scheme == "https" else (plain, tls)


def session_cookie_name(request) -> str:
    """This install's session cookie name: ``SESSION_COOKIE`` plus a short hash
    of ``config.instance_id()`` and the data folder (``sessions.data_folder_id``), with
    ``_tls`` appended over https. Browsers share cookies across the ports of one
    host, so the name is the install's and not the port's; http and https use two
    names because a browser does not let an http response replace a Secure cookie
    of the same name."""
    return _session_cookie_names(request)[0]


def _presented_session_cookies(request) -> dict[str, str]:
    """The non-empty cookies in *request* under a session cookie name of this
    install (either scheme) or of an older build. A cookie of another install with
    its own name is never among them."""
    names = set(_session_cookie_names(request))
    return {n: v.strip() for n, v in request.cookies.items()
            if (n in names or _OLDER_SESSION_COOKIE.fullmatch(n)) and v.strip()}


def _older_build_choice(values) -> str:
    """The session id that counts of *values*, the ones older builds' cookies carry:
    the newest when every one is a live session, otherwise one that is not live."""
    newest, issued = "", -1.0
    for value in dict.fromkeys(values):
        rec = _valid_session(value)
        if rec is None:
            return value
        if rec["issued"] > issued:
            newest, issued = value, rec["issued"]
    return newest


def session_cookie_value(request) -> str:
    """The session id presented by *request*. Under this install's own cookie name
    only that one counts, live or not; without it the one under the other scheme's
    name; without both: ``_older_build_choice``. "" when none is presented. Decided
    once per request."""
    chosen = getattr(request.state, "localm_session_id", None)
    if isinstance(chosen, str):
        return chosen
    presented = _presented_session_cookies(request)
    own, other = _session_cookie_names(request)
    chosen = (presented.get(own) or presented.get(other)
              or _older_build_choice(presented.values()))
    request.state.localm_session_id = chosen
    return chosen


def _set_session_cookie(request, response, sid: str, others) -> None:
    """Set this install's session cookie to *sid* on *response* (HttpOnly,
    SameSite=Strict, Secure over https, kept for ``SESSION_MAX_AGE``) and delete
    the cookies named in *others*."""
    secure = request.url.scheme == "https"
    own = session_cookie_name(request)
    response.set_cookie(own, sid, httponly=True, secure=secure, samesite="strict",
                        path="/", max_age=SESSION_MAX_AGE)
    for name in others:
        if name != own:
            response.delete_cookie(name, path="/", httponly=True, secure=secure,
                                   samesite="strict")


def start_session(request, response, *, key_hash: Optional[str], **snapshot) -> str:
    """Log this browser in: end every other session of this install the request
    presents, except one under the other scheme's name that the same key minted,
    mint a session (``sessions.create`` with *key_hash* and *snapshot*), set its
    cookie on *response* and delete the cookies of the ended ones. Returns the
    session id. Raises a 503 ``HTTPException``, with no session made, when the
    presented sessions could not be ended or the new one not stored, and a 401
    one, with the new session ended and no cookie set, when the key is no longer
    accepted after the session was stored: with *owner_key_minted*, *key_hash*
    is not that of the owner key in effect, else *key_hash* names a key that
    :func:`_valid_session` would refuse. Reads no session store. Blocking."""
    from localm import sessions
    presented = _presented_session_cookies(request)
    _own, other = _session_cookie_names(request)
    ending = set(presented.values())
    rec = sessions.lookup(presented.get(other))
    if rec is not None and key_hash and rec["key_hash"] == key_hash:
        ending.discard(presented[other])
    ended = sessions.revoke_many(ending)
    if ended is None:
        raise HTTPException(503, "The earlier login of this browser could not be "
                                 "ended, so it was not signed in. Try again.")
    try:
        sid = sessions.create(key_hash=key_hash, **snapshot)
    except (OSError, ValueError) as e:
        from localm.debuglog import logger as _dbg
        _dbg.warning("could not store a browser login (%s)", e)
        raise HTTPException(503, "The login could not be stored, so this browser was "
                                 "not signed in. Try again.") from e
    # The key is read again after the session is stored. A session stamped as
    # the owner key's passes _valid_session without a look at the key, so its
    # key is compared here.
    if snapshot.get("owner_key_minted"):
        from localm.auth import _hash_key, ct_equal, get_api_key
        owner = get_api_key()
        refused = not (owner and key_hash and ct_equal(key_hash, _hash_key(owner)))
    else:
        from localm.auth import grant_for_key_hash
        rec = {"scopes": list(snapshot.get("scopes") or ()), "key_hash": key_hash}
        refused = (not _session_exempt_from_key_recheck(rec)
                   and grant_for_key_hash(key_hash) is None)
    if refused:
        sessions.revoke(sid)
        from localm.debuglog import logger as _dbg
        _dbg.warning("a browser login was not kept: its key was replaced or removed meanwhile")
        raise HTTPException(401, "Invalid API key")
    _set_session_cookie(request, response, sid,
                        [n for n, v in presented.items() if v in ended])
    return sid


def move_session_to_own_name(request, response) -> bool:
    """When the live session *request* is signed in with came under another name (an
    older build's, or the other scheme's), set it under this install's own name on
    *response*, end the other sessions older builds' cookies present and delete the
    cookies of both. The other scheme's cookie is kept. False, with nothing changed,
    when those sessions could not be ended. Blocking."""
    from localm import sessions
    presented = _presented_session_cookies(request)
    own, other = _session_cookie_names(request)
    if not presented or own in presented:
        return True
    sid = session_cookie_value(request)
    presented.pop(other, None)
    ended = sessions.revoke_many(set(presented.values()) - {sid})
    if ended is None:
        return False
    _set_session_cookie(request, response, sid,
                        [n for n, v in presented.items() if v == sid or v in ended])
    return True


def end_sessions(request, response) -> bool:
    """Sign this browser out: end every session of this install *request* presents
    and delete this install's cookies and theirs on *response*. False when the
    store could not be read or written; the cookie the request is signed in with is
    deleted then too. Blocking."""
    from localm import sessions
    presented = _presented_session_cookies(request)
    own, other = _session_cookie_names(request)
    ended = sessions.revoke_many(presented.values())
    gone = {session_cookie_value(request)} if ended is None else ended
    secure = request.url.scheme == "https"
    for name in {own, *(n for n, v in presented.items() if n == other or v in gone)}:
        response.delete_cookie(name, path="/", httponly=True, secure=secure,
                               samesite="strict")
    return ended is not None


CSRF_HEADER = "X-CSRF-Token"
_SAFE_METHODS = frozenset({"GET", "HEAD", "OPTIONS", "TRACE"})

# Hard cap on any request body, rejected (413) from Content-Length BEFORE the body
# is buffered or parsed, so a large base64 upload cannot be materialized ahead of a
# route's own checks (decode-time OOM DoS on /api/rag/upload + /extract, CWE-400).
# 160 MB fits the largest legitimate upload (100 MB decoded ~= 133 MB base64 + JSON
# wrapper) and rejects larger up front. Read at request time so a test can patch it.
MAX_REQUEST_BODY_BYTES = 160_000_000


class _BodyStreamCapMiddleware:
    """Enforce MAX_REQUEST_BODY_BYTES on the actual bytes received over the
    wire, not the client-supplied Content-Length header. ``Transfer-Encoding:
    chunked`` sends no Content-Length at all, so a plain header check (as a
    ``@app.middleware("http")``/BaseHTTPMiddleware handler would have to do)
    never fires: a chunked POST to a CORS-exempt route like
    /v1/chat/completions is otherwise fully buffered by FastAPI's own body
    handling, ahead of any auth dependency or pydantic validation, from one
    unauthenticated connection. A pure
    ASGI middleware class (not the BaseHTTPMiddleware pattern used elsewhere in
    this file) so it wraps the raw ``receive`` callable BEFORE Starlette/
    FastAPI's own body-buffering step ever runs; a BaseHTTPMiddleware handler
    that itself called ``request.body()`` would just reproduce the same
    unbounded read it is trying to bound.

    Once the cap is crossed this does NOT just raise and let the exception
    unwind through FastAPI's own body-parsing: FastAPI
    wraps ANY exception from body reading into a generic 400 "error parsing
    the body" - worse, raising from deep inside receive() surfaces to it as an
    ``ExceptionGroup`` (from the anyio task group `BaseHTTPMiddleware` runs the
    downstream app in), which doesn't match FastAPI's own
    ``except HTTPException: raise`` passthrough, so the 413 never reaches the
    client at all - only a bare TCP reset (confirmed live: uvicorn had unread
    bytes still sitting in the socket's receive buffer when it closed, so the
    OS sent RST instead of completing the response). Instead: tell the inner
    app the body simply ENDED at the cap (bounding what it can ever buffer),
    swallow whatever confused response it tries to send for that truncated
    body, drain and discard the rest of the real stream so the OS can close
    the connection cleanly, and send exactly one authoritative 413 ourselves."""

    def __init__(self, app):
        self._app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self._app(scope, receive, send)
            return

        cl = None
        for name, value in scope.get("headers") or ():
            if name == b"content-length":
                try:
                    cl = int(value)
                except ValueError:
                    cl = None
                break
        if cl is not None and cl > MAX_REQUEST_BODY_BYTES:
            # Fast path: reject BEFORE reading any body bytes off the wire.
            _note_refusal(scope, "request body too large")
            await JSONResponse(
                status_code=413,
                content={"detail": "Request body too large."},
                headers={MEDIA_REFUSAL_HEADER: "body-size"},
            )(scope, receive, send)
            return

        total = 0
        exceeded = False
        real_stream_done = False

        async def _capped_receive():
            nonlocal total, exceeded, real_stream_done
            message = await receive()
            if message["type"] == "http.disconnect":
                real_stream_done = True
                return message
            if message["type"] == "http.request":
                if not message.get("more_body", False):
                    real_stream_done = True
                total += len(message.get("body") or b"")
                if total > MAX_REQUEST_BODY_BYTES:
                    exceeded = True
                    # Tell the inner app the body ends HERE, even though the
                    # real client may still be sending - bounds what it can
                    # ever accumulate instead of leaving it to keep reading a
                    # never-ending stream via this same wrapped receive.
                    return {"type": "http.request", "body": b"", "more_body": False}
            return message

        async def _suppressing_send(message):
            # The inner app now believes it got a (truncated) body and will
            # try to respond to it - never let that response reach the real
            # client; the 413 below is authoritative once exceeded.
            if not exceeded:
                await send(message)

        try:
            await self._app(scope, _capped_receive, _suppressing_send)
        except Exception:
            if not exceeded:
                raise
            # Suppressed: the inner app choked on the body cut short above
            # (e.g. invalid JSON at the truncation point). The request is
            # rejected as too large regardless of what its first
            # MAX_REQUEST_BODY_BYTES happened to contain.

        if exceeded:
            # Drain the rest of the real stream (if the client had not already
            # finished sending it) so the OS does not RST the connection on
            # close over unread bytes still in its receive buffer, which would
            # silently discard the 413 response below. Bytes are discarded
            # immediately, not accumulated, so this cannot reproduce the
            # unbounded-memory bug - but a client that goes silent mid-stream
            # (stops sending, never signals more_body=False, never disconnects)
            # would otherwise leave this loop's `await receive()` blocked
            # forever, trading the memory-exhaustion bug for a connection/task
            # left open indefinitely. Bound BOTH bytes
            # drained AND wall-clock time spent draining; past either ceiling,
            # give up on the graceful drain (a possible RST instead of a clean
            # 413 response is an acceptable trade for not hanging a task).
            drained = 0
            drain_ceiling = MAX_REQUEST_BODY_BYTES * 4
            drain_deadline = time.monotonic() + 30.0
            while not real_stream_done and drained <= drain_ceiling:
                remaining = drain_deadline - time.monotonic()
                if remaining <= 0:
                    break
                try:
                    message = await asyncio.wait_for(receive(), timeout=remaining)
                except TimeoutError:
                    break
                if message["type"] == "http.disconnect":
                    real_stream_done = True
                    break
                drained += len(message.get("body") or b"")
                if not message.get("more_body", False):
                    real_stream_done = True
            _note_refusal(scope, "request body too large")
            await JSONResponse(
                status_code=413,
                content={"detail": "Request body too large."},
                headers={MEDIA_REFUSAL_HEADER: "body-size"},
            )(scope, receive, send)


# Scope key under which the debug request log
# (app_assembly.diagnostics.RequestLogMiddleware) keeps a dict for this request;
# a middleware that answers without passing the request on records why in it.
REQUEST_LOG_SCOPE_KEY = "localm.request_log"


def _note_refusal(scope, reason: str) -> None:
    """Record *reason* as why this request was refused, for the debug request
    log line. *reason* is fixed operational text: never a header value, key,
    token or body content. Does nothing when the request log is off."""
    note = scope.get(REQUEST_LOG_SCOPE_KEY)
    if isinstance(note, dict):
        note["refusal"] = reason


# Scope key under which _DisconnectSignalMiddleware publishes a non-blocking
# "has the client gone?" poll. See the middleware and _generate_full for why an
# endpoint cannot just call request.is_disconnected().
_DISCONNECT_POLL_KEY = "localm.disconnect_poll"


class _DisconnectSignalMiddleware:
    """Publish a working client-disconnect poll for endpoints that need one.

    The four @app.middleware("http") handlers below are BaseHTTPMiddleware, which
    runs the endpoint in a child task fed by a SYNTHETIC receive that never yields
    http.disconnect - so request.is_disconnected() is permanently False for any
    endpoint behind them (confirmed against a real uvicorn client abort). A
    StreamingResponse still learns of a disconnect (localm's StreamingResponse
    acloses its body generator), but a plain non-streaming coroutine does not.

    This is a PURE-ASGI middleware (a BaseHTTPMiddleware here would defeat its own
    purpose) added OUTSIDE that stack, so it keeps the raw ASGI receive - which
    does carry http.disconnect - and stashes a Starlette-style non-blocking peek at
    scope[_DISCONNECT_POLL_KEY]. It never wraps receive/send, so it is transparent
    to every other route; only the non-streaming inference path polls it (see
    _generate_full). WHY here and not fixed globally: converting the auth/origin
    BaseHTTPMiddleware handlers to pure-ASGI is a far larger, riskier change; this
    gives the one path that needs it a correct signal without touching them."""

    def __init__(self, app):
        self._app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self._app(scope, receive, send)
            return

        gone = {"v": False}

        async def poll_disconnected() -> bool:
            # Mirrors Starlette.Request.is_disconnected: peek the raw stream with an
            # immediately-cancelled receive so it never blocks, and latch True once
            # http.disconnect has arrived. Reading the raw receive here is safe: the
            # body is fully read (through the wrapped chain) before the endpoint -
            # and thus this poll - runs, so only http.disconnect remains to consume.
            import anyio
            if gone["v"]:
                return True
            message: dict = {}
            with anyio.CancelScope() as cs:
                cs.cancel()
                message = await receive()
            if message.get("type") == "http.disconnect":
                gone["v"] = True
            return gone["v"]

        scope[_DISCONNECT_POLL_KEY] = poll_disconnected
        await self._app(scope, receive, send)


# SEAMLESS: the session cookie PERSISTS so the user stays signed in across a browser
# or PWA restart (a drop-on-close cookie made the key gate and its "Install
# certificate" step reappear every restart). Browsers clamp lifetime to ~400 days,
# so we ask for that ceiling; escape hatch is /api/session/logout (Settings: blank
# the key and Save).
SESSION_MAX_AGE = 400 * 24 * 3600  # ~400 days (the browser cap)


def _bearer_token(request) -> Optional[str]:
    """Extract a presented bearer token from the raw Authorization header (used
    by the origin/management middleware and the request-aware auth core)."""
    header = request.headers.get("authorization", "")
    if header[:7].lower() == "bearer ":
        return header[7:].strip() or None
    return None


def _request_token(request) -> tuple[Optional[str], str]:
    """Resolve the presented key and where it came from. The Authorization
    header wins (programmatic clients), then the ``x-api-key`` header (what
    Anthropic clients send); otherwise the HttpOnly ``localm_session`` cookie
    (the browser GUI). Returns ``(token, source)`` with *source* one of
    ``"header"`` / ``"cookie"`` / ``"none"``."""
    header = _bearer_token(request) or (request.headers.get("x-api-key") or "").strip()
    if header:
        return header, "header"
    cookie = session_cookie_value(request)
    if cookie:
        return cookie, "cookie"
    return None, "none"


def _session_minted_by_owner_key(rec, token=None) -> bool:
    """Whether *rec* was minted by the OWNER KEY itself, as opposed to a minted
    (and therefore revocable) keystore key.

    Asked POSITIVELY and answered from the owner key alone. Two ways, in cost
    order, and both are proofs rather than inferences:

    1. the ``owner_key_minted`` stamp recorded at login (``sessions.create``);
    2. for a record written before that field existed, the recorded ``key_hash``
       still equalling the live owner key's digest. Only the owner key's own
       digest can match that, so a keystore key's session can never satisfy it -
       which is why this needs no way to tell an ABSENT stamp from a False one.

    On (2) the proof is written back (``remember_owner_key_minted``) while it
    still holds: after an owner-key roll the recorded hash matches neither the new
    owner key nor any keystore entry, so without the back-fill a pre-existing
    owner session would start failing the re-check below and be signed out on the
    roll - the exact behaviour the exemption exists to prevent.

    NOT derived from the scope set, and NOT from a keystore read:

    - **ADMIN is not the question.** The owner may mint ADMIN-scoped KEYSTORE
      keys, which stay revocable; treating "holds ADMIN" as "is the owner" is what
      gave such a key an exemption it was never entitled to.
    - **Nothing here reads the keystore**, so ``_load_keystore()``'s fail-OPEN
      behaviour (``[]`` on OSError/ValueError) cannot promote anything, and no
      answer is derived from a NEGATIVE such as ``not key_hash_live``. Both of
      those shapes produced privilege escalations in the jobs plugin's equivalent
      check (see ``builtin/jobs/plug.py``)."""
    if rec.get("owner_key_minted") is True:
        return True
    from localm.auth import _hash_key, _legacy_owner_identity, ct_equal, get_api_key
    owner_key = get_api_key()
    if not owner_key:
        return False
    kh = rec.get("key_hash")
    if not kh:
        return False
    # The LEGACY unsalted digest counts too: the owner key's identity moved to a
    # salted KDF, and a session minted before that upgrade still carries the old
    # value until relink_key_hash rewrites it.
    if not (ct_equal(kh, _hash_key(owner_key))
            or ct_equal(kh, _legacy_owner_identity(owner_key))):
        return False
    if token:
        from localm import sessions
        sessions.remember_owner_key_minted(token)
    return True


def _valid_session(token):
    """The session record behind a presented cookie *token*, or None if it does not
    resolve to a session this server still honours.

    THE single gate for reading anything off a cookie session. It exists so that
    every consumer of a session attribute goes through the same re-validation
    rather than each calling ``sessions.lookup()`` and re-deciding: a bare lookup
    returns a record that this function would REJECT (a key's session whose key has
    since been revoked or expired), so a second reader written against ``lookup``
    would honour a session that auth already refuses everywhere else.

    The ``scopes``, ``fs_access`` and ``rag_roots`` of a named key's session are the
    ones the key has now, not the ones recorded at sign-in."""
    if not token:
        return None
    from localm import sessions
    rec = sessions.lookup(token)
    if rec is None:
        return None
    if not _session_exempt_from_key_recheck(rec, token):
        # A KEYSTORE key's session lives only as long as its key: re-validate the
        # owning key against the live keystore every request, so revoking or
        # expiring it cuts the session off (parity with the bearer path's
        # per-request verify()).
        from localm.auth import grant_for_key_hash
        grant = grant_for_key_hash(rec.get("key_hash"))
        if grant is None:
            return None
        rec = {**rec, "scopes": sorted(grant.scopes), "fs_access": grant.fs_access,
               "rag_roots": grant.rag_roots, "cuts": grant.cuts}
    return rec


def _session_exempt_from_key_recheck(rec, token=None) -> bool:
    """Whether *rec* may skip the per-request keystore liveness re-check.

    The exemption is for the OWNER KEY, not for ADMIN. It exists because the owner
    key is not a keystore entry and a session is decoupled from the key VALUE, so
    an owner-key ROLL must not log the owner out. Keying it on the SCOPE SET alone
    handed the same exemption to any ADMIN-scoped KEYSTORE key - which is revocable
    by design - so revoking such a key did not reliably end its cookie, and if the
    store cleanup also failed the cookie kept working indefinitely. Removing the
    exemption outright is not the fix either: that reintroduces the owner signing
    themselves out, which is the whole reason it is here.

    ADMIN is NECESSARY but not SUFFICIENT, and that conjunction is deliberate. It
    is not a return to inferring the owner from the scope set - the owner proof
    below is what actually grants the exemption. ADMIN is required ALONGSIDE it
    because a record claiming to be owner-minted while carrying narrower scopes is
    self-contradictory: every mint site records the owner key's own scope snapshot,
    which is ADMIN. No mint site can produce that combination, so only a tampered
    or corrupted store can, and requiring both means one flipped boolean is not
    enough to buy a session that can never be revoked."""
    if scopes.ADMIN not in set(rec.get("scopes", [])):
        return False
    if _session_minted_by_owner_key(rec, token):
        return True
    # No key identity at all. The re-check asks whether a REVOCABLE KEYSTORE
    # CREDENTIAL behind this session is still live; a session that records no key
    # has no such credential, so the question does not apply to it and answering it
    # with key_hash_live(None) -> False would reject the session for the wrong
    # reason. Distinct from the defect above, where the session DOES name a live
    # keystore entry and is exactly the thing that must stay revocable.
    return not rec.get("key_hash")


class _Principal(tuple):
    """``(scopes, key_hash, fs_access, rag_roots)`` of a caller; *cuts* is how often its
    key had lost a right when they were read."""

    cuts: int

    def __new__(cls, fields, cuts):
        self = super().__new__(cls, fields)
        self.cuts = cuts
        return self


def _principal_from_token(token, source):
    """Resolve a presented credential to ``(scopes, key_hash, fs_access,
    rag_roots)`` (:class:`_Principal`) or None.

    A ``header`` token is a raw API key -> ``auth.key_grant()``. A ``cookie`` token is
    now an OPAQUE SESSION ID -> the server-side session store (``localm.sessions``),
    which returns the SNAPSHOT taken at login; what a named key may do is what it may
    do now (``_valid_session``). So a cookie session stays valid across an owner-key roll (the reported
    bug), and the durable key never has to live in the cookie. ``key_hash`` is the
    sha256 of the key that minted the session, so ``principal_id`` over a cookie
    matches the same key presented as a bearer (job ownership parity). ``rag_roots``
    is that credential's per-key RAG-indexing folder allowlist (see
    ``auth.key_grant`` / ``effective_rag_roots``); empty means no per-key
    restriction, exactly like ``fs_access``'s "none" is not the ADMIN answer."""
    if not token:
        return None
    if source == "cookie":
        rec = _valid_session(token)
        if rec is None:
            return None
        return _Principal((set(rec.get("scopes", [])), rec.get("key_hash"),
                           rec.get("fs_access", "none"), list(rec.get("rag_roots", []) or [])),
                          rec.get("cuts", 0))
    from localm.auth import _hash_key, key_grant
    grant = key_grant(token)
    if grant is None:
        return None
    return _Principal((grant.scopes, _hash_key(token), grant.fs_access, grant.rag_roots), grant.cuts)


# The ASGI scope entry holding what the first question about a request found.
_CALLER_SCOPE_KEY = "localm.caller"


def _caller_record(request) -> dict:
    """The answers kept for *request*, in its ASGI scope. A request with no dict
    scope gets a fresh, unkept one."""
    scope = getattr(request, "scope", None)
    if not isinstance(scope, dict):
        return {}
    return scope.setdefault(_CALLER_SCOPE_KEY, {})


def request_is_open(request: Request) -> bool:
    """True when no key was configured the first time *request* was asked about.
    Every later question about the same request gets that answer."""
    record = _caller_record(request)
    if "open" not in record:
        from localm.auth import any_key_configured
        record["open"] = not any_key_configured()
    return record["open"]


def _request_principal(request: Request):
    """:func:`_principal_from_token` for the credential *request* presents,
    looked up once per request and credential."""
    record = _caller_record(request)
    credential = _request_token(request)
    if credential not in record:
        record[credential] = _principal_from_token(*credential)
    return record[credential]


def lost_a_right(request: Request, again: Request) -> bool:
    """Whether the key of *request* lost a right since it was admitted; *again* is its
    ``look_only``."""
    then, now = _request_principal(request), _request_principal(again)
    return bool(then and now) and getattr(now, "cuts", 0) > getattr(then, "cuts", 0)


def look_only(request: Request) -> Request:
    """*request* without the answers kept for it: what is asked of the result is
    looked up anew and not kept. For a question that does not admit the request,
    one asked before its route has checked it above all."""
    scope = dict(request.scope)
    scope.pop(_CALLER_SCOPE_KEY, None)
    return Request(scope)


def require_auth_again(request: Request) -> None:
    """``_require_auth`` asked anew, ignoring the answer kept for *request*. For
    a response that stays open and has to end when its key is revoked."""
    _require_auth(look_only(request))


def caller_minted_by_owner_key(request: Request) -> bool:
    """True when this caller's COOKIE SESSION was minted by the owner key itself.

    Answers the one question a frozen ``key_hash`` cannot survive an owner-key roll
    to answer: was the credential behind this session the owner key, or a minted
    (and therefore revocable) keystore key? ``sessions.create`` records that as a
    POSITIVE proof at login - a constant-time plaintext compare against
    ``auth.get_api_key()`` - because after a roll the two are indistinguishable.

    Narrow, and every clause of that is load-bearing:

    - **False for a BEARER caller**, who has no session. That path already answers
      correctly by comparing the presented key's value, and ``verify()`` rejects a
      revoked or expired key first, so there is nothing here to add.
    - **Reads through ``_valid_session``**, so a scoped-key session whose key has
      been revoked or has expired is rejected before its record is ever consulted.
    - **Never consults the keystore itself**, so it cannot be flipped by a
      transient unreadable/corrupt ``auth.json``: ``_load_keystore()`` fails OPEN
      (returns ``[]``), and a privilege answer must never be derived from that.
    - **Never consults the scope set.** ADMIN is grantable to a keystore key, which
      stays revocable; only the recorded key-VALUE proof counts.

    This reports an attribute of an ALREADY-AUTHENTICATED session; it is not an
    authentication step and grants nothing on its own."""
    token, source = _request_token(request)
    if source != "cookie":
        return False
    rec = _valid_session(token)
    # Shares _session_minted_by_owner_key with the exemption gate rather than
    # re-reading the raw stamp, so "is this the owner's session" has exactly one
    # answer. Without that, a pre-upgrade owner session (no stamp, recognised by
    # value) would be exempt from the keystore re-check yet not count as the owner
    # here - two notions of the same thing, disagreeing on the same record.
    return bool(rec) and _session_minted_by_owner_key(rec, token)


def _csrf_secret(request) -> str:
    """The per-process CSRF secret for this app, created lazily if a standalone
    mount (a bare attach_gui in tests) never ran create_app's setup."""
    st = request.app.state
    sec = getattr(st, "csrf_secret", None)
    if not sec:
        sec = secrets.token_urlsafe(32)
        st.csrf_secret = sec
    return sec


def csrf_token_for(request, sid: str) -> str:
    """The CSRF token for a session id: a deterministic HMAC of the id under the
    per-process secret. Derived from the session, so it is available exactly when
    the session is (delivered to the client via GET /api/session and the shell
    <meta>) and can never desync from it. Empty for an empty sid."""
    if not sid:
        return ""
    return hmac.new(_csrf_secret(request).encode("utf-8"),
                    sid.encode("utf-8"), hashlib.sha256).hexdigest()


def _csrf_ok(request) -> bool:
    """CSRF check for a cookie-authenticated unsafe request: the ``X-CSRF-Token``
    header must equal the token DERIVED from the session cookie (signed with the
    per-process secret). No separate CSRF cookie exists to be cleared or to desync,
    so a valid session always has a usable token. A cross-site page can neither read
    the HttpOnly session cookie nor the token (SOP), and cannot set a non-simple
    header; SameSite=Strict and the same-origin guard remain in force."""
    from localm.auth import ct_equal
    header = request.headers.get(CSRF_HEADER, "")
    sid = session_cookie_value(request)
    if not header or not sid:
        return False
    # ct_equal, not compare_digest: the header is caller-supplied and latin-1
    # decoded, so a non-ASCII one would raise and turn this 403 into a 500.
    return ct_equal(header, csrf_token_for(request, sid))


def network_bind_needs_key(app) -> bool:
    """True when *app* is bound past loopback (``app.state.bind_host``) and was
    not started with ``--insecure`` (``app.state.insecure_bind``). Such a server
    must hold an API key: with none configured it refuses requests
    (``security.add_keyless_network_gate``) instead of running open. An unset
    ``bind_host`` reads as loopback, an unset ``insecure_bind`` as False."""
    st = app.state
    host = getattr(st, "bind_host", "127.0.0.1")
    return not _is_loopback_host(host) and not getattr(st, "insecure_bind", False)


KEYLESS_NETWORK_DETAIL = (
    "No API key is set and this server is reachable from the network, so it "
    "refuses requests. On the server, set a key (localm key generate), or "
    "restart it bound to 127.0.0.1.")

LAST_KEY_NETWORK_DETAIL = (
    "This is the last API key and the server is reachable from the network: "
    "without a key it would refuse every request. Set a new key instead, or "
    "restart the server bound to 127.0.0.1 first.")


#: On the 409 for a removal that would lock everybody out: what demands a key,
#: ``auth.require_auth_source``.
LAST_KEY_HEADER = "X-Localm-Last-Key"


def last_key_refusal(source: str) -> HTTPException:
    """The 409 for removing the last API key while *source*
    (``auth.require_auth_source``) refuses everyone without one."""
    what = ("the environment variable LOCALM_REQUIRE_AUTH" if source == "environment"
            else "the setting Require an API key")
    return HTTPException(
        409, f"This is the last API key, and {what} refuses everyone while there is "
             "none. Set a new key instead, or switch that off first.",
        headers={LAST_KEY_HEADER: source})


CONFIG_UNREADABLE_HEADER = "X-Localm-Config-Unreadable"


def _enforce_request(request: Request, scope: Optional[str]) -> None:
    """Shared auth core (request-aware). Open/dev mode when no key is configured
    anywhere (unless LOCALM_REQUIRE_AUTH forces fail-closed). Otherwise a valid
    key is required - from the Authorization header OR the session cookie - and
    *scope* (None = 'any valid key') must be granted (the owner key implies every
    scope). Cookie-sourced auth on an unsafe method additionally requires a valid
    CSRF token (an HMAC derived from the session)."""
    from localm.auth import config_unreadable_detail, ct_equal, require_auth_state
    if request_is_open(request):
        required, unreadable = require_auth_state()
        if required:
            if unreadable:
                inst_token = getattr(request.app.state, "instance_token", None)
                if (request.url.path == "/v1/server/shutdown" and inst_token
                        and ct_equal(_bearer_token(request), inst_token)):
                    return
                raise HTTPException(
                    status_code=401, detail=config_unreadable_detail(),
                    headers={CONFIG_UNREADABLE_HEADER: "1"})
            raise HTTPException(
                status_code=401,
                detail="Auth required but no API key configured "
                       "(set one via the launcher or LOCALM_API_KEY)")
        return  # open/dev mode
    _token, source = _request_token(request)
    prin = _request_principal(request)
    if prin is None:
        raise HTTPException(status_code=401, detail="Invalid or missing API key")
    held = prin[0]
    if source == "cookie" and request.method not in _SAFE_METHODS:
        if not _csrf_ok(request):
            raise HTTPException(
                status_code=403,
                detail="Missing or invalid CSRF token for a cookie-"
                       "authenticated state change.")
    if scope is not None and not scopes.grants(held, scope):
        raise HTTPException(status_code=403,
                            detail=f"Key lacks required scope: {scope}")


def _require_auth(request: Request) -> None:
    """Require any valid API key (no specific scope)."""
    _enforce_request(request, None)


def require_scope(scope: str):
    """FastAPI dependency factory: require a key whose scopes grant *scope*.
    Use as ``dependencies=[Depends(require_scope(scopes.PLUGINS_ADMIN))]``."""
    def dep(request: Request) -> None:
        _enforce_request(request, scope)
    return dep


def require_any_scope(*wanted: str):
    """Like :func:`require_scope`, for a route that any one of *wanted* opens."""
    def dep(request: Request) -> None:
        _enforce_request(request, None)
        if not any(caller_grants(request, scope) for scope in wanted):
            raise HTTPException(status_code=403,
                                detail=f"Key lacks required scope: {' or '.join(wanted)}")
    return dep


async def model_in_use() -> Optional[dict]:
    """What a caller that may chat but not list models is told about the model that
    answers it: ``name``, ``active``, ``loaded`` and, where known, ``vision`` and
    ``audio_input``; None when no model would answer."""
    from localm.executor import get_plugin_executor
    from localm.model_manager import capabilities as caps
    loop = asyncio.get_running_loop()
    registry, read_ok = await loop.run_in_executor(get_plugin_executor(), load_registry_checked)
    prune_removed_models(registry, read_ok)
    name = _resolve_unnamed_model_name()
    if not name:
        return None
    engine = _engines.get(name)
    row = {"name": name, "active": name == _active_model_name,
           "loaded": bool(engine is not None and engine.loaded)}

    def _known() -> dict:
        found = {field: caps.model_capability(name, capability, reg=registry)
                 for field, capability in (("vision", caps.VISION), ("audio_input", caps.AUDIO))}
        return {field: value for field, value in found.items() if value is not None}

    if name in registry:
        row.update(await loop.run_in_executor(get_plugin_executor(), _known))
    return row


def caller_scopes(request: Request) -> Optional[set]:
    """The scope set the presented key grants (the owner key -> {ADMIN}), or
    None in open mode / when no valid key is presented. None therefore conflates
    "open mode" with "no valid credential": never read it as "is the owner".
    Use ``caller_auth_state`` to tell the two apart and ``caller_is_operator`` /
    ``caller_is_admin_key`` / ``caller_grants`` for authorisation decisions."""
    if request_is_open(request):
        return None
    prin = _request_principal(request)
    return set(prin[0]) if prin else None


CALLER_OPEN = "open"
CALLER_ANONYMOUS = "anonymous"
CALLER_KEYED = "keyed"


def caller_auth_state(request: Request) -> str:
    """``CALLER_OPEN`` when no key is configured anywhere (the local operator),
    ``CALLER_KEYED`` when a key is configured and the request presents a valid
    one, ``CALLER_ANONYMOUS`` when a key is configured and the request presents
    no valid credential."""
    if request_is_open(request):
        return CALLER_OPEN
    return CALLER_ANONYMOUS if caller_scopes(request) is None else CALLER_KEYED


def caller_grants(request: Request, scope: str) -> bool:
    """True in open mode, or when the presented valid key grants *scope* (the
    ADMIN/owner key grants every scope). False for a request presenting no valid
    key while a key is configured."""
    if request_is_open(request):
        return True
    held = caller_scopes(request)
    return held is not None and scopes.grants(held, scope)


def caller_is_operator(request: Request) -> bool:
    """True for the local operator: open mode (no key configured anywhere) or
    a caller holding an ADMIN/owner key. False for any other caller, including
    a scoped key and a request presenting no valid key."""
    return caller_grants(request, scopes.ADMIN)


def caller_is_admin_key(request: Request) -> bool:
    """True only for a request presenting a valid ADMIN/owner key. False in open
    mode, for a scoped key, and for a request presenting no valid key."""
    held = caller_scopes(request)
    return held is not None and scopes.ADMIN in held


def caller_may_use_owner_keys(request: Request) -> bool:
    """True when this caller may spend the owner's Claude and OpenAI keys: open
    mode, the owner key or a session it minted, or a key created with that
    permission."""
    if request_is_open(request) or caller_minted_by_owner_key(request):
        return True
    from localm import auth
    principal = principal_id(request)
    return (auth.is_owner_identity(principal)
            or auth.may_use_owner_provider_keys(principal))


def path_formatter(request: Request) -> Callable[[object], str]:
    """A function rendering a path (or any text) for this caller's response:
    ``str`` for the local operator (``caller_is_operator``), otherwise ``str``
    followed by a ``pathscrub.scoped_path_scrubber`` bound once, on the first
    call (home, account name, data dir, install root, env prefix, registry
    model folders and the folders of every other absolute host path replaced,
    file name kept)."""
    if caller_is_operator(request):
        return str
    from localm.pathscrub import scoped_path_scrubber
    bound: list = []

    def show(value: object) -> str:
        if not bound:
            bound.append(scoped_path_scrubber())
        return bound[0](value if isinstance(value, str) else str(value))

    return show


def answer_for(request: Request, answer):
    """*answer*, a response body, with the paths in its texts as this caller is
    shown them: unchanged for the local operator, else scrubbed
    (``path_formatter``)."""
    if caller_is_operator(request):
        return answer
    from localm.pathscrub import map_strings
    return map_strings(answer, path_formatter(request))


def principal_id(request: Request) -> Optional[str]:
    """A stable, opaque per-key identity for the CURRENT caller, or None in open
    mode. It is the same SHA-256 the keystore stores
    (never the plaintext key), so it identifies the key WITHOUT exposing it, and
    is identical whether the key arrives via the Authorization header or the
    session cookie. Used to bind a background job to the key that created it
    so only that key (or an admin/owner) may stream or cancel it.

    Raises 401 when a key is configured and the request's key does not resolve:
    None would read as the owner to every caller of this."""
    if request_is_open(request):
        return None
    prin = _request_principal(request)
    if prin is None:
        raise HTTPException(401, "The key of this request could not be resolved.")
    return prin[1]


def other_page(request: Request) -> bool:
    """True when no key is set and *request* comes from a web page that is neither
    this server's own (its Origin is the address the request was sent to) nor named in
    ``cors_origins``; ``"*"`` names none. Also True for a request passed on for such a
    page (``audit.OTHER_PAGE_HEADER``), with a key too. False without an Origin and for one
    that is no web address (a browser extension, a desktop app)."""
    from localm.audit import OTHER_PAGE_HEADER
    if request.headers.get(OTHER_PAGE_HEADER):
        return True
    origin = request.headers.get("origin")
    if not origin or not request_is_open(request):
        return False
    scheme, _, address = origin.rpartition("://")
    if scheme.lower() not in ("", "http", "https", "file"):
        return False
    return (address != request.headers.get("host", "")
            and origin not in getattr(request.app.state, "named_origins", ()))


def _owner_caller_headers(request: Request) -> tuple:
    """``(X-Client-Id, X-Localm-Session-Mode)`` of *request* when its caller is
    the owner (open mode, or an ADMIN key or session), else ``(None, None)``.
    A caller presenting no valid key while a key is configured is not the
    owner."""
    from localm.audit import CLIENT_ID_HEADER, SESSION_MODE_HEADER
    if not caller_is_operator(request):
        return None, None
    return (request.headers.get(CLIENT_ID_HEADER),
            request.headers.get(SESSION_MODE_HEADER))


def caller_recorder(recorder, request: Request):
    """*recorder* (a :class:`localm.audit.SessionRecorder`) capped for the
    caller of *request*: its ``X-Client-Id`` surface and
    ``X-Localm-Session-Mode`` apply only to an owner caller (open mode, or an
    ADMIN key or session); any other caller is recorded under the server's
    mode. Returns a :class:`localm.audit.CallerRecorder`, which knows whether the
    request comes from another program's web page (:func:`other_page`) and whether the
    coding agent sent it, for any caller, and whose memory learns from it (``auth.memory_of``)."""
    from localm.audit import CLIENT_ID_HEADER
    from localm.auth import memory_of
    from localm.memory import key_code
    coder = (request.headers.get(CLIENT_ID_HEADER) or "").strip().lower() == "coder"
    return recorder.for_caller(*_owner_caller_headers(request), other_page=other_page(request), coder=coder,
                               by=key_code(memory_of(memory_principal(request))))


def request_session_mode(request: Request):
    """The :class:`localm.audit.SessionMode` an exchange from the caller of
    *request* is recorded under: the most private of ``effective_mode("server")``
    and, for an owner caller, its surface's mode and ``X-Localm-Session-Mode``
    (see :func:`caller_recorder`). Opens no file."""
    from localm.audit import caller_cap, effective_mode, most_private
    mode = effective_mode("server")
    cap = caller_cap(*_owner_caller_headers(request))
    return mode if cap is None else most_private(mode, cap)


def memory_principal(request: Request) -> Optional[str]:
    """The identity used to NAMESPACE this caller's chat memory. The owner (an
    ADMIN-scoped key or the owner session) collapses to the shared "owner"
    namespace (returns None -> memory.principal_of maps None to "owner"), so the
    owner's saved memories are not stranded in a per-key-hash namespace that a
    key rotation would orphan.

    This is NOT principal_id: principal_id must keep returning the key hash so a
    background job stays bound to the key that created it. Only the memory
    principal collapses ADMIN/owner to "owner"; a non-owner scoped key keeps its
    own hash namespace here too."""
    if caller_is_admin_key(request):
        return None
    return principal_id(request)


def job_owner_ok(request: Request, job_owner: Optional[str]) -> bool:
    """Whether the caller may stream/cancel a job created by *job_owner*. A job
    with NO recorded owner (created in open mode) is unrestricted; an admin/owner
    key may reach any job; otherwise the caller's principal must match the
    creator's. Pairs with principal_id() stamped at job creation."""
    if job_owner is None:
        return True
    if caller_is_admin_key(request):
        return True
    return principal_id(request) == job_owner


def require_owner(resolve):
    """FastAPI dependency factory: promote a per-route ownership check into a
    Depends()-injectable gate, the same pattern require_scope already uses for
    scope checks - so a new per-owner route cannot omit the check by
    construction.

    *resolve* is itself an ordinary FastAPI dependency - its own path/query
    params (e.g. ``job_id``, ``name``) are auto-injected the same as an
    endpoint function's - that returns ``(resource, owner, not_found_detail)``:
    *resource* is the object the route needs (or None if it does not exist),
    *owner* is its recorded creator (None = unrestricted, see job_owner_ok),
    and *not_found_detail* is the 404 message to raise. The SAME 404 is raised
    whether the resource is missing or the caller does not own it - never
    distinguished, so a foreign key cannot even confirm the resource exists.
    On success the gate returns *resource*, so a route can
    declare ``thing = Depends(require_owner(resolve))`` and receive it
    directly. Use as ``dependencies=[Depends(require_owner(resolve))]`` when
    the route does not need the resource itself."""
    def dep(request: Request, resolved=Depends(resolve)):
        resource, owner, not_found_detail = resolved
        if resource is None or not job_owner_ok(request, owner):
            raise HTTPException(404, not_found_detail)
        return resource
    return dep


def effective_fs_access(request: Request) -> str:
    """The caller's effective reach into the SERVER HOST filesystem: "host" (the
    whole disk), "shared" (confined to owner-designated shared roots), or "none"
    (no host FS - device upload only).

    Open mode (loopback owner) and the owner/ADMIN key always resolve to "host";
    any other valid key uses its stored fs_access level (default "none" for a
    legacy key); no valid key -> "none". Filesystem reach is a per-credential
    dial kept INDEPENDENT of ownership, so an owner can pair one of their own
    devices with a lower-reach key."""
    if request_is_open(request):
        return "host"                       # open/dev mode = loopback owner
    prin = _request_principal(request)
    if prin is None:
        return "none"                       # keys configured, none/invalid presented
    held, _key_hash, fs, _rag_roots = prin
    if scopes.ADMIN in held:
        return "host"                       # owner key / owner session
    return fs                               # bearer key or session fs-access snapshot


def preview_allowed(request: Request) -> bool:
    """Whether THIS caller is offered the sandboxed artifact preview canvas.

    False when ``gui_preview_enabled`` is off. Otherwise True unless
    ``gui_preview_owner_only`` is set and the caller is not the owner. Open mode
    (no key configured, loopback owner) and an ADMIN key are the owner; every
    other valid key, and an absent or invalid one, are not.

    This decides what the GUI is OFFERED, not what a reply CONTAINS: the block
    is already in the caller's own DOM either way.
    """
    from localm.config import load_config
    cfg = load_config()
    if not cfg.get("gui_preview_enabled", True):
        return False
    if not cfg.get("gui_preview_owner_only", False):
        return True
    if request_is_open(request):
        return True                         # open/dev mode = loopback owner
    prin = _request_principal(request)
    if prin is None:
        return False
    held, _key_hash, _fs, _rag_roots = prin
    return scopes.ADMIN in held


def effective_rag_roots(request: Request) -> list:
    """The caller's effective per-key RAG-indexing folder allowlist: a list of
    folder-path strings, or ``[]`` meaning NO per-key restriction (the caller
    falls back to the global ``rag_allowed_roots`` policy that already applies to
    everyone - see ``rag.store.indexing_policy``/``confine_index_path``).

    Exactly the same shape as ``effective_fs_access``: open mode (loopback owner)
    and the owner/ADMIN key always resolve to ``[]`` (unrestricted - a per-key
    allowlist exists to confine a LESSER credential, never the owner's own); any
    other valid key uses its stored rag_roots list (default ``[]`` for a legacy
    key or one that never had one set). Raises 401 when a key is configured and
    the request's key does not resolve: ``[]`` would lift the limit."""
    if request_is_open(request):
        return []                           # open/dev mode = loopback owner
    prin = _request_principal(request)
    if prin is None:
        raise HTTPException(401, "The key of this request could not be resolved.")
    held, _key_hash, _fs, rag_roots = prin
    if scopes.ADMIN in held:
        return []                           # owner key / owner session
    return rag_roots                        # bearer key or session snapshot


def require_fs_host(request: Request) -> None:
    """FastAPI dependency: require a caller with FULL host filesystem access
    (owner / open mode / a key explicitly granted fs_access=host). Gates the host
    file/folder browser so a merely config-reading key can no longer enumerate the
    server's disk."""
    _enforce_request(request, None)         # a valid key (or open mode) first
    if effective_fs_access(request) != "host":
        raise HTTPException(
            status_code=403,
            detail="This key does not have host filesystem access")


# Surface mounting: on-demand GUI on a running instance.

def mount_gui_surface(app) -> bool:
    """Add the GUI surface (its /api routes + the SPA static mount) to a running
    ``api``-mode app, in place. Idempotent: returns False if a GUI is already
    mounted (a ``full`` instance, or a second call), True if it mounted now.

    Safe at runtime because ``attach_gui`` only appends routes + a ``/`` catch-all
    mount and sets ``app.state`` services - it adds NO middleware (Starlette reads
    ``app.router.routes`` per request, so appended routes take effect immediately;
    only new middleware would need a stack rebuild). The engine + inference
    semaphore are this instance's own (it already loaded the model for /v1), so no
    second model load happens; ``switch_model`` swaps the shared ``_engine`` under
    ``_inference_sem`` exactly as the GUI launcher does.

    If ``attach_gui`` does not return, ``app.router.routes`` and ``app.state`` are
    restored to what they were before the call, and the exception propagates."""
    global _engine, _gui_mounted_live
    if getattr(app.state, "gui_mounted", False):
        return False

    scheme = getattr(app.state, "instance_scheme", "http")
    port = getattr(app.state, "instance_port", None)
    if not port:
        # advertise() sets instance_port before uvicorn accepts connections, so a
        # real request can never reach here without it; guard anyway so a manual
        # app build fails loudly instead of dialling "http://127.0.0.1:None/v1".
        raise HTTPException(500, "Instance not fully started (no bind port); "
                            "cannot mount the GUI surface yet.")
    # Follow the real bind: a server bound only on ::1, or on one specific
    # interface, has nothing listening on the IPv4 loopback, so a hardcoded
    # 127.0.0.1 self-call would dial an address that is not there.
    from localm.bindhost import self_connect_host, url_host
    _host = url_host(self_connect_host(getattr(app.state, "bind_host", None)))
    self_url = f"{scheme}://{_host}:{port}/v1"

    def active_model() -> str:
        return _engine.display_name if _engine is not None else ""

    async def switch_model(name: str, *, force: bool = False, activate: bool = True,
                           keep_others: bool = False, ram_ok: bool = False) -> dict:
        # Preemptive switch: a newer selection aborts an in-flight load rather
        # than waiting for the abandoned model to finish (see switch_engine).
        # The factory the launcher gave this app (command-line load options and
        # the model's mmproj, so a switch does not drop vision); the default one
        # for an app that was not launched through `localm gui` / `serve`.
        factory = getattr(app.state, "engine_factory", None) or _default_engine_factory
        return await switch_engine(name, factory, force=force, activate=activate,
                                   keep_others=keep_others, ram_ok=ram_ok)

    from localm.plugins.gui.web import attach_gui
    # Marks the GUI mounted before attaching; unless attach_gui returns, the routes
    # and app.state are put back as they were. See
    # test_a_mount_that_fails_part_way_leaves_the_app_as_it_was.
    routes_before = len(app.router.routes)
    state_before = {key: app.state[key] for key in app.state}
    app.state.gui_mounted = True
    attached = False
    try:
        manager = attach_gui(
            app, self_url=self_url, switch_model=switch_model, active_model=active_model)
        attached = True
    finally:
        if not attached:
            del app.router.routes[routes_before:]
            for key in list(app.state):
                if key not in state_before:
                    del app.state[key]
            for key, value in state_before.items():
                app.state[key] = value
    from localm.inference.app_assembly.mounting import drop_api_landing
    drop_api_landing(app)
    # attach_gui re-affirms app.state.gui_mounted; reflect the surface change in
    # discovery so /whoami and the registry report this is now a full instance.
    app.state.coder_sessions = manager
    _gui_mounted_live = True
    app.state.instance_mode = "full"
    app.openapi_schema = None   # force the schema to include the new routes
    try:
        from localm import instances
        from localm.config import home_dir
        instances.set_mode(home_dir(), getattr(app.state, "instance_id", ""), "full")
    except Exception as e:
        # The mount already succeeded; this is best-effort registry sync (so
        # discovery advertises "full" not "api"), not fatal - but now visible.
        from localm.debuglog import logger as _dbg
        _dbg.warning("registry mode not updated to full: %s", e)
    return True


def _dbg_swallow(msg: str, *, level: str = "debug") -> None:
    """Log a swallowed best-effort failure at *level* (with the current exception's
    traceback) without ever raising. The nested-guard pattern already used at the
    update-watchdog site, factored out for the shutdown/restart teardown chain: a
    swallow stays discoverable yet can never itself break the stop/restart (the
    logging call is guarded too)."""
    try:
        from localm.debuglog import logger as _dbg
        getattr(_dbg, level, _dbg.debug)(msg, exc_info=True)
    except Exception:
        pass


def _end_private_media_runs() -> None:
    """End the running generations that must leave nothing, before anything they need
    is stopped."""
    try:
        from localm.media import held
        held.end_private_runs()
    except Exception:
        _dbg_swallow("ending the running private generations failed (non-fatal)",
                     level="warning")


@contextmanager
def _media_runs_again():
    """Around a stop or restart: generations may run again when it did not end this
    process."""
    try:
        yield
    finally:
        from localm.vram import MEDIA_CLOSING
        MEDIA_CLOSING.clear()



def _cancel_generations_for_exit() -> None:
    """Cancel the generations still running on a loaded engine, then wait up to
    ``instances.EXIT_GENERATION_CLEAR_S`` for them to clear, so the unload that follows
    never kills a worker in the middle of a reply (a reply cut that way logs an
    ERROR and drops the model instance). The same cancel an eviction uses."""
    import time as _t

    from localm import instances as _instances
    try:
        busy = {name: e for name, e in list(_engines.items())
                if e.loaded and _has_requests_in_flight(e)}
        for name in busy:
            residency.cancel_all(name)
        deadline = _t.monotonic() + _instances.EXIT_GENERATION_CLEAR_S
        while busy and _t.monotonic() < deadline:
            busy = {n: e for n, e in busy.items()
                    if e.loaded and _has_requests_in_flight(e)}
            if busy:
                _t.sleep(0.02)
        if busy:
            from localm.debuglog import logger as _dbg
            _dbg.info("generation(s) on %s were still running %.1fs after their "
                      "cancel; the model is unloaded under them",
                      ", ".join(sorted(busy)), _instances.EXIT_GENERATION_CLEAR_S)
    except Exception:
        _dbg_swallow("cancelling running generations before the unload failed "
                     "(non-fatal); a reply may be cut by the unload", level="warning")


def _generation_clear_wait_s() -> float:
    """The seconds a stop waits for cancelled generations to clear: one clear when
    a loaded engine has a request in flight, none otherwise."""
    from localm import instances as _instances
    busy = any(e.loaded and _has_requests_in_flight(e) for e in list(_engines.values()))
    return _instances.EXIT_GENERATION_CLEAR_S if busy else 0.0


def _register_exit_steps() -> None:
    from localm import instances as _instances
    _instances.register_extra_wait("_cancel_generations_for_exit", _generation_clear_wait_s)


_register_exit_steps()

def _discard_held_media() -> None:
    """Delete the generated media held for this run, once nothing that writes it is
    left."""
    try:
        from localm.media import held
        held.discard_all()
    except Exception:
        _dbg_swallow("removing generated media held for this run failed; the next start "
                     "removes it", level="warning")


def _finish_comgr_temp() -> None:
    """Remove the empty temp folders this server's ended GPU processes left."""
    try:
        from localm import comgr_temp
        comgr_temp.finish()
    except Exception:
        _dbg_swallow("removing the GPU runtime's empty temp folders failed (non-fatal)")


@_media_runs_again()
def _shutdown_teardown(*, instance_id: Optional[str] = None) -> None:
    """The stop sequence, WITHOUT the process exit.

    Ends the running private generations, stops in-flight job children (both the GUI's
    and the coder plugin's own background shell/agent jobs), closes every live GUI coder session
    (waiting a few seconds at most), stops any localm-launched ComfyUI instance,
    unloads the model so the native context is freed cleanly (a hard exit
    while it is loaded segfaults during teardown), releases the shared
    embedder, and clears the crash marker so this intentional stop is not
    reported as a crash on the next boot.

    Safe to run twice: every step tolerates already-stopped state.

    *instance_id* (app.state.instance_id, set by instances.advertise()) scopes
    the crash-marker clear to THIS instance only - see
    localm/bugreport/crash_guard.py's per-instance-scoping note; omitting it
    falls back to the legacy shared marker name rather than silently skipping
    the clear. The registry entry advertise() wrote for *instance_id* is removed
    first, so the stopping instance is no longer listed or attached to."""
    # Loads are refused from here on, before anything else of the stop runs.
    from localm.vram import MEDIA_CLOSING
    MEDIA_CLOSING.set()
    try:
        from localm import instances
        instances.unregister_own(instance_id)
    except Exception:
        _dbg_swallow("removing this instance's registry entry during shutdown "
                     "failed (non-fatal); it is reaped once the process is gone",
                     level="warning")
    _end_private_media_runs()
    # Stop the child processes of any in-flight background job FIRST. A start_cli
    # job runs `python -m localm <cmd>` as a real child (a model pull, a runtime
    # provision, a ComfyUI setup): the exit below bypasses atexit, the job worker
    # thread is a daemon so its finally may never run, and the Popen carries no
    # creationflags - so without this the child is simply ABANDONED: a child
    # that writes nothing to stdout survives and keeps working untracked, while
    # one that flushes output dies at its next write on the broken pipe,
    # mid-operation and with no cleanup. See
    # jobs.terminate_children_for_exit for both arms.
    #
    # FIRST in the sequence, before the engine and embedder teardown below,
    # because a media child can itself hold VRAM and any child can keep writing
    # to the data dir - both of which the teardown below is trying to finish.
    #
    # The registry is left saying "running" rather than cancelled: the next
    # start reconciles those rows to "interrupted", which is the honest word for
    # a server that stopped while work was in flight.
    try:
        from localm.jobmanager import terminate_children_for_exit
        _killed = terminate_children_for_exit()
        if _killed:
            from localm.debuglog import logger as _dbg
            _dbg.info("terminated %d in-flight job child process(es) on shutdown", _killed)
    except Exception:
        _dbg_swallow("terminating job child processes during shutdown failed "
                     "(non-fatal); a child may be left running")
    # The coder plugin's own background shell/agent jobs are a SEPARATE
    # registry (localm.plugins.coder.background.JobRegistry) that reaps
    # itself through an atexit hook, same as the one above - and the exit below
    # bypasses atexit exactly the same way. Left uncalled, a coder background
    # shell command or sub-agent outlives the server that started it.
    try:
        from localm.plugins.coder.background import terminate_all_for_exit
        _coder_killed = terminate_all_for_exit()
        if _coder_killed:
            from localm.debuglog import logger as _dbg
            _dbg.info("terminated %d coder background job(s) on shutdown", _coder_killed)
    except Exception:
        _dbg_swallow("terminating coder background jobs during shutdown failed "
                     "(non-fatal); a job may be left running")
    # Live GUI coder sessions are closed the way a graceful stop closes
    # them. See test_a_failure_closing_sessions_does_not_block_the_stop.
    try:
        from localm.plugins.coder.sessions import close_all_for_exit
        _sessions_closed = close_all_for_exit()
        if _sessions_closed:
            from localm.debuglog import logger as _dbg
            _dbg.info("closed %d coder session(s) on shutdown", _sessions_closed)
    except Exception:
        _dbg_swallow("closing coder sessions during shutdown failed "
                     "(non-fatal); a session may not record its end",
                     level="warning")
    # Browsers this server opened, with their throwaway profiles.
    try:
        _browsers = sys.modules.get("localm.browser.session")
        if _browsers is not None:
            _browsers.close_all_for_exit()
    except Exception:
        _dbg_swallow("closing the browsers during shutdown failed "
                     "(non-fatal); a browser profile folder may stay",
                     level="warning")
    # Any ComfyUI instance localm itself launched (image/music/video, each
    # possibly its own api_url) runs in a detached process group so
    # stop_comfy() can kill its whole tree on demand - which also means it
    # does NOT die on its own when this process exits. Left unstopped it
    # keeps running, orphaned, holding whatever VRAM/RAM its last job loaded.
    try:
        from localm.media.comfy_client import stop_all_spawned_comfy
        _comfy_stopped = stop_all_spawned_comfy()
        if _comfy_stopped:
            from localm.debuglog import logger as _dbg
            _dbg.info("stopped %d localm-launched ComfyUI instance(s) on shutdown",
                      _comfy_stopped)
    except Exception:
        _dbg_swallow("stopping localm-launched ComfyUI instance(s) during shutdown "
                     "failed (non-fatal); one may be left running")
    _cancel_generations_for_exit()
    # Unload all engines in the multi-model dictionary
    for engine in list(_engines.values()):
        try:
            engine.unload()
        except Exception:
            # Best-effort clean teardown before exit; a failed unload must not
            # block the stop, but log it so a segfault-on-exit has a breadcrumb.
            _dbg_swallow("engine unload during shutdown failed (non-fatal)")
    # Unload mocked _engine if it is set and wasn't in _engines
    if _engine is not None and _engine not in _engines.values():
        try:
            _engine.unload()
        except Exception:
            _dbg_swallow("engine unload during shutdown failed (non-fatal)")
    # Also release the shared embedder - a separate lifecycle from _engines (see
    # localm.inference.embedder's module docstring), so a full stop actually
    # frees ALL resident VRAM, not just the chat engines. Same swallow-but-log
    # pattern as the engine unload above: shutdown must complete regardless,
    # but a failure stays discoverable.
    try:
        from localm.inference import embedder as _embedder_mod
        # One lock-free call, never active_requests()/reset_embedder(): both
        # take the embedder's load lock, which get_embedder() holds for the FULL
        # duration of an embedding-model load, so a stop issued during a load
        # would block on the guard itself and hang this shutdown before reaching
        # the worker teardown. release_for_exit() makes the whole decision
        # without that lock: it terminates a busy worker outright (the pinned
        # request cannot be served either way once this process exits) and closes
        # an idle one politely. It must run: the exit below bypasses atexit, and
        # multiprocessing's daemon-child reclamation IS an atexit hook, so a
        # skipped release leaves the worker orphaned with its model resident in
        # VRAM.
        _embedder_mod.release_for_exit()
    except Exception:
        _dbg_swallow("embedder release during shutdown failed (non-fatal)")
    try:
        from localm.inference import reranker as _reranker_mod
        _reranker_mod.release_for_exit()
    except Exception:
        _dbg_swallow("reranker release during shutdown failed (non-fatal)")
    try:
        from localm.inference import speech as _speech_mod
        _speech_mod.release_for_exit()
    except Exception:
        _dbg_swallow("speech worker release during shutdown failed (non-fatal)")
    # The speech-to-text and the music worker, when this process has used them.
    for used in ("localm.voice", "localm.media.acestep_v1.shared"):
        try:
            if used in sys.modules:
                sys.modules[used].release_for_exit()
        except Exception:
            _dbg_swallow(f"{used} release during shutdown failed (non-fatal)")
    _discard_held_media()
    _finish_comgr_temp()
    try:
        from localm import bugreport
        bugreport.disarm_crash_guard(instance_id=instance_id)
    except Exception:
        # If the crash marker is NOT cleared, this intentional stop is reported as
        # a crash on the next boot - a false "it crashed". Log it (WARNING) so that
        # misattribution is discoverable instead of silent.
        _dbg_swallow("could not disarm crash guard on shutdown; next boot may "
                     "misreport this intentional stop as a crash", level="warning")
    # Last: every record the sessions and jobs above wrote has landed, so the
    # server's own audit file ends with its "session ended" record. The
    # exit that follows does not run the server's lifespan shutdown, which
    # would close it otherwise.
    try:
        if _session_recorder is not None:
            _session_recorder.close()
    except Exception:
        _dbg_swallow("audit log close during shutdown failed; the server audit "
                     "trail may lack its end record", level="warning")


def _announce_isolated(instance_id: Optional[str]) -> None:
    """Print the id that `localm stop <id>` takes to stop this isolated server.

    Best-effort: a console that cannot be written to never blocks serving."""
    if not instance_id:
        return
    try:
        from localm.console import console
        console.print(f"  [dim]Isolated instance:[/dim] {instance_id[:8]}  "
                      f"[dim](stop it with[/dim] localm stop {instance_id[:8]}[dim])[/dim]")
    except Exception:
        pass


# Set once the running server has printed that it is stopping.
_stopping_announced = threading.Event()


def _announce_stopping() -> None:
    """Print the line that tells a console user the stop has begun, once per
    server run.

    Best-effort: a console that cannot be written to never blocks the stop."""
    if _stopping_announced.is_set():
        return
    _stopping_announced.set()
    try:
        from localm.console import console
        console.print("[dim]Stopping localm...[/dim]")
    except Exception:
        pass


def _do_shutdown(*, instance_id: Optional[str] = None) -> None:
    """The full stop: _shutdown_teardown, then exit the process. Used by the
    GUI/tray Stop button and the shutdown route. Separated from the route so it
    can be tested without exiting."""
    from localm.debuglog import end_process
    from localm.vram import PROCESS_ENDING
    # The teardown lets loads run again when it does not end the process; this
    # one does, so nothing may start one from before the teardown to the exit.
    PROCESS_ENDING.set()
    _say_step("stopping")
    # A restart that has written its record does not start the server again.
    try:
        from localm import bugreport, restart_record
        restart_record.cancel(bugreport._crash_dir(home=None), [instance_id])
    except Exception:
        _dbg_swallow("deleting the record of a restart at shutdown failed", level="warning")
    try:
        _shutdown_teardown(instance_id=instance_id)
        end_process(0)
    finally:
        PROCESS_ENDING.clear()  # reached only when a test stubs the exit
        _say_step(None)


def _request_shutdown(delay: float = 0.25, *,
                      instance_id: Optional[str] = None) -> None:
    """Run _do_shutdown shortly after returning, so the 200 response flushes to
    the client before the process exits. *instance_id* is forwarded unchanged -
    see _do_shutdown's docstring."""
    import threading
    import time as _t

    from localm import portmux
    # At once: a restart under way must not start the server again.
    portmux.note_stop()

    def _run():
        _t.sleep(delay)
        _do_shutdown(instance_id=instance_id)

    threading.Thread(target=_run, daemon=True).start()


# The GUI surface this process shows the user, recorded by set_restart_ui:
# "window", "browser", or None.
_restart_ui: Optional[str] = None

# True once mount_gui_surface has mounted the GUI onto this process's running
# API-only app.
_gui_mounted_live: bool = False

_GUI_MOUNTED_ENV = "LOCALM_RESTART_GUI_MOUNTED"
#: What the server before a restart had loaded, as model_for_restart gives it.
RESTART_MODEL_ENV = "LOCALM_RESTART_MODEL"


def _load_under_way(name: Optional[str]) -> bool:
    """Whether the model *name* is being loaded right now."""
    return bool(name) and (name in _loads_in_flight
                           or getattr(_engines.get(name), "loading", False) is True)


def model_for_restart(*, failing: bool = False) -> str:
    """The chat model the server that replaces this one starts with, as JSON:
    ``{"model": <name, "" for none>, "loaded": <bool>, "ended": <bool>, "by": <this
    version>}``. ``loaded``
    is True for the model in use, also one whose load failed, and for one still being
    loaded; False for one that was unloaded and that a request naming no model loads again.
    A model that is not in the registry goes by the full path of its file.

    With *failing* (this server crashed or froze), a model whose load was under way has
    ``ended`` True and ``loaded`` False: the next server does not load it by itself."""
    from localm import _version
    from localm.config import load_registry
    from localm.model_manager.registry import chat_load_refusal
    registry = load_registry()
    name = _active_model_name
    if not name:
        name = loading_model_name()
        if name and chat_load_refusal(name, registry) is not None:
            name = None
    ended = failing and _load_under_way(name)
    loaded = bool(name) and not ended
    name = name or _last_active_model_name or _default_model_name or ""
    if name and name not in registry:
        path = getattr(_engines.get(name) or _start_file_of(name), "model_path", None)
        name = os.path.abspath(path) if path else name
    return json.dumps({"model": name, "loaded": loaded, "ended": ended, "by": _version.AT_START})


async def _follow_loaded_model() -> None:
    """Tell the crash watchdog what model_for_restart says, at the start and within a
    second of each change. Runs as a lifespan background task."""
    from localm import portmux
    told = None
    while True:
        names = (_active_model_name, loading_model_name(), _last_active_model_name, _default_model_name,
                 _load_under_way(_active_model_name))
        if names != told:
            try:
                portmux.tell_watchdog(await asyncio.get_running_loop().run_in_executor(
                    None, functools.partial(model_for_restart, failing=True)))
                told = names
            except Exception:
                _dbg_swallow("the crash watchdog could not be told the loaded model",
                             level="debug")
        await asyncio.sleep(1.0)


#: model_for_restart as the restart that is under way began, or None when it failed.
_model_at_restart: Optional[str] = None


def _note_loaded_model(frozen: bool = False) -> None:
    """Keep what model_for_restart says now, of a server that is *frozen* or not, for
    _set_restart_env. A restart calls this before it stops or unloads anything."""
    global _model_at_restart
    try:
        _model_at_restart = model_for_restart(failing=frozen)
    except Exception:
        _model_at_restart = None
        _dbg_swallow("the loaded model could not be told to the next process; it starts as "
                     "Model at start says", level="warning")


def set_active_model_aside() -> None:
    """Leave the active model as an unload leaves it: none is active, and a request that
    names none loads that one. For a server that does not serve yet."""
    global _active_model_name, _last_active_model_name, _engine, _inference_sem
    _last_active_model_name, _active_model_name = _active_model_name, None
    _engine = _inference_sem = None


def set_restart_ui(ui: Optional[str]) -> None:
    """Record the GUI surface this process shows the user: "window" for the
    native app window, "browser" for a browser tab, None for neither.
    _set_restart_env hands it to a restart's re-exec'd process."""
    global _restart_ui
    _restart_ui = ui


# The variables a restart changed in os.environ for the process it re-execs, each with
# its value from before (None: it was not set).
_restart_env_before: dict = {}


def _set_restart_var(name: str, value: Optional[str]) -> None:
    """Set the environment variable *name* to *value*, or remove it when *value* is
    None, for the process a restart re-execs. _put_restart_env_back undoes what is
    set here."""
    _restart_env_before.setdefault(name, os.environ.get(name))
    if value is None:
        os.environ.pop(name, None)
    else:
        os.environ[name] = value


def _put_restart_env_back() -> None:
    """Give every variable that _set_restart_var changed the value it had before."""
    while _restart_env_before:
        name, value = _restart_env_before.popitem()
        if value is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = value


def _set_restart_env() -> None:
    """Set the environment a restart's re-exec'd process inherits:
    LOCALM_RESTART_IN_PROGRESS to the surface recorded by set_restart_ui, or to
    "1" when none is recorded, LOCALM_RESTART_GUI_MOUNTED to "1" when the
    GUI was mounted live onto this process's API-only app (removed otherwise),
    LOCALM_RESTART_MODEL to what _note_loaded_model kept (removed when it is None)."""
    _set_restart_var("LOCALM_RESTART_IN_PROGRESS", _restart_ui or "1")
    _set_restart_var(_GUI_MOUNTED_ENV, "1" if _gui_mounted_live else None)
    _set_restart_var(RESTART_MODEL_ENV, _model_at_restart)


def _remount_gui(app) -> None:
    """Mount the GUI onto *app*, the API-only app of a process that a restart
    re-exec'd from an instance whose GUI was mounted live. A failed mount is
    logged as a warning and the API keeps serving."""
    try:
        mount_gui_surface(app)
    except Exception as e:
        from localm.debuglog import logger as _dbg
        _dbg.warning("could not mount the GUI after the restart; serving the "
                     "API only: %s", e)


def _restart_argv(port: Optional[int] = None) -> list:
    """The command line to re-launch this server. Always ``python -m localm <args>``
    - the canonical entry the codebase uses - so a restart works regardless of how
    the server was originally started (a console-script .exe, ``-m``, or a script
    path, any of which can make ``sys.argv[0]`` un-re-runnable by the interpreter).

    *port* (the port this instance is ACTUALLY bound to) is appended as an explicit
    ``-p``, so the new process comes back on the same port instead of re-running
    pick_port() and picking a different one. Without it, an instance that was
    auto-bumped off a busy default (started with no -p while another localm held
    8642, so pick_port() gave it 8643) re-execs with no port token at all, calls
    pick_port(None), finds 8642 free again now that the other instance is gone,
    and silently moves - stranding the user's open GUI tab on a dead port, and
    making the post-update watchdog poll the old port until it times out and
    auto-rolls back a perfectly healthy build.

    Any -p / --port already on the command line is replaced by the one appended,
    so repeated restarts keep a single -p. Only serve/gui reach a restart, and
    both accept -p; a caller with no known port (a bare create_app() that never
    advertised) passes None and gets the untouched command line."""
    import sys

    from localm import selfcmd
    from localm.portmux import argv_with_port
    return selfcmd.argv(*argv_with_port(sys.argv[1:], port))


def _execv_argv(argv: list) -> list:
    """The argv list to hand os.execv. On Windows each element is wrapped in
    the quoting the child's command-line parser reverses; on every other
    platform the list is returned unchanged."""
    import subprocess
    if os.name != "nt":
        return list(argv)
    return [subprocess.list2cmdline([a]) for a in argv]


def _mark_fds_noninheritable() -> None:
    """Mark every open fd >= 3 non-inheritable. Call this immediately before
    ANY os.execv() in this module - os.execv does NOT close fds on its own,
    so an inherited listening socket or log FileHandler survives into the
    re-exec'd image otherwise (POSIX O_CLOEXEC / Windows handle inheritance
    is what actually drops them at exec). Best-effort per fd; stdin/stdout/
    stderr (0-2) are left inheritable so the new process keeps the console.
    Shared by _do_restart's graceful path and _hang_restart_action's forced
    fallback - see test_hang_restart_forced_fallback_marks_fds_non_inheritable."""
    try:
        max_fd = 4096
        try:
            import resource
            soft = resource.getrlimit(resource.RLIMIT_NOFILE)[0]
            if isinstance(soft, int) and 0 < soft < max_fd:
                max_fd = soft
        except Exception:
            pass  # no resource module (Windows) - the 4096 default is plenty
        for fd in range(3, max_fd):
            try:
                os.set_inheritable(fd, False)
            except OSError:
                pass  # not an open fd
    except Exception:
        pass  # never let fd hygiene block the restart


#: Why the system refused to start the new process of a restart, while the restart
#: keeps trying; None otherwise. Requests are answered 503 with it meanwhile.
restart_waiting: Optional[str] = None
#: Seconds before the next try after a refused start; the last one repeats.
_RETRY_DELAYS = (1.0, 2.0, 5.0, 10.0)

#: portmux.stop_count() when the restart under way began; None outside one.
_stops_at_restart: Optional[int] = None
#: Held while a restart is under way: a second one returns at once.
_restart_running = threading.Lock()
#: What the restart or stop under way is doing, said by /api/live and /whoami: "unloading",
#: "card", "repair", "parts", "rollback", "restart", "update" or "stopping"; None outside one.
restart_step: Optional[str] = None
#: Set in the process a restart starts after a refused or died start: how many it took.
_RESTART_TRIES_ENV = "LOCALM_RESTART_TRIES"


def _say_step(step: Optional[str]) -> None:
    """Set :data:`restart_step` to *step* and wake the open live streams. A step other than
    "stopping" and None counts only while a restart is under way; "stopping" stays until
    None. Never waits and never raises."""
    global restart_step
    if step == restart_step:
        return
    if step not in (None, "stopping") and (restart_step == "stopping"
                                           or not _restart_running.locked()):
        return
    restart_step = step
    try:
        from localm import livefeed
        livefeed.poke()
    except Exception:
        _dbg_swallow("the open pages could not be woken for a restart step (non-fatal)")


def _do_restart(*, port: Optional[int] = None,
                instance_id: Optional[str] = None, update=None, card: bool = False,
                frozen: bool = False) -> bool:
    """:func:`_restart_once`, one at a time. Returns False when another restart is under
    way and this one did nothing."""
    if not _restart_running.acquire(blocking=False):
        from localm.debuglog import logger as _dbg
        _dbg.info("already restarting")
        return False
    global _stops_at_restart
    from localm import portmux
    try:
        _stops_at_restart = portmux.stop_count()
        _restart_once(port=port, instance_id=instance_id, update=update, card=card, frozen=frozen)
    finally:
        _stops_at_restart = None
        _restart_running.release()
        if restart_step != "stopping":
            _say_step(None)
    return True


@_media_runs_again()
def _restart_once(*, port: Optional[int] = None,
                  instance_id: Optional[str] = None, update=None, card: bool = False,
                  frozen: bool = False) -> None:
    """Restart this server IN PLACE. Unload the model FIRST (clean native
    teardown, like _do_shutdown - a hard re-exec while it is loaded can segfault),
    clear the crash marker so this intentional restart is not reported as a crash,
    then re-exec the same command line so the server comes back on the same port.
    os.execv replaces the process image and does not return on success. Separated
    from the route so it can be tested without actually re-execing.

    *instance_id* (app.state.instance_id, set by instances.advertise()) scopes
    the crash-marker clear to THIS instance only - see _do_shutdown and
    localm/bugreport/crash_guard.py's per-instance-scoping note. The re-exec'd
    process re-advertises and gets a fresh instance_id of its own, so no
    persistence across the restart is needed.

    *port* is the port this instance is actually bound to (app.state.instance_port,
    set by advertise()); it is pinned into the re-exec command line so "comes back
    on the same port" is TRUE rather than merely intended - see _restart_argv.

    *update*, an ``updater_handoff.Prepared``, is handed over to the program the build
    ships as the last act before the re-exec (:func:`_hand_off_update`); the re-exec'd
    process waits for it at the gate of ``localm/__init__.py``.

    *card* exchanges what ``card_setup`` prepared, which can take minutes; no other restart
    begins meanwhile.

    *frozen*: the hang alarm restarts it (:func:`model_for_restart`, *failing*).

    Free VRAM is captured BEFORE the teardown below so the wait after it (once
    every native free has been issued) can confirm the releases actually landed
    before re-exec spawns a fresh worker into them. Best-effort: an
    unmeasurable or wedged probe must not block a restart the user asked for,
    and vram_capacity() is itself deadline-bounded."""
    if card_restart.is_set() and not card:
        from localm.debuglog import logger as _dbg
        _dbg.info("already restarting, with the setup for another graphics card")
        return
    _say_step("unloading")
    from localm import bugreport as _guard_state
    armed = instance_id is not None and _guard_state.armed_instance_id() == instance_id
    _note_loaded_model(frozen)
    _end_private_media_runs()
    # Stop the child processes of any in-flight background job FIRST. A start_cli
    # job runs `python -m localm <cmd>` as a real child (a model pull, a runtime
    # provision, a ComfyUI setup): os.execv below bypasses atexit, the job worker
    # thread is a daemon so its finally may never run, and the Popen carries no
    # creationflags - so without this the child is simply ABANDONED: a child
    # that writes nothing to stdout survives and keeps working untracked, while
    # one that flushes output dies at its next write on the broken pipe,
    # mid-operation and with no cleanup. See
    # jobs.terminate_children_for_exit for both arms.
    #
    # FIRST in the sequence, before the engine and embedder teardown below,
    # because a media child can itself hold VRAM and any child can keep writing
    # to the data dir - both of which the teardown below is trying to finish.
    #
    # The registry is left saying "running" rather than cancelled: the next
    # start reconciles those rows to "interrupted", which is the honest word for
    # a server that stopped while work was in flight.
    try:
        from localm.jobmanager import terminate_children_for_exit
        _killed = terminate_children_for_exit()
        if _killed:
            from localm.debuglog import logger as _dbg
            _dbg.info("terminated %d in-flight job child process(es) on restart", _killed)
    except Exception:
        _dbg_swallow("terminating job child processes during restart failed "
                     "(non-fatal); a child may be left running")
    # Same reasoning as the job-children step above, for the coder plugin's
    # separate background shell/agent registry: os.execv bypasses atexit too,
    # so without this a coder background job survives the re-exec'd server.
    try:
        from localm.plugins.coder.background import terminate_all_for_exit
        _coder_killed = terminate_all_for_exit()
        if _coder_killed:
            from localm.debuglog import logger as _dbg
            _dbg.info("terminated %d coder background job(s) on restart", _coder_killed)
    except Exception:
        _dbg_swallow("terminating coder background jobs during restart failed "
                     "(non-fatal); a job may be left running")
    # Live GUI coder sessions are closed the way a graceful stop closes
    # them. See test_a_failure_closing_sessions_does_not_block_the_stop.
    try:
        from localm.plugins.coder.sessions import close_all_for_exit
        _sessions_closed = close_all_for_exit()
        if _sessions_closed:
            from localm.debuglog import logger as _dbg
            _dbg.info("closed %d coder session(s) on restart", _sessions_closed)
    except Exception:
        _dbg_swallow("closing coder sessions during restart failed "
                     "(non-fatal); a session may not record its end",
                     level="warning")
    # Browsers this server opened, with their throwaway profiles.
    try:
        _browsers = sys.modules.get("localm.browser.session")
        if _browsers is not None:
            _browsers.close_all_for_exit()
    except Exception:
        _dbg_swallow("closing the browsers during restart failed "
                     "(non-fatal); a browser profile folder may stay",
                     level="warning")
    # Any ComfyUI instance localm itself launched runs in a detached process
    # group so stop_comfy() can kill its whole tree on demand - which also
    # means it does NOT die on its own when this process re-execs. Left
    # unstopped it keeps running, orphaned, holding whatever VRAM/RAM its
    # last job loaded, alongside the freshly re-exec'd server.
    try:
        from localm.media.comfy_client import stop_all_spawned_comfy
        _comfy_stopped = stop_all_spawned_comfy()
        if _comfy_stopped:
            from localm.debuglog import logger as _dbg
            _dbg.info("stopped %d localm-launched ComfyUI instance(s) on restart",
                      _comfy_stopped)
    except Exception:
        _dbg_swallow("stopping localm-launched ComfyUI instance(s) during restart "
                     "failed (non-fatal); one may be left running")

    # had_engines asks "is anything ACTUALLY loaded" (worth waiting on), not
    # merely "is the dict non-empty": unload_all_models/idle-unload both KEEP a
    # now-unloaded engine's entry in _engines so a later request reloads it
    # lazily (see their own docstrings), so a dict-non-emptiness check would
    # make EVERY restart on a server that ever idle-unloaded a model pay the
    # wait's full timeout for nothing - the exact "no delay in the common
    # case" claim below would be false. getattr defaults to False so a test
    # double that does not define .loaded (never holding real VRAM) is
    # correctly treated as nothing-to-wait-for. Computed before any
    # unload/release below, and used to gate the free-VRAM read that follows.
    had_engines = any(getattr(e, "loaded", False) for e in _engines.values())
    if not had_engines and _engine is not None and _engine not in _engines.values():
        had_engines = bool(getattr(_engine, "loaded", False))

    # Cheap: a lock check, not a probe. Must run before release_for_exit() below.
    embedder_had_something = False
    try:
        from localm.inference import embedder as _embedder_mod
        embedder_had_something = _embedder_mod.loaded_path() is not None
    except Exception:
        _dbg_swallow("embedder loaded-state check during restart failed (non-fatal)")
    try:
        from localm.inference import reranker as _reranker_mod
        embedder_had_something = embedder_had_something or _reranker_mod.is_resident()
    except Exception:
        _dbg_swallow("reranker loaded-state check during restart failed (non-fatal)")
    try:
        from localm.inference import speech as _speech_mod
        embedder_had_something = embedder_had_something or _speech_mod.is_resident()
    except Exception:
        _dbg_swallow("speech loaded-state check during restart failed (non-fatal)")

    # A subprocess-isolated GPU probe when torch is not resident. See
    # test_do_restart_skips_vram_wait_when_nothing_was_loaded.
    free_before = read_free = None
    if had_engines or embedder_had_something:
        try:
            read_free = _release_reader_of_all()
            free_before = read_free()
        except Exception:
            _dbg_swallow("free-VRAM read before restart failed (non-fatal)")

    _cancel_generations_for_exit()
    # Unload all engines in the multi-model dictionary
    for engine in list(_engines.values()):
        try:
            engine.unload()
        except Exception:
            # Best-effort clean teardown before re-exec; a failed unload must not
            # block the restart, but log it (a hard re-exec while loaded can
            # segfault, so a breadcrumb helps if that happens).
            _dbg_swallow("engine unload during restart failed (non-fatal)")
    # Unload mocked _engine if it is set and wasn't in _engines
    if _engine is not None and _engine not in _engines.values():
        try:
            _engine.unload()
        except Exception:
            _dbg_swallow("engine unload during restart failed (non-fatal)")
    # Also release the shared embedder - a separate lifecycle from _engines (see
    # localm.inference.embedder's module docstring), so a restart actually
    # frees ALL resident VRAM before re-exec, not just the chat engines. Same
    # swallow-but-log pattern as the engine unload above: restart must proceed
    # regardless, but a failure stays discoverable.
    released_embedder = False
    try:
        from localm.inference import embedder as _embedder_mod
        # Lock-free release, as in _do_shutdown above. os.execv is the same case
        # as the exit there: it replaces this process image but does NOT touch the
        # separate worker child, and bypasses atexit, so without this the old
        # worker survives the restart holding VRAM while the restarted server
        # spawns a second one.
        released_embedder = _embedder_mod.release_for_exit()
    except Exception:
        _dbg_swallow("embedder release during restart failed (non-fatal)")
    try:
        from localm.inference import reranker as _reranker_mod
        released_embedder = _reranker_mod.release_for_exit() or released_embedder
    except Exception:
        _dbg_swallow("reranker release during restart failed (non-fatal)")
    try:
        from localm.inference import speech as _speech_mod
        released_embedder = _speech_mod.release_for_exit() or released_embedder
    except Exception:
        _dbg_swallow("speech worker release during restart failed (non-fatal)")
    _discard_held_media()
    _finish_comgr_temp()

    # Wait for the frees above to actually land before re-exec. The re-exec'd
    # process spawns a brand-new GGUF worker that constructs a fresh
    # llama_context on startup (plugins/gui/cli.py's preload thread) with no
    # idea a restart just freed anything. If the GPU driver has not finished
    # reclaiming the just-freed VRAM by the time the fresh worker allocates,
    # that construction races the still-reclaiming driver, so this waits the
    # same way switch_engine's in-process model swap already waits before
    # constructing its replacement. Skipped when nothing was actually unloaded
    # (a model-less restart), so the common case pays no delay.
    if (had_engines or released_embedder) and read_free is not None and free_before is not None:
        try:
            from localm.vram import wait_for_vram_release
            wait_for_vram_release(read_free, before_bytes=free_before)
        except Exception:
            _dbg_swallow("VRAM-release wait before restart failed (non-fatal)")

    # A newer version is installed than this process runs: that version carries
    # the update steps out at its own start (cli._core._update_steps_at_start).
    from localm import updater as _updater
    deferred = _updater.newer_version_installed()
    if not deferred:
        _finish_pending_runtime_update(**({"card": True} if card else {}))
    # The last word: nothing waits for a page to get it.
    if update is None:
        _say_step("restart")

    # A plain restart of the same version leaves the crash watchdog watching over it;
    # an update is guarded by the program that carries it out.
    watched = update is None and instance_id is not None and _same_version()
    if not watched:
        try:
            from localm import bugreport
            bugreport.disarm_crash_guard(instance_id=instance_id)
        except Exception:
            # Same misattribution hazard as _do_shutdown: an uncleared crash marker
            # makes this intentional restart look like a crash next boot. Log it.
            _dbg_swallow("could not disarm crash guard on restart; next boot may "
                         "misreport this intentional restart as a crash", level="warning")

    try:
        if _session_recorder is not None:
            _session_recorder.close()
    except Exception:
        _dbg_swallow("audit log close during restart failed (non-fatal)")

    try:
        from localm.debuglog import dump_ring_buffer, flush_log_handlers, recent_activity
        # Privacy mode opts out of ALL automatic disk traces, so skip the
        # crash-recovery breadcrumb dumps (ring buffer + pre_restart.log): they are
        # session-derived INFO breadcrumbs written without the user asking. The
        # keep_diagnostics toggle overrides that (a tester who wants a report has
        # opted in); _diagnostics_allowed() folds both in and fails toward privacy
        # (skip) when the mode/config cannot be resolved.
        if _diagnostics_allowed():
            dump_ring_buffer()
            # Also write a clear text log for the bug reporter to ingest directly,
            # in case the JSON buffer fails to load back into memory.
            from localm.config import home_dir
            pre_log = home_dir() / "logs" / "pre_restart.log"
            pre_log.parent.mkdir(parents=True, exist_ok=True)
            pre_log.write_text("\n".join(recent_activity()), encoding="utf-8")
        # Flush all log handlers before os.execv so no buffered lines are lost
        # (Task 1: log durability / save-bug). This flushes already-open handlers;
        # it creates no new trace file, so it is safe in privacy mode too.
        flush_log_handlers()
    except Exception:
        # Best-effort crash-recovery breadcrumbs (ring buffer + pre_restart.log)
        # and the handler flush; a failure here must not block the restart, but it
        # means the next boot has fewer diagnostics, so log rather than swallow.
        _dbg_swallow("pre-restart breadcrumb dump / log flush failed (non-fatal)")

    _mark_fds_noninheritable()
    _set_restart_env()

    if update is not None:
        _hand_off_update(update, port)
        # An update that was not started restarts this version.
        _say_step("update" if os.environ.get("LOCALM_UPDATE_PRIMARY") else "restart")
    _execv_restart(port, instance_id, update_steps_done=not deferred, watched=watched,
                   armed=armed)


def _hand_off_update(prepared, port: Optional[int]) -> None:
    """Hand the prepared update over (``updater_handoff.hand_off``) and mark the coming
    re-exec as the process that goes on with it. When that fails, the update is
    discarded, the reason is written where Settings shows it, and the restart loads
    this version again."""
    from localm import updater_handoff
    from localm.debuglog import logger as _dbg
    try:
        updater_handoff.hand_off(prepared, mode="server",
                                 confirmed=[p["key"] for p in prepared.processes],
                                 watch=prepared.watch, relaunch=_restart_argv(port),
                                 say=_dbg.info)
    except Exception as e:
        _dbg.warning("the update to %s was not started: %s", prepared.new, e)
        updater_handoff.note_failed(prepared, f"The update to {prepared.new} was not "
                                              f"started: {e}")
        return
    _set_restart_var("LOCALM_UPDATE_PRIMARY", prepared.id)


def _finish_pending_runtime_update(card: bool = False) -> bool:
    """Carry out the native runtime re-provision an applied update left pending
    (``updater_runtime.finish_pending``), once this server's models, workers and
    jobs are stopped: stops the runtime probe daemon, then this install's other
    processes that hold the runtime, then provisions in a child process. When
    the runtime cannot be updated, the update's code is rolled back
    (``updater.rollback_last``) so the restart loads the previous version with
    its own runtime. Logs each step and the outcome; never raises, so the
    restart always proceeds. Returns True when the update was rolled back, False
    otherwise, a rollback that did not complete included.

    Then the component update the applied update left pending
    (``updater_components.finish_pending``: sd.cpp, KoboldCpp, the managed
    ComfyUI, uv), with the same rollback when a component cannot be updated.

    While it runs, the GPU meter spawns no torch probe child
    (``discover.torch_probes_held``, which also waits for running ones) and no
    runtime probe daemon (``_loader.probe_daemon_held``, which also stops a
    running one), so no process of this install holds PyTorch's libraries or the
    native runtime for it. With *card* the prepared setup for another graphics card
    (``card_setup.finish``) comes first."""
    try:
        from localm import card_setup, discover
        from localm.inference.backends.llamacpp._loader import probe_daemon_held
        with discover.torch_probes_held(), probe_daemon_held():
            if card:
                _say_step("card")
                card_setup.finish()
            return _finish_pending_update_steps()
    except Exception:
        _dbg_swallow("the pending runtime update or its rollback could not be carried out "
                     "during the restart", level="warning")
        return False


def _finish_pending_update_steps() -> bool:
    """The body of :func:`_finish_pending_runtime_update`: the pending runtime
    re-provision, then the pending component update; when either fails, the
    whole update is rolled back (:func:`_roll_back_during_restart`), unless a
    repair recorded it (``updater_parts.repair``), which is only logged. When
    none is pending but this version pins another runtime build or other
    component versions than the installed ones (``catch_up``, after an update
    by an older localm), they are recorded as a repair and carried out the same
    way. Returns True when the update was rolled back. Raises on an unexpected
    failure."""
    from localm import updater_components, updater_runtime
    from localm.debuglog import logger as _dbg
    pending = updater_runtime.read_pending()
    if pending is None and updater_runtime.catch_up(repair=True) is not None:
        pending = updater_runtime.read_pending()
        _dbg.info("runtime update during restart: this version pins another runtime build "
                  "than the installed one; installing it")
    if pending is not None:
        _say_step("repair" if pending.get("repair") else "parts")
        status = updater_runtime.finish_pending(
            say=lambda m: _dbg.info("runtime update during restart: %s", m))
        if updater_runtime.failed(status):
            if pending.get("repair"):
                _dbg.warning("runtime repair during restart: %s", status["note"])
            else:
                _dbg.warning("runtime update during restart: %s; rolling the update back",
                             status["note"])
                updater_components.clear_pending()
                return _roll_back_during_restart()
        if status is not None:
            (_dbg.warning if status["state"] == "kept" else _dbg.info)(
                "runtime update during restart: %s", status["note"])
    comp_pending = updater_components.read_pending()
    if comp_pending is None and updater_components.catch_up(repair=True) is not None:
        comp_pending = updater_components.read_pending()
        _dbg.info("component update during restart: this version pins other component "
                  "versions than the installed ones; installing them")
    if comp_pending is None:
        return False
    _say_step("repair" if comp_pending.get("repair") else "parts")
    status = updater_components.finish_pending(
        say=lambda m: _dbg.info("component update during restart: %s", m))
    if status is None:
        return False
    if status["state"] in ("updated", "current"):
        _dbg.info("component update during restart: %s", status["note"])
        return False
    if comp_pending.get("repair"):
        _dbg.warning("component repair during restart: %s", status["note"])
        return False
    _dbg.warning("component update during restart: %s; rolling the update back",
                 status["note"])
    return _roll_back_during_restart()


def _roll_back_during_restart() -> bool:
    """Roll the applied update back (``updater.rollback_last``: components and
    venv, runtime, code) and return True. A rollback that cannot be done is logged
    at ERROR with what it left and returns False; the restart still proceeds. An
    unexpected failure raises."""
    from localm import _version, updater
    from localm.bugreport import LocalmError
    from localm.debuglog import logger as _dbg
    _say_step("rollback")
    try:
        updater.rollback_last(say=lambda m: _dbg.info("rollback during restart: %s", m))
        _dbg.info("rollback during restart: localm %s and its parts were put back",
                  _version.read_version())
        return True
    except LocalmError as e:
        _dbg.error("rollback during restart: the update could not be rolled back (%s: %s); "
                   "localm %s is installed and Settings > System > Updates > Installed parts "
                   "shows which parts disagree", e.summary, e.reason, _version.read_version())
        return False


# Seconds a server started by a restart of an older localm answers before it
# restarts itself to carry out this version's update steps (see
# _restart_for_pending_update_steps): long enough for that build's update
# watchdog, which polls every 2 s, to see it come up.
UPDATE_STEPS_RESTART_DELAY_S = 10.0


def _restart_for_pending_update_steps(app) -> None:
    """When ``LOCALM_FINISH_UPDATE_AFTER_START`` is set (``cli/_core.py``: a
    restart by an older localm re-executed this server and this version's
    runtime or components are not installed yet), remove it and request a
    restart :data:`UPDATE_STEPS_RESTART_DELAY_S` seconds from now, which
    carries the steps out (:func:`_finish_pending_runtime_update`)."""
    import os
    if not os.environ.pop("LOCALM_FINISH_UPDATE_AFTER_START", None):
        return
    from localm.debuglog import logger as _dbg
    _dbg.info("restarting in %.0f s to install this version's native runtime and "
              "components", UPDATE_STEPS_RESTART_DELAY_S)
    _request_restart(delay=UPDATE_STEPS_RESTART_DELAY_S,
                     port=getattr(app.state, "instance_port", None),
                     instance_id=getattr(app.state, "instance_id", None))


def _stopped_meanwhile(instance_id: Optional[str], armed: bool,
                       stops: Optional[int] = None) -> bool:
    """Whether this server was stopped while it was restarting: it is ending, a stop was
    asked of it, portmux.stop_count() is no longer *stops* (when given), or the crash
    guard has been cleared although *armed* says it was armed."""
    from localm import bugreport, portmux
    from localm.vram import PROCESS_ENDING
    return (PROCESS_ENDING.is_set() or portmux.stop_asked()
            or (stops is not None and portmux.stop_count() != stops)
            or (armed and bugreport.armed_instance_id() != instance_id))


def _same_version() -> bool:
    """Whether the installed localm is the version this process runs."""
    from localm import _version
    return _version.read_version() == _version.AT_START


def _hand_restart_to_the_watchdog(port: Optional[int], instance_id: str) -> bool:
    """Replace this instance's crash marker by the record of the restart, so that the
    crash watchdog starts the server again when the next process does not come up
    (:mod:`localm.restart_record`). When the record cannot be written, the crash guard is
    disarmed instead. Returns whether a record was written."""
    from localm import bugreport, instances, portmux, restart_record
    variables = {name: os.environ[name]
                 for name in [*_restart_env_before, "LOCALM_HANG_RESTART_HISTORY"]
                 if name in os.environ}
    try:
        record = restart_record.hand_over(
            bugreport._crash_dir(home=None), instance_id, port=port,
            root_dir=instances.resolve_root_dir(), watchdog_pid=portmux.watchdog_pid(),
            variables=variables)
    except Exception:
        _dbg_swallow("the record of this restart could not be written; a next process that "
                     "does not come up is not started again", level="warning")
        bugreport.disarm_crash_guard(instance_id=instance_id)
        return False
    if record is None:
        return False
    _set_restart_var(restart_record.ENV, str(record))
    bugreport.release_crash_trace(instance_id=instance_id)
    return True


def _execv_restart(port: Optional[int], instance_id: Optional[str], *,
                   update_steps_done: bool = False, watched: bool = False,
                   armed: bool = False) -> None:
    """Remove this instance's own registry entry, then re-exec this server with
    os.execv. The re-exec'd process registers under a new instance id.

    The re-exec'd process inherits this process's environment with what
    _set_restart_env and _hand_off_update set and two more variables, set in
    ``os.environ`` for the exec. With
    *update_steps_done* (this restart carried out the pending update steps,
    :func:`_finish_pending_runtime_update`), ``LOCALM_UPDATE_STEPS_DONE`` is the
    installed version, and its start-up then does not repeat them.
    ``LOCALM_RESTARTED_FROM`` is ``<pid>-<start>`` of this process: the re-exec'd
    one writes it into its file at the gate of ``localm/__init__.py``, which removes
    the variable, so that an update matches it to the server it restarted from.

    With *watched*, the crash watchdog keeps watching over the re-exec
    (:func:`_hand_restart_to_the_watchdog`); the stop signals are held back until the
    next process has its handlers. A stop asked meanwhile (:func:`_stopped_meanwhile`,
    with *armed* whether the crash guard was armed when the restart began) ends the
    restart here: nothing is re-executed and the record is deleted.

    When the system refuses to start the program, it is tried again after
    :data:`_RETRY_DELAYS`, until it starts or the server is stopped; meanwhile
    :data:`restart_waiting` names the reason and the registry entry is there. After an
    update was handed over it is not tried again: the process ends with status 1 and the
    update program starts the new version. When the restart ends without a re-exec, every
    variable it set (_set_restart_var) gets the value it had before and the entry is
    written back."""
    import itertools
    import os
    import sys
    import time

    from localm import _version, bugreport, instances, portmux, procs, restart_record
    global restart_waiting
    stops = _stops_at_restart if _stops_at_restart is not None else portmux.stop_count()
    removed = None
    blocked = None
    try:
        removed = instances.unregister_own(instance_id)
    except Exception:
        _dbg_swallow("removing this instance's registry entry before the restart "
                     "failed (non-fatal); `localm ps` may list it until it is "
                     "reaped", level="warning")
    try:
        if update_steps_done:
            _set_restart_var("LOCALM_UPDATE_STEPS_DONE", _version.read_version())
        me = procs.current()
        if me is not None:
            _set_restart_var("LOCALM_RESTARTED_FROM", f"{me.pid}-{me.start}")
        # From here on *armed* says that a cleared crash guard means a stop: not when
        # this restart cleared it itself.
        armed = armed and watched
        if watched and instance_id:
            guarded = bugreport.armed_instance_id() == instance_id
            if _hand_restart_to_the_watchdog(port, instance_id):
                blocked = restart_record.block_stops()
            elif guarded:
                armed = armed and bugreport.armed_instance_id() == instance_id
        procs.ended(os.getpid())
        delays = itertools.chain(_RETRY_DELAYS, itertools.repeat(_RETRY_DELAYS[-1]))
        tries = 0
        while True:
            # A stop sets its flag before it deletes a record, and the record is written
            # before the flags are read: a stop is seen here, or takes the record with it.
            if (watched or restart_waiting) and _stopped_meanwhile(instance_id, armed, stops):
                from localm.debuglog import logger as _dbg
                _dbg.info("LocaLM was stopped while it was restarting; not starting it again")
                restart_waiting = None
                restart_record.unblock_stops(blocked)
                restart_record.cancel(bugreport._crash_dir(home=None), [instance_id])
                _put_restart_env_back()
                instances.restore_own(removed)
                return
            try:
                # os.execv, not os.execve: on Windows the C runtime's execve crashes this
                # process when its environment has no "=X:" drive entry.
                # See test_a_restart_without_drive_entries_starts_the_server_again.
                tries += 1
                _set_restart_var(_RESTART_TRIES_ENV, str(tries) if tries > 1 else None)
                os.execv(sys.executable, _execv_argv(_restart_argv(port)))
                break  # reached only when the re-exec is stubbed
            except Exception as e:
                from localm.debuglog import end_process
                from localm.debuglog import logger as _dbg
                if os.environ.get("LOCALM_UPDATE_PRIMARY"):
                    _dbg.error("the restart could not start: %s. The update goes on once "
                               "this server has ended.", e)
                    end_process(1)
                reason = getattr(e, "strerror", None) or type(e).__name__
                wait = next(delays)
                say = _dbg.warning if reason != restart_waiting else _dbg.debug
                say("the restart could not start: %s; trying again in %.0f s", e, wait)
                restart_waiting = reason
                _say_step(None)
                # `localm ps` and `localm stop` find the waiting server.
                try:
                    instances.restore_own(removed)
                except Exception:
                    _dbg_swallow("listing the waiting server failed", level="warning")
                until = time.monotonic() + wait
                while (time.monotonic() < until
                       and not _stopped_meanwhile(instance_id, armed, stops)):
                    time.sleep(0.2)
                try:
                    removed = instances.unregister_own(instance_id)
                except Exception:
                    _dbg_swallow("removing this instance's registry entry before the next "
                                 "try failed", level="warning")
    except BaseException:
        restart_waiting = None
        restart_record.unblock_stops(blocked)
        if watched:
            restart_record.cancel(bugreport._crash_dir(home=None), [instance_id])
        _put_restart_env_back()
        try:
            instances.restore_own(removed)
        except Exception:
            _dbg_swallow("writing back this instance's registry entry after a "
                         "failed re-exec failed", level="warning")
        raise


#: Set while a restart exchanges the parts for another graphics card.
card_restart = threading.Event()


def _can_bind(host: str) -> bool:
    """Whether a socket can be bound to *host* on this computer now."""
    import socket
    try:
        family, kind, proto, _name, address = socket.getaddrinfo(
            host, 0, type=socket.SOCK_STREAM, flags=socket.AI_PASSIVE)[0]
        with socket.socket(family, kind, proto) as probe:
            probe.bind(address)
        return True
    except OSError:
        return False


def _next_address(app) -> Optional[dict]:
    """Where a restarted server is reached, when that differs from now: ``{"scheme",
    "host" (None: every address), "local_only"}``. None when it stays, or cannot be
    told. A restart keeps the command line and the port; the address and the
    encryption the command line does not name come from the settings."""
    import sys

    from localm.auth import MIN_KEY_LEN, any_key_configured, get_api_key
    from localm.bindhost import is_loopback_host, is_valid_bind_host
    from localm.config import load_config
    args = sys.argv[1:]

    def given(*names: str) -> bool:
        return any(a == n or a.startswith(n + "=") for a in args for n in names)

    now_host = getattr(app.state, "bind_host", None)
    now_scheme = getattr(app.state, "instance_scheme", None)
    if not now_host or not now_scheme:
        return None
    cfg = load_config()
    host = now_host
    if not (given("--host") or any(a.startswith("-H") for a in args)):
        host = str(cfg.get("bind_host") or "127.0.0.1")
        # As at start: an address past this computer needs a strong key and has to bind.
        strong = "--insecure" in args or (
            any_key_configured() and len(get_api_key() or "") >= MIN_KEY_LEN)
        if not is_valid_bind_host(host) or not (
                is_loopback_host(host) or (strong and _can_bind(host))):
            host = "127.0.0.1"
    elif getattr(app.state, "bind_fallback", None):
        return None     # the command line's address was not taken: not known what comes
    scheme = now_scheme
    if not given("--no-tls", "--tls-cert"):
        if cfg.get("tls_enabled", True) is False or is_loopback_host(host):
            scheme = "http"
        else:
            scheme = "https"
    every = host in ("0.0.0.0", "::")
    moved = host != now_host and not every and not (
        is_loopback_host(host) and is_loopback_host(now_host))
    if scheme == now_scheme and not moved:
        return None
    return {"scheme": scheme, "host": None if every else host,
            "local_only": is_loopback_host(host)}


def _restart_notice(app, *, owner: bool, card: bool = False, update: bool = False) -> dict:
    """What is known as a restart is asked, for the page to say while it waits:
    ``work`` is "card" (set up for another graphics card), "update", "repair" or None,
    and ``address`` is :func:`_next_address`, for the owner only. Never raises."""
    notice: dict = {"work": "update" if update else "card" if card else None,
                    "address": None}
    try:
        from localm import updater_components, updater_runtime
        if notice["work"] is None:
            pending = [p for p in (updater_runtime.read_pending(),
                                   updater_components.read_pending()) if p]
            if pending:
                notice["work"] = ("repair" if all(p.get("repair") for p in pending)
                                  else "update")
        if owner:
            notice["address"] = _next_address(app)
    except Exception:
        _dbg_swallow("what this restart changes could not be told to the page",
                     level="warning")
    return notice


def _request_restart(delay: float = 0.25, *, port: Optional[int] = None,
                     instance_id: Optional[str] = None, update=None, card: bool = False) -> None:
    """Run _do_restart shortly after returning, so the 200 response flushes to the
    client before the process re-execs (mirrors _request_shutdown). *port*,
    *instance_id*, *update* and *card* are forwarded to _do_restart unchanged - see its
    docstring."""
    import threading
    import time as _t
    if card:
        card_restart.set()

    def _run():
        _t.sleep(delay)
        try:
            _do_restart(port=port, instance_id=instance_id, update=update,
                        **({"card": True} if card else {}))
        finally:
            if card:
                card_restart.clear()

    threading.Thread(target=_run, daemon=True).start()


def _init_engine_state(engine: Optional[Engine]) -> None:
    """Reset the engine registry for a fresh app, then publish *engine*, when
    given, as the default and active model with its own inference semaphore.
    First step of create_app(): every name here is a module global the route
    groups and the model-lifecycle functions read live."""
    global _engine, _inference_sem, _engines, _engines_lru, _default_model_name, _active_model_name, _last_active_model_name, _inference_sems, _last_activity_per_model, _embedder_sem, _start_file_engine

    _engines.clear()
    _engines_lru.clear()
    _registered_seen.clear()
    _inference_sems.clear()
    _embedder_sem = None
    _last_activity_per_model.clear()
    _last_request_per_model.clear()
    _routing_latch.clear()
    _routing_loaded.clear()
    # A fresh app boot must never carry over a name remembered from a
    # previous create_app() call in the same process (test reuse, a restart) -
    # see _last_active_model_name's own docstring for why it exists at all.
    _last_active_model_name = None
    _start_file_engine = None

    if engine is not None:
        from localm.config import load_registry
        if engine.display_name in load_registry():
            _registered_seen.add(engine.display_name)
        else:
            _start_file_engine = engine
        _engines[engine.display_name] = engine
        _engines_lru.append(engine.display_name)
        _default_model_name = engine.display_name
        _active_model_name = engine.display_name
        _engine = engine
        _inference_sem = InferenceGate()
        _inference_sems[engine.display_name] = _inference_sem
        _last_activity_per_model[engine.display_name] = time.monotonic()
    else:
        _default_model_name = None
        _active_model_name = None
        _engine = None
        _inference_sem = None


def _init_session_audit():
    """Open the server's SessionRecorder for the "server" session mode (its
    audit log and transcript follow later changes to the configured mode),
    publish it as the module global _session_recorder for _do_restart and the
    lifespan's shutdown to close, and return the AppContext create_app() hands
    to the route groups. A recorder an earlier create_app() published is closed
    first, so its audit log file is released."""
    global _session_recorder
    from localm.audit import SessionRecorder
    if _session_recorder is not None:
        _session_recorder.close()
    _session_recorder = SessionRecorder("server", label="server")
    from localm.inference.app_assembly.context import AppContext
    return AppContext(recorder=_session_recorder)


def _remove_leftovers(app: FastAPI) -> None:
    """Remove what earlier localm processes left: generated media that was not to be
    kept and empty GPU temp folders. A private ComfyUI job one of them left
    unfinished is told to the owner, on the console and in the activity list (which
    no scoped key sees there: its owner is nobody's id), until the app showed it."""
    def tell(text: str, note) -> None:
        from localm.auth import any_key_configured
        from localm.console import console
        from localm.media import held
        console.print(text, style="yellow", markup=False)
        jobs = getattr(app.state, "jobs", None)
        if jobs is not None:
            jobs.add_note("imagine", text,
                          held.OWNER_ONLY if any_key_configured() else None,
                          lambda: held.dismiss_note(note))
    try:
        from localm.media import held
        held.sweep_leftovers(tell)
    except Exception:
        _dbg_swallow("removing generated media left by an earlier run failed", level="warning")
    from localm import comgr_temp
    comgr_temp.sweep()


#: Seconds a server is up before it writes the spare copy.
_SPARE_AFTER_S = 30.0


def _make_lifespan():
    """The app's lifespan. Startup publishes the running loop (_server_loop),
    sweeps expired browser sessions, installs the asyncio exception handler,
    runs the plugins' startup callbacks and starts the background services: the
    idle-unload loop, the heartbeat, the stack-dump watchdog, the executor
    saturation watch, the hang alarm, the cross-install GPU registry and the
    mmproj backfill. Most of those stay off under pytest; each guard says which.
    Shutdown stops them, leaves the GPU registry, clears _server_loop and closes
    the module global _session_recorder.

    It lives here, not in app_assembly, because every process-lifetime global
    it writes belongs to this module (ADR-0023)."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        global _inference_sem, _inference_sems, _active_model_name, _server_loop
        global _hang_dump_loop, _hang_alarm_instance, _hang_loop_thread
        # Publish the running loop so off-loop worker threads (the jobs runner) can
        # route a shared-engine unload back onto it via run_coroutine_threadsafe -
        # see unload_one_model and the _server_loop comment above.
        _server_loop = asyncio.get_running_loop()
        if _active_model_name:
            _inference_sem = InferenceGate()
            _inference_sems[_active_model_name] = _inference_sem
        # Prune expired browser sessions once at startup so an install that rarely
        # mints new sessions does not accumulate stale rows (create() only prunes
        # opportunistically). Best-effort: a sweep failure must never block startup.
        try:
            from localm import sessions as _sessions
            _sessions.sweep()
        except Exception:
            from localm.debuglog import logger as _dbg
            _dbg.warning("session sweep at startup failed", exc_info=True)
        await asyncio.get_running_loop().run_in_executor(None, _remove_leftovers, app)
        # Route an uncaught asyncio task exception through the bug reporter
        # instead of a silent "Task exception was never retrieved". Skipped under
        # pytest so the test runner keeps its own loop handling.
        if "pytest" not in sys.modules:
            try:
                from localm import bugreport
                bugreport.install_asyncio_handler(asyncio.get_running_loop())
            except Exception:
                # The very mechanism meant to surface silent asyncio-task failures
                # must not itself fail silently; log it (mirrors the session-sweep
                # guard just above) so its absence is discoverable.
                from localm.debuglog import logger as _dbg
                _dbg.debug("asyncio exception handler not installed (non-fatal)",
                           exc_info=True)
        # Plugins register() before the loop exists, so loop-dependent plugin
        # work (the jobs scheduler) is queued on the manager and run here, now
        # the loop is up. attach_engine runs after create_app, so the manager
        # resolves at lifespan time.
        _pm = getattr(app.state, "plugin_manager", None)
        if _pm is not None:
            _pm.run_startup_callbacks()
        # Optional idle-unload background task (config "idle_unload_seconds"); it
        # is a cheap no-op while disabled. Cancelled on shutdown so it never
        # outlives the app.
        idle_task = asyncio.create_task(_idle_unload_loop())
        # Skipped under pytest like its siblings below.
        told_task = None
        if "pytest" not in sys.modules:
            told_task = asyncio.create_task(_follow_loaded_model())

        # Heartbeat (_hb_monotonic) vs. the watchdog's disk-writing stall dump:
        # DECOUPLED, on two different gates. The heartbeat is pure in-memory
        # bookkeeping (_hang_heartbeat_loop writes nothing to disk, logs nothing,
        # sends nothing - see its docstring), so it carries none of the privacy
        # considerations that gate the stack-dump file below and runs whenever
        # "pytest" not in sys.modules, independent of mode. THREE independent
        # readers depend on it: the debug request log (debug_enabled(), below),
        # GET /debug/stacks (its own unconditional reachability gate), and the
        # watchdog thread's own stall check. Starting it inside the watchdog's
        # privacy/env gate instead would leave _hb_monotonic None for the whole
        # process lifetime whenever that gate is off (LOCALM_HANG_WATCHDOG=0, or
        # privacy mode on default config), making _loop_lag_seconds() report a
        # permanent 0.00 indistinguishable from "healthy". Best-effort: a startup
        # failure must never block serving.
        _hang_loop_thread = threading.get_ident()
        hb_task = None
        if "pytest" not in sys.modules:
            try:
                hb_task = asyncio.create_task(_hang_heartbeat_loop())
            except Exception as e:
                from localm.debuglog import logger as _dbg
                _dbg.debug("heartbeat task startup failed (continuing): %s", e)

        # The stack-dump-on-stall THREAD keeps its own, unchanged privacy gate:
        # on by default in the log/full session modes (the trace file is lazy,
        # created only on a real stall); in PRIVACY mode it stays OFF (no
        # automatic trace written to disk) UNLESS the user opted into keeping
        # diagnostics (_diagnostics_allowed) or explicitly forced it on
        # (LOCALM_HANG_WATCHDOG=1). LOCALM_HANG_WATCHDOG=0 opts out entirely.
        # Skipped under pytest so no thread lingers.
        hang_stop = hang_thread = hang_path = None
        from localm.debuglog import (
            hang_watchdog_active as _hw_active,
            hang_watchdog_verbose as _hw_verbose,
            hang_watchdog_threshold as _hw_secs,
            hang_trace_path as _hw_path,
        )
        # Whether the freeze trace may be written now, asked again at each write.
        _may_trace = _trace_gate(lambda: _hw_verbose() or _diagnostics_allowed())

        if _hw_active() and _may_trace() and "pytest" not in sys.modules:
            try:
                hang_path = _hw_path()
                hang_stop, hang_thread = _start_hang_watchdog(
                    _hw_secs(), hang_path, loop_thread=_hang_loop_thread,
                    may_write=_may_trace)
                if _hw_verbose():
                    # Explicit opt-in extras: asyncio debug logs any single callback
                    # that hogs the loop past the threshold (names the culprit at a
                    # lower cost than a full stall). Adds per-callback overhead, so
                    # it is NOT part of the default-on path.
                    loop = asyncio.get_running_loop()
                    loop.set_debug(True)
                    loop.slow_callback_duration = 0.5
            except Exception as e:
                from localm.debuglog import logger as _dbg
                _dbg.debug("hang watchdog startup failed (continuing): %s", e)

        # Stall watch: an in-memory record of every stall (kind, length, code
        # location) for GET /api/activity, and a helper process that reads the
        # threads from outside while Python is blocked. The records and the
        # helper's readings go to hang trace files only under the stack-dump
        # thread's gate above; otherwise they stay in memory. Skipped under
        # pytest and with LOCALM_HANG_WATCHDOG=0.
        stall_watch = None
        if _hw_active() and "pytest" not in sys.modules:
            try:
                from localm.debuglog import freeze_snapshot_path
                from localm.inference import _stall_watch as _sw
                may_write = _may_trace()
                trace_sink = (_stall_trace_writer(
                    (lambda: hang_path) if hang_path is not None else _hw_path,
                    _may_trace)
                    if may_write else None)
                stall_watch = _sw.StallWatch(
                    threshold=_hw_secs(),
                    heartbeat_gap=lambda: (
                        None if _hb_monotonic is None
                        else time.monotonic() - _hb_monotonic),
                    loop_thread=threading.get_ident(),
                    trace_sink=trace_sink,
                    snapshot_file=freeze_snapshot_path if may_write else None,
                    may_write=_may_trace,
                    server_activity=lambda: stall_server_activity(
                        getattr(app.state, "jobs", None))).start()
                _sw.set_active(stall_watch)
                from localm.bugreport import diagnostics as _report_sources
                from localm.inference import _stall_evidence as _se
                _report_sources.add_source(
                    "system_state", lambda: _se.state_lines(_se.report_state()))
                _report_sources.add_source(
                    "server_activity", lambda: _se.server_activity_lines(
                        stall_server_activity(getattr(app.state, "jobs", None))))
            except Exception as e:
                from localm.debuglog import logger as _dbg
                _dbg.warning("stall watch startup failed (continuing without it): %s", e)

        # Executor thread-pool saturation watch: a separate off-loop daemon
        # thread, always on (unlike the hang watchdog it sits beside, it logs
        # only pool names and integer counts - no paths, no chat content - so it
        # carries none of the privacy-mode considerations that gate the
        # stack-trace capture above). Skipped under pytest so no thread lingers,
        # matching the hang watchdog's own guard. Best-effort: a startup failure
        # must never block serving.
        sat_stop = sat_thread = None
        if "pytest" not in sys.modules:
            try:
                from localm.inference._executor_health import start_executor_saturation_watch
                # anyio's default thread pool (what
                # fastapi.concurrency.run_in_threadpool always uses) can only be
                # resolved from INSIDE a running event loop, so capture it ONCE
                # here and hand the reference to the plain background thread
                # below, which cannot fetch it itself. A capture failure degrades
                # to "anyio pool unobservable", logged rather than silently
                # claimed healthy.
                anyio_limiter = None
                try:
                    import anyio.to_thread
                    anyio_limiter = anyio.to_thread.current_default_thread_limiter()
                except Exception as e:
                    from localm.debuglog import logger as _dbg
                    _dbg.debug("could not capture anyio's default thread "
                              "limiter (continuing, its pool will report as "
                              "unobservable): %s", e)
                sat_stop, sat_thread = start_executor_saturation_watch(
                    asyncio.get_running_loop(), anyio_limiter=anyio_limiter)
            except Exception as e:
                from localm.debuglog import logger as _dbg
                _dbg.debug("executor saturation watch startup failed "
                          "(continuing): %s", e)

        # Stats prewarm: the CPU baseline and the first VRAM / GPU-load probes
        # start now, so the first status-bar poll finds readings. Skipped under
        # pytest like its siblings.
        if "pytest" not in sys.modules:
            try:
                from localm import sysstats as _sysstats
                threading.Thread(target=_sysstats.prewarm, name="localm-stats-prewarm",
                                 daemon=True).start()
            except Exception as e:
                from localm.debuglog import logger as _dbg
                _dbg.debug("stats prewarm startup failed (continuing): %s", e)

        # Hang ALARM: detect a hung server, surface it where a
        # user actually looks, and (by default) auto-restart when the hang is
        # provably a defect. Complements - does not replace - the forensic
        # stack-dump watchdog above: that one is privacy-gated because it
        # writes stacks to disk; this one writes nothing sensitive anywhere,
        # so it runs in every mode (LOCALM_HANG_RECOVERY=off opts out).
        # Skipped under pytest like its siblings; tests drive HangAlarm
        # directly.
        hang_alarm = None
        if "pytest" not in sys.modules:
            try:
                from localm.debuglog import hang_watchdog_threshold
                from localm.inference import _hang_alarm as _ha

                def _alarm_probe_target():
                    port = getattr(app.state, "instance_port", None)
                    if not port:
                        return None
                    host = _ha._probe_host(getattr(app.state, "bind_host", None))
                    return host, int(port)

                _mode_now = _ha.recovery_mode()
                if _mode_now != "off":
                    _hang_dump_loop = asyncio.get_running_loop()
                    hang_alarm = _ha.HangAlarm(
                        heartbeat_gap=lambda: (
                            None if _hb_monotonic is None
                            else time.monotonic() - _hb_monotonic),
                        inflight=_ha.tracker().observe,
                        probe_target=_alarm_probe_target,
                        surface=lambda text: _hang_surface_hooks["surface"](text),
                        recovered=lambda: _hang_surface_hooks["recovered"](),
                        restart=lambda reason: _hang_restart_action(app),
                        dump=_hang_dump,
                        surface_after=hang_watchdog_threshold(),
                        restart_after=_ha.restart_after_seconds(),
                        starvation_after=_ha.starvation_seconds(),
                        allow_restart=(_mode_now == "restart"),
                    ).start()
                    _hang_alarm_instance = hang_alarm
            except Exception as e:
                from localm.debuglog import logger as _dbg
                _dbg.debug("hang alarm startup failed (continuing): %s", e)

        # Cross-install GPU/VRAM coordination (see localm.gpu_registry): a real,
        # non-isolated, advertise()'d server (instance_id + port/scheme are set by
        # advertise() before uvicorn accepts connections) publishes its live status
        # to sibling instances that ask for it. A bare create_app() test app or an
        # --isolated run never sets instance_id, so it stays invisible. Nothing is
        # written to disk. Best-effort: a failure must never block startup (RULE 5:
        # logged, not silenced).
        global _gpu_coord
        _instance_id = getattr(app.state, "instance_id", None)
        _isolated = getattr(app.state, "instance_isolated", False)
        if _instance_id and not _isolated:
            try:
                _gpu_coord = {
                    "instance_id": _instance_id,
                    "port": getattr(app.state, "instance_port", None),
                    "host": getattr(app.state, "bind_host", None) or "127.0.0.1",
                    "scheme": getattr(app.state, "instance_scheme", None) or "http",
                    "root_dir": getattr(app.state, "root_dir", None),
                }
                from localm import gpu_registry
                gpu_registry.set_local_status_provider(_gpu_status, identity=_gpu_coord)
            except Exception as e:
                from localm.debuglog import logger as _dbg
                _dbg.debug("gpu coordination startup failed (continuing without "
                          "cross-instance GPU coordination): %s", e)
                _gpu_coord = None

        # Skipped under pytest like its siblings above. See
        # test_a_lifespan_under_pytest_never_schedules_the_update_restart.
        if "pytest" not in sys.modules:
            _restart_for_pending_update_steps(app)

        # Vision-projector backfill (model_manager.sync_models_dir's
        # backfill_mmproj part): one-shot, off the loop, started here rather
        # than during the synchronous CLI startup sequence so a per-candidate
        # HF lookup never delays accepting connections. Best-effort, logged
        # only; skipped under pytest like its siblings above.
        mmproj_task = None
        if "pytest" not in sys.modules:
            try:
                mmproj_task = asyncio.create_task(_mmproj_backfill_once(app))
            except Exception as e:
                from localm.debuglog import logger as _dbg
                _dbg.debug("mmproj backfill task startup failed (continuing): %s", e)

        model_list_task = asyncio.create_task(_read_model_list_until_read())

        # A server that came up writes the spare copy a later failed start is repaired
        # from (localm.start_repair). Skipped under pytest.
        spare_timer = None
        if "pytest" not in sys.modules:
            from localm import start_repair
            start_repair.listening()
            spare_timer = threading.Timer(_SPARE_AFTER_S, start_repair.write_spare)
            spare_timer.daemon = True
            spare_timer.start()

        try:
            yield
        finally:
            if spare_timer is not None:
                spare_timer.cancel()
            model_list_task.cancel()
            try:
                await model_list_task
            except asyncio.CancelledError:
                pass
            if told_task is not None:
                told_task.cancel()
            idle_task.cancel()
            try:
                await idle_task
            except asyncio.CancelledError:
                pass
            if hb_task is not None:
                hb_task.cancel()
                try:
                    await hb_task
                except asyncio.CancelledError:
                    pass
            if hang_stop is not None:
                # Signal the watchdog thread to stop; it closes its own trace file
                # (if it ever opened one) in its finally.
                hang_stop.set()
                if hang_thread is not None:
                    hang_thread.join(timeout=2)
            if sat_stop is not None:
                sat_stop.set()
                if sat_thread is not None:
                    sat_thread.join(timeout=2)
            if _hang_loop_thread == threading.get_ident():
                _hang_loop_thread = None
            if stall_watch is not None:
                from localm.inference import _stall_watch as _sw
                _sw.set_active(None)
                from localm import bugreport as _bugreport
                _bugreport._diagnostic_sources.pop("system_state", None)
                _bugreport._diagnostic_sources.pop("server_activity", None)
                stall_watch.stop(timeout=2)
            if hang_alarm is not None:
                hang_alarm.stop()
                # Retire this lifespan's alarm as the process's restart authority.
                # See test_lifespan_shutdown_clears_the_hang_alarm_instance.
                if _hang_alarm_instance is hang_alarm:
                    _hang_alarm_instance = None
                    _hang_dump_loop = None
            if mmproj_task is not None:
                mmproj_task.cancel()
                try:
                    await mmproj_task
                except asyncio.CancelledError:
                    pass
            if _gpu_coord is not None:
                try:
                    from localm import gpu_registry
                    gpu_registry.set_local_status_provider(None)
                except Exception as e:
                    from localm.debuglog import logger as _dbg
                    _dbg.debug("gpu coordination cleanup on shutdown failed: %s", e)
                _gpu_coord = None
            # The loop is stopping - stop advertising it so a late off-loop caller
            # falls back to the safe "no loop" path instead of a dead loop reference
            # (_server_loop is already declared global at the top of lifespan).
            _server_loop = None
            if _session_recorder is not None:
                _session_recorder.close()

    return lifespan


#: Paths answered while a restart waits for the system to start the new process, besides
#: everything that is no API (the page and its files).
_OPEN_WHILE_WAITING = frozenset({"/whoami", "/health", "/v1/server/shutdown"})


def _add_restart_waiting(app) -> None:
    """While :data:`restart_waiting` is set, answer API requests 503 with the reason:
    what the server served with is already torn down."""
    @app.middleware("http")
    async def _restart_waits(request, call_next):
        path = request.url.path
        reason = restart_waiting
        if reason is None or path in _OPEN_WHILE_WAITING or not path.startswith(("/v1/", "/api/")):
            return await call_next(request)
        from fastapi.responses import JSONResponse
        return JSONResponse(
            {"detail": f"LocaLM is restarting. The start has not worked yet: {reason}.",
             "restart_waiting": reason}, status_code=503)


def create_app(engine: Optional[Engine], *, api_landing: bool = False) -> FastAPI:
    """Assemble the app. The body is the boot order; each step is one
    app-assembly component (localm/inference/app_assembly/, ADR-0023).

    Middleware is added innermost first: every add wraps what was added before
    it, so a request passes the steps of phase 4 bottom-up.
    tests/test_create_app_characterization.py and tests/test_app_assembly.py
    pin the resulting stack."""
    from localm.inference.app_assembly import (
        api_pages, context, diagnostics, errors, mounting, security, transport)
    from localm.inference.app_assembly import metrics as metrics_assembly

    # 1. Process state: the engine registry and the server's session audit.
    _init_engine_state(engine)
    ctx = _init_session_audit()

    # 2. The app, with the lifespan that runs the background services.
    app = FastAPI(
        title="localm inference server",
        version=_LOCALM_VERSION,
        lifespan=_make_lifespan(),
        docs_url=None,
        redoc_url=None,
        **diagnostics.fastapi_telemetry_off(),
    )

    # 3. Exception handlers, then the app.state the middleware and routes read.
    errors.register_exception_handlers(app)
    context.init_app_state(app)
    metrics_assembly.configure_metrics()

    # 4. Kernel routes and middleware, innermost middleware first.
    api_pages.add_api_docs(app)
    if api_landing:
        mounting.add_api_landing(app)
    transport.add_coder_requests(app)       # innermost
    transport.add_request_privacy(app)
    transport.add_typed_text(app)
    transport.add_client_left_answer(app)
    transport.add_credential_recheck(app)
    diagnostics.add_debug_stacks(app)
    cors_cfg = security.add_cors(app)
    security.add_origin_guard(app, cors_cfg)
    security.add_keyless_network_gate(app)
    security.add_security_headers(app)
    security.add_docs_loopback_gate(app)
    _add_restart_waiting(app)
    security.add_host_header_guard(app)
    errors.add_config_read_slow_answer(app)
    transport.add_transport_middleware(app)
    metrics_assembly.add_metrics(app)        # only when enabled
    diagnostics.add_request_logging(app)     # outermost; debug mode only

    # 5. Route groups (localm/inference/routes/*.py).
    mounting.mount_route_groups(app, ctx)

    # 6. Plugins, last: a failure here still leaves the kernel serving.
    mounting.attach_plugins(app, engine)

    return app


def _engine_parallel_slots(engine) -> int:
    """How many generations *engine* runs at once; 1 unless it reports a
    positive int."""
    slots = getattr(engine, "parallel_slots", 1)
    return slots if isinstance(slots, int) and not isinstance(slots, bool) and slots > 0 else 1


def _admit_generation(gate, engine) -> None:
    """Size *gate* to the generations *engine* runs at once, before a generation
    acquires it."""
    set_capacity(gate, _engine_parallel_slots(engine))


def _call_outcome(engine) -> dict:
    """The finished reply's finish reason, whether it only repeated itself or was made
    without its grammar, and its drafting figures, read on the thread that drove the reply
    (a GGUF backend keeps them per thread)."""
    return {"finish_reason": _engine_finish_reason(engine),
            "repeating": getattr(engine, "last_repeating", False) is True,
            "grammar_dropped": getattr(engine, "last_grammar_dropped", False) is True,
            "mtp": _mtp_usage(engine),
            "speculation": _speculation_usage(engine)}


def _snapshot_outcome(box: dict, engine) -> None:
    """Fill *box* with :func:`_call_outcome` of *engine*, on the calling thread.
    A failed read is logged and leaves *box* as it was."""
    try:
        box.update(_call_outcome(engine))
    except Exception:
        from localm.debuglog import logger as _dbg
        _dbg.exception("reading the reply's outcome failed")


def _outcome(box: dict, key: str, engine):
    """*key* of a reply's snapshotted outcome *box*, or read from *engine* now
    when the snapshot does not have it."""
    if key in box:
        return box[key]
    return _call_outcome(engine)[key]


def _engine_finish_reason(engine) -> str:
    """Why the last generation ended - "stop" unless the backend reported a
    real string (mocks and minimal engines without the attribute count as stop)."""
    fr = getattr(engine, "last_finish_reason", "stop")
    return fr if isinstance(fr, str) else "stop"


def _mtp_usage(engine) -> Optional[MtpUsage]:
    """The last reply's MTP figures, or None when the engine reports none
    (MTP off, a non-GGUF backend, or a minimal engine without the method)."""
    fn = getattr(engine, "mtp_usage", None)
    data = fn() if callable(fn) else None
    if not isinstance(data, dict):
        return None
    try:
        return MtpUsage(**data)
    except (TypeError, ValueError) as exc:
        from localm.debuglog import logger as _dbg
        _dbg.debug("usage.mtp left out: the engine's MTP figures did not validate (%s)",
                   type(exc).__name__)
        return None


def _speculation_usage(engine) -> Optional[SpeculationUsage]:
    """The last reply's speculative-drafting figures for any draft source, or
    None when the engine reports none (no draft source, a non-GGUF backend, or
    a minimal engine without the method)."""
    fn = getattr(engine, "speculation_usage", None)
    data = fn() if callable(fn) else None
    if not isinstance(data, dict):
        return None
    try:
        return SpeculationUsage(**data)
    except (TypeError, ValueError) as exc:
        from localm.debuglog import logger as _dbg
        _dbg.debug("usage.speculation left out: the engine's figures did not "
                   "validate (%s)", type(exc).__name__)
        return None


def _record_generation_metrics(prompt_tokens, completion_tokens, ttft_ms,
                               tokens_per_sec) -> None:
    """Hand one finished generation's figures to the metrics collector."""
    from localm.inference import metrics
    metrics.observe_generation(prompt_tokens, completion_tokens, ttft_ms,
                               tokens_per_sec)


_abandoned_metric_tasks: set = set()
_ABANDONED_PRODUCER_JOIN_S = 30.0


class _GenerationMeter:
    """One streamed generation's metrics, recorded exactly once.

    The stream fills it in as it runs (:meth:`begin`, ``first_token_at``,
    ``gen_end``) and calls :meth:`record` on its normal path. :meth:`abandon`
    runs when the stream is closed or fails before that: if a generation had
    started, it records what was generated so far from a background task,
    which waits for the producer thread to exit (the backend is then no longer
    streaming, so the tokenizer can give an exact count) and counts off the
    event loop. Nothing is awaited while the stream is being torn down.
    Nothing is recorded for a stream closed before its generation started, or
    while metrics are off."""

    def __init__(self) -> None:
        self.engine = None
        self.prompt_tokens: Optional[int] = None
        self.gen_start: Optional[float] = None
        self.first_token_at: Optional[float] = None
        self.gen_end: Optional[float] = None
        self.parts: Optional[list] = None
        self.producer: Optional[threading.Thread] = None
        self.recorded = False
        # Whether the exchange is in the session log, or belongs in none.
        self.logged = False
        # The error text a failed reply ends with.
        self.error_text = ""
        # The reply so far, when it is not all of ``parts``.
        self.shown: Optional[str] = None

    def begin(self, engine, prompt_tokens, gen_start: float, parts: list,
              producer: threading.Thread) -> None:
        self.engine = engine
        self.prompt_tokens = prompt_tokens
        self.gen_start = gen_start
        self.parts = parts
        self.producer = producer

    def record(self, prompt_tokens, completion_tokens, ttft_ms,
               tokens_per_sec) -> None:
        if self.recorded:
            return
        self.recorded = True
        _record_generation_metrics(prompt_tokens, completion_tokens, ttft_ms,
                                   tokens_per_sec)

    def abandon(self) -> None:
        if self.recorded or self.gen_start is None:
            return
        self.recorded = True
        from localm.inference import metrics
        if not metrics.is_enabled():
            return
        engine, prompt_tokens, producer = self.engine, self.prompt_tokens, self.producer
        text = "".join(self.parts or ())
        first_token_at = self.first_token_at
        ttft_ms = _ttft_ms(self.gen_start, first_token_at)
        gen_end = self.gen_end if self.gen_end is not None else time.perf_counter()

        async def _count_and_record() -> None:
            completion_tokens: Optional[int] = 0
            if producer is not None:
                await asyncio.get_running_loop().run_in_executor(
                    None, producer.join, _ABANDONED_PRODUCER_JOIN_S)
            if text:
                try:
                    completion_tokens = await _count_streamed_tokens(engine, text)
                except Exception as exc:
                    from localm.debuglog import logger as _dbg
                    _dbg.warning("metrics: could not count an abandoned "
                                 "stream's tokens (%s)", type(exc).__name__)
                    completion_tokens = None
            tps = (_tokens_per_sec(completion_tokens,
                                   _decode_elapsed(first_token_at, gen_end))
                   if completion_tokens else None)
            _record_generation_metrics(prompt_tokens, completion_tokens,
                                       ttft_ms, tps)

        try:
            task = asyncio.get_running_loop().create_task(_count_and_record())
        except RuntimeError:
            from localm.debuglog import logger as _dbg
            _dbg.warning("metrics: no running loop; an abandoned stream's "
                         "generation was not recorded")
            return
        _abandoned_metric_tasks.add(task)
        task.add_done_callback(_abandoned_metric_tasks.discard)


async def _metered_stream(stream: AsyncGenerator[str, None], meter: _GenerationMeter,
                          messages: list, audit) -> AsyncIterator[str]:
    """Yield *stream*'s chunks. When it ends, fails or is closed early, close
    it, then let *meter* record a generation that started but was never
    recorded. A reply to *messages* that is closed early before the stream
    recorded it (``meter.logged``) goes to *audit* as far as it came, as
    "stopped", or as "error" with its error text when it had failed."""
    stopped = False
    try:
        async for chunk in stream:
            yield chunk
    except (GeneratorExit, asyncio.CancelledError):
        stopped = True
        raise
    finally:
        try:
            await stream.aclose()
        finally:
            meter.abandon()
            if stopped and not meter.logged:
                said = "".join(meter.parts or ()) if meter.shown is None else meter.shown
                _audit_exchange(audit, None, messages, said + meter.error_text,
                                outcome="error" if meter.error_text else "stopped")


def _ttft_ms(gen_start: float, first_token_at: Optional[float]) -> Optional[float]:
    """Time to first token in milliseconds, or None if nothing was generated."""
    if first_token_at is None:
        return None
    return round((first_token_at - gen_start) * 1000, 1)


def _decode_elapsed(first_token_at: Optional[float], gen_end: float) -> Optional[float]:
    """Wall time spent DECODING: first token -> end of generation. None if nothing
    was generated. EXCLUDES model load + prompt prefill (the span before the first
    token), which is reported on its own as ttft_ms, so a cold start's multi-second
    load is never charged against the generation rate."""
    if first_token_at is None:
        return None
    return gen_end - first_token_at


# A floor on plausible per-token decode time. An implausible decode window is
# rejected rather than reported as a nonsensical rate (see _tokens_per_sec).
# first_token_at is a SINGLE sample: if the GPU scheduler delays token 1 under
# contention then delivers the rest in an uncontended burst, the measured decode
# window collapses toward zero even though every individual timestamp is real.
# 1ms/token (a 1000 tok/s ceiling) is generous: single-stream autoregressive
# decode is memory-bandwidth-bound (reading the quantized weights at least once
# per token), and the GGUF backend relays each token through a subprocess queue,
# so a single request is not expected to sustain a rate past this ceiling. Below
# it, no number is reported at all.
_MIN_SEC_PER_TOKEN = 0.001


def _tokens_per_sec(completion_tokens: int, decode_elapsed: Optional[float]) -> Optional[float]:
    """Decode throughput = generated tokens over the DECODE window only (see
    _decode_elapsed), NOT over total wall time. Folding the model-load/prefill
    time into this rate makes the first call after a load report a rate orders of
    magnitude too low. Matches the `localm bench` convention (cli/models.py):
    "tok/s measures pure generation after the first token". None when
    unmeasurable: a non-positive window, fewer than two tokens (one token has no
    decode interval to time), or a window so short it implies a physically
    implausible rate (see _MIN_SEC_PER_TOKEN), which is a burst-arrival artifact
    under GPU contention rather than a real decode speed."""
    if (decode_elapsed is None or decode_elapsed <= 0 or completion_tokens < 2
            or decode_elapsed < completion_tokens * _MIN_SEC_PER_TOKEN):
        return None
    return round(completion_tokens / decode_elapsed, 2)


def _build_usage(prompt_tokens: Optional[int], completion_tokens: int = 0, *,
                 context_capacity: Optional[int] = None,
                 gen_start: Optional[float] = None,
                 first_token_at: Optional[float] = None,
                 gen_end: Optional[float] = None,
                 engine=None, outcome: Optional[dict] = None) -> UsageInfo:
    """The chat-completion ``usage`` object, shared by the streamed and
    non-streamed paths.

    A *prompt_tokens* of None counts as 0. ``ttft_ms`` and ``tokens_per_sec``
    are set when *gen_start* and *gen_end* are given; the decode rate covers
    the first token to *gen_end* only.
    ``mtp`` and ``speculation`` come from *outcome* (a snapshot of the finished
    reply), falling back to *engine* for a key the snapshot lacks, and stay
    None when no *engine* is given.
    """
    ttft = (_ttft_ms(gen_start, first_token_at)
            if gen_start is not None else None)
    tps = (_tokens_per_sec(completion_tokens,
                           _decode_elapsed(first_token_at, gen_end))
           if gen_end is not None else None)
    prompt_tokens = prompt_tokens or 0
    mtp = speculation = None
    if engine is not None:
        box = outcome if outcome is not None else {}
        mtp = _outcome(box, "mtp", engine)
        speculation = _outcome(box, "speculation", engine)
    return UsageInfo(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=prompt_tokens + completion_tokens,
        ttft_ms=ttft,
        tokens_per_sec=tps,
        context_capacity=context_capacity,
        mtp=mtp,
        speculation=speculation,
    )


def _last_user_text(messages: list) -> str:
    """The words the user wrote in the most recent user message they wrote
    (for the audit trail and the session log memory consolidation learns
    from): ``protocol.user_written_text`` of the last message
    ``protocol.is_user_written`` accepts, so a row marked with an ``origin``
    is skipped and a merged row with ``user_spans`` gives only those ranges.
    "" when there is none."""
    from localm.inference.protocol import is_user_written, user_written_text
    for m in reversed(messages):
        if is_user_written(m):
            return user_written_text(m)
    return ""


def _messages_prompt_text(messages: list) -> str:
    """Flatten chat messages to plain text for prompt token counting (text parts
    of multimodal content included; non-text parts ignored)."""
    return " ".join(
        m.get("content") if isinstance(m.get("content"), str)
        else " ".join(p.get("text", "") for p in (m.get("content") or [])
                      if p.get("type") == "text")
        for m in messages
    )


def _debug_prompt_lines(messages: list) -> list[str]:
    """The text of each message, one string per message (role and content);
    non-text content parts (e.g. an image) are named, not embedded."""
    lines = []
    for m in messages:
        content = m.get("content")
        if isinstance(content, str):
            text = content
        else:
            parts = []
            for p in (content or []):
                if isinstance(p, dict) and p.get("type") == "text":
                    parts.append(p.get("text", ""))
                elif isinstance(p, dict):
                    parts.append(f"<{p.get('type', 'non-text')}>")
            text = " ".join(parts)
        lines.append(f"{m.get('role', '?')}: {text}")
    return lines


def _debug_prompt_dump(messages: list, start: int = 0) -> str:
    """One line per message from index *start*: index, role, and its text;
    non-text content parts (e.g. an image) are named, not embedded."""
    lines = _debug_prompt_lines(messages)
    return "\n".join(f"[{i}] {lines[i]}" for i in range(start, len(lines)))


_PROMPT_DUMP_HISTORY_MAX = 8
_prompt_dump_lock = threading.Lock()
_prompt_dump_history: collections.deque[list[str]] =collections.deque(
    maxlen=_PROMPT_DUMP_HISTORY_MAX)


def _prompt_dump_delta(lines: list[str]) -> tuple[int, str]:
    """(count of leading messages identical to the longest earlier logged
    request, hash of that shared prefix). (0, "") when no earlier request is a
    prefix of *lines*. Records *lines* as the newest logged request in place of
    the one it extends."""
    digests = [hashlib.sha256(line.encode("utf-8", "replace")).hexdigest()
               for line in lines]
    with _prompt_dump_lock:
        best = None
        for prev in _prompt_dump_history:
            n = len(prev)
            if n and n < len(digests) and prev == digests[:n]:
                if best is None or n > len(best):
                    best = prev
        if best is not None:
            _prompt_dump_history.remove(best)
        _prompt_dump_history.append(digests)
    if best is None:
        return 0, ""
    return len(best), best[-1][:12]


def _log_assembled_prompt(messages: list, raw_prompt: Optional[str] = None) -> None:
    """Debug-log the messages about to reach the backend, or with *raw_prompt*
    that raw completion prompt, content-gated on debug_content_enabled(). A
    request that extends an earlier logged request (its leading messages equal
    that request's messages and it has more) logs a
    note naming how many are unchanged (and the hash of the last of them),
    then only the messages after them; any other request logs every message.
    See test_assembled_prompt_debug_capture.py."""
    from localm.debuglog import debug_content_enabled, log_content
    if not debug_content_enabled():
        return
    if raw_prompt is not None:
        log_content("raw completion prompt (%d character(s), no chat template):\n%s",
                   len(raw_prompt), raw_prompt)
        return
    same, digest = _prompt_dump_delta(_debug_prompt_lines(messages))
    if same:
        log_content("assembled chat prompt (%d message(s)):\n"
                   "[0..%d] unchanged since an earlier logged request (message %d hash %s); "
                   "new messages follow\n%s",
                   len(messages), same - 1, same - 1, digest,
                   _debug_prompt_dump(messages, same))
    else:
        log_content("assembled chat prompt (%d message(s)):\n%s",
                   len(messages), _debug_prompt_dump(messages))


def _log_chat_reply(reply: str, finish_reason: str = "stop") -> None:
    """Debug-log the model's chat completion reply, content-gated on
    debug_content_enabled(). See test_assembled_prompt_debug_capture.py."""
    from localm.debuglog import log_content
    log_content("chat completion reply (finish_reason=%s):\n%s",
                finish_reason, reply)


def _turn_outcome(gen_error, finish_reason: str) -> str:
    """The ChatHookContext outcome for a finished generation: "error" when the
    backend raised, "length" when the token budget ran out, else "success"."""
    if gen_error is not None:
        return "error"
    return "length" if finish_reason == "length" else "success"


def _audit_exchange(audit, transcript, messages: list, reply: str,
                    outcome: str = "success") -> None:
    """Record one chat exchange (log/full modes; no-op log in privacy). A
    non-"success" *outcome* is recorded as an audit notice and as a trailing
    ``[finish_reason: ...]`` line in the transcript, so a failed or cut-off
    generation never reads as a short normal reply.

    *audit* may be a :class:`localm.audit.SessionRecorder` or
    :class:`localm.audit.CallerRecorder`: the exchange then goes to the audit
    log and transcript of the session mode in force when it is recorded, and
    *transcript* is ignored."""
    from localm.audit import CallerRecorder, SessionRecorder
    whose: dict[str, Any] = {"page": getattr(audit, "other_page", False) is True,
             **({"coder": True} if getattr(audit, "coder", False) is True else {}),
             **({"by": by} if isinstance(by := getattr(audit, "by", ""), str) and by else {})}
    if isinstance(audit, (SessionRecorder, CallerRecorder)):
        audit, transcript, _mode = audit.current()
    if audit is None:
        return
    try:
        from localm.inference.protocol import is_user_written, user_turns
        from localm.memory.position import mark
        user_text = _last_user_text(messages)
        last = next((m for m in reversed(messages) if is_user_written(m)), {})
        audit.user(user_text, "".join(mark(t.text, t.reply) for t in user_turns(messages)[-1:]),
                   again=bool(last.get("again")), learn=last.get("learn"), **whose)
        audit.llm(reply, **whose)
        if outcome != "success":
            audit.notice("finish_reason", outcome)
        if transcript is not None:
            recorded = reply
            if outcome != "success":
                recorded = f"{reply}\n\n[finish_reason: {outcome}]"
            transcript.exchange(user_text, recorded, *(["Coder"] if "coder" in whose else []))
    except Exception as e:
        # In log/full mode a failed write silently drops the record; surface it
        # so the gap is discoverable instead of invisible.
        from localm.debuglog import logger as _dbg
        _dbg.warning("audit/transcript write failed: %s; this exchange was not recorded", e)
        pass  # auditing must never break serving


def _events_sse(events: list, model_id: str, chunk_id: str, ts: int,
                logprobs: Optional[list] = None) -> list:
    """SSE ``data:`` lines for the ``("reasoning" | "text" | "call", value)``
    events of a :class:`_ReplyRouter`, one chunk per event. A call is sent whole,
    in one ``delta.tool_calls`` entry. *logprobs*, when given, holds one
    ``logprobs.content`` list per ``"text"`` event, in order, carried by that
    event's chunk."""
    from localm.inference.protocol import ChatChunk, ChoiceDelta, StreamChoice
    out = []
    texts = iter(logprobs) if logprobs is not None else None
    for kind, value in events:
        lp = None
        if kind == "call":
            delta = ChoiceDelta(tool_calls=[value.as_openai(with_index=True)])
        else:
            delta = ChoiceDelta(**{
                "reasoning_content" if kind == "reasoning" else "content": value})
            if kind == "text" and texts is not None:
                lp = {"content": next(texts)}
        chunk = ChatChunk(id=chunk_id, created=ts, model=model_id,
                          choices=[StreamChoice(delta=delta, logprobs=lp)])
        out.append(f"data: {chunk.model_dump_json()}\n\n")
    return out


class _LogprobStream:
    """The log probabilities of one reply's visible text, as it is routed.

    :meth:`records` takes the backend's token records, :meth:`route` a piece
    received from the engine (returning the router's events and one
    ``logprobs.content`` list per text event) and :meth:`flush` the end of the
    reply. A reply whose text cannot be aligned with its tokens is logged once
    at WARNING and reports no further log probabilities; ``failed`` turns
    True."""

    def __init__(self, router: _ReplyRouter, top_n: int) -> None:
        from localm.inference.logprobs import LogprobAligner
        self._router = router
        self._top_n = top_n
        self._aligner = LogprobAligner()
        self._events_seen = 0
        self.failed = False

    def records(self, records: list) -> None:
        self._aligner.add(records)

    def route(self, piece: str) -> tuple[list, Optional[list]]:
        self._aligner.received(piece)
        events = self._router.feed(piece)
        return events, self._content(events)

    def flush(self) -> tuple[list, Optional[list]]:
        self._aligner.finish()
        events = self._router.flush()
        return events, self._content(events)

    def _content(self, events: list) -> Optional[list]:
        from localm.inference.logprobs import LogprobAlignmentError, chat_logprobs_content
        n = sum(1 for kind, _ in events if kind == "text")
        spans = self._router.event_spans[self._events_seen:self._events_seen + n]
        self._events_seen += n
        if self.failed:
            return None
        try:
            return [chat_logprobs_content(self._aligner.take(s), self._top_n)
                    for s in spans]
        except LogprobAlignmentError as e:
            self.failed = True
            from localm.debuglog import logger as _dbg
            _dbg.warning("logprobs: the reply text could not be matched to its "
                         "tokens (%s); the rest of the reply carries none", e)
            return None


def _pin(engine) -> None:
    """Mark *engine* as in-use for the current request, the instant the request
    takes ownership of it - call this SYNCHRONOUSLY right after get_engine, with
    no await in between, so the event loop cannot interleave an eviction before
    the pin lands. A pinned engine (active_requests > 0) is skipped by VRAM
    eviction, closing the window where a concurrent model load would unload an
    engine out from under an in-flight request. The count itself lives in
    residency.pin_engine, the one guarded mutation site for active_requests."""
    residency.pin_engine(engine)
    _answering_here.set(True)


def _unpin(engine) -> None:
    """Release the request pin taken by _pin. Balanced exactly once per request."""
    residency.unpin_engine(engine)


@contextmanager
def driving_engine(engine):
    """Pin *engine* busy and touch its activity clock for the DURATION of a
    plugin-driven generation call (memory auto-consolidate, a scheduled job, ...).

    Wrap this around the ACTUAL chat_stream/complete call, never around merely
    resolving or inspecting the engine (checking .loaded, reading a name) - a
    bare property read must not count as activity, or a model nobody is really
    using again stays pinned resident forever. Plugins reach the live engine via
    PluginManager.inference_engine, which is resolved fresh at every use site
    across several plugins, so inspection-only reads are common; only the call
    that actually drives the model should register as "in use".

    active_requests is NOT optional here even though a timestamp is also touched:
    _idle_unload_once checks the per-model timestamp FIRST and only consults
    active_requests if that already looks stale, so active_requests>0 is what
    actually prevents eviction mid-task across a multi-round loop where
    individual rounds may pause for a while - a timestamp alone cannot, since
    nothing re-touches it between rounds unless every round does so itself.
    Touching the clock again on exit resets the idle countdown to "now" the
    moment the task genuinely finishes, so the model is not instantly eligible
    for eviction the second a long task ends.

    The pin is taken with ``residency.try_pin_engine``: an engine flagged
    ``unloading`` (being freed, or evicted out of ``_engines``) is refused with
    HTTPException 503 asking the caller to retry, and nothing is pinned or
    touched. An engine evicted out of ``_engines`` keeps that flag, so it is
    never loaded again here behind the server's back.
    See test_driving_engine_refuses_an_evicted_engine."""
    name = getattr(engine, "display_name", None)
    if not residency.try_pin_engine(engine):
        raise HTTPException(
            503, f"The model '{name}' is being unloaded and cannot run this "
            "task now; retry once it has finished unloading.")
    _touch_activity(name)
    held = _answering_here.set(True)
    try:
        yield engine
    finally:
        _answering_here.reset(held)
        _unpin(engine)
        _touch_activity(name)


async def _pin_engine(engine: Engine, gen: AsyncIterator[str]) -> AsyncIterator[str]:
    """Release the request pin when a streaming response finishes. The pin itself
    is TAKEN by the handler (via _pin) synchronously right after get_engine, so
    the engine stays pinned across the pre-stream setup window too - this wrapper
    only unpins at stream end."""
    try:
        async for chunk in gen:
            yield chunk
    finally:
        # The response acloses THIS wrapper when streaming stops (that is how the
        # pin below gets released). Explicitly aclose the inner stream too so its
        # own cancel/finally runs NOW - releasing the per-model _inference_lock the
        # producer thread holds - instead of one async-generator GC tick later.
        # No-op on a clean finish (the inner generator is already exhausted).
        try:
            try:
                await gen.aclose()
            except Exception:
                from localm.debuglog import logger as _dbg
                _dbg.exception("closing stream generator on unpin failed")
        finally:
            _unpin(engine)


# How long a streaming chat request may spend preparing (loading the model,
# running inlet hooks, checking the request) before its stream is opened early
# to report what it is doing.
PREP_STATUS_GRACE_S = 0.4

# Interval between SSE keepalive comments while a request is still preparing.
PREP_KEEPALIVE_S = 15.0


class PrepProgress:
    """The status of one chat request's preparation phase.

    ``text`` is the latest status. ``take`` hands out what still has to be
    sent: a plain status replaces an unsent plain status (the latest wins),
    while a warn-coded status (``protocol.WARN_STATUS_CODES``) is queued and
    taken once, in order, however soon the next status follows.

    ``set``, ``take`` and ``wait_changed`` must be called on the event loop
    thread. ``gone`` is set once the client left before the reply began."""

    def __init__(self) -> None:
        self.gone = threading.Event()
        self.text: Optional[str] = None
        self._queue: list[str] = []
        self._changed = asyncio.Event()

    def set(self, text: str) -> None:
        if text == self.text:
            return
        self.text = text
        if (self._queue and not is_warn_status(self._queue[-1])
                and not is_warn_status(text)):
            self._queue[-1] = text
        else:
            self._queue.append(text)
        self._changed.set()

    def pending(self) -> bool:
        """True while a status has been set and not yet taken."""
        return bool(self._queue)

    def take(self) -> Optional[str]:
        """The oldest status not yet taken, or None."""
        return self._queue.pop(0) if self._queue else None

    async def wait_changed(self, task: asyncio.Future, timeout: float) -> None:
        """Return when the text changes, *task* finishes, or *timeout* passes."""
        self._changed.clear()
        waiter = asyncio.ensure_future(self._changed.wait())
        try:
            await asyncio.wait({task, waiter}, timeout=timeout,
                               return_when=asyncio.FIRST_COMPLETED)
        finally:
            waiter.cancel()


def release_prepared_on_done(task: asyncio.Future, engine_of,
                             on_stop: Callable[[Any], None] = lambda prepared: None) -> None:
    """Unpin the engine a preparation *task* pinned, once it finishes, for a
    caller that will never stream it, after ``on_stop(result)``.
    ``engine_of(result)`` returns that engine, or None when the result holds no
    pin. A failed or cancelled task holds no pin and calls nothing."""
    def _release(t: asyncio.Future) -> None:
        if t.cancelled():
            return
        exc = t.exception()
        if exc is not None:
            if not isinstance(exc, HTTPException):
                from localm.debuglog import logger as _dbg
                _dbg.error("chat request preparation failed after its client left",
                           exc_info=exc)
            return
        try:
            on_stop(t.result())
        finally:
            engine = engine_of(t.result())
            if engine is not None:
                _unpin(engine)
    if task.done():
        _release(task)
    else:
        task.add_done_callback(_release)


class _StatusRun:
    """The status text a stream last sent, so the same status is never sent
    twice in a row: a phase reported by the preparation and again by the reply,
    or by the reply and again by the backend."""

    def __init__(self, shown: Optional[str] = None) -> None:
        self.last = shown

    def fresh(self, text: str) -> bool:
        """True (and *text* becomes the last status) unless *text* is the
        status sent last."""
        if text == self.last:
            return False
        self.last = text
        return True


def _status_of_line(line: str) -> Optional[str]:
    """The ``delta.status`` of one SSE status-chunk line, else ``None``."""
    if not line.startswith("data: {") or '"status"' not in line:
        return None
    try:
        choices = json.loads(line[len("data: "):]).get("choices") or []
        delta = ((choices[0] or {}).get("delta") or {}) if choices else {}
    except (ValueError, AttributeError, TypeError, RecursionError):
        return None
    status = delta.get("status")
    return status if isinstance(status, str) and status else None


async def stream_after_prep(
    task: asyncio.Future,
    progress: PrepProgress,
    model_id: str,
    start_stream: Callable[[object, str], AsyncIterator[str]],
    *,
    engine_of: Callable[[object], Optional[Engine]],
    headers_of: Callable[[object], dict],
    show_path: Callable[[object], str] = str,
    on_stop: Callable[[Any], None] = lambda prepared: None,
) -> AsyncIterator[str]:
    """SSE body for a chat request whose preparation outlasted
    ``PREP_STATUS_GRACE_S``: a role chunk, a status chunk for every change of
    *progress*, then the reply. A status the reply would repeat right after the
    last one sent here is left out.

    *task* resolves to the prepared request, which holds an engine pin.
    ``start_stream(prepared, chunk_id)`` returns the reply's SSE lines and
    takes over that pin. ``headers_of(prepared)`` is sent as a chunk carrying
    ``localm_headers`` (the response headers the early stream could not set)
    when non-empty. A preparation that raises ends the stream with its message
    as an error reply (``finish_reason: "error"``) whose terminal chunk carries
    ``localm_error: {"status": <HTTP status>, "detail": <message>}``; an
    exception's message is rendered by ``inference_error_text`` with
    *show_path* (``path_formatter`` for the caller). A client
    that disconnects before the reply starts leaves the preparation running and
    sets ``progress.gone``; when it finishes, ``on_stop(prepared)`` is called
    and the pin is released."""
    chunk_id = make_chunk_id()
    ts = int(time.time())
    handed = False
    try:
        role = ChatChunk(id=chunk_id, created=ts, model=model_id,
                         choices=[StreamChoice(delta=ChoiceDelta(role="assistant"))])
        yield f"data: {role.model_dump_json()}\n\n"
        shown: Optional[str] = None
        while True:
            if progress.pending():
                taken = progress.take()
                if taken is not None and taken != shown:
                    shown = taken
                    status = ChatChunk.status_chunk(shown, model_id, chunk_id, ts)
                    yield f"data: {status.model_dump_json()}\n\n"
                continue
            if task.done():
                break
            await progress.wait_changed(task, PREP_KEEPALIVE_S)
            if not task.done() and not progress.pending():
                yield ": keepalive\n\n"
        try:
            prepared = task.result()
        except HTTPException as e:
            detail = e.detail if isinstance(e.detail, str) else json.dumps(e.detail)
            for line in _prep_error_lines(
                    detail, e.status_code, model_id, chunk_id, ts,
                    refusal=(e.headers or {}).get(MEDIA_REFUSAL_HEADER),
                    routing=(e.headers or {}).get("X-Localm-Model-Routing")):
                yield line
            return
        except Exception as e:
            from localm.debuglog import logger as _dbg
            _dbg.exception("chat request preparation failed")
            for line in _prep_error_lines(
                    inference_error_text(e, show_path).strip(), 500, model_id,
                    chunk_id, ts):
                yield line
            return
        meta = headers_of(prepared)
        if meta:
            yield "data: " + json.dumps({
                "id": chunk_id, "object": "chat.completion.chunk", "created": ts,
                "model": model_id,
                "choices": [{"index": 0, "delta": {}, "finish_reason": None}],
                "localm_headers": meta,
            }) + "\n\n"
        handed = True
        inner = start_stream(prepared, chunk_id)
        statuses = _StatusRun(shown)
        try:
            async for line in inner:
                status = _status_of_line(line)
                if status is not None and not statuses.fresh(status):
                    continue
                yield line
        finally:
            await inner.aclose()
    finally:
        if not handed:
            progress.gone.set()
            release_prepared_on_done(task, engine_of, on_stop)


def _prep_error_lines(detail: str, status: int, model_id: str, chunk_id: str,
                      ts: int, refusal: Optional[str] = None,
                      routing: Optional[str] = None) -> list:
    """The error reply and terminal lines that end an early-opened stream. Both
    the error text chunk and the terminal chunk carry ``localm_error``, so a
    client that knows it can raise before showing the text as a reply.
    *routing* is the request's ``X-Localm-Model-Routing`` header value; when it
    parses as a JSON object it is carried as ``localm_error["routing"]``."""
    localm_error = {"status": status, "detail": detail}
    if refusal:
        localm_error["refusal"] = refusal
    if routing:
        try:
            parsed = json.loads(routing)
        except (ValueError, RecursionError):
            parsed = None
        if isinstance(parsed, dict):
            localm_error["routing"] = parsed
    err = ChatChunk.token(detail, model_id, chunk_id, ts).model_dump()
    err["localm_error"] = localm_error
    done = ChatChunk.done(model_id, chunk_id, ts, finish_reason="error").model_dump()
    done["localm_error"] = localm_error
    return ["data: " + json.dumps(err) + "\n\n",
            "data: " + json.dumps(done) + "\n\n",
            "data: [DONE]\n\n"]


def _stream_sse(engine, messages: list, *args, audit=None, **kwargs) -> AsyncIterator[str]:
    """:func:`_stream_sse_body`, with its generation metrics and the exchange
    recorded even when the client leaves mid-stream."""
    meter = _GenerationMeter()
    return _metered_stream(
        _stream_sse_body(engine, messages, *args, audit=audit, meter=meter, **kwargs),
        meter, messages, audit)


def _shown_text(router: _ReplyRouter) -> str:
    """The reply *router* has let through, its reasoning in a ``<think>`` block."""
    reasoning = "".join(router.reasoning)
    return (f"<think>{reasoning}</think>" if reasoning else "") + "".join(router.content)


async def _stream_sse_body(
    engine: Engine,
    messages: list,
    model_id: str,
    sem: InferenceGate | asyncio.Semaphore,
    audit=None,
    transcript=None,
    pipeline=None,
    ctx=None,
    prompt_tokens: Optional[int] = None,
    compact: bool = False,
    chunk_id: Optional[str] = None,
    role_sent: bool = False,
    meter: Optional[_GenerationMeter] = None,
    include_usage: bool = False,
    show_path: Callable[[object], str] = str,
    grammar_dropped: bool = False,
    retried: bool = False,
    **gen_kwargs,
) -> AsyncGenerator[str, None]:
    """Stream the reply to *messages* as SSE ``data:`` lines. An error text is
    rendered with *show_path* (``path_formatter`` for the caller).

    A ``ContextCapacityExceededError`` before any of the reply was made is
    answered, unless *retried*, by streaming the reply once more after the
    capacity was read again (:func:`capacity_after_refusal`), with the prompt
    counted again and compacted when it needs to be; a second refusal ends the
    stream with it.

    The finish chunk of a reply made without its grammar carries
    ``localm_grammar: "dropped"`` (``protocol.grammar_field``): with
    *grammar_dropped* (the route left out the grammar the request's tools
    compiled to) or when the engine reports it (``last_grammar_dropped``).

    *chunk_id* reuses the id of a stream the caller already opened, and
    *role_sent* skips the role chunk that caller already sent. With
    *include_usage* the usage moves from the finish chunk to a last chunk with
    empty ``choices``, as OpenAI's ``stream_options.include_usage`` asks.

    With *compact* (or, when *prompt_tokens* is not given, when the prompt
    nearly fills the context), the conversation is compacted after the role
    chunk, behind a ``COMPACTING_STATUS`` status chunk. A compacted prompt
    that still does not fit, or whose recount is refused, ends the stream with
    the refusal as an error reply and no generation."""
    from localm.inference.compact import compactable

    meter = meter or _GenerationMeter()
    chunk_id = chunk_id or make_chunk_id()
    ts = int(time.time())
    retry_kwargs = dict(gen_kwargs)
    # Reasoning goes to delta.reasoning_content, tool calls to delta.tool_calls,
    # and the stop sequences apply to the visible text only.
    tool_names = gen_kwargs.pop("tool_names", None)
    stop = gen_kwargs.pop("stop", None)
    router = _ReplyRouter(stop, tool_names, gen_kwargs)
    gen_kwargs.pop("max_tool_calls", None)
    n_logprobs = gen_kwargs.get("logprobs")
    lp_stream = _LogprobStream(router, n_logprobs) if n_logprobs is not None else None

    if prompt_tokens is None:
        prompt_tokens = await asyncio.get_running_loop().run_in_executor(None, engine.count_messages_tokens, messages)
        compact = compact or (
            _needs_compaction(engine.context_capacity(), prompt_tokens, messages,
                              encoder_decoder=_engine_is_encoder_decoder(engine),
                              reply_reserve=_engine_reply_reserve(engine))
            and compactable(messages))

    if not role_sent:
        role_chunk = ChatChunk(
            id=chunk_id,
            created=ts,
            model=model_id,
            choices=[StreamChoice(delta=ChoiceDelta(role="assistant"))],
        )
        yield f"data: {role_chunk.model_dump_json()}\n\n"

    statuses = _StatusRun()
    if compact:
        statuses.fresh(COMPACTING_STATUS)
        compacting = ChatChunk.status_chunk(COMPACTING_STATUS, model_id, chunk_id, ts)
        yield f"data: {compacting.model_dump_json()}\n\n"
        new_messages, changed, _gone = await _compact_for_capacity(engine, messages)
        refusal = ""
        refusal_status = 413
        if changed:
            messages = list(new_messages)
            try:
                prompt_tokens = await asyncio.get_running_loop().run_in_executor(
                    None, engine.count_messages_tokens, messages)
            except PretokenizerUnsafeInputError as e:
                refusal, refusal_status = str(e), 400
                prompt_tokens = None
            except Exception as e:
                from localm.debuglog import logger as _dbg
                _dbg.exception("token recount after compaction failed")
                refusal, refusal_status = inference_error_text(e, show_path).strip(), 500
                prompt_tokens = None
        capacity = engine.context_capacity()
        if (not refusal and isinstance(capacity, int) and capacity > 0
                and isinstance(prompt_tokens, int) and prompt_tokens > capacity):
            refusal = context_overflow_detail(
                prompt_tokens, capacity,
                encoder_decoder=_engine_is_encoder_decoder(engine),
                reply_reserve=_engine_reply_reserve(engine),
                limit=context_limit_reason(engine, capacity))
        if refusal:
            meter.logged = True
            if ctx is not None:
                ctx.outcome = "error"
            err_chunk = ChatChunk.token(refusal, model_id, chunk_id, ts).model_dump(mode="json")
            err_chunk["localm_error"] = {"status": refusal_status, "detail": refusal}
            yield f"data: {json.dumps(err_chunk, ensure_ascii=False, separators=(',', ':'))}\n\n"
            for data in _final_chunks(model_id, chunk_id, ts, "error",
                                      _build_usage(prompt_tokens,
                                                   context_capacity=capacity),
                                      include_usage):
                yield data
            return

    _admit_generation(sem, engine)
    if sem.locked() and statuses.fresh(WAITING_FOR_MODEL_STATUS):
        waiting_chunk = ChatChunk.status_chunk(
            WAITING_FOR_MODEL_STATUS, model_id, chunk_id, ts)
        yield f"data: {waiting_chunk.model_dump_json()}\n\n"

    # Run blocking generator in executor so we don't block the event loop
    loop = asyncio.get_running_loop()
    token_queue: asyncio.Queue = asyncio.Queue()
    _DONE = object()

    class _StatusSignal:
        def __init__(self, text: str) -> None:
            self.text = text

    class _Records:
        def __init__(self, records: list) -> None:
            self.records = records

    # A mid-stream client disconnect or a refused credential throws GeneratorExit
    # or CancelledError into this async generator. Without a cancel path the producer thread below would keep
    # driving engine.chat_stream() all the way to end-of-generation, holding
    # llama.py's per-model _inference_lock the whole time and blocking the next
    # request to THIS model. cancel_event lets the disconnect unwind stop it.
    # Also registered with residency's cancel broadcast so an unload/switch can
    # trigger the same stop proactively, instead of only reading active_requests
    # once and refusing.
    cancel_event = residency.GenerationCancel()
    residency.register_cancel(engine.display_name, cancel_event)
    call_outcome: dict = {}

    def _generate():
        # engine.chat_stream is called INSIDE the try: Engine.chat_stream is not a
        # generator - it eagerly runs the auto-reload (backend.load()) and
        # load_config() before returning the token generator, so it can RAISE here
        # (a reload OOM, a since-removed GGUF). If that raise escaped the try, the
        # thread would die before the finally enqueued the sentinel and the consumer
        # would block forever at `await token_queue.get()` holding the per-model
        # semaphore - a permanent per-model deadlock. Inside the try, the except
        # surfaces it and the finally still enqueues _DONE.
        _log_assembled_prompt(messages)
        gen = None
        def _on_status(s: str) -> None:
            loop.call_soon_threadsafe(token_queue.put_nowait, _StatusSignal(s))

        def _on_logprobs(records: list) -> None:
            loop.call_soon_threadsafe(token_queue.put_nowait, _Records(records))

        from localm.inference.backends.base import stream_stop_check
        cut = produced = False
        try:
            gen_opts = dict(gen_kwargs)
            gen_opts.pop("on_status", None)
            if lp_stream is not None:
                gen_opts["on_logprobs"] = _on_logprobs
            with stream_stop_check(cancel_event.is_set):
                gen = engine.chat_stream(messages, on_status=_on_status, **gen_opts)
                for token in gen:
                    if cancel_event.is_set():
                        cut = True
                        break
                    produced = True
                    loop.call_soon_threadsafe(token_queue.put_nowait, token)
            # A cancel from an unload or switch ends the reply as an error.
            # See test_server_cancel_mid_stream_ends_as_error_not_stop.
            if cancel_event.by_server and (cut or not produced):
                loop.call_soon_threadsafe(
                    token_queue.put_nowait, RuntimeError(residency.SERVER_CANCEL_TEXT))
        except Exception as e:
            # Log (full traceback to the debug log) and surface to the client - a
            # silent thread death looks like an empty reply. NOT
            # traceback.print_exc(): _dbg.exception already records the trace, an
            # expected condition (e.g. outgrew n_ctx_max) should reach the user as
            # a clean message, and printing it can raise WinError 6 on Windows.
            from localm.debuglog import logger as _dbg
            _dbg.exception("generation thread failed")
            loop.call_soon_threadsafe(
                token_queue.put_nowait,
                e if backend_error_status(e) is not None else RuntimeError(str(e)))
        finally:
            # Close the generator chain from THIS thread (it is suspended at its
            # yield right now, so close() is safe here - closing it from the
            # event-loop thread would race the in-flight next() and raise
            # "generator already executing"). close() propagates GeneratorExit down
            # through the backend wrappers into llama.py _generate, whose
            # `with self._inference_lock` then exits and frees the lock
            # deterministically - the whole point of the cancel path. gen is None
            # if chat_stream raised eagerly (nothing to close then).
            try:
                if gen is not None:
                    gen.close()
            except Exception:
                from localm.debuglog import logger as _dbg
                _dbg.exception("closing generation stream failed")
            _snapshot_outcome(call_outcome, engine)
            # Wake the consumer. If the loop is already gone (server shutdown, or a
            # disconnect whose request-loop has since closed) the consumer is gone
            # too, so dropping the sentinel is correct - don't let it surface as an
            # unhandled daemon-thread exception.
            try:
                loop.call_soon_threadsafe(token_queue.put_nowait, _DONE)
            except RuntimeError:
                pass

    # Up to the model's parallel slots generate at once.
    _admit_generation(sem, engine)
    async with sem:
        # The backend reports image encoding itself, only when an image is encoded.
        if statuses.fresh(PROCESSING_PROMPT_STATUS):
            status_chunk = ChatChunk.status_chunk(PROCESSING_PROMPT_STATUS, model_id, chunk_id, ts)
            yield f"data: {status_chunk.model_dump_json()}\n\n"

        gen_start = time.perf_counter()
        first_token_at: float | None = None
        t = threading.Thread(target=carry_request_privacy(carry_stall_limits(_generate)),
                             daemon=True)
        t.start()

        completion_parts: list[str] = []
        meter.begin(engine, prompt_tokens, gen_start, completion_parts, t)
        gen_error: Exception | None = None
        drained = False
        try:
            try:
                while True:
                    token = await token_queue.get()
                    if token is _DONE:
                        break
                    if isinstance(token, _StatusSignal):
                        if statuses.fresh(str(token.text)):
                            chunk = ChatChunk.status_chunk(token.text, model_id, chunk_id, ts)
                            yield f"data: {chunk.model_dump_json()}\n\n"
                        continue
                    if isinstance(token, _Records):
                        if lp_stream is not None:
                            lp_stream.records(token.records)
                        continue
                    if isinstance(token, Exception):
                        gen_error = token
                        continue
                    if first_token_at is None:
                        first_token_at = meter.first_token_at = time.perf_counter()
                    # Stream hook transforms the piece before it is recorded and sent,
                    # so usage reflects exactly what the client receives.
                    if pipeline is not None and ctx is not None and pipeline.has("stream"):
                        token = pipeline.run_stream(token, ctx)
                    completion_parts.append(token)
                    if lp_stream is not None:
                        events, lp = lp_stream.route(token)
                    else:
                        events, lp = router.feed(token), None
                    if router.stopped:
                        meter.shown = _shown_text(router)
                    for data in _events_sse(events, model_id, chunk_id, ts, lp):
                        yield data
                    if router.stopped:
                        break
                drained = True
            finally:
                # Signal the producer to stop. On a clean finish this is a no-op: the
                # thread already exited after _DONE, so t.join() below returns at once.
                # On a disconnect (GeneratorExit raised at the yield above) it makes the
                # thread break its loop, close the generator chain, and release
                # _inference_lock instead of running to end-of-generation. GeneratorExit
                # then keeps propagating, so t.join() below is skipped - the daemon
                # thread self-terminates within ~one token of the cancel.
                cancel_event.set()
                if not drained and ctx is not None:
                    ctx.outcome = "abort"

            t.join()
        finally:
            # t has fully exited by now on every path that reaches here (the
            # normal one; a GeneratorExit skips straight past to this finally
            # without joining, which is fine - the thread notices cancel_event
            # within a token or two on its own and this registration merely
            # stops being reachable, same as an unpin with nothing pinned).
            residency.unregister_cancel(engine.display_name, cancel_event)
        gen_end = meter.gen_end = time.perf_counter()
        # Release any tail held back while disambiguating a partial <think> tag,
        # a partial tool call or a partial stop sequence.
        router.cut = (not router.stopped
                      and _outcome(call_outcome, "finish_reason", engine) == "length")
        if lp_stream is not None:
            events, lp = lp_stream.flush()
        else:
            events, lp = router.flush(), None
        for data in _events_sse(events, model_id, chunk_id, ts, lp):
            yield data

    if (isinstance(gen_error, ContextCapacityExceededError) and not completion_parts
            and not retried):
        await asyncio.get_running_loop().run_in_executor(None, capacity_after_refusal, engine)
        async for data in _stream_sse_body(
                engine, messages, model_id, sem, audit=audit, transcript=transcript,
                pipeline=pipeline, ctx=ctx, prompt_tokens=None, chunk_id=chunk_id,
                role_sent=True, meter=meter, include_usage=include_usage,
                show_path=show_path, grammar_dropped=grammar_dropped, retried=True,
                **retry_kwargs):
            yield data
        return

    error_text = ""
    if gen_error is not None:
        error_text = meter.error_text = inference_error_text(gen_error, show_path)
        err_chunk = ChatChunk.token(error_text, model_id, chunk_id, ts)
        err_status = backend_error_status(gen_error)
        if err_status is not None and not completion_parts:
            from localm.pathscrub import scrub_paths
            err_body = err_chunk.model_dump(mode="json")
            err_body["localm_error"] = {"status": err_status,
                                        "detail": show_path(scrub_paths(str(gen_error)))}
            refusal = media_refusal_kind(gen_error)
            if refusal:
                err_body["localm_error"]["refusal"] = refusal
            yield f"data: {json.dumps(err_body, ensure_ascii=False, separators=(',', ':'))}\n\n"
        else:
            yield f"data: {err_chunk.model_dump_json()}\n\n"

    _log_calls_ended(router)
    streamed = "".join(completion_parts)
    if router.stopped:
        streamed = _shown_text(router)
    # finish_reason is fixed before the outlet phase; ctx.outcome, the audit
    # record and the terminal frame all carry the same value. A mid-stream
    # error reports "error", never a clean "stop".
    finish_reason = ("error" if gen_error is not None else router.finish_reason(
        _outcome(call_outcome, "finish_reason", engine)))
    outcome = _turn_outcome(gen_error, finish_reason)
    if ctx is not None:
        ctx.outcome = outcome
    # Outlet runs after every chunk has been sent, so it cannot alter the live
    # stream (a stream hook does that). Here it only shapes the recorded reply
    # (audit / transcript / side-effects); usage stays tied to what was streamed.
    # A failed generation skips the outlet; its recorded reply is the streamed
    # text plus the visible error chunk.
    reply = streamed + error_text
    if (gen_error is None and pipeline is not None and ctx is not None
            and pipeline.has("outlet")):
        reply = await pipeline.run_outlet(streamed, messages, ctx)

    meter.logged = True
    _audit_exchange(audit, transcript, messages, reply, outcome=outcome)
    _log_chat_reply(reply, finish_reason=finish_reason)

    # Count tokens on the streamed text - what the client actually received
    completion_tokens = await _count_streamed_tokens(engine, streamed)

    usage = _build_usage(
        prompt_tokens, completion_tokens,
        context_capacity=engine.context_capacity(),
        gen_start=gen_start, first_token_at=first_token_at, gen_end=gen_end,
        engine=engine, outcome=call_outcome)
    meter.record(usage.prompt_tokens, usage.completion_tokens,
                 usage.ttft_ms, usage.tokens_per_sec)
    dropped = gen_error is None and (
        grammar_dropped or bool(_outcome(call_outcome, "grammar_dropped", engine)))
    for data in _final_chunks(model_id, chunk_id, ts, finish_reason, usage, include_usage,
                              stop_sequence=(router.stop_sequence
                                             if finish_reason == "stop" else None),
                              grammar_dropped=dropped,
                              repeated=_repeated_answer(
                                  finish_reason, router.ran_on or _outcome(call_outcome, "repeating", engine),
                                  "".join(router.content))):
        yield data


def _repeated_answer(finish_reason: str, repeating: bool, answer: str) -> Optional[str]:
    """*answer* when the reply was ended because it only repeated itself, else None."""
    return answer if repeating and finish_reason == "length" else None


def _final_chunks(model_id: str, chunk_id: str, ts: int, finish_reason: str,
                  usage: UsageInfo, include_usage: bool,
                  stop_sequence: Optional[str] = None,
                  grammar_dropped: bool = False,
                  repeated: Optional[str] = None) -> list:
    """The SSE lines that end a chat stream: the finish chunk (carrying the
    *stop_sequence* that ended the reply, when one did, with
    *grammar_dropped* ``protocol.grammar_field`` and for a *repeated* answer
    ``protocol.repeating_field``), then with *include_usage* a
    chunk with empty ``choices`` carrying *usage* (otherwise the finish chunk
    carries it), then ``[DONE]``."""
    done = ChatChunk.done(model_id, chunk_id, ts, finish_reason=finish_reason,
                          usage=None if include_usage else usage).model_dump(mode="json")
    done["choices"][0]["stop_sequence"] = stop_sequence
    done.update(grammar_field(grammar_dropped))
    done.update(repeating_field(repeated))
    lines = [f"data: {json.dumps(done, ensure_ascii=False, separators=(',', ':'))}\n\n"]
    if include_usage:
        tail = ChatChunk(id=chunk_id, created=ts, model=model_id, choices=[], usage=usage)
        lines.append(f"data: {tail.model_dump_json()}\n\n")
    lines.append("data: [DONE]\n\n")
    return lines


def _stream_sse_completion(engine, messages: list, *args, audit=None, **kwargs) -> AsyncIterator[str]:
    """:func:`_stream_sse_completion_body`, with its generation metrics and the
    exchange recorded even when the client leaves mid-stream."""
    meter = _GenerationMeter()
    return _metered_stream(
        _stream_sse_completion_body(engine, messages, *args, audit=audit, meter=meter, **kwargs),
        meter, messages, audit)


async def _stream_sse_completion_body(
    engine: Engine,
    messages: list,
    model_id: str,
    sem: InferenceGate | asyncio.Semaphore,
    audit=None,
    transcript=None,
    pipeline=None,
    ctx=None,
    prompt_tokens: Optional[int] = None,
    meter: Optional[_GenerationMeter] = None,
    include_usage: bool = False,
    echo: Optional[str] = None,
    show_path: Callable[[object], str] = str,
    **gen_kwargs,
) -> AsyncGenerator[str, None]:
    """Stream a text completion as SSE ``data:`` lines. *echo*, when given, is
    sent as the first text. With *include_usage* the usage moves from the finish
    chunk to a last chunk with empty ``choices``. An error text is rendered with
    *show_path* (``path_formatter`` for the caller). The finish chunk of a reply
    the engine made without its grammar carries ``protocol.grammar_field``, that of one
    that only repeated itself ``protocol.repeating_field``."""
    meter = meter or _GenerationMeter()
    chunk_id = make_chunk_id()
    ts = int(time.time())
    stop = gen_kwargs.pop("stop", None)
    stopper = StopFilter(stop) if stop else None
    stopped = False
    emitted: list[str] = []
    from localm.inference.logprobs import (
        LogprobAligner, LogprobAlignmentError, completion_logprobs)
    n_logprobs: Optional[int] = gen_kwargs.get("logprobs")
    lp_aligner = LogprobAligner() if n_logprobs is not None else None
    lp_failed = False
    lp_shown = 0

    def _piece_logprobs(piece: str) -> Optional[dict]:
        nonlocal lp_failed, lp_shown
        start = lp_shown
        lp_shown += len(piece)
        if lp_aligner is None or n_logprobs is None or lp_failed:
            return None
        try:
            return completion_logprobs(
                lp_aligner.take([(start, lp_shown)]), n_logprobs)
        except LogprobAlignmentError as e:
            lp_failed = True
            from localm.debuglog import logger as _dbg
            _dbg.warning("logprobs: the completion could not be matched to its "
                         "tokens (%s); the rest of it carries none", e)
            return None
    # *messages* arrive already inlet-transformed; count tokens on what
    # inference sees (matches the chat path) if not already provided.
    if prompt_tokens is None:
        prompt_tokens = await asyncio.get_running_loop().run_in_executor(
            None, engine.count_tokens, _messages_prompt_text(messages))

    loop = asyncio.get_running_loop()
    token_queue: asyncio.Queue = asyncio.Queue()

    # See _stream_sse: a mid-stream disconnect must stop the producer thread so it
    # releases llama.py's per-model _inference_lock instead of running to
    # end-of-generation and blocking the next request to this model. Also
    # registered with residency's cancel broadcast - see _stream_sse.
    cancel_event = residency.GenerationCancel()
    residency.register_cancel(engine.display_name, cancel_event)

    class _StatusSignal:
        def __init__(self, text: str) -> None:
            self.text = text

    class _Records:
        def __init__(self, records: list) -> None:
            self.records = records

    call_outcome: dict = {}

    def _generate():
        # chat_stream INSIDE the try: it eagerly runs the auto-reload before
        # returning the generator, so an eager raise must not escape the try and
        # orphan the consumer (see the fuller note in _stream_sse).
        _log_assembled_prompt(messages, gen_kwargs.get("raw_prompt"))
        gen = None
        def _on_status(s: str) -> None:
            loop.call_soon_threadsafe(token_queue.put_nowait, _StatusSignal(s))

        def _on_logprobs(records: list) -> None:
            loop.call_soon_threadsafe(token_queue.put_nowait, _Records(records))

        from localm.inference.backends.base import stream_stop_check
        cut = produced = False
        try:
            gen_opts = dict(gen_kwargs)
            gen_opts.pop("on_status", None)
            if lp_aligner is not None:
                gen_opts["on_logprobs"] = _on_logprobs
            with stream_stop_check(cancel_event.is_set):
                gen = engine.chat_stream(messages, on_status=_on_status, **gen_opts)
                for token in gen:
                    if cancel_event.is_set():
                        cut = True
                        break
                    produced = True
                    loop.call_soon_threadsafe(token_queue.put_nowait, token)
            if cancel_event.by_server and (cut or not produced):
                loop.call_soon_threadsafe(
                    token_queue.put_nowait, RuntimeError(residency.SERVER_CANCEL_TEXT))
        except Exception as e:
            # Surface an inference failure to the client instead of letting this
            # daemon thread die (an uncaught death fires a crash report and looks
            # like an empty reply). _dbg.exception logs the full trace (same
            # contract as the chat-completions path).
            from localm.debuglog import logger as _dbg
            _dbg.exception("completion generation thread failed")
            loop.call_soon_threadsafe(token_queue.put_nowait, RuntimeError(str(e)))
        finally:
            # Close the generator chain from this (suspended) thread so a cancel
            # propagates GeneratorExit into llama.py _generate and frees
            # _inference_lock (see the fuller note in _stream_sse). gen is None if
            # chat_stream raised eagerly (nothing to close then).
            try:
                if gen is not None:
                    gen.close()
            except Exception:
                from localm.debuglog import logger as _dbg
                _dbg.exception("closing completion generation stream failed")
            _snapshot_outcome(call_outcome, engine)
            # See _stream_sse: tolerate a gone loop when waking the consumer.
            try:
                loop.call_soon_threadsafe(token_queue.put_nowait, None)
            except RuntimeError:
                pass

    if echo:
        echoed = {
            "id": chunk_id, "object": "text_completion.chunk",
            "created": ts, "model": model_id,
            "choices": [{"text": echo, "index": 0, "finish_reason": None}],
        }
        yield f"data: {json.dumps(echoed)}\n\n"

    _admit_generation(sem, engine)
    async with sem:
        gen_start = time.perf_counter()
        first_token_at: float | None = None
        t = threading.Thread(target=carry_request_privacy(carry_stall_limits(_generate)),
                             daemon=True)
        t.start()

        completion_parts: list[str] = []
        meter.begin(engine, prompt_tokens, gen_start, completion_parts, t)
        gen_error: Exception | None = None
        drained = False
        try:
            try:
                while True:
                    token = await token_queue.get()
                    if token is None:
                        break
                    if isinstance(token, _StatusSignal):
                        chunk = {
                            "id": chunk_id, "object": "text_completion.chunk",
                            "created": ts, "model": model_id,
                            "choices": [{
                                "text": "", "index": 0, "finish_reason": None,
                                "status": token.text,
                                "status_code": status_code_of(token.text),
                            }],
                        }
                        yield f"data: {json.dumps(chunk)}\n\n"
                        continue
                    if isinstance(token, _Records):
                        if lp_aligner is not None:
                            lp_aligner.add(token.records)
                        continue
                    if isinstance(token, Exception):
                        gen_error = token
                        continue
                    if first_token_at is None:
                        first_token_at = meter.first_token_at = time.perf_counter()
                    # Stream hook transforms each piece before it is recorded and sent,
                    # so usage and the audit trail reflect what the client receives.
                    if pipeline is not None and ctx is not None and pipeline.has("stream"):
                        token = pipeline.run_stream(token, ctx)
                    if lp_aligner is not None:
                        lp_aligner.received(token)
                    piece = token
                    if stopper is not None:
                        piece = stopper.feed(token)
                        stopped = stopper.hit
                        emitted.append(piece)
                        meter.shown = "".join(emitted) if stopped else None
                    completion_parts.append(token)
                    if piece or stopper is None:
                        choice: dict[str, Any] = {"text": piece, "index": 0,
                                                  "finish_reason": None}
                        if lp_aligner is not None:
                            choice["logprobs"] = _piece_logprobs(piece)
                        chunk = {
                            "id": chunk_id, "object": "text_completion.chunk",
                            "created": ts, "model": model_id,
                            "choices": [choice],
                        }
                        yield f"data: {json.dumps(chunk)}\n\n"
                    if stopped:
                        break
                drained = True
            finally:
                # No-op on a clean finish (thread already exited after the sentinel);
                # on a disconnect it stops the producer so _inference_lock is released.
                cancel_event.set()
                if not drained and ctx is not None:
                    ctx.outcome = "abort"

            t.join()
        finally:
            residency.unregister_cancel(engine.display_name, cancel_event)
        gen_end = meter.gen_end = time.perf_counter()

    if stopper is not None and not stopped:
        tail = stopper.flush()
        if tail:
            tail_choice: dict[str, Any] = {"text": tail, "index": 0, "finish_reason": None}
            if lp_aligner is not None:
                lp_aligner.finish()
                tail_choice["logprobs"] = _piece_logprobs(tail)
            tail_chunk = {
                "id": chunk_id, "object": "text_completion.chunk",
                "created": ts, "model": model_id,
                "choices": [tail_choice],
            }
            yield f"data: {json.dumps(tail_chunk)}\n\n"

    error_text = ""
    if gen_error is not None:
        error_text = meter.error_text = inference_error_text(gen_error, show_path)
        err = {
            "id": chunk_id, "object": "text_completion.chunk",
            "created": ts, "model": model_id,
            "choices": [{"text": error_text, "index": 0, "finish_reason": None}],
        }
        yield f"data: {json.dumps(err)}\n\n"

    streamed = "".join(emitted if stopped else completion_parts)
    outcome = _turn_outcome(gen_error, "stop")
    if ctx is not None:
        ctx.outcome = outcome
    # Outlet shapes only the recorded reply (the live stream already went out);
    # then record the exchange (audit + transcript), exactly like chat. A failed
    # generation skips the outlet; its recorded reply includes the error chunk.
    reply = streamed + error_text
    if (gen_error is None and pipeline is not None and ctx is not None
            and pipeline.has("outlet")):
        reply = await pipeline.run_outlet(streamed, messages, ctx)
    meter.logged = True
    _audit_exchange(audit, transcript, messages, reply, outcome=outcome)
    _log_chat_reply(reply, finish_reason=("error" if gen_error is not None else "stop"))

    completion_tokens = await _count_streamed_tokens(engine, streamed)
    # A mid-stream error is "error", a stop sequence "stop", otherwise the
    # backend's reason ("length" when max_tokens ran out).
    if gen_error is not None:
        finish_reason = "error"
    elif stopped:
        finish_reason = "stop"
    else:
        finish_reason = _outcome(call_outcome, "finish_reason", engine)
    done = {
        "id": chunk_id, "object": "text_completion.chunk",
        "created": ts, "model": model_id,
        "choices": [{"text": "", "index": 0, "finish_reason": finish_reason}],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
            "ttft_ms": _ttft_ms(gen_start, first_token_at),
            "tokens_per_sec": _tokens_per_sec(
                completion_tokens, _decode_elapsed(first_token_at, gen_end)),
        },
        **grammar_field(gen_error is None
                        and bool(_outcome(call_outcome, "grammar_dropped", engine))),
        **repeating_field(_repeated_answer(
            finish_reason, _outcome(call_outcome, "repeating", engine), streamed)),
    }
    meter.record(prompt_tokens, completion_tokens,
                 done["usage"]["ttft_ms"], done["usage"]["tokens_per_sec"])
    usage_only = None
    if include_usage:
        usage_only = {"id": chunk_id, "object": "text_completion.chunk", "created": ts,
                      "model": model_id, "choices": [], "usage": done.pop("usage")}
    yield f"data: {json.dumps(done)}\n\n"
    if usage_only is not None:
        yield f"data: {json.dumps(usage_only)}\n\n"
    yield "data: [DONE]\n\n"


# Conversation summaries the server's compaction reuses across requests, one
# cache per engine.
_COMPACTION_CACHES: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()
_COMPACTION_CACHES_LOCK = threading.Lock()


def _compaction_cache(engine) -> Optional[CompactionCache]:
    """The compaction cache of *engine*, created on first use; None when
    *engine* cannot be weakly referenced."""
    with _COMPACTION_CACHES_LOCK:
        try:
            cache = _COMPACTION_CACHES.get(engine)
            if cache is None:
                cache = _COMPACTION_CACHES[engine] = CompactionCache()
        except TypeError:
            return None
        return cache

COMPACTION_DISCONNECT_DETAIL = (
    "Client closed the request while the conversation was being compacted.")


def _needs_compaction(capacity, prompt_tokens, messages,
                      encoder_decoder: bool = False,
                      reply_reserve: Optional[int] = None) -> bool:
    """:func:`_reply_room_short` for a conversation of more than three messages."""
    return len(messages) > 3 and _reply_room_short(capacity, prompt_tokens, encoder_decoder, reply_reserve)


def _reply_room_short(capacity, prompt_tokens, encoder_decoder: bool = False,
                      reply_reserve: Optional[int] = None) -> bool:
    """True when *prompt_tokens* leaves less than the reply buffer (2048 tokens
    or 10% of *capacity*, whichever is larger) free in *capacity*. With *encoder_decoder* the reply
    does not occupy *capacity*, so it is True only when the prompt itself is
    larger than *capacity*. *reply_reserve*, when given, is the reply buffer
    instead (a diffusion model's whole reply canvas)."""
    if not (isinstance(capacity, int) and capacity > 0
            and isinstance(prompt_tokens, int)):
        return False
    if encoder_decoder:
        return prompt_tokens > capacity
    if reply_reserve is not None:
        return capacity - prompt_tokens < reply_reserve
    from localm.inference.compact import reply_reserve as _reserve
    return capacity - prompt_tokens < _reserve(capacity)


def _engine_is_encoder_decoder(engine) -> bool:
    """True only when *engine* reports an encoder-decoder model with a real
    ``True`` (a stand-in engine without the attribute answers False)."""
    return getattr(engine, "encoder_decoder", False) is True


def _engine_reply_reserve(engine) -> Optional[int]:
    """The reply buffer *engine*'s model needs inside its context capacity when
    that is fixed by the model (a diffusion model's reply canvas), else None."""
    reserve = getattr(engine, "reply_reserve", None)
    if isinstance(reserve, int) and not isinstance(reserve, bool) and reserve > 0:
        return reserve
    return None


def context_overflow_detail(prompt_tokens: int, capacity: int,
                            encoder_decoder: bool = False,
                            reply_reserve: Optional[int] = None,
                            limit: Optional[str] = None) -> str:
    """The refusal text for a prompt larger than the context capacity. With
    *encoder_decoder* the text names the model's one-pass prompt limit, and with
    *reply_reserve* (a diffusion model) the fixed window that holds prompt and
    reply together. Otherwise *limit* names what keeps the window from growing
    (``Engine.context_reserve_limit``'s reason): "trained" (the model's trained
    window), "n_ctx_max" (the Context window (max) setting with automatic
    sizing off) or "auto_cap" (automatic sizing, held to the free memory);
    None when the
    window could not grow for another reason. The text names settings by
    their Settings label and config key, never a command."""
    if encoder_decoder:
        return (f"Prompt ({prompt_tokens} tokens) exceeds the {capacity} tokens "
                f"this encoder-decoder model reads in one pass. Shorten the "
                f"message or start a new chat.")
    if reply_reserve is not None:
        return (f"Prompt ({prompt_tokens} tokens) does not fit the {capacity} "
                f"tokens this diffusion model reads at once, prompt and reply "
                f"together. Start a new chat or shorten the message.")
    head = f"Prompt ({prompt_tokens} tokens) exceeds "
    if limit == "trained":
        return (head + f"the {capacity}-token context window this model was "
                "trained for. Start a new chat or shorten the conversation.")
    if limit == "n_ctx_max":
        return (head + f"the {capacity}-token context window set by Context "
                "window (max) (n_ctx_max). Start a new chat, or raise that "
                "setting.")
    if limit == "auto_cap":
        return (head + f"the {capacity}-token context window the free VRAM and "
                "system RAM hold. Start a new chat, shorten the conversation, or "
                "close other programs to free memory.")
    return (head + f"the model's {capacity}-token context window. Start a new "
            "chat or shorten the conversation.")


def context_window_wanted(engine, prompt_tokens, min_context, capacity) -> Optional[int]:
    """The context window *engine* should grow to for a request of
    *prompt_tokens* that asks for *min_context* tokens, given its current
    *capacity*: the prompt plus its reply buffer (``compact.reply_reserve``),
    at least twice *capacity*, when that sum exceeds *capacity*; raised to
    *min_context* when that exceeds *capacity*. None when neither exceeds it,
    when *capacity* is not a positive int, or for an encoder-decoder or
    diffusion model, whose window is fixed."""
    if not (isinstance(capacity, int) and capacity > 0):
        return None
    if _engine_is_encoder_decoder(engine) or _engine_reply_reserve(engine) is not None:
        return None
    from localm.inference.compact import reply_reserve
    wanted = 0
    if isinstance(prompt_tokens, int) and prompt_tokens + reply_reserve(capacity) > capacity:
        wanted = max(prompt_tokens + reply_reserve(capacity), capacity * 2)
    if isinstance(min_context, int) and min_context > capacity:
        wanted = max(wanted, min_context)
    return wanted or None


def compaction_avoids_growth(engine, messages, prompt_tokens, capacity) -> bool:
    """Whether *messages* should be compacted rather than *engine*'s window of
    *capacity* tokens grown: *engine* can reserve a window, the request needs
    compaction (``_needs_compaction``), and compaction can make it fit with its
    reply buffer free (``compact.room_after_compaction``, which counts tokens,
    so this runs off the event loop). False when the pre-tokenizer refuses that
    count."""
    from localm.inference.compact import compactable, room_after_compaction
    can = getattr(engine, "can_reserve_context", None)
    if not (callable(can) and can() is True
            and _needs_compaction(capacity, prompt_tokens, messages,
                                  encoder_decoder=_engine_is_encoder_decoder(engine),
                                  reply_reserve=_engine_reply_reserve(engine))
            and compactable(messages)):
        return False
    try:
        return room_after_compaction(messages, capacity, engine.count_messages_tokens)
    except PretokenizerUnsafeInputError:
        return False


def engine_context_limit(engine) -> tuple[Optional[int], Optional[str]]:
    """*engine*'s ``context_reserve_limit()``, or ``(None, None)`` for an
    engine without it. Reads the model file's header; never raises (a
    failure is logged at DEBUG)."""
    limit = getattr(engine, "context_reserve_limit", None)
    if not callable(limit):
        return None, None
    try:
        answer = limit()
    except Exception as exc:
        from localm.debuglog import logger as _dbg
        _dbg.debug("context: limit of %s unreadable (%s: %s)",
                   getattr(engine, "display_name", engine), type(exc).__name__, exc)
        return None, None
    return answer if isinstance(answer, tuple) and len(answer) == 2 else (None, None)


async def fit_context_window(engine, prompt_tokens, declared: Optional[int], messages, *,
                             on_status: Optional[Callable[[str], None]] = None):
    """``(engine, capacity)`` for a request of *prompt_tokens* that declares a
    window of *declared* tokens (0 or None for none), held pinned on resident
    *engine*. When the prompt with its reply buffer (``compact.reply_reserve``)
    passes the live context (``Engine.live_context`` ``n_ctx``, else
    ``Engine.context_capacity``), so the context has to grow, or *declared*
    passes the capacity, the capacity is read again after the model
    recomputed its ceiling from the memory available now
    (``Engine.refresh_context_capacity``, off the event loop): a context grows
    in place up to it, and a ceiling that fell since it was last read is what
    the caller compacts or refuses against. A *declared* window is asked of the model's next load
    (:func:`request_context_window`); one past that ceiling is served with the
    ceiling, and *on_status* gets a ``window_short`` status once per engine for
    each larger window (``window_short_said``). A prompt past the ceiling of a
    model whose backend recomputes it (``refresh_ctx_ceiling``) is left to the
    caller, which compacts it or refuses it naming the limit: no reload makes
    room the memory does not have. Only for a backend with no such ceiling
    does a prompt past the capacity, for which compaction is not the answer
    (:func:`compaction_avoids_growth`, skipped when a window is declared),
    reach :func:`grow_context_window`. Then :func:`reload_after_eviction`
    runs, after :func:`_clear_eviction_reloads`. Returns the engine that
    answers, holding the request's pin, and its capacity."""
    from localm.inference.compact import reply_reserve
    loop = asyncio.get_running_loop()
    declared = int(declared or 0)
    capacity = engine.context_capacity()
    live = getattr(engine, "live_context", None)
    live_n_ctx = live.get("n_ctx") if isinstance(live, dict) else None
    window = live_n_ctx if isinstance(live_n_ctx, int) and live_n_ctx > 0 else capacity
    if isinstance(capacity, int) and capacity > 0 and (
            declared > capacity
            or (isinstance(prompt_tokens, int) and isinstance(window, int)
                and prompt_tokens + reply_reserve(capacity) > min(window, capacity))):
        refresh = getattr(engine, "refresh_context_capacity", None)
        if callable(refresh):
            capacity = await loop.run_in_executor(None, refresh)
    name = next((n for n, e in _engines.items() if e is engine), None)
    if declared and name is not None:
        request_context_window(name, declared)
    if isinstance(capacity, int) and 0 < capacity < declared:
        said = getattr(engine, "window_short_said", 0)
        if not (isinstance(said, int) and declared <= said):
            engine.window_short_said = declared
            _announce_window_short(name, capacity, declared, on_status)
    live = callable(getattr(getattr(engine, "_backend", None), "refresh_ctx_ceiling", None))
    wanted = None if live else context_window_wanted(engine, prompt_tokens, None, capacity)
    if wanted is not None and (declared or not await loop.run_in_executor(
            None, compaction_avoids_growth, engine, messages, prompt_tokens, capacity)):
        engine = await grow_context_window(engine, wanted, on_status=on_status)
    _clear_eviction_reloads(engine)
    engine = await reload_after_eviction(engine, on_status=on_status)
    return engine, engine.context_capacity()


def capacity_after_refusal(engine) -> Optional[int]:
    """*engine*'s context capacity read again after its model recomputed its
    ceiling from the memory available now (``Engine.refresh_context_capacity``),
    for a request the model refused room before any of its reply was made.
    Logged at INFO. Blocks on the model's worker: call it off the event loop."""
    from localm.debuglog import logger as _dbg
    capacity = engine.refresh_context_capacity()
    _dbg.info("context: the model refused a request room before its reply; trying it "
              "once more against the ceiling read now (%s tokens)", capacity)
    return capacity


def context_limit_reason(engine, capacity) -> Optional[str]:
    """What holds *engine*'s context window at *capacity* tokens, for
    :func:`context_overflow_detail`: ``engine_context_limit``'s reason, except
    that a *capacity* that reaches the model's trained window (the backend's
    ``_trained_ctx``) is "trained", and one below the limit that reason names
    is "auto_cap" (the free memory). Reads the model file's header; never
    raises (a failure is logged at DEBUG)."""
    limit, reason = engine_context_limit(engine)
    trained = getattr(getattr(engine, "_backend", None), "_trained_ctx", None)
    try:
        window = trained() if callable(trained) else None
    except Exception as exc:
        from localm.debuglog import logger as _dbg
        _dbg.debug("context: trained window of %s unreadable (%s)",
                   getattr(engine, "display_name", engine), type(exc).__name__)
        window = None
    if not isinstance(capacity, int):
        return reason
    if isinstance(window, int) and window > 0 and capacity >= window:
        return "trained"
    if reason in ("trained", "auto_cap") and isinstance(limit, int) and capacity < limit:
        return "auto_cap"
    return reason


# Growth targets round up to whole multiples of this many tokens.
_CONTEXT_GROW_STEP = 4096


async def grow_context_window(engine, tokens: int, *,
                              on_status: Optional[Callable[[str], None]] = None):
    """The last resort for a prompt past the capacity of a model whose backend
    does not recompute its context ceiling from the memory available
    (:func:`fit_context_window`); a context grows in place up to that
    ceiling, so reaching this is a defect, logged at WARNING. It runs at most once per engine
    (``context_grow_reloaded``).

    Reload the resident model of *engine*, which the calling request holds
    pinned, so its context window holds *tokens* (rounded up to
    ``_CONTEXT_GROW_STEP``, at most ``Engine.context_reserve_limit``), through
    ``switch_engine`` with ``reserve_ctx`` and the request's own pin allowed.

    Returns the engine that answers now, holding the request's pin: *engine*
    itself, reloaded or not, or the engine registered under its name after a
    reload that replaced it (the pin moves to it). Nothing is reloaded when
    *engine* cannot reserve a window, its limit is already reached, it is not
    a resident model, another request holds it (``_context_grow_due``), or an
    earlier reload for at least that window did not grow it (the engine's
    ``context_grow_failed``, set here). When the reload raises, *engine* is
    registered again and loaded with its earlier window, and returned, the
    active model again when it was before the reload and no other model became
    active meanwhile; the error is raised only when that fails too. A reload
    refused with ``LoadBusyError`` (another load holds the GPU) does not set
    ``context_grow_failed``; it is raised while *engine* is still loaded with
    its earlier window, else *engine* is loaded again as above. Logs at INFO
    (a failed reload at WARNING)."""
    from localm.debuglog import logger as _dbg
    can = getattr(engine, "can_reserve_context", None)
    if not callable(can) or can() is not True:
        return engine
    loop = asyncio.get_running_loop()
    limit, _reason = await loop.run_in_executor(None, engine_context_limit, engine)
    target = -(-int(tokens) // _CONTEXT_GROW_STEP) * _CONTEXT_GROW_STEP
    if limit:
        target = min(target, int(limit))
    capacity = engine.context_capacity()
    if not (isinstance(capacity, int) and capacity < target):
        return engine
    name = next((n for n, e in _engines.items() if e is engine), None)
    failed = getattr(engine, "context_grow_failed", None)
    if isinstance(failed, int) and target >= failed:
        if name is not None:
            _announce_window_short(name, capacity, target, on_status)
        return engine
    if name is None:
        return engine
    if getattr(engine, "context_grow_reloaded", False) is True:
        _announce_window_short(name, capacity, target, on_status)
        return engine
    engine.context_grow_reloaded = True
    _dbg.warning("context: '%s' has a %s-token window and a request needs %s, past the "
                 "ceiling it grows to in place; reloading it with a %s-token window, which "
                 "is a defect: a context grows without a reload", name, capacity, tokens,
                 target)
    previous = getattr(engine, "ctx_reserve", 0)
    was_active = _active_model_name == name
    try:
        await switch_engine(name, None, preempt=False, activate=False,
                            reserve_ctx=target, on_status=on_status, own_pins=1)
    except LoadBusyError:
        if _engines.get(name) is engine and engine.loaded:
            raise
        reserve = getattr(engine, "reserve_context", None)
        if callable(reserve):
            reserve(previous)
        if _engines.get(name) is None:
            engine.unloading = False
            _engines[name] = engine
        await switch_engine(name, None, preempt=False,
                            activate=was_active and _active_model_name in (None, name),
                            on_status=on_status)
    except Exception as exc:
        _dbg.warning("context: reloading '%s' with a %s-token window failed (%s: %s); "
                     "loading it again with its earlier window", name, target,
                     type(exc).__name__, getattr(exc, "detail", exc))
        reserve = getattr(engine, "reserve_context", None)
        if callable(reserve):
            reserve(previous)
        engine.context_grow_failed = target
        if _engines.get(name) is None:
            engine.unloading = False
            _engines[name] = engine
        await switch_engine(name, None, preempt=False,
                            activate=was_active and _active_model_name in (None, name),
                            on_status=on_status)
    answering = _engines.get(name)
    if answering is None or not answering.loaded:
        raise HTTPException(503, f"'{name}' could not be reloaded with a larger "
                                 "context window; retry the request.")
    if answering is not engine:
        _unpin(engine)
        _pin(answering)
    answering.context_grow_reloaded = True
    new_capacity = answering.context_capacity()
    if not (isinstance(new_capacity, int) and new_capacity > capacity):
        answering.context_grow_failed = target
        _dbg.info("context: reloading '%s' did not grow its %s-token window; not "
                  "reloading it again for a window of %s or more", name, capacity, target)
        _announce_window_short(name, new_capacity if isinstance(new_capacity, int)
                               else capacity, target, on_status)
    return answering



# Seconds the last completed load of each model file took, keyed by the
# backend's ``model_path``. Guarded by _load_seconds_lock.
_load_seconds: dict = {}
_load_seconds_lock = threading.Lock()

# Reloads each model file may make to bring back memory a context creation
# pushed out of VRAM, and how many it made, keyed by the backend's
# ``model_path``. Guarded by _eviction_reloads_lock.
_EVICTION_RELOADS_MAX = 1
_eviction_reloads: dict = {}
_eviction_reloads_lock = threading.Lock()


def _eviction_reloads_left(engine) -> bool:
    """Whether *engine*'s model file made fewer than ``_EVICTION_RELOADS_MAX``
    eviction reloads (:func:`_count_eviction_reload`). True for a backend
    without a ``model_path``."""
    key = getattr(getattr(engine, "_backend", None), "model_path", None)
    if not isinstance(key, str):
        return True
    with _eviction_reloads_lock:
        return _eviction_reloads.get(key, 0) < _EVICTION_RELOADS_MAX


def _count_eviction_reload(engine) -> None:
    """Count one eviction reload that ran for *engine*'s model file."""
    key = getattr(getattr(engine, "_backend", None), "model_path", None)
    if isinstance(key, str):
        with _eviction_reloads_lock:
            _eviction_reloads[key] = _eviction_reloads.get(key, 0) + 1


def _eviction_reload_refused(engine) -> None:
    """Set *engine*'s ``eviction_reload_failed``, and keep its backend's
    ``replies_done`` as ``eviction_reload_replies`` when none is kept, so a
    clean reply after it clears both (:func:`_clear_eviction_reloads`)."""
    engine.eviction_reload_failed = True
    if getattr(engine, "eviction_reload_replies", None) is None:
        done = getattr(getattr(engine, "_backend", None), "replies_done", None)
        engine.eviction_reload_replies = done if isinstance(done, int) else 0


def _clear_eviction_reloads(engine) -> None:
    """Forget the eviction reloads of *engine*'s model file, and clear its
    ``eviction_reload_failed``, once a reply after the last reload or refusal
    finished with nothing pushed out of VRAM: its backend finished more
    replies (``replies_done``) than then (``eviction_reload_replies``), and
    ``live_context`` ``evicted`` is 0."""
    mark = getattr(engine, "eviction_reload_replies", None)
    backend = getattr(engine, "_backend", None)
    done = getattr(backend, "replies_done", None)
    live = getattr(engine, "live_context", None)
    if not (isinstance(mark, int) and isinstance(done, int) and done > mark
            and isinstance(live, dict) and live.get("evicted") == 0):
        return
    engine.eviction_reload_replies = None
    engine.eviction_reload_failed = False
    key = getattr(backend, "model_path", None)
    if isinstance(key, str):
        with _eviction_reloads_lock:
            _eviction_reloads.pop(key, None)


def _record_load_seconds(engine, seconds: float) -> None:
    """Remember *seconds* as the time the last load of *engine*'s model file
    took (:func:`_last_load_seconds`). Nothing is kept for an engine whose
    backend has no ``model_path``."""
    key = getattr(getattr(engine, "_backend", None), "model_path", None)
    if isinstance(key, str):
        with _load_seconds_lock:
            _load_seconds[key] = seconds


def _last_load_seconds(engine) -> Optional[float]:
    """The seconds the last completed load of *engine*'s model file took
    (:func:`_record_load_seconds`), or None when none was recorded."""
    key = getattr(getattr(engine, "_backend", None), "model_path", None)
    if not isinstance(key, str):
        return None
    with _load_seconds_lock:
        return _load_seconds.get(key)


async def reload_after_eviction(engine, *,
                                on_status: Optional[Callable[[str], None]] = None):
    """Reload resident *engine*, which the calling request holds pinned, when
    a context creation pushed its memory out of VRAM
    (:func:`_eviction_reload_due`), at the size of its live context: the new
    load brings the weights back to VRAM. A last resort: reaching it is
    a defect, logged at WARNING.

    Returns the engine that answers now, holding the request's pin. Nothing
    is reloaded when another request holds *engine*, nor once its model file
    was reloaded for an eviction ``_EVICTION_RELOADS_MAX`` times without a
    clean reply since (:func:`_eviction_reloads_left`, logged at WARNING;
    ``eviction_reload_failed`` is then set by :func:`_eviction_reload_refused`).
    A reload that ran is counted (:func:`_count_eviction_reload`), and the
    engine keeps its backend's ``replies_done`` as ``eviction_reload_replies``.
    One refused with ``LoadBusyError`` is not counted and sets nothing: when
    *engine* is still loaded it is returned, else it is registered again and
    loaded as before, and the error is raised only when that fails. Sends *on_status*
    ``protocol.evicted_reload_status``, with the time the model's last load
    took, before the reload, and not the reload's ``GROWING_CONTEXT_STATUS``.
    A reload that raises sets ``eviction_reload_failed`` on *engine* (it is
    not reloaded for an eviction again until a clean reply,
    :func:`_clear_eviction_reloads`) and loads it again as before. Logs at
    INFO."""
    refresh = getattr(engine, "refresh_live_context", None)
    if callable(refresh):
        await asyncio.get_running_loop().run_in_executor(None, refresh)
    if not _budget_held_elsewhere(getattr(engine, "live_context", None)):
        engine.vram_taken_said = False
        if not _eviction_reload_due(engine):
            return engine
    if getattr(engine, "active_requests", 0) > 1:
        return engine
    name = next((n for n, e in _engines.items() if e is engine), None)
    if name is None:
        return engine
    if _vram_taken(engine, name, on_status) or not _eviction_reload_due(engine):
        return engine
    from localm.debuglog import logger as _dbg
    from localm.inference import protocol
    evicted = engine.live_context["evicted"]
    if not _eviction_reloads_left(engine):
        _eviction_reload_refused(engine)
        _dbg.warning("context: a context creation pushed %d MiB of '%s' out of VRAM, and it "
                     "was reloaded for that %d times already; not reloading it again, so "
                     "replies run slower until it is loaded again", evicted // 1024 ** 2,
                     name, _EVICTION_RELOADS_MAX)
        return engine
    if on_status is not None:
        on_status(protocol.evicted_reload_status(evicted // 1024 ** 2,
                                                 _last_load_seconds(engine)))
    _dbg.warning("context: localm used more video memory than Windows gives '%s': a context "
                 "creation pushed %d MiB of it out of VRAM; reloading it, which is a defect: "
                 "a context is sized to what VRAM holds", name, evicted // 1024 ** 2)
    was_active = _active_model_name == name
    live_n_ctx = engine.live_context.get("n_ctx")
    reserve = live_n_ctx if isinstance(live_n_ctx, int) and live_n_ctx > 0 else None
    try:
        await switch_engine(name, None, preempt=False, activate=False, reserve_ctx=reserve,
                            on_status=_without_growing(on_status), own_pins=1)
    except LoadBusyError:
        if _engines.get(name) is engine and engine.loaded:
            return engine
        if _engines.get(name) is None:
            engine.unloading = False
            _engines[name] = engine
        await switch_engine(name, None, preempt=False,
                            activate=was_active and _active_model_name in (None, name),
                            on_status=on_status)
        answering = _engines.get(name)
        if answering is None or not answering.loaded:
            raise
        if answering is not engine:
            _unpin(engine)
            _pin(answering)
        return answering
    except Exception as exc:
        _count_eviction_reload(engine)
        _dbg.warning("context: reloading '%s' after memory was pushed out of VRAM failed "
                     "(%s: %s); loading it again as before", name, type(exc).__name__,
                     getattr(exc, "detail", exc))
        _eviction_reload_refused(engine)
        if _engines.get(name) is None:
            engine.unloading = False
            _engines[name] = engine
        await switch_engine(name, None, preempt=False,
                            activate=was_active and _active_model_name in (None, name),
                            on_status=on_status)
    else:
        _count_eviction_reload(engine)
    answering = _engines.get(name)
    if answering is None or not answering.loaded:
        raise HTTPException(503, f"'{name}' could not be reloaded; retry the request.")
    if answering is not engine:
        _unpin(engine)
        _pin(answering)
    answering.eviction_reload_replies = getattr(
        getattr(answering, "_backend", None), "replies_done", 0)
    return answering


def _budget_held_elsewhere(live) -> bool:
    """Whether worker report *live* (``live_context``) says a drop of the
    model's video memory budget by another program's video memory use is under
    way: ``budget_dropped``, ``budget_short`` or ``evicted_by``
    ``"budget_drop"``. Reads state only."""
    if not isinstance(live, dict):
        return False
    return bool(live.get("budget_dropped") or live.get("budget_short")
                or live.get("evicted_by") == "budget_drop")


def _vram_taken(engine, name: str, on_status) -> bool:
    """Whether a drop of *engine*'s video memory budget by another program's
    video memory use is under way (:func:`_budget_held_elsewhere`). The model then keeps serving as it is:
    no reload and no expert move changes its placement. The first time in each such
    drop that Windows moved memory out (``evicted_by`` ``"budget_drop"``) this
    is logged at INFO and *on_status* gets ``protocol.vram_taken_status``
    (``vram_taken_said`` on *engine*, cleared by a call that finds no drop)."""
    live = getattr(engine, "live_context", None)
    if not isinstance(live, dict) or not _budget_held_elsewhere(live):
        engine.vram_taken_said = False
        return False
    if live.get("evicted_by") == "budget_drop" and not getattr(engine, "vram_taken_said", False):
        engine.vram_taken_said = True
        from localm.debuglog import logger as _dbg
        from localm.inference import protocol
        mib = int(live.get("evicted", 0) or 0) // 1024 ** 2
        _dbg.info("context: another program took video memory '%s' was using; Windows "
                  "moved %d MiB of it to system RAM, so replies run slower while it is "
                  "there; localm keeps serving and does not reload it", name, mib)
        if on_status is not None:
            on_status(protocol.vram_taken_status(mib))
    return True


def _without_growing(on_status):
    """*on_status* with ``GROWING_CONTEXT_STATUS`` left out, or None when
    *on_status* is None."""
    if on_status is None:
        return None

    def forward(status):
        if status is not GROWING_CONTEXT_STATUS:
            on_status(status)
    return forward


def _resolve_disconnect_poll(request):
    """The async "has the client gone?" poll for *request*, or ``None``.

    Prefers the poll ``_DisconnectSignalMiddleware`` publishes under
    ``scope[_DISCONNECT_POLL_KEY]`` and falls back to
    ``request.is_disconnected`` for a request without that middleware. ``None``
    when *request* is ``None``."""
    if request is None:
        return None
    poll = None
    scope = getattr(request, "scope", None)
    if isinstance(scope, dict):
        poll = scope.get(_DISCONNECT_POLL_KEY)
    if poll is None:
        poll = getattr(request, "is_disconnected", None)
    return poll


async def _compact_for_capacity(engine, messages: list, request=None
                                ) -> tuple[list, bool, bool]:
    """Compact *messages* with ``compact_messages``, the summary written by
    *engine* with its reasoning channel off.

    Runs in an executor. The summariser generation stops early, and the
    compaction falls back to its digest, when the client disconnects (polled
    through *request* every 0.1 s), when residency broadcasts a cancel for
    this model, or when this coroutine is cancelled (the cancellation is then
    re-raised).

    Returns ``(messages, changed, disconnected)``; *disconnected* is True when
    a client disconnect was observed while compacting."""
    from localm.debuglog import logger as _dbg
    from localm.inference.compact import COMPACT_TARGET, compact_messages, window_tokens
    _dbg.info("compacting conversation: %d message(s) for %s",
              len(messages), engine.display_name)
    loop = asyncio.get_running_loop()
    cancel = threading.Event()
    residency.register_cancel(engine.display_name, cancel)
    poll = _resolve_disconnect_poll(request)
    disconnected = {"v": False}

    def _gen_for_compact(ms: list[dict], max_t: int) -> str:
        from localm.inference.backends.base import stream_stop_check
        parts = []
        gen = engine.chat_stream(ms, max_tokens=max_t, temperature=0.3,
                                 thinking=False)
        try:
            with stream_stop_check(cancel.is_set):
                for tok in gen:
                    if cancel.is_set():
                        break
                    parts.append(tok)
        finally:
            gen.close()
        if cancel.is_set():
            raise RuntimeError("summarisation cancelled")
        return "".join(parts)

    def _count_for_budget(text: str) -> int:
        # A text the pre-tokenizer refuses counts 0, so the budget uses the
        # compaction meter's own estimate for it. See
        # test_a_refused_count_is_budgeted_with_the_estimate.
        try:
            return engine.count_tokens(text)
        except PretokenizerUnsafeInputError:
            return 0

    capacity = window_tokens(engine.context_capacity())
    encoder_decoder = _engine_is_encoder_decoder(engine)
    reserve = _engine_reply_reserve(engine)

    def _fits(ms: list[dict]) -> bool:
        try:
            n = engine.count_messages_tokens(ms)
        except PretokenizerUnsafeInputError:
            return False
        return not _needs_compaction(capacity, n, ms, encoder_decoder=encoder_decoder,
                                     reply_reserve=reserve)

    fut = loop.run_in_executor(None, carry_request_privacy(carry_stall_limits(functools.partial(
        compact_messages, messages, _gen_for_compact,
        limit_tokens=capacity,
        count_tokens=_count_for_budget,
        target_tokens=int(capacity * COMPACT_TARGET),
        cache=_compaction_cache(engine), namespace=str(engine.display_name),
        fits=_fits))))

    async def _watch() -> None:
        try:
            while not fut.done():
                if poll is not None and await poll():
                    disconnected["v"] = True
                    cancel.set()
                    return
                await asyncio.sleep(0.1)
        except asyncio.CancelledError:
            raise
        except Exception:
            from localm.debuglog import logger as _dbg
            _dbg.exception("compaction disconnect watcher failed")

    watcher = asyncio.ensure_future(_watch())
    try:
        try:
            new_messages, changed = await fut
        except (asyncio.CancelledError, GeneratorExit):
            cancel.set()
            raise
    finally:
        watcher.cancel()
        try:
            await watcher
        except (asyncio.CancelledError, Exception):
            pass
        residency.unregister_cancel(engine.display_name, cancel)
    _dbg.info("compacted conversation: %d -> %d message(s)%s", len(messages),
              len(new_messages), " (client disconnected)" if disconnected["v"] else "")
    return new_messages, changed, disconnected["v"]


class _StopDetector:
    """Watches a non-streamed generation for the end of the reply: a stop
    sequence in the visible text (reasoning inside ``<think>`` and tool calls are
    not searched), or a call that ends it (see :class:`_ReplyRouter`). The
    generation can then end at the token that completes it."""

    def __init__(self, stops, tool_names, gen_kwargs: dict) -> None:
        self._router = _ReplyRouter(stops, tool_names, gen_kwargs)

    def feed(self, token: str) -> bool:
        self._router.feed(token)
        return self._router.stopped


# The same call this often in one reply, or this many calls, end the reply.
_MAX_SAME_CALL = 8
_MAX_CALLS = 64


class _ReplyRouter:
    """Splits one reply into reasoning, visible text and tool calls, and applies
    the stop sequences to the visible text only. *tool_names* is the request's
    ``ToolRequest``, or the names of functions called in JSON.

    A broken call (``ParsedCall.broken``), the call that reaches
    ``max_tool_calls``, the ``_MAX_SAME_CALL``-th call of one tool with the same
    arguments, the ``_MAX_CALLS``-th call and, with tools, one short piece written
    over and over (``tool_calling.RunWatch``, wherever in the reply) end the reply:
    ``stopped`` is then true, and ``calls_ended`` says why unless it was
    ``max_tool_calls``. Set ``cut`` before ``flush`` when the token limit ended the
    reply; ``finish_reason`` gives the reason to report.

    ``feed`` takes a generated piece and ``flush`` ends the reply; both return
    ``("reasoning" | "text" | "call", value)`` events (a call's value is a
    ``ParsedCall``). After a stop sequence matches, nothing more is returned.
    ``content`` holds the visible text and the calls (as ``ParsedCall.block`` writes
    them) in order, ``reasoning`` the reasoning, ``calls`` the calls. ``text_spans`` holds,
    for the visible text returned so far, the ``(start, end)`` ranges of the
    pieces fed that it was cut from, in order, and ``event_spans`` the same
    ranges split per ``"text"`` event returned."""

    def __init__(self, stops, tool_names, gen_kwargs: dict) -> None:
        from localm.inference.gbnf import think_exit_marker
        from localm.inference.logprobs import SegMap
        from localm.textnorm import ThinkSplitter
        self._think = ThinkSplitter(exit_marker=think_exit_marker(
            gen_kwargs.get("grammar_lazy"), gen_kwargs.get("grammar_triggers")))
        self._tools = (tool_names.reader() if isinstance(tool_names, ToolRequest)
                       else ToolCallStream(tool_names) if tool_names else None)
        self._stop = StopFilter(stops) if stops else None
        self._max_calls = gen_kwargs.get("max_tool_calls")
        self._same: collections.Counter = collections.Counter()
        self.calls_ended = ""
        self.cut = False
        self._run_on = False
        self._runs = RunWatch() if tool_names else None
        self.calls: list = []
        self.content: list[str] = []
        self.reasoning: list[str] = []
        self.text_spans: list[tuple[int, int]] = []
        self.event_spans: list[list[tuple[int, int]]] = []
        self._answer = SegMap()     # reasoning-free text -> the pieces fed
        self._visible = SegMap()    # text left by the tool parser -> reasoning-free text
        self._shown = 0             # visible text returned so far

    @property
    def stopped(self) -> bool:
        if self._max_calls is not None and len(self.calls) >= self._max_calls:
            return True
        if self.calls_ended:
            return True
        return self._stop is not None and self._stop.hit

    @property
    def ran_on(self) -> bool:
        """True when one short piece over and over ended the reply."""
        return self._run_on

    @property
    def stop_sequence(self) -> Optional[str]:
        """The stop sequence that ended the reply, or ``None``."""
        return self._stop.matched if self._stop is not None else None

    def feed(self, token: str) -> list:
        full = self._runs.feed(token) if self._runs is not None and not self.stopped else -1
        content, reasoning = self._think.feed(token if full < 0 else token[:full])
        self._note_answer()
        out = self._route(content, reasoning, final=False)
        if full >= 0 and not self.stopped:
            out += self.flush()
            self._run_on = True
            self.calls_ended = self.calls_ended or "one piece over and over"
        return out

    def finish_reason(self, reason: str) -> str:
        """The finish reason of the reply, *reason* being the backend's."""
        if self.stopped and not (self.cut and self.calls_ended):
            reason = "length" if self._run_on and not self.calls else "stop"
        return "tool_calls" if self.calls and reason == "stop" else reason

    def flush(self) -> list:
        if self.stopped:
            return []
        content, reasoning = self._think.flush()
        self._note_answer()
        return self._route(content, reasoning, final=True)

    def _count(self, call) -> None:
        key = (call.name, call.arguments_json())
        self._same[key] += 1
        if call.broken:
            self.calls_ended = f"a call of {call.name} that is not whole"
        elif self._same[key] >= _MAX_SAME_CALL:
            self.calls_ended = f"the same {call.name} call {self._same[key]} times"
        elif len(self.calls) >= _MAX_CALLS:
            self.calls_ended = f"{len(self.calls)} calls"

    def _note_answer(self) -> None:
        for start, end in self._think.spans:
            self._answer.add(start, end - start)

    def _cut(self, text: str) -> str:
        return self._stop.feed(text) if self._stop is not None else text

    def _release(self) -> str:
        if self._stop is None or self._stop.hit:
            return ""
        return self._stop.flush()

    def _text(self, text: str) -> list:
        if not text:
            return []
        self.content.append(text)
        start = self._shown
        self._shown += len(text)
        spans: list[tuple[int, int]] = []
        for a, b in self._visible.map(start, self._shown):
            spans.extend(self._answer.map(a, b))
        self.text_spans.extend(spans)
        self.event_spans.append(spans)
        return [("text", text)]

    def _route(self, content: str, reasoning: str, final: bool) -> list:
        out: list = []
        if reasoning:
            self.reasoning.append(reasoning)
            out.append(("reasoning", reasoning))
        events: list[tuple[str, Any]]
        if self._tools is None:
            events = [("text", content)]
            spans = [(self._answer.total - len(content), self._answer.total)]
        else:
            events = self._tools.feed(content)
            spans = list(self._tools.spans)
            if final:
                events += self._tools.finish(self.cut)
                spans += self._tools.spans
        text_spans = iter(spans)
        for kind, value in events:
            if self.stopped:
                break
            if kind == "text":
                start, end = next(text_spans)
                self._visible.add(start, end - start)
                out += self._text(self._cut(value))
                continue
            out += self._text(self._release())
            value.index = len(self.calls)
            self.calls.append(value)
            self.content.append(value.block())
            out.append(("call", value))
            self._count(value)
        if final and not self.stopped:
            out += self._text(self._release())
        return out


def _log_calls_ended(router: _ReplyRouter) -> None:
    """One log line when *router*'s calls ended the reply."""
    if router.calls_ended:
        from localm.debuglog import logger as _dbg
        _dbg.info("tools: the reply ended with %s", router.calls_ended)


async def _generate_full(engine, messages: list, request=None, *,
                         timing: Optional[dict] = None,
                         on_logprobs: Optional[Callable[[list], None]] = None,
                         **gen_kwargs) -> str:
    """Consume a whole (non-streaming) generation in an executor while watching for
    a client disconnect, and return the accumulated text.

    ``timing``, when passed, is populated with ``first_token_at`` (a perf_counter
    stamp of when the FIRST token arrived) so the caller can report ttft_ms and a
    decode-window throughput even though this path does not stream to the client:
    the handler still drives ``engine.chat_stream`` internally, so the first token
    boundary IS observable here. Left absent by callers that do not report metrics.

    *on_logprobs* receives the backend's token records when ``logprobs`` is in
    *gen_kwargs*; it is called on the generation thread.

    A non-streaming handler is a plain coroutine, and Starlette does NOT cancel it
    when the client disconnects (unlike a StreamingResponse, whose async generator
    is closed - the hook the _stream_sse fix relies on). So without a cancel path,
    an aborted request with a large/unlimited max_tokens leaves the executor thread
    driving engine.chat_stream() to end-of-generation while holding llama.py's
    per-model _inference_lock, blocking the NEXT request to this model (and this
    coroutine keeps the per-model semaphore too). This is the non-streaming twin
    of the _stream_sse cancel path.

    We poll a disconnect signal on the loop (resolved just below - NOT plain
    request.is_disconnected(), which the app's BaseHTTPMiddleware stack defeats)
    and, on disconnect, set a threading.Event the worker checks each token; the
    worker then gen.close()s the chain, cascading GeneratorExit through the backend
    wrappers into llama.py _generate, whose `with self._inference_lock` exits and
    frees the lock now rather than at end-of-generation. Returns the partial text
    produced before the abort (the caller's response is discarded anyway once the
    client is gone).
    """
    loop = asyncio.get_running_loop()
    cancel_event = residency.GenerationCancel()
    residency.register_cancel(engine.display_name, cancel_event)
    poll = _resolve_disconnect_poll(request)
    stop = gen_kwargs.pop("stop", None)
    tool_names = gen_kwargs.pop("tool_names", None)
    stop_detector = (_StopDetector(stop, tool_names, gen_kwargs)
                     if stop or tool_names else None)
    gen_kwargs.pop("max_tool_calls", None)

    def _run() -> str:
        from localm.inference.backends.base import stream_stop_check
        _log_assembled_prompt(messages, gen_kwargs.get("raw_prompt"))
        extra = {"on_logprobs": on_logprobs} if gen_kwargs.get("logprobs") is not None else {}
        gen = engine.chat_stream(messages, **gen_kwargs, **extra)
        parts: list[str] = []
        cut = False
        try:
            with stream_stop_check(cancel_event.is_set):
                for token in gen:
                    if cancel_event.is_set():
                        cut = True
                        break
                    if timing is not None and "first_token_at" not in timing:
                        timing["first_token_at"] = time.perf_counter()
                    parts.append(token)
                    if stop_detector is not None and stop_detector.feed(token):
                        break
        finally:
            # Close from THIS (suspended) worker thread so GeneratorExit propagates
            # through the backend wrappers into llama.py _generate, whose
            # `with self._inference_lock` then exits - freeing the lock
            # deterministically (see _stream_sse for the fuller rationale). Closing
            # it from the event-loop thread would race the in-flight next().
            try:
                gen.close()
            except Exception:
                from localm.debuglog import logger as _dbg
                _dbg.exception("closing non-stream generation stream failed")
            if timing is not None:
                _snapshot_outcome(timing.setdefault("outcome", {}), engine)
        if cancel_event.by_server and (cut or not parts):
            raise RuntimeError(residency.SERVER_CANCEL_TEXT)
        return "".join(parts)

    fut = loop.run_in_executor(None, carry_request_privacy(carry_stall_limits(_run)))

    async def _watch_disconnect() -> None:
        # The poll is a non-blocking peek (it cancels the receive immediately), so
        # polling it every 0.1s is cheap. poll is None for a caller with no request
        # / no disconnect signal, in which case this loop is an inert wait for the
        # generation to finish.
        try:
            while not fut.done():
                if poll is not None and await poll():
                    cancel_event.set()
                    return
                await asyncio.sleep(0.1)
        except asyncio.CancelledError:
            raise
        except Exception:
            # A watcher failure must NEVER cancel a live generation: let it run
            # to completion and log why, rather than risk truncating a good reply
            # on a transient poll error.
            from localm.debuglog import logger as _dbg
            _dbg.exception("non-stream disconnect watcher failed")

    watcher = asyncio.ensure_future(_watch_disconnect())
    try:
        return await fut
    finally:
        # Also stop the worker if the handler coroutine itself is cancelled (server
        # shutdown, a timeout middleware): a no-op on the normal path, where the
        # worker already returned and fut is done, so it cannot truncate a good
        # reply. Then retire the watcher.
        cancel_event.set()
        watcher.cancel()
        try:
            await watcher
        except (asyncio.CancelledError, Exception):
            pass
        residency.unregister_cancel(engine.display_name, cancel_event)


def _capability_route_header(route, placement=None) -> dict:
    """Observability: render a capability-routing decision into a response-header
    dict so a user can answer "why did this request use that model".

    Empty when nothing about the choice needs explaining - no needs stated, or
    the model that would have answered already met them - so an ordinary request
    carries no extra header.

    Reports the gap tri-state as measured: ``"absent"`` for a confirmed no,
    ``"unknown"`` for never inspected. Those are different facts and a client
    must be able to tell them apart, so they are not flattened into one flag.
    Compact ASCII JSON, header-safe:
    ``{"resolved","requested","routed","pinned","gaps":{cap:"absent"|"unknown"},
    "unmet":[...]}``, plus ``"suggested":<model>`` when another model would
    answer if the user agreed (model autoswitch ``ask``, or a model that would
    run CPU-only, read from disk, be unsized or unload one the user chose),
    with ``"ask_reason"`` (cut to 300 characters) saying why it was not used,
    or ``"accepted":true`` with that ``"ask_reason"`` when the request agreed in
    advance and the model answered anyway,
    plus ``"fit"``, the fit class name of the model that answered or is
    suggested when one was measured, with ``"evicts"`` (the user's models its
    load would unload), ``"configured_layers"`` and ``"disk_read_gb"`` beside
    an ``"ask_reason"`` they are part of, plus ``"load_errors":[...]`` (each cut to 200
    characters) when every capable model failed to load, and, when a model was
    left out because its last load failed, ``"skipped":[{"model","failed_at",
    "retry_at","reason"}]`` (the times in epoch seconds). ``"note"`` carries
    the decision's one-line description (cut to 600 characters) whenever either
    is present. A routed decision whose answering model runs partly on the CPU
    (*placement*, an ``Engine.gpu_placement`` dict, with ``degraded`` true)
    adds ``"placement":{"gpu_layers","total_layers"}``, with
    ``"moe_cpu_layers"`` when routed experts stayed in system RAM."""
    if route is None or not getattr(route, "has_gap", False):
        return {}
    payload = {
        "resolved": route.resolved,
        "requested": route.current,
        "routed": route.routed,
        "pinned": route.pinned,
        "gaps": {c: ("absent" if s is False else "unknown")
                 for c, s in route.gaps.items()},
        "unmet": list(route.unmet),
    }
    suggested = getattr(route, "suggested", None)
    if suggested:
        payload["suggested"] = suggested
    ask_reason = getattr(route, "ask_reason", "")
    accepted = bool(getattr(route, "accepted", False))
    if accepted:
        payload["accepted"] = True
    if (suggested or accepted) and ask_reason:
        payload["ask_reason"] = ask_reason[:300]
    fits = getattr(route, "fits", None) or {}
    measured = fits.get(suggested or route.resolved)
    if measured is not None:
        from localm.inference.capability_routing import FIT_NAMES
        payload["fit"] = FIT_NAMES.get(measured.cls, str(measured.cls))
        if (suggested or accepted) and measured.evicts_user:
            payload["evicts"] = list(measured.evicts_user)
        if (suggested or accepted) and measured.configured_layers is not None:
            payload["configured_layers"] = measured.configured_layers
        if (suggested or accepted) and measured.disk_read_bytes:
            payload["disk_read_gb"] = round(measured.disk_read_bytes / 1024 ** 3, 1)
    load_errors = getattr(route, "load_errors", ())
    if load_errors:
        payload["load_errors"] = [str(e)[:200] for e in load_errors]
    skipped = getattr(route, "skipped", ())
    if skipped:
        payload["skipped"] = [
            {"model": s.model, "failed_at": int(s.failed_at),
             "retry_at": int(s.retry_at), "reason": s.reason}
            for s in skipped]
    if load_errors or skipped:
        payload["note"] = route.describe()[:600]
    if route.routed and isinstance(placement, dict) and placement.get("degraded"):
        payload["placement"] = {"gpu_layers": placement.get("gpu_layers_offloaded"),
                                "total_layers": placement.get("gpu_layers_total")}
        if placement.get("moe_cpu_layers"):
            payload["placement"]["moe_cpu_layers"] = placement["moe_cpu_layers"]
    try:
        blob = json.dumps(payload, ensure_ascii=True, separators=(",", ":"))
    except (TypeError, ValueError):
        return {}
    return {"X-Localm-Model-Routing": blob}


# The X-Localm-Memory value stays below this many bytes.
MEMORY_HEADER_BYTES = 4096
# The encoded bytes each text of that header may take, the first that fits.
_MEMORY_HEADER_TEXT_BYTES = (200, 100, 40)
# What the text that was just saved may take when the others leave the room.
_MEMORY_HEADER_SAVED_BYTES = 3000


def _cut_for_header(text: str, room: int) -> str:
    """*text* cut so that its JSON form takes at most *room* bytes, a cut marked with
    "..." at the end."""
    if len(text) <= room and len(json.dumps(text)) - 2 <= room:
        return text
    out, size = [], 3
    for ch in text[:room]:
        size += len(json.dumps(ch)) - 2
        if size > room:
            break
        out.append(ch)
    return "".join(out).rstrip() + "..." if room >= 3 else ""


def _cut_texts(value, room: int):
    """*value* (JSON data) with every ``text`` string in it cut to *room* bytes."""
    if isinstance(value, list):
        return [_cut_texts(v, room) for v in value]
    if isinstance(value, dict):
        return {k: _cut_for_header(v, room) if k == "text" and isinstance(v, str)
                else _cut_texts(v, room) for k, v in value.items()}
    return value


def _memory_used_header(ctx) -> dict:
    """Observability: render the memory plugin's per-turn recall (stashed in
    ``ctx.state`` by its inlet) into a response-header dict so a client can show a
    "used N memories" chip and the recall degrade reason, and the outcome of a
    "remember ..." request in the turn's message. Empty when memory did not run
    for this turn (plugin disabled, privacy mode, recall off). The value is
    compact ASCII JSON, header-safe: ``{"n":<int>,"degrade":<reason|null>,"items":
    [{"id","text","source","kind","fp"}...],"saved":{"text","status"}}``. The items are the
    memories in the prompt, ``fp`` is a fingerprint of the stored text, and one that was
    given in part has ``of`` (its characters) and ``parts`` (the ranges given; when these do
    not fit, one range from 0 with their characters) (``saved`` only
    when the message asked to remember something; with several facts it holds
    ``"facts":[{"text","status"}...]`` in place of ``text``; status "too_long" comes with
    ``chars`` and ``limit``, and ``"rest":{"text"}`` is what the request goes on with and
    was not saved) -
    json.dumps(ensure_ascii=True) escapes newlines and non-ASCII, so the blob is a
    single header-legal line. Each text is cut (``_cut_for_header``) so that the
    whole value stays under MEMORY_HEADER_BYTES."""
    if ctx is None:
        return {}
    state = getattr(ctx, "state", {})
    used = state.get("memory_used")
    saved = state.get("memory_saved")
    if used is None and saved is None:
        return {}
    used = used or []
    payload = {"n": len(used),
               "degrade": state.get("memory_degrade_reason"),
               "items": used}
    if saved is not None:
        payload["saved"] = saved
    try:
        rooms = [(_MEMORY_HEADER_SAVED_BYTES, room) for room in _MEMORY_HEADER_TEXT_BYTES if saved is not None]
        for whole, room in [*rooms, *((room, room) for room in _MEMORY_HEADER_TEXT_BYTES)]:
            blob = json.dumps({k: _cut_texts(v, whole if k == "saved" else room) for k, v in payload.items()},
                              ensure_ascii=True, separators=(",", ":"))
            if len(blob) < MEMORY_HEADER_BYTES:
                return {"X-Localm-Memory": blob}
        payload["items"] = [
            {**item, "parts": [[0, sum(b - a for a, b in item["parts"])]]} if "parts" in item else item
            for item in used]
        blob = json.dumps(_cut_texts(payload, _MEMORY_HEADER_TEXT_BYTES[-1]), ensure_ascii=True,
                          separators=(",", ":"))
        if len(blob) < MEMORY_HEADER_BYTES:
            return {"X-Localm-Memory": blob}
        blob = json.dumps(_cut_texts({**payload, "items": []}, 0), ensure_ascii=True,
                          separators=(",", ":"))
    except (TypeError, ValueError):
        return {}
    return {"X-Localm-Memory": blob}


# The backend error contract, in ONE table so the two non-streaming handlers
# cannot drift apart. Every entry is a ValueError subclass raised by a backend to
# carry a reason the caller can act on; each maps to the status that says whose
# problem it is.
#
# ORDER IS LOAD-BEARING and the table is a sequence, not a dict, for exactly that
# reason: ImageDecodeUnavailable and VisionInputError are BOTH UnsupportedInputError
# subclasses, so a base-class-first table would swallow them and report a missing
# image decoder as the caller's bad input. TriggerValidatorUnavailableError sits
# above InvalidGrammarError for the same reason: it IS one, and listed after its
# parent it would answer 400 - blaming the caller's pattern for a validator that
# was too busy to look at it. This is the same arm-ordering hazard documented in
# cli/chat.py's vision handling, and it has its own test.
#
# 503 for TriggerValidatorUnavailableError, and this is the one entry in the table
# that is not permanent: everything else here describes a request or a build that
# will fail identically on a retry, while a saturated probe pool clears on its own
# within seconds. "Service Unavailable" is the only status that says "try again"
# rather than "change something".
#
# 501 for ImageDecodeUnavailable, not 400 and not 503: the request is fine and the
# caller can do nothing about it, so 4xx would blame the wrong party; and the
# missing decoder will not appear on a retry, which is what 503 would promise.
# "Not Implemented" is exactly the permanent, server-side capability gap it is.
_BACKEND_ERROR_STATUS: tuple = (
    (ImageDecodeUnavailable, 501),
    (AudioDecodeUnavailable, 501),
    (ImageLimitError, 413),
    (VisionInputError, 400),
    (UnsupportedInputError, 400),
    (ChatTemplateMissingError, 400),
    (GrammarUnsupportedError, 400),
    (TriggerValidatorUnavailableError, 503),
    (InvalidGrammarError, 400),
    (EmbedBatchTooLargeError, 413),
    (ContextCapacityExceededError, 413),
    (PretokenizerUnsafeInputError, 400),
)

# The same classes as a plain tuple, for use as an `except` clause. Derived from
# the table rather than written out again, so a class added to one is never
# missing from the other - a catch listing a class the table does not map would
# raise HTTPException(None, ...) at the moment it finally fired.
_BACKEND_ERROR_TYPES: tuple = tuple(t for t, _ in _BACKEND_ERROR_STATUS)


def backend_error_status(exc: BaseException) -> Optional[int]:
    """Status for a backend error the caller can act on, or ``None`` when this is
    not one of them.

    ``None`` is the important half: it means the exception falls through to the
    generic handler and becomes an opaque 500, which is the CORRECT outcome for a
    genuine bug. NOT written as ``except ValueError`` at the call sites - every
    class above IS a ValueError, so a broad catch would also swallow an
    unrelated ValueError from a real defect and report it to the user as their
    own bad input.
    """
    for exc_type, status in _BACKEND_ERROR_STATUS:
        if isinstance(exc, exc_type):
            return status
    return None


MEDIA_REFUSAL_HEADER = "X-Localm-Refusal"


def media_refusal_kind(exc: BaseException) -> Optional[str]:
    """``"audio"`` or ``"image"`` when *exc* refuses an attached clip or image,
    else ``None``. Sent to clients (response header, or the ``refusal`` field of
    a streamed ``localm_error``) so a client can tell which attachment a refusal
    was about instead of inferring it from the status. The request-body size
    refusal sends ``"body-size"`` the same way. A missing audio decoder
    (``AudioDecodeUnavailable``, a server-side gap) carries no marker."""
    if isinstance(exc, AudioDecodeUnavailable):
        return None
    if isinstance(exc, AudioInputError):
        return "audio"
    if isinstance(exc, (VisionInputError, ImageDecodeUnavailable)):
        return "image"
    return None


def media_refusal_headers(exc: BaseException) -> Optional[dict]:
    kind = media_refusal_kind(exc)
    return {MEDIA_REFUSAL_HEADER: kind} if kind else None


async def _count_streamed_tokens(engine, streamed: str) -> int:
    """Token count of text already delivered to the client, for the usage block.

    Falls back to the chars/4 estimate when the tokenizer REFUSES the text: the
    content has been streamed already, so raising here would end the response
    with no terminal chunk, no usage and no ``[DONE]``. A model can emit a run
    the pre-tokenizer aborts on just as a caller can send one.

    Also falls back to the estimate when the count raises RuntimeError and
    *engine* is no longer loaded: a forced unload cut the reply off and took
    the tokenizer with it. A RuntimeError from a loaded engine propagates.
    """
    from localm.inference.pretokenizer_guard import count_tokens_or_estimate
    loop = asyncio.get_running_loop()
    try:
        return await loop.run_in_executor(
            None, count_tokens_or_estimate, engine.count_tokens, streamed,
            "the generated text")
    except RuntimeError:
        if getattr(engine, "loaded", True):
            raise
        from localm.debuglog import logger as _dbg
        _dbg.info("usage: the model was unloaded while its reply was written, so "
                  "the reported token count is an estimate")
        return max(1, len(streamed) // 4) if streamed else 0


def inference_error_text(exc: BaseException,
                         show_path: Callable[[object], str] = str) -> str:
    """The `[inference error: ...]` body a FAILED generation is rendered as, on
    every one of the four generation paths.

    ONE implementation for all four, so the four cannot state the same fact
    differently.

    THE PATHS ARE SCRUBBED. A mid-generation
    RuntimeError is not always a tidy "not enough free VRAM" sentence: the GGUF
    loader raises `Failed to load model: <absolute path>` with a native stderr
    tail appended, and an auto-reload inside chat_stream can surface exactly
    that here. Handing a client the machine's directory layout is the
    disclosure `pathscrub` exists for, and `localm/bugreport/scrub.py` already
    names scrub_paths as the rule for a response to a lower-privileged caller.

    scrub_paths REDACTS, it does not mute: the cause, the file name and the
    line number survive, and only the leading directories are replaced. A caller
    still learns what failed without learning where this machine keeps its
    files.

    *show_path* is applied after ``scrub_paths``: ``path_formatter(request)``
    for a request, so a caller other than the local operator also gets every
    other host folder replaced.
    """
    from localm.pathscrub import scrub_paths
    return f"\n[inference error: {show_path(scrub_paths(str(exc)))}]"


async def _complete(
    engine: Engine,
    messages: list,
    model_id: str,
    sem: InferenceGate | asyncio.Semaphore,
    audit=None,
    transcript=None,
    pipeline=None,
    ctx=None,
    request=None,
    prompt_tokens: Optional[int] = None,
    grammar_dropped: bool = False,
    retried: bool = False,
    **gen_kwargs,
):
    """The non-streaming chat reply to *messages* as a JSONResponse. A reply
    made without its grammar carries ``protocol.grammar_field``: with
    *grammar_dropped* (the route left out the grammar the request's tools
    compiled to) or when the engine reports it (``last_grammar_dropped``). A
    ``ContextCapacityExceededError`` is answered, unless *retried*, by making
    the reply once more after the capacity was read again
    (:func:`capacity_after_refusal`), with the prompt counted again and
    compacted when it needs to be; a second refusal raises the 413."""
    # Call the engine's real methods directly, with no hasattr-guarded
    # fallbacks: a method-less engine must surface its failure rather than
    # return a fabricated 200.
    capacity = engine.context_capacity()
    if prompt_tokens is None:
        prompt_tokens = await asyncio.get_running_loop().run_in_executor(None, engine.count_messages_tokens, messages)

        if _needs_compaction(capacity, prompt_tokens, messages,
                             encoder_decoder=_engine_is_encoder_decoder(engine),
                             reply_reserve=_engine_reply_reserve(engine)):
            new_messages, changed, gone = await _compact_for_capacity(
                engine, messages, request)
            if gone:
                raise HTTPException(499, COMPACTION_DISCONNECT_DETAIL)
            if changed:
                messages = list(new_messages)
                prompt_tokens = await asyncio.get_running_loop().run_in_executor(None, engine.count_messages_tokens, messages)

    # Up to the model's parallel slots generate at once.
    gen_error: Exception | None = None
    timing: dict = {}
    n_logprobs = gen_kwargs.get("logprobs")
    lp_records: list = []
    refused: Optional[ContextCapacityExceededError] = None
    _admit_generation(sem, engine)
    async with sem:
        gen_start = time.perf_counter()
        # Cancelable on client disconnect so an aborted request releases the
        # per-model _inference_lock (and this semaphore) instead of generating to
        # end-of-budget behind the next request's back.
        try:
            text = await _generate_full(engine, messages, request,
                                        timing=timing, on_logprobs=lp_records.extend,
                                        **gen_kwargs)
        except LoadBusyError:
            raise
        except ContextCapacityExceededError as e:
            if retried:
                raise HTTPException(backend_error_status(e) or 413, str(e),
                                    headers=media_refusal_headers(e)) from e
            refused = e
            text = ""
        except _BACKEND_ERROR_TYPES as e:
            # A backend refusal the CALLER can act on (an image this vision model
            # could not process, a grammar the deferred check finally rejected at
            # sampler-build time, a missing image decoder). Every one of these is a
            # ValueError, so without this arm they would sail past the
            # RuntimeError catch below into the generic Exception backstop and
            # come back as {"detail": "Internal server error"} with its cause
            # thrown away, while the STREAMING twin of this function delivers
            # that same cause to the client.
            #
            # Raised as an HTTPException rather than rendered inline like the
            # RuntimeError case below, because these are not generation failures
            # that produced a partial answer: nothing was generated and the status
            # is the honest report. The streaming path cannot match the STATUS
            # (its role chunk, and therefore the 200 header, is already on the wire
            # before generation starts), but it does carry the same reason and
            # marks finish_reason="error" - so both paths tell the caller what went
            # wrong, which is the property that was actually broken.
            raise HTTPException(backend_error_status(e), str(e),
                                headers=media_refusal_headers(e)) from e
        except RuntimeError as e:
            # A generation FAILURE (not enough free VRAM for this prompt, a
            # conversation that outgrew n_ctx_max, a native decode error) is raised
            # as RuntimeError; it must reach the client as a clean reply, never a
            # raw HTTP 500 - the non-streaming twin of the streaming path's
            # gen_error handling. Catch ONLY RuntimeError, not Exception: a broken
            # engine (e.g. a method-less mock -> AttributeError) is a real bug
            # that must surface loudly rather than be masked as an "inference
            # error", and CancelledError (client disconnect) must not be
            # swallowed either.
            from localm.debuglog import logger as _dbg
            if str(e) == residency.SERVER_CANCEL_TEXT:
                _dbg.info("non-streaming generation cancelled by the server: %s", e)
            else:
                _dbg.exception("non-streaming generation failed")
            gen_error = e
            text = inference_error_text(
                e, path_formatter(request) if request is not None else str)
        gen_end = time.perf_counter()
    if refused is not None:
        await asyncio.get_running_loop().run_in_executor(None, capacity_after_refusal, engine)
        return await _complete(engine, messages, model_id, sem, audit=audit,
                               transcript=transcript, pipeline=pipeline, ctx=ctx,
                               request=request, prompt_tokens=None,
                               grammar_dropped=grammar_dropped, retried=True, **gen_kwargs)
    first_token_at = timing.get("first_token_at")
    generated = text

    stop = gen_kwargs.get("stop")
    tool_names = gen_kwargs.get("tool_names")
    stopped = ran_on = False
    stop_sequence: Optional[str] = None
    reason = _outcome(timing.get("outcome", {}), "finish_reason", engine)
    cut = reason == "length"
    if tool_names and gen_error is None:
        routed = _ReplyRouter(stop, tool_names, gen_kwargs)
        routed.feed(text)
        routed.cut = cut = cut and not routed.stopped
        routed.flush()
        reason = routed.finish_reason(reason)
        _log_calls_ended(routed)
        stopped, ran_on = routed.stopped, routed.ran_on
        stop_sequence = routed.stop_sequence
        if stopped:
            reasoning_text = "".join(routed.reasoning)
            text = (f"<think>{reasoning_text}</think>" if reasoning_text else "") \
                + "".join(routed.content)
    elif stop and gen_error is None:
        from localm.inference.gbnf import think_exit_marker
        from localm.textnorm import split_think
        visible, reasoning_text = split_think(text, exit_marker=think_exit_marker(
            gen_kwargs.get("grammar_lazy"), gen_kwargs.get("grammar_triggers")))
        visible, stop_sequence = apply_stop_matched(visible, stop)
        stopped = stop_sequence is not None
        if stopped:
            reason = "stop"
            text = (f"<think>{reasoning_text}</think>" if reasoning_text else "") + visible

    finish_reason = "error" if gen_error is not None else reason
    outcome = _turn_outcome(gen_error, finish_reason)
    if ctx is not None:
        ctx.outcome = outcome
    # Outlet fully controls the returned content in the non-streaming path (but a
    # failed generation surfaces its error verbatim, not reshaped by the outlet).
    before_outlet = text
    if gen_error is None and pipeline is not None and ctx is not None and pipeline.has("outlet"):
        text = await pipeline.run_outlet(text, messages, ctx)

    _audit_exchange(audit, transcript, messages, text, outcome=outcome)
    _log_chat_reply(text, finish_reason=finish_reason)

    # Split the model's <think> reasoning out of the visible answer into a
    # separate field, so API clients get clean content (token count stays on
    # the full generated text - reasoning was still generated).
    tool_calls = None
    if tool_names and gen_error is None:
        final = _ReplyRouter(None, tool_names, gen_kwargs)
        final.cut = cut
        events = final.feed(text) + final.flush()
        answer = "".join(value for kind, value in events if kind == "text")
        reasoning = "".join(final.reasoning)
        if final.calls:
            tool_calls = [call.as_openai() for call in final.calls]
            if not answer.strip():
                answer = ""
        elif finish_reason == "tool_calls":
            finish_reason = "stop"
    else:
        from localm.inference.gbnf import think_exit_marker
        from localm.textnorm import split_think
        answer, reasoning = split_think(text, exit_marker=think_exit_marker(
            gen_kwargs.get("grammar_lazy"), gen_kwargs.get("grammar_triggers")))

    logprobs = None
    if n_logprobs is not None and gen_error is None:
        logprobs = _reply_logprobs(generated, lp_records, n_logprobs, answer,
                                   changed=text != before_outlet, stop=stop,
                                   tool_names=tool_names, gen_kwargs=gen_kwargs, cut=cut)

    completion_tokens = await _count_streamed_tokens(engine, text)
    usage = _build_usage(
        prompt_tokens, completion_tokens, context_capacity=capacity,
        gen_start=gen_start, first_token_at=first_token_at, gen_end=gen_end,
        engine=engine, outcome=timing.get("outcome", {}))

    _record_generation_metrics(usage.prompt_tokens, usage.completion_tokens,
                               usage.ttft_ms, usage.tokens_per_sec)

    response = ChatResponse(
        id=make_chunk_id(),
        created=int(time.time()),
        model=model_id,
        choices=[
            FullChoice(
                message=Message(role="assistant", content=answer,
                                reasoning_content=reasoning or None,
                                tool_calls=tool_calls),
                logprobs=logprobs,
                finish_reason=finish_reason,
                stop_sequence=stop_sequence if finish_reason == "stop" else None,
            )
        ],
        usage=usage,
    )
    dropped = gen_error is None and (
        grammar_dropped
        or bool(_outcome(timing.get("outcome", {}), "grammar_dropped", engine)))
    repeating = ran_on or _outcome(timing.get("outcome", {}), "repeating", engine)
    return JSONResponse({**response.model_dump(), **grammar_field(dropped),
                         **repeating_field(_repeated_answer(finish_reason, repeating, answer))})


def completion_text_logprobs(generated: str, records: list, top_n: int, visible: str, *,
                             changed: bool) -> Optional[dict]:
    """The legacy ``/v1/completions`` ``logprobs`` object for a non-streamed
    reply: the tokens of *visible* (the start of the *generated* text) from the
    backend's *records*. None, logged at WARNING, when an outlet hook *changed*
    the reply or the text cannot be matched to its tokens."""
    from localm.debuglog import logger as _dbg
    from localm.inference.logprobs import (
        LogprobAligner, LogprobAlignmentError, completion_logprobs)
    if changed:
        _dbg.warning("logprobs: a chat outlet hook changed the completion, so its "
                     "log probabilities are not returned")
        return None
    aligner = LogprobAligner()
    aligner.add(records)
    aligner.finish()
    aligner.received(generated)
    try:
        entries = aligner.take([(0, len(visible))])
    except LogprobAlignmentError as e:
        _dbg.warning("logprobs: the completion could not be matched to its "
                     "tokens (%s); no log probabilities", e)
        return None
    return completion_logprobs(entries, top_n)


def _reply_logprobs(generated: str, records: list, top_n: int, answer: str, *,
                    changed: bool, stop, tool_names, gen_kwargs: dict,
                    cut: bool = False) -> Optional[dict]:
    """``choices[0].logprobs`` for a non-streamed chat reply: the tokens of the
    visible *answer* within the *generated* text, from the backend's
    *records*. None, logged at WARNING, when an outlet hook *changed* the reply
    or the answer cannot be matched to its tokens."""
    from localm.debuglog import logger as _dbg
    from localm.inference.logprobs import (
        LogprobAligner, LogprobAlignmentError, chat_logprobs_content)
    if changed:
        _dbg.warning("logprobs: a chat outlet hook changed the reply, so its "
                     "log probabilities are not returned")
        return None
    router = _ReplyRouter(stop, tool_names, gen_kwargs)
    router.cut = cut
    visible = "".join(value for kind, value in router.feed(generated) + router.flush()
                      if kind == "text")
    if not answer:
        return {"content": []}
    if visible != answer:
        _dbg.warning("logprobs: the reply's visible text differs from the text "
                     "its tokens were matched against; no log probabilities")
        return None
    aligner = LogprobAligner()
    aligner.add(records)
    aligner.finish()
    aligner.received(generated)
    try:
        entries = aligner.take(router.text_spans)
    except LogprobAlignmentError as e:
        _dbg.warning("logprobs: the reply text could not be matched to its "
                     "tokens (%s); no log probabilities", e)
        return None
    return {"content": chat_logprobs_content(entries, top_n)}


def _protocol_messages_to_dicts(messages: list[Message]) -> list:
    """Convert Pydantic Message objects to plain dicts for backends. A message's
    ``origin`` marker, when set, is kept as an ``"origin"`` key, and a string
    message's ``user_spans`` as a ``"user_spans"`` key; the last message of the user has
    in ``"learn"`` whether the memory learns by itself now; a message without them
    has no such key."""
    result = []
    for msg in messages:
        if isinstance(msg.content, str):
            spans = getattr(msg, "untrusted_spans", None)
            content = msg.content
            if spans:
                from localm.textguard import GuardedText
                content = GuardedText(content, [tuple(s[:2]) for s in spans
                                                if len(s) >= 2])
            result.append({"role": msg.role, "content": content})
        else:
            parts = []
            for part in msg.content:
                if hasattr(part, "text"):
                    parts.append({"type": "text", "text": part.text})
                elif hasattr(part, "image_url"):
                    parts.append({
                        "type": "image_url",
                        "image_url": {"url": part.image_url.url},
                    })
                elif hasattr(part, "input_audio"):
                    parts.append({
                        "type": "input_audio",
                        "input_audio": {
                            "data": part.input_audio.data,
                            "format": part.input_audio.format,
                        },
                    })
            result.append({"role": msg.role, "content": parts})
        origin = getattr(msg, "origin", None)
        if origin:
            result[-1]["origin"] = origin
        user_spans = getattr(msg, "user_spans", None)
        if user_spans is not None and isinstance(msg.content, str):
            result[-1]["user_spans"] = [list(s) for s in user_spans]
        if getattr(msg, "again", None):
            result[-1]["again"] = True
        if isinstance(getattr(msg, "turns", None), list):
            result[-1]["turns"] = msg.turns[:20]
        if msg.tool_calls:
            result[-1]["tool_calls"] = msg.tool_calls
    from localm.audit import memory_learns
    from localm.inference.protocol import is_user_written
    last = next((m for m in reversed(result) if is_user_written(m)), None)
    if last is not None:
        last["learn"] = memory_learns()
    return result


def run_advertised(app, host: str, port: int, *, mode: str,
                    ssl_certfile: Optional[str] = None,
                    ssl_keyfile: Optional[str] = None,
                    project: Optional[str] = None,
                    isolated: bool = False,
                    log_level: Optional[str] = None) -> None:
    """Advertise *app* in the instance registry and serve it - blocks until
    Ctrl+C.

    This is the shared "advertise, then run_server" tail used by both
    ``serve()`` below (the api-only production path, which also owns the
    ``create_app`` call) and ``localm gui``'s CLI (``plugins/gui/cli.py``),
    which needs the ``app`` object available earlier than this to wire its
    own GUI-only routes/state, so it cannot delegate the ``create_app`` call
    itself here - only this tail was actually duplicated between the two.

    ``mode`` is the instance-registry surface (``"api"`` or ``"full"``).
    ``log_level`` defaults to ``debuglog.uvicorn_log_level()`` when omitted.

    When LOCALM_RESTART_GUI_MOUNTED is set (a restart re-exec'd this process
    from an instance whose GUI had been mounted live), the variable is removed
    from the environment and the GUI is mounted onto *app* once the instance is
    advertised, before serving starts.

    Turns on the Host header guard (``app.state.host_header_guard``,
    ``security.HostHeaderGuard``) and records *ssl_certfile* in
    ``app.state.tls_certfile`` for it. On a loopback bind, also keeps a
    ``LocalDoor`` in ``app.state.local_door``, which the first request for the page
    opens and the end of serving closes.
    """
    from localm import instances, portmux
    from localm.config import home_dir
    from localm.model_manager import prompts_disabled
    # Removed from os.environ before portmux.run_server, whose crash-recovery
    # watchdog inherits os.environ. See
    # test_run_advertised_removes_the_gui_mount_flag_before_serving.
    remount_gui = os.environ.pop(_GUI_MOUNTED_ENV, None) == "1"
    tries = os.environ.pop(_RESTART_TRIES_ENV, "")
    if tries.isdigit() and int(tries) > 1:
        from localm import startnotes
        startnotes.note("restart_tries", f"the restart took {tries} attempts to start",
                        count=int(tries))
    app.state.host_header_guard = True
    app.state.tls_certfile = ssl_certfile
    if _is_loopback_host(host):
        from localm.local_door import LocalDoor, token_for
        app.state.local_door = LocalDoor(port, token_for(app),
                                         "https" if ssl_certfile else "http")
    if log_level is None:
        from localm.debuglog import uvicorn_log_level
        log_level = uvicorn_log_level()
    scheme = "https" if ssl_certfile else "http"

    # No custom Win32 Ctrl+C handler here. Such a handler resolves the loop on
    # the control-handler OS thread, NOT the serving loop (portmux's asyncio.run
    # makes a fresh loop), so loop.stop() never fires while the handler still
    # returns True, eating the event and defeating uvicorn's own SIGINT
    # shutdown. Without one, Ctrl+C flows through uvicorn (KeyboardInterrupt
    # caught in portmux.run_server), kept responsive on Windows by portmux's
    # loop-wakeup.

    # A model added through this server never asks a question on its console.
    with prompts_disabled(), instances.advertise(
            app, home_dir(), host=host, port=port, mode=mode,
            scheme=scheme, project=project, isolated=isolated) as advertised:
        if isolated:
            _announce_isolated(advertised.get("instance_id"))
        try:
            if remount_gui:
                _remount_gui(app)
            # On a TLS bind, also catch a plain-http request on the same port
            # with an https redirect; a plain bind closes a TLS connection opened
            # on its port. In debug mode uvicorn logs at "info" so the console
            # shows requests.
            portmux.run_server(app, host=host, port=port, log_level=log_level,
                               ssl_certfile=ssl_certfile, ssl_keyfile=ssl_keyfile)
        finally:
            # Serving has ended - Ctrl+C, a signal, or an error. Runs the same
            # stop sequence the GUI/tray Stop button runs. Must not exit the
            # process here: the caller's own finally still closes a tray icon
            # and an mDNS advertisement.
            _announce_stopping()
            if getattr(app.state, "local_door", None) is not None:
                app.state.local_door.close()
            _stopping_announced.clear()
            _shutdown_teardown(
                instance_id=getattr(getattr(app, "state", None),
                                    "instance_id", None))


def serve(engine: Engine, host: str = "127.0.0.1", port: int = 8642,
          ssl_certfile: Optional[str] = None,
          ssl_keyfile: Optional[str] = None,
          project: Optional[str] = None,
          isolated: bool = False, *,
          mode: str = "api") -> None:
    """Start the server - blocks until Ctrl+C. The real production startup
    path: both ``localm serve`` and ``localm gui`` end up here, the latter via
    ``run_advertised`` above (it builds ``app`` itself, to attach GUI-only
    routes/state before advertising, then reuses the shared tail).

    The caller resolves *port* up front (``config.pick_port``): the default
    auto-bumps through localm's range, while an explicit ``--port`` is honored or
    refused, never silently relocated. By here it is already a concrete free port
    to bind.

    When ``ssl_certfile`` / ``ssl_keyfile`` are given (built-in TLS), the
    server speaks HTTPS on this port; a plain-HTTP request to it then fails the
    TLS handshake (effectively refused) rather than crossing the network in
    cleartext.

    ``mode`` is the instance-registry surface (``"api"`` or ``"full"``).

    Advertises itself in the instance registry so a future
    launch can discover and attach to it; ``isolated`` keeps it invisible to
    discovery.
    """
    app = create_app(engine, api_landing=True)
    # Record the bind host so routes that depend on it (open-mode seeding,
    # CA download) can reason about loopback vs network binds.
    app.state.bind_host = host
    run_advertised(app, host, port, mode=mode, ssl_certfile=ssl_certfile,
                   ssl_keyfile=ssl_keyfile, project=project, isolated=isolated)

