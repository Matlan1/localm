# SPDX-License-Identifier: AGPL-3.0-or-later
"""
MCP server over stdio - exposes localm to any MCP client.

Protocol: JSON-RPC 2.0, newline-delimited JSON on stdin/stdout (the MCP
stdio transport - the mirror image of plugins/coder/mcp.py, which is the
client side).

CRITICAL INVARIANT: stdout carries ONLY protocol messages. Everything in
this process that would normally print (model loading banners, VRAM info,
rich progress) must go to stderr - see _redirect_consoles_to_stderr().

Tools exposed (always, unless noted):
    chat             - generate a response with a local model
    list_models      - registered model names with type and size (read-only)
    system_stats     - live CPU/RAM/VRAM/GPU load, for judging model/quant fit (read-only)
    search_models    - search HuggingFace for GGUF repos (read-only)
    list_model_files - a repo's GGUF files with quant/size/VRAM-fit (read-only)
    pull_model       - download + register + (optionally) load a GGUF
    setup_embeddings - install the on-device embedding model
    remove_model     - remove a model, deleting its file if under the models dir (destructive)
    run_doctor       - run localm doctor and return the report (read-only)
    list_plugins     - engine plugins and their active state (read-only)
    install_plugin / enable_plugin / disable_plugin - manage engine plugins
    uninstall_plugin - uninstall a plugin (and its data with delete_data) (destructive)
Conditional:
    embed            - embedding vectors (only when the backend can embed)
    run_coder_task   - delegate a coding task to the coder agent and wait for it
    start_coder_task / coder_task_status / cancel_coder_task - the same task
                       in the background, asked about until it ends
                       (all four: coder plugin active, unless --no-coder)
    generate_image   - local image generation through the image plugin's
                       backend (unless --no-images)
    memory_recall    - read the owner's durable chat memory, read-only
                       (memory plugin active, unless --no-memory)
    memory_append    - offer one fact for that memory (also needs --memory-write)

Both memory tools are refused in privacy mode, and memory_append writes an
UNVERIFIED (source "synth") record: a fact contradicting one the user typed
themselves becomes a pending correction for them to review, never an overwrite.

read-only tools carry readOnlyHint; the two destructive tools carry
destructiveHint, so an MCP client can confirm before a destructive call.

The handlers and their schemas live in the ``tools`` subpackage, one module
per tool family; build_tools() composes the families and applies the gates
above.
"""

from __future__ import annotations

import collections
import contextlib
import json
import queue
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable, Optional, overload

from localm import __version__ as _LOCALM_VERSION
from localm.inference.backends.base import LOADING_MODEL_STATUS
from localm.inference.load_lease import LoadBusyError

PROTOCOL_VERSION = "2025-03-26"
SERVER_NAME = "localm"
SERVER_VERSION = _LOCALM_VERSION

# Wall-clock bound on how long a load waits for a resident that is still
# serving a request to free itself before the load is refused as busy. The
# wait runs on the protocol thread, so the whole server is unresponsive for
# its duration.
BUSY_WAIT_SECONDS = 30.0
BUSY_POLL_SECONDS = 1.0

# Longest wait evict_for_embedder makes for the cache lock. Stays below
# BUSY_WAIT_SECONDS, so an evictor whose thread pins an engine gives up before a
# load waiting on that pin does. See test_evict_lock_wait_is_below_busy_wait.
EVICT_LOCK_WAIT_SECONDS = 10.0

class ModelBusyError(RuntimeError):
    """A load was refused because every evictable resident is still serving a
    request past BUSY_WAIT_SECONDS."""


class ModelEvictedError(RuntimeError):
    """An engine fetched from the cache was evicted before a request pinned
    it. Fetching it again from the cache returns a resident engine."""


class ModelLoadSkipped(RuntimeError):
    """A load capability routing chose was refused because the model's last
    load failed and that failure still applies. ``skipped`` is the latch's
    record for the model."""

    def __init__(self, skipped) -> None:
        super().__init__(skipped.describe())
        self.skipped = skipped


def _log(msg: str) -> None:
    """Server-side logging - stderr only, stdout belongs to the protocol."""
    from localm.console import strip_controls
    print(f"[localm-mcp] {strip_controls(str(msg))}", file=sys.stderr, flush=True)


_progress_sink: Optional[Callable[[str], None]] = None
_thread_progress = threading.local()
# The progress sink (``sink``) and cancel event (``cancel``) of the tools/call
# the current thread handles, set on the thread that handles it.
_call_local = threading.local()


@contextlib.contextmanager
def progress_to(sink: Callable[[str], None]):
    """Within the block, ``report_progress`` on this thread calls *sink*
    instead of notifying the client about the tool call being handled."""
    before = getattr(_thread_progress, "sink", None)
    _thread_progress.sink = sink
    try:
        yield
    finally:
        _thread_progress.sink = before


def _current_call_sink() -> Optional[Callable[[str], None]]:
    """The progress sink of the tools/call this thread handles, else the one
    the dispatch thread handles."""
    if hasattr(_call_local, "sink"):
        return _call_local.sink
    return _progress_sink


def call_progress_reporter() -> Callable[[str], None]:
    """``report_progress`` bound to the tools/call this thread handles now, to
    hand to work that runs on other threads. Never raises."""
    sink = _current_call_sink()

    def report(text: str) -> None:
        if sink is None:
            return
        try:
            sink(text)
        except Exception as e:
            _log(f"warning: could not send a progress notification: {e}")
    return report


def report_progress(text: str) -> None:
    """Report *text* (what the tool call being handled is doing) to the
    client as an MCP progress notification, when the call asked for progress.
    No-op otherwise. On a thread inside ``progress_to``, calls that block's
    sink instead. Callable from any thread; never raises."""
    sink = getattr(_thread_progress, "sink", None) or _current_call_sink()
    if sink is None:
        return
    try:
        sink(text)
    except Exception as e:
        _log(f"warning: could not send a progress notification: {e}")


_call_cancel: Optional[threading.Event] = None


def call_cancel_event() -> Optional[threading.Event]:
    """The event set when the client cancels the tool call being handled (an
    MCP ``notifications/cancelled`` for its request id), or None when no call
    is being handled over the stdio transport. Read it on the thread that
    handles the call, at the start of the handler."""
    if hasattr(_call_local, "cancel"):
        return _call_local.cancel
    return _call_cancel


_shutdown_hooks: list[Callable[[], None]] = []


def on_shutdown(hook: Callable[[], None]) -> None:
    """Run *hook* when the stdio server stops, before its engines are unloaded.
    A hook that raises is logged and the others still run."""
    _shutdown_hooks.append(hook)


def _run_shutdown_hooks() -> None:
    while _shutdown_hooks:
        hook = _shutdown_hooks.pop(0)
        try:
            hook()
        except Exception as e:
            _log(f"warning: a shutdown step failed: {e}")


def _redirect_consoles_to_stderr() -> None:
    """
    Re-point every rich Console used during model loading at stderr.
    A single stray print to stdout corrupts the JSON-RPC stream.
    """
    from localm.console import SafeConsole as Console
    err = Console(stderr=True)
    import localm.inference.engine as _engine_mod
    import localm.inference.backends.gguf as _gguf_mod
    import localm.model_manager as _mm_mod
    import localm.inference.backends.llamacpp._sizing as _sizing_mod
    _engine_mod.console = err
    _gguf_mod.console = err
    _mm_mod.console = err
    # _sizing's own module-level console prints the "ctx auto" sizing note
    # during GgufBackend's preflight, BEFORE the model process is even spawned -
    # i.e. still in THIS process.
    _sizing_mod.console = err
    try:
        import localm.inference.backends.llamacpp.llama as _llama_mod
        if hasattr(_llama_mod, "console"):
            _llama_mod.console = err
    except Exception:
        pass


# ---------------------------------------------------------------------------
#  Tool implementations
# ---------------------------------------------------------------------------

class EngineCache:
    """
    Lazy, per-model engine cache. Multi-resident, on the shared policy.

    Models stay loaded ALONGSIDE each other whenever free VRAM provably allows
    it. Both servers ask the same module (``inference.residency``) the same two
    questions - may this load with zero eviction, and if not who is the safe
    victim.

    Stacking needs a fresh, measurable reading that clears the requirement plus
    headroom with no split shortfall. On a box that cannot measure VRAM, on an
    inconclusive probe, or for a model whose footprint cannot be read, this
    falls back to single-resident behaviour (evict, wait for the free to land,
    then load). A wrong PERMIT here is a native OOM or a driver hang, not a tidy
    error.
    """

    def __init__(self, default_model: Optional[str] = None,
                 engine_factory: Optional[Callable] = None,
                 share_loaded: bool = False) -> None:
        self.default_model = default_model
        # Display name -> engine, plus usage order (least-recently-used FIRST,
        # MRU last).
        self._engines: dict[str, Any] = {}
        self._lru: list = []
        # Injection point for tests - real factory builds a localm Engine
        self._factory = engine_factory or self._build_engine
        # When True, get_chat() answers with a model another localm instance on
        # this machine already has loaded instead of loading a second copy.
        self.share_loaded = bool(share_loaded)
        # Display name -> a client for another instance's loaded copy.
        self._peers: dict[str, Any] = {}
        # Display name -> (endpoint, credential) that copy was verified with.
        self._peer_targets: dict[str, tuple] = {}
        # Held by every method that reads or changes the engines and peers to
        # pick or load one, on the protocol thread and on a coder run's worker
        # thread alike. Never acquired while holding a generation lock
        # (generation_lock), Engine's load lock or the residency pin lock,
        # except by evict_for_embedder: the embedder's pre-load swap calls it
        # holding neither embedder._LOCK nor the load lock, but possibly a
        # generation lock (the embed tool), so it waits at most
        # EVICT_LOCK_WAIT_SECONDS. Nothing holding this lock acquires a
        # generation lock.
        self._lock = threading.RLock()
        # Created on first use by routing_latch().
        self._latch = None
        # GPU load lease keys get() took while a _load_scope() is open, and the
        # depth of open scopes. Both guarded by _lock.
        self._scope_lease: list = []
        self._scope_depth = 0
        # Resident models capability routing loaded, not ones a request named.
        # A routed load unloads only models in this set. Guarded by _lock.
        self._routing_loaded: set = set()
        # Models get() must not evict for the load in progress. Guarded by _lock.
        self._protect: frozenset = frozenset()

    @contextlib.contextmanager
    def _load_scope(self):
        """Keep every GPU load lease ``get()`` takes inside the block until the
        block ends, so admission and the load that follows it are one hold.
        Caller must hold ``_lock``."""
        self._scope_depth += 1
        try:
            yield
        finally:
            self._scope_depth -= 1
            if self._scope_depth == 0 and self._scope_lease:
                from localm.inference import load_lease
                keys, self._scope_lease = self._scope_lease, []
                load_lease.release(keys)

    @contextlib.contextmanager
    def _admission_lease(self, name: str):
        """Hold the GPU load lease (``localm.inference.load_lease``) while
        *name* is admitted; inside a ``_load_scope()`` it is kept until that
        scope ends. Raises ``LoadBusyError`` past
        ``load_lease.LOAD_WAIT_TIMEOUT_S``. Caller must hold ``_lock``."""
        from localm.inference import load_lease
        keys = load_lease.acquire(load_lease.lease_keys(), purpose=f"loading {name}")
        try:
            yield
        finally:
            if self._scope_depth > 0:
                self._scope_lease.extend(keys)
            else:
                load_lease.release(keys)

    def routing_latch(self):
        """The ``RoutingLatch`` recording which of this server's models failed
        to load; ``route()`` leaves the ones it holds out of its candidates."""
        with self._lock:
            if self._latch is None:
                from localm.inference.routing_latch import RoutingLatch
                self._latch = RoutingLatch()
            return self._latch

    # ---- back-compat views over the multi-resident state -------------------
    # _engine and _loaded_name read the most-recently-used resident.

    @property
    def _engine(self):
        return self._engines.get(self._lru[-1]) if self._lru else None

    @property
    def _loaded_name(self) -> Optional[str]:
        return self._lru[-1] if self._lru else None

    @property
    def resident(self) -> list:
        """Resident display names, least-recently-used first."""
        return list(self._lru)

    @staticmethod
    def pin(engine) -> None:
        """Count one in-flight request on *engine*. A pinned engine
        (``active_requests > 0``) is never chosen as an eviction victim.

        Raises ModelEvictedError, with nothing pinned, when *engine* was
        evicted (``unloading``) before the pin landed; the check and the pin
        are one operation against ``begin_unload``."""
        from localm.inference.residency import try_pin_engine
        if not try_pin_engine(engine):
            name = getattr(engine, "display_name", None) or "the model"
            raise ModelEvictedError(
                f"{name} was unloaded to free VRAM before this request "
                "started; retry the request")

    @staticmethod
    def unpin(engine) -> None:
        """Release one pin taken by ``pin``."""
        from localm.inference.residency import unpin_engine
        unpin_engine(engine)

    def generation_lock(self, engine):
        """The lock that serialises generations on *engine*: one per engine
        object, shared by every request and coder run that drives it."""
        from localm.plugins.coder.backends.shared_engine import engine_lock
        return engine_lock(engine)

    @contextlib.contextmanager
    def serving(self, engine):
        """Hold *engine* for one generation: pinned against eviction, and
        the only generation running on it. Waits for an in-flight generation
        on the same engine to finish first."""
        self.pin(engine)
        try:
            with self.generation_lock(engine):
                yield engine
        finally:
            self.unpin(engine)

    def is_resident(self, name: str, engine) -> bool:
        """True while *engine* is the cache's resident for *name*."""
        return self._engines.get(name) is engine

    def _operator_supplied(self, model_name) -> bool:
        """True only for the model the OPERATOR named when starting this server.

        ``default_model`` comes from the ``--model`` flag / the LOCALM_MODEL
        environment variable, so a filesystem path is legitimate there. Every
        OTHER name arrives in a tool call from the MCP client and is treated as
        hostile input: it must be a registered one."""
        return bool(model_name) and model_name == self.default_model

    def _build_engine(self, model_name: str):
        from localm.inference.engine import Engine
        from localm.model_manager import get_model_info, unregistered_model_error
        from localm.model_manager.registry import get_operator_model_info
        # Gated here as well as in resolve_model: _build_engine is also
        # reachable directly, so the gate must not depend on having come
        # through resolve_model.
        if self._operator_supplied(model_name):
            info = get_operator_model_info(self.default_model)
        else:
            bad = unregistered_model_error(model_name)
            if bad:
                raise ValueError(bad)
            info = get_model_info(model_name)
        if info is None:
            raise ValueError(f"Model not found: {model_name!r}. "
                             f"Run 'localm list' to see registered models.")
        path, _hint = info
        return Engine(str(path), display_name=model_name,
                      mmproj_path=self._model_mmproj(model_name))

    def _model_mmproj(self, model_name: str) -> Optional[str]:
        """The projector a load of *model_name* attaches: the operator's own
        model's recorded one for the operator-supplied model, else the
        registered model's (``get_model_mmproj``); None when it has none."""
        from localm.model_manager import get_model_mmproj
        from localm.model_manager.registry import get_operator_model_mmproj
        default = self.default_model
        if default is not None and self._operator_supplied(model_name):
            return get_operator_model_mmproj(default)
        return get_model_mmproj(model_name)

    def resolve_model(self, requested: Optional[str]) -> str:
        # A client-supplied name must be a registered one; the operator's own
        # --model default is exempt (see _operator_supplied).
        if requested and not self._operator_supplied(requested):
            from localm.model_manager import unregistered_model_error
            bad = unregistered_model_error(requested)
            if bad:
                raise ValueError(bad)
        name = requested or self.default_model
        if name:
            return name
        from localm.config import load_registry
        from localm.model_manager import auto_chat_candidates
        reg = load_registry()
        if not reg:
            raise ValueError("No models registered. Run 'localm pull <name>' first.")
        # Auto-pick the first chat-eligible model (speech-to-text models last); a
        # type='unknown' model is never auto-loaded (it stays usable when named
        # explicitly via --model / a request).
        name = next(iter(auto_chat_candidates(reg)), None)
        if name is None:
            raise ValueError(
                "No chat model registered (all registered models are type 'unknown'). "
                "Name one explicitly, or set a model's type with 'localm set-type'.")
        return name

    def route(self, requested: Optional[str], messages: list, *,
              required: tuple = (), pinned: Optional[bool] = None):
        """The capability-routing decision for a request with *messages*,
        without loading anything: which model should answer it.

        A model the client named is pinned unless *pinned* says otherwise;
        the server's default model is not. A request that needs something the
        model it would use lacks (an image, structured tool calls, a longer
        conversation than it was trained for) resolves to an installed model
        that has it. A model whose last load failed is left out of the
        candidates while ``routing_latch()`` holds it, unless another
        instance's copy of it is in use. The latch is read only once the
        request has a gap and is not pinned. Raises ValueError for a name that
        is not registered."""
        from localm.inference import capability_routing as cr
        from localm.model_manager import capabilities as caps
        current = self.resolve_model(requested)
        pinned = bool(requested) if pinned is None else bool(pinned)
        needs = cr.request_needs(messages or [], required=required)
        known = {}
        with self._lock:
            eng = self._engines.get(current)
            peers = set(self._peers)
            resident = list(self._lru) + list(peers)
        if eng is not None and getattr(eng, "loaded", False):
            if getattr(eng, "supports_images", False) is True:
                known[caps.VISION] = True
            if getattr(eng, "supports_audio", False) is True:
                known[caps.AUDIO] = True

        def skip_set():
            return {n: s for n, s in self.routing_latch().skipped().items()
                    if n not in peers}

        return cr.plan_route(current, needs, pinned=pinned, resident=resident,
                             fit=self._fit_assessor(peers), current_known=known,
                             skip=skip_set, mode=cr.configured_mode())

    def _residents_for_routing(self, exclude: str = "") -> dict:
        """This server's loaded models as ``routing_fit.Resident`` records."""
        from localm.config import load_config
        from localm.inference import http_server as hs
        from localm.inference import residency, routing_fit
        pinned = residency.pinned_model_names(load_config())
        with self._lock:
            engines = [(n, e) for n, e in self._engines.items()
                       if n != exclude and getattr(e, "loaded", False)]
            routed = set(self._routing_loaded)
        return {n: routing_fit.Resident(
                    name=n, hold=hs._resident_vram_hold(e), user_chosen=n not in routed,
                    evictable=n not in pinned and getattr(e, "unloading", False) is not True)
                for n, e in engines}

    def _fit_assessor(self, peers):
        """The ``fit`` argument of ``plan_route`` for this server: each candidate
        sized against a fresh GPU and RAM reading and this server's residents."""
        def assess(names):
            from localm.config import load_config
            from localm.inference import http_server as hs
            from localm.inference import routing_fit, switch_admission
            from localm.inference.backends.llamacpp._sizing import ram_reading
            ram_total, ram_available = ram_reading()

            def build(name):
                with self._lock:
                    own = self._engines.get(name)
                return own if own is not None else self._factory(name)
            return routing_fit.assess(
                names, residents=self._residents_for_routing(), build=build,
                reading=hs.routing_vram_reading(), ram_available=ram_available,
                ram_total=ram_total,
                unload_policy=switch_admission.unload_policy(load_config()), peers=peers)
        return assess

    def _refuse_if_routing_must_ask(self, name: str, engine) -> None:
        """Raise ``RouteRefused`` when loading *engine* as *name* into the state
        room-making left, unloading nothing more, would need the user's yes.
        Caller holds ``_lock``."""
        if self.is_peer(engine) or getattr(engine, "loaded", False) is True:
            return
        from localm.inference import http_server as hs
        from localm.inference import routing_fit
        from localm.inference.backends.llamacpp._sizing import ram_reading
        ram_total, ram_available = ram_reading()
        fit = routing_fit.assess(
            [name], residents={}, build=lambda _n: engine,
            reading=hs.routing_vram_reading(), ram_available=ram_available,
            ram_total=ram_total, unload_policy=routing_fit.UNLOAD_NEVER)[name]
        if fit.needs_ask:
            raise hs.RouteRefused(name, fit)

    def get_chat(self, name: str):
        """The engine to answer a chat with model *name*: this server's own
        copy when it has one loaded; otherwise, when ``share_loaded``, another
        localm instance's already-loaded copy if one is available; else this
        server's own (see get)."""
        with self._lock:
            own = self._engines.get(name)
            own_loaded = (own is not None and getattr(own, "loaded", False) is True
                          and getattr(own, "unloading", False) is not True)
            if self.share_loaded and not own_loaded:
                peer = self._peers.get(name) or self._peer_engine(name)
                if peer is not None:
                    return peer
            return self.get(name)

    def is_peer(self, engine) -> bool:
        """True when *engine* is another instance's copy, not one loaded here."""
        return any(e is engine for e in list(self._peers.values()))

    def drop_peer(self, name: str) -> None:
        """Stop using another instance's copy of *name*, e.g. after it stopped
        answering; the next get_chat() looks again or loads it here."""
        with self._lock:
            self._peers.pop(name, None)
            self._peer_targets.pop(name, None)

    def get_loaded_chat(self, name: str, *, skip_if_latched: bool = False,
                        routed: bool = False, named: bool = False):
        """get_chat() with the model ready to answer. Another instance's copy
        found by an earlier call is used only while that instance still
        answers and accepts the credential it was verified with; otherwise it
        is dropped, and another instance's copy is looked for or the model is
        loaded here. This server's own engine is loaded before it is returned;
        one that fails to load is removed from the cache and the load error
        raised.

        With *skip_if_latched* (a model capability routing chose, not one the
        request named), a model that is neither loaded here nor another
        instance's copy in use is not loaded while ``routing_latch()`` holds
        it: ModelLoadSkipped is raised before anything is evicted. The latch
        is read under the cache lock, after the route was planned.

        With *routed* only models capability routing loaded may be evicted to
        make room, and when the load would need the user's yes (``Fit.needs_ask``)
        ``RouteRefused`` is raised before it starts; a model loaded that way is
        remembered as routing-loaded. With *named* (the request named the
        model) it no longer is."""
        with self._lock, self._load_scope():
            if named:
                self._routing_loaded.discard(name)
            if name in self._peers and not self._peer_still_answers(name):
                self.drop_peer(name)
            if skip_if_latched:
                self._refuse_if_latched(name)
            guarded = routed
            was_loaded = getattr(self._engines.get(name), "loaded", False) is True
            if guarded:
                self._protect = frozenset(n for n in self._engines
                                          if n != name and n not in self._routing_loaded)
            try:
                engine = self.get_chat(name)
            finally:
                self._protect = frozenset()
            if guarded:
                try:
                    self._refuse_if_routing_must_ask(name, engine)
                except Exception:
                    if not was_loaded and not self.is_peer(engine):
                        self._discard(name, engine)
                    raise
            engine = self._loaded(name, engine)
            if routed and not was_loaded and not self.is_peer(engine):
                self._routing_loaded.add(name)
            return engine

    def _refuse_if_latched(self, name: str) -> None:
        """Raise ModelLoadSkipped when *name* would have to be loaded here and
        ``routing_latch()`` holds it. Caller must hold ``_lock``."""
        own = self._engines.get(name)
        if (own is not None and getattr(own, "loaded", False) is True
                and getattr(own, "unloading", False) is not True):
            return
        if name in self._peers:
            return
        latched = self.routing_latch().skipped([name])
        if name in latched:
            raise ModelLoadSkipped(latched[name])

    def get_loaded(self, name: str):
        """This server's own engine for *name* (see get), loaded before it is
        returned; one that fails to load is removed from the cache and the
        load error raised."""
        with self._lock, self._load_scope():
            return self._loaded(name, self.get(name))

    def load_here_instead_of(self, name: str, peer):
        """This server's own engine for *name*, loaded and pinned (release it
        with unpin()), in place of *peer*, another instance's copy that can no
        longer be used; *peer* is dropped. Raises what building or loading the
        engine raised."""
        with self._lock:
            if self._peers.get(name) is peer:
                self.drop_peer(name)
            engine = self.get_loaded(name)
            self.pin(engine)
            return engine

    def _loaded(self, name: str, engine):
        """*engine*, the cache's engine for *name*, ready to answer: another
        instance's copy as it is, this server's own after ``load()``. An
        engine that fails to load is removed from the cache, recorded in
        ``routing_latch()`` (a cancelled load is not) and the load error
        raised."""
        if self.is_peer(engine) or getattr(engine, "loaded", False) is True:
            return engine
        from localm.inference.backends.base import ModelLoadCancelled
        latch = self.routing_latch()
        fingerprint = latch.fingerprint(name)
        report_progress(LOADING_MODEL_STATUS)
        try:
            engine.load()
        except ModelLoadCancelled:
            self._discard(name, engine)
            raise
        except LoadBusyError:
            raise
        except Exception as e:
            latch.record_failure(
                name, e if isinstance(e, RuntimeError) else f"{type(e).__name__}: {e}",
                fingerprint=fingerprint)
            self._discard(name, engine)
            raise
        latch.record_success(name)
        return engine

    def _peer_still_answers(self, name: str) -> bool:
        """True while the instance behind the cached copy of *name* answers,
        accepts the credential that copy was verified with, and confirms it
        records a chat no more than ``peer_routing.chat_route_mode()`` allows.
        A failed check is logged."""
        target, token = self._peer_targets.get(name, (None, None))
        if target is None:
            _log(f"not using the cached copy of {name}: no endpoint is recorded for it")
            return False
        from localm import peer_routing
        mode = peer_routing.chat_route_mode()
        try:
            peer_routing.verify_peer_credential(target, token)
            peer_routing.ensure_peer_keeps_mode(target, token, mode)
        except Exception as e:
            _log(f"not using {name} loaded by the localm instance on port "
                 f"{target.get('port')} any more: {e}")
            return False
        eng = self._peers.get(name)
        if eng is not None:
            # Later requests through the cached copy name the mode checked now.
            eng._session_mode = mode.value
        return True

    def _discard(self, name: str, engine) -> None:
        """Remove *engine*, the cache's engine for *name* whose load failed,
        and release whatever the failed load left behind."""
        if self._engines.get(name) is engine:
            self._engines.pop(name, None)
            if name in self._lru:
                self._lru.remove(name)
        try:
            engine.unload()
        except Exception as e:
            _log(f"warning: failed to release {name} after its load failed: {e}")

    def _peer_engine(self, name: str):
        """A client for another localm instance on this machine that has
        *name* loaded (matched by model file), or None.

        An instance of this same install is reached at the address in this
        install's own instance file and authenticated with this install's
        credential; an entry claiming such an instance at any other port is
        not used. Any other instance is used only when it needs no credential
        (open mode). Either is used only when it confirms it records a chat no
        more than ``peer_routing.chat_route_mode()`` allows, and every request
        to it names that mode. Best-effort: a failed lookup is logged and
        answers None."""
        try:
            from localm import instances, peer_routing
            from localm.auth import resolve_bearer_token
            from localm.bindhost import self_connect_host
            from localm.config import home_dir, load_registry
            from localm.inference.http_engine import HttpEngine
            reg = load_registry()
            canonical, aliases = peer_routing.registry_name_and_aliases(reg, name)
            peer = peer_routing.find_offer(
                canonical, aliases,
                identity=peer_routing.local_identity(reg, canonical))
            if peer is None:
                return None
            own = {str(e.get("instance_id")): e for e in instances.list_entries(home_dir())}
            same_install = own.get(str(peer.get("instance_id")))
            token = None
            target = peer
            if same_install is not None:
                if str(same_install.get("port")) != str(peer.get("port")):
                    _log(f"not using {name}: the running-instance lookup names this "
                         f"install's instance {peer.get('instance_id')} at port "
                         f"{peer.get('port')}, but it serves port "
                         f"{same_install.get('port')}")
                    return None
                target = {**peer,
                          "host": self_connect_host(same_install.get("host")),
                          "port": same_install.get("port"),
                          "scheme": same_install.get("scheme") or "http"}
                token = resolve_bearer_token(same_install.get("token"))
            mode = peer_routing.chat_route_mode()
            try:
                peer_routing.verify_peer_credential(target, token)
                peer_routing.ensure_peer_keeps_mode(target, token, mode)
            except Exception as e:
                _log(f"not using {name} loaded by the localm instance on port "
                     f"{target.get('port')}: {e}")
                return None
            route = peer_routing.PeerRoute(
                model=name, instance_id=str(target.get("instance_id")),
                host=target.get("host"), port=int(target.get("port")),
                scheme=target.get("scheme") or "http", api_key=token or "")
            base = peer_routing._peer_url(route, "/v1")
            eng = HttpEngine(base, token=token,
                             model=peer.get("matched_model") or name,
                             display_name=name, pin_model=True,
                             session_mode=mode.value)
            eng.active_requests = 0
            eng.unloading = False
            self._peers[name] = eng
            self._peer_targets[name] = (target, token)
            _log(f"using {name} already loaded by the localm instance on port "
                 f"{target.get('port')} (no second copy loaded)")
            return eng
        except Exception as e:
            _log(f"warning: looking for another instance with {name} loaded "
                 f"failed: {e}")
            return None

    def get(self, requested: Optional[str]):
        name = self.resolve_model(requested)
        with self._lock:
            engine = self._engines.get(name)
            if engine is not None:
                if (getattr(engine, "loaded", True)
                        and getattr(engine, "unloading", False) is not True):
                    self._touch(name)      # already resident: never evict to reuse
                    return engine
                # Resident but NOT loaded, so it holds no VRAM yet and the
                # free-VRAM probe cannot see it. Run the gate, then hand back the
                # SAME object so the pulled engine is reused rather than silently
                # replaced.
                report_progress(LOADING_MODEL_STATUS)
                with self._admission_lease(name):
                    self._make_room_for(name)
                self._touch(name)
                return engine
            report_progress(LOADING_MODEL_STATUS)
            with self._admission_lease(name):
                self._make_room_for(name)
                _log(f"loading model {name}")
                engine = self._factory(name)
            self._engines[name] = engine
            self._touch(name)
            return engine

    def _touch(self, name: str) -> None:
        """Mark ``name`` most-recently-used."""
        if name in self._lru:
            self._lru.remove(name)
        self._lru.append(name)

    def _model_required_bytes(self, name: str) -> Optional[int]:
        """
        VRAM ``name`` is expected to occupy once loaded, or None when that
        cannot be determined (unregistered model, unreadable path).

        None is not "zero": it means the fit cannot be PROVEN, which sends the
        caller down the single-resident path. Never let an unknown read as room.
        """
        from localm.inference.residency import (
            model_footprint_bytes, required_vram_bytes)
        try:
            from localm.model_manager import get_model_info
            from localm.model_manager.registry import get_operator_model_info
            # Operator-supplied default may be a path; a client name may not,
            # and returns None here.
            info = (get_operator_model_info(self.default_model)
                    if self._operator_supplied(name) else get_model_info(name))
            if info is None:
                return None
            path, _hint = info
            return required_vram_bytes(model_footprint_bytes(path))
        except Exception as e:
            # Falls back to single-resident; logged so the degradation is
            # traceable rather than invisible.
            from localm.debuglog import logger
            logger.debug("mcp: could not size %s, assuming it needs the card "
                         "to itself: %s", name, e)
            return None

    def _backend_need_bytes(self, name: str) -> Optional[int]:
        """Free VRAM a GGUF load of ``name`` needs for every layer to go on the
        GPU, as the backend sizes it (``full_offload_vram_bytes``) with the
        projector the load attaches (``_model_mmproj``), or None when
        that is not known: an unregistered model, a backend that does not size
        its layers, or a sizing failure (logged at debug)."""
        try:
            from localm.inference.engine import create_backend
            from localm.model_manager import get_model_info
            from localm.model_manager.registry import get_operator_model_info
            info = (get_operator_model_info(self.default_model)
                    if self._operator_supplied(name) else get_model_info(name))
            if info is None:
                return None
            backend = create_backend(str(info[0]), mmproj_path=self._model_mmproj(name))
            size = getattr(backend, "full_offload_vram_bytes", None)
            return size() if callable(size) else None
        except Exception as e:
            from localm.debuglog import logger
            logger.debug("mcp: could not size a full GPU offload of %s, using "
                         "the whole-model estimate: %s", name, e)
            return None

    def _fits_alongside(self, name: str, required: Optional[int]) -> bool:
        """True when ``name`` may load with NO eviction, next to the residents:
        free VRAM covers a GGUF load's own full-offload need
        (``_backend_need_bytes``, compute overhead included), or, when that is
        not known or the model is not a GGUF, the larger of ``required`` plus
        headroom and that need."""
        if required is None:
            return False
        from localm import discover
        from localm.discover import gpu_split_shortfall, vram_capacity
        from localm.inference.residency import (
            DEFAULT_HEADROOM_BYTES, fits_alongside_residents)
        try:
            # The same deadline the HTTP server's gate uses: the probe must be
            # able to wait out a cold ROCm/CUDA init, since a timed-out probe
            # reads as "unmeasurable" and drops to single-resident. No executor
            # hop, unlike http_server: this process is synchronous, so there is
            # no event loop for the probe to stall.
            v_info, probe_status = vram_capacity(
                return_status=True, deadline=discover._GPU_PROBE_CLI_DEADLINE,
                wait_for_inflight=True, llama=self._is_gguf(name))
            probe_ok = probe_status == discover.GPU_PROBE_OK
            shortfall = []
            if probe_ok and self._is_gguf(name):
                # Aggregate free can clear the bar while one device of a
                # configured split is short - see gpu_split_shortfall.
                shortfall = gpu_split_shortfall(required + DEFAULT_HEADROOM_BYTES)
            # PROCESS-scoped readings are blind to every OTHER resident model
            # (each lives in its own isolated worker subprocess), so they can
            # only over-report free space and are never trusted for the PERMIT
            # decision.
            backend_need = self._backend_need_bytes(name)
            if backend_need and self._is_gguf(name):
                needed = backend_need
            else:
                needed = max(required + DEFAULT_HEADROOM_BYTES, backend_need or 0)
            return fits_alongside_residents(
                free_vram=v_info.get("free"), vram_required=needed, headroom=0,
                probe_ok=probe_ok, shortfall=shortfall,
                is_process_scoped=(
                    v_info.get("free_scope") == discover.FREE_SCOPE_PROCESS))
        except Exception as e:
            # A failed probe must not be read as headroom.
            _log(f"warning: VRAM probe failed ({e}) - loading {name} "
                 f"single-resident")
            return False

    def _is_gguf(self, name: str) -> bool:
        try:
            from localm.inference.engine import _is_gguf
            from localm.model_manager import get_model_info
            from localm.model_manager.registry import get_operator_model_info
            # Tells the operator's own --model path from a client-supplied name.
            info = (get_operator_model_info(self.default_model)
                    if self._operator_supplied(name) else get_model_info(name))
            return bool(info) and _is_gguf(info[0])
        except Exception:
            # Fail CLOSED: this only decides whether to run the per-device split
            # check, a REFUSE-direction guard, so "unknown" must mean RUN it,
            # not skip it. gpu_split_shortfall returns [] when no split
            # resolves.
            return True

    def _make_room_for(self, name: str) -> None:
        """
        Evict resident peers until ``name`` fits, or until none can be freed.

        Returns as soon as the model may load alongside what is already there,
        which on a measurable box with headroom is immediately and with zero
        eviction. A peer that is still serving a request is waited for, bounded
        by BUSY_WAIT_SECONDS of wall clock (the VRAM probe's own cost counts);
        past the bound the load is refused with ModelBusyError rather than
        stacked on top of the busy peer.

        The shared embedder, reranker and speech model count as residents
        (``residency.shared_residents``): when the model does not fit and no
        idle chat model is left to evict, an idle one of them is released
        (``residency.pick_shared_eviction_victim``), at most once each per
        call, before the cache waits for a busy chat model or loads anyway.
        With no chat model resident, the VRAM check runs only while one of
        them is loaded.
        """
        from localm.config import load_config
        from localm.inference import residency
        cfg = load_config()
        cap = residency.resident_cap(cfg)
        pinned = residency.pinned_model_names(cfg) | self._protect
        required = self._model_required_bytes(name)
        started = time.monotonic()
        waited = 0.0
        announced = False
        vram_ok = None
        # The resident set only changes through _evict, so the probe is taken
        # once per change, never once per poll of a busy peer.
        probe_pending = True
        shared_tried: set = set()
        while self._lru or self._shared_to_try(shared_tried):
            over_cap = residency.exceeds_resident_cap(self._lru, name, cap)
            # Only probe when the cap is satisfied: being over cap already means
            # room is needed regardless of what VRAM says. vram_ok stays None to
            # record that no pass measured, which the message below relies on
            # so it never reports a shortfall nobody observed.
            if not over_cap and probe_pending:
                vram_ok = self._fits_alongside(name, required)
                probe_pending = False
            if not over_cap and vram_ok:
                return
            victim = residency.pick_eviction_victim(
                self._lru, self._engines, requested=name, pinned=pinned)
            if victim is None and not over_cap:
                shared = residency.pick_shared_eviction_victim(
                    self._shared_to_try(shared_tried))
                if shared is not None:
                    shared_tried.add(shared.kind)
                    if residency.evict_shared_resident(shared):
                        _log(f"released the idle {shared.kind} to make room for {name}")
                        probe_pending = True
                    continue
            if victim is None and not self._lru:
                return
            if victim is None:
                busy = [n for n in self._lru
                        if n != name and n not in pinned
                        and residency.is_serving(self._engines.get(n))]
                waited = time.monotonic() - started
                if busy and waited < BUSY_WAIT_SECONDS:
                    from localm.inference.protocol import WAITING_FOR_MODEL_STATUS
                    report_progress(WAITING_FOR_MODEL_STATUS)
                    if not announced:
                        announced = True
                        _log(f"waiting for {busy} to finish serving before "
                             f"making room for {name}")
                    time.sleep(BUSY_POLL_SECONDS)
                    continue
                if busy:
                    raise ModelBusyError(
                        f"cannot load {name}: {', '.join(busy)} is still serving "
                        f"a request after {waited:.0f}s and no other resident "
                        f"model can be evicted. Retry once it finishes.")
                # Nothing evictable and nothing busy: every remaining peer is
                # pinned by configuration.
                # Load anyway and SAY the policy was missed, rather than
                # pretending it held.
                reasons = []
                if over_cap:
                    reasons.append("the resident cap")
                if vram_ok is False:
                    # _fits_alongside short-circuits to False WITHOUT probing
                    # when the model cannot be sized, so naming the free-VRAM
                    # check there would report a measurement never taken.
                    reasons.append("the free-VRAM check" if required is not None
                                   else "an unsizeable model")
                _log(f"warning: {' and '.join(reasons)} wanted room for {name} "
                     f"but no resident model could be evicted "
                     f"(resident={self._lru}, pinned={sorted(pinned)}) - "
                     f"loading it anyway")
                return
            if self._evict(victim, loading=name):
                probe_pending = True

    @staticmethod
    def _shared_to_try(tried: set) -> list:
        """The loaded shared residents (``residency.shared_residents``) whose
        kind is not in *tried*."""
        from localm.inference import residency
        return [r for r in residency.shared_residents() if r.kind not in tried]

    def _evict(self, victim: str, *, loading: str) -> bool:
        """Unload ``victim`` and wait for its VRAM to actually come back.

        Returns False, with nothing changed, when a request pinned the victim
        between its selection and this call; the residency mark
        (``begin_unload``) and that pin are decided under one lock, so an
        evicted engine can never be claimed for a generation again."""
        from localm.inference.residency import begin_unload
        engine = self._engines.get(victim)
        if engine is None:
            if victim in self._lru:
                self._lru.remove(victim)
            return True
        if not begin_unload(engine):
            return False
        self._engines.pop(victim, None)
        self._routing_loaded.discard(victim)
        if victim in self._lru:
            self._lru.remove(victim)
        _log(f"evicting {victim} to make room for {loading}")
        from localm.vram import _live_free_vram_bytes, _vram_free_reading
        # SEED the wait with the reading even when the probe was not fresh, and
        # poll with the live-only reader, NOT the other way round: for the
        # 'before' SEED, None means "do not wait at all" (wait_for_vram_release
        # short-circuits on before_bytes=None), while for the 'after' POLL None
        # means "cannot verify". Freshness is carried separately, for the
        # REPORT, not the wait. scope is folded into the verdict below, not just
        # the report: a process-scoped reading (blind to the model in its
        # isolated worker) CANNOT observe the free rising after unload.
        before_free, before_fresh, before_scope = _vram_free_reading()
        try:
            engine.unload()
        except Exception as e:
            # Unload is best-effort (we still load the new model), but a
            # cleanup failure must be visible, not silently swallowed.
            _log(f"warning: failed to unload {victim}: {e}")
        # The native unload's VRAM free is asynchronous - loading the next model
        # before it lands can exceed total VRAM and hang the GPU driver.
        # before_free is None only when VRAM is not measurable AT ALL (a
        # CPU-only box), in which case there is nothing to wait for and this is
        # a no-op.
        from localm.discover import FREE_SCOPE_DEVICE
        from localm.vram import wait_for_vram_release
        released, _final = wait_for_vram_release(
            _live_free_vram_bytes, before_bytes=before_free)
        backable = before_fresh and before_scope == FREE_SCOPE_DEVICE
        if released is False and backable:
            # Fresh AND device-global on both ends: "did not rise" is a claim
            # that can be backed. A process-scoped reading cannot see the
            # model's VRAM in its isolated worker and falls to the branch below.
            _log(f"warning: VRAM free did not rise after unloading "
                 f"{victim} within the timeout - loading {loading} anyway")
        elif before_free is not None and (released is None or not backable):
            # Either end came off a timed-out/busy probe, OR the reading is
            # process-scoped (blind to the worker's VRAM), so whether the free
            # landed is unknown. Say that rather than the "did not rise" claim
            # above. The wait still ran; only the verdict is withheld.
            _log(f"warning: could not confirm the VRAM free after unloading "
                 f"{victim} (no live GPU reading) - loading "
                 f"{loading} anyway")
        return True

    def evict_for_embedder(self, timeout_s: float) -> str:
        """Unload every loaded resident engine that is neither serving a request
        nor pinned by configuration, waiting for each one's VRAM to come back,
        so the shared embedder loads with that room. Never waits for a serving
        engine. Another instance's copy (a peer) holds no VRAM here and is left
        alone.

        Returns "unloaded" when at least one engine was unloaded; otherwise
        "in_use" when a loaded resident is serving a request, "pinned" when a
        loaded resident is pinned by configuration, "already_unloaded" when no
        loaded engine is resident, and "error" when this cache's lock was not
        acquired within the smaller of *timeout_s* and
        ``EVICT_LOCK_WAIT_SECONDS``.

        Registered with ``vram.register_embedder_evictor`` by ``serve_stdio``.
        Caller must hold neither ``embedder._LOCK`` nor Engine's load lock."""
        from localm.config import load_config
        from localm.inference import residency
        wait = max(0.0, min(timeout_s, EVICT_LOCK_WAIT_SECONDS))
        if not self._lock.acquire(timeout=wait):
            _log("warning: could not free VRAM for the embedding model: the "
                 f"model cache stayed busy for {wait:.0f}s")
            return "error"
        try:
            pinned = residency.pinned_model_names(load_config())
            unloaded = False
            tried: set = set()
            while True:
                candidates = [n for n in self._lru if n not in tried
                              and getattr(self._engines.get(n), "loaded", True)]
                victim = residency.pick_eviction_victim(
                    candidates, self._engines, pinned=pinned)
                if victim is None:
                    break
                tried.add(victim)
                if self._evict(victim, loading="the embedding model"):
                    unloaded = True
            if unloaded:
                return "unloaded"
            loaded = [n for n in self._lru
                      if n in self._engines
                      and getattr(self._engines[n], "loaded", True)]
            if any(residency.is_serving(self._engines[n]) for n in loaded):
                return "in_use"
            if any(n in pinned for n in loaded):
                return "pinned"
            return "already_unloaded"
        finally:
            self._lock.release()

    def unload_all(self) -> None:
        """Free every resident engine (shutdown). N resident means N to free."""
        with self._lock:
            for name in list(self._lru):
                engine = self._engines.pop(name, None)
                self._lru.remove(name)
                if engine is None:
                    continue
                try:
                    engine.unload()
                except Exception as e:
                    # Process teardown, so nothing downstream can act on this,
                    # but a native free that failed leaves VRAM pinned after
                    # exit. stderr only; stdout belongs to the protocol.
                    _log(f"warning: failed to unload {name} at shutdown: {e}")


def _text_result(text: str, is_error: bool = False) -> dict:
    return {"content": [{"type": "text", "text": text}], "isError": is_error}


class BadArgument(ValueError):
    """A tool argument has the wrong type; the message names the argument."""


def _json_type(value) -> str:
    """*value* described by its JSON type: ``null``, ``a string "..."`` (cut to
    40 characters), ``a number 1``, ``an array`` or ``an object``."""
    if value is None:
        return "null"
    if isinstance(value, str):
        return f"a string {json.dumps(value[:40])}"
    if isinstance(value, (int, float)):
        return f"a number {value!r}"
    if isinstance(value, list):
        return "an array"
    if isinstance(value, dict):
        return "an object"
    return type(value).__name__


@overload
def bool_arg(args: dict, name: str) -> Optional[bool]: ...
@overload
def bool_arg(args: dict, name: str, default: bool) -> bool: ...
def bool_arg(args: dict, name: str, default: Optional[bool] = None) -> Optional[bool]:
    """The boolean tool argument *name*: *default* when absent, the value when it
    is JSON ``true`` or ``false``. Raises :class:`BadArgument` for anything else,
    including the strings ``"true"`` and ``"false"``, null, numbers and objects."""
    if name not in args:
        return default
    value = args[name]
    if isinstance(value, bool):
        return value
    raise BadArgument(f"'{name}' must be true or false (a JSON boolean), "
                      f"not {_json_type(value)}")


def check_boolean_args(schema: dict, args: dict) -> Optional[str]:
    """The error message for the first argument that *schema* declares as
    ``"type": "boolean"`` and *args* gives as anything but a JSON boolean, or
    None when every such argument is absent or a boolean."""
    props = schema.get("properties") if isinstance(schema, dict) else None
    if not isinstance(props, dict):
        return None
    for name, prop in props.items():
        if isinstance(prop, dict) and prop.get("type") == "boolean":
            try:
                bool_arg(args, name)
            except BadArgument as e:
                return str(e)
    return None


@contextlib.contextmanager
def _quiet_stdout():
    """Redirect stdout to stderr for the duration of the block, so a downstream
    call's stray prints never corrupt the JSON-RPC frame stream on stdout."""
    with contextlib.redirect_stdout(sys.stderr):
        yield


def _backend_can_embed(engines: EngineCache) -> bool:
    """True unless the active/default backend explicitly cannot embed.

    Avoids loading the model at startup by checking the registry for GGUF suffix
    if the engine object is not yet instantiated/cached."""
    if getattr(engines, "_factory", None) != getattr(engines, "_build_engine", None):
        try:
            # A custom factory can be a real engine builder, so guard the same
            # as chat()/embed()/pull_model() below.
            with _quiet_stdout():
                backend = getattr(engines.get(None), "_backend", None)
            return getattr(backend, "can_embed", True) is not False
        except Exception as e:
            # Probe failed: assume embeddable rather than hide the embed tool on
            # a transient error, and log so a real capability bug is traceable.
            # The logger writes to the debug file/stderr, never stdout, so the
            # JSON-RPC frame stream stays clean.
            from localm.debuglog import logger
            logger.debug("mcp: embed-capability probe (custom factory) failed, "
                         "assuming embeddable: %s", e)
            return True

    if engines._engine is not None:
        backend = getattr(engines._engine, "_backend", None)
        return getattr(backend, "can_embed", True) is not False

    try:
        name = engines.resolve_model(None)
        from localm.model_manager import get_model_info
        from localm.model_manager.registry import get_operator_model_info
        # resolve_model(None) yields the operator's own default, so a path is
        # legitimate here; anything else is already registry-gated upstream.
        info = (get_operator_model_info(engines.default_model)
                if engines._operator_supplied(name) else get_model_info(name))
        if info is not None:
            path, _hint = info
            if str(path).lower().endswith(".gguf"):
                return False
    except Exception as e:
        # Registry probe failed: assume embeddable rather than hide the tool,
        # and log the cause. The debug logger stays off stdout.
        from localm.debuglog import logger
        logger.debug("mcp: embed-capability probe (registry) failed, assuming "
                     "embeddable: %s", e)
    return True


def _memory_available() -> bool:
    """True when the memory plugin is installed on disk AND enabled, the same
    check the memory CLI and routes sit behind.

    Fails CLOSED (hides both memory tools) so an unreadable plugin config cannot
    expose a personal-data surface by accident; the cause is logged so the
    disappearance is diagnosable rather than silent. The debug logger writes to
    file/stderr, never the JSON-RPC stdout."""
    try:
        from localm.plugins.engine import PluginManager
        return PluginManager(None).is_active("memory")
    except Exception as e:
        from localm.debuglog import logger
        logger.debug("mcp: memory-availability probe failed, hiding the memory "
                     "tools: %s", e)
        return False


def _memory_embed_fn():
    """The embedding callable for semantic recall, or None - recall then falls
    back to lexical BM25."""
    try:
        from localm.inference.embedder import get_embedder
        emb = get_embedder()
        return emb.embed if emb is not None else None
    except Exception as e:
        from localm.debuglog import logger
        logger.debug("mcp: embedder resolution failed, memory recall stays "
                     "lexical: %s", e)
        return None


def _coder_available() -> bool:
    """True when the coder plugin is installed on disk AND enabled, the same
    check `localm coder` itself does before accepting a task."""
    try:
        from localm.plugins.engine import PluginManager
        return PluginManager(None).is_active("coder")
    except Exception as e:
        # Fails CLOSED (hide the coder tool), so an installed+enabled coder
        # VANISHES from the tool list if this probe raises (e.g. unreadable
        # plugin config). The cause is logged so that is diagnosable, not a
        # silent disappearance. The debug logger writes to file/stderr, never
        # the JSON-RPC stdout.
        from localm.debuglog import logger
        logger.debug("mcp: coder-availability probe failed, hiding coder tool: %s", e)
        return False


def build_tools(engines: EngineCache, enable_images: bool = True,
                enable_coder: bool = True, enable_memory: bool = True,
                enable_memory_write: bool = False,
                coder_shell: bool = False,
                coder_root: Optional[Path] = None) -> dict[str, dict]:
    """Return {tool_name: {schema, handler}} for everything this server offers.

    Composes the tool families under ``localm.plugins.mcpserver.tools`` and
    then drops the gated tools whose gate is closed: ``embed`` when the backend
    cannot embed and no embedding model is registered, ``run_coder_task`` unless *enable_coder* and the coder plugin
    is active, ``generate_image`` unless *enable_images*, ``memory_recall``
    unless *enable_memory* and the memory plugin is active, and
    ``memory_append`` unless additionally *enable_memory_write*. A tool name
    defined by two families raises ``ToolNameCollision``. *coder_shell* lets
    ``run_coder_task`` auto-approve shell commands; *coder_root* confines its
    ``cwd``.
    """
    from .tools import (chat, diagnostics, media_coder, memory,
                        merge_tool_groups, models, plugin_admin)

    tools = merge_tool_groups([
        ("chat", chat.build(engines)),
        ("memory", memory.build(enable_memory_write=enable_memory_write)),
        ("models", models.build(engines)),
        ("media_coder", media_coder.build(engines, coder_shell=coder_shell,
                                          coder_root=coder_root)),
        ("diagnostics", diagnostics.build()),
        ("plugin_admin", plugin_admin.build()),
    ])

    # Advertisement gates; each probe runs at most once. The memory handlers
    # re-check their plugin and privacy gates on every call; the other gated
    # handlers rely on this list alone.
    can_embed = _backend_can_embed(engines) or chat._registered_embedding_model()
    coder_on = enable_coder and _coder_available()
    memory_on = enable_memory and _memory_available()
    gates = {
        "embed": can_embed,
        "run_coder_task": coder_on,
        "start_coder_task": coder_on,
        "coder_task_status": coder_on,
        "cancel_coder_task": coder_on,
        "generate_image": enable_images,
        "memory_recall": memory_on,
        "memory_append": memory_on and enable_memory_write,
    }
    for name, advertised in gates.items():
        if not advertised:
            del tools[name]
    return tools


# ---------------------------------------------------------------------------
#  JSON-RPC dispatch
# ---------------------------------------------------------------------------

# Request ids cancelled before their call was handled that are remembered.
_CANCELLED_AHEAD_MAX = 256


class MCPStdioServer:
    """Dispatches MCP JSON-RPC messages to tool handlers.

    A ``tools/call`` whose ``params._meta.progressToken`` is a string or an
    integer gets a ``notifications/progress`` message, carrying the text as
    ``message``, for each new status its handler passes to
    ``report_progress`` while ``run_stdio`` serves it. A client's
    ``notifications/cancelled`` sets the ``call_cancel_event`` of the call it
    names, at once while that call is handled, or when it starts if it is still
    queued; the end of stdin sets it for the call being handled and every later
    one."""

    def __init__(self, tools: dict[str, dict]) -> None:
        self.tools = tools
        self._out = None
        self._write_lock = threading.Lock()
        # The cancel event of each tools/call being handled, by request id;
        # the ids of requests cancelled before they were handled; whether the
        # client closed stdin. All guarded by _inflight_lock.
        self._inflight_lock = threading.Lock()
        # Calls being handled, by request id (a string or an integer).
        self._inflight: dict[Any, threading.Event] = {}
        # The thread run_stdio reads and dispatches on; None outside run_stdio.
        self._dispatch_thread: Optional[threading.Thread] = None
        self._cancelled_ahead: collections.deque = collections.deque(maxlen=_CANCELLED_AHEAD_MAX)
        self._client_gone = False

    def _write(self, msg: dict) -> None:
        with self._write_lock:
            self._out.write(json.dumps(msg, ensure_ascii=False) + "\n")
            self._out.flush()

    def _progress_for(self, token) -> Optional[Callable[[str], None]]:
        """The progress sink for a call carrying *token*, or None."""
        if self._out is None or isinstance(token, bool) \
                or not isinstance(token, (str, int)):
            return None
        state = {"n": 0, "last": None}
        lock = threading.Lock()

        def _sink(text: str) -> None:
            with lock:
                if not text or text == state["last"]:
                    return
                state["last"] = text
                state["n"] += 1
                n = state["n"]
            self._write({"jsonrpc": "2.0", "method": "notifications/progress",
                         "params": {"progressToken": token, "progress": n,
                                    "message": text}})
        return _sink

    def handle(self, msg: dict) -> Optional[dict]:
        """Process one message. Returns the response dict, or None for
        notifications (a message without an ``id`` member, which gets no
        reply). A request whose id is not a string or an integer (null
        included) is answered Invalid Request (-32600) with a null id."""
        if not isinstance(msg, dict):
            # A JSON-RPC batch array, a bare scalar, or null all parse fine but
            # are not a request object - reply Invalid Request instead of
            # crashing on msg.get(...).
            return self._error(None, -32600, "Invalid Request: expected a JSON object")
        method = msg.get("method", "")
        mid = msg.get("id")

        if not isinstance(method, str) or not method:
            if "result" in msg or "error" in msg:
                return None     # a client's reply to a request; this server sends none
            return self._error(mid if isinstance(mid, (str, int)) else None, -32600,
                               "Invalid Request: a request object needs a 'method' string")

        if "id" not in msg:
            return None   # notification (e.g. notifications/initialized)
        if isinstance(mid, bool) or not isinstance(mid, (str, int)):
            return self._error(None, -32600, "Invalid Request: a request id must be a "
                                             "string or an integer")

        if method == "initialize":
            return self._result(mid, {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {"tools": {}},
                "serverInfo": {"name": SERVER_NAME, "version": SERVER_VERSION},
            })

        if method == "ping":
            return self._result(mid, {})

        if method == "tools/list":
            listed = []
            for name, spec in self.tools.items():
                entry = {"name": name,
                         "description": spec["description"],
                         "inputSchema": spec["inputSchema"]}
                # MCP tool annotations (destructiveHint / readOnlyHint / title):
                # emitted only when a tool declares them, so clients can decide
                # when to confirm a destructive call.
                if spec.get("annotations"):
                    entry["annotations"] = spec["annotations"]
                listed.append(entry)
            return self._result(mid, {"tools": listed})

        if method == "tools/call":
            params = msg.get("params", {}) or {}
            if not isinstance(params, dict):
                return self._error(mid, -32602, "Invalid params: expected a JSON object")
            name = params.get("name")
            if not isinstance(name, str):
                return self._error(mid, -32602, "Invalid params: 'name' must be a string "
                                                f"naming a tool, not {_json_type(name)}")
            spec = self.tools.get(name)
            if spec is None:
                return self._error(mid, -32602, f"Unknown tool: {name}")
            arguments = params.get("arguments")
            if arguments is None:
                arguments = {}
            if not isinstance(arguments, dict):
                return self._result(mid, _text_result(
                    f"'arguments' must be a JSON object, not {_json_type(arguments)}",
                    is_error=True))
            bad = check_boolean_args(spec["inputSchema"], arguments)
            if bad is not None:
                _log(f"tool {name} refused: {bad}")
                return self._result(mid, _text_result(bad, is_error=True))
            meta = params.get("_meta")
            token = meta.get("progressToken") if isinstance(meta, dict) else None
            global _progress_sink, _call_cancel
            sink = self._progress_for(token)
            cancel = threading.Event()
            call_cancel = cancel if self._out is not None else None
            on_dispatch = self._dispatch_thread in (None, threading.current_thread())
            _call_local.sink, _call_local.cancel = sink, call_cancel
            if on_dispatch:
                _progress_sink, _call_cancel = sink, call_cancel
            key = mid
            with self._inflight_lock:
                self._inflight[key] = cancel
                if self._client_gone or key in self._cancelled_ahead:
                    cancel.set()
                if key in self._cancelled_ahead:
                    self._cancelled_ahead.remove(key)
            try:
                result = spec["handler"](arguments)
            except BadArgument as e:
                _log(f"tool {name} refused: {e}")
                result = _text_result(str(e), is_error=True)
            except LoadBusyError as e:
                _log(f"tool {name} refused: {e}")
                result = _text_result(str(e), is_error=True)
            except Exception as e:
                _log(f"tool {name} crashed: {e}")
                result = _text_result(f"Tool failed: {e}", is_error=True)
            finally:
                del _call_local.sink, _call_local.cancel
                if on_dispatch:
                    _progress_sink = None
                    _call_cancel = None
                with self._inflight_lock:
                    if self._inflight.get(key) is cancel:
                        del self._inflight[key]
            return self._result(mid, result)

        return self._error(mid, -32601, f"Method not found: {method}")

    @staticmethod
    def _result(mid: Any, result: dict) -> dict:
        return {"jsonrpc": "2.0", "id": mid, "result": result}

    @staticmethod
    def _error(mid: Any, code: int, message: str) -> dict:
        return {"jsonrpc": "2.0", "id": mid,
                "error": {"code": code, "message": message}}

    # ------------------------------------------------------------------ #

    def _take_cancel(self, msg) -> bool:
        """When *msg* is a ``notifications/cancelled``, set the cancel event of
        the call it names if that call is being handled, else remember the id
        so that call starts cancelled, and return True. Called on the stdin
        reader thread."""
        if not isinstance(msg, dict) or msg.get("method") != "notifications/cancelled" \
                or "id" in msg:
            return False
        params = msg.get("params")
        rid = params.get("requestId") if isinstance(params, dict) else None
        if rid is None or isinstance(rid, bool) or not isinstance(rid, (str, int)):
            return True
        with self._inflight_lock:
            inflight = self._inflight.get(rid)
            if inflight is not None:
                inflight.set()
            elif rid not in self._cancelled_ahead:
                self._cancelled_ahead.append(rid)
        _log(f"the client cancelled request {rid!r}")
        return True

    def _client_closed(self) -> None:
        """The client closed stdin (or it could not be read), or the loop
        ended: cancel every call being handled and every call handled after
        this. Called on the stdin reader thread, and by :meth:`run_stdio` on
        its way out."""
        with self._inflight_lock:
            self._client_gone = True
            for cancel in self._inflight.values():
                cancel.set()

    def run_stdio(self, stdin=None, stdout=None) -> None:
        """Blocking loop: read newline-delimited JSON until EOF. A reader thread
        takes the lines off *stdin*, so a cancellation reaches the call being
        handled while it runs. A lone ``tools/call`` of a tool in
        ``RUNS_OFF_THREAD`` is handled on a thread of its own, which writes its
        reply, so the loop goes on answering other messages (``ping``, the task
        tools, a cancel) while it runs; every other message is handled in order
        on the calling thread. The end of *stdin* (the client is gone) cancels
        every call being handled and every call still queued, which are then
        answered; the loop returns once the calls on threads of their own have
        ended. An error reading *stdin* is raised here, after the same cancel.
        A loop left any other way (an error, KeyboardInterrupt) cancels the
        calls still running the same way before it waits for them."""
        stdin = stdin or sys.stdin
        stdout = stdout or sys.stdout
        self._out = stdout
        reconfigure = getattr(stdin, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(errors="replace")
        _log("ready - waiting for MCP client")
        inbox: queue.Queue = queue.Queue()

        def _read() -> None:
            try:
                for line in stdin:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        msg = json.loads(line)
                    except (ValueError, RecursionError):
                        inbox.put(("unparsed", None))
                        continue
                    if isinstance(msg, list) and msg:
                        msg = [m for m in msg if not self._take_cancel(m)]
                        if not msg:
                            continue
                    elif self._take_cancel(msg):
                        continue
                    inbox.put(("message", msg))
            except BaseException as e:      # noqa: BLE001
                self._client_closed()
                inbox.put(("raise", e))
                return
            self._client_closed()
            inbox.put(("eof", None))

        threading.Thread(target=_read, name="mcp-stdin", daemon=True).start()
        self._dispatch_thread = threading.current_thread()
        own_threads: list[threading.Thread] = []
        try:
            self._dispatch(inbox, own_threads)
        finally:
            self._client_closed()
            for thread in own_threads:
                thread.join()
            self._dispatch_thread = None
        _log("stdin closed - shutting down")

    RUNS_OFF_THREAD = frozenset({"run_coder_task"})

    def _runs_off_thread(self, msg) -> bool:
        """Whether *msg* is a ``tools/call`` of a tool in ``RUNS_OFF_THREAD``.
        A tool name that is not a string is never one; :meth:`handle` answers it
        Invalid params. Never raises."""
        if not isinstance(msg, dict) or msg.get("method") != "tools/call":
            return False
        params = msg.get("params")
        if not isinstance(params, dict):
            return False
        name = params.get("name")
        return isinstance(name, str) and name in self.RUNS_OFF_THREAD

    def _handle_and_reply(self, msg: dict) -> None:
        """Handle *msg* and write its reply. Never raises."""
        try:
            response = self.handle(msg)
            if response is not None:
                self._write(response)
        except Exception as e:
            _log(f"warning: a tool call on its own thread failed: {e}")

    def _dispatch(self, inbox: queue.Queue, own_threads: list) -> None:
        """Handle what the reader puts in *inbox* until its end (see
        :meth:`run_stdio`); a call that runs off this thread is started on a
        thread of its own, added to *own_threads*."""
        while True:
            kind, msg = inbox.get()
            if kind == "eof":
                break
            if kind == "raise":
                raise msg
            if kind == "unparsed":
                _log("replying -32700 to an input line that is not parseable JSON")
                self._write(self._error(None, -32700, "Parse error: the line is not valid JSON"))
                continue
            # A JSON-RPC payload may be a single request object or a batch
            # array; a bare scalar / null is invalid. handle() replies -32600
            # for any non-dict element rather than crashing the loop.
            if isinstance(msg, list):
                batch = msg or [None]      # empty batch -> one Invalid Request
            else:
                batch = [msg]
            if len(batch) == 1 and self._runs_off_thread(batch[0]):
                thread = threading.Thread(target=self._handle_and_reply,
                                          args=(batch[0],), name="mcp-tool-call",
                                          daemon=True)
                thread.start()
                own_threads.append(thread)
                own_threads[:] = [t for t in own_threads if t.is_alive()]
                continue
            for one in batch:
                response = self.handle(one)
                if response is not None:
                    self._write(response)


def _private_stdin():
    """The protocol's input: a non-inheritable copy of stdin. The process's
    own stdin (fd 0, and the standard input handle on Windows) is pointed at
    an empty pipe that reads as end of input and is not a terminal, so a child
    process (a model worker, a coder tool's command) never inherits the
    protocol pipe. Returns ``sys.stdin`` itself, with a warning, when stdin is
    not file descriptor 0 or cannot be copied or replaced. Never raises."""
    import os
    try:
        if sys.stdin.fileno() != 0:
            raise ValueError("stdin is not file descriptor 0")
        fd = os.dup(0)
    except (AttributeError, OSError, ValueError) as e:
        _log(f"warning: stdin could not be copied ({e}); a child process started "
             "while the server waits for input may hang until the next message")
        return sys.stdin
    try:
        empty, writer = os.pipe()
        os.close(writer)
        try:
            os.dup2(empty, 0)
        finally:
            os.close(empty)
    except OSError as e:
        os.close(fd)
        _log(f"warning: stdin could not be replaced ({e}); a child process started "
             "while the server waits for input may hang until the next message")
        return sys.stdin
    return open(fd, encoding=getattr(sys.stdin, "encoding", None) or "utf-8",
                errors="replace")


#: Seconds the stdio server's shutdown waits for the coder lessons still being
#: distilled in the background before it skips them and unloads the models.
_SHUTDOWN_LESSON_BUDGET_S = 60.0


def _finish_coder_lessons() -> None:
    """Shutdown step: give the coder lessons being distilled up to
    ``_SHUTDOWN_LESSON_BUDGET_S`` to finish, skip the rest, then mark the
    process as ending so the unload that follows is logged as the stop it is.
    Runs before the engines unload. Never raises; a failure is logged."""
    try:
        reflections = sys.modules.get("localm.plugins.coder.agent.session")
        if reflections is not None:
            reflections.finish_lessons_for_exit(_SHUTDOWN_LESSON_BUDGET_S)
    except Exception as e:
        _log(f"warning: finishing the coder lessons at shutdown failed: {e}")
    from localm.vram import PROCESS_ENDING
    PROCESS_ENDING.set()


def serve_stdio(model: Optional[str] = None, enable_images: bool = True,
                 enable_coder: bool = True, enable_memory: bool = True,
                 enable_memory_write: bool = False,
                 share_loaded: bool = False,
                 coder_shell: bool = False,
                 coder_root: Optional[Path] = None) -> None:
    """Entry point used by the CLI: build everything and block on stdio."""
    _redirect_consoles_to_stderr()
    from localm.media import held
    held.sweep_leftovers()
    engines = EngineCache(default_model=model, share_loaded=share_loaded)
    server = MCPStdioServer(build_tools(
        engines, enable_images=enable_images, enable_coder=enable_coder,
        enable_memory=enable_memory,
        enable_memory_write=enable_memory_write,
        coder_shell=coder_shell,
        coder_root=Path(coder_root).resolve() if coder_root else None))
    # The protocol stream keeps the real stdout; every other print in this
    # process, on any thread, lands on stderr from here on.
    protocol_out = sys.stdout
    sys.stdout = sys.stderr
    from localm.vram import register_embedder_evictor
    unregister_evictor = register_embedder_evictor(engines.evict_for_embedder)
    try:
        protocol_in = _private_stdin()
        server.run_stdio(stdin=protocol_in, stdout=protocol_out)
    finally:
        try:
            _run_shutdown_hooks()
            _finish_coder_lessons()
            unregister_evictor()
            # Every resident engine, not just the most recent one: freeing one of N
            # would leave the rest holding VRAM past exit.
            engines.unload_all()
            held.discard_all()
        finally:
            # Prints during the shutdown steps above go to stderr.
            sys.stdout = protocol_out
