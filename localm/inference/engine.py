# SPDX-License-Identifier: AGPL-3.0-or-later
"""Model factory - picks the right backend and exposes a unified inference API."""

from __future__ import annotations

import json
import os
import re
import threading
import weakref
from pathlib import Path
from typing import Any, Callable, Iterator, Optional

from rich.markup import escape

from localm import typedtext
from localm import config as localm_config
from localm.config import config_key_stored
from localm.console import console
from localm.debuglog import logger
from localm import livefeed as _livefeed
from localm.inference import load_notices
from localm.inference.backends.base import (
    LOADING_MODEL_STATUS, RAW_PROMPT_UNSUPPORTED_MESSAGE, BaseBackend, ModelLoadCancelled, PerThread,
    without_notes)
from localm.inference.mmap_setting import describe_mmap, resolve_use_mmap
from localm.kv_cache import resolve_kv_cache_type
from localm.inference.parallel_setting import resolve_parallel_slots
from localm.textnorm import RepeatWatch, scrub_stream


# Process-global model-load lock: only one model is ever loading at a time,
# across every Engine in the process. Inference is NOT held here, only the load.
# RLock, so a re-entrant load on the same thread cannot deadlock.
#
# LOCK ORDER with localm.inference.embedder._LOCK: _LOAD_LOCK is the OUTER lock
# of the pair. The load path under this lock calls embedder status reads that
# take embedder._LOCK (backend ctx sizing -> loaded_path), so code holding
# embedder._LOCK must NEVER acquire _LOAD_LOCK or start a load. A dead embedder
# or reranker worker restarts under _LOAD_LOCK (outer) with the instance's
# IsolatedEmbedder._rpc_lock or HFReranker._call_lock (inner).
#
# create_backend, run under this lock by a reload, may load backend plugins and
# take localm.plugins.engine._backend_manager_lock (inner), then
# backend_registry._LOCK (innermost); neither is ever held while taking this one.
#
# The GPU load lease (localm.inference.load_lease) is OUTER to this lock:
# lease -> _LOAD_LOCK -> embedder._LOCK. Every acquire of this lock waits at
# most load_lease.LOAD_WAIT_TIMEOUT_S (load_lease.bounded / load_guard) and
# raises LoadBusyError past it. See test_lock_order_lease_outer_load_lock_inner.
class _LoadLock:
    """A re-entrant lock that counts its outermost acquires and releases.

    ``generation`` grows by one when a thread takes the lock while no thread
    holds it and by one when the holder releases it fully, so it is even
    exactly when the lock is free. Only the holder changes it."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._owner: Optional[int] = None
        self._depth = 0
        self.generation = 0

    def acquire(self, blocking: bool = True, timeout: float = -1) -> bool:
        got = self._lock.acquire(blocking, timeout)
        if got:
            self._depth += 1
            if self._depth == 1:
                self._owner = threading.get_ident()
                self.generation += 1
        return got

    def release(self) -> None:
        """Release one level. Raises RuntimeError when the calling thread does
        not hold the lock."""
        if not self._is_owned():
            raise RuntimeError("cannot release un-acquired lock")
        self._depth -= 1
        if self._depth == 0:
            self._owner = None
            self.generation += 1
        self._lock.release()

    def _is_owned(self) -> bool:
        """Whether the calling thread holds the lock."""
        return self._owner == threading.get_ident()

    def __enter__(self) -> bool:
        return self.acquire()

    def __exit__(self, *exc) -> None:
        self.release()


_LOAD_LOCK = _LoadLock()

# Every Engine of this process that is still referenced.
_ENGINES: weakref.WeakSet = weakref.WeakSet()
_ENGINES_LOCK = threading.Lock()


def others_loaded(backend: object) -> bool:
    """Whether an Engine of this process with another backend than *backend* has a model loaded."""
    with _ENGINES_LOCK:
        engines = list(_ENGINES)
    return any(e._backend is not backend and e.loaded for e in engines)


def load_lock_mark() -> Optional[int]:
    """``_LOAD_LOCK``'s generation when no thread holds it, else None. Equal
    marks taken at two moments mean no thread took the lock in between."""
    generation = getattr(_LOAD_LOCK, "generation", None)
    if not isinstance(generation, int) or generation % 2:
        return None
    return generation


# Files that mark a directory as a real HF model. A config.json alone is not
# enough; weights or a tokenizer must sit next to it.
_HF_WEIGHT_GLOBS = ("*.safetensors", "*.bin", "*.pt", "*.pth")
_HF_TOKENIZER_FILES = (
    "tokenizer.json", "tokenizer.model", "tokenizer_config.json",
    "vocab.json", "sentencepiece.bpe.model",
)


def _has_hf_model_artifacts(p: Path) -> bool:
    """True when an HF directory holds real model files, not just a config.json."""
    if (p / "adapter_config.json").exists():   # LoRA / adapter directory
        return True
    if any(next(p.glob(pat), None) is not None for pat in _HF_WEIGHT_GLOBS):
        return True
    return any((p / t).exists() for t in _HF_TOKENIZER_FILES)


def _is_hf_dir(path: str) -> bool:
    """True when path is a directory that looks like a HuggingFace model."""
    p = Path(path)
    return (
        p.is_dir()
        and (p / "config.json").exists()
        and _has_hf_model_artifacts(p)
    )


def _is_gguf(path: str) -> bool:
    p = Path(path)
    # Standard GGUF extension OR Ollama blob (sha256-<digest>, no extension)
    return p.suffix.lower() == ".gguf" or (p.is_file() and p.name.startswith("sha256-"))


def _resolve_vram_overhead_bytes(cfg: dict) -> int:
    """``vram_overhead_mb`` (MB) from config, in bytes, or the built-in default on
    a missing/unparseable value. Normal writes (PATCH /v1/config, ``localm
    config``) already enforce a valid int via settings_schema.validate_update, but
    a hand-edited config.json is not type-checked on load (config.py's
    ``load_config`` just merges the stored dict), so a present-but-unparseable
    value is a real misconfiguration rather than the benign missing case and is
    surfaced under --debug instead of bricking every later load."""
    from localm.vram import VRAM_OVERHEAD_BYTES
    raw = cfg.get("vram_overhead_mb")
    if raw is None:
        return VRAM_OVERHEAD_BYTES
    try:
        return int(raw) * 1024 ** 2
    except (TypeError, ValueError):
        from localm.debuglog import logger as _dbg
        _dbg.warning("vram_overhead_mb is set but not a valid number (%r); "
                     "using the default %.1f GB", raw, VRAM_OVERHEAD_BYTES / 1024 ** 3)
        return VRAM_OVERHEAD_BYTES


def _resolve_moe_cache_mib(cfg: dict) -> int:
    """``moe_cache_mib`` from config, or 0 for a missing, negative or
    unparseable value (an unparseable one is logged at WARNING)."""
    raw = cfg.get("moe_cache_mib", 0)
    try:
        return max(0, int(raw or 0))
    except (TypeError, ValueError):
        from localm.debuglog import logger as _dbg
        _dbg.warning("moe_cache_mib is set but not a valid number (%r); the MoE "
                     "expert cache stays off", raw)
        return 0


def _resolve_mtp_draft_tokens(cfg: dict, override: Optional[int]) -> int:
    """Draft tokens per MTP step: *override* when given, else the
    ``mtp_draft_tokens`` config key, else the default; clamped to 1..max.

    A hand-edited value that is not a number is logged under --debug and the
    default is used."""
    from localm.inference.backends.llamacpp.llama import (
        MTP_DRAFT_TOKENS_DEFAULT,
        MTP_DRAFT_TOKENS_MAX,
    )
    raw = override if override is not None else cfg.get("mtp_draft_tokens")
    if raw is None:
        return MTP_DRAFT_TOKENS_DEFAULT
    try:
        value = int(raw)
    except (TypeError, ValueError):
        from localm.debuglog import logger as _dbg
        _dbg.warning("mtp_draft_tokens is set but not a valid number (%r); "
                     "using the default %d", raw, MTP_DRAFT_TOKENS_DEFAULT)
        return MTP_DRAFT_TOKENS_DEFAULT
    return max(1, min(value, MTP_DRAFT_TOKENS_MAX))


def resolve_spec_source(cfg: dict, mtp_enabled: Optional[bool] = None,
                        spec_source: Optional[str] = None) -> str:
    """The draft source a load uses, one of ``off``, ``mtp``, ``ngram``.

    In order: *spec_source* when given; then *mtp_enabled* when given (True
    means ``mtp``, False ``off``); then the ``spec_source`` config key; then the
    ``mtp_enabled`` config key. A config value that is not a source name is
    logged under --debug and the ``mtp_enabled`` key decides. An invalid
    *spec_source* argument raises ValueError."""
    from localm.inference.backends.llamacpp._drafting import SPEC_MTP, SPEC_OFF
    from localm.inference.backends.llamacpp._drafting import resolve_spec_source as _resolve
    if spec_source is not None and spec_source != "":
        return _resolve(spec_source, False)
    if mtp_enabled is not None:
        return SPEC_MTP if mtp_enabled else SPEC_OFF
    cfg_mtp = bool(cfg.get("mtp_enabled", False))
    try:
        return _resolve(cfg.get("spec_source"), cfg_mtp)
    except ValueError:
        from localm.debuglog import logger as _dbg
        _dbg.warning("spec_source is set but not a valid source (%r); "
                     "following mtp_enabled", cfg.get("spec_source"))
        return _resolve(None, cfg_mtp)


def _resolve_spec_draft_tokens(cfg: dict, override: Optional[int]) -> Optional[int]:
    """Draft tokens per n-gram step: *override* when given, else the
    ``spec_draft_tokens`` config key, else None (the source's default). A value
    that is not a number is logged under --debug and None is used."""
    raw = override if override is not None else cfg.get("spec_draft_tokens")
    if raw is None or raw == "":
        return None
    try:
        return int(raw)
    except (TypeError, ValueError):
        from localm.debuglog import logger as _dbg
        _dbg.warning("spec_draft_tokens is set but not a valid number (%r); "
                     "using the default", raw)
        return None


def resolve_spec_draft_model(cfg: dict, override: Optional[str] = None) -> Optional[str]:
    """The draft GGUF path for the draft source: *override* when given, else
    the ``spec_draft_model`` config key, as a registered model name or a path
    (``get_operator_model_info``), else an existing path on disk as given,
    made absolute. None when unset or when the name resolves to nothing, so the
    load reports the draft model missing."""
    raw = override if override is not None else cfg.get("spec_draft_model")
    name = str(raw or "").strip()
    if not name:
        return None
    from localm.model_manager.registry import get_operator_model_info
    info = get_operator_model_info(name)
    if info is not None:
        return os.path.abspath(str(info[0]))
    return os.path.abspath(name) if os.path.exists(name) else None


def _resolve_ctx_reserve(cfg: dict, override: Optional[int]) -> int:
    """The context window a GGUF load keeps usable: the ``ctx_reserve`` config
    value (0 when unset or not a non-negative int), raised to *override* when
    that is larger."""
    raw = cfg.get("ctx_reserve", 0)
    value = raw if isinstance(raw, int) and not isinstance(raw, bool) and raw > 0 else 0
    if isinstance(override, int) and not isinstance(override, bool) and override > value:
        value = override
    return value


# Backend object -> name of the plugin whose registered inference backend built
# it. A built-in backend has no entry.
_BACKEND_PLUGINS: weakref.WeakKeyDictionary[Any, str] = weakref.WeakKeyDictionary()


def _plugin_backend_registered(plugin_name: str) -> bool:
    """True while *plugin_name* has an inference backend registered."""
    from localm.inference import backend_registry
    return backend_registry.has_plugin(plugin_name)


def backend_plugin_of(backend: Any) -> Optional[str]:
    """The plugin whose registered inference backend built *backend*
    (``create_backend``), or None for a built-in backend."""
    try:
        return _BACKEND_PLUGINS.get(backend)
    except TypeError:
        return None


def held_to_training(n_ctx: int, model_path: str) -> int:
    """*n_ctx*, or the context window the GGUF model at *model_path* was trained for
    where its file states a smaller one."""
    from localm.model_manager.gguf import _gguf_capability_probe, gguf_window_limit
    meta = _gguf_capability_probe(Path(model_path))
    limit = gguf_window_limit(Path(model_path), meta) or (None,)
    return min([int(n_ctx)] + [w for w in (meta["context_length"], limit[0]) if w])


def _wanted_gpu_layers(given: Optional[int], device: Optional[str], cfg: dict) -> int:
    """The GPU layers of a GGUF load: *given*, else none on ``device`` "cpu", else those of *cfg*."""
    if given is not None:
        return given
    return 0 if (device or "").strip().lower() == "cpu" else cfg["n_gpu_layers"]


def create_backend(
    model_path: str,
    *,
    mmproj_path: Optional[str] = None,
    n_ctx: Optional[int] = None,
    n_gpu_layers: Optional[int] = None,
    device: Optional[str] = None,
    mtp_enabled: Optional[bool] = None,
    mtp_draft_tokens: Optional[int] = None,
    spec_source: Optional[str] = None,
    spec_draft_tokens: Optional[int] = None,
    spec_draft_model: Optional[str] = None,
    ctx_reserve: Optional[int] = None,
    vram_margin: Optional[int] = None,
) -> BaseBackend:
    """
    Return the appropriate backend for the given model path, without loading it.

    model_path:   HF model directory  →  HFBackend
                  *.gguf file         →  GgufBackend
                  a path both refuse  →  the first plugin-registered backend
                                         that claims it (backend_registry),
                                         built with ``device`` and ``n_ctx``

    n_ctx:        None reads the ``n_ctx`` config key, held to the window a GGUF
                  model was trained for once somebody set it; an int is used as
                  it is.
    mtp_enabled:  None reads the ``mtp_enabled`` config key; True or False
                  overrides it for this backend only, leaving the stored
                  setting untouched.
    mtp_draft_tokens: None reads the ``mtp_draft_tokens`` config key; an int
                  overrides it the same way.
    spec_source:  None resolves the draft source from *mtp_enabled* and the
                  config (see resolve_spec_source); a source name overrides
                  both for this backend only.
    spec_draft_tokens: None reads the ``spec_draft_tokens`` config key; an int
                  overrides it the same way.
    spec_draft_model: None reads the ``spec_draft_model`` config key; a name
                  or path overrides it the same way.
    ctx_reserve:  None reads the ``ctx_reserve`` config key; an int raises it
                  for this backend only (the larger of the two applies).
    vram_margin:  the margin below the Windows video memory budget a GGUF
                  backend starts from (``GgufBackend.vram_margin``); None for
                  the default.
    """
    cfg = localm_config.load_config()

    from localm.inference import backend_registry
    plugin_backend = backend_registry.backend_for(model_path)
    if plugin_backend is not None:
        backend = plugin_backend.create(model_path, device=device, n_ctx=n_ctx)
        try:
            _BACKEND_PLUGINS[backend] = plugin_backend.plugin_name
        except TypeError as e:
            logger.warning(
                "inference backend %r (plugin %r) built a %s that cannot be "
                "tracked (%s); disabling the plugin will not unload a model "
                "loaded on it", plugin_backend.name, plugin_backend.plugin_name,
                type(backend).__name__, e)
        return backend

    if _is_hf_dir(model_path):
        from localm.inference.backends.hf import HFBackend
        return HFBackend(model_path, device=device)

    if _is_gguf(model_path):
        from localm import cpu_threads
        from localm.inference.backends.gguf import GgufBackend
        source = resolve_spec_source(cfg, mtp_enabled, spec_source)
        saved_ctx = config_key_stored("n_ctx")
        window = n_ctx or cfg["n_ctx"]
        if not n_ctx and saved_ctx:
            window = held_to_training(window, model_path)
        backend = GgufBackend(
            model_path,
            mmproj_path=mmproj_path,
            n_ctx=window,
            n_gpu_layers=_wanted_gpu_layers(n_gpu_layers, device, cfg),
            n_ctx_max=cfg.get("n_ctx_max", 16384),
            n_ctx_grow=cfg.get("n_ctx_grow", 4096),
            ctx_auto=bool(cfg.get("ctx_auto", False)),
            n_gpu_layers_auto=bool(cfg.get("n_gpu_layers_auto", True)),
            n_cpu_moe=int(cfg.get("n_cpu_moe", 0) or 0),
            use_mmap=resolve_use_mmap(cfg),
            kv_cache_type=resolve_kv_cache_type(cfg),
            mtp_enabled=source == "mtp",
            spec_source=source,
            spec_draft_tokens=_resolve_spec_draft_tokens(cfg, spec_draft_tokens),
            spec_draft_model=(resolve_spec_draft_model(cfg, spec_draft_model)
                              if source == "draft" else None),
            mtp_draft_tokens=_resolve_mtp_draft_tokens(cfg, mtp_draft_tokens),
            vram_overhead_bytes=_resolve_vram_overhead_bytes(cfg),
            moe_cache_mib=_resolve_moe_cache_mib(cfg),
            cpu_threads=cpu_threads.from_config(cfg),
            parallel_slots=resolve_parallel_slots(cfg),
            ctx_reserve=_resolve_ctx_reserve(cfg, ctx_reserve),
            vram_margin=vram_margin,
        )
        backend.context_set_by_user = (n_ctx is not None or saved_ctx
                                       or config_key_stored("ctx_reserve"))
        if window < (n_ctx or cfg["n_ctx"]):
            backend.context_note = (f"context {cfg['n_ctx']} held to the {window} "
                                    "the model was trained for")
        return backend

    raise ValueError(
        f"Cannot determine backend for: {model_path}\n"
        "Expected a HuggingFace model directory (contains config.json) "
        "or a .gguf file."
    )


# Shape a model's self-declared name must match to be echoed back to API/GUI
# callers, as an allowlist. Anything else (control characters, newlines, markup,
# a whole absolute path, a paragraph) falls back to the directory name.
_SANE_DISPLAY_NAME = re.compile(r"^[\w.-]+(?:/[\w.-]+)*$")
_MAX_DISPLAY_NAME = 96


def _sane_display_name(value) -> Optional[str]:
    """*value* if it is a plausible model name, else None."""
    if not isinstance(value, str):
        return None
    v = value.strip()
    if not v or len(v) > _MAX_DISPLAY_NAME:
        return None
    return v if _SANE_DISPLAY_NAME.match(v) else None


def model_display_name(model_path: str) -> str:
    """Human-readable model name from path.

    For an HF directory this prefers the model's own ``_name_or_path``, but only
    after checking its shape: the directory may be one an untrusted caller named,
    and this string is handed straight back to API and GUI callers. A value that
    does not look like a model name is dropped in favour of the directory name.
    """
    p = Path(model_path)
    if p.is_dir():
        cfg_file = p / "config.json"
        if cfg_file.exists():
            try:
                cfg = json.loads(cfg_file.read_text())
                declared = _sane_display_name(cfg.get("_name_or_path"))
                if declared:
                    return declared
                if cfg.get("_name_or_path"):
                    logger.debug(
                        "model_display_name: ignoring implausible _name_or_path in "
                        "%s; using the directory name instead", cfg_file)
            except Exception as exc:
                # config.json is optional for the display name only; load()
                # validates it later. Falls back to the directory name, and logs
                # the corrupt config so it is discoverable under --debug.
                logger.debug("model_display_name: unreadable config.json at %s: %s", cfg_file, exc)
        return p.name
    return p.stem


def moe_ram_read_text(read_bytes: int) -> str:
    """The per-token system RAM read of a Mixture-of-Experts load with routed
    experts in system RAM, as every message shows it:
    ``"each token reads only its active experts there (about X.XX GB)"``,
    with GB as 1024 ** 3 bytes."""
    return (f"each token reads only its active experts there "
            f"(about {read_bytes / 1024 ** 3:.2f} GB)")


def placement_moves_layers(placement: Optional[dict]) -> bool:
    """True when an ``Engine.gpu_placement`` dict reports fewer layers on the
    GPU than the model has (some layers run on the CPU). False for a
    placement that only keeps routed experts in system RAM, and for None."""
    if not isinstance(placement, dict):
        return False
    offloaded = placement.get("gpu_layers_offloaded")
    total = placement.get("gpu_layers_total")
    return isinstance(offloaded, int) and isinstance(total, int) and offloaded < total


def describe_gpu_placement(placement: dict) -> str:
    """One phrase naming an ``Engine.gpu_placement`` dict's placement:
    ``"<offloaded>/<total> layers on the GPU"``, followed by ``", the rest on
    the CPU"`` when fewer than all landed there and by ``", the routed experts
    of <n> of <total> layers in system RAM"`` when it carries
    ``moe_cpu_layers``, with ``moe_ram_read_text`` when it carries
    ``moe_ram_read_bytes``."""
    offloaded = placement.get("gpu_layers_offloaded")
    total = placement.get("gpu_layers_total")
    text = f"{offloaded}/{total} layers on the GPU"
    if placement_moves_layers(placement):
        text += ", the rest on the CPU"
    moe = placement.get("moe_cpu_layers")
    if isinstance(moe, int) and moe > 0:
        text += f", the routed experts of {moe} of {total} layers in system RAM"
        read = placement.get("moe_ram_read_bytes")
        if isinstance(read, int) and read > 0:
            text += f"; {moe_ram_read_text(read)}"
    return text


def _uses_choice(device: Optional[str], layers: Optional[int]) -> bool:
    """Whether a load goes on the graphics cards the person chose: not on the CPU, by *device* or with
    no *layers* on a GPU (None: not known), and not on a card *device* names."""
    return layers != 0 and str(device or "").strip().lower() in ("", "auto", "cuda")


class Engine:
    """
    High-level wrapper: loads a backend and streams chat completions.

    Usage:
        engine = Engine(model_path)
        engine.load()
        for tok in engine.chat_stream(messages):
            print(tok, end="", flush=True)
        engine.unload()
    """

    # The reserved context window a reload of this engine did not reach
    # (http_server.grow_context_window); growth to it or more is not tried again.
    context_grow_failed: Optional[int] = None
    # The cards chosen when the model was loaded (card_use.choice), None where it uses none of them.
    loaded_choice: Optional[tuple] = None
    # False when the chosen cards could not be matched for the load, so that it may lie on others too.
    placed_by_choice = True
    # The choice this model was not moved for, though it is not the one it was loaded for.
    move_refused: Optional[tuple] = None
    # True when the most recent generation of the calling thread was ended because it only
    # repeated itself.
    last_repeating = PerThread(False)

    def __init__(
        self,
        model_path: str,
        *,
        mmproj_path: Optional[str] = None,
        n_ctx: Optional[int] = None,
        n_gpu_layers: Optional[int] = None,
        device: Optional[str] = None,
        display_name: Optional[str] = None,
        mtp_enabled: Optional[bool] = None,
        mtp_draft_tokens: Optional[int] = None,
        spec_source: Optional[str] = None,
        spec_draft_tokens: Optional[int] = None,
        spec_draft_model: Optional[str] = None,
        ctx_reserve: Optional[int] = None,
    ) -> None:
        self.model_path = model_path
        self.display_name = display_name or model_display_name(model_path)
        # Every Engine shares the one process-global load lock, so loads
        # serialise across the server, jobs and embeds, not just within a single
        # Engine instance.
        self._load_lock = _LOAD_LOCK
        # The explicit arguments; every setting left as None is read from the
        # config each time the backend is built.
        self._backend_args: dict[str, Any] = dict(
            mmproj_path=mmproj_path,
            n_ctx=n_ctx,
            n_gpu_layers=n_gpu_layers,
            device=device,
            mtp_enabled=mtp_enabled,
            mtp_draft_tokens=mtp_draft_tokens,
            spec_source=spec_source,
            spec_draft_tokens=spec_draft_tokens,
            spec_draft_model=spec_draft_model,
            ctx_reserve=ctx_reserve,
        )
        self._backend = create_backend(model_path, **self._backend_args)
        with _ENGINES_LOCK:
            _ENGINES.add(self)
        self._backend_fresh = True
        self._load_cancel = None
        self.active_requests = 0
        # Set by http_server.switch_engine after a load placed partly on the
        # CPU: a PlacementHeal naming what held the VRAM, else None.
        self.placement_heal = None
        # Set by http_server's recovery reload (reload_after_eviction).
        self.eviction_reload_failed = False
        self.vram_taken_said = False
        self.eviction_reload_replies: Optional[int] = None
        # Set True by http_server.grow_context_window once it reloaded this
        # engine to grow its context window.
        self.context_grow_reloaded = False
        # The largest declared window http_server.fit_context_window sent a
        # window_short status for, 0 for none.
        self.window_short_said = 0
        # Set True by an unload/eviction path for the duration of the native
        # free, so get_engine()/switch_engine()'s fast paths refuse to hand this
        # engine back, and so refuse to let a request pin it, while it is being
        # torn down. A request pins lock-free, after the active_requests==0 check
        # has already passed, so active_requests alone does not close that
        # window.
        self.unloading = False
        # True while load() runs the backend load, under the load lock.
        self.loading = False

    def anew(self) -> Engine:
        """A new unloaded engine of the same model with the same name and explicit
        arguments. A video memory margin this one learned is not carried over."""
        given = {key: value for key, value in self._backend_args.items() if key != "vram_margin"}
        return Engine(self.model_path, display_name=self.display_name, **given)

    @property
    def loaded(self) -> bool:
        return self._backend.loaded

    @property
    def backend_plugin(self) -> Optional[str]:
        """The plugin whose registered inference backend built this engine's
        current backend, or None for a built-in backend."""
        return backend_plugin_of(self._backend)

    def set_load_cancel(self, event) -> None:
        """Install a cancel event on the backend so an in-flight load() can be
        aborted mid-flight when a newer model selection supersedes it (preemptive
        switching). Best-effort: backends that cannot abort a partial load ignore
        it. ``None`` clears it."""
        self._load_cancel = event
        self._backend.set_load_cancel(event)

    def _lease_keys(self) -> tuple:
        """The GPU load lease keys of this engine's load
        (:func:`localm.inference.load_lease.lease_keys`)."""
        from localm.inference import load_lease
        args = getattr(self, "_backend_args", None) or {}
        return load_lease.lease_keys(device=args.get("device"),
                                     n_gpu_layers=args.get("n_gpu_layers"))

    def require_card(self, *, as_it_is: bool = False) -> None:
        """``load_lease.require_card`` for the next :meth:`load`, when it goes on the chosen cards
        (:func:`_uses_choice`). A backend that was loaded before is built anew
        for that load, with the layers the settings have now; with *as_it_is* the backend is loaded
        as it is."""
        from localm.inference import load_lease
        args = getattr(self, "_backend_args", None) or {}
        device = args.get("device")
        layers = getattr(self._backend, "n_gpu_layers", None)
        if isinstance(layers, int) and args and not (as_it_is or getattr(self, "_backend_fresh", True)):
            layers = _wanted_gpu_layers(args.get("n_gpu_layers"), device, localm_config.load_config())
        load_lease.require_card(on_cpu=not _uses_choice(device, layers), llama=isinstance(layers, int))

    def _load_guard(self, *, as_it_is: bool = False):
        """The GPU load lease, then the load lock, each waited for at most
        ``load_lease.LOAD_WAIT_TIMEOUT_S``; raises ``LoadBusyError`` past it, and first
        ``ChosenCardMissingError`` (:meth:`require_card`, which *as_it_is* is for)."""
        from localm.inference import load_lease
        self.require_card(as_it_is=as_it_is)
        if not hasattr(self, "_load_lock"):
            self._load_lock = _LOAD_LOCK
        return load_lease.load_guard(self._load_lock, self._lease_keys(),
                                     purpose=f"loading {getattr(self, 'display_name', 'a model')}")

    def load(self) -> None:
        """Load the model unless it is loaded. Holds the GPU load lease and the
        load lock for the load; raises
        :class:`~localm.inference.load_lease.LoadBusyError` when either is
        still held elsewhere after ``load_lease.LOAD_WAIT_TIMEOUT_S``."""
        if self._backend.loaded:
            return
        with self._load_guard():
            if self._backend.loaded:
                return
            self._kept_load(self._load_locked)

    def cards_moved(self, own: int = 0) -> bool:
        """Whether the person chose other cards since this model was loaded and no request beyond
        *own* holds it, so that its next use loads it there. Reads the settings only."""
        from localm import card_use
        if self.move_refused is not None and not card_use.moved(self.loaded_choice):
            self.move_refused = None
        return (self.loaded and card_use.moved(self.loaded_choice)
                and (self.move_refused is None or card_use.moved(self.move_refused))
                and getattr(self, "active_requests", 0) <= own)

    def may_move(self) -> bool:
        """Whether :meth:`preflight` lets this loaded model be loaded anew on the cards chosen now. When it
        refuses, the model stays for this choice (``move_refused``)."""
        from localm import card_use
        try:
            if not Path(self.model_path).exists():
                raise FileNotFoundError(f"{Path(self.model_path).name} is not there any more")
            self.preflight()
            return True
        except Exception as exc:
            logger.info("%s stays on its graphics cards: %s", self.display_name, exc)
            self.move_refused = card_use.choice()
            return False

    def follow_choice(self) -> None:
        """Load this model anew on the cards chosen now when it lies on others (:meth:`cards_moved`).
        It stays where it is while another load holds the GPU, and when its files or the settings refuse
        the load (:meth:`may_move`). Raises ``ChosenCardMissingError`` before anything is unloaded, and
        what :meth:`load` raises."""
        if not self.cards_moved():
            return
        from localm.inference import load_lease
        self.require_card()
        if not self.may_move():
            return
        try:
            keys = load_lease.acquire(self._lease_keys(), timeout=0, purpose=f"loading {self.display_name}")
        except load_lease.LoadBusyError as exc:
            logger.info("%s stays on its graphics cards for now: %s", self.display_name, exc)
            return
        try:
            self._unload_for_the_move()
            self.load()
        finally:
            load_lease.release(keys)

    def _unload_for_the_move(self) -> None:
        """:meth:`unload`, then wait until the cards this model lay on have its memory again
        (``localm.vram.unload_and_wait``) when one of them is among those chosen now; of a load that says
        what it put on each card, only those that are."""
        from localm import card_use
        from localm.vram import cards_in, cards_of, unload_and_wait
        exact = getattr(getattr(self, "_backend", None), "applied_gpu_split", None)
        cards = (None if getattr(self, "cpu_only_load", False) is True
                 else cards_of(self, among=cards_in(card_use.choice()) if exact else None))
        if cards is None or card_use.apart(self.loaded_choice):
            self.unload()
        else:
            unload_and_wait(self.unload, cards)

    def _kept_load(self, body: Callable[[], None]) -> None:
        """Run *body*, a load of this model made under the load guard, and keep its
        outcome: a failure other than a cancel becomes this model's load notice, a
        success forgets it (and every momentary one). Sets ``loading`` and wakes the
        live feed."""
        self.loading = True
        before = self._notice_parts()
        from localm import card_use
        chosen = card_use.choice()
        try:
            body()
        except ModelLoadCancelled:
            load_notices.loading_again_ended(self.display_name)
            raise
        except Exception as exc:
            self._note_failed_load(exc, self._failed_load_fingerprint(before))
            raise
        else:
            device = (getattr(self, "_backend_args", None) or {}).get("device")
            self.loaded_choice = (chosen if _uses_choice(device, getattr(self._backend, "n_gpu_layers", None))
                                  else None)
            self.move_refused = None
            self.placed_by_choice = not getattr(self._backend, "_gpu_placement_unmatched", False)
            load_notices.loaded(self.display_name)
        finally:
            self.loading = False
            _livefeed.kick("model loaded")

    def _notice_parts(self) -> Optional[dict]:
        """``routing_latch.load_fingerprint_parts`` of this model now, or None when
        they cannot be read."""
        from localm.inference.routing_latch import load_fingerprint_parts
        try:
            return load_fingerprint_parts(self.display_name)
        except Exception as exc:
            logger.debug("load fingerprint parts of %s unreadable: %s", self.display_name, exc)
            return None

    def _failed_load_fingerprint(self, before: Optional[dict]) -> str:
        """The fingerprint a failed load is recorded under: the one of *before*, taken
        when the load began, unless only the model's files differ now (the load itself
        rewrote them), in which case the one of the files as they are now."""
        from localm.inference.routing_latch import FILE_PARTS, fingerprint_of
        after = self._notice_parts()
        if before is None or after is None:
            return fingerprint_of(before) if before is not None else ""
        settings_same = all(before.get(k) == after.get(k)
                            for k in set(before) | set(after) if k not in FILE_PARTS)
        return fingerprint_of(after if settings_same else before)

    def _notice_fingerprint(self) -> str:
        """The load fingerprint of this model now (``routing_latch.load_fingerprint``),
        or "" when it cannot be read."""
        from localm.inference.routing_latch import load_fingerprint
        try:
            return load_fingerprint(self.display_name)
        except Exception as exc:
            logger.debug("load fingerprint of %s unreadable: %s", self.display_name, exc)
            return ""

    def _note_failed_load(self, exc: BaseException, fingerprint: str) -> None:
        """Keep *exc* as this model's load notice for the GUI, unless the load runs in
        a ``load_notices.routed_scope`` of routed (capability routing chose the model)."""
        if load_notices.routed_now():
            return
        load_notices.record(self.display_name, exc, fingerprint=fingerprint)

    def _note_load_again(self) -> None:
        """Say to the GUI that this model is loaded once more, unless capability routing chose it."""
        from localm.inference.backends.gguf import load_again_text
        if not load_notices.routed_now():
            load_notices.loading_again(self.display_name, load_again_text(self.display_name),
                                       fingerprint=self._notice_fingerprint())

    def _load_locked(self) -> None:
        """The body of load(), for a backend that is not loaded yet. Caller
        must hold the load lock. Raises RuntimeError, with the backend unloaded
        again, when the plugin whose inference backend built it no longer has
        that backend registered once the load returns (it was disabled or
        uninstalled during the load)."""
        args = getattr(self, "_backend_args", None)
        if args is not None and not getattr(self, "_backend_fresh", True):
            # A reload builds a new backend: config-read settings take their
            # current values, the explicit arguments are kept, and so is the
            # margin below the video memory budget the old one learned when
            # vram_margins does not hold it.
            margin = getattr(self._backend, "vram_margin", None)
            if isinstance(margin, int) and not (
                    getattr(self._backend, "_vram_gpu_name", None)
                    and getattr(self._backend, "_vram_margin_saved", True)):
                args["vram_margin"] = margin
            else:
                args.pop("vram_margin", None)
            self._backend = create_backend(self.model_path, **args)
            self.require_card(as_it_is=True)
            if getattr(self, "_load_cancel", None) is not None:
                self._backend.set_load_cancel(self._load_cancel)
        self._backend_fresh = False
        self._backend.on_load_again = self._note_load_again
        backend_type = type(self._backend).__name__.replace("Backend", "")
        console.print(
            f"Loading [bold cyan]{self.display_name}[/bold cyan] "
            f"[dim](backend: {backend_type})[/dim]"
        )
        from localm.model_manager.model_scan import unchecked_load_warning
        integrity_warning = unchecked_load_warning(self.model_path, self.display_name)
        if integrity_warning:
            console.print(f"[yellow]Warning: {escape(integrity_warning)}[/yellow]")
        note = getattr(self._backend, "context_note", "")
        if note:
            logger.info("%s: %s", self.display_name, note)
            console.print(f"[dim]  {note}[/dim]")
        self._attach_registered_adapters()
        for path, scale in getattr(self._backend, "adapters", None) or ():
            console.print(f"[dim]  with LoRA adapter {escape(Path(path).name)} "
                          f"(scale {scale:g})[/dim]")
        self._load_backend()

    def _reload_with_adapters(self) -> None:
        """Attach the registered LoRA adapters and load the current backend."""
        self._attach_registered_adapters()
        self._load_backend()

    def _load_backend(self) -> None:
        """Load the current backend. When an inference backend a plugin
        registered built it, raises RuntimeError instead of loading when that
        plugin no longer has the backend registered (disabled or uninstalled),
        and unloads it again and raises when that happened during the load."""
        plugin = self.backend_plugin
        if plugin is not None and not _plugin_backend_registered(plugin):
            raise RuntimeError(
                f"{self.display_name} was not loaded: plugin {plugin!r}, whose "
                f"backend runs it, is disabled")
        self._backend.load()
        if plugin is not None and not _plugin_backend_registered(plugin):
            self._backend.unload()
            raise RuntimeError(
                f"{self.display_name} was not kept loaded: plugin {plugin!r}, "
                f"whose backend runs it, was disabled while it loaded")

    def preflight(self) -> None:
        """Raise the refusals the backend of the next load can decide from the model's
        files and the config alone (``BaseBackend.preflight``), with the registered
        LoRA adapters attached as the load attaches them. Loads nothing, reads no VRAM,
        and does nothing for a backend without ``preflight``. Raises what
        ``create_backend`` and ``_attach_registered_adapters`` raise."""
        fingerprint = self._notice_fingerprint()
        try:
            run = self._next_load_backend("preflight")
            if run is None:
                return
            backend = getattr(run, "__self__", None)
            if backend is not None:
                self._attach_registered_adapters(backend)
            run()
        except Exception as exc:
            if not self.loaded:
                self._note_failed_load(exc, fingerprint)
            raise

    def _next_load_backend(self, method: str) -> Optional[Callable[..., Any]]:
        """The bound *method* of the backend the next load runs, or None when
        this engine's backend has no callable *method*. That backend is the
        current one until its first load; after it, the next load is a reload,
        so it is a backend built as ``_load_locked`` builds one for a reload
        (the explicit arguments, the config as it is now) with the registered
        LoRA adapters attached. Raises what ``create_backend`` and
        ``_attach_registered_adapters`` raise."""
        if not callable(getattr(self._backend, method, None)):
            return None
        args = getattr(self, "_backend_args", None)
        if args is None or getattr(self, "_backend_fresh", True):
            return getattr(self._backend, method)
        backend = create_backend(self.model_path, **args)
        self._attach_registered_adapters(backend)
        found = getattr(backend, method, None)
        return found if callable(found) else None

    def _attach_registered_adapters(self, backend=None) -> None:
        """Give a GGUF backend (*backend*, default this engine's) the LoRA
        adapters currently attached to this engine's registered model, so a
        load applies the attachments as they are now. Applies only when
        ``display_name`` is a registered model whose file is this engine's
        ``model_path``. Raises
        :class:`~localm.inference.backends.base.AdapterLoadError` when an
        attached adapter's registry entry is unusable."""
        from localm.inference.backends.gguf import GgufBackend
        if backend is None:
            backend = self._backend
        if not isinstance(backend, GgufBackend):
            return
        from localm.model_manager import AdapterError, get_model_adapters, get_model_info
        from .backends.base import AdapterLoadError
        try:
            info = get_model_info(self.display_name)
            if info is None or Path(str(info[0])).resolve() != Path(self.model_path).resolve():
                return
            attached = get_model_adapters(self.display_name)
        except AdapterError as exc:
            raise AdapterLoadError(str(exc)) from exc
        backend.adapters = [(os.path.abspath(p), float(s)) for p, s in attached]

    @property
    def applied_adapters(self) -> list:
        """The LoRA adapters the loaded model runs with, as ``{"name", "scale"}``
        (the adapter file's name, never its full path); empty when none is
        applied or the backend does not report any."""
        applied = getattr(self._backend, "applied_adapters", None)
        if not isinstance(applied, (list, tuple)):
            return []
        return [{"name": Path(str(a.get("path", ""))).name, "scale": a.get("scale")}
                for a in applied if isinstance(a, dict)]

    def unload(self) -> None:
        try:
            self._backend.unload()
        finally:
            _livefeed.kick("model unloaded")

    @property
    def effective_ctx_max(self):
        """Resolved context ceiling of the last load (VRAM-derived when
        ctx_auto is on), or None when unknown / not loaded yet."""
        return getattr(self._backend, "effective_ctx_max", None)

    @property
    def reply_reserve(self) -> Optional[int]:
        """Tokens of the context capacity the loaded model's reply always takes
        (a diffusion model's reply canvas), or None when the reply grows into
        whatever room is left."""
        return getattr(self._backend, "reply_reserve", None)

    @property
    def encoder_decoder(self) -> bool:
        """True when the loaded model encodes its whole prompt in one pass
        before decoding (a T5 GGUF); its context capacity is then that pass's
        prompt limit."""
        return bool(getattr(self._backend, "encoder_decoder", False))

    @property
    def gpu_placement(self) -> Optional[dict]:
        """Where the last load's transformer layers actually ended up: GPU vs
        CPU. ``{"gpu_layers_offloaded": N, "gpu_layers_total": M, "degraded":
        bool}`` when the backend can report it (GgufBackend, once a load has
        completed and the model's true layer count is known), else None -
        e.g. before any load, or for a backend that places layers itself
        without a layer-count knob (HF's device_map="auto").

        ``moe_cpu_layers`` is present when the load kept the routed experts of
        that many layers in system RAM (a Mixture-of-Experts model with
        n_cpu_moe, configured or chosen by auto sizing).

        ``degraded`` is True whenever fewer than the full layer count landed
        on the GPU or any layer's experts stayed in system RAM, whatever the
        reason (VRAM-constrained auto-sizing, or an explicit partial
        n_gpu_layers or n_cpu_moe): a caller of /v1/models/load has no
        visibility into the server's own config either way, so this is
        reported unconditionally rather than only for the auto-sized case, and
        a load response can tell a full GPU load from a silent CPU fallback."""
        offloaded = getattr(self._backend, "gpu_layers_offloaded", None)
        total = getattr(self._backend, "gpu_layers_total", None)
        if offloaded is None or not total:
            return None
        moe = getattr(self._backend, "moe_cpu_layers", 0)
        moe = moe if isinstance(moe, int) and moe > 0 else 0
        placement = {
            "gpu_layers_offloaded": offloaded,
            "gpu_layers_total": total,
            "degraded": offloaded < total or moe > 0,
        }
        if moe:
            placement["moe_cpu_layers"] = moe
            read = getattr(self._backend, "moe_ram_read_bytes", None)
            if isinstance(read, int) and read > 0:
                placement["moe_ram_read_bytes"] = read
        untold = getattr(self._backend, "untold_cards", None)
        if isinstance(untold, list) and untold:
            placement["untold_cards"] = list(untold)
        held_by = getattr(self._backend, "held_by", None)
        if isinstance(held_by, dict) and placement["degraded"]:
            placement["held_by"] = dict(held_by)
        return placement

    @property
    def cpu_only_load(self) -> bool:
        """True when the last load handed the backend 0 GPU layers, which a
        GGUF backend runs with no GPU device at all (weights, KV cache,
        vision projector and draft model on the CPU), so unloading it frees
        no VRAM. False for a backend that does not report its GPU layer
        count, and for any load that offloaded a layer."""
        offloaded = getattr(self._backend, "gpu_layers_offloaded", None)
        return type(offloaded) is int and offloaded == 0

    def full_offload_vram_bytes(self) -> Optional[int]:
        """Free VRAM the next load needs for every layer to go on the GPU, as
        the backend of the next load sizes it (``full_offload_vram_bytes`` of
        a GGUF backend, from :meth:`_next_load_backend`), or None for a backend
        that does not size its GPU layers, or when the backend cannot answer.
        Blocking: reads the config and the model file and may take a GPU
        reading."""
        size = self._next_load_backend("full_offload_vram_bytes")
        return size() if size is not None else None

    def configured_gpu_layers(self) -> Optional[int]:
        """The GPU layer count the next load uses as configured
        (``configured_gpu_layers`` of the next load's GGUF backend, from
        :meth:`_next_load_backend`); None when auto sizing decides it or the
        backend does not size GPU layers. Reads the config."""
        configured = self._next_load_backend("configured_gpu_layers")
        if configured is None:
            return None
        answer = configured()
        return answer if isinstance(answer, int) else None

    def predict_placement(self, free_vram: Optional[int] = None,
                          total_vram: Optional[int] = None,
                          ram_available: Optional[int] = None,
                          ram_total: Optional[int] = None) -> Optional[dict]:
        """What the next load would place where, as the backend of the next
        load sizes it (``predict_placement`` of a GGUF backend, from
        :meth:`_next_load_backend`), without loading; None for a backend that
        cannot predict it or when it cannot answer. Blocking: reads the config
        and the model file and may take a GPU and a RAM reading."""
        predict = self._next_load_backend("predict_placement")
        if predict is None:
            return None
        answer = predict(free_vram, total_vram, ram_available, ram_total)
        return answer if isinstance(answer, dict) else None

    def worker_vram_bytes(self) -> Optional[int]:
        """Dedicated VRAM the loaded model's worker process holds now
        (``gpu_usage.process_gpu_memory`` of the backend's worker), or None
        when the backend runs no worker process, the platform has no
        per-process counter (anything but Windows), or the reading fails.
        Blocking: queries the OS performance counters."""
        runner = getattr(self._backend, "_runner", None)
        pid = getattr(runner, "pid", None) if runner is not None else None
        if type(pid) is not int:
            return None
        from localm import gpu_usage
        reading = gpu_usage.process_gpu_memory(pid)
        if reading is None or reading[0] <= 0:
            return None
        return int(reading[0])

    def gpu_offload_needs(self) -> Optional[tuple[int, int]]:
        """``(full, minimum)`` free VRAM the next load needs: every layer on
        the GPU as the backend plans it, and the least demanding placement
        that still keeps every layer there (a Mixture-of-Experts model with
        every expert in system RAM; the full figure for any other model). From
        ``gpu_offload_needs`` of the backend of the next load (from
        :meth:`_next_load_backend`); for a backend with only
        ``full_offload_vram_bytes``, that figure twice; None when neither
        answers. Blocking: reads the config and the model file and may take a
        GPU reading."""
        needs = self._next_load_backend("gpu_offload_needs")
        if needs is not None:
            answer = needs()
            return answer if isinstance(answer, tuple) else None
        full = self.full_offload_vram_bytes()
        return (full, full) if full is not None else None

    @property
    def ctx_reserve(self) -> int:
        """Tokens of context the backend's next load keeps usable (its
        ``ctx_reserve``), 0 for a backend without that setting."""
        value = getattr(self._backend, "ctx_reserve", 0)
        return value if isinstance(value, int) and not isinstance(value, bool) else 0

    def can_reserve_context(self) -> bool:
        """True when the backend sizes its load for a reserved context window
        (a GGUF backend that keeps a KV cache), so :meth:`reserve_context`
        changes its next load."""
        backend = self._backend
        if not callable(getattr(backend, "ctx_reserve_limit", None)):
            return False
        no_kv = getattr(backend, "_keeps_no_kv_cache", None)
        return not (callable(no_kv) and no_kv())

    def context_reserve_limit(self) -> tuple[Optional[int], Optional[str]]:
        """``(tokens, reason)`` from ``ctx_reserve_limit`` of the backend of
        the next load (:meth:`_next_load_backend`): the largest window a load
        may keep usable and what sets it ("trained", "n_ctx_max" or
        "auto_cap"); ``(None, None)`` for a backend without it. Reads the
        config and the model file's header."""
        limit = self._next_load_backend("ctx_reserve_limit")
        answer = limit() if limit is not None else None
        return answer if isinstance(answer, tuple) else (None, None)

    def reserve_context(self, tokens: int) -> None:
        """Make the next load keep at least *tokens* of context usable: the
        backend's ``ctx_reserve`` is raised to *tokens* now (so its sizing
        answers for that window) and when it is rebuilt at its next load. Does
        not reload a loaded model."""
        args = getattr(self, "_backend_args", None)
        if args is not None:
            args["ctx_reserve"] = int(tokens)
        backend: Any = self._backend
        if hasattr(backend, "ctx_reserve"):
            backend.ctx_reserve = int(tokens)
        self._backend_fresh = False

    @property
    def live_context(self) -> Optional[dict]:
        """``{"n_ctx": int, "kv_in_vram": bool}`` for the loaded model's live
        context as its worker last reported it (at load and after each reply),
        or None for a backend that does not report it or before a load."""
        context = getattr(self._backend, "live_context", None)
        return dict(context) if isinstance(context, dict) else None

    def refresh_live_context(self) -> Optional[dict]:
        """:attr:`live_context` after the backend read it again from its
        worker (``refresh_live_context``), for a backend that can; else as
        last reported. Blocks on a worker round trip: call it off the event
        loop."""
        refresh = getattr(self._backend, "refresh_live_context", None)
        if callable(refresh):
            refresh()
        return self.live_context

    @property
    def kv_cache_type(self) -> Optional[str]:
        """The KV cache element type the backend loads with
        (``localm.kv_cache.KV_CACHE_TYPES``), or None for a backend that has no
        such setting."""
        kind = getattr(self._backend, "kv_cache_type", None)
        return kind if isinstance(kind, str) else None

    @property
    def gpu_sizing(self) -> Optional[dict]:
        """How the last load chose its GPU layer count (the backend's
        ``last_gpu_sizing``: ``mode``, ``layers``, ``n_ctx`` and, for an
        auto-sized load, the free/total/model/KV/overhead bytes it was sized
        against), or None for a backend that does not size layers or before
        any load."""
        sizing = getattr(self._backend, "last_gpu_sizing", None)
        return dict(sizing) if isinstance(sizing, dict) else None

    @property
    def vram_load_bytes(self) -> Optional[int]:
        """Free VRAM the last load took, measured from trusted device-global
        readings before and after it (the backend's ``vram_load_bytes``), or
        None for a backend that does not measure it, when the readings were
        not trusted, or before the measurement finished."""
        held = getattr(self._backend, "vram_load_bytes", None)
        return held if type(held) is int and held > 0 else None

    @property
    def mmap_state(self) -> Optional[dict]:
        """What the last load did with memory-mapping, or None when the backend
        did not report it: ``use_mmap`` (the setting: auto, on or off), ``mmap``
        (bool, whether the model was memory-mapped), ``mmap_from_disk`` (bool,
        True when ``auto`` mapped it while the weights it keeps in system RAM
        may not fit in available RAM) and ``mmap_cpu_from_disk`` (bool, True
        when those weights are read by CPU layers on every token). ``mmap_note``
        is the one-line description
        (``mmap_setting.describe_mmap``), present only when there is something
        to say; for ``mmap_cpu_from_disk`` it is the backend's disk-speed
        warning (``mmap_disk_note``) when it has one, and
        ``mmap_cpu_read_bytes`` / ``mmap_ram_available_bytes`` /
        ``mmap_headroom_bytes`` carry its sizes (the RAM kept free beside the
        weights) when the load's mmap decision knew them. A ``use_mmap`` off load
        whose weights did not fit available RAM also carries
        ``mmap_ram_short`` True, and its warning as ``mmap_note``. An ``auto``
        load that reads its weights into memory beyond the free RAM carries
        ``mmap_read_beyond_ram`` True and, when that read failed so the model
        was memory-mapped instead, ``mmap_read_failed`` True, each with its
        warning as ``mmap_note``."""
        effective = getattr(self._backend, "effective_use_mmap", None)
        if effective is None:
            return None
        setting = getattr(self._backend, "use_mmap", "auto")
        forced = (setting == "auto" and bool(effective) and bool(
            getattr(self._backend, "mmap_forced_by_ram", False)))
        cpu = forced and bool(getattr(self._backend, "mmap_cpu_from_disk", False))
        state = {"use_mmap": setting, "mmap": bool(effective),
                 "mmap_from_disk": forced, "mmap_cpu_from_disk": cpu}
        note = describe_mmap(setting, bool(effective), forced, cpu)
        disk = getattr(self._backend, "mmap_disk_note", "")
        if cpu and isinstance(disk, str) and disk:
            note = disk
            decision = getattr(self._backend, "last_mmap_decision", None)
            read = getattr(decision, "cpu_read_bytes", None)
            if read is None:
                read = getattr(decision, "host_bytes", None)
            avail = getattr(decision, "ram_available", None)
            if isinstance(read, int) and isinstance(avail, int):
                from .backends.llamacpp._sizing import HOST_RAM_HEADROOM_BYTES
                state["mmap_cpu_read_bytes"] = read
                state["mmap_ram_available_bytes"] = avail
                state["mmap_headroom_bytes"] = HOST_RAM_HEADROOM_BYTES
        short = getattr(self._backend, "mmap_ram_short_note", "")
        if isinstance(short, str) and short:
            if setting == "off":
                state["mmap_ram_short"] = True
                note = short
            elif setting == "auto" and getattr(self._backend, "mmap_read_failed", False):
                state["mmap_read_failed"] = True
                note = short
            elif setting == "auto" and not effective:
                state["mmap_read_beyond_ram"] = True
                note = short
        if note:
            state["mmap_note"] = note
        return state

    @property
    def last_finish_reason(self) -> str:
        """Why the most recent generation ended: "stop" (model finished) or
        "length" (the max_tokens budget ran out, or the reply only repeated itself:
        ``last_repeating``). Backends that cannot tell
        report "stop". A GGUF backend answers for the generation that last ran
        on the calling thread."""
        if self.last_repeating:
            return "length"
        return getattr(self._backend, "last_finish_reason", "stop")

    @property
    def last_grammar_dropped(self) -> bool:
        """True when the most recent generation was made without the grammar
        it was given (a GGUF model whose grammar sampler faulted, answering a
        lazy grammar unconstrained); False when the grammar was applied, none
        was given, or the backend does not say. A GGUF backend answers for the
        generation that last ran on the calling thread."""
        return getattr(self._backend, "last_grammar_dropped", False) is True

    @property
    def streams_waiting(self) -> int:
        """Generations queued behind one already running on the model; 0 for a
        backend that does not queue."""
        waiting = getattr(self._backend, "streams_waiting", 0)
        return waiting if isinstance(waiting, int) and not isinstance(waiting, bool) else 0

    @property
    def parallel_slots(self) -> int:
        """How many requests the loaded model answers at the same time (the
        last load's figure while unloaded); 1 for a backend without slots."""
        slots = getattr(self._backend, "parallel_slots", 1)
        return slots if isinstance(slots, int) and not isinstance(slots, bool) and slots > 0 else 1

    @property
    def supports_images(self) -> bool:
        """True when the active backend can actually see image input. For HF
        this is only accurate once the model is loaded (see can_be_multimodal)."""
        return getattr(self._backend, "supports_images", False)

    @property
    def supports_audio(self) -> bool:
        """True when the active backend can actually take audio input. Like
        :attr:`supports_images`, only accurate once the model is loaded."""
        return getattr(self._backend, "supports_audio", False)

    @property
    def can_be_multimodal(self) -> bool:
        """True when the backend class could support images, so it is worth
        loading the model to find out. False for text-only backends (GGUF)."""
        return getattr(self._backend, "can_be_multimodal", False)

    @property
    def supports_mtp(self) -> bool:
        """True when the loaded model has active Multi-Token Prediction (MTP) heads."""
        return getattr(self._backend, "supports_mtp", False)

    def mtp_usage(self) -> Optional[dict]:
        """MTP figures for the reply that just finished (see GgufBackend.last_mtp_usage),
        or None when the backend reports none."""
        usage = getattr(self._backend, "last_mtp_usage", None)
        return usage if isinstance(usage, dict) else None

    def draft_model_on_gpu(self) -> Optional[bool]:
        """Where the loaded backend placed its draft model: True on the GPU,
        False on the CPU or when no draft model stayed loaded, None when the
        backend has no draft placement."""
        placed = getattr(self._backend, "draft_model_on_gpu", None)
        return placed if isinstance(placed, bool) else None

    def draft_model_status(self) -> str:
        """The loaded backend's draft-model source status ("ok", "ok-cpu" or
        why the draft model is off), "" without a draft source."""
        status = getattr(self._backend, "draft_status", "")
        return status if isinstance(status, str) else ""

    def draft_step_costs(self) -> Optional[dict]:
        """The step costs the loaded backend measured for its n-gram or
        draft-model source (``StepCosts.report()``) plus ``observed_ms``, the
        corrected step milliseconds of each draft length seen so far ({} when
        none), or None when it measured none."""
        rep = getattr(self._backend, "last_speculation", None)
        if not isinstance(rep, dict):
            return None
        costs = rep.get("costs")
        if not isinstance(costs, dict):
            return None
        observed = rep.get("observed_ms")
        return {**costs, "observed_ms": observed if isinstance(observed, dict) else {}}

    def speculation_usage(self) -> Optional[dict]:
        """Speculative-drafting figures for the reply that just finished, for
        any draft source (see GgufBackend.last_speculation_usage), or None when
        the backend reports none."""
        usage = getattr(self._backend, "last_speculation_usage", None)
        return usage if isinstance(usage, dict) else None

    def count_tokens(self, text: str) -> int:
        """
        Return the number of tokens in *text* using the loaded backend's
        tokenizer.  Falls back to a chars-÷-4 heuristic when the model is
        not yet loaded.
        """
        return self._backend.count_tokens(text)

    def count_messages_tokens(self, messages: list[dict]) -> int:
        """
        Return the number of tokens in a list of structured messages,
        including chat template formatting.
        """
        return self._backend.count_messages_tokens(without_notes(messages))

    def count_messages_tokens_exact(self, messages: list[dict]) -> Optional[int]:
        """The count of ``count_messages_tokens`` when it is the model's own
        tokenizer and chat template (waiting behind a live generation for it);
        None when only an estimate is possible. Never an estimate."""
        exact = getattr(self._backend, "count_messages_tokens_exact", None)
        n = exact(without_notes(messages)) if callable(exact) else None
        return n if isinstance(n, int) and not isinstance(n, bool) else None

    def refresh_context_capacity(self) -> Optional[int]:
        """:meth:`context_capacity` after the loaded backend recomputed its
        context ceiling from the memory available now (its
        ``refresh_ctx_ceiling``, when it has one). Blocks on a request to the
        model's worker: call it off the event loop."""
        refresh = getattr(self._backend, "refresh_ctx_ceiling", None)
        if callable(refresh) and self.loaded:
            refresh()
        return self.context_capacity()

    def context_capacity(self) -> Optional[int]:
        """Maximum token capacity of the loaded model's context window.

        Prefers the RESOLVED ceiling from the last load (VRAM-derived under
        ctx_auto), then the configured ceiling, then the base window. A load
        whose resolved ceiling is 0 with ``n_ctx_max`` 0 has no ceiling: its
        window grows to the model's trained window (the backend's
        ``_trained_ctx``), or without a bound (None) when that is unknown.
        Returns None only for no ceiling or when nothing is loaded or
        resolvable."""
        b = self._backend
        eff = getattr(b, "effective_ctx_max", None)
        if isinstance(eff, int) and eff > 0:
            return eff
        if eff == 0 and getattr(b, "n_ctx_max", None) == 0:
            trained = getattr(b, "_trained_ctx", None)
            window = trained() if callable(trained) else None
            return window if isinstance(window, int) else None
        for attr in ("n_ctx_max", "_n_ctx_max", "n_ctx", "_n_ctx"):
            v = getattr(b, attr, None)
            if isinstance(v, int) and v > 0:
                return v
        llm = getattr(b, "_llm", None)
        try:
            n = llm.n_ctx() if llm is not None else None
            return int(n) if n else None
        except Exception:
            return None

    def _embed_via_dedicated(self, texts: list[str]) -> list[list[float]]:
        """Embed with the small DEDICATED on-device embedding model
        (:mod:`localm.inference.embedder`), or raise with the one command that
        fixes it. Raises rather than returning the chat model's own vectors: RAG
        catches this and degrades to lexical-only BM25 with a warning, which beats
        blending unusable vectors into its 50/50 lexical+vector score."""
        from localm.inference.embedder import embed_texts
        vecs = embed_texts(list(texts))
        if vecs is not None:
            return vecs
        raise NotImplementedError(
            "No embedding model available. Run 'localm setup-embeddings' (or "
            "set net_mode=allow) to enable semantic search; memory and RAG use "
            "lexical BM25 until then.")

    def embeds_via_dedicated(self) -> bool:
        """True when :meth:`embed` serves vectors from the dedicated on-device
        embedder rather than this engine's own model. For an HF checkpoint the
        answer is only final once the weights are loaded."""
        return getattr(self._backend, "can_embed", True) is False

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Return embedding vectors for a list of texts.

        A backend that can genuinely embed its own loaded model (a HuggingFace
        encoder / sentence-transformer) is used directly. Anything that cannot is
        served by a small DEDICATED on-device embedding model
        (:mod:`localm.inference.embedder`). Two backends cannot, for different
        reasons and at different times:

        - the bundled GGUF chat backend NEVER can (``can_embed = False``, a fixed
          class attribute: the ctypes binding exposes no create_embedding), which
          is known up front, so the large chat model is not loaded just to fail;
        - the HF backend can only tell once the weights are LOADED, because it
          depends on what the checkpoint is: an encoder can embed, a chat decoder
          cannot (see ``HFBackend.can_embed``).

        So the capability is checked TWICE, before AND after the load. An HF chat
        decoder reports the "unknown" True while unloaded, and checking only
        before the load would send it straight to ``backend.embed()``, returning
        mean-pooled chat vectors that cannot separate related from unrelated text
        to both /v1/embeddings and RAG. Raises ``NotImplementedError`` only when
        no embedding path is available at all.
        """
        if getattr(self._backend, "can_embed", True) is False:
            return self._embed_via_dedicated(texts)
        if not self._backend.loaded:
            with self._load_guard(as_it_is=True):
                if not self._backend.loaded:
                    self._kept_load(self._load_backend)
        if getattr(self._backend, "can_embed", True) is False:
            # Only knowable now (HF): the loaded checkpoint is a chat decoder,
            # so the dedicated embedder is substituted, and the substitution is
            # logged rather than left invisible.
            logger.debug(
                "%s is not an embedding model; embedding via the dedicated "
                "on-device embedder instead", self.display_name)
            return self._embed_via_dedicated(texts)
        return self._backend.embed(texts)

    @property
    def supports_grammar(self) -> bool:
        """True when the active backend can actually constrain generation to a
        grammar. See ``BaseBackend.supports_grammar`` for why the default denies."""
        return getattr(self._backend, "supports_grammar", False)

    @property
    def supports_raw_prompt(self) -> bool:
        """True when the active backend takes a raw prompt (see
        ``BaseBackend.supports_raw_prompt``)."""
        return bool(getattr(self._backend, "supports_raw_prompt", False))

    @property
    def supports_logprobs(self) -> bool:
        """True when the active backend can report token log probabilities."""
        return bool(getattr(self._backend, "supports_logprobs", False))

    def unsupported_sampling(self, options: dict) -> list:
        """The names of the sampling *options* (``{name: value}`` for ``min_p``,
        ``presence_penalty``, ``frequency_penalty`` and the fields of the optional
        samplers in use) the active backend cannot apply."""
        return self._backend.unsupported_sampling(options)

    def sampler_refusal(self, names: list) -> Optional[str]:
        """See ``BaseBackend.sampler_refusal``."""
        return self._backend.sampler_refusal(names)

    def validate_grammar(self, grammar: Optional[str], *, lazy: bool = False) -> None:
        """Up-front grammar validation, delegated to the backend.

        Raises :class:`GrammarUnsupportedError` when the backend cannot apply a
        grammar at all - or, with *lazy*, cannot apply it LAZILY - and
        :class:`InvalidGrammarError` when it can but this grammar will not parse.
        Either way the request path turns it into a clean 4xx instead of
        generating text that silently ignores the constraint.

        *lazy* is forwarded rather than interpreted here: only the backend knows
        whether it can honour trigger-gated enforcement, and only some backends
        can answer that honestly at all (see ``BaseBackend.validate_grammar``).

        Called unconditionally, never probed with ``getattr``: the method lives on
        ``BaseBackend`` and denies by default, so a backend with no grammar
        support refuses rather than skipping validation."""
        self._backend.validate_grammar(grammar, lazy=lazy)

    def _until_repeating(self, pieces: Iterator[str], watch: RepeatWatch) -> Iterator[str]:
        """*pieces* as they are, until *watch* finds that the reply only repeats itself:
        the generation is then ended and ``last_repeating`` True."""
        self.last_repeating = False
        size = 0
        try:
            for piece in pieces:
                yield piece
                size += len(piece)
                if watch.feed(piece):
                    self.last_repeating = True
                    logger.info("reply of %s ended after %d characters: it only repeated itself",
                                self.display_name, size)
                    return
        finally:
            close = getattr(pieces, "close", None)
            if close is not None:
                close()

    def chat_stream(
        self,
        messages: list[dict],
        *,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        top_k: Optional[int] = None,
        repeat_penalty: Optional[float] = None,
        grammar: Optional[str] = None,
        grammar_lazy: bool = False,
        grammar_triggers: Optional[list[str]] = None,
        seed: Optional[int] = None,
        on_status: Optional[Callable[[str], None]] = None,
        thinking: Optional[bool] = None,
        min_p: Optional[float] = None,
        presence_penalty: Optional[float] = None,
        frequency_penalty: Optional[float] = None,
        logprobs: Optional[int] = None,
        on_logprobs: Optional[Callable[[list], None]] = None,
        cache_prompt: Optional[bool] = None,
        raw_prompt: Optional[str] = None,
        repeat_penalty_source: Optional[str] = None,
        samplers: Optional[dict] = None,
    ) -> Iterator[str]:
        """Stream the reply to *messages*, or with *raw_prompt* the continuation
        of that text, tokenised as given with no chat template (*messages* are
        then not sent to the model). A raw prompt to a backend whose
        :attr:`supports_raw_prompt` is False raises :class:`UnsupportedInputError`
        before anything loads. ``thinking=False`` asks a reasoning
        model to answer without its reasoning channel; ``None`` leaves the
        model's default. *min_p*, *presence_penalty* and *frequency_penalty* are
        passed to the backend only when set; check :meth:`unsupported_sampling`
        first. *logprobs* and *on_logprobs* are passed only when *logprobs* is
        set; check :attr:`supports_logprobs` first. *samplers* holds the optional
        samplers in use (``samplers.Resolution.values``) and is passed on only when
        not empty; none is ever added here. ``cache_prompt=False`` is
        passed on (see the backend's ``chat_stream``); ``None`` and ``True`` keep
        the prompt cache. The other parameters default to the config values.

        A reply that only repeats itself (``textnorm.RepeatWatch``) is ended:
        ``last_repeating`` is then True and ``last_finish_reason`` "length".

        Each call writes one DEBUG line with the sampling the backend gets:
        ``sampling: model=<name> temperature=<t> top_p=<p> top_k=<k>
        repeat_penalty=<r> (<source>)`` (then `` samplers=<fields>`` when there are
        any), where *source* is
        *repeat_penalty_source* when given, else ``client`` for a given
        *repeat_penalty* and ``server default`` for the configured one."""
        if raw_prompt is not None and not self.supports_raw_prompt:
            from localm.inference.backends.base import UnsupportedInputError
            raise UnsupportedInputError(RAW_PROMPT_UNSUPPORTED_MESSAGE)
        # Auto-reload if the model was unloaded, under the GPU load lease and
        # the load lock, re-checking inside them.
        if not self._backend.loaded:
            with self._load_guard(as_it_is=True):
                if not self._backend.loaded:
                    if on_status is not None:
                        on_status(LOADING_MODEL_STATUS)
                    console.print(
                        f"[dim]Reloading [bold]{self.display_name}[/bold]…[/dim]"
                    )
                    self._kept_load(self._reload_with_adapters)

        cfg = localm_config.load_config()
        temperature = temperature if temperature is not None else cfg["temperature"]
        top_p = top_p if top_p is not None else cfg["top_p"]
        top_k = top_k if top_k is not None else cfg["top_k"]
        source = repeat_penalty_source or (
            "client" if repeat_penalty is not None else "server default")
        repeat_penalty = repeat_penalty if repeat_penalty is not None else cfg["repeat_penalty"]
        logger.debug("sampling: model=%s temperature=%s top_p=%s top_k=%s "
                     "repeat_penalty=%s (%s)%s", self.display_name, temperature,
                     top_p, top_k, repeat_penalty, source,
                     f" samplers={samplers}" if samplers else "")
        if thinking and grammar and not grammar_lazy:
            thinking = None   # a grammar from the first token leaves no room for reasoning
        extra: dict = {"thinking": thinking} if thinking is not None else {}
        for key, value in (("min_p", min_p), ("presence_penalty", presence_penalty),
                           ("frequency_penalty", frequency_penalty)):
            if value is not None:
                extra[key] = value
        if logprobs is not None:
            extra["logprobs"] = logprobs
            extra["on_logprobs"] = on_logprobs
        if cache_prompt is False:
            extra["cache_prompt"] = False
        if raw_prompt is not None:
            extra["raw_prompt"] = raw_prompt
        if samplers:
            extra["samplers"] = samplers
        # Normalise model-internal control markers (harmony and Gemma channel
        # tags, and similar) once here, so every backend inherits it. The GGUF
        # backend also scrubs internally and scrub_stream is idempotent; the HF
        # backend relies on this pass alone.
        typedtext.hand_fields(messages)
        messages = without_notes(messages)
        if raw_prompt is not None:
            typedtext.hand(raw_prompt)
        from localm.inference.gbnf import think_exit_marker
        watch = RepeatWatch(think_exit_marker(grammar_lazy, grammar_triggers))
        return typedtext.remembering_reply(self._until_repeating(scrub_stream(self._backend.chat_stream(
            messages,
            max_tokens=max_tokens if max_tokens is not None else cfg["max_tokens"],
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            repeat_penalty=repeat_penalty,
            grammar=grammar,
            grammar_lazy=grammar_lazy,
            grammar_triggers=grammar_triggers,
            seed=seed,
            on_status=on_status,
            **extra,
        )), watch))

    def __enter__(self) -> Engine:
        self.load()
        return self

    def __exit__(self, *_) -> None:
        self.unload()
