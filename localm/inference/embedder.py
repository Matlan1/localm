# SPDX-License-Identifier: AGPL-3.0-or-later
"""
On-device text embeddings via a DEDICATED embedding GGUF, on the bundled runtime.

This module loads a small, dedicated embedding model (bge / nomic, ~25-90 MB) into
its OWN llama.cpp model + context in EMBEDDINGS mode, independent of whatever chat
model is loaded, so semantic retrieval (RAG hybrid search, agent memory) works on
the default GGUF runtime with consistent quality and without disturbing the chat
model. The bundled GGUF chat backend cannot embed at all (``backends/gguf.py``,
``can_embed=False``).

It is a process-wide, lazily-loaded singleton (``get_embedder`` / ``embed_texts``):
one small model is loaded once and shared by every caller (chat memory, coder
memory, /v1/embeddings). Loading serialises on the engine's process-global load lock
so it never races a chat-model load onto the GPU.

Provisioning (``resolve_embedding_model_path``): the ``embedding_model`` config key
is either a filesystem path, a registered model name, or a known key (default
``bge-small-en-v1.5``). A known model missing from ``<home>/models/embeddings/`` is
downloaded on demand, gated by the network policy: automatically only under
``net_mode=allow``, and the default one, when ``embedding_model`` is not set, only
while no usable embedding model is registered; otherwise the user runs
``localm setup-embeddings`` or the GUI's download action, which ``off`` allows only with
``net_allow_model_downloads``.
When no embedding model can be resolved, callers degrade to lexical-only retrieval;
the reason is recorded for ``last_error()`` (what the GUI's RAG-embedding status
reads) on every resolve attempt, not only when a load is actually attempted. A
registered model can name something real and still not be usable HERE, because
this embedder loads a single GGUF file only; a HuggingFace-format pull (a
directory of shards, not a GGUF) is served by ``inference/backends/hf.py``'s
``HFBackend`` when such a checkpoint is loaded as the primary model instead.

The native load (and every ``embed()`` call - it hits ``llama_decode``, the
same abort-prone native call class) runs inside an ISOLATED CHILD PROCESS
(``_embedder_runner.py``), not in this process, so a native driver failure that
``abort()``s in C cannot take this process down. ``GGUFEmbedder`` below is the
raw, unguarded native loader (constructed only inside that child);
``IsolatedEmbedder`` is the parent-side handle ``get_embedder()`` returns.
"""

from __future__ import annotations

import atexit
import ctypes
import math
import re
import threading
import time
from pathlib import Path
from typing import Callable, Optional

from localm import cpu_threads
from localm import livefeed as _livefeed
from localm import pathscrub
from localm.cancellation import Cancelled
from localm.debuglog import dedup_native_stderr, logger
from localm.inference import load_notices, pretokenizer_guard
from localm.inference.backends.llamacpp._sizing import VramSizingMixin
from localm.inference.rerank_pairs import VocabSpecials, build_pair

# Known small embedding models, keyed by friendly name -> (hf_repo, filename).
# embedding_model may also name any GGUF path or a registered model.
KNOWN_EMBEDDING_MODELS = {
    "bge-small-en-v1.5": (
        "CompendiumLabs/bge-small-en-v1.5-gguf", "bge-small-en-v1.5-q4_k_m.gguf"),
    "nomic-embed-text-v1.5": (
        "nomic-ai/nomic-embed-text-v1.5-GGUF", "nomic-embed-text-v1.5.Q4_K_M.gguf"),
}
DEFAULT_EMBEDDING_MODEL = "bge-small-en-v1.5"

# (repo, filename) -> (commit, sha256) of the file a known embedding model is
# downloaded as: the download is made from that commit and the file is deleted and
# refused when its sha256 differs.
_EMBEDDING_PINS = {
    ("CompendiumLabs/bge-small-en-v1.5-gguf", "bge-small-en-v1.5-q4_k_m.gguf"): (
        "d32f8c040ea3b516330eeb75b72bcc2d3a780ab7",
        "363a0a4855dff6c653e06efe3209157debcf7f74e52d0d7c71e2747cd523043e"),
    ("nomic-ai/nomic-embed-text-v1.5-GGUF", "nomic-embed-text-v1.5.Q4_K_M.gguf"): (
        "0188c9bf409793f810680a5a431e7b899c46104c",
        "d4e388894e09cf3816e8b0896d81d265b55e7a9fff9ab03fe8bf4ef5e11295ac"),
}


# A file name whose maker says "English" ("bge-base-en-v1.5", "gte-small-en").
_ENGLISH_NAME_RE = re.compile(r"[-_.]en(?=[-_.]|$)", re.IGNORECASE)


def is_english_only(model_path: str) -> bool:
    """Whether the embedding model file *model_path* was made for English alone: one of
    KNOWN_EMBEDDING_MODELS, or a file named so."""
    name = Path(model_path or "").name.lower()
    return (any(name == file.lower() for _repo, file in KNOWN_EMBEDDING_MODELS.values())
            or _ENGLISH_NAME_RE.search(name) is not None)


def known_embedding_model_for_sha256(digest: str) -> Optional[str]:
    """The KNOWN_EMBEDDING_MODELS key whose pinned file has sha256 *digest*
    (case-insensitive), else None: identifies a known embedding model by its
    file, whatever it is registered or named as."""
    want = str(digest or "").lower()
    if not want:
        return None
    for key, file_id in KNOWN_EMBEDDING_MODELS.items():
        pin = _EMBEDDING_PINS.get(file_id)
        if pin is not None and pin[1].lower() == want:
            return key
    return None


# HF endpoint for embedding-model downloads. The ambient HF_ENDPOINT /
# HF_HUB_ENDPOINT env vars are not read.
_HF_ENDPOINT = "https://huggingface.co"

# llama.cpp LLAMA_POOLING_TYPE_* values. UNSPECIFIED (-1) is llama.cpp's own
# default and means the model's declared pooling decides.
_POOLING_UNSPECIFIED = -1
_POOLING_NONE = 0
_POOLING_MEAN = 1
_POOLING_CLS = 2
_POOLING_LAST = 3
# Reranker / classifier pooling: the sequence's score(s) come from the model's
# classification head. Never a user choice for embeddings (not in _POOLING_BY_NAME).
_POOLING_RANK = 4

# Pooling settings a user may choose (config embedding_pooling). auto is not a
# llama.cpp value: it is resolved per-model against what the GGUF declares.
POOLING_AUTO = "auto"
_POOLING_BY_NAME = {"none": _POOLING_NONE, "mean": _POOLING_MEAN,
                    "cls": _POOLING_CLS, "last": _POOLING_LAST}
_POOLING_NAMES = {v: k for k, v in _POOLING_BY_NAME.items()}
_POOLING_NAMES[_POOLING_RANK] = "rank"
POOLING_CHOICES = [POOLING_AUTO, *_POOLING_BY_NAME]

# Pooling used when embedding_pooling was never configured: MEAN for every
# declaration (CLS, MEAN, unspecified) except LAST, which resolves to LAST. An
# explicit choice, including an explicit mean, always wins over this.
_POOLING_DEFAULT = _POOLING_MEAN
# Marks embedding_pooling as never configured, distinct from both an explicit
# numeric override and POOLING_AUTO (which follows whatever the model declares).
# Internal only, and never offered in POOLING_CHOICES.
_POOLING_UNSET = "unset"
# The isolated worker sizes the embedding window to the loaded model's own
# native training context (llama_model_n_ctx_train, read once the model handle
# exists - see GGUFEmbedder.__init__). _EMBED_CTX_CEILING caps that auto-sized
# window; an explicit n_ctx argument wins outright over the auto-sized value.
_EMBED_CTX_CEILING = 2048
# Used only when a model's native window cannot be read at all: the API call
# fails, or it returns an implausible value <= 0.
_EMBED_CTX_FALLBACK = 512


def _resolve_embed_ctx(native_ctx_train: int) -> int:
    """Cap the model's declared training window *native_ctx_train* at
    _EMBED_CTX_CEILING, or return _EMBED_CTX_FALLBACK when the model does not
    usefully declare one (<= 0)."""
    return min(native_ctx_train, _EMBED_CTX_CEILING) if native_ctx_train > 0 else _EMBED_CTX_FALLBACK


# The largest batch (in TEXTS, not tokens) this embedder will try to pack into
# one native multi-sequence llama_decode call. See _choose_n_seq_max.
_EMBED_BATCH_TARGET = 32

# Query / document pairs sent to the isolated worker in one rerank call. Each
# call has its own worker timeout, so a long document list is sent in chunks.
RERANK_PAIRS_PER_CALL = 32

# Times IsolatedEmbedder._call_worker checks the worker and respawns it when
# dead before it calls whatever runner is there.
_RESPAWN_ATTEMPTS = 3

# IsolatedEmbedder.stop(): how long it waits for the call holding the worker to
# leave, and how often it kills the worker again meanwhile.
_STOP_TIMEOUT = 30.0
_STOP_POLL = 0.5


def configure_embed_context(cp, n_ctx: int, n_seq_max: int, pooling_type: int):
    """Fill a llama_context_params for EMBEDDING and return it.

    kv_unified: ONE shared KV cache across the sequences of a batch, instead of
    llama.cpp's default of carving n_ctx into n_seq_max private slices.
    _pack_groups bounds a group by its SUMMED token count against n_ctx, which
    is the budget a shared cache requires.
    """
    cp.n_ctx = n_ctx
    cp.n_batch = n_ctx
    cp.n_ubatch = n_ctx      # non-causal encode needs ubatch >= seq len
    cp.n_seq_max = n_seq_max
    cp.kv_unified = True
    cp.embeddings = True
    cp.pooling_type = pooling_type
    return cp


def _choose_n_seq_max(n_ubatch: int, target_max: int = _EMBED_BATCH_TARGET) -> int:
    """How many sequences a multi-sequence embed batch may use, for a context
    whose n_ubatch is *n_ubatch*.

    An ``n_seq_max`` that does not evenly divide its context's ``n_ubatch``
    makes llama.cpp hit an uncatchable native
    ``GGML_ASSERT(ggml_can_mul_mat(a, b))`` abort() *during context creation*,
    before any batch is submitted, so the value returned here must always
    divide *n_ubatch* exactly. This is a property of the (n_seq_max, n_ubatch)
    pair, not of the model.

    Searches powers of two descending from *target_max*, returning the first
    that evenly divides n_ubatch, and falls back to 1, which always divides."""
    n = target_max
    while n > 1:
        if n_ubatch % n == 0:
            return n
        n //= 2
    return 1


def resolve_pooling_setting(spec: object) -> object:
    """Map the ``embedding_pooling`` config value to a llama.cpp pooling int,
    POOLING_AUTO for per-model resolution, or _POOLING_UNSET when nothing was
    configured (see _effective_pooling for what that resolves to). An
    unrecognised value warns and returns _POOLING_UNSET; it never fails the
    load."""
    if spec is None:
        return _POOLING_UNSET
    text = str(spec).strip().lower()
    if not text:
        return _POOLING_UNSET
    if text == POOLING_AUTO:
        return POOLING_AUTO
    if text in _POOLING_BY_NAME:
        return _POOLING_BY_NAME[text]
    logger.warning(
        "embedding_pooling=%r is not one of %s; using the default",
        spec, ", ".join(POOLING_CHOICES))
    return _POOLING_UNSET


def declared_pooling_type(model, api) -> Optional[int]:
    """The pooling type the GGUF itself DECLARES (``<arch>.pooling_type``), or
    None when it declares none. Read from model metadata, so it needs no context.

    Best-effort and never raises: a model that declares nothing, or metadata
    that cannot be read, returns None and is debug-logged, and the caller then
    keeps its configured pooling."""
    try:
        if not api.has_model_meta_api():
            logger.debug("llama.dll exports no metadata reader; cannot read the "
                         "model's declared pooling type")
            return None
        arch = api.llama_model_meta_val_str(model, "general.architecture")
        if not arch:
            return None
        raw = api.llama_model_meta_val_str(model, f"{arch}.pooling_type")
        if raw is None:
            return None
        value = int(str(raw).strip())
        # A model that explicitly declares UNSPECIFIED is reported the same as
        # an absent key, so auto falls back to MEAN.
        return None if value == _POOLING_UNSPECIFIED else value
    except Exception as e:
        logger.debug("could not read the declared pooling type (%s: %s)",
                     type(e).__name__, e)
        return None


def _effective_pooling(requested: object, declared: Optional[int]) -> int:
    """Resolve the pooling actually used:
    - UNSET (nothing configured) resolves to MEAN, except when the model
      declares LAST-token pooling, which resolves to LAST;
    - an explicit choice (a real pooling int, including an explicit "mean") is
      returned as-is, never overridden;
    - AUTO honours what the model declares, falling back to MEAN when it
      declares nothing usable;
    - a model that declares RANK pooling (a reranker) always resolves to RANK,
      whatever was requested."""
    if declared == _POOLING_RANK:
        return _POOLING_RANK
    if requested == _POOLING_UNSET:
        return _POOLING_LAST if declared == _POOLING_LAST else _POOLING_DEFAULT
    if requested != POOLING_AUTO:
        return int(requested)
    if declared in (_POOLING_MEAN, _POOLING_CLS, _POOLING_LAST):
        return declared
    return _POOLING_DEFAULT


def pooling_name(value: Optional[int]) -> str:
    if value is None:
        return "not declared"
    return _POOLING_NAMES.get(value, f"type {value}")


def _embeddings_dir() -> Path:
    from localm import models_folder
    from localm.config import home_dir
    return models_folder.own_folder(home_dir()) / "embeddings"


_URL_SCHEME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]+://")


def _current_spec() -> str:
    """The ``embedding_model`` config value, defaulted and stripped - the
    identity ``resolve_embedding_model_path`` resolves from, and the same
    identity ``_LOAD_FAILED_SPEC``/``_set_resolve_outcome``/``get_embedder``
    compare against to tell "still the same broken spec" from "the config
    changed"."""
    from localm.config import load_config
    return str(load_config().get("embedding_model") or DEFAULT_EMBEDDING_MODEL).strip()


def _current_spec_if_readable() -> Optional[str]:
    """``_current_spec()``, or None when config.json exists but could not be
    read (``load_config_checked`` then returns the defaults, which do not say
    what the user configured)."""
    from localm.config import load_config_checked
    cfg, read_ok = load_config_checked()
    if not read_ok:
        return None
    return str(cfg.get("embedding_model") or DEFAULT_EMBEDDING_MODEL).strip()


def _nonlocal_spec_reason(spec: str) -> Optional[str]:
    """Why *spec* is not something this module may hand to the filesystem, or
    None if it is fine. Purely LEXICAL - no syscall - so it can run first.

    ``embedding_model`` accepts exactly three shapes: a KNOWN_EMBEDDING_MODELS
    key, a registered model name, or a LOCAL GGUF path. A UNC/device path and a
    URL are none of those and are refused here.

    The UNC/device half delegates to pathsafe's shared predicate, which also
    covers the mixed separator spellings (``\\/host\\share``) Windows resolves
    as UNC. The URL-scheme regex requires TWO or more scheme characters, so a
    Windows drive letter can never match: ``C://models/x.gguf`` stays a path
    while ``http://``, ``file://`` and ``smb://`` are caught."""
    from localm.pathsafe import is_unc_or_device_path
    if is_unc_or_device_path(spec):
        return ("it is a UNC or device path; only a local filesystem path, a "
                "known key, or a registered model name is allowed")
    if _URL_SCHEME_RE.match(spec):
        return "it is a URL, not a local file path"
    return None


def reranker_as_embedding_model(spec: str) -> str:
    """Why *spec* (a registered model name or a local GGUF path) names a
    reranker and so cannot be the embedding model; an empty string when it does
    not, or when that cannot be told without loading it.

    Reads the registry and, for a registered embedding entry without a stored
    ``reranker`` flag or for a local GGUF path, the model file's header (see
    ``entry_is_reranker`` and ``gguf_reranker_state``). A UNC/device path or a
    URL is never opened."""
    from localm.config import load_registry
    from localm.model_manager.registry import entry_is_reranker, gguf_reranker_state

    entry = load_registry().get(spec)
    if isinstance(entry, dict) and entry_is_reranker(spec, entry):
        return (f"'{spec}' is a reranker: it scores query and document pairs "
                "(localm rerank), it does not produce embeddings. Choose an "
                "embedding model.")
    if _nonlocal_spec_reason(spec):
        return ""
    path = Path(spec).expanduser()
    if path.is_file() and gguf_reranker_state(path) is True:
        return (f"'{path.name}' is a reranker GGUF: it scores query and document "
                "pairs (localm rerank), it does not produce embeddings. Choose an "
                "embedding model.")
    return ""


def embedding_model_refusal(spec: str) -> str:
    """Why *spec* cannot be the ``embedding_model`` setting; an empty string
    when it can.

    Accepted: a KNOWN_EMBEDDING_MODELS key, a registered model whose recorded
    type is ``embedding`` or ``unknown`` (or that records no type) and is not a
    reranker, and a local file that is not a reranker and whose own GGUF header
    types it ``embedding`` (or cannot be read as GGUF metadata). Refused: a
    reranker (see :func:`reranker_as_embedding_model`), a registered model of
    another recorded type, a local GGUF file whose header types it as another
    model type (a chat model among them), and a UNC/device path or URL. A name
    that names nothing yet is not refused here (see
    :func:`embedding_model_unresolved`). Every writer of the ``embedding_model``
    setting calls this before it writes. Reads the registry and may stat *spec*
    and read a GGUF header; run it off the event loop."""
    spec = (spec or "").strip()
    if not spec or spec in KNOWN_EMBEDDING_MODELS:
        return ""
    from localm.config import load_registry
    from localm.model_manager import has_recorded_model_type
    entry = load_registry().get(spec)
    if isinstance(entry, dict):
        kind = entry.get("model_type")
        if has_recorded_model_type(entry) and kind not in ("embedding", "unknown"):
            return (f"'{spec}' is registered as a {kind} model, not an embedding "
                    "model. Choose an embedding model, or if it is one, run "
                    f"'localm set-type {spec} embedding' first.")
        return reranker_as_embedding_model(spec)
    bad = _nonlocal_spec_reason(spec)
    if bad:
        return f"'{spec}' cannot be the embedding model: {bad}."
    path = Path(spec).expanduser()
    if not path.is_file():
        return ""
    from localm.model_manager.registry import gguf_file_model_type
    kind = gguf_file_model_type(path)
    if kind is not None and kind not in ("embedding", "unknown"):
        return (f"'{path.name}' is not an embedding model: its GGUF header marks "
                f"it as a {kind} model. Choose an embedding model, or if it is "
                "one, register it with 'localm add <path>' and run "
                "'localm set-type <name> embedding' first.")
    return reranker_as_embedding_model(spec)


def embedding_model_unresolved(spec: str) -> str:
    """A warning when *spec* names nothing that exists right now (no known key,
    no registered model, no file at that path); an empty string otherwise. A
    UNC/device path or URL is never opened (it gets no warning here; see
    :func:`embedding_model_refusal`). Reads the registry and may stat *spec*;
    run it off the event loop."""
    spec = (spec or "").strip()
    if not spec or spec in KNOWN_EMBEDDING_MODELS or _nonlocal_spec_reason(spec):
        return ""
    from localm.config import load_registry
    if spec in load_registry() or Path(spec).expanduser().is_file():
        return ""
    return (f"'{spec}' names no registered model, no GGUF file and no known "
            f"embedding model ({', '.join(sorted(KNOWN_EMBEDDING_MODELS))}) "
            "right now; memory and Knowledge cannot embed until it does.")


def _set_resolve_outcome(spec: str, reason: Optional[str]) -> None:
    """The ONE place any RESOLVE-side code may touch ``_LAST_ERROR`` - never
    assigned directly anywhere else in this module below this point. Every
    resolve-side writer (``_record_resolve_failure``, ``_record_resolve_success``,
    and ``_download_known``'s two policy-decline branches) routes through this
    single choke point.

    *spec* is the ``embedding_model`` config value the CALLER is currently
    resolving - required, not optional: it is what distinguishes a stale
    failure latched for an abandoned spec from a live one for the spec
    actually configured now.

    Suppression applies ONLY when *spec* matches the latched
    ``_LOAD_FAILED_SPEC`` exactly, and then covers both outcomes: a successful
    resolve and a resolve FAILURE for that spec are both discarded. A resolve
    outcome for ANY OTHER spec is never suppressed, regardless of what is
    latched. What is latched otherwise changes only on an ACTUAL new load
    attempt for a MATCHING spec (``get_embedder()``'s own except/success
    branches), a load attempt for a DIFFERENT spec (which clears the stale
    latch itself - see ``get_embedder()``), or an explicit
    ``reset_embedder()``."""
    global _LAST_ERROR
    if _LOAD_FAILED_SPEC is not None and _LOAD_FAILED_SPEC == spec:
        return
    _LAST_ERROR = reason


def _record_resolve_failure(spec: str, reason: str) -> None:
    """Record *reason* as the current resolve failure for *spec* (subject to
    ``_set_resolve_outcome``'s guard), and log it - WARNING the first time
    this exact reason is seen, DEBUG on repeats of the same one.

    ``resolve_embedding_model_path`` can run on every single ``embed_texts()``
    call while no embedder is loaded, so an unchanged misconfiguration re-hits
    this function on every embed. ``last_error()`` carries the reason on every
    call regardless of the log level."""
    global _LAST_RESOLVE_WARNED
    _set_resolve_outcome(spec, reason)
    if _LAST_RESOLVE_WARNED != reason:
        logger.warning(reason)
        _LAST_RESOLVE_WARNED = reason
    else:
        logger.debug(reason)


def _record_resolve_success(spec: str) -> None:
    """Clear a prior RESOLVE failure once *spec* resolves (subject to
    ``_set_resolve_outcome``'s guard), so ``last_error()`` stops reporting it,
    and clear the warn-dedup entry so a later, DIFFERENT misconfiguration
    warns again."""
    global _LAST_RESOLVE_WARNED
    _set_resolve_outcome(spec, None)
    _LAST_RESOLVE_WARNED = None


def resolve_embedding_model_path(*, allow_download: Optional[bool] = None,
                                  on_progress=None, on_bytes=None,
                                  spec: Optional[str] = None) -> Optional[str]:
    """Resolve the configured embedding model to a GGUF path, or None.

    *spec*, when given, is resolved instead of the ``embedding_model`` config
    value (stripped), without reading or writing the config.

    ``on_progress(text)``, when given, receives a line every few seconds while
    a known model downloads, naming the bytes received so far, and
    ``on_bytes(done, total)`` the same as numbers (*total* None when unknown). A
    ``Cancelled`` raised by one of them ends the download and is raised here; what was
    received stays, and the next download goes on from there.

    Order: an explicit filesystem path -> a registered model name -> a known key
    (downloaded into <home>/models/embeddings if missing and the net policy allows).
    ``allow_download`` overrides the policy (used by ``localm setup-embeddings`` to
    force the fetch); the default downloads only under net_mode 'allow'
    (``netpolicy.automatic_download_allowed``), and an unset ``embedding_model``
    not while a usable embedding model is registered.
    ``allow_download=True`` also re-hashes an already-present known model file
    against its pin and fetches it again when it differs; every other call
    trusts a present file without reading it.

    Every failure to resolve is recorded via ``last_error()`` (see
    ``_record_resolve_failure``/``_record_resolve_success``) - including a
    registered model that names something real but is not a single GGUF file
    (almost always a HuggingFace-format pull: a directory of safetensors shards,
    not a file)."""
    spec = _current_spec() if spec is None else spec.strip()
    if not spec:
        return None

    # 0. Refuse a non-local spec BEFORE any filesystem call: a single is_file()
    #    on a UNC path reaches the Windows SMB redirector. Returns None,
    #    recording and logging what was refused.
    bad = _nonlocal_spec_reason(spec)
    if bad:
        _record_resolve_failure(
            spec,
            # Not {spec!r}: repr() doubles the separators in a Windows path,
            # which pathscrub does not recognise.
            f"ignoring embedding_model '{spec}': {bad}. Use a known key "
            f"{tuple(KNOWN_EMBEDDING_MODELS)}, a registered model name, or a "
            "local GGUF path.")
        return None

    # 1. An explicit path to a GGUF.
    p = Path(spec).expanduser()
    if p.is_file():
        _record_resolve_success(spec)
        return str(p)

    # 2. A registered model name. A text encoder (a component of image, video and
    #    music generation) is never an embedding model.
    try:
        from localm.config import load_registry
        _entry = load_registry().get(spec)
    except Exception as e:
        logger.debug("could not read the registry for %s: %s", spec, e)
        _entry = None
    if isinstance(_entry, dict) and _entry.get("model_type") == "text-encoder":
        _record_resolve_failure(
            spec,
            f"embedding_model '{spec}' is a text encoder for image, video and music "
            "generation, not an embedding model. Use a known key "
            f"{tuple(KNOWN_EMBEDDING_MODELS)}, a registered embedding model, or a "
            "local GGUF path.")
        return None
    #    A registered hit that does not resolve to a single FILE
    #    is reported as a distinct outcome from not being registered at all; a
    #    HuggingFace-format model lands as a DIRECTORY, and get_model_info's
    #    contract is exists (file or directory), not is-a-loadable-GGUF.
    registered_not_gguf = None   # None: no registry hit; else bool, is it a directory
    try:
        from localm.model_manager.registry import get_model_info
        info = get_model_info(spec)
        if info:
            path = info[0] if isinstance(info, tuple) else info
            # Same ordering rule as step 0: refuse a UNC/device path BEFORE any
            # stat. A UNC hit falls through exactly as an absent entry does.
            from localm.pathsafe import is_unc_or_device_path
            if path and not is_unc_or_device_path(str(path)):
                p2 = Path(path)
                if p2.is_file():
                    _record_resolve_success(spec)
                    return str(path)
                try:
                    registered_not_gguf = p2.is_dir()
                except OSError:
                    # A stat that fails differently from the is_file() above (a
                    # permission error, a race with a delete) is still a real
                    # registry hit, of unknown shape: reported generically
                    # rather than letting the exception escape.
                    registered_not_gguf = False
    except Exception:
        pass

    # 3. A known embedding-model key.
    known = KNOWN_EMBEDDING_MODELS.get(spec)
    if not known:
        # Neither branch uses {spec!r} - see the step-0 refusal above.
        if registered_not_gguf is not None:
            kind = ("a directory (a HuggingFace-format model)"
                    if registered_not_gguf else "not a single file")
            reason = (
                f"embedding_model '{spec}' is registered but resolves to {kind}, "
                "not a GGUF file. This dedicated embedder only loads a GGUF "
                f"embedding model: pick a known key {tuple(KNOWN_EMBEDDING_MODELS)}, "
                "a registered GGUF model, or a local .gguf path. A HuggingFace "
                "embedding checkpoint is used directly when loaded as the primary "
                "model instead, not via embedding_model.")
        else:
            reason = (
                f"embedding_model '{spec}' is not a path, a registered model, or "
                f"a known key {tuple(KNOWN_EMBEDDING_MODELS)}.")
        _record_resolve_failure(spec, reason)
        return None
    repo, filename = known
    dest = _embeddings_dir() / filename
    damaged = None
    if not dest.is_file():
        registered = _registered_known_file(repo, filename, verify=allow_download is True)
        if registered:
            _record_resolve_success(spec)
            return registered
    if dest.is_file():
        damaged = _pin_mismatch(dest, _EMBEDDING_PINS.get((repo, filename))) \
            if allow_download is True else None
        if damaged is None:
            _record_resolve_success(spec)
            return str(dest)
        from localm.model_manager import is_shared_model_path
        if is_shared_model_path(dest):
            _set_resolve_outcome(spec, f"{damaged}; localm did not put {dest} there")
            return None
        logger.warning("%s; fetching it again", damaged)
    result = _download_known(spec, repo, filename, dest, allow_download,
                             on_progress=on_progress, on_bytes=on_bytes)
    if result:
        from localm.model_manager.placing import note_own
        note_own(Path(result))
        _record_resolve_success(spec)
    return result


def configured_model_path() -> Optional[str]:
    """The GGUF file the configured ``embedding_model`` names on disk, found in
    the same order as :func:`resolve_embedding_model_path` (a path, a registered
    model name, a known key already downloaded), or None. Records no outcome in
    ``last_error()``, downloads nothing and takes no embedder lock."""
    spec = _current_spec()
    if not spec or _nonlocal_spec_reason(spec):
        return None
    p = Path(spec).expanduser()
    if p.is_file():
        return str(p)
    try:
        from localm.model_manager.registry import get_model_info
        from localm.pathsafe import is_unc_or_device_path
        info = get_model_info(spec)
        if info:
            path = info[0] if isinstance(info, tuple) else info
            if path and not is_unc_or_device_path(str(path)) and Path(path).is_file():
                return str(path)
    except Exception:
        logger.debug("configured_model_path: registry lookup failed", exc_info=True)
    known = KNOWN_EMBEDDING_MODELS.get(spec)
    if known:
        dest = _embeddings_dir() / known[1]
        if dest.is_file():
            return str(dest)
        return _registered_known_file(known[0], known[1])
    return None


def _no_progress(_line: str) -> None:
    """An ``on_progress`` that shows nothing."""


def _download_progress_class(label: str, on_progress, every: float = 2.0, on_bytes=None):
    """A ``tqdm_class`` for ``hf_hub_download`` that draws no bar and passes
    ``on_progress`` a line naming *label* and the bytes received, and ``on_bytes`` the
    bytes received and expected, at most every *every* seconds. An error one of them
    raises is logged and ignored, except ``Cancelled``, which ends the download."""
    import time as _time
    from huggingface_hub.utils.tqdm import tqdm as _hf_tqdm

    class _Reporter(_hf_tqdm):
        def __init__(self, *args, **kwargs):
            self._report_total = kwargs.get("total")
            self._report_done = kwargs.get("initial") or 0
            self._report_transfer = 0
            self._report_at = 0.0
            kwargs["disable"] = True
            super().__init__(*args, **kwargs)

        def _report(self):
            now = _time.monotonic()
            if now - self._report_at < every:
                return
            self._report_at = now
            done = int(max(self._report_done, self._report_transfer, 0))
            if self._report_total:
                done = min(done, int(self._report_total))
            try:
                on_progress(download_progress_line(label, done, self._report_total))
                if on_bytes is not None:
                    on_bytes(done, self._report_total)
            except Cancelled:
                raise
            except Exception as e:
                logger.debug("download progress callback raised: %s", e)

        def update(self, n=1):
            self._report_done += n or 0
            self._report()
            return super().update(n)

        def update_transfer(self, n=1):
            """Network bytes received: a Xet download completes its file-level
            bar only at the end, so these carry the progress in between."""
            self._report_transfer += n or 0
            self._report()
            return None

        def set_transfer_postfix_str(self, postfix="", refresh=False):
            """The transfer-speed postfix huggingface_hub sets alongside
            update_transfer; not reported."""
            return None

    return _Reporter


def download_progress_line(label: str, done: int, total: Optional[int]) -> str:
    """``"Downloading <label>: 12 of 130 MB (9%)..."``, or without the total
    when it is unknown."""
    mb = 1024 * 1024
    if total:
        return (f"Downloading {label}: {done // mb} of {total // mb} MB "
                f"({min(100, done * 100 // total)}%)...")
    return f"Downloading {label}: {done // mb} MB..."


def file_sha256(path: Path) -> str:
    """The hex sha256 of the file at *path*."""
    import hashlib
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _registered_known_file(repo: str, filename: str,
                           verify: bool = False) -> Optional[str]:
    """The path of a registered model whose file has the name *filename* of a
    known embedding model, or None. When the registry recorded a sha256 for the
    entry it must equal the pinned one; with no recorded digest the file is
    hashed against the pin only when *verify* is true (the same rule as a
    present downloaded file). Never raises."""
    pin = _EMBEDDING_PINS.get((repo, filename))
    try:
        from localm.config import load_registry
        from localm.pathsafe import is_unc_or_device_path
        reg = load_registry()
        entries = list(reg.items()) if isinstance(reg, dict) else []
    except Exception:
        logger.debug("could not read the registry for %s", filename, exc_info=True)
        return None
    for _name, entry in entries:
        if not isinstance(entry, dict):
            continue
        raw = entry.get("path")
        if not isinstance(raw, str) or not raw or is_unc_or_device_path(raw):
            continue
        p = Path(raw)
        recorded = str(entry.get("sha256") or "").lower()
        same_file = pin is not None and bool(recorded) and recorded == pin[1].lower()
        try:
            if not p.is_file() or (p.name.lower() != filename.lower() and not same_file):
                continue
        except OSError:
            continue
        if pin is not None:
            if recorded:
                if recorded != pin[1].lower():
                    continue
            elif verify and _pin_mismatch(p, pin) is not None:
                continue
        return str(p)
    return None


def embedding_download_refusal() -> Optional[str]:
    """None when the network policy (net_mode, net_deny, net_allow) lets the
    Download button for the embedding model be offered, else the reason it does not.
    Looks nothing up; pressing the button runs the full check."""
    from localm.netpolicy import download_offer_refusal
    return download_offer_refusal(_HF_ENDPOINT)


def usable_registered_embedding_models() -> list[str]:
    """Names of the registered models this embedder could load: a GGUF file with a
    readable header, recorded as an embedding model (or, with no recorded type or
    type ``unknown``, typed as one by its header) and no reranker
    (``entry_is_reranker``). Reads the registry and model file headers; never
    raises."""
    names: list[str] = []
    try:
        from localm.config import load_registry
        entries = list(load_registry().items())
    except Exception:
        logger.debug("could not read the registry for embedding models", exc_info=True)
        return []
    for name, entry in entries:
        try:
            if isinstance(entry, dict) and _usable_as_embedder(str(name), entry):
                names.append(str(name))
        except Exception:
            logger.debug("could not inspect the registered model %s", name, exc_info=True)
    return names


def _usable_as_embedder(name: str, entry: dict) -> bool:
    from localm.model_manager import has_recorded_model_type
    from localm.model_manager.registry import (entry_is_reranker, gguf_file_model_type,
                                               gguf_reranker_state)
    from localm.pathsafe import is_unc_or_device_path
    kind = entry.get("model_type") if has_recorded_model_type(entry) else "unknown"
    raw = entry.get("path")
    if kind not in ("embedding", "unknown") or not isinstance(raw, str) or not raw \
            or is_unc_or_device_path(raw):
        return False
    path = Path(raw)
    if not path.is_file():
        return False
    header = gguf_file_model_type(path)
    if header is None:
        return False
    if kind == "embedding":
        return not entry_is_reranker(name, entry)
    return header == "embedding" and gguf_reranker_state(path) is not True


def _embedding_model_chosen(spec: str) -> bool:
    """Whether somebody set ``embedding_model`` (in the app, with
    ``localm setup-embeddings``, ``localm config``, config.json), as opposed to the
    default applying."""
    from localm.config import config_key_stored
    return spec != DEFAULT_EMBEDDING_MODEL or config_key_stored("embedding_model")


def _blocks_default_download(spec: str) -> list[str]:
    """The usable registered embedding models on account of which the unset default
    *spec* is not downloaded unasked; [] when it may be."""
    return [] if _embedding_model_chosen(spec) else usable_registered_embedding_models()


def _pin_mismatch(path: Path, pin: Optional[tuple]) -> Optional[str]:
    """Why the file at *path* is not the file *pin* (``(commit, sha256)``)
    names, or None when it is that file or *pin* is None."""
    if pin is None:
        return None
    try:
        actual = file_sha256(path)
    except OSError as e:
        return f"the embedding model file {path.name} could not be read ({e})"
    if actual == pin[1].lower():
        return None
    return (f"the embedding model file {path.name} has sha256 {actual}, not the "
            f"pinned {pin[1]}")


def _download_pinned(name: str, repo: str, filename: str, dest: Path,
                     pin: tuple, extra: dict, on_bytes=None) -> Optional[str]:
    """Download the pinned file into a scratch folder beside *dest*, check its
    sha256 and only then move it to *dest*, so a file that fails the check or is
    interrupted mid-check never sits at *dest*. A download that was stopped or broke off
    stays in the scratch folder and goes on from there the next time. While another
    download of this process runs, *on_bytes* gets how much is there, and can stop the
    wait. Raises RuntimeError on a mismatch."""
    import shutil

    from huggingface_hub import hf_hub_download

    from localm.model_manager.pull import _ensure_hf_resumable_download
    from localm.model_source_credentials import get_hf_token
    while not _PINNED_DOWNLOAD_LOCK.acquire(timeout=0.5):
        if on_bytes is not None:
            on_bytes(partial_download_bytes(name), 0)
    try:
        if dest.is_file() and _pin_mismatch(dest, pin) is None:
            return str(dest)
        scratch = _scratch_folder(dest)
        scratch.mkdir(parents=True, exist_ok=True)
        _ensure_hf_resumable_download()
        try:
            got = Path(hf_hub_download(repo, filename, local_dir=str(scratch),
                                       endpoint=_HF_ENDPOINT, revision=pin[0],
                                       token=get_hf_token(), **extra))
            return _put_in_place(name, got, dest, pin)
        finally:
            if not _partials(scratch):
                shutil.rmtree(scratch, ignore_errors=True)
    finally:
        _PINNED_DOWNLOAD_LOCK.release()


def _put_in_place(name: str, got: Path, dest: Path, pin: tuple) -> str:
    """Check the sha256 of *got* and move it to *dest*. Another program that downloaded the
    same file can hold it or be first; that is waited for, up to 5 seconds. Raises
    RuntimeError on a mismatch and OSError when the file cannot be moved."""
    import os
    tries_left = 20
    while True:
        try:
            if dest.is_file() and _pin_mismatch(dest, pin) is None:
                return str(dest)
            actual = file_sha256(got)
            if actual == pin[1].lower():
                os.replace(got, dest)
                return str(dest)
            got.unlink(missing_ok=True)
            raise RuntimeError(
                f"the downloaded embedding model {name!r} has sha256 {actual}, not the "
                f"pinned {pin[1]}; it was not kept")
        except OSError:
            if not tries_left:
                raise
            tries_left -= 1
            time.sleep(0.25)


_PINNED_DOWNLOAD_LOCK = threading.Lock()


def _scratch_folder(dest: Path) -> Path:
    return dest.with_name(f".download-{dest.name}")


def _partials(scratch: Path) -> list[Path]:
    return [p for p in scratch.rglob("*.incomplete") if p.is_file()] if scratch.is_dir() else []


#: The size of the file each known embedding model is downloaded as.
EMBEDDING_FILE_BYTES = {"bge-small-en-v1.5": 24_808_576, "nomic-embed-text-v1.5": 84_106_624}


def partial_download_bytes(name: str) -> int:
    """How much of the known embedding model *name* a stopped download left; 0 when
    nothing. Never raises."""
    try:
        _repo, filename = KNOWN_EMBEDDING_MODELS[name]
        return max((p.stat().st_size for p in _partials(_scratch_folder(_embeddings_dir() / filename))), default=0)
    except (KeyError, OSError):
        return 0


def _download_known(name: str, repo: str, filename: str, dest: Path,
                    allow_download: Optional[bool], *,
                    on_progress=None, on_bytes=None) -> Optional[str]:
    """Fetch a known embedding GGUF, gated by the network policy.

    Every failure path also records into ``last_error()``; both policy
    branches below route through the SAME ``_set_resolve_outcome`` choke
    point, so its spec-aware guard applies here too (*name* is that spec,
    since this is only ever called with the ``spec`` a caller in
    ``resolve_embedding_model_path`` was already resolving). The two
    policy-gated branches log at INFO regardless of whether the write is
    skipped; only the download-failure branch warns, deduped the same way as
    ``resolve_embedding_model_path``'s own WARNING-worthy failures."""
    from localm.netpolicy import (automatic_download_allowed, download_refusal,
                                  downloads_allowed_when_off, network_mode)
    mode = network_mode()
    probe_only = allow_download is False
    automatic = automatic_download_allowed()
    registered = (_blocks_default_download(name)
                  if allow_download is None and automatic else [])
    if allow_download is None:
        allow_download = automatic and not registered
    if registered:
        reason = (
            f"embedding model {name!r} not present, and not downloaded because another "
            f"embedding model is registered ({', '.join(registered[:3])}); pick that one "
            "as the embedding model in Settings, or download "
            f"{name!r} with the Download button or localm setup-embeddings. Memory "
            "and Knowledge use keyword (BM25) search until then")
        _set_resolve_outcome(name, reason)
        logger.info(reason)
        return None
    if not allow_download:
        off_note = (" (with net_mode=off this also needs net_allow_model_downloads)"
                    if mode == "off" else "")
        reason = (
            f"embedding model {name!r} not present and not auto-downloading "
            f"(net_mode={mode}); download it once with the Download button on the "
            f"Knowledge or memory page, or run localm setup-embeddings{off_note}, "
            "or set net_mode=allow. Memory and Knowledge use keyword (BM25) "
            "search until then")
        if probe_only:
            if automatic:
                if _TRIED_DOWNLOAD:
                    logger.debug("embedding model %r not present after the first-use "
                                 "download attempt", name)
                    return None
                reason = (f"embedding model {name!r} not present yet; it is downloaded "
                          "on first use")
            _set_resolve_outcome(name, reason)
            logger.debug(reason)
            return None
        _set_resolve_outcome(name, reason)
        logger.info(reason)
        return None
    if network_mode() == "off" and not downloads_allowed_when_off():
        reason = f"embedding model {name!r} missing and network is off; lexical-only"
        _set_resolve_outcome(name, reason)
        logger.info(reason)
        return None
    refusal = download_refusal(_HF_ENDPOINT)
    if refusal:
        reason = f"embedding model {name!r} not downloaded: {refusal} Lexical-only until then"
        _set_resolve_outcome(name, reason)
        logger.info(reason)
        return None
    try:
        from huggingface_hub import hf_hub_download

        from localm.model_source_credentials import get_hf_token
        from localm.wayout.hub import use_ways
        use_ways()
        dest.parent.mkdir(parents=True, exist_ok=True)
        logger.info("downloading embedding model %s/%s (one-time)...", repo, filename)
        extra: dict = {"tqdm_class": _download_progress_class(
            f"the embedding model {name}", on_progress or _no_progress, on_bytes=on_bytes)}
        pin = _EMBEDDING_PINS.get((repo, filename))
        if pin is not None:
            return _download_pinned(name, repo, filename, dest, pin, extra, on_bytes)
        got = hf_hub_download(repo, filename, local_dir=str(dest.parent),
                              endpoint=_HF_ENDPOINT, token=get_hf_token(), **extra)
        # hf may nest under the repo dir; normalise to dest.
        got_p = Path(got)
        if got_p.resolve() != dest.resolve() and got_p.is_file():
            return str(got_p)
        return str(dest) if dest.is_file() else (str(got_p) if got_p.is_file() else None)
    except Cancelled:
        raise
    except Exception as e:
        _record_resolve_failure(
            name, f"embedding model {name!r} download failed ({e}); lexical-only")
        return None


def _warn_if_context_config_drifted(api, ctx,
                                    requested_n_ctx: int) -> Optional[int]:
    """Best-effort comparison of what this embedder REQUESTED for its
    context (n_ctx, and kv_unified=True - see configure_embed_context) against
    what the loaded native runtime actually reports, via llama_n_ctx /
    llama_n_ctx_seq - the closest observable proxy for kv_unified, since
    llama.cpp exposes no direct getter for that flag once a context exists.

    With kv_unified honoured, n_ctx_seq is close to n_ctx; a runtime that
    silently falls back to slicing n_ctx across n_seq_max private KV slots
    instead reports a much smaller n_ctx_seq, which is what a large embedding
    batch failing native decode looks like.

    Returns the sliced per-sequence capacity when that drift is detected and
    the runtime reported a positive figure; returns None when the window is
    intact, when the accessor is absent, and when the probe failed. The
    returned figure and the warning are produced by the same branch on the
    same threshold, so they never disagree about whether a drift is real.

    Never raises: a probe failure here must not take down an otherwise-working
    embedder, and this never changes what was actually configured."""
    try:
        actual_n_ctx = int(api.llama_n_ctx(ctx))
        actual_n_ctx_seq = api.llama_n_ctx_seq(ctx)
    except Exception as e:
        logger.debug("embedder context drift check failed: %s", e)
        return None
    if actual_n_ctx != requested_n_ctx:
        logger.warning(
            "embedder: requested n_ctx=%d but the loaded context reports "
            "n_ctx=%d - the runtime may not honour the requested context size",
            requested_n_ctx, actual_n_ctx)
    if not isinstance(actual_n_ctx_seq, int):
        return None              # no accessor (older build), or a non-int
                                 # probe result - nothing usable to compare
    # A generous margin, not exact equality: kv_unified honoured can still
    # leave n_ctx_seq a hair under n_ctx on some builds. Below half is only
    # reachable via the sliced-KV fallback (n_ctx / n_seq_max, with n_seq_max
    # always >= 2 whenever this matters - see _choose_n_seq_max), so it is the
    # threshold for "kv_unified was silently not honoured".
    if actual_n_ctx_seq < requested_n_ctx // 2:
        logger.warning(
            "embedder: requested kv_unified=True (n_ctx=%d) but the loaded "
            "context reports n_ctx_seq=%d, far smaller than requested - "
            "kv_unified was likely not honoured by this runtime build, and a "
            "large embedding batch may fail to decode",
            requested_n_ctx, actual_n_ctx_seq)
        return actual_n_ctx_seq if actual_n_ctx_seq > 0 else None
    return None


class GGUFEmbedder:
    """A dedicated embedding GGUF loaded in embeddings mode via the native llama.dll.

    A model loaded with RANK pooling is a reranker: it scores query / document
    pairs through :meth:`rerank` and refuses :meth:`embed`."""

    pooling_type: int = _POOLING_DEFAULT
    n_cls_out: int = 1
    _specials: Optional[VocabSpecials] = None

    def __init__(self, model_path: str, *, n_gpu_layers: int = 99,
                 n_ctx: Optional[int] = None,
                 pooling_type: object = _POOLING_DEFAULT,
                 gpu_split_ratios: Optional[list] = None,
                 main_gpu: Optional[int] = None,
                 gpu_devices: Optional[list] = None) -> None:
        from localm.inference.backends.llamacpp import _api as api
        from localm.inference.backends.llamacpp._structs import (
            llama_pos, llama_seq_id, llama_token)
        self._api = api
        self._llama_token = llama_token
        self._llama_pos = llama_pos
        self._llama_seq_id = llama_seq_id
        self.model_path = model_path
        self._lock = threading.RLock()
        # Resolved once the model handle exists, below. None means not yet
        # sized; nothing that reads self.n_ctx runs before __init__ finishes.
        self.n_ctx = n_ctx
        self._model = None
        self._ctx = None
        self._vocab = None
        self._mem = None
        self._pre_type = None
        self.dim = 0
        # What the GGUF declares versus what is actually pooled with. Reported
        # up to IsolatedEmbedder through the runner's load meta.
        self.declared_pooling: Optional[int] = None
        self.pooling_type = _POOLING_DEFAULT
        # Classifier head facts, read only for a RANK-pooled (reranker) model.
        self.n_cls_out = 1
        self.cls_labels: list[str] = []
        self._rerank_template: Optional[str] = None
        self._specials = None

        if not api.has_embeddings_api():
            raise RuntimeError(
                "this llama.dll build does not expose the embeddings API")
        api.llama_backend_init()
        mp = api.llama_model_default_params()
        mp.n_gpu_layers = n_gpu_layers
        if n_gpu_layers >= 99:
            # See llamacpp/llama.py: newer builds have no use_mmap field, and
            # assigning it would silently write into check_tensors instead.
            from localm.inference.backends.llamacpp._structs import set_use_mmap
            set_use_mmap(mp, False)
        # Multi-GPU: honour the configured main_gpu_index / gpu_split_indices.
        # The returned buffer must stay alive through
        # llama_model_load_from_file below. VRAM preflight lives in the PARENT
        # (IsolatedEmbedder, below), not here.
        # n_gpu_layers 0: no GPU device at all (discover.apply_no_gpu).
        # gpu_devices: exactly the cards the parent chose (discover.apply_gpu_devices).
        from localm.discover import (apply_gpu_devices, apply_gpu_split, apply_main_gpu,
                                     apply_no_gpu)
        if n_gpu_layers == 0:
            _devices_keepalive = apply_no_gpu(mp)
        elif gpu_devices:
            _devices_keepalive = apply_gpu_devices(mp, gpu_devices)
        else:
            if main_gpu is not None:
                apply_main_gpu(mp, slot=main_gpu)
            else:
                apply_main_gpu(mp)
            # gpu_split_ratios: the PARENT's already-resolved effective ratios,
            # or its {llama.cpp device: share} placement. This isolated child
            # must not probe for them itself
            # (discover.resolve_auto_split_ratios).
            _tensor_split_keepalive = apply_gpu_split(
                mp, ratios_override=gpu_split_ratios)
        # One contiguous scope over both native calls below, entered once per
        # load. It groups and repeat-collapses llama_model_load_from_file's
        # per-tensor lines and llama_init_from_model's reserve lines, which
        # otherwise go straight to this child's inherited fd 2. It writes to a
        # plain utf-8 file object with errors backslashreplace and touches
        # neither stdout nor stdin, so it cannot corrupt this child's
        # multiprocessing-Queue IPC.
        with dedup_native_stderr():
            self._model = api.llama_model_load_from_file(model_path, mp)
            if not self._model:
                raise RuntimeError(f"failed to load embedding model: {model_path}")
            self._vocab = api.llama_model_get_vocab(self._model)
            self.dim = int(api.llama_model_n_embd(self._model))
            # Read what the model declares BEFORE creating the context; a
            # metadata read needs no context.
            self.declared_pooling = declared_pooling_type(self._model, api)
            self._pre_type = pretokenizer_guard.read_pre_type(self._model, api)
            refusal = pretokenizer_guard.load_refusal(self._pre_type)
            if refusal is not None:
                api.llama_model_free(self._model)
                self._model = None
                raise pretokenizer_guard.PretokenizerUnusableModelError(refusal)
            hazard = pretokenizer_guard.hazard_note(self._pre_type)
            if hazard is not None:
                logger.warning(
                    "embedder %s: declares tokenizer.ggml.pre=%r, whose "
                    "pre-tokenizer regex %s. Such text will be refused "
                    "rather than embedded.",
                    Path(model_path).name, self._pre_type, hazard)
            self.pooling_type = _effective_pooling(pooling_type, self.declared_pooling)
            logger.debug("embedder %s: declared pooling %s, using %s",
                         Path(model_path).name, pooling_name(self.declared_pooling),
                         pooling_name(self.pooling_type))
            if self.n_ctx is None:
                native_ctx = int(api.llama_model_n_ctx_train(self._model))
                self.n_ctx = _resolve_embed_ctx(native_ctx)
                logger.debug(
                    "embedder %s: native training window %d token(s), using %d",
                    Path(model_path).name, native_ctx, self.n_ctx)
            cp = api.llama_context_default_params()
            # How many texts embed() may pack into one native decode call. See
            # _choose_n_seq_max: the wrong (n_seq_max, n_ubatch) pairing is a
            # hard native crash, not a graceful error.
            self._n_seq_max = _choose_n_seq_max(self.n_ctx)
            configure_embed_context(cp, self.n_ctx, self._n_seq_max,
                                    self.pooling_type)
            self._ctx = api.llama_init_from_model(self._model, cp)
            if not self._ctx:
                api.llama_model_free(self._model)
                self._model = None
                raise RuntimeError("failed to create embedding context")
        self._mem = api.llama_get_memory(self._ctx) if api.has_memory_api() else None
        sliced_seq_ctx = _warn_if_context_config_drifted(
            api, self._ctx, self.n_ctx)
        # Per-sequence token budget for _tokenize. Equals n_ctx unless the
        # runtime sliced the KV cache into private per-sequence slots.
        self._effective_seq_ctx = (
            self.n_ctx if sliced_seq_ctx is None else sliced_seq_ctx)
        if self.pooling_type == _POOLING_RANK:
            self._read_rank_head()

    def _read_rank_head(self) -> None:
        """Read the classifier head's output count and labels, the model's
        ``rerank`` chat template and the vocabulary's special tokens: what a
        RANK-pooled model needs to build and score a query / document pair."""
        api = self._api
        model, vocab = self._model, self._vocab
        if model is None or vocab is None:
            raise RuntimeError("embedder is closed")
        if not api.has_rerank_api():
            raise RuntimeError(
                "this llama.dll build does not expose the reranking API")
        self.n_cls_out = max(1, int(api.llama_model_n_cls_out(model)))
        self.cls_labels = [api.llama_model_cls_label(model, i) or ""
                           for i in range(self.n_cls_out)]
        self._rerank_template = api.llama_model_chat_template(model, b"rerank")
        self._specials = VocabSpecials.read(api, vocab)

    def rank_head_meta(self) -> dict:
        """The classifier-head facts a RANK-pooled model reports when it loads:
        ``n_cls_out``, ``cls_labels`` and whether the model has a ``rerank`` chat
        template."""
        return {"n_cls_out": self.n_cls_out, "cls_labels": list(self.cls_labels),
                "has_rerank_template": self._rerank_template is not None}

    def _tokenize_plain(self, text: str, add_special: bool,
                        parse_special: bool) -> list[int]:
        """Tokenise *text* in full with the given special-token flags, with no
        truncation. An empty text gives no tokens."""
        api = self._api
        vocab = self._vocab
        if vocab is None:
            raise RuntimeError("embedder is closed")
        raw = text.encode("utf-8")
        if not raw:
            return []
        cap = len(raw) + 8
        buf = (self._llama_token * cap)()
        n = api.llama_tokenize(vocab, raw, len(raw), buf, cap,
                               add_special, parse_special)
        if n < 0:
            cap = -n
            buf = (self._llama_token * cap)()
            n = api.llama_tokenize(vocab, raw, len(raw), buf, cap,
                                   add_special, parse_special)
        if n < 0:
            raise RuntimeError(f"tokenizer failed on a {len(raw)}-byte text ({n})")
        return list(buf[:n])

    def _tokenize(self, text: str) -> list[int]:
        """Tokenize *text*, truncated to fit ``self._effective_seq_ctx`` -
        n_ctx, or the smaller window the runtime granted per sequence.

        Returns ``[]`` only for the degenerate retokenize-failure case below -
        a real success always yields at least the BERT CLS/SEP special tokens,
        so an empty list is an unambiguous "could not tokenize this at all"
        signal to callers, never a legitimate zero-token text."""
        api = self._api
        pretokenizer_guard.check_text(self._pre_type, text or " ")
        raw = (text or " ").encode("utf-8")
        buf = (self._llama_token * self._effective_seq_ctx)()
        n = api.llama_tokenize(self._vocab, raw, len(raw), buf,
                               self._effective_seq_ctx,
                               True, True)   # add_special (BERT CLS/SEP), parse_special
        if n < 0:
            # Over-long input: llama_tokenize returns -(tokens needed) and
            # writes NOTHING into the short buffer, so the zero-filled buffer
            # must not be read as tokens. Retokenize into a right-sized buffer
            # and truncate explicitly to the per-sequence window.
            needed = -n
            full = (self._llama_token * needed)()
            n2 = api.llama_tokenize(self._vocab, raw, len(raw), full, needed,
                                    True, True)
            if n2 <= 0:                      # should not happen; fail visibly
                logger.warning(
                    "embedder: retokenize of an over-long text failed (%d)", n2)
                return []
            # Keep the first _effective_seq_ctx tokens but preserve the
            # FINAL token of the full sequence: with add_special=True on the
            # BERT-family models this embedder serves, that is the [SEP] the
            # pooled encoding expects.
            for i in range(self._effective_seq_ctx):
                buf[i] = full[i]
            buf[self._effective_seq_ctx - 1] = full[n2 - 1]
            n = self._effective_seq_ctx
            logger.debug(
                "embedder: input of %d tokens truncated to the %d-token window",
                n2, self._effective_seq_ctx)
        if n <= 0:
            return []
        return list(buf[:n])

    def _decode_single(self, tokens: list[int]) -> list[float]:
        """One sequence via ``llama_batch_get_one`` - the path a lone text
        takes. A single text never goes through the multi-sequence batching
        below."""
        api = self._api
        if self._mem is not None:
            api.llama_memory_clear(self._mem, True)
        if not tokens:
            return [0.0] * self.dim
        arr = (self._llama_token * len(tokens))(*tokens)
        batch = api.llama_batch_get_one(arr, len(tokens))
        ret = api.llama_decode(self._ctx, batch)
        if ret != 0:
            raise RuntimeError(f"embedding decode failed (code {ret})")
        ptr = api.llama_get_embeddings_seq(self._ctx, 0)
        if not ptr:
            raise RuntimeError("null embedding (pooling produced no output)")
        v = [float(ptr[i]) for i in range(self.dim)]
        norm = math.sqrt(sum(x * x for x in v))
        return [x / norm for x in v] if norm else v

    def _decode_batch(self, token_lists: list[list[int]]) -> list[list[float]]:
        """Decode 2+ texts in ONE native ``llama_decode`` call, each as its
        own sequence (`self._n_seq_max` computed at load time - see
        ``_choose_n_seq_max``).

        FAILURE GRANULARITY: a nonzero decode return, OR a null/non-finite
        readout for ANY ONE sequence in the group, raises and discards the
        WHOLE group's result - never a partial list, and never a fabricated
        placeholder vector for the sequence that failed. embed()'s external
        contract is all-or-nothing either way; the failure UNIT here is one
        group rather than one text."""
        return self._run_batch(token_lists, self._read_embedding, "embedding")

    def _read_embedding(self, seq: int, n_seq: int) -> list[float]:
        """The L2-normalised pooled embedding of sequence *seq* of a decoded
        batch of *n_seq*."""
        api = self._api
        ctx = self._ctx
        if ctx is None:
            raise RuntimeError("embedder is closed")
        ptr = api.llama_get_embeddings_seq(ctx, seq)
        if not ptr:
            raise RuntimeError(
                f"null embedding for sequence {seq} of {n_seq} in a "
                "batched decode (pooling produced no output)")
        v = [float(ptr[i]) for i in range(self.dim)]
        norm = math.sqrt(sum(x * x for x in v))
        if not math.isfinite(norm):
            raise RuntimeError(
                f"non-finite embedding for sequence {seq} of {n_seq} "
                "in a batched decode")
        return [x / norm for x in v] if norm else v

    def _read_scores(self, seq: int, n_seq: int) -> list[float]:
        """The classifier-head outputs (``n_cls_out`` values, label order) of
        sequence *seq* of a decoded batch of *n_seq*."""
        api = self._api
        ctx = self._ctx
        if ctx is None:
            raise RuntimeError("embedder is closed")
        ptr = api.llama_get_embeddings_seq(ctx, seq)
        if not ptr:
            raise RuntimeError(
                f"no score for sequence {seq} of {n_seq} in a batched decode "
                "(the model produced no classifier output)")
        scores = [float(ptr[i]) for i in range(self.n_cls_out)]
        if not all(math.isfinite(s) for s in scores):
            raise RuntimeError(
                f"non-finite score for sequence {seq} of {n_seq} in a "
                "batched decode")
        return scores

    def _run_batch(self, token_lists: list[list[int]], read, label: str) -> list:
        """Decode *token_lists* as one multi-sequence batch and return
        ``read(seq, n_seq)`` for each sequence, in order. *label* names the
        operation in a decode-failure message."""
        api = self._api
        if self._mem is not None:
            api.llama_memory_clear(self._mem, True)
        n_seq = len(token_lists)
        total_tokens = sum(len(t) for t in token_lists)
        batch = api.llama_batch_init(total_tokens, 0, n_seq)
        try:
            token_arr = ctypes.cast(batch.token, ctypes.POINTER(self._llama_token))
            pos_arr = ctypes.cast(batch.pos, ctypes.POINTER(self._llama_pos))
            n_seq_id_arr = ctypes.cast(batch.n_seq_id, ctypes.POINTER(ctypes.c_int32))
            seq_id_arr = ctypes.cast(
                batch.seq_id, ctypes.POINTER(ctypes.POINTER(self._llama_seq_id)))
            logits_arr = ctypes.cast(batch.logits, ctypes.POINTER(ctypes.c_int8))
            idx = 0
            for seq, toks in enumerate(token_lists):
                for pos, tok in enumerate(toks):
                    token_arr[idx] = tok
                    pos_arr[idx] = pos
                    n_seq_id_arr[idx] = 1
                    seq_id_arr[idx][0] = seq
                    # Pooled, non-causal embedding needs output for every token
                    # in the sequence, not just the last one.
                    logits_arr[idx] = 1
                    idx += 1
            batch.n_tokens = total_tokens

            ret = api.llama_decode(self._ctx, batch)
            if ret != 0:
                raise RuntimeError(f"batched {label} decode failed (code {ret})")

            return [read(seq, n_seq) for seq in range(n_seq)]
        finally:
            api.llama_batch_free(batch)

    def _pack_groups(self, token_lists: list[list[int]]) -> list[list[int]]:
        """Group token-list INDICES for one embed() call into batches of up
        to ``self._n_seq_max`` texts, never letting a group's SUMMED token
        count exceed ``self.n_ctx`` (== n_ubatch here) - llama.cpp's own hard
        constraint for this non-causal 'encoder' architecture ("encoder
        requires n_ubatch >= n_tokens"). n_ubatch is fixed at the REQUESTED
        n_ctx and is NOT reduced when a runtime slices the KV cache, so this
        SUMMED bound stays on self.n_ctx; the per-SEQUENCE bound that does
        move with such a runtime is applied by _tokenize against
        self._effective_seq_ctx. A single text is already truncated to fit
        that per-sequence window, so it always fits alone; a group of multiple
        texts is shrunk automatically when their combined length would
        overflow. See test_pack_groups_bounds_by_n_ctx_not_by_the_sliced_window."""
        groups: list[list[int]] = []
        current: list[int] = []
        current_tokens = 0
        for i, toks in enumerate(token_lists):
            n = len(toks)
            if current and (len(current) >= self._n_seq_max
                            or current_tokens + n > self.n_ctx):
                groups.append(current)
                current = []
                current_tokens = 0
            current.append(i)
            current_tokens += n
        if current:
            groups.append(current)
        return groups

    def embed(self, texts: list[str]) -> list[list[float]]:
        """L2-normalised embedding per text (aligned 1:1 with *texts*).

        Multiple texts sharing one call are packed into groups of up to
        ``self._n_seq_max`` and decoded with ONE native ``llama_decode`` per
        group. A lone text uses the single-sequence path.

        Every ``llama_decode`` call here, single or batched, writes native
        lines like ``decode: cannot decode batches with this context
        (calling encode() instead)`` to raw stderr, and is NOT wrapped in
        ``dedup_native_stderr()`` at this level. The collapsing scope spans
        the isolated child's whole run of "embed" commands instead - see
        ``_embedder_runner.py``'s dispatch loop."""
        with self._lock:
            if self._ctx is None:
                raise RuntimeError("embedder is closed")
            if self.pooling_type == _POOLING_RANK:
                raise RuntimeError(
                    f"{Path(self.model_path).name} is a reranker (rank "
                    "pooling): it scores query and document pairs and cannot "
                    "produce embeddings")
            if not texts:
                return []
            token_lists = [self._tokenize(t) for t in texts]
            out: list[Optional[list[float]]] = [None] * len(texts)
            # A text that failed to tokenize needs no native call: it is
            # short-circuited to a zero vector and kept out of the packing
            # below.
            pending_idx: list[int] = []
            pending_toks: list[list[int]] = []
            for i, toks in enumerate(token_lists):
                if toks:
                    pending_idx.append(i)
                    pending_toks.append(toks)
                else:
                    out[i] = [0.0] * self.dim
            groups = self._pack_groups(pending_toks) if pending_toks else []
            for group in groups:
                group_idx = [pending_idx[j] for j in group]
                group_toks = [pending_toks[j] for j in group]
                vecs = ([self._decode_single(group_toks[0])] if len(group_toks) == 1
                        else self._decode_batch(group_toks))
                for gi, v in zip(group_idx, vecs, strict=True):
                    out[gi] = v
            return out

    def rerank(self, pairs: list[tuple[str, str]]) -> list[dict]:
        """Score each ``(query, document)`` pair (aligned 1:1 with *pairs*).

        Each result is ``{"scores": [...], "tokens": N, "truncated": bool}``:
        the classifier head's ``n_cls_out`` outputs in label order, the pair's
        token count, and whether its document was cut to fit the window. The
        score a ranking uses is ``scores[0]``. Pairs are packed into groups and
        decoded one native ``llama_decode`` per group, the way ``embed`` packs
        texts. Raises :class:`RerankInputError` for a query that leaves no room
        for a document, and RuntimeError when this model is not RANK-pooled."""
        with self._lock:
            if self._ctx is None:
                raise RuntimeError("embedder is closed")
            if self.pooling_type != _POOLING_RANK or self._specials is None:
                raise RuntimeError(
                    f"{Path(self.model_path).name} was not loaded for "
                    "reranking (it is not rank-pooled)")
            if not pairs:
                return []
            built = []
            for query, document in pairs:
                pretokenizer_guard.check_text(self._pre_type, query or " ")
                pretokenizer_guard.check_text(self._pre_type, document or " ")
                built.append(build_pair(
                    self._tokenize_plain, self._specials, self._rerank_template,
                    self._effective_seq_ctx, query, document))
            results: dict[int, dict] = {}
            for group in self._pack_groups([b.tokens for b in built]):
                scores = self._run_batch(
                    [built[i].tokens for i in group], self._read_scores, "rerank")
                for i, s in zip(group, scores, strict=True):
                    results[i] = {"scores": s, "tokens": len(built[i].tokens),
                                  "truncated": built[i].truncated}
            return [results[i] for i in range(len(pairs))]

    def close(self) -> None:
        with self._lock:
            api = self._api
            if self._ctx is not None:
                try:
                    api.llama_free(self._ctx)
                finally:
                    self._ctx = None
            if self._model is not None:
                try:
                    api.llama_model_free(self._model)
                finally:
                    self._model = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


class IsolatedEmbedder(VramSizingMixin):
    """Parent-side handle to a ``GGUFEmbedder`` running inside an isolated
    child process (see ``_embedder_runner.py``), containing native aborts on
    the embedder's GGUF/llama.cpp load path.

    Preflight VRAM sizing (inherited from VramSizingMixin, shared with
    GgufBackend) runs HERE, before a child is even spawned, so a load that can
    never fit fails fast without paying a process-spawn cost."""

    effective_pooling: Optional[int] = None
    # Set by stop(): no call starts, respawns or falls back to CPU afterwards.
    _stopped: bool = False
    # The embedding_model config value (stripped) this embedder was loaded for,
    # set by get_embedder. get_embedder compares it with the config on every
    # call; vectors it produces are labelled with it (EmbeddedVectors).
    loaded_spec: Optional[str] = None
    # The cards chosen when it was loaded (card_use.choice), None on the CPU.
    loaded_choice: Optional[tuple] = None
    # The embedder of the same model on other cards that took its place: every later call goes to it.
    moved_to: Optional[IsolatedEmbedder] = None
    # The installed runtime the worker was started with; None before a load.
    _runtime: Optional[list] = None

    @property
    def english_only(self) -> bool:
        return is_english_only(self.model_path)

    def __init__(self, model_path: str, *, n_gpu_layers: int = 99,
                 n_ctx: Optional[int] = None,
                 pooling_type: object = _POOLING_DEFAULT,
                 gpu_fallback_reason: Optional[str] = None) -> None:
        from localm.model_manager.model_scan import unchecked_load_warning
        unchecked_load_warning(model_path)
        self.model_path = model_path
        self.n_gpu_layers = n_gpu_layers
        self.effective_gpu_layers = None    # no auto-sizing for the embedder
        # None means auto-size to the model's own native training window (see
        # GGUFEmbedder.__init__ / _EMBED_CTX_CEILING), which only the child can
        # determine. self.n_ctx starts at the ceiling, which the child's
        # auto-sized value can never exceed, so the parent's VRAM preflight has
        # a concrete number before any child spawns; _reload overwrites it with
        # the figure the child reports at load. The ORIGINAL request (None for
        # auto, or an explicit override) is kept separately so _reload forwards
        # it rather than this placeholder.
        self._requested_n_ctx = n_ctx
        self.n_ctx = n_ctx if n_ctx is not None else _EMBED_CTX_CEILING
        self._pooling_type = pooling_type
        self.dim = 0
        # Reported by the child at load (see _reload): what the GGUF declares and
        # what is actually pooled with.
        self.declared_pooling: Optional[int] = None
        self.effective_pooling = None
        # Reported by the child at load for a RANK-pooled (reranker) model.
        self.n_cls_out = 1
        self.cls_labels: list[str] = []
        self.has_rerank_template = False
        # Set once a GPU-offloaded embed() crashes the worker and this embedder
        # falls back to CPU (see embed()'s crash-recovery branch), or seeded at
        # construction when automatic placement already chose CPU
        # (get_embedder -> _choose_embedder_gpu_layers). None while on GPU.
        # When set, _reload() passes cpu_only to the child from the first spawn.
        self.gpu_fallback_reason: Optional[str] = gpu_fallback_reason
        self._runner = None
        # Serializes embed() below. The worker protocol has NO request-id
        # correlation (one req_q/resp_q pair, one command at a time), so two
        # overlapping RPCs are two threads blocked in the same resp_q.get(),
        # each taking whichever response arrives first, which can hand a caller
        # vectors belonging to a DIFFERENT text. Lock order: engine._LOAD_LOCK
        # (outer) -> _rpc_lock (inner).
        self._rpc_lock = threading.RLock()
        # In-flight embed() calls, mirroring Engine.active_requests. Checked by
        # http_server.py's unload/shutdown/restart paths (via active_requests()
        # below) before releasing this embedder. Plain int, incremented and
        # decremented lock-free in embed(): best-effort precision.
        self.active_requests = 0
        self._reload()

    def _preflight_vram(self) -> None:
        """Refuse a load that cannot fit BEFORE spawning a child.

        A multi-GPU split gets its own per-device check:
        VramSizingMixin._check_vram() budgets the split's COMBINED capacity
        (see _split_free_total_bytes), so one device's proportional share can
        be individually short while the aggregate passes. The single-GPU case
        uses _check_vram()."""
        from localm.config import load_config
        from localm.discover import (applied_split_device_count, gpu_split_shortfall,
                                     left_out_note, llama_settings)
        if self.gpu_fallback_reason is None and self.n_gpu_layers != 0:
            left_out_note()
        cfg = llama_settings(load_config())
        # applied_split_device_count (loader truth), NOT split_device_count: on
        # the vulkan build list_gpus() is blind to the real split devices, so
        # the DETECTED count collapses a live 2-way split to < 2. On vulkan the
        # gpu_split_shortfall() call below self-skips the per-device check and
        # logs the skip at INFO.
        if applied_split_device_count(cfg) >= 2:
            try:
                file_size = Path(self.model_path).stat().st_size
            except OSError:
                file_size = 0
            if file_size:
                shortfall = gpu_split_shortfall(int(file_size * 1.2), cfg)
                if shortfall:
                    detail = "; ".join(
                        f"GPU {d['index']} needs ~{d['needed'] // 1024 ** 2} MB, "
                        f"{d['free'] // 1024 ** 2} MB free" for d in shortfall)
                    raise RuntimeError(
                        f"Not enough VRAM on the configured split device(s) "
                        f"to load the embedding model ({detail}).")
        else:
            # The single-GPU case: the same preflight GgufBackend.load() runs
            # before every chat-model load.
            self._check_vram()

    def _reload(self) -> None:
        """(Re)run preflight and spawn a fresh child that loads the model.
        Used both by __init__ and by embed()'s auto-respawn after a crash;
        preflight re-runs each time because VRAM may have changed.

        cpu_only is passed on EVERY reload once gpu_fallback_reason is set, and
        whenever n_gpu_layers is 0: n_gpu_layers=0 alone does not guarantee no
        GPU backend involvement (see _embedder_runner.py's cpu_only handling)."""
        from localm.model_manager import gguf_pretokenizer
        refusal = pretokenizer_guard.load_refusal(
            gguf_pretokenizer(Path(self.model_path)))
        if refusal is not None:
            raise pretokenizer_guard.PretokenizerUnusableModelError(refusal)
        self._preflight_vram()
        from ._embedder_runner import EmbedderRunner
        # Same parent-pins-worker-consumes contract as GgufBackend._load_native:
        # the effective split distribution (auto free-VRAM-proportional when
        # gpu_split_ratios is unset) is resolved HERE and carried into the
        # child, which must not probe for it. Skipped when this embedder is
        # CPU-bound anyway (cpu_only, or zero GPU layers).
        from localm.config import load_config
        from localm.discover import (SplitPlacement, card_names, chosen_cards, configured_split_placement,
                                     default_split_main_gpu, last_gpu_reading, llama_settings,
                                     main_gpu_of_its_own,
                                     resolve_auto_split_ratios, shown_cards, single_gpu_placement)
        cpu_only = self.gpu_fallback_reason is not None or self.n_gpu_layers == 0
        auto_ratios = None
        placement = None
        main_gpu = None
        # The cards the person chose; None where llama.cpp divides the model over every card.
        cards = None if cpu_only else chosen_cards()
        if not cpu_only and not cards:
            # wait_for_inflight: loads run off the event loop, so a
            # heartbeat-probe collision joins instead of declining auto into
            # the equal fallback.
            auto_ratios = resolve_auto_split_ratios(wait_for_inflight=True)
            reading = last_gpu_reading()
            placement = configured_split_placement(ratios=auto_ratios, gpus=reading,
                                                   wait_for_inflight=True)
            main_gpu = (placement.main_gpu if placement is not None
                        else default_split_main_gpu(gpus=reading,
                                                    wait_for_inflight=True))
            saved = load_config()
            planned = llama_settings(saved, reading)
            if placement is None and planned is not saved:
                # The worker reads the saved settings: it gets a split and a main GPU of its own.
                placement = single_gpu_placement(wait_for_inflight=True) or SplitPlacement({}, main_gpu)
                main_gpu = placement.main_gpu
                if main_gpu is None:
                    main_gpu = 0 if placement.mapping else main_gpu_of_its_own(saved, planned)
        from localm.model_manager import gguf_repack
        reason = gguf_repack.unconvertible_message(self.model_path)
        if reason:
            raise RuntimeError(reason)
        if gguf_repack.needs_conversion(Path(self.model_path)):
            raise RuntimeError(gguf_repack.needs_conversion_message(self.model_path))
        params = dict(model_path=self.model_path, n_gpu_layers=self.n_gpu_layers,
                      n_ctx=self._requested_n_ctx, pooling_type=self._pooling_type,
                      cpu_only=cpu_only, gpu_split_ratios=auto_ratios)
        if placement is not None:
            params["gpu_split_ratios"] = placement.mapping
        if main_gpu is not None:
            params["main_gpu"] = main_gpu
        if cards:
            logger.info("embedder: %s goes on %s", Path(self.model_path).name, card_names(cards))
            params["gpu_devices"], params["cards"] = shown_cards(cards)
        threads = cpu_threads.from_config(load_config())
        if threads:
            params[cpu_threads.SETTING] = threads
        from localm.setup_llama import installed_runtime_identity
        self._runtime = installed_runtime_identity()
        self._runner = EmbedderRunner()
        meta = self._runner.spawn_and_load(params)
        self.dim = meta["dim"]
        self.declared_pooling = meta.get("declared_pooling")
        self.effective_pooling = meta.get("effective_pooling")
        self.n_cls_out = meta.get("n_cls_out", 1)
        self.cls_labels = list(meta.get("cls_labels") or [])
        self.has_rerank_template = bool(meta.get("has_rerank_template"))
        # Overwrites the preflight-time ceiling placeholder set in __init__:
        # only the child, which loads the model, can resolve auto against the
        # model's real native window.
        self.n_ctx = meta["n_ctx"]
        self._warn_if_mispooled()

    def _warn_if_mispooled(self) -> None:
        """Warn when this model is being pooled against its own training.

        A model declaring LAST-token pooling is a DECODER-based embedder whose
        embeddings are read off the final token; pooling it any other way
        degrades them while still returning healthy, normalised, plausible
        vectors.

        Fires only when embedding_pooling has been set EXPLICITLY to something
        other than last (mean/cls/none) for such a model - the untouched
        default already resolves LAST for it (see _effective_pooling). No other
        declaration warns.
        """
        declared, effective = self.declared_pooling, self.effective_pooling
        if declared != _POOLING_LAST or effective == _POOLING_LAST:
            return
        logger.warning(
            "embedding model %s declares %s-token pooling (it is a decoder-based "
            "embedder) but embedding_pooling is explicitly set to %s, which "
            "degrades its embeddings. Unset embedding_pooling (or set it to "
            "'last'/'auto') to use the model's own pooling; existing RAG "
            "collections and memory vectors were built with %s and need "
            "re-indexing after the change.",
            Path(self.model_path).name, pooling_name(declared),
            pooling_name(effective), pooling_name(effective))

    @property
    def vram_hold_bytes(self) -> Optional[int]:
        """Bytes of VRAM this embedder's worker is expected to hold: 0 when it
        runs on the CPU (``gpu_fallback_reason`` set or ``n_gpu_layers`` 0);
        for a load of every layer (``n_gpu_layers`` negative or 99 and above),
        the model file size plus 20%, the loaded-footprint estimate the VRAM
        preflight uses; else None (unknown). Reads the file size."""
        if self.gpu_fallback_reason is not None or self.n_gpu_layers == 0:
            return 0
        if self.n_gpu_layers < 0 or self.n_gpu_layers >= 99:
            try:
                size = Path(self.model_path).stat().st_size
            except OSError:
                return None
            return int(size * 1.2) if size else None
        return None

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Embed *texts* via the isolated worker, transparently respawning it
        first if a PRIOR call's crash left it dead. A crash DURING this call is
        raised to the caller, never swallowed; only the NEXT call recovers
        automatically, EXCEPT for the GPU-crash-once case below, which falls
        back to CPU and retries inline.

        Pinned via ``active_requests`` for the whole call, including a respawn,
        so a ``reset_embedder()`` arriving mid-respawn cannot free the runner
        this call is about to use.

        Serialized on ``_rpc_lock`` (see __init__): the respawn check and the
        RPC together, so concurrent callers can neither swap responses on the
        correlation-free queue pair nor both respawn and orphan a worker. The
        pin is taken BEFORE the lock, so a caller merely queued behind another
        still counts as in-flight.

        Refuses up front for a reranker (rank pooling): its worker returns
        classifier scores, not embeddings."""
        if self.effective_pooling == _POOLING_RANK:
            raise RuntimeError(
                f"{Path(self.model_path).name} is a reranker (rank pooling): it "
                "scores query and document pairs and cannot produce embeddings")
        texts = list(texts)
        return self._call_worker(lambda runner: runner.embed(texts))

    def embed_within(self, texts: list[str], seconds: float) -> list[list[float]]:
        """``embed``, but raises TimeoutError when other calls keep the worker for more than
        *seconds* before this one's turn."""
        if self.effective_pooling == _POOLING_RANK:
            return self.embed(texts)                      # refuses
        texts = list(texts)
        return self._call_worker(lambda runner: runner.embed(texts), wait=seconds)

    def rerank(self, pairs: list[tuple[str, str]]) -> list[dict]:
        """Score ``(query, document)`` pairs via the isolated worker, with the
        same respawn, serialisation and CPU-fallback behaviour as :meth:`embed`.
        Each result is ``{"scores": [...], "tokens": N, "truncated": bool}`` (see
        :meth:`GGUFEmbedder.rerank`). Pairs go to the worker in chunks of
        ``RERANK_PAIRS_PER_CALL`` so each worker call stays inside its timeout.

        Refuses up front for a model that is not rank-pooled."""
        if self.effective_pooling != _POOLING_RANK:
            raise RuntimeError(
                f"{Path(self.model_path).name} was not loaded for reranking "
                f"(pooling is {pooling_name(self.effective_pooling)}, not rank)")
        pairs = [(q, d) for q, d in pairs]
        out: list[dict] = []
        self.active_requests += 1
        try:
            for start in range(0, len(pairs), RERANK_PAIRS_PER_CALL):
                chunk = pairs[start:start + RERANK_PAIRS_PER_CALL]
                out.extend(self._call_worker(lambda runner, c=chunk: runner.rerank(c)))
        finally:
            self.active_requests = max(0, self.active_requests - 1)
        return out

    def _call_worker(self, call: Callable, wait: Optional[float] = None):
        """Run ``call(runner)`` against the worker: pinned via
        ``active_requests`` for the whole call, serialised on ``_rpc_lock``,
        respawning a dead worker first and recovering from a GPU crash as
        described on :meth:`embed`.

        A worker found dead before the call is respawned holding the engine's
        ``_LOAD_LOCK`` (outer) and ``_rpc_lock`` (inner); ``_rpc_lock`` is never
        held while ``_LOAD_LOCK`` is awaited. The CPU retry after a GPU crash
        reloads under ``_rpc_lock`` alone. The liveness check and the call share one
        ``_rpc_lock`` hold; a worker found dead again after a respawn is
        respawned again, up to ``_RESPAWN_ATTEMPTS`` times, and the last attempt
        calls whatever runner is there. An embedder that was replaced on other
        graphics cards (``moved_to``) hands the call on."""
        self.active_requests += 1
        try:
            if self.moved_to is not None:
                return self.moved_to._call_worker(call, wait)
            for attempt in range(_RESPAWN_ATTEMPTS):
                if not self._rpc_lock.acquire(timeout=-1 if wait is None else wait):
                    raise TimeoutError(f"the embedding model was busy for {wait:g} s")
                try:
                    if self._stopped:
                        raise RuntimeError(self._stopped_message())
                    last = attempt == _RESPAWN_ATTEMPTS - 1
                    if last or (self._runner is not None and self._runner.is_alive()):
                        if self._runner is None:
                            raise RuntimeError(
                                f"the embedding worker for {Path(self.model_path).name} "
                                "could not be started")
                        return self._call_locked(call)
                finally:
                    self._rpc_lock.release()
                self._respawn_dead_worker()
            raise AssertionError("unreachable")
        finally:
            self.active_requests = max(0, self.active_requests - 1)

    def _respawn_dead_worker(self) -> None:
        """Start the worker again under the engine's ``_LOAD_LOCK`` when it is
        not running. Must not be called with ``_rpc_lock`` held."""
        from localm.inference import load_lease
        from localm.inference.engine import _LOAD_LOCK
        cpu = self.gpu_fallback_reason is not None or self.n_gpu_layers == 0
        load_lease.require_card(on_cpu=cpu)
        with load_lease.held(load_lease.lease_keys(n_gpu_layers=0 if cpu else None),
                             purpose="restarting the embedding model"), \
                load_lease.bounded(_LOAD_LOCK, what="restarting the embedding model"):
            runner = self._runner
            if runner is not None and runner.is_alive():
                return
            with self._rpc_lock:
                if self._stopped:
                    raise RuntimeError(self._stopped_message())
                if self._runner is None or not self._runner.is_alive():
                    logger.warning("embedder worker is not running; reloading %s",
                                   self.model_path)
                    self._reload()
                    self._close_if_stopped()

    def _call_locked(self, call: Callable):
        """Run ``call(runner)`` on the current worker, recovering from a GPU
        crash as described on :meth:`embed`. Caller must hold ``_rpc_lock``."""
        try:
            return call(self._runner)
        except RuntimeError as exc:
            # Discard the worker ONLY if it is actually gone. The child's
            # dispatch loop answers an ordinary embed failure with a
            # clean (error, msg) envelope and keeps serving, and the
            # parent sees the SAME RuntimeError for that as for a crash.
            # Dropping the reference unconditionally would orphan a LIVE
            # child that no close(), reset_embedder() or
            # release_for_exit() can reach.
            # A generic name on an instance without model_path. See
            # test_fault_logging_without_model_path_keeps_the_original_error.
            name = Path(getattr(self, "model_path", "") or "embedding model").name
            if self._runner is not None and self._runner.is_alive():
                logger.error(
                    "embedder %s: embedding failed (%s); the worker is healthy "
                    "and will serve the next call", name, exc)
                logger.debug("embedder %s: embedding failure", name, exc_info=True)
                raise
            logger.debug("embedder %s: embedding worker fault", name, exc_info=True)
            runner, self._runner = self._runner, None
            if runner is not None:
                # Release its queues/handles. Safe and idempotent when
                # the child is already dead, and _wait's own timeout path
                # has already done it.
                runner.shutdown(grace=0)
            if self._stopped:
                logger.info("embedder %s: a request in flight was stopped by an "
                            "unload", name)
                raise RuntimeError(self._stopped_message()) from exc
            from localm.inference.backends.llamacpp._loader import runtime_replaced_since
            if self._runtime is not None and runtime_replaced_since(self._runtime):
                self._reload()
                self._close_if_stopped()
                return call(self._runner)
            # A crash while GPU-offloaded falls back to CPU ONCE per
            # embedder instance, retries THIS call inline, and warns.
            # In-memory only: the user's n_gpu_layers setting still
            # governs the chat model.
            if self.n_gpu_layers > 0 and self.gpu_fallback_reason is None:
                self.gpu_fallback_reason = (
                    "GPU-offloaded embedding crashed natively (worker "
                    "exit); retrying on CPU. Chat-model GPU settings "
                    "are unaffected. Run 'localm setup-llama --force' "
                    "to reprovision the GPU runtime and restore "
                    "GPU-accelerated embedding.")
                self.n_gpu_layers = 0
                try:
                    self._reload()
                    self._close_if_stopped()
                    result = call(self._runner)
                except Exception as retry_exc:
                    logger.error(
                        "embedder %s: GPU embedding failed (%s) and the CPU "
                        "retry failed too (%s)", name, exc, retry_exc)
                    logger.debug("embedder %s: CPU retry failure", name,
                                 exc_info=True)
                    raise
                logger.warning(
                    "embedder %s: GPU embedding failed (%s); the CPU took over. "
                    "Chat-model GPU settings are unaffected.", name, exc)
                return result
            logger.error(
                "embedder %s: embedding worker fault (%s); it will reload on "
                "the next call", name, exc)
            raise

    def close(self) -> None:
        if self._runner is not None:
            self._runner.shutdown()
            self._runner = None

    def _close_if_stopped(self) -> None:
        """After a reload: when :meth:`stop` ran meanwhile, shut the new
        worker down and raise RuntimeError. Caller must hold ``_rpc_lock``."""
        if self._stopped:
            self.close()
            raise RuntimeError(self._stopped_message())

    def _stopped_message(self) -> str:
        name = Path(getattr(self, "model_path", "") or "embedding model").name
        return (f"{name} was unloaded while this request was running; retry the "
                "request to load it again")

    def stop(self, timeout: float = _STOP_TIMEOUT) -> bool:
        """Release the worker even while calls are in flight. After this no
        call on this embedder starts, respawns a worker or falls back to CPU:
        the worker process is killed, the call running on it and every call
        queued behind it raise RuntimeError, and once the running call has
        left, the worker's queues are released. Waits up to *timeout* seconds
        for that call to leave. Returns whether the worker was released; on
        False its process is killed but its handles stay open."""
        self._stopped = True
        deadline = time.monotonic() + timeout
        while True:
            runner = self._runner
            if runner is not None:
                runner.kill()
            if self._rpc_lock.acquire(timeout=_STOP_POLL):
                try:
                    self.close()
                finally:
                    self._rpc_lock.release()
                return True
            if time.monotonic() >= deadline:
                logger.warning(
                    "embedder %s: a request still held the worker %.0fs after it "
                    "was stopped; its handles are released when that request ends",
                    Path(self.model_path).name, timeout)
                return False

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


# --------------------------------------------------------------------------- #
#  Process-wide singleton                                                      #
# --------------------------------------------------------------------------- #

# LOCK ORDER: engine._LOAD_LOCK (outer) -> _LOCK (inner), never the reverse.
# The GPU load lease (localm.inference.load_lease) is outside both:
# lease -> _LOAD_LOCK -> _LOCK. get_embedder takes the lease before its swap
# check, outside _LOCK. See test_lock_order_lease_outer_load_lock_inner.
# The engine's load path holds _LOAD_LOCK for a whole model load and calls
# loaded_path() here from its ctx sizing, so acquiring _LOAD_LOCK - directly or
# by starting a load - while holding _LOCK is an ABBA deadlock against every
# concurrent model load. get_embedder is the one site that needs both locks, and
# takes them in the legal order.
#
# HOLD TIME: microseconds normally, up to 300s during a load. get_embedder holds
# it across an entire IsolatedEmbedder construction (process spawn plus native
# model load, _embedder_runner.LOAD_TIMEOUT_DEFAULT). So the readers below -
# loaded_dim, loaded_path, last_error, gpu_fallback_reason - are cheap in WORK
# and unbounded in WAITING. NONE OF THEM MAY BE CALLED FROM AN `async def` ROUTE
# HANDLER: on the event loop that wait blocks every client and every route.
_LOCK = threading.RLock()

# Two budgets for offloading one of those readers, e.g.
# run_in_threadpool_bounded(loaded_dim, timeout=PEEK_TIMEOUT_S). _LOCK is either
# free (the read costs microseconds) or held by a load (it costs minutes), with
# nothing in between, so a budget expiring reports that a load is running.
#
#   PEEK   for a caller that can act on that fact. POST /api/embedding/warmup
#          reads loaded_dim only to skip work it is about to do anyway, so a
#          timeout means not-already-warm.
#   READ   for a caller whose ANSWER is the value, where waiting is correct.
#          Sized past a legitimate cold load
#          (_embedder_runner.LOAD_TIMEOUT_DEFAULT, 300s) plus the queue behind
#          engine._LOAD_LOCK it may sit in first, so it fires only for a
#          genuinely wedged lock.
PEEK_TIMEOUT_S = 2.0
READ_TIMEOUT_S = 660.0
_EMBEDDER: Optional[IsolatedEmbedder] = None
# A model that is present on disk but fails to LOAD (corrupt or OOM) is cached as
# failed, so the expensive load is not retried on every call. A MISSING model is
# NOT cached: `localm setup-embeddings` can install one into a running server, and
# get_embedder re-checks the filesystem each call so it is picked up without a
# restart.
#
# Holds the embedding_model config value (stripped) that was current when a LOAD
# last failed, or None when nothing is latched. A changed spec is told apart
# from the same broken one: see get_embedder for how a changed spec clears the
# stale latch, and _set_resolve_outcome for the matching resolve-side guard.
_LOAD_FAILED_SPEC: Optional[str] = None
# The cards chosen (card_use.choice) when that load failed.
_LOAD_FAILED_CHOICE: Optional[tuple] = None
_TRIED_DOWNLOAD = False          # one-time auto-download attempt (net_mode allow)
# Specs whose skipped automatic download was already logged at INFO this process.
_DOWNLOAD_SKIP_NOTED: set = set()
# Why the last LOAD or RESOLVE failed, for the GUI picker. See last_error() and
# _record_resolve_failure/_record_resolve_success above.
_LAST_ERROR: Optional[str] = None
# Dedup key for _record_resolve_failure's WARNING-once-then-DEBUG: the failure
# text last logged at WARNING, so an unchanged misconfiguration does not re-warn
# on every embed_texts() call.
_LAST_RESOLVE_WARNED: Optional[str] = None


def _explicit_embedder_gpu_layers(cfg: dict) -> Optional[int]:
    """The user's EXPLICIT GPU-layer choice for the embedder, or None when the
    automatic placement below should decide.

    ``embedding_gpu_layers`` (the dedicated key) wins outright. Failing that,
    a global ``n_gpu_layers`` moved off its "everything" default (99) is
    inherited. A bool sneaking in via a hand-edited config is not an int
    choice; malformed values fall through to auto rather than raising."""
    raw = cfg.get("embedding_gpu_layers")
    if isinstance(raw, int) and not isinstance(raw, bool):
        return int(raw)
    try:
        chat = int(cfg.get("n_gpu_layers", 99))
    except (TypeError, ValueError):
        return None
    if chat != 99:
        return chat
    return None


def _choose_embedder_gpu_layers(path: str, cfg: dict, *,
                                read_free=None) -> tuple[int, Optional[str]]:
    """Pick the embedder's ``n_gpu_layers``: ``(layers, reason)`` where
    *reason* is a user-facing explanation only when automatic placement chose
    CPU over a GPU that cannot hold the model.

    An explicit user choice (see _explicit_embedder_gpu_layers) is honored
    verbatim, tight VRAM or not. Unmeasurable free VRAM, or an unreadable model
    file, keeps the full-offload attempt.

    read_free()'s default checks FRESHNESS, not scope: a GPU_PROBE_TIMEOUT/BUSY
    reading is a frozen last-known-good value rather than this call's own
    measurement, and is treated as unmeasurable. It does not gate on
    free_scope - a PROCESS-scoped reading over-states free, so it can only ever
    make the insufficient-VRAM branch below under-fire, never fire wrongly."""
    explicit = _explicit_embedder_gpu_layers(cfg)
    if explicit is not None:
        return explicit, None
    try:
        size = Path(path).stat().st_size
    except OSError:
        size = 0
    if not size:
        return 99, None
    if read_free is None:
        def read_free() -> Optional[int]:
            from localm.discover import GPU_PROBE_OK, vram_capacity_joined
            info, status = vram_capacity_joined(llama=True)
            return info.get("free") if status == GPU_PROBE_OK else None
    try:
        free = read_free()
    except Exception:
        free = None
    if free is None:
        return 99, None
    # Same loaded-footprint approximation the swap decision and the split
    # preflight already use (weights + ~20% KV/compute slop).
    estimate = int(size * 1.2)
    if free >= estimate:
        return 99, None
    reason = (f"insufficient free VRAM for the embedding model "
              f"(~{estimate // 1024 ** 2} MB needed, "
              f"{int(free) // 1024 ** 2} MB free); the embedder runs on CPU "
              f"so the loaded chat model is not slowed by VRAM "
              f"oversubscription - set embedding_gpu_layers to override")
    return 0, reason


_SWAP_DEGRADED = {
    "in_use": "a resident chat model is serving a request and stays loaded",
    "pinned": "a resident chat model is pinned to stay loaded",
    "error": "freeing VRAM from the resident chat model did not complete",
    "skipped": "no resident chat model could be unloaded from this process",
}


def _embedder_file_refusal(path: str) -> Optional[Exception]:
    """The refusal of the embedding model file *path* decided from its header alone, to
    raise before any resident model is evicted: a ``ModelFileDamagedError`` when the file
    is damaged (``gguf_damaged_reason``), a ``PretokenizerUnusableModelError`` when
    its pre-tokenizer cannot be used. None when the header shows neither; never raises."""
    from localm.inference.backends.gguf import _damaged_error
    from localm.model_manager import gguf_pretokenizer
    from localm.model_manager.gguf import gguf_damaged_reason
    damaged = gguf_damaged_reason(Path(path))
    if damaged is not None:
        return _damaged_error(Path(path).name, damaged)
    refusal = pretokenizer_guard.load_refusal(gguf_pretokenizer(Path(path)))
    if refusal is not None:
        return pretokenizer_guard.PretokenizerUnusableModelError(refusal)
    return None


def _maybe_swap_for_embedder(path: str, n_gpu_layers: int) -> Optional[str]:
    """Before the embedder's native load, evict a resident chat model when it
    would not otherwise fit - the SAME VRAM-aware swap the image/music/video
    plugins run before their own model load (see ``localm.vram.decide_media_swap``),
    generalized here via ``decide_embedder_swap``/``evict_chat_for_embedder``.

    Distinct from IsolatedEmbedder's own ``_preflight_vram()`` (below), which
    only REFUSES a load that will not fit and never makes room. This function
    is what frees VRAM, by evicting the resident chat model first.

    Returns the eviction status from ``evict_chat_for_embedder``, or None when
    no eviction was attempted. A status in ``_SWAP_DEGRADED`` other than
    "skipped" (which ``evict_chat_for_embedder`` already warns about) is logged
    at WARNING.

    A CPU-only embedder load (``n_gpu_layers <= 0``) never contends for VRAM,
    so it is skipped. Best-effort: any failure to read the file size or decide
    the swap returns without blocking the load."""
    if n_gpu_layers <= 0:
        return None
    try:
        file_size = Path(path).stat().st_size
    except OSError:
        return None
    if not file_size:
        return None
    from localm.config import load_config
    from localm.vram import decide_embedder_swap, evict_chat_for_embedder, resolve_swap_policy
    cfg = load_config()
    policy = resolve_swap_policy({}, cfg)
    # Same loaded-footprint approximation IsolatedEmbedder._preflight_vram()
    # already uses (weights plus about 20% KV-cache and compute slop).
    estimate = int(file_size * 1.2)
    if not decide_embedder_swap(estimate, policy=policy):
        return None
    status = evict_chat_for_embedder()
    if status in _SWAP_DEGRADED and status != "skipped":
        logger.warning("embedder: %s; the model %s loads alongside it and "
                       "may run partly on the CPU", _SWAP_DEGRADED[status],
                       Path(path).name)
    return status


def _emit_stage(on_progress: Optional[Callable[[str], None]], msg: str) -> None:
    """Best-effort coarse stage announcement for get_embedder()'s caller. A
    raising sink is swallowed and never aborts a load. Parent-side only: this
    never touches the isolated embedder child's own load/embed IPC protocol."""
    if on_progress is None:
        return
    try:
        on_progress(msg)
    except Exception:
        logger.debug("embedder progress sink raised (ignored)", exc_info=True)


def _same_file(a: str, b: str) -> bool:
    """Whether paths *a* and *b* name the same file; False when either cannot
    be stat'ed."""
    import os
    try:
        return os.path.samefile(a, b)
    except OSError:
        return False


def _loaded_embedder_is(configured: str) -> bool:
    """Whether the loaded embedder is the file *configured* resolves to now
    (without downloading); when it is, records *configured* as its
    ``loaded_spec``. Caller must hold ``_LOCK`` with an embedder loaded."""
    emb = _EMBEDDER
    if emb is None:
        return False
    path = resolve_embedding_model_path(allow_download=False, spec=configured)
    loaded = getattr(emb, "model_path", None)
    if path and loaded and _same_file(path, loaded):
        emb.loaded_spec = configured
        return True
    return False


def get_embedder(*, on_progress: Optional[Callable[[str], None]] = None
                  ) -> Optional[IsolatedEmbedder]:
    """The shared embedder, loading the configured model on first use. Returns None
    when no embedding model can be resolved - callers then fall back to lexical
    retrieval. A missing model is re-checked on every call (so a mid-session
    ``localm setup-embeddings`` is picked up without a restart); only a genuine
    load FAILURE is cached. Loading holds the engine's process-global load lock so
    it cannot race a chat-model load onto the GPU.

    Every call reads the ``embedding_model`` config. When it no longer names the
    loaded model's file (another process, such as ``localm setup-embeddings``,
    or ``PATCH /v1/config`` changed it), the configured model is loaded and,
    once it has loaded, replaces the old one, which is then unloaded
    (``_retire``: an embed() in flight on it raises RuntimeError). When the
    configured model cannot be found or loaded, the old embedder keeps serving
    and the failure is reported (``last_error()``, a WARNING); a failed load is
    latched for that ``embedding_model`` value. An unreadable config.json, or a
    config read that is slow on the event loop (``ConfigReadSlow``), keeps the
    loaded embedder; with none loaded, ``ConfigReadSlow`` propagates. A loaded
    embedder no request holds is replaced the same way once other graphics cards
    were chosen (``card_use.moved``).

    *on_progress*, if given, receives coarse human-readable stage announcements
    (resolving/downloading/evicting/loading/ready). A cold first load can span
    two 300s timeout windows (VRAM eviction wait, then child spawn and native
    load).

    The pre-load swap check (``_maybe_swap_for_embedder``) MUST run OUTSIDE
    ``_LOCK`` (double-checked locking below). It can evict a resident chat
    model via ``vram.evict_chat_for_embedder``, which submits
    ``http_server.unload_all_models()`` onto the SERVER'S event-loop thread and
    blocks THIS thread waiting for it, and that coroutine calls
    ``loaded_dim()``, which needs ``_LOCK``. ``_LOCK`` is a plain
    ``threading.RLock`` and is not reentrant across threads, so holding it
    across that call is a cross-thread deadlock. It also runs before the
    engine's ``_LOAD_LOCK`` is taken, so an evictor registered with
    ``vram.register_embedder_evictor`` runs holding neither lock.

    From the swap check until the load has returned it holds the GPU load
    lease (``localm.inference.load_lease``). Raises
    :class:`~localm.inference.load_lease.LoadBusyError`, latching nothing,
    when the lease or ``_LOAD_LOCK`` is still held elsewhere after
    ``load_lease.LOAD_WAIT_TIMEOUT_S``."""
    global _EMBEDDER, _LOAD_FAILED_SPEC, _LOAD_FAILED_CHOICE, _TRIED_DOWNLOAD, _LAST_ERROR
    from localm.config import ConfigReadSlow
    slow = None
    try:
        configured = _current_spec_if_readable()
    except ConfigReadSlow as e:
        configured, slow = None, e
    stale = None
    moving = False
    with _LOCK:
        if _EMBEDDER is not None:
            if configured is None:
                if slow is not None:
                    logger.debug("embedder: the config read was slow (%s); keeping "
                                 "the loaded embedding model", slow)
                return _EMBEDDER
            from localm import card_use
            moving = card_use.moved(getattr(_EMBEDDER, "loaded_choice", None)) and not _in_flight(_EMBEDDER)
            if not moving and configured == getattr(_EMBEDDER, "loaded_spec", None):
                return _EMBEDDER
            if _loaded_embedder_is(configured) and not moving:
                return _EMBEDDER
            if _load_failed(configured):
                return _EMBEDDER
            stale = _EMBEDDER
    if slow is not None:
        raise slow
    cur_spec = configured if configured is not None else _current_spec()
    retired = None
    try:
        with _LOCK:
            if _EMBEDDER is not None and _EMBEDDER is not stale:
                return _EMBEDDER
            if _LOAD_FAILED_SPEC is not None:
                if _load_failed(cur_spec):
                    return _EMBEDDER
                # The config has moved on since this was latched, so it no longer
                # blocks the load.
                _LOAD_FAILED_SPEC = None
                _LAST_ERROR = None
            _emit_stage(on_progress, "Resolving the embedding model...")
            # Cheap filesystem-only re-check every call (NO download): finds a model
            # a user just installed into this running server.
            path = resolve_embedding_model_path(allow_download=False, spec=cur_spec)
            from localm.netpolicy import automatic_download_allowed
            automatic = automatic_download_allowed()
            if not path and not _TRIED_DOWNLOAD and automatic:
                # First miss under net_mode allow: one auto-download attempt.
                # Latched so a batch of embed calls does not re-attempt the download
                # on every chunk; under ask or off nothing is latched, so a later
                # switch to allow still downloads on first use.
                _TRIED_DOWNLOAD = True
                _emit_stage(on_progress, "Not found locally - attempting a download...")
                path = resolve_embedding_model_path(
                    on_progress=(lambda t: _emit_stage(on_progress, t))
                    if on_progress is not None else None, spec=cur_spec)
            if not path:
                if not automatic:
                    _note_download_skipped()
                _emit_stage(on_progress, last_error()
                            or "No embedding model is configured or available.")
                return _EMBEDDER
            from localm.config import load_config
            _cfg = load_config()
            pooling = resolve_pooling_setting(_cfg.get("embedding_pooling"))
            # GPU INTENT for the pre-load eviction check below: an explicit user
            # choice, else full offload. The FINAL placement is chosen after the
            # swap runs, against post-eviction free VRAM (see
            # _choose_embedder_gpu_layers).
            explicit = _explicit_embedder_gpu_layers(_cfg)
            intent_ngl = explicit if explicit is not None else 99

        from localm.inference import load_lease
        load_lease.require_card(on_cpu=intent_ngl == 0)
        try:
            lease = load_lease.acquire(load_lease.lease_keys(n_gpu_layers=intent_ngl),
                                       purpose="loading the embedding model",
                                       timeout=0 if moving else None)
        except load_lease.LoadBusyError:
            if moving:
                return stale        # it moves with a later call
            raise
        try:
            from localm import card_use
            chosen = card_use.choice()
            # OUTSIDE _LOCK: this blocks on the cross-thread eviction round trip.
            # Another thread may reach the same window and run its own swap check;
            # evict_chat_for_embedder() and decide_embedder_swap() are idempotent,
            # and the load below re-checks the singleton state.
            _emit_stage(on_progress, "Checking VRAM (may evict a resident chat model)...")
            file_refusal = _embedder_file_refusal(path)
            swap_status = (None if file_refusal is not None
                           else _maybe_swap_for_embedder(path, intent_ngl))
            if swap_status in _SWAP_DEGRADED:
                _emit_stage(on_progress,
                            f"Could not free VRAM: {_SWAP_DEGRADED[swap_status]}.")
            ngl, placement_reason = _choose_embedder_gpu_layers(path, _cfg)
            if placement_reason is not None:
                logger.warning("embedder placement: %s", placement_reason)

            # LOCK ORDER: the engine's process-global load lock is acquired FIRST,
            # strictly OUTSIDE _LOCK. Engine.load() holds _LOAD_LOCK across an
            # entire model load, and its ctx sizing calls loaded_path(), which takes
            # _LOCK, via _sizing.embedder_ctx_reservation_bytes. The only permitted
            # nesting is _LOAD_LOCK (outer) -> _LOCK (inner); see both lock
            # definitions. Waiting here for a running chat load therefore does not
            # hold _LOCK.
            from localm.inference.engine import _LOAD_LOCK
            with load_lease.bounded(_LOAD_LOCK, what="loading the embedding model"):
                with _LOCK:
                    # Re-check: another thread may have completed or failed the load
                    # while this thread was outside the lock running the swap check,
                    # including latching a NEW failure for whatever spec is current
                    # now.
                    if _EMBEDDER is not None and _EMBEDDER is not stale:
                        return _EMBEDDER
                    if _LOAD_FAILED_SPEC is not None:
                        if _load_failed(cur_spec):
                            return _EMBEDDER
                        _LOAD_FAILED_SPEC = None
                        _LAST_ERROR = None
                    from localm.setup_llama import installed_runtime_identity
                    before = installed_runtime_identity()
                    try:
                        # The stated bound is the deadline this stage runs under:
                        # _embedder_runner.LOAD_TIMEOUT_DEFAULT (300s), since
                        # _reload's spawn_and_load() passes no override.
                        _emit_stage(on_progress,
                                   "Loading into memory (this can take up to five minutes)...")
                        if file_refusal is not None:
                            raise file_refusal
                        new = IsolatedEmbedder(
                            path, n_gpu_layers=ngl, pooling_type=pooling,
                            gpu_fallback_reason=placement_reason)
                        if getattr(new, "effective_pooling", None) == _POOLING_RANK:
                            new.close()
                            raise RuntimeError(
                                f"{Path(path).name} is a reranker (rank pooling), not "
                                "an embedding model: it scores query and document "
                                "pairs (POST /v1/rerank). Choose an embedding model "
                                "for embedding_model.")
                        new.loaded_spec = cur_spec
                        new.loaded_choice = chosen if intent_ngl else None
                        retired, _EMBEDDER = _EMBEDDER, new
                        # getattr, not attribute access: this line runs inside the
                        # try, so anything it raised would be caught as a LOAD
                        # failure.
                        logger.info("embedding model ready: %s (dim=%d, pooling=%s)",
                                    path, new.dim,
                                    pooling_name(getattr(new, "effective_pooling", None)))
                        if retired is not None:
                            if getattr(retired, "loaded_spec", None) == cur_spec:
                                logger.info("other graphics cards were chosen: the embedding model runs there now")
                            else:
                                logger.info("embedding_model changed from %s to %s: "
                                            "switched the embedding model",
                                            getattr(retired, "loaded_spec", None), cur_spec)
                        _LAST_ERROR = None
                        load_notices.loaded(str(cur_spec))
                        _emit_stage(on_progress, f"Ready ({new.dim}-dim).")
                        _livefeed.kick("embedding model loaded")
                        return new
                    except Exception as e:
                        from localm.inference.backends.llamacpp._loader import (
                            runtime_replaced_since)
                        if runtime_replaced_since(before):
                            return _EMBEDDER
                        # Latch by SPEC: what just failed to load is whatever
                        # embedding_model names right now, and a later call compares
                        # against that identity.
                        _LOAD_FAILED_SPEC, _LOAD_FAILED_CHOICE = cur_spec, chosen
                        _LAST_ERROR = str(e)
                        load_notices.record_now(str(cur_spec), e, kind="embedder")
                        kept = getattr(_EMBEDDER, "loaded_spec", None)
                        logger.warning(
                            "could not load embedding model %s (%s); %s", path, e,
                            f"still embedding with {kept}" if _EMBEDDER is not None
                            else "lexical-only")
                        _emit_stage(on_progress, f"Load failed: {e}")
                        return _EMBEDDER
        finally:
            load_lease.release(lease)
    finally:
        if retired is not None and getattr(retired, "loaded_spec", None) == cur_spec:
            _move_on(retired, _EMBEDDER)
        elif retired is not None:
            _retire(retired)


def _load_failed(spec: Optional[str]) -> bool:
    """Whether the last load of ``embedding_model`` *spec* failed with the graphics cards chosen now."""
    from localm import card_use
    return _LOAD_FAILED_SPEC == spec and not card_use.moved(_LOAD_FAILED_CHOICE)


def _move_on(model, new) -> None:
    """Unload *model*, whose place *new* took on other graphics cards, once its calls have ended; later
    calls on it go to *new*. Called holding no lock; the wait is a daemon thread's."""
    model.moved_to = new

    def close() -> None:
        while _in_flight(model):
            time.sleep(0.05)
        model._stopped = True
        model.close()
        _livefeed.kick("embedding model unloaded")
    threading.Thread(target=close, daemon=True, name="embedder-moved").start()


def _retire(model) -> None:
    """Unload *model*, an embedder get_embedder replaced. Called holding no
    lock: an embed() in flight on it is stopped (``_stop_busy``), and it then
    raises RuntimeError."""
    if _in_flight(model):
        _stop_busy(model)
    else:
        model._stopped = True
        model.close()
    _livefeed.kick("embedding model unloaded")


class EmbeddingProbeFailed(Exception):
    """Raised by :func:`probe_embedding_model`; the message says why the model
    cannot produce embeddings."""


def probe_embedding_model(path: str) -> int:
    """Load the GGUF at *path* on the CPU in its own worker process, embed one
    test string with the configured ``embedding_pooling``, and unload it.
    Leaves the shared embedder untouched. Returns the vector dimension.

    Raises :class:`EmbeddingProbeFailed` when the model does not load, is a
    reranker (rank pooling), raises while embedding, or returns no vector, an
    empty one, or one with a NaN/inf component."""
    from localm.config import load_config
    pooling = resolve_pooling_setting(load_config().get("embedding_pooling"))
    try:
        emb = IsolatedEmbedder(path, n_gpu_layers=0, pooling_type=pooling)
    except Exception as e:
        raise EmbeddingProbeFailed(f"it could not be loaded ({e})") from e
    try:
        if getattr(emb, "effective_pooling", None) == _POOLING_RANK:
            raise EmbeddingProbeFailed(
                "it is a reranker (rank pooling): it scores query and document "
                "pairs and does not produce embeddings")
        try:
            vecs = emb.embed(["localm embedding self-test"])
        except Exception as e:
            raise EmbeddingProbeFailed(f"it failed to embed a test string ({e})") from e
        vec = vecs[0] if vecs else None
        if not vec:
            raise EmbeddingProbeFailed("it returned an empty vector for a test string")
        if not all(math.isfinite(x) for x in vec):
            raise EmbeddingProbeFailed(
                "it returned non-finite (NaN/inf) values for a test string")
        return len(vec)
    finally:
        emb._stopped = True
        emb.close()


class EmbeddedVectors(list):
    """A list of vectors that knows which embedding model produced them:
    ``model`` is the ``embedding_model`` value the embedder was loaded for, or
    None when that is not known. A RAG collection labels the vectors it stores
    with ``model``."""

    def __init__(self, vectors=(), model: Optional[str] = None) -> None:
        super().__init__(vectors)
        self.model = model

    def names_model(self, label: str) -> bool:
        """Whether *label* names the model that made these vectors
        (:func:`same_embedding_model`); False when ``model`` is None."""
        return bool(self.model) and same_embedding_model(self.model or "", label)


def same_embedding_model(a: str, b: str) -> bool:
    """Whether ``embedding_model`` values *a* and *b* name the same model: equal
    after stripping, or resolving (without downloading) to the same file. Reads
    the registry and stats files; records resolve outcomes like
    :func:`resolve_embedding_model_path`."""
    a, b = (a or "").strip(), (b or "").strip()
    if a == b:
        return True
    pa = resolve_embedding_model_path(allow_download=False, spec=a)
    pb = resolve_embedding_model_path(allow_download=False, spec=b)
    return bool(pa and pb and _same_file(pa, pb))


def embed_with(emb, texts: list[str]) -> EmbeddedVectors:
    """``emb.embed(texts)`` as :class:`EmbeddedVectors` labelled with the
    ``loaded_spec`` *emb* had when the call started."""
    spec = getattr(emb, "loaded_spec", None)
    return EmbeddedVectors(emb.embed(list(texts)), model=spec)


def embed_texts(texts: list[str]) -> Optional[EmbeddedVectors]:
    """Embed *texts* with the shared embedder, or None when unavailable. The
    result carries the name of the model that produced it
    (:class:`EmbeddedVectors`). Raises
    :class:`~localm.inference.load_lease.LoadBusyError` as :func:`get_embedder`."""
    emb = get_embedder()
    if emb is None:
        return None
    return embed_with(emb, texts)


def loaded_dim() -> Optional[int]:
    """Dimension of the currently-loaded embedder, or None if none is loaded.
    Does NOT trigger a load - safe for a cheap status probe (GUI picker)."""
    with _LOCK:
        return _EMBEDDER.dim if _EMBEDDER is not None else None


def model_vram_hold(model) -> Optional[int]:
    """*model*'s ``vram_hold_bytes`` when it is a non-negative int, else None
    (unknown)."""
    hold = getattr(model, "vram_hold_bytes", None)
    return hold if type(hold) is int and hold >= 0 else None


def resident_vram_hold() -> tuple[bool, Optional[int]]:
    """``(loaded, hold)``: whether the shared embedder is loaded and, when it
    is, the VRAM bytes a ``reset_embedder(force=False)`` would free: 0 while a
    request is using it, else ``model_vram_hold`` (None when unknown). Does
    not load. Takes ``_LOCK``; must not run on the event loop thread."""
    with _LOCK:
        current = _EMBEDDER
        busy = current is not None and _in_flight(current)
    if current is None:
        return False, None
    return True, 0 if busy else model_vram_hold(current)


def gpu_fallback_reason() -> Optional[str]:
    """Why the currently-loaded embedder dropped from GPU to CPU after a native
    crash (see IsolatedEmbedder.embed), or None when it hasn't (still on GPU,
    or configured for CPU from the start). Does NOT trigger a load.

    Path-scrubbed on the way out, like ``last_error`` below."""
    with _LOCK:
        raw = _EMBEDDER.gpu_fallback_reason if _EMBEDDER is not None else None
    return pathscrub.scrub_paths(raw) if raw else raw


def loaded_path() -> Optional[str]:
    """Filesystem path of the currently-loaded embedder, or None if none is
    loaded. Does NOT trigger a load. Lets a caller outside this module (the
    Models page, the targeted unload route) recognise a registered model entry
    as the resident embedder by comparing against the entry's own resolved
    path; the embedder never appears in ``http_server._engines``. Pairs with
    ``loaded_dim()``."""
    with _LOCK:
        return _EMBEDDER.model_path if _EMBEDDER is not None else None


def active_requests() -> int:
    """In-flight embed() calls on the currently-loaded embedder, or 0 if none is
    loaded. Mirrors ``Engine.active_requests`` - checked by http_server.py's
    unload-all/targeted-unload/shutdown/restart paths before releasing this
    embedder, the same way a pinned chat Engine is skipped by
    unload_all_models/unload_one_model."""
    with _LOCK:
        return _EMBEDDER.active_requests if _EMBEDDER is not None else 0


def _note_download_skipped() -> None:
    """Log at INFO, once per process for each configured known model, that a
    missing embedding model was not downloaded because net_mode does not allow
    automatic downloads, with the action that downloads it (``last_error()``).
    Later skips for the same model stay at DEBUG via the resolve path."""
    spec = _current_spec()
    if spec not in KNOWN_EMBEDDING_MODELS or spec in _DOWNLOAD_SKIP_NOTED:
        return
    _DOWNLOAD_SKIP_NOTED.add(spec)
    logger.info("embedder: %s", last_error() or
                f"embedding model {spec!r} not present and not auto-downloading")


def will_download_on_first_use() -> bool:
    """True when the next ``get_embedder()`` call will download the configured
    model first: nothing is loaded yet, no download was attempted, net_mode is
    ``allow``, the model is a known key, its file is neither on disk nor registered,
    and it is not the unset default while a usable embedding model is registered.
    Does no network I/O."""
    if _EMBEDDER is not None or _TRIED_DOWNLOAD:
        return False
    from localm.netpolicy import automatic_download_allowed
    if not automatic_download_allowed():
        return False
    spec = _current_spec()
    if spec not in KNOWN_EMBEDDING_MODELS or configured_model_path():
        return False
    return not _blocks_default_download(spec)


def last_error() -> Optional[str]:
    """Why the last embedding-model LOAD or RESOLVE failed (e.g. the model is not
    an embedding model, or the configured spec resolves to a HuggingFace-format
    directory rather than a GGUF file), or None. resolve_embedding_model_path
    records a failure here on every call, not only when a load is actually
    attempted (see _record_resolve_failure), so GET /api/rag/embedding can
    explain a broken embedding_model without anyone triggering an embed first.

    PATH-SCRUBBED on the way out. The stored message is the raw exception text,
    which for a load failure carries an absolute path, and every caller of this
    is an HTTP response (``GET /api/rag/embedding``, the 422 in routes/chat.py,
    the rag job log) readable by a rag-scoped, non-owner client.

    Scrubbed on READ, not at the assignment, so the WARNING logged at the
    failure site keeps the full path. Only the directory prefix is replaced;
    the CAUSE is preserved verbatim."""
    with _LOCK:
        raw = _LAST_ERROR
    return pathscrub.scrub_paths(raw) if raw else raw


def _in_flight(model) -> bool:
    """Whether *model* has requests in flight: an int ``active_requests``
    above 0 (anything else, such as a bare test double, reads as idle)."""
    active = getattr(model, "active_requests", 0)
    return isinstance(active, int) and active > 0


def reset_embedder(*, force: bool = True) -> bool:
    """Drop the cached embedder and its negative caches (tests / a model
    change). Returns True if an embedder was actually cleared, False if none
    was loaded or (``force=False``) one was loaded but pinned.

    ``force=False`` checks ``active_requests() == 0`` and clears the embedder
    in the SAME ``_LOCK`` acquisition, atomically, with no ``await`` between
    the read and the close. That check must not be made separately by the
    caller: ``IsolatedEmbedder.embed()`` pins ``active_requests`` without
    taking ``_LOCK``, so a concurrent embed() could start between an unlocked
    check and the ``close()`` below and have its worker torn out from under it.

    ``force=True`` (the default) clears unconditionally, for callers that must
    tear down regardless of a pin (e.g. an explicit model-selection change).
    A pinned embedder is detached under ``_LOCK`` and then stopped outside it
    (``IsolatedEmbedder.stop``): its worker is killed and every embed() in
    flight on it raises RuntimeError. Blocks until the running call has left,
    at most ``_STOP_TIMEOUT`` seconds.
    ``release_for_exit()`` does NOT go through this function at all - see its
    own docstring.

    A pinned (``force=False``, busy) embedder is a full no-op, including the
    negative caches. Otherwise ``_LOAD_FAILED_SPEC``/``_TRIED_DOWNLOAD``/
    ``_LAST_ERROR``/``_LAST_RESOLVE_WARNED`` are always cleared alongside
    ``_EMBEDDER``, even when no embedder was loaded at all and only a cached
    load FAILURE was latched, so the next ``get_embedder()`` retries fresh."""
    global _EMBEDDER, _LOAD_FAILED_SPEC, _TRIED_DOWNLOAD
    global _LAST_ERROR, _LAST_RESOLVE_WARNED
    with _LOCK:
        busy = _EMBEDDER is not None and _in_flight(_EMBEDDER)
        if not force and busy:
            return False
        current = _EMBEDDER
        if current is not None and not busy:
            current._stopped = True
            current.close()
        _EMBEDDER = None
        _LOAD_FAILED_SPEC = None
        _TRIED_DOWNLOAD = False
        _LAST_ERROR = None
        _LAST_RESOLVE_WARNED = None
    if current is not None and busy:
        _stop_busy(current)
    if current is not None:
        _livefeed.kick("embedding model unloaded")
    return current is not None


def _stop_busy(model) -> None:
    """Stop *model*, detached from the module while requests were in flight
    on it: ``model.stop()`` when it has one, else ``model.close()``."""
    stop = getattr(model, "stop", None)
    if callable(stop):
        stop()
    else:
        model.close()


def release_for_exit() -> bool:
    """Release the isolated embedder worker for a caller that is about to
    ``os._exit()`` / ``os.execv()``. Returns True if a worker was released.

    Both of those bypass ``atexit``, and multiprocessing's daemon-child
    reclamation IS an atexit hook (``multiprocessing.util._exit_function``), so
    a worker left running does NOT die with the parent: it survives as an
    orphan still holding its model in VRAM.

    Nothing here takes ``_LOCK``, and nothing here may: ``get_embedder()``
    holds ``_LOCK`` for the full duration of an embedding-model load, so a stop
    or restart issued during a load would block on the guard itself. The
    singleton is snapshotted directly, a best-effort read.

    A BUSY worker (a request is mid-``embed()``) is terminated WITHOUT waiting;
    the polite "shutdown" command would queue behind the in-flight embed and
    stall the exit for the grace period. An IDLE worker gets the polite command
    first, so the child frees the model cleanly before it goes.

    The module singleton is NOT cleared - that is reset_embedder()'s job, and
    it needs ``_LOCK``."""
    emb = _EMBEDDER
    if emb is None:
        return False
    runner = getattr(emb, "_runner", None)
    if runner is None:
        return False
    busy = getattr(emb, "active_requests", 0) > 0
    runner.shutdown(grace=0 if busy else 5.0)
    return True


# Torn down explicitly at interpreter exit so the worker's queue feeder threads
# never delay shutdown. The embedder outlives any single request and is not torn
# down by an owning caller on every unload.
atexit.register(reset_embedder)
