# SPDX-License-Identifier: AGPL-3.0-or-later
"""
Low-level ctypes bindings for the llama.cpp C API.

All functions are bound lazily on first access via the module-level ``lib``
property so the DLL is not loaded until something actually imports this module.

Naming convention mirrors the C API exactly (llama_xyz → llama_xyz).
"""

from __future__ import annotations

import ctypes
import re
import sys
from typing import Any, Optional

from ._loader import load_lib
from ._structs import (
    LlamaBatch,
    LlamaChatMessage,
    LlamaSamplerChainParams,
    LlamaTokenDataArray,
    llama_token,
)


def _model_params_class():
    """The ``llama_model_params`` ctypes class matching the LOADED runtime.

    upstream reordered that struct in place at an unchanged 72-byte size and
    later inserted ``lazy_mode`` mid-struct (see ``_structs``' docstring), so
    the class cannot be a module constant - it is a property of whichever
    library got loaded. Resolved once per process by
    ``_abi.model_params_layout``; imported lazily to keep the
    ``_api -> _abi -> _loader`` import order acyclic."""
    from ._abi import model_params_class, model_params_layout
    return model_params_class(model_params_layout())


def _context_params_class():
    """The ``llama_context_params`` ctypes class matching the LOADED runtime.

    upstream inserts new fields (``n_outputs_max_per_seq``, ``moe_cache_size``,
    ``type_act``, ...) partway through that struct (see ``_structs``), so - same reasoning as
    ``_model_params_class`` above - the class cannot be a module constant.
    Resolved once per process by ``_abi.context_params_layout``; imported
    lazily to keep the ``_api -> _abi -> _loader`` import order acyclic."""
    from ._abi import context_params_class, context_params_layout
    return context_params_class(context_params_layout())

# Opaque handle types
LlamaModel   = ctypes.c_void_p   # struct llama_model*
LlamaContext = ctypes.c_void_p   # struct llama_context*
LlamaSampler = ctypes.c_void_p   # struct llama_sampler*
LlamaVocab   = ctypes.c_void_p   # struct llama_vocab*


def _bind(fn_name: str, restype, *argtypes):
    """Retrieve a function from the DLL and set its signature."""
    lib = load_lib()
    fn = getattr(lib, fn_name)
    fn.restype = restype
    fn.argtypes = list(argtypes)
    return fn


# ---------------------------------------------------------------------------
#  Backend lifecycle
# ---------------------------------------------------------------------------

def llama_backend_init() -> None:
    _bind("llama_backend_init", None)()


def llama_backend_free() -> None:
    _bind("llama_backend_free", None)()


def llama_supports_gpu_offload() -> bool:
    """True when the loaded runtime has a GPU backend (``llama_supports_gpu_offload``);
    False for a CPU-only runtime. True as well when the runtime does not export
    the function, since its answer is then unknown."""
    lib = load_lib()
    if not hasattr(lib, "llama_supports_gpu_offload"):
        return True
    return bool(_bind("llama_supports_gpu_offload", ctypes.c_bool)())


# ---------------------------------------------------------------------------
#  Default params
# ---------------------------------------------------------------------------

def llama_model_default_params():
    """Native default model params, as an instance of the LOADED build's layout.

    The concrete class is ``LlamaModelParamsV1``, ``...V2`` or ``...V3`` -
    callers must not assume any of them. Fields present in all three
    (``n_gpu_layers``, ``split_mode``, ``main_gpu``, ``tensor_split``,
    ``tensor_buft_overrides``, ...) can be set directly; for mmap use
    ``_structs.set_use_mmap``, which is the one field with no V2/V3
    counterpart. ``lazy_mode`` exists on V3 only and arrives with the build's
    own default."""
    fn = _bind("llama_model_default_params", _model_params_class())
    return fn()


def llama_context_default_params():
    """Native default context params, as an instance of the LOADED build's
    layout. The concrete class is one of ``LlamaContextParamsV1`` to
    ``...V7`` - callers must not assume any of them (same contract as
    ``llama_model_default_params`` above). Every field this codebase sets or
    reads (``n_ctx``, ``n_batch``, ``rope_scaling_type``, ``offload_kqv``, ...)
    is named identically in all of them, since each split is a single INSERTED
    field, not a rename or reorder of anything already in use - see ``_structs``.
    A field no caller sets keeps the build's own default, except the two thread
    counts, which are ``cpu_threads.context_threads()`` once that is configured in
    this process."""
    from localm import cpu_threads
    fn = _bind("llama_context_default_params", _context_params_class())
    params = fn()
    threads = cpu_threads.context_threads()
    if threads:
        params.n_threads = params.n_threads_batch = threads
    return params


def llama_sampler_chain_default_params() -> LlamaSamplerChainParams:
    fn = _bind("llama_sampler_chain_default_params", LlamaSamplerChainParams)
    return fn()


# ---------------------------------------------------------------------------
#  Model loading / freeing
# ---------------------------------------------------------------------------

_amx_said = False
# The first upstream build that frees AMX weights with the matching function.
_AMX_FREE_REPAIRED = 13800
# The first upstream build that prefetches nothing with MoE experts in system RAM.
_EXPERTS_NOT_PREFETCHED = 13698
# The upstream build number in a recorded build: the whole of "b13800", the CPU part
# of an amd-rocm "b1415-cpu-b13614".
_UPSTREAM_BUILD_RE = re.compile(r"(?:^|-cpu-)b(\d{5,})$")


def _upstream_build() -> int:
    """The number of the upstream build recorded for the runtime in use, 0 when none
    is recorded or it cannot be read. Never raises."""
    from ._loader import build_in_use
    try:
        found = _UPSTREAM_BUILD_RE.search(build_in_use() or "")
    except Exception:  # noqa: BLE001 - an unreadable build is an unknown one
        return 0
    return int(found.group(1)) if found else 0


def keep_weights_out_of_amx(params) -> bool:
    """On Windows, set *params*' ``use_extra_bufts`` to False when the loaded
    runtime's CPU device offers the ``AMX`` buffer type
    (``_loader.cpu_extra_buffer_type_names``) and its build is older than b13800:
    that buffer type then releases its ``_aligned_malloc`` block with ``free()``,
    which corrupts the heap when the model is freed (llama.cpp issue 33655). Logged
    at DEBUG once per process.
    Returns True when it turned the extra buffer types off; False off Windows,
    without the field, when it is already off, on a build recorded as b13800 or newer
    (:func:`_upstream_build`), or when the runtime offers no
    AMX buffer type or the list cannot be read. Never raises."""
    global _amx_said
    if sys.platform != "win32" or not getattr(params, "use_extra_bufts", False):
        return False
    from ._loader import cpu_extra_buffer_type_names
    names = cpu_extra_buffer_type_names()
    if not names or "AMX" not in names or _upstream_build() >= _AMX_FREE_REPAIRED:
        return False
    params.use_extra_bufts = False
    if not _amx_said:
        _amx_said = True
        from localm.debuglog import logger as _dbg
        _dbg.debug("model load: the CPU offers the AMX weight buffer type (%s); its free "
                   "corrupts the heap on Windows (llama.cpp issue 33655), so weights load "
                   "without the CPU extra buffer types", ", ".join(names))
    return True


def llama_model_load_from_file(
    path: str,
    params,
) -> Optional[ctypes.c_void_p]:
    """``llama_model_load_from_file`` for *path* with *params*, a layout of the
    loaded build (``llama_model_default_params``; TypeError for another),
    after :func:`keep_weights_out_of_amx`. On Windows a mapped file is prefetched
    in pieces (``_prefetch_pieces``), unless llama.cpp prefetches nothing
    (:func:`_prefetch_left_out`)."""
    cls = _model_params_class()
    if not isinstance(params, cls):
        # Passing another layout's class by value would marshal main_gpu and
        # the load/mmap flags into the wrong native fields with no error from
        # ctypes and no crash from llama.cpp, so this refuses instead.
        raise TypeError(
            f"model params are {type(params).__name__} but the loaded llama "
            f"runtime uses {cls.__name__}; build them with "
            "_api.llama_model_default_params()")
    keep_weights_out_of_amx(params)
    fn = _bind(
        "llama_model_load_from_file",
        LlamaModel,
        ctypes.c_char_p,
        cls,
    )
    result = None
    from ._prefetch_pieces import prefetch_in_pieces
    handle = load_lib()._handle if sys.platform == "win32" else 0
    with prefetch_in_pieces(handle, lambda: bool(result) and _file_was_mapped(path, params),
                            lambda: _prefetch_left_out(result, path, params)):
        result = fn(path.encode(), params)
    return result if result else None


def _file_was_mapped(path: str, params) -> bool:
    """Whether the load of *path* with *params* that just ended mapped the file:
    the mode *params* asks for, and for the build's own choice whether this process
    maps it now. False for a load that reads no weights (``vocab_only``,
    ``no_alloc``)."""
    from ._structs import LLAMA_LOAD_MODE_AUTO, get_use_mmap
    if params.vocab_only or params.no_alloc:
        return False
    if getattr(params, "load_mode", None) != LLAMA_LOAD_MODE_AUTO:
        return get_use_mmap(params)
    from ._mapped_pages import _mapped_views, model_file_names
    try:
        return bool(_mapped_views(model_file_names(path)))
    except Exception as exc:
        from localm.debuglog import logger as _dbg
        _dbg.debug("model file: the mapped views were not listed (%s)", type(exc).__name__)
        return False


def _prefetch_left_out(model, path: str, params) -> str:
    """Why llama.cpp prefetches nothing of the mapped *path* it loaded as *model*
    with *params*, "" when no reason is known. There are two, both only with layers on
    a GPU and without a lock in RAM: MoE experts kept in system RAM, not given for a build
    recorded as older than b13698, and model files larger than the RAM. Never raises."""
    from ._mapped_pages import model_file_names
    from ._sizing import ram_reading
    from ._structs import get_use_mlock
    try:
        layers = params.n_gpu_layers
        if layers == 0 or get_use_mlock(params) or not llama_supports_gpu_offload():
            return ""
        arch = llama_model_meta_val_str(model, "general.architecture")
        experts = int(llama_model_meta_val_str(model, f"{arch}.expert_count") or 0)
        if (experts and not 0 < _upstream_build() < _EXPERTS_NOT_PREFETCHED
                and (params.tensor_buft_overrides
                     or 0 < layers <= int(llama_model_meta_val_str(model, f"{arch}.block_count") or 0))):
            return "MoE experts are kept in system RAM"
        from pathlib import Path
        total = ram_reading()[0]
        size = sum((Path(path).parent / name).stat().st_size for name in model_file_names(path))
        return "the model files are larger than the RAM" if total and size > total else ""
    except Exception as exc:
        from localm.debuglog import logger as _dbg
        _dbg.debug("model file: why nothing was prefetched is not known (%s: %s)",
                   type(exc).__name__, exc)
        return ""


def llama_model_free(model: ctypes.c_void_p) -> None:
    _bind("llama_model_free", None, LlamaModel)(model)


# ---------------------------------------------------------------------------
#  Context creation / freeing
# ---------------------------------------------------------------------------

def llama_init_from_model(
    model: ctypes.c_void_p,
    params,
) -> Optional[ctypes.c_void_p]:
    """A new context for *model*, or None when the runtime refuses. Sets
    ``params.swa_full`` to True on the caller's *params* before creating it.
    A device allocation past the video memory this process may keep resident is
    refused while the context is created (``_alloc_guard.alloc_guard``, off
    inside ``_alloc_guard.suspended``), which returns None. Inside the guard the
    context's memory module (KV cache, recurrent state) is allocated in pieces
    of at most ``_weight_pieces.CONTEXT_PIECE_BYTES`` on Windows GPUs
    (``_weight_pieces.weight_pieces``); the limit ends at
    ``_weight_pieces.MEMORY_DONE_LINE`` and is back for the module's second allocation
    (``MEMORY_AGAIN_LINES``), so the scheduler's compute buffers are
    one allocation per buffer type.
    Raises TypeError when *params* is not the loaded build's layout."""
    cls = _context_params_class()
    if not isinstance(params, cls):
        # Same corruption risk llama_model_load_from_file guards against
        # above, on the other params struct: marshaling the wrong
        # context_params layout by value lands rope_scaling_type/pooling_type/
        # attention_type/... at the wrong native offsets with no error from
        # ctypes and no crash from llama.cpp, so this refuses instead.
        raise TypeError(
            f"context params are {type(params).__name__} but the loaded "
            f"llama runtime uses {cls.__name__}; build them with "
            "_api.llama_context_default_params()")
    # Every context keeps the full-size sliding-window cache: KV prefix reuse
    # cuts the cache at any earlier position. See
    # test_every_context_is_created_with_the_full_swa_cache.
    params.swa_full = True
    fn = _bind(
        "llama_init_from_model",
        LlamaContext,
        LlamaModel,
        cls,
    )
    from ._alloc_guard import alloc_guard, note_created
    from ._weight_pieces import (CONTEXT_PIECE_BYTES, MEMORY_AGAIN_LINES,
                                 MEMORY_DONE_LINE, weight_pieces)
    with alloc_guard() as guarded, weight_pieces(CONTEXT_PIECE_BYTES, "context buffers",
                                                 until_line=MEMORY_DONE_LINE,
                                                 again=MEMORY_AGAIN_LINES):
        result = fn(model, params)
    if result:
        note_created(result, guarded)
    return result if result else None


def llama_free(ctx: ctypes.c_void_p) -> None:
    from ._alloc_guard import note_free
    note_free(ctx)
    _bind("llama_free", None, LlamaContext)(ctx)


# ---------------------------------------------------------------------------
#  LoRA adapters
# ---------------------------------------------------------------------------

LlamaAdapterLora = ctypes.c_void_p   # struct llama_adapter_lora*


def has_lora_api() -> bool:
    """True when this llama.dll exports the LoRA adapter functions
    (``llama_adapter_lora_init`` / ``_free`` and ``llama_set_adapters_lora``),
    so a caller can load adapters instead of raising AttributeError on a
    stripped build."""
    lib = load_lib()
    return all(hasattr(lib, fn) for fn in (
        "llama_adapter_lora_init", "llama_adapter_lora_free",
        "llama_set_adapters_lora"))


def llama_adapter_lora_init(model: ctypes.c_void_p, path: str) -> Optional[ctypes.c_void_p]:
    """Load the GGUF LoRA adapter at *path* for *model*, or None when the
    native loader refused it (it logs the reason). The adapter stays valid
    until ``llama_adapter_lora_free`` or the model is freed. Only call after
    has_lora_api()."""
    fn = _bind("llama_adapter_lora_init", LlamaAdapterLora, LlamaModel, ctypes.c_char_p)
    result = fn(model, path.encode("utf-8"))
    return result if result else None


def llama_adapter_lora_free(adapter: ctypes.c_void_p) -> None:
    """Free an adapter returned by llama_adapter_lora_init. Only call after
    has_lora_api()."""
    _bind("llama_adapter_lora_free", None, LlamaAdapterLora)(adapter)


def llama_set_adapters_lora(ctx: ctypes.c_void_p, adapters: list, scales: list) -> int:
    """Make exactly *adapters* (handles from llama_adapter_lora_init) active on
    *ctx*, each multiplied by the matching entry of *scales*, replacing whatever
    was active. Returns 0 on success. An adapter with scale 0 is not applied.
    An empty list clears every adapter. Only call after has_lora_api().

    The two lists must have equal length; the native call aborts the process on
    a null array with a non-zero count, so a mismatch raises ValueError here."""
    if len(adapters) != len(scales):
        raise ValueError(
            f"{len(adapters)} adapters but {len(scales)} scales")
    fn = _bind("llama_set_adapters_lora", ctypes.c_int32, LlamaContext,
               ctypes.POINTER(LlamaAdapterLora), ctypes.c_size_t,
               ctypes.POINTER(ctypes.c_float))
    n = len(adapters)
    if n == 0:
        return int(fn(ctx, None, 0, None))
    handles = (LlamaAdapterLora * n)(*adapters)
    factors = (ctypes.c_float * n)(*scales)
    return int(fn(ctx, handles, n, factors))


# ---------------------------------------------------------------------------
#  Context / model accessors
# ---------------------------------------------------------------------------

def llama_get_model(ctx: ctypes.c_void_p) -> ctypes.c_void_p:
    return _bind("llama_get_model", LlamaModel, LlamaContext)(ctx)


def llama_n_ctx(ctx: ctypes.c_void_p) -> int:
    return _bind("llama_n_ctx", ctypes.c_uint32, LlamaContext)(ctx)


def llama_set_causal_attn(ctx: ctypes.c_void_p, causal: bool) -> None:
    """Switch the context between causal and bidirectional attention. Only call
    after has_diffusion_api()."""
    _bind("llama_set_causal_attn", None, LlamaContext, ctypes.c_bool)(ctx, causal)


def llama_n_ctx_seq(ctx: ctypes.c_void_p) -> Optional[int]:
    """The effective per-SEQUENCE context window, or None on a build old
    enough to predate this accessor (optional, like llama_model_has_mtp
    above - hasattr-gated, never raises on an absent symbol).

    With kv_unified honoured this is close to llama_n_ctx(ctx); with
    kv_unified silently not honoured (n_ctx sliced across n_seq_max private
    KV slots instead of one shared cache) it is far smaller. There is no
    direct getter for the kv_unified flag itself once a context exists, so
    this is the closest observable proxy - see embedder._warn_if_context_config_drifted."""
    lib = load_lib()
    if not hasattr(lib, "llama_n_ctx_seq"):
        return None
    return int(_bind("llama_n_ctx_seq", ctypes.c_uint32, LlamaContext)(ctx))


def llama_model_n_ctx_train(model: ctypes.c_void_p) -> int:
    return _bind("llama_model_n_ctx_train", ctypes.c_int32, LlamaModel)(model)


def llama_model_n_embd(model: ctypes.c_void_p) -> int:
    return _bind("llama_model_n_embd", ctypes.c_int32, LlamaModel)(model)


def llama_model_n_embd_inp(model: ctypes.c_void_p) -> int:
    """Floats per input embedding row (the width of an encoded image chunk), or
    ``llama_model_n_embd`` on a build that does not export this accessor."""
    if hasattr(load_lib(), "llama_model_n_embd_inp"):
        return _bind("llama_model_n_embd_inp", ctypes.c_int32, LlamaModel)(model)
    return llama_model_n_embd(model)


def llama_model_n_embd_out(model: ctypes.c_void_p) -> int:
    """Floats per output hidden-state row, or ``llama_model_n_embd`` on a build
    that does not export this accessor."""
    if hasattr(load_lib(), "llama_model_n_embd_out"):
        return _bind("llama_model_n_embd_out", ctypes.c_int32, LlamaModel)(model)
    return llama_model_n_embd(model)


def llama_model_n_embd_nextn(model: ctypes.c_void_p) -> int:
    """Floats per next-n hidden-state row, the width of an MTP draft's state
    embedding (four times ``n_embd`` on a model with four hyper-connection
    streams), or ``llama_model_n_embd_out`` on a build that does not export
    this accessor, where that width serves both."""
    if hasattr(load_lib(), "llama_model_n_embd_nextn"):
        return _bind("llama_model_n_embd_nextn", ctypes.c_int32, LlamaModel)(model)
    return llama_model_n_embd_out(model)


def llama_model_n_layer(model: ctypes.c_void_p) -> int:
    return _bind("llama_model_n_layer", ctypes.c_int32, LlamaModel)(model)


def llama_model_n_swa(model: ctypes.c_void_p) -> int:
    """Tokens in the sliding attention window of the model, 0 without one."""
    return _bind("llama_model_n_swa", ctypes.c_int32, LlamaModel)(model)


def has_model_meta_api() -> bool:
    """True when this llama.dll exports the GGUF metadata reader, so a caller can
    ask what a model DECLARES about itself (e.g. its trained pooling type) before
    creating a context. Every current build exports it (probed on the shipped
    runtime); the guard lets an exotic stripped build degrade instead of raising
    AttributeError - same pattern as has_kv_head_api()/has_memory_api()."""
    lib = load_lib()
    return hasattr(lib, "llama_model_meta_val_str")


def llama_model_meta_val_str(model: ctypes.c_void_p, key: str) -> Optional[str]:
    """Value of GGUF metadata *key* as a string, or None when the key is absent
    or unreadable. Only call after has_model_meta_api().

    A missing key is a NORMAL answer, not a failure: most GGUFs declare only a
    subset of keys, so the caller must distinguish "not declared" (None) from a
    declared value."""
    fn = _bind("llama_model_meta_val_str", ctypes.c_int32, LlamaModel,
               ctypes.c_char_p, ctypes.c_char_p, ctypes.c_size_t)
    buf = ctypes.create_string_buffer(256)
    n = fn(model, key.encode("utf-8"), buf, len(buf))
    if n < 0:                      # llama.cpp returns -1 for an absent key
        return None
    return buf.value.decode("utf-8", "replace")


def has_kv_head_api() -> bool:
    """True when this llama.dll exports llama_model_n_head + llama_model_n_head_kv,
    so the KV-cache size per token can be computed EXACTLY from the model's
    attention shape (heads x head_dim x layers) instead of estimated from file
    size. Every current build exports them (probed on the shipped cpu / vulkan /
    amd-rocm runtimes); the guard lets an exotic stripped build fall back to the
    size-class heuristic instead of raising AttributeError - same pattern as
    has_memory_api()/has_penalties_sampler()."""
    lib = load_lib()
    return all(hasattr(lib, fn)
               for fn in ("llama_model_n_head", "llama_model_n_head_kv"))


def llama_model_n_head(model: ctypes.c_void_p) -> int:
    """Number of attention (query) heads. Only call after has_kv_head_api()."""
    return _bind("llama_model_n_head", ctypes.c_int32, LlamaModel)(model)


def llama_model_n_head_kv(model: ctypes.c_void_p) -> int:
    """Number of key/value heads - fewer than n_head under grouped-query
    attention, which is exactly what makes the KV cache smaller than a naive
    n_head estimate. Only call after has_kv_head_api().

    REPORTS LAYER 0 ONLY. Upstream's llama_model_n_head_kv calls
    llama_hparams::n_head_kv(), whose il parameter defaults to 0 (verified in
    llama.cpp's own llama-hparams.cpp/llama-model.cpp). On a UNIFORM stack every
    layer agrees, so layer 0 speaks for all of them; on a HYBRID one it does not,
    and multiplying this by the layer count over-charges. Callers doing that must
    gate on has_hybrid_api()/llama_model_is_hybrid first."""
    return _bind("llama_model_n_head_kv", ctypes.c_int32, LlamaModel)(model)


def has_hybrid_api() -> bool:
    """True when this llama.dll exports llama_model_is_recurrent +
    llama_model_is_hybrid, so a caller can tell whether the stack mixes attention
    layers with recurrent ones (whose fixed-size state is NOT a per-token KV
    cache) instead of assuming every layer attends. Probed as bindable on the
    shipped runtime; the guard lets an exotic stripped build degrade rather than
    raise AttributeError - same pattern as has_kv_head_api()/has_memory_api()."""
    lib = load_lib()
    return all(hasattr(lib, fn)
               for fn in ("llama_model_is_recurrent", "llama_model_is_hybrid"))


def llama_model_is_recurrent(model: ctypes.c_void_p) -> bool:
    """True for a fully recurrent architecture (Mamba, RWKV ...), which keeps a
    fixed-size state and no growing KV cache. Only call after has_hybrid_api()."""
    return bool(_bind("llama_model_is_recurrent", ctypes.c_bool, LlamaModel)(model))


def llama_model_is_hybrid(model: ctypes.c_void_p) -> bool:
    """True for a hybrid architecture (Qwen3-Next, Granite 4 H, LFM2, Jamba,
    Falcon-H1 ...), where only SOME layers attend and the rest keep a fixed-size
    recurrent state. Only call after has_hybrid_api()."""
    return bool(_bind("llama_model_is_hybrid", ctypes.c_bool, LlamaModel)(model))


_DIFFUSION_SYMBOLS = ("llama_model_is_diffusion", "llama_vocab_mask",
                      "llama_set_causal_attn", "llama_sampler_apply",
                      "llama_n_ubatch")


def has_diffusion_api() -> bool:
    """True when this llama.dll exports every call the diffusion sampler
    (``_diffusion.py``) needs, an encoder pass included. False on a build
    without them; never raises."""
    lib = load_lib()
    return all(hasattr(lib, fn) for fn in _DIFFUSION_SYMBOLS) and has_encode()


def llama_model_is_diffusion(model: ctypes.c_void_p) -> bool:
    """True for a diffusion language model (Dream, LLaDA, LLaDA-MoE, RND1),
    which keeps no KV cache and is denoised over a whole canvas rather than
    decoded token by token. False on a build that does not export the call."""
    if not hasattr(load_lib(), "llama_model_is_diffusion"):
        return False
    return bool(_bind("llama_model_is_diffusion", ctypes.c_bool, LlamaModel)(model))


# ---------------------------------------------------------------------------
#  Vocabulary / tokenisation
# ---------------------------------------------------------------------------

def llama_model_get_vocab(model: ctypes.c_void_p) -> ctypes.c_void_p:
    return _bind("llama_model_get_vocab", LlamaVocab, LlamaModel)(model)


def llama_vocab_n_tokens(vocab: ctypes.c_void_p) -> int:
    return _bind("llama_vocab_n_tokens", ctypes.c_int32, LlamaVocab)(vocab)


def llama_vocab_type(vocab: ctypes.c_void_p) -> int:
    """The vocabulary's tokenizer type (``enum llama_vocab_type``)."""
    return _bind("llama_vocab_type", ctypes.c_int32, LlamaVocab)(vocab)


def llama_vocab_get_text(vocab: ctypes.c_void_p, token: int) -> bytes:
    """The stored text of *token*, b"" when the runtime returns none."""
    out = _bind("llama_vocab_get_text", ctypes.c_char_p, LlamaVocab, llama_token)(vocab, token)
    return out or b""


def has_vocab_attr_api() -> bool:
    """True when this llama.dll exports ``llama_vocab_get_attr``."""
    return hasattr(load_lib(), "llama_vocab_get_attr")


def llama_vocab_get_attr(vocab: ctypes.c_void_p, token: int) -> int:
    """The ``enum llama_token_attr`` bit set of *token*. Only call after
    has_vocab_attr_api()."""
    return _bind("llama_vocab_get_attr", ctypes.c_int32, LlamaVocab, llama_token)(vocab, token)


def llama_vocab_bos(vocab: ctypes.c_void_p) -> int:
    return _bind("llama_vocab_bos", llama_token, LlamaVocab)(vocab)


def llama_vocab_eos(vocab: ctypes.c_void_p) -> int:
    return _bind("llama_vocab_eos", llama_token, LlamaVocab)(vocab)


def llama_tokenize(
    vocab: ctypes.c_void_p,
    text: bytes,
    n_text: int,
    tokens_out: ctypes.Array,
    n_tokens_max: int,
    add_special: bool,
    parse_special: bool,
) -> int:
    """
    Tokenise *text* into *tokens_out*.

    Returns the number of tokens written (positive) or the negative of the
    number needed if the buffer was too small.
    """
    fn = _bind(
        "llama_tokenize",
        ctypes.c_int32,
        LlamaVocab,
        ctypes.c_char_p,
        ctypes.c_int32,
        ctypes.POINTER(llama_token),
        ctypes.c_int32,
        ctypes.c_bool,
        ctypes.c_bool,
    )
    return fn(vocab, text, n_text, tokens_out, n_tokens_max, add_special, parse_special)


def llama_token_to_piece(
    vocab: ctypes.c_void_p,
    token: int,
    buf: ctypes.Array,
    length: int,
    lstrip: int,
    special: bool,
) -> int:
    """Convert a single token id to its text representation."""
    fn = _bind(
        "llama_token_to_piece",
        ctypes.c_int32,
        LlamaVocab,
        llama_token,
        ctypes.c_char_p,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_bool,
    )
    return fn(vocab, token, buf, length, lstrip, special)


def llama_detokenize(
    vocab: ctypes.c_void_p,
    tokens: ctypes.Array,
    n_tokens: int,
    text_out: ctypes.Array,
    text_size: int,
    remove_special: bool,
    unparse_special: bool,
) -> int:
    fn = _bind(
        "llama_detokenize",
        ctypes.c_int32,
        LlamaVocab,
        ctypes.POINTER(llama_token),
        ctypes.c_int32,
        ctypes.c_char_p,
        ctypes.c_int32,
        ctypes.c_bool,
        ctypes.c_bool,
    )
    return fn(vocab, tokens, n_tokens, text_out, text_size, remove_special, unparse_special)


# ---------------------------------------------------------------------------
#  Special token helpers
# ---------------------------------------------------------------------------

def has_rerank_api() -> bool:
    """True when this llama.dll exports the vocabulary special-token accessors and
    the classifier-head accessors a reranker needs to build and read a query /
    document pair. Every current build exports them; the probe lets an exotic
    stripped build refuse reranking instead of raising AttributeError."""
    lib = load_lib()
    return all(hasattr(lib, fn) for fn in (
        "llama_vocab_bos", "llama_vocab_eos", "llama_vocab_sep",
        "llama_vocab_get_add_bos", "llama_vocab_get_add_eos",
        "llama_vocab_get_add_sep", "llama_model_n_cls_out",
        "llama_model_cls_label"))


def llama_vocab_sep(vocab: ctypes.c_void_p) -> int:
    """Sentence-separator token id, or -1 when the vocabulary has none."""
    return _bind("llama_vocab_sep", llama_token, LlamaVocab)(vocab)


def llama_vocab_get_add_sep(vocab: ctypes.c_void_p) -> bool:
    return bool(_bind("llama_vocab_get_add_sep", ctypes.c_bool, LlamaVocab)(vocab))


def llama_model_n_cls_out(model: ctypes.c_void_p) -> int:
    """Number of values the classifier head produces per sequence: the count of
    ``<arch>.classifier.output_labels``, or 1 when the model declares none."""
    return int(_bind("llama_model_n_cls_out", ctypes.c_uint32, LlamaModel)(model))


def llama_model_cls_label(model: ctypes.c_void_p, i: int) -> Optional[str]:
    """Label *i* of the classifier head, or None when the model declares no
    label at that index."""
    fn = _bind("llama_model_cls_label", ctypes.c_char_p, LlamaModel, ctypes.c_uint32)
    result = fn(model, i)
    return result.decode("utf-8", "replace") if result else None


def llama_vocab_is_eog(vocab: ctypes.c_void_p, token: int) -> bool:
    return bool(_bind("llama_vocab_is_eog", ctypes.c_bool, LlamaVocab, llama_token)(vocab, token))


def llama_vocab_mask(vocab: ctypes.c_void_p) -> int:
    """The vocabulary's mask token, or -1 (LLAMA_TOKEN_NULL) when it declares
    none. Only call after has_diffusion_api()."""
    return int(_bind("llama_vocab_mask", llama_token, LlamaVocab)(vocab))


# ---------------------------------------------------------------------------
#  Chat template
# ---------------------------------------------------------------------------

def llama_model_chat_template(model: ctypes.c_void_p, name: Optional[bytes] = None) -> Optional[str]:
    fn = _bind("llama_model_chat_template", ctypes.c_char_p, LlamaModel, ctypes.c_char_p)
    result = fn(model, name)
    return result.decode(errors="replace") if result else None


def llama_chat_apply_template(
    tmpl: Optional[bytes],
    messages: ctypes.Array,   # LlamaChatMessage[]
    n_messages: int,
    add_assistant: bool,
    buf: ctypes.Array,
    length: int,
) -> int:
    """
    Apply a Jinja-ish chat template to a list of messages.

    Parameters
    ----------
    tmpl:
        Raw template string obtained from ``llama_model_chat_template()``.
        Pass *None* to fall back to the built-in "chatml" template.
    messages:
        A ctypes array of ``LlamaChatMessage`` structs.
    n_messages:
        Number of elements in *messages*.
    add_assistant:
        If True, append the assistant-turn start tokens so the model knows
        it should continue generating.
    buf:
        Output buffer.
    length:
        Size of *buf*.  If the required output is larger, the function returns
        the total bytes needed (positive) so you can reallocate and retry.

    Returns
    -------
    int
        Number of bytes written.  If > *length*, the buffer was too small -
        reallocate and call again.
    """
    fn = _bind(
        "llama_chat_apply_template",
        ctypes.c_int32,
        ctypes.c_char_p,                         # tmpl
        ctypes.POINTER(LlamaChatMessage),         # chat
        ctypes.c_size_t,                          # n_msg
        ctypes.c_bool,                            # add_ass
        ctypes.c_char_p,                          # buf
        ctypes.c_int32,                           # length
    )
    return fn(tmpl, messages, n_messages, add_assistant, buf, length)


# ---------------------------------------------------------------------------
#  Batch
# ---------------------------------------------------------------------------

# A LlamaBatch is localm's own container with the layout of the C struct
# ``llama_batch``: callers fill its arrays, and llama_decode / llama_encode below
# hand it to the runtime. The arrays are allocated here rather than by the
# runtime's llama_batch_init, so no batch call depends on the functions
# upstream deprecated at b12470 (llama_batch_init, llama_batch_free,
# llama_batch_get_one, llama_decode, llama_encode).

# Backing arrays of each batch llama_batch_init made, by the address of its
# ``embd`` array, or of its ``token`` array when it has no embd (the fields a
# caller does not repoint before freeing); llama_batch_free drops them. The
# value also records the embedding row width the batch was made with.
_BATCH_ARRAYS: dict = {}


def llama_batch_get_one(
    tokens: ctypes.Array,
    n_tokens: int,
) -> LlamaBatch:
    """A batch over the caller's *tokens* (which must outlive it) for sequence
    0, positions continuing from the sequence's memory, only the last token
    output: the same batch the runtime's own llama_batch_get_one returns."""
    batch = LlamaBatch()
    batch.n_tokens = int(n_tokens)
    batch.token = ctypes.cast(tokens, ctypes.c_void_p)
    return batch


def llama_batch_init(n_tokens: int, embd: int, n_seq_max: int) -> LlamaBatch:
    """A batch with room for *n_tokens* entries of up to *n_seq_max* sequence
    ids each, holding token ids, or *embd* floats per entry when *embd* is not
    0, laid out as the runtime's llama_batch_init lays it out (``seq_id`` a
    null-terminated pointer array). ``n_tokens`` starts at 0. Free it with
    :func:`llama_batch_free`."""
    n = max(1, int(n_tokens))
    n_seq = max(1, int(n_seq_max))
    embd = max(0, int(embd))
    batch = LlamaBatch()
    arrays: list = []
    if embd:
        values = (ctypes.c_float * (n * embd))()
        batch.embd = ctypes.cast(values, ctypes.c_void_p)
    else:
        values = (llama_token * n)()
        batch.token = ctypes.cast(values, ctypes.c_void_p)
    pos = (ctypes.c_int32 * n)()
    n_seq_id = (ctypes.c_int32 * n)()
    seq_store = (ctypes.c_int32 * (n * n_seq))()
    base = ctypes.addressof(seq_store)
    stride = n_seq * ctypes.sizeof(ctypes.c_int32)
    seq_ptrs = (ctypes.c_void_p * (n + 1))(*range(base, base + n * stride, stride))
    logits = (ctypes.c_int8 * n)()
    arrays.extend((values, pos, n_seq_id, seq_store, seq_ptrs, logits))
    batch.pos = ctypes.cast(pos, ctypes.c_void_p)
    batch.n_seq_id = ctypes.cast(n_seq_id, ctypes.c_void_p)
    batch.seq_id = ctypes.cast(seq_ptrs, ctypes.c_void_p)
    batch.logits = ctypes.cast(logits, ctypes.c_void_p)
    _BATCH_ARRAYS[ctypes.addressof(values)] = (arrays, embd)
    return batch


def llama_batch_free(batch: LlamaBatch) -> None:
    """Release the arrays of a batch :func:`llama_batch_init` made."""
    _BATCH_ARRAYS.pop(batch.embd or batch.token or 0, None)


# llama_process_type
LLAMA_PROCESS_TYPE_ENCODE = 0
LLAMA_PROCESS_TYPE_DECODE = 1

# llama_rope_type values whose embedding entries take GGML_MROPE_SECTIONS (4)
# positions each: LLAMA_ROPE_TYPE_MROPE and LLAMA_ROPE_TYPE_IMROPE.
_MROPE_TYPES = frozenset({8, 40})


class LlamaEmbd(ctypes.Structure):
    """``struct llama_embd``: *n_rows* rows of *n_embd* floats at *data*."""
    _fields_ = [("data", ctypes.c_void_p),
                ("n_rows", ctypes.c_size_t),
                ("n_embd", ctypes.c_size_t)]


class _BatchExt:
    """The extended batch functions of one loaded runtime, bound once."""

    init: Any
    free: Any
    add_token: Any
    add_seq: Any
    add_embd: Any
    set_embd_token: Any
    set_embd_state: Any
    set_pos: Any
    set_output: Any
    process: Any
    get_memory: Any
    seq_pos_max: Any
    get_model: Any
    rope_type: Any


def _bind_batch_ext(lib) -> Optional[_BatchExt]:
    """The extended batch API llama_decode and llama_encode use, bound from
    *lib*, or None when *lib* does not export all of it (every upstream build
    from b11200 on exports it with these signatures)."""
    names = ("llama_batch_ext_init", "llama_batch_ext_free",
             "llama_batch_ext_add_token", "llama_batch_ext_add_seq",
             "llama_batch_ext_add_embd", "llama_batch_ext_set_embd_token",
             "llama_batch_ext_set_embd_state", "llama_batch_ext_set_pos",
             "llama_batch_ext_set_output_logits", "llama_process",
             "llama_get_memory", "llama_memory_seq_pos_max", "llama_get_model",
             "llama_model_rope_type")
    if not all(hasattr(lib, fn) for fn in names):
        return None
    vp, i32, b = ctypes.c_void_p, ctypes.c_int32, ctypes.c_bool
    ext = _BatchExt()
    ext.init = _bind("llama_batch_ext_init", vp, vp)
    ext.free = _bind("llama_batch_ext_free", None, vp)
    ext.add_token = _bind("llama_batch_ext_add_token", i32, vp, i32, llama_token)
    ext.add_seq = _bind("llama_batch_ext_add_seq", b, vp, i32, i32)
    ext.add_embd = _bind("llama_batch_ext_add_embd", i32, vp, i32, LlamaEmbd)
    ext.set_embd_token = _bind("llama_batch_ext_set_embd_token", b, vp, i32, LlamaEmbd)
    ext.set_embd_state = _bind("llama_batch_ext_set_embd_state", b, vp, i32, LlamaEmbd)
    ext.set_pos = _bind("llama_batch_ext_set_pos", b, vp, i32, vp)
    ext.set_output = _bind("llama_batch_ext_set_output_logits", b, vp, i32, b)
    ext.process = _bind("llama_process", i32, vp, ctypes.c_int, vp)
    ext.get_memory = _bind("llama_get_memory", vp, vp)
    ext.seq_pos_max = _bind("llama_memory_seq_pos_max", i32, vp, i32)
    ext.get_model = _bind("llama_get_model", vp, vp)
    ext.rope_type = _bind("llama_model_rope_type", ctypes.c_int, vp)
    return ext


_BATCH_EXT: list = [None, None]   # [library, _BatchExt or None]


def _batch_ext() -> Optional[_BatchExt]:
    """The extended batch functions of the loaded runtime, or None when it does
    not export all of them."""
    lib = load_lib()
    if _BATCH_EXT[0] is not lib:
        _BATCH_EXT[:] = [lib, _bind_batch_ext(lib)]
    return _BATCH_EXT[1]


def has_batch_ext_api() -> bool:
    """True when the loaded runtime runs batches through the extended batch API
    (llama_batch_ext_* and llama_process) rather than llama_decode."""
    return _batch_ext() is not None


def _fill_batch_ext(ext: _BatchExt, handle: int, ctx, batch: LlamaBatch) -> Optional[str]:
    """Add every entry of *batch* to the extended batch *handle*, as the
    runtime's own llama_decode does with a llama_batch (its llama_batch_compat):
    sequence 0 and positions continuing from memory where *batch* gives none,
    only the last entry output where it gives no output flags, an embedding row
    next to a token id as the entry's state. Returns None, or why an entry was
    refused."""
    n = int(batch.n_tokens)
    i32p = ctypes.POINTER(ctypes.c_int32)
    tokens = ctypes.cast(batch.token, i32p) if batch.token else None
    pos = ctypes.cast(batch.pos, i32p) if batch.pos else None
    n_seq_id = ctypes.cast(batch.n_seq_id, i32p) if batch.n_seq_id else None
    seq_id = ctypes.cast(batch.seq_id, ctypes.POINTER(i32p)) if batch.seq_id else None
    logits = ctypes.cast(batch.logits, ctypes.POINTER(ctypes.c_int8)) if batch.logits else None
    embd_addr = batch.embd or 0
    row_floats = 0
    sections = 1
    if embd_addr:
        record = _BATCH_ARRAYS.get(embd_addr)
        if record is None or not record[1]:
            return "an embedding batch not made by llama_batch_init"
        row_floats = record[1]
        if tokens is None and int(ext.rope_type(ext.get_model(ctx))) in _MROPE_TYPES:
            sections = 4
    row_bytes = row_floats * ctypes.sizeof(ctypes.c_float)
    pos_next: dict = {}
    memory = None
    one_pos = (ctypes.c_int32 * 4)()
    for i in range(n):
        n_seqs = n_seq_id[i] if n_seq_id else 1
        seqs = [seq_id[i][s] for s in range(n_seqs)] if seq_id else [0] * min(n_seqs, 1)
        if not seqs:
            return f"entry {i} names no sequence"
        if tokens is not None:
            idx = ext.add_token(handle, seqs[0], tokens[i])
        else:
            idx = ext.add_embd(handle, seqs[0],
                               LlamaEmbd(embd_addr + i * row_bytes, 1, row_floats))
        if idx < 0:
            return (f"entry {i} was refused ({idx}: -1 full, -2 invalid token or "
                    f"embedding, -3 invalid sequence)")
        for s in seqs[1:]:
            if not ext.add_seq(handle, idx, s):
                return f"entry {i} could not join sequence {s}"
        if tokens is not None and embd_addr:
            row = LlamaEmbd(embd_addr + i * row_bytes, 1, row_floats)
            if not (ext.set_embd_state(handle, idx, row)
                    or ext.set_embd_token(handle, idx, row)):
                return f"entry {i} has an embedding row this context does not take"
        if pos is not None:
            # An embedding entry of an M-RoPE model takes one position per
            # section, stored section-major (pos[j * n + i]); any other entry one.
            for j in range(sections):
                one_pos[j] = pos[j * n + i]
        else:
            if memory is None:
                memory = ext.get_memory(ctx)
            s0 = seqs[0]
            if s0 not in pos_next:
                pos_next[s0] = ext.seq_pos_max(memory, s0) + 1
            one_pos[0] = pos_next[s0]
            pos_next[s0] += 1
        ext.set_pos(handle, idx, ctypes.addressof(one_pos))
        out = (logits[i] != 0) if logits is not None else (i == n - 1)
        if out:
            ext.set_output(handle, idx, True)
    return None


def _process(ctx, batch: LlamaBatch, encode: bool) -> Optional[int]:
    """Run *batch* through llama_process when the runtime has the extended
    batch API; None when it does not."""
    ext = _batch_ext()
    if ext is None:
        return None
    handle = ext.init(ctx)
    if not handle:
        return -1
    try:
        refused = _fill_batch_ext(ext, handle, ctx, batch)
        if refused is not None:
            from localm.debuglog import logger
            logger.warning("llama.cpp batch of %d entries is invalid: %s",
                           int(batch.n_tokens), refused)
            return -1
        kind = LLAMA_PROCESS_TYPE_ENCODE if encode else LLAMA_PROCESS_TYPE_DECODE
        return int(ext.process(ctx, kind, handle))
    finally:
        ext.free(handle)


# ---------------------------------------------------------------------------
#  Inference
# ---------------------------------------------------------------------------

# ``ggml_abort_callback``: called with its user data while a graph computes on
# the CPU backend; returning True stops the computation.
LLAMA_ABORT_CALLBACK = ctypes.CFUNCTYPE(ctypes.c_bool, ctypes.c_void_p)


def llama_set_abort_callback(ctx: ctypes.c_void_p, callback) -> bool:
    """Install *callback* (a :data:`LLAMA_ABORT_CALLBACK`, or None to remove
    it) as *ctx*'s abort callback. A ``llama_decode`` it stops returns 2.
    False when the runtime does not export ``llama_set_abort_callback``."""
    if not hasattr(load_lib(), "llama_set_abort_callback"):
        return False
    if callback is None:
        callback = LLAMA_ABORT_CALLBACK()
    _bind("llama_set_abort_callback", None, LlamaContext, LLAMA_ABORT_CALLBACK,
          ctypes.c_void_p)(ctx, callback, None)
    return True


def llama_decode(ctx: ctypes.c_void_p, batch: LlamaBatch) -> int:
    """
    Run the model on *batch*.  Returns 0 on success, 1 if no KV slot available,
    negative on error. Uses llama_process where the runtime has it, else the
    runtime's llama_decode.
    """
    ret = _process(ctx, batch, encode=False)
    if ret is not None:
        return ret
    if not hasattr(load_lib(), "llama_decode"):
        raise RuntimeError("this llama.cpp runtime exports neither llama_process "
                           "nor llama_decode; update it with  localm setup-llama")
    return _bind("llama_decode", ctypes.c_int32, LlamaContext, LlamaBatch)(ctx, batch)


# ---------------------------------------------------------------------------
#  Encoder-decoder models (probe with has_encoder_api before use)
# ---------------------------------------------------------------------------

LLAMA_TOKEN_NULL = -1


def has_encoder_api() -> bool:
    """True when this llama.dll exports the calls an encoder-decoder model (T5)
    needs: an encoder pass (:func:`has_encode`), llama_model_has_encoder, llama_model_has_decoder and
    llama_model_decoder_start_token. A build without them cannot run one;
    callers check this before binding any of the four."""
    lib = load_lib()
    return all(hasattr(lib, fn) for fn in (
        "llama_model_has_encoder", "llama_model_has_decoder",
        "llama_model_decoder_start_token")) and has_encode()


def llama_model_has_encoder(model: ctypes.c_void_p) -> bool:
    """True for a model with an encoder stack (T5, T5 encoder-only). Only call
    after has_encoder_api()."""
    return bool(_bind("llama_model_has_encoder", ctypes.c_bool, LlamaModel)(model))


def llama_model_has_decoder(model: ctypes.c_void_p) -> bool:
    """True for a model with a decoder stack (every generator, including T5;
    False for an encoder-only model). Only call after has_encoder_api()."""
    return bool(_bind("llama_model_has_decoder", ctypes.c_bool, LlamaModel)(model))


def llama_model_decoder_start_token(model: ctypes.c_void_p) -> int:
    """The token an encoder-decoder model's decoder starts from, or
    LLAMA_TOKEN_NULL when the model declares none. Only call after
    has_encoder_api()."""
    return int(_bind("llama_model_decoder_start_token", llama_token, LlamaModel)(model))


def llama_encode(ctx: ctypes.c_void_p, batch: LlamaBatch) -> int:
    """Run the encoder of an encoder-decoder model, or a diffusion model's whole
    canvas (every position output), on *batch*, the whole input sequence
    starting at position 0. Returns 0 on success, nonzero on error.

    The native side ABORTS THE PROCESS (GGML_ASSERT, not an error return) when
    *batch* holds more tokens than the context's n_ubatch, so the caller must
    check ``llama_n_ubatch(ctx)`` first. Only call after has_encoder_api().
    Uses llama_process where the runtime has it, else the runtime's
    llama_encode."""
    ret = _process(ctx, batch, encode=True)
    if ret is not None:
        return ret
    if not hasattr(load_lib(), "llama_encode"):
        raise RuntimeError("this llama.cpp runtime exports neither llama_process "
                           "nor llama_encode; update it with  localm setup-llama")
    return _bind("llama_encode", ctypes.c_int32, LlamaContext, LlamaBatch)(ctx, batch)


def has_encode() -> bool:
    """True when the loaded runtime can run an encoder pass: llama_process, or
    the older llama_encode."""
    return has_batch_ext_api() or hasattr(load_lib(), "llama_encode")


def llama_n_ubatch(ctx: ctypes.c_void_p) -> Optional[int]:
    """The context's physical micro-batch size after llama.cpp's own clamping,
    or None on a build that does not export the accessor."""
    lib = load_lib()
    if not hasattr(lib, "llama_n_ubatch"):
        return None
    return int(_bind("llama_n_ubatch", ctypes.c_uint32, LlamaContext)(ctx))


def llama_vocab_get_add_bos(vocab: ctypes.c_void_p) -> Optional[bool]:
    """Whether tokenizing with special tokens prepends BOS for this vocabulary,
    or None on a build that does not export the accessor."""
    lib = load_lib()
    if not hasattr(lib, "llama_vocab_get_add_bos"):
        return None
    return bool(_bind("llama_vocab_get_add_bos", ctypes.c_bool, LlamaVocab)(vocab))


def llama_vocab_get_add_eos(vocab: ctypes.c_void_p) -> Optional[bool]:
    """Whether tokenizing with special tokens appends EOS for this vocabulary
    (True for T5), or None on a build that does not export the accessor."""
    lib = load_lib()
    if not hasattr(lib, "llama_vocab_get_add_eos"):
        return None
    return bool(_bind("llama_vocab_get_add_eos", ctypes.c_bool, LlamaVocab)(vocab))


# ---------------------------------------------------------------------------
#  Logits
# ---------------------------------------------------------------------------

def llama_get_logits_ith(ctx: ctypes.c_void_p, i: int) -> ctypes.Array:
    """Return a pointer to the logit row for batch position *i*."""
    fn = _bind("llama_get_logits_ith", ctypes.POINTER(ctypes.c_float), LlamaContext, ctypes.c_int32)
    return fn(ctx, i)


def llama_get_logits(ctx: ctypes.c_void_p) -> ctypes.Array:
    """Return a pointer to the full logit matrix."""
    fn = _bind("llama_get_logits", ctypes.POINTER(ctypes.c_float), LlamaContext)
    return fn(ctx)


# ---------------------------------------------------------------------------
#  Embeddings (probe before use - present on any real llama.cpp, but keep the
#  binding guarded so a stripped build degrades cleanly instead of AttributeError)
# ---------------------------------------------------------------------------

def has_embeddings_api() -> bool:
    """True when this llama.dll exports the embedding accessors. Every mainline
    llama.cpp build does; the probe lets a caller fall back (to lexical-only
    retrieval) rather than crash on an exotic stripped build."""
    lib = load_lib()
    return all(hasattr(lib, fn)
               for fn in ("llama_get_embeddings_seq", "llama_get_embeddings_ith"))


def llama_get_embeddings_seq(ctx: ctypes.c_void_p, seq_id: int) -> ctypes.Array:
    """Pooled embedding for sequence *seq_id* (a pointer to ``n_embd`` floats).

    Valid after ``llama_decode`` on a context created with ``embeddings=True`` and
    a pooling type other than NONE. Returns a NULL pointer when pooling is off or
    the sequence has no output."""
    fn = _bind("llama_get_embeddings_seq", ctypes.POINTER(ctypes.c_float),
               LlamaContext, ctypes.c_int32)
    return fn(ctx, seq_id)


def llama_get_embeddings_ith(ctx: ctypes.c_void_p, i: int) -> ctypes.Array:
    """Per-token embedding for batch position *i* (used when pooling is NONE)."""
    fn = _bind("llama_get_embeddings_ith", ctypes.POINTER(ctypes.c_float),
               LlamaContext, ctypes.c_int32)
    return fn(ctx, i)


# ---------------------------------------------------------------------------
#  Sampler chain
# ---------------------------------------------------------------------------

def llama_sampler_chain_init(params: LlamaSamplerChainParams) -> ctypes.c_void_p:
    return _bind(
        "llama_sampler_chain_init",
        LlamaSampler,
        LlamaSamplerChainParams,
    )(params)


def llama_sampler_chain_add(chain: ctypes.c_void_p, sampler: ctypes.c_void_p) -> None:
    _bind("llama_sampler_chain_add", None, LlamaSampler, LlamaSampler)(chain, sampler)


def llama_sampler_free(sampler: ctypes.c_void_p) -> None:
    _bind("llama_sampler_free", None, LlamaSampler)(sampler)


def llama_sampler_sample(sampler: ctypes.c_void_p, ctx: ctypes.c_void_p, idx: int) -> int:
    return _bind(
        "llama_sampler_sample",
        llama_token,
        LlamaSampler,
        LlamaContext,
        ctypes.c_int32,
    )(sampler, ctx, idx)


def llama_sampler_accept(sampler: ctypes.c_void_p, token: int) -> None:
    _bind("llama_sampler_accept", None, LlamaSampler, llama_token)(sampler, token)


_REJECTION_SAMPLING_SYMBOLS = ("llama_sampler_apply", "llama_sampler_clone",
                               "llama_sampler_chain_remove")


def has_rejection_sampling() -> bool:
    """True when this llama.dll exports every call a grammar sampler kept
    outside its chain needs (``llama.py``'s ``_GrammarSampler``). False on a
    build without them."""
    lib = load_lib()
    return all(hasattr(lib, fn) for fn in _REJECTION_SAMPLING_SYMBOLS)


def llama_sampler_clone(sampler: ctypes.c_void_p) -> ctypes.c_void_p:
    """A new sampler with *sampler*'s parameters and state (a chain clones each
    of its samplers). The caller owns and frees it. Only call after
    has_rejection_sampling()."""
    return _bind("llama_sampler_clone", LlamaSampler, LlamaSampler)(sampler)


def llama_sampler_chain_remove(chain: ctypes.c_void_p, i: int) -> ctypes.c_void_p:
    """Detach and return the *i*-th sampler of *chain* (NULL for an index out of
    range). The chain no longer owns it, so freeing the chain leaves it alive.
    Only call after has_rejection_sampling()."""
    return _bind("llama_sampler_chain_remove", LlamaSampler, LlamaSampler,
                 ctypes.c_int32)(chain, i)


def llama_sampler_apply(sampler: ctypes.c_void_p, cur_p) -> None:
    """Run *sampler* over the candidate array *cur_p* (a
    ``LlamaTokenDataArray`` or a pointer to one) in place: it may reorder,
    truncate and repoint ``cur_p.data``, fill ``p`` and set ``selected``.
    Only call after has_diffusion_api()."""
    _bind("llama_sampler_apply", None, LlamaSampler,
          ctypes.POINTER(LlamaTokenDataArray))(sampler, cur_p)


def has_backend_sampling() -> bool:
    """True when this runtime can run a sampler chain inside llama_decode."""
    lib = load_lib()
    return all(hasattr(lib, fn)
               for fn in ("llama_set_sampler", "llama_get_sampled_token_ith"))


def llama_set_sampler(ctx: ctypes.c_void_p, seq_id: int, sampler) -> bool:
    """Attach the sampler chain *sampler* to *seq_id* of *ctx*, or detach with None.

    While attached, llama_decode samples every output row of that sequence on
    the backend, and llama_sampler_sample returns that token without reading
    the logits. Returns False when the runtime lacks the call or refuses to
    offload the chain; the context then keeps sampling on the CPU. The chain
    must stay alive until it is detached or the context is freed.
    """
    if not has_backend_sampling():
        return False
    return bool(_bind("llama_set_sampler", ctypes.c_bool,
                      LlamaContext, ctypes.c_int32, LlamaSampler)(ctx, seq_id, sampler))


def llama_get_sampled_token_ith(ctx: ctypes.c_void_p, i: int) -> int:
    """The token the backend sampler chose for output row *i*, or -1 (LLAMA_TOKEN_NULL)."""
    return _bind("llama_get_sampled_token_ith", llama_token,
                 LlamaContext, ctypes.c_int32)(ctx, i)


# --- individual sampler constructors ---

def llama_sampler_init_greedy() -> ctypes.c_void_p:
    return _bind("llama_sampler_init_greedy", LlamaSampler)()


def llama_sampler_init_dist(seed: int) -> ctypes.c_void_p:
    return _bind("llama_sampler_init_dist", LlamaSampler, ctypes.c_uint32)(seed)


def llama_sampler_init_top_k(k: int) -> ctypes.c_void_p:
    return _bind("llama_sampler_init_top_k", LlamaSampler, ctypes.c_int32)(k)


def llama_sampler_init_top_p(p: float, min_keep: int) -> ctypes.c_void_p:
    return _bind("llama_sampler_init_top_p", LlamaSampler, ctypes.c_float, ctypes.c_size_t)(p, min_keep)


def llama_sampler_init_min_p(p: float, min_keep: int) -> ctypes.c_void_p:
    return _bind("llama_sampler_init_min_p", LlamaSampler, ctypes.c_float, ctypes.c_size_t)(p, min_keep)


def llama_sampler_init_temp(temp: float) -> ctypes.c_void_p:
    return _bind("llama_sampler_init_temp", LlamaSampler, ctypes.c_float)(temp)


_warned_penalties_arity = False


def has_penalties_sampler() -> bool:
    """True when this llama.dll exports llama_sampler_init_penalties AND localm
    can determine which of its two signatures the build uses.

    The symbol alone is not enough: a newer upstream prepended an ``int32_t
    n_vocab`` without renaming it or adding any other symbol, and calling either
    arity against the other corrupts the arguments (see
    ``_abi.penalties_arity``). A build whose arity cannot be PROVEN reports
    False here, so the caller drops the repetition-penalty stage rather than
    make an unsafe call - and says so, rather than quietly sampling without it."""
    if not hasattr(load_lib(), "llama_sampler_init_penalties"):
        return False
    from ._abi import penalties_arity
    if penalties_arity() == 0:
        # WARN ONCE. This function runs once per
        # SPEECH REQUEST, so an unconditional warning would emit a line per
        # request for the life of the server. The condition is a property of the
        # loaded library and cannot change while the process holds it.
        global _warned_penalties_arity
        if not _warned_penalties_arity:
            _warned_penalties_arity = True
            from localm.debuglog import logger
            logger.warning(
                "the provisioned llama runtime's llama_sampler_init_penalties "
                "signature cannot be determined (it is a post-reorder build with "
                "ggml < 0.18.1, where upstream changed the argument list without "
                "changing any symbol). Skipping the repetition-penalty sampler "
                "rather than risk a mis-marshalled call; run 'localm setup-llama "
                "--force' to move to a build localm can bind exactly.")
        return False
    return True


def llama_sampler_init_penalties(
    penalty_last_n: int,
    penalty_repeat: float,
    penalty_freq: float = 0.0,
    penalty_present: float = 0.0,
    n_vocab: int = 0,
) -> ctypes.c_void_p:
    """Repetition penalty sampler, dispatched on the build's argument list.

    Two live signatures (see ``_abi.penalties_arity`` for how they are told
    apart):

      older builds:
          (penalty_last_n, repeat, freq, present)
      newer builds:
          (n_vocab, penalty_last_n, repeat, freq, present)

    *n_vocab* is ignored by the 4-argument form. Callers on the 5-argument form
    must pass the real vocabulary size; upstream uses it to size the sampler's
    per-token frequency counters, so a 0 there would under-allocate."""
    from ._abi import penalties_arity
    arity = penalties_arity()
    if arity == 5:
        return _bind(
            "llama_sampler_init_penalties", LlamaSampler,
            ctypes.c_int32, ctypes.c_int32,
            ctypes.c_float, ctypes.c_float, ctypes.c_float,
        )(n_vocab, penalty_last_n, penalty_repeat, penalty_freq, penalty_present)
    if arity != 4:
        raise RuntimeError(
            "refusing to call llama_sampler_init_penalties: this build's "
            "argument list could not be determined, and calling the wrong one "
            "mis-marshals every argument (guard with has_penalties_sampler())")
    return _bind(
        "llama_sampler_init_penalties", LlamaSampler,
        ctypes.c_int32, ctypes.c_float, ctypes.c_float, ctypes.c_float,
    )(penalty_last_n, penalty_repeat, penalty_freq, penalty_present)


_SAMPLER_SYMBOLS = {
    "dry": ("llama_sampler_init_dry",),
    "top_n_sigma": ("llama_sampler_init_top_n_sigma",),
    "typical": ("llama_sampler_init_typical",),
    "xtc": ("llama_sampler_init_xtc",),
    "dynatemp": ("llama_sampler_init_temp_ext",),
    "adaptive": ("llama_sampler_init_adaptive_p",),
    "mirostat": ("llama_sampler_init_mirostat", "llama_sampler_init_mirostat_v2"),
}


def supported_samplers() -> tuple[str, ...]:
    """The optional sampler families (``samplers.FAMILIES``) this runtime can
    run: it exports their functions and, for DRY, its argument list is known
    (``_abi.dry_arity``)."""
    lib = load_lib()
    found = [family for family, symbols in _SAMPLER_SYMBOLS.items()
             if all(hasattr(lib, fn) for fn in symbols)]
    if "dry" in found:
        from ._abi import dry_arity
        if dry_arity() == 0:
            found.remove("dry")
    return tuple(found)


def llama_sampler_init_dry(vocab: ctypes.c_void_p, multiplier: float, base: float,
                           allowed_length: int, last_n: int, breakers: list[str],
                           window: int) -> ctypes.c_void_p:
    """DRY sampler over the last *last_n* accepted tokens. *window* is the
    context length an older runtime wants as an extra argument. Raises
    RuntimeError, calling nothing, when this runtime's argument list is not
    known (``_abi.dry_arity``)."""
    from ._abi import dry_arity
    texts = (ctypes.c_char_p * len(breakers))(*[b.encode("utf-8") for b in breakers])
    tail = (multiplier, base, allowed_length, last_n, texts, len(breakers))
    types = (ctypes.c_float, ctypes.c_float, ctypes.c_int32, ctypes.c_int32,
             ctypes.POINTER(ctypes.c_char_p), ctypes.c_size_t)
    arity = dry_arity()
    if arity == 7:
        return _bind("llama_sampler_init_dry", LlamaSampler, LlamaVocab, *types)(vocab, *tail)
    if arity == 8:
        return _bind("llama_sampler_init_dry", LlamaSampler, LlamaVocab,
                     ctypes.c_int32, *types)(vocab, window, *tail)
    raise RuntimeError("refusing to call llama_sampler_init_dry: this runtime's "
                       "argument list is not known")


def llama_sampler_init_top_n_sigma(n: float) -> ctypes.c_void_p:
    return _bind("llama_sampler_init_top_n_sigma", LlamaSampler, ctypes.c_float)(n)


def llama_sampler_init_typical(p: float, min_keep: int) -> ctypes.c_void_p:
    return _bind("llama_sampler_init_typical", LlamaSampler,
                 ctypes.c_float, ctypes.c_size_t)(p, min_keep)


def llama_sampler_init_xtc(p: float, threshold: float, min_keep: int,
                           seed: int) -> ctypes.c_void_p:
    return _bind("llama_sampler_init_xtc", LlamaSampler, ctypes.c_float, ctypes.c_float,
                 ctypes.c_size_t, ctypes.c_uint32)(p, threshold, min_keep, seed)


def llama_sampler_init_temp_ext(temp: float, delta: float,
                                exponent: float) -> ctypes.c_void_p:
    """Dynamic temperature between *temp* - *delta* and *temp* + *delta*."""
    return _bind("llama_sampler_init_temp_ext", LlamaSampler, ctypes.c_float,
                 ctypes.c_float, ctypes.c_float)(temp, delta, exponent)


def llama_sampler_init_adaptive_p(target: float, decay: float,
                                  seed: int) -> ctypes.c_void_p:
    """Adaptive-p; picks the token, so it goes last. A clone of it restarts its
    random numbers from *seed*."""
    return _bind("llama_sampler_init_adaptive_p", LlamaSampler, ctypes.c_float,
                 ctypes.c_float, ctypes.c_uint32)(target, decay, seed)


def llama_sampler_init_mirostat(n_vocab: int, seed: int, tau: float, eta: float,
                                m: int = 100) -> ctypes.c_void_p:
    """Mirostat 1; picks the token, so it goes last."""
    return _bind("llama_sampler_init_mirostat", LlamaSampler, ctypes.c_int32,
                 ctypes.c_uint32, ctypes.c_float, ctypes.c_float,
                 ctypes.c_int32)(n_vocab, seed, tau, eta, m)


def llama_sampler_init_mirostat_v2(seed: int, tau: float, eta: float) -> ctypes.c_void_p:
    """Mirostat 2; picks the token, so it goes last."""
    return _bind("llama_sampler_init_mirostat_v2", LlamaSampler, ctypes.c_uint32,
                 ctypes.c_float, ctypes.c_float)(seed, tau, eta)


def llama_sampler_init_grammar(
    vocab: ctypes.c_void_p,
    grammar_str: bytes,
    grammar_root: bytes,
) -> ctypes.c_void_p:
    """
    Create a grammar sampler that constrains token selection to outputs
    matching the given GBNF grammar.

    The sampler masks logits for tokens that would violate the grammar at the
    current parse position, so only structurally valid continuations survive
    into the temperature / dist stage.

    Parameters
    ----------
    vocab:
        Vocabulary pointer from ``llama_model_get_vocab()``.
    grammar_str:
        GBNF grammar source, UTF-8 encoded.
    grammar_root:
        Name of the root rule, e.g. ``b"root"``.
    """
    return _bind(
        "llama_sampler_init_grammar",
        LlamaSampler,
        LlamaVocab,
        ctypes.c_char_p,
        ctypes.c_char_p,
    )(vocab, grammar_str, grammar_root)


def has_lazy_grammar() -> bool:
    """True when this llama.dll exports llama_sampler_init_grammar_lazy_patterns."""
    return hasattr(load_lib(), "llama_sampler_init_grammar_lazy_patterns")


def llama_sampler_init_grammar_lazy_patterns(
    vocab: ctypes.c_void_p,
    grammar_str: bytes,
    grammar_root: bytes,
    trigger_patterns: list,
) -> ctypes.c_void_p:
    """
    Create a LAZY grammar sampler: generation is unconstrained until the
    accumulated output matches one of *trigger_patterns* (regex, full-match
    against the generated text; the grammar is fed from capture group 1),
    then the GBNF grammar enforces from that point on.

    This is the "text-or-tool" mechanism: thinking and prose flow freely, a
    started structured block must be valid.

    Parameters
    ----------
    vocab:
        Vocabulary pointer from ``llama_model_get_vocab()``.
    grammar_str:
        GBNF grammar source, UTF-8 encoded.
    grammar_root:
        Name of the root rule, e.g. ``b"root"``.
    trigger_patterns:
        Regex patterns as ``bytes``, e.g. ``[rb"[\\s\\S]*?(<tool_call>[\\s\\S]*)"]``.
    """
    pats = (ctypes.c_char_p * len(trigger_patterns))(*trigger_patterns)
    return _bind(
        "llama_sampler_init_grammar_lazy_patterns",
        LlamaSampler,
        LlamaVocab,
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.POINTER(ctypes.c_char_p),
        ctypes.c_size_t,
        ctypes.POINTER(llama_token),
        ctypes.c_size_t,
    )(vocab, grammar_str, grammar_root, pats, len(trigger_patterns), None, 0)


# ---------------------------------------------------------------------------
#  KV cache / memory management (newer builds only - probe before use)
# ---------------------------------------------------------------------------

LlamaMemory = ctypes.c_void_p   # llama_memory_t


def has_memory_api() -> bool:
    """
    True when this llama.cpp build exports the llama_memory_* family
    (introduced mid-2025). Older DLLs lack it - callers must fall back to
    recreating the context to clear the KV cache.
    """
    lib = load_lib()
    return all(
        hasattr(lib, fn)
        for fn in ("llama_get_memory", "llama_memory_clear", "llama_memory_seq_rm")
    )


def llama_get_memory(ctx: ctypes.c_void_p) -> ctypes.c_void_p:
    """Return the memory (KV cache) handle for a context."""
    return _bind("llama_get_memory", LlamaMemory, LlamaContext)(ctx)


def llama_memory_clear(mem: ctypes.c_void_p, data: bool = True) -> None:
    """Clear the KV cache. data=True also zeroes the buffers."""
    _bind("llama_memory_clear", None, LlamaMemory, ctypes.c_bool)(mem, data)


def llama_memory_seq_rm(
    mem: ctypes.c_void_p, seq_id: int, p0: int, p1: int
) -> bool:
    """
    Remove cached tokens of sequence *seq_id* in position range [p0, p1).
    p0 < 0 means from the start; p1 < 0 means to the end.
    Returns False when a partial removal is not possible.
    """
    fn = _bind(
        "llama_memory_seq_rm",
        ctypes.c_bool,
        LlamaMemory,
        ctypes.c_int32,   # llama_seq_id
        ctypes.c_int32,   # llama_pos p0
        ctypes.c_int32,   # llama_pos p1
    )
    return bool(fn(mem, seq_id, p0, p1))


# Models whose sliding window is the block of llama_model_n_swa positions the current
# one lies in, not the positions before it (LLAMA_SWA_TYPE_CHUNKED in llama.cpp).
BLOCK_WINDOW_ARCHITECTURES = frozenset({"llama4"})


def has_window_api() -> bool:
    """True when this llama.cpp build exports ``llama_model_n_swa`` and
    ``llama_memory_seq_pos_min``."""
    lib = load_lib()
    return all(hasattr(lib, fn)
               for fn in ("llama_model_n_swa", "llama_memory_seq_pos_min"))


def llama_memory_seq_pos_min(mem: ctypes.c_void_p, seq_id: int) -> int:
    """The smallest position from which on the cache holds every position of
    *seq_id*, -1 for an empty sequence. With a sliding window this is the
    window's cache."""
    return int(_bind("llama_memory_seq_pos_min", ctypes.c_int32,
                     LlamaMemory, ctypes.c_int32)(mem, seq_id))


# llama_state_seq_flags: only the parts of a sequence's state that cannot be
# partially removed (a recurrent state, an SWA cache).
LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY = 1


def has_state_seq_ext_api() -> bool:
    """True when this llama.cpp build exports the llama_state_seq_*_ext
    family, which saves and restores one sequence's state with flags."""
    lib = load_lib()
    return all(
        hasattr(lib, fn)
        for fn in ("llama_state_seq_get_size_ext", "llama_state_seq_get_data_ext",
                   "llama_state_seq_set_data_ext")
    )


def llama_state_seq_get_size_ext(ctx: ctypes.c_void_p, seq_id: int, flags: int) -> int:
    """Bytes ``llama_state_seq_get_data_ext`` needs for *seq_id* with *flags*."""
    fn = _bind("llama_state_seq_get_size_ext", ctypes.c_size_t,
               LlamaContext, ctypes.c_int32, ctypes.c_uint32)
    return int(fn(ctx, seq_id, flags))


def llama_state_seq_get_data_ext(ctx: ctypes.c_void_p, dst, size: int,
                                 seq_id: int, flags: int) -> int:
    """Copy the state of *seq_id* with *flags* into *dst* (*size* bytes).
    Returns the bytes written, 0 on failure."""
    fn = _bind("llama_state_seq_get_data_ext", ctypes.c_size_t, LlamaContext,
               ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int32, ctypes.c_uint32)
    return int(fn(ctx, dst, size, seq_id, flags))


def llama_state_seq_set_data_ext(ctx: ctypes.c_void_p, src, size: int,
                                 seq_id: int, flags: int) -> int:
    """Load a state saved by ``llama_state_seq_get_data_ext`` into *seq_id*.
    Returns the bytes read, 0 on failure."""
    fn = _bind("llama_state_seq_set_data_ext", ctypes.c_size_t, LlamaContext,
               ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int32, ctypes.c_uint32)
    return int(fn(ctx, src, size, seq_id, flags))


def llama_kv_cache_seq_rm(
    ctx: ctypes.c_void_p, seq_id: int, p0: int, p1: int
) -> bool:
    """Remove cached tokens of sequence *seq_id* in position range [p0, p1) for
    the given context (works across llama_memory_seq_rm and legacy llama_kv_cache_seq_rm)."""
    lib = load_lib()
    if hasattr(lib, "llama_memory_seq_rm") and hasattr(lib, "llama_get_memory"):
        mem = llama_get_memory(ctx)
        if mem:
            return llama_memory_seq_rm(mem, seq_id, p0, p1)
    if hasattr(lib, "llama_kv_cache_seq_rm"):
        fn = _bind(
            "llama_kv_cache_seq_rm",
            ctypes.c_bool,
            LlamaContext,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
        )
        return bool(fn(ctx, seq_id, p0, p1))
    return False


# Architectures whose llama.cpp model class actually BUILDS an MTP draft graph:
# it declares a nested `struct graph_mtp` and `build_arch_graph` returns it when
# `params.gtype == LLM_GRAPH_TYPE_DECODER_MTP`. Carrying the `nextn_predict_layers`
# metadata key does NOT imply this - an architecture can ship the key and the NextN
# tensors while `build_arch_graph` ignores gtype, and an MTP context on it is then a
# second full decoder rather than a draft head.
#
# Derived mechanically from upstream at MTP_ARCH_SOURCE_TAG, which must track
# localm.setup_llama._PINNED_TAG. scripts/check_mtp_arch_allowlist.py is the gate
# that fails when the two drift apart, and can re-derive this set from upstream.
MTP_ARCH_SOURCE_TAG = "b13800"

MTP_GRAPH_ARCHITECTURES = frozenset({
    "bailingmoe3",
    "cohere2moe",
    "deepseek2",
    "deepseek32",
    "deepseek4",
    "glm-dsa",
    "glm4moe",
    "glm5-next",
    "hy_v3",
    "mellum",
    "mimo2",
    "nemotron_h_moe",
    "qwen35",
    "qwen35moe",
    "qwen3next",
    "qwen4exp",
    "step35",
    "xing4_0",
})

# Architectures whose MTP graph came with a later llama.cpp build than the oldest one localm
# installs, and the first build that has it. An older build runs a second full decoder.
MTP_GRAPH_SINCE = {"exaone-moe": 13799}

# Architectures whose MTP graph takes a model with several draft layers. The graph of every
# other one ends the process unless there is exactly one.
MTP_SEVERAL_LAYERS = frozenset({"hy_v3", "mimo2", "step35"})


def has_mtp_graph(arch: str, layers: int) -> bool:
    """Whether the llama.cpp build in use computes an MTP draft graph for a model of *arch*
    with *layers* draft layers. A build of unknown number has none of :data:`MTP_GRAPH_SINCE`."""
    if layers < 1 or (layers > 1 and arch not in MTP_SEVERAL_LAYERS):
        return False
    if arch in MTP_GRAPH_ARCHITECTURES:
        return True
    return arch in MTP_GRAPH_SINCE and _upstream_build() >= MTP_GRAPH_SINCE[arch]


# Metadata keys read as "this GGUF declares MTP heads". Only the first is a real
# llama.cpp key (LLM_KV_NEXTN_PREDICT_LAYERS, "%s.nextn_predict_layers"); the rest
# are tolerated spellings seen on third-party conversions.
_MTP_META_KEYS = (
    "{arch}.nextn_predict_layers",
    "{arch}.mtp_head_count",
    "nextn_predict_layers",
    "general.mtp_head_count",
)


# The MTP draft head predicts from the target model's hidden state for the
# previous position. llama.cpp exposes that state through these, which are
# declared in an internal header WITHOUT extern "C" and are therefore exported
# with C++ linkage - see _symbols, which resolves them from the export table.
_MTP_HIDDEN_STATE_FNS = (
    "llama_set_embeddings_nextn",
    "llama_get_embeddings_nextn",
)


_STAGING: dict = {}


def _resolve_staging(name, restype, *argtypes):
    """Bind a C++-linkage llama.cpp function, or None when it is not exported.

    The binding is made once per loaded library and signature and reused.
    """
    lib = load_lib()
    key = (name, restype, argtypes)
    cached = _STAGING.get(key)
    if cached is not None and cached[0] is lib:
        return cached[1]
    from ._symbols import resolve
    fn = resolve(lib, name)
    if fn is not None:
        fn.restype = restype
        fn.argtypes = list(argtypes)
    _STAGING[key] = (lib, fn)
    return fn


def mtp_hidden_state_available() -> bool:
    """True when this runtime lets a caller feed the MTP draft head.

    Without it the head reads only the token embedding and its drafts rarely
    survive verification, which is worse than not drafting at all.
    """
    from ._symbols import resolve
    lib = load_lib()
    return all(resolve(lib, n) is not None for n in _MTP_HIDDEN_STATE_FNS)


def llama_set_embeddings_nextn(ctx: ctypes.c_void_p, enable: bool, masked: bool) -> bool:
    """Ask *ctx* to expose (or consume) the next-n hidden state. False if unsupported."""
    fn = _resolve_staging("llama_set_embeddings_nextn", None,
                          ctypes.c_void_p, ctypes.c_bool, ctypes.c_bool)
    if fn is None:
        return False
    fn(ctx, enable, masked)
    return True


def llama_get_embeddings_nextn(ctx: ctypes.c_void_p):
    """The hidden state for the last decoded row, or None.

    NULL is the documented answer before llama_set_embeddings_nextn enables it,
    so a None here is "not available", never an error.
    """
    fn = _resolve_staging("llama_get_embeddings_nextn",
                          ctypes.POINTER(ctypes.c_float), ctypes.c_void_p)
    if fn is None:
        return None
    ptr = fn(ctx)
    return ptr if ptr else None


def llama_get_embeddings_nextn_ith(ctx: ctypes.c_void_p, i: int):
    """The hidden state for row *i* of the last batch, or None."""
    fn = _resolve_staging("llama_get_embeddings_nextn_ith",
                          ctypes.POINTER(ctypes.c_float), ctypes.c_void_p, ctypes.c_int32)
    if fn is None:
        return None
    ptr = fn(ctx, i)
    return ptr if ptr else None


def llama_get_embeddings_nextn_rows(ctx: ctypes.c_void_p, first: int, count: int) -> list:
    """Addresses of the hidden-state rows first..first+count-1 of the last batch.

    Each entry is an int address, or None where the runtime has no such row
    (or no hidden-state API at all).
    """
    fn = _resolve_staging("llama_get_embeddings_nextn_ith",
                          ctypes.POINTER(ctypes.c_float), ctypes.c_void_p, ctypes.c_int32)
    if fn is None:
        return [None] * count
    rows = []
    for i in range(first, first + count):
        ptr = fn(ctx, i)
        rows.append(ctypes.cast(ptr, ctypes.c_void_p).value if ptr else None)
    return rows


def llama_set_nextn_layer_offset(ctx: ctypes.c_void_p, offset: int) -> bool:
    """Select which trained MTP head runs, for models carrying more than one."""
    fn = _resolve_staging("llama_set_nextn_layer_offset", None,
                          ctypes.c_void_p, ctypes.c_int32)
    if fn is None:
        return False
    fn(ctx, offset)
    return True


def llama_model_mtp_support(model: ctypes.c_void_p) -> tuple[bool, str]:
    """Whether an MTP draft context on this model would run a real draft head.

    Returns ``(supported, reason)``. The reason is a short stable token so a
    caller can log WHY MTP did or did not engage; "MTP is off" and "MTP engaged
    on a model that has no MTP graph" are otherwise indistinguishable.

    Two conditions must BOTH hold, because they answer different questions:
    the GGUF declares MTP heads (metadata), and this runtime has an MTP graph
    for the architecture and this number of heads (:func:`has_mtp_graph`).
    """
    lib = load_lib()
    if hasattr(lib, "llama_model_has_mtp"):
        native = bool(_bind("llama_model_has_mtp", ctypes.c_bool, LlamaModel)(model))
        return native, "native" if native else "native-refused"
    if not has_model_meta_api():
        return False, "no-metadata-api"

    arch = llama_model_meta_val_str(model, "general.architecture") or ""
    layers = 0
    for template in _MTP_META_KEYS:
        key = template.format(arch=arch) if "{arch}" in template else template
        if "{arch}" in template and not arch:
            continue
        val = llama_model_meta_val_str(model, key)
        if val is None:
            continue
        try:
            layers = max(0, int(val))
        except (ValueError, TypeError):
            continue
        if layers:
            break

    if not layers:
        return False, "no-mtp-metadata"
    if not arch:
        return False, "unknown-architecture"
    if not has_mtp_graph(arch, layers):
        return False, f"no-mtp-graph:{arch}" + (f"/{layers}" if layers > 1 else "")
    return True, f"ok:{arch}"


def llama_model_has_mtp(model: ctypes.c_void_p) -> bool:
    """True when an MTP draft context on this model would run a real draft head."""
    return llama_model_mtp_support(model)[0]


# ---------------------------------------------------------------------------
#  System info (useful for diagnostics)
# ---------------------------------------------------------------------------

def llama_print_system_info() -> str:
    fn = _bind("llama_print_system_info", ctypes.c_char_p)
    return fn().decode(errors="replace")


# ---------------------------------------------------------------------------
#  Device capacity (multi-GPU tensor-split)
# ---------------------------------------------------------------------------

def has_max_devices() -> bool:
    """True when this llama.dll exports llama_max_devices(). Every build with
    tensor_split support has exported this for years, but it is probed (not
    assumed) the same way has_memory_api()/has_penalties_sampler() are, so an
    exotic stripped build degrades to a documented fallback instead of an
    AttributeError. See discover.apply_gpu_split for how the fallback is used."""
    return hasattr(load_lib(), "llama_max_devices")


def llama_max_devices() -> int:
    """Capacity of the tensor_split array this build's native loader will read
    from (a const float* with no length parameter of its own - the caller must
    match this exactly: too short is a real out-of-bounds read). Only call
    after has_max_devices() is True."""
    fn = _bind("llama_max_devices", ctypes.c_size_t)
    return int(fn())
