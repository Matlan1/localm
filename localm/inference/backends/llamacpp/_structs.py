# SPDX-License-Identifier: AGPL-3.0-or-later
"""
ctypes Structure definitions for the llama.cpp C API.

upstream appends fields to the params structs several times a quarter with no ABI
or soname bump, so localm OVER-allocates both by-value params structs (a named
trailing field for what we know plus a reserved pad) and round-trips
``*_default_params()`` - we only overwrite the fields we name, so any field we do
not know keeps its native default and a newer build never reads past our buffer
in ``llama_model_load_from_file`` / ``llama_init_from_model``. A trailing append
is therefore harmless.

A mid-struct REORDER is NOT harmless, and upstream did one:

TWO TAG NAMESPACES, AND THEY COLLIDE
------------------------------------
``b1288`` / ``b1307`` are **lemonade-sdk/llamacpp-rocm** tags: the bundled AMD
build. ``b9xxx`` / ``b10xxx`` are **ggml-org/llama.cpp** tags: upstream itself.
They are different numbering schemes and they OVERLAP on a real string -
``b1288`` also exists upstream as an unrelated release. So resolving a lemonade
tag against upstream does not give you a 404, it gives you a plausible WRONG
ARTIFACT with no signal that anything is off. Every tag below therefore names
its repository.

THREE llama_model_params LAYOUTS EXIST
--------------------------------------
``llama_model_params`` was reordered in place between llama.cpp `7c158fbb4aec`
(lemonade b1288, ggml 0.13.1) and `07132750825a` (lemonade b1307, ggml 0.18.1).
The change landed in upstream release **b10105**. Upstream b10103 is the last
release with the old layout; b10104 was never tagged. ``sizeof`` is 72 on BOTH
sides, so nothing about the size trips - the fields simply moved:

    offset   V1 (lemonade b1288,       V2 (lemonade b1307,
             upstream <= b10103)        upstream >= b10105)
    [16]     n_gpu_layers                      n_gpu_layers
    [20]     split_mode                        split_mode
    [24]     main_gpu                          load_mode      <-- INSERTED
    [28]     (pad)                             main_gpu       <-- MOVED
    [64]     vocab_only                        vocab_only
    [65]     use_mmap                          check_tensors  <-- use_mmap,
    [66]     use_direct_io                     use_extra_bufts    use_direct_io
    [67]     use_mlock                         no_host            and use_mlock
    [68]     check_tensors                     no_alloc           DELETED; mmap /
    [69]     use_extra_bufts                   load_mtp           mlock / direct-io
    [70]     no_host                           (pad)              are now the
    [71]     no_alloc                          (pad)              load_mode enum

Writing a V1 ``main_gpu`` into a V2 build lands in ``load_mode`` and silently
drops the user's GPU selection while changing how the weights are mapped; writing
``check_tensors`` at the V1 offset lands in V2's ``no_alloc``, which loads
metadata and no weights at all. None of it raises.

Upstream release **b10653** then INSERTED a 4-byte ``lazy_mode`` enum directly
after ``load_mode`` (spelled ``tensor_read_lazy`` on b10653..b10678, renamed
``lazy_mode`` from b10679 on; same offset, size and default either way). Every
field from ``main_gpu`` onward sits 4 bytes later and the native size grows
from 72 to 80. The LLAMA_API function list did not change with it, so no
symbol marks V3; ``_abi`` tells V2 from V3 by the default-params bytes alone:

    offset   V2 (upstream b10105..b10649)   V3 (upstream >= b10653)
    [24]     load_mode                      load_mode
    [28]     main_gpu                       lazy_mode      <-- INSERTED
    [32]     tensor_split                   main_gpu       <-- MOVED
    [40]     progress_callback              tensor_split
    [48]     progress_callback_user_data    progress_callback
    [56]     kv_overrides                   progress_callback_user_data
    [64]     vocab_only ... load_mtp        kv_overrides
    [72]     (end of struct)                vocab_only ... load_mtp

Writing a V2 ``main_gpu`` into a V3 build lands in ``lazy_mode``, so the GPU
selection is dropped and the tensor read strategy changes; a V2 ``vocab_only``
lands in the low byte of V3's ``kv_overrides`` pointer. None of it raises.

localm ships all THREE layouts and picks one per loaded library at load time
(``_abi.detect_model_params_layout``). There is NO bare ``LlamaModelParams``
name: a caller must go through ``_abi.model_params_class()`` /
``_api.llama_model_default_params()``, so the wrong one cannot be constructed by
habit.

Every field is named identically in every class that has it, at that class's
own correct offset, so ``mp.main_gpu = i`` / ``mp.tensor_split = p`` /
``mp.load_mtp = True`` are right once the class is right. The ONE field with no
V2/V3 counterpart is ``use_mmap``; use :func:`set_use_mmap`. ``lazy_mode``
exists on V3 only and keeps the build's own default (AUTO) unless set.

Verified NATIVE sizes:
    llama_model_params   = 72 bytes (V1 and V2 alike); 80 bytes (V3)
    llama_context_params = 152 bytes on lemonade b1288; 160 bytes on
                           upstream b9682+ / lemonade b1307
                           (adds a trailing ``ctx_other`` pointer); 168 bytes
                           on upstream b11480+ (``moe_cache_size`` inserted
                           mid-struct); up to 200 bytes on b13758+, see the
                           context_params layouts below.
    llama_batch          = 56 bytes (6 pointers + 1 int32 + padding)

The ``sizeof`` asserts below guard against editing these definitions wrong; they
do NOT validate against the loaded DLL (a struct is the same size whatever the
DLL contains).  The runtime cross-check against the ACTUAL native layout lives in
``_abi.py`` (``verify_abi``), called from ``_loader.load_lib`` on first load.
"""

from __future__ import annotations

import ctypes

# Primitive aliases

llama_token   = ctypes.c_int32   # token id
llama_pos     = ctypes.c_int32   # position in sequence
llama_seq_id  = ctypes.c_int32   # sequence id


# enum llama_load_mode  (V2 builds only)
#
# Replaces V1's separate use_mmap / use_mlock / use_direct_io booleans with a
# single enum. AUTO is negative: llama_model_default_params() returns -1 on a
# build whose default is AUTO and 1 (MMAP) on an older one. The surrounding
# llama_model_params layout is the same either way, so only the value differs.
LLAMA_LOAD_MODE_AUTO       = -1  # let the build decide from device capabilities
LLAMA_LOAD_MODE_NONE       = 0   # no special loading mode (i.e. no mmap)
LLAMA_LOAD_MODE_MMAP       = 1   # memory map the model
LLAMA_LOAD_MODE_MLOCK      = 2   # keep in RAM, no swap/compress
LLAMA_LOAD_MODE_MMAP_MLOCK = 3   # both
LLAMA_LOAD_MODE_DIRECT_IO  = 4   # direct I/O where available

# This tuple MIRRORS llama.h's enumerators. It is not a policy knob and not a
# tolerance: _abi.evaluate reads it as a misaligned-read tripwire, so widening
# it disables that check.
_VALID_LOAD_MODES = (
    LLAMA_LOAD_MODE_AUTO,
    LLAMA_LOAD_MODE_NONE,
    LLAMA_LOAD_MODE_MMAP,
    LLAMA_LOAD_MODE_MLOCK,
    LLAMA_LOAD_MODE_MMAP_MLOCK,
    LLAMA_LOAD_MODE_DIRECT_IO,
)

# enum llama_lazy_mode  (V3 builds only, upstream b10679+; b10653..b10678 spell
# the same enumerators LLAMA_TENSOR_READ_LAZY_*)
#
# On-demand reading of the rows of tensors the architecture marks as lazy
# (requires mmap). llama_model_default_params() returns AUTO.
LLAMA_LAZY_MODE_OFF  = 0   # always read the whole tensor up front
LLAMA_LAZY_MODE_AUTO = 1   # lazy only for marked tensors larger than 4 GiB
LLAMA_LAZY_MODE_ON   = 2   # read the rows of marked tensors on demand


# llama_model_params V1  (72 bytes)
#
# Native defaults from llama_model_default_params():
#   - [0-7]   ptr  devices                = NULL
#   - [8-15]  ptr  tensor_buft_overrides  = NULL
#   - [16]    i32  n_gpu_layers           = -1 (default: all layers)
#   - [20]    i32  split_mode             = 1 (LLAMA_SPLIT_MODE_LAYER)
#   - [24]    i32  main_gpu               = 0
#   - [28]    pad
#   - [32-39] ptr  tensor_split           = NULL
#   - [40-47] ptr  progress_callback      = NULL
#   - [48-55] ptr  progress_callback_user_data = NULL
#   - [56-63] ptr  kv_overrides           = NULL
#   - [64]    bool vocab_only             = False
#   - [65]    bool use_mmap               = True
#   - [66]    bool use_direct_io          = False
#   - [67]    bool use_mlock              = False
#   - [68]    bool check_tensors          = False
#   - [69]    bool use_extra_bufts        = True
#   - [70]    bool no_host                = False
#   - [71]    bool no_alloc               = False

# llama_model_tensor_buft_override
#
#     struct llama_model_tensor_buft_override {
#         const char * pattern;
#         ggml_backend_buffer_type_t buft;
#     };
#
# An ARRAY of these, terminated by an entry whose pattern is NULL, is what
# llama_model_params.tensor_buft_overrides points at. Each entry sends any
# tensor whose name matches the pattern to that buffer type instead of where
# the layer assignment would have put it, the same effect as llama.cpp's own
# --override-tensor / --cpu-moe / --n-cpu-moe flags.

class LlamaModelTensorBuftOverride(ctypes.Structure):
    _fields_ = [
        ("pattern", ctypes.c_char_p),
        ("buft",    ctypes.c_void_p),    # ggml_backend_buffer_type_t
    ]


class LlamaModelParamsV1(ctypes.Structure):
    _fields_ = [
        ("devices",                     ctypes.c_void_p),    # ggml_backend_dev_t**
        ("tensor_buft_overrides",       ctypes.c_void_p),
        ("n_gpu_layers",                ctypes.c_int32),
        ("split_mode",                  ctypes.c_int32),
        ("main_gpu",                    ctypes.c_int32),
        ("_pad0",                       ctypes.c_int32),
        ("tensor_split",                ctypes.c_void_p),    # const float*
        ("progress_callback",           ctypes.c_void_p),
        ("progress_callback_user_data", ctypes.c_void_p),
        ("kv_overrides",                ctypes.c_void_p),
        ("vocab_only",                  ctypes.c_bool),
        ("use_mmap",                    ctypes.c_bool),
        ("use_direct_io",               ctypes.c_bool),
        ("use_mlock",                   ctypes.c_bool),
        ("check_tensors",               ctypes.c_bool),
        ("use_extra_bufts",             ctypes.c_bool),
        ("no_host",                     ctypes.c_bool),
        ("no_alloc",                    ctypes.c_bool),
        # Forward-compat headroom. The native struct ends at no_alloc (72
        # bytes); over-allocating keeps a newer build's appended trailing
        # fields inside our buffer.
        ("_reserved",                   ctypes.c_uint8 * 32),
    ]


# llama_model_params V2  (72 bytes)
#
# Native defaults from llama_model_default_params():
#   - [16]    i32  n_gpu_layers    = -1
#   - [20]    i32  split_mode      = 1 (LLAMA_SPLIT_MODE_LAYER)
#   - [24]    i32  load_mode       = 1 (LLAMA_LOAD_MODE_MMAP)
#   - [28]    i32  main_gpu        = 0
#   - [64]    bool vocab_only      = False
#   - [65]    bool check_tensors   = False
#   - [66]    bool use_extra_bufts = True
#   - [67]    bool no_host         = False
#   - [68]    bool no_alloc        = False
#   - [69]    bool load_mtp        = False
# main_gpu at 28 needs no explicit pad after it: 28 + 4 == 32, already aligned
# for the tensor_split pointer.

class LlamaModelParamsV2(ctypes.Structure):
    _fields_ = [
        ("devices",                     ctypes.c_void_p),    # ggml_backend_dev_t**
        ("tensor_buft_overrides",       ctypes.c_void_p),
        ("n_gpu_layers",                ctypes.c_int32),
        ("split_mode",                  ctypes.c_int32),
        ("load_mode",                   ctypes.c_int32),     # enum llama_load_mode
        ("main_gpu",                    ctypes.c_int32),
        ("tensor_split",                ctypes.c_void_p),    # const float*
        ("progress_callback",           ctypes.c_void_p),
        ("progress_callback_user_data", ctypes.c_void_p),
        ("kv_overrides",                ctypes.c_void_p),
        ("vocab_only",                  ctypes.c_bool),
        ("check_tensors",               ctypes.c_bool),
        ("use_extra_bufts",             ctypes.c_bool),
        ("no_host",                     ctypes.c_bool),
        ("no_alloc",                    ctypes.c_bool),
        ("load_mtp",                    ctypes.c_bool),
        ("_pad0",                       ctypes.c_uint8 * 2),
        # Forward-compat headroom, same as V1.
        ("_reserved",                   ctypes.c_uint8 * 32),
    ]


# llama_model_params V3  (80 bytes; upstream b10653+, field renamed at b10679)
#
# Native defaults from llama_model_default_params():
#   - [16]    i32  n_gpu_layers    = -1
#   - [20]    i32  split_mode      = 1 (LLAMA_SPLIT_MODE_LAYER)
#   - [24]    i32  load_mode       = -1 (LLAMA_LOAD_MODE_AUTO)
#   - [28]    i32  lazy_mode       = 1 (LLAMA_LAZY_MODE_AUTO)
#   - [32]    i32  main_gpu        = 0
#   - [36]    pad
#   - [40-47] ptr  tensor_split    = NULL
#   - [48-55] ptr  progress_callback = NULL
#   - [56-63] ptr  progress_callback_user_data = NULL
#   - [64-71] ptr  kv_overrides    = NULL
#   - [72]    bool vocab_only      = False
#   - [73]    bool check_tensors   = False
#   - [74]    bool use_extra_bufts = True
#   - [75]    bool no_host         = False
#   - [76]    bool no_alloc        = False
#   - [77]    bool load_mtp        = False

class LlamaModelParamsV3(ctypes.Structure):
    _fields_ = [
        ("devices",                     ctypes.c_void_p),    # ggml_backend_dev_t**
        ("tensor_buft_overrides",       ctypes.c_void_p),
        ("n_gpu_layers",                ctypes.c_int32),
        ("split_mode",                  ctypes.c_int32),
        ("load_mode",                   ctypes.c_int32),     # enum llama_load_mode
        ("lazy_mode",                   ctypes.c_int32),     # enum llama_lazy_mode
        ("main_gpu",                    ctypes.c_int32),
        ("_pad0",                       ctypes.c_int32),
        ("tensor_split",                ctypes.c_void_p),    # const float*
        ("progress_callback",           ctypes.c_void_p),
        ("progress_callback_user_data", ctypes.c_void_p),
        ("kv_overrides",                ctypes.c_void_p),
        ("vocab_only",                  ctypes.c_bool),
        ("check_tensors",               ctypes.c_bool),
        ("use_extra_bufts",             ctypes.c_bool),
        ("no_host",                     ctypes.c_bool),
        ("no_alloc",                    ctypes.c_bool),
        ("load_mtp",                    ctypes.c_bool),
        ("_pad1",                       ctypes.c_uint8 * 2),
        # Forward-compat headroom: 8 bytes shorter than V1/V2's so all three
        # classes allocate the same 104 bytes.
        ("_reserved",                   ctypes.c_uint8 * 24),
    ]


# The layouts that carry the load_mode enum instead of V1's mmap/mlock/direct-io
# booleans. set_use_mmap / get_use_mmap dispatch on this.
_LOAD_MODE_LAYOUTS = (LlamaModelParamsV2, LlamaModelParamsV3)


# Self-consistency guards ONLY (these do NOT validate against the DLL - that is
# _abi.verify_abi). 72 native bytes + 32 reserved = 104 for V1 and V2; 80 native
# bytes + 24 reserved = 104 for V3.
assert ctypes.sizeof(LlamaModelParamsV1) == 104, (
    f"LlamaModelParamsV1 size mismatch: {ctypes.sizeof(LlamaModelParamsV1)} != 104"
)
assert ctypes.sizeof(LlamaModelParamsV2) == 104, (
    f"LlamaModelParamsV2 size mismatch: {ctypes.sizeof(LlamaModelParamsV2)} != 104"
)
assert ctypes.sizeof(LlamaModelParamsV3) == 104, (
    f"LlamaModelParamsV3 size mismatch: {ctypes.sizeof(LlamaModelParamsV3)} != 104"
)
# Assert the field offsets each layout is required to have.
for _cls, _off in (
    (LlamaModelParamsV1, {"n_gpu_layers": 16, "split_mode": 20, "main_gpu": 24,
                          "vocab_only": 64, "use_mmap": 65, "use_direct_io": 66,
                          "use_mlock": 67, "check_tensors": 68,
                          "use_extra_bufts": 69, "no_host": 70, "no_alloc": 71}),
    (LlamaModelParamsV2, {"n_gpu_layers": 16, "split_mode": 20, "load_mode": 24,
                          "main_gpu": 28, "vocab_only": 64, "check_tensors": 65,
                          "use_extra_bufts": 66, "no_host": 67, "no_alloc": 68,
                          "load_mtp": 69}),
    (LlamaModelParamsV3, {"n_gpu_layers": 16, "split_mode": 20, "load_mode": 24,
                          "lazy_mode": 28, "main_gpu": 32, "tensor_split": 40,
                          "progress_callback": 48,
                          "progress_callback_user_data": 56, "kv_overrides": 64,
                          "vocab_only": 72, "check_tensors": 73,
                          "use_extra_bufts": 74, "no_host": 75, "no_alloc": 76,
                          "load_mtp": 77}),
):
    for _name, _want in _off.items():
        _got = getattr(_cls, _name).offset
        assert _got == _want, f"{_cls.__name__}.{_name} at {_got}, expected {_want}"
del _cls, _off, _name, _want, _got


def set_use_mmap(mp, enabled: bool) -> None:
    """Express "memory-map the weights (or do not)" on ANY layout.

    V1 has a ``use_mmap`` bool; V2 and V3 folded mmap / mlock / direct-io into
    the ``load_mode`` enum, so there is no field of that name to assign and a
    plain ``mp.use_mmap = False`` on a V2/V3 struct would raise (or, if the
    wrong class were bound, silently write into ``check_tensors``). Call sites
    use this instead of naming either field.

    Any mlock the caller already asked for is preserved across the flip:
    mapping "no mmap" onto a bare LLAMA_LOAD_MODE_NONE would drop it.
    """
    if isinstance(mp, _LOAD_MODE_LAYOUTS):
        keep_mlock = mp.load_mode in (LLAMA_LOAD_MODE_MLOCK,
                                      LLAMA_LOAD_MODE_MMAP_MLOCK)
        if enabled:
            mp.load_mode = (LLAMA_LOAD_MODE_MMAP_MLOCK if keep_mlock
                            else LLAMA_LOAD_MODE_MMAP)
        else:
            mp.load_mode = (LLAMA_LOAD_MODE_MLOCK if keep_mlock
                            else LLAMA_LOAD_MODE_NONE)
        return
    mp.use_mmap = enabled


def get_use_mmap(mp) -> bool:
    """Read back whether the weights will be memory-mapped, on any layout.

    DIRECT_IO is NOT mmap: upstream documents it as taking precedence over
    mmap, and V1 carried it as its own separate flag.

    AUTO reports False, and that is a KNOWN IMPRECISION rather than an answer:
    under LLAMA_LOAD_MODE_AUTO the build picks at load time from device
    capabilities, so whether the weights end up mapped is not knowable from the
    params at all, and a bool cannot say "undetermined". Every localm call site
    writes an explicit mode through set_use_mmap before any read, so AUTO does
    not reach here in practice; a caller reading unmodified default params on a
    b10373-or-newer build must not read False as "mmap is off".
    """
    if isinstance(mp, _LOAD_MODE_LAYOUTS):
        return mp.load_mode in (LLAMA_LOAD_MODE_MMAP, LLAMA_LOAD_MODE_MMAP_MLOCK)
    return bool(mp.use_mmap)


def get_use_mlock(mp) -> bool:
    """Whether the load is asked to lock the weights in RAM, on any layout:
    ``load_mode`` MLOCK or MMAP_MLOCK on the layouts that carry it, else
    ``use_mlock``."""
    if isinstance(mp, _LOAD_MODE_LAYOUTS):
        return mp.load_mode in (LLAMA_LOAD_MODE_MLOCK, LLAMA_LOAD_MODE_MMAP_MLOCK)
    return bool(getattr(mp, "use_mlock", False))


# SEVEN llama_context_params LAYOUTS EXIST, ALL 224 BYTES (native + pad)
# -------------------------------------------------------------------------
# V2 carries an extra uint32_t field, n_outputs_max_per_seq, directly before
# n_threads. Every field from n_threads onward sits 4 bytes later as a result:
#
#     offset   V1                               V2
#     [20]     n_outputs_max                    n_outputs_max
#     [24]     n_threads                        n_outputs_max_per_seq
#     [28]     n_threads_batch                  n_threads
#     [32]     ctx_type                         n_threads_batch
#     [36]     rope_scaling_type                ctx_type
#     [40]     pooling_type                     rope_scaling_type
#     [44]     attention_type                   pooling_type
#     [48]     flash_attn_type                  attention_type
#     [52]     rope_freq_base                   flash_attn_type
#     [84]     _pad1 (alignment filler)         (none: defrag_thold ends at 88,
#                                                already 8-aligned for cb_eval)
#     [88]     cb_eval                          cb_eval
#
# V3 (upstream b11480+; b11479 is the last release without it) is V2 plus a
# size_t moe_cache_size directly after type_v (default 0, meaning disabled).
# Every field from abort_callback onward sits 8 bytes later and the native size
# grows from 160 to 168:
#
#     offset   V2 (upstream <= b11479)          V3 (upstream >= b11480)
#     [104]    type_k                           type_k
#     [108]    type_v                           type_v
#     [112]    abort_callback                   moe_cache_size  <-- INSERTED
#     [120]    abort_callback_data              abort_callback
#     [128]    embeddings ... kv_unified        abort_callback_data
#     [136]    samplers                         embeddings ... kv_unified
#     [144]    n_samplers                       samplers
#     [152]    ctx_other                        n_samplers
#     [160]    (end of struct)                  ctx_other
#
# Writing a V2 offload_kqv / embeddings / kv_unified into a V3 build lands in
# the abort_callback_data pointer; a V2 samplers pointer lands on V3's flags.
#
# V4 (upstream b12191+; b12190 is the last release without it) is V3 plus a
# float moe_cache_cpu_share directly after moe_cache_size (default 0.0, all
# cache misses uploaded), padded to 8 for the pointer after it. Every field
# from abort_callback onward sits 8 bytes later again and the native size grows
# from 168 to 176:
#
#     offset   V3 (upstream b11480..b12190)     V4 (upstream >= b12191)
#     [112]    moe_cache_size                   moe_cache_size
#     [120]    abort_callback                   moe_cache_cpu_share  <-- INSERTED
#     [128]    abort_callback_data              abort_callback
#     [136]    embeddings ... kv_unified        abort_callback_data
#     [144]    samplers                         embeddings ... kv_unified
#     [152]    n_samplers                       samplers
#     [160]    ctx_other                        n_samplers
#     [168]    (end of struct)                  ctx_other
#
# V5 (upstream b13576+) is V4 plus a kv_offload_dir pointer directly after
# moe_cache_cpu_share, V6 (b13733+) is V5 plus a ggml_type type_act directly
# after type_v, padded to 8, and V7 (b13758+) is V6 plus a size_t
# moe_cache_host_size directly after moe_cache_cpu_share. Each moves every later
# field by 8 bytes; the native sizes are 184, 192 and 200:
#
#     offset   V5 (b13576..b13732)   V6 (b13733..b13757)   V7 (>= b13758)
#     [112]    moe_cache_size        type_act              type_act
#     [120]    moe_cache_cpu_share   moe_cache_size        moe_cache_size
#     [128]    kv_offload_dir        moe_cache_cpu_share   moe_cache_cpu_share
#     [136]    abort_callback        kv_offload_dir        moe_cache_host_size
#     [144]    abort_callback_data   abort_callback        kv_offload_dir
#     [152]    embeddings ...        abort_callback_data   abort_callback
#     [160]    samplers              embeddings ...        abort_callback_data
#     [168]    n_samplers            samplers              embeddings ...
#     [176]    ctx_other             n_samplers            samplers
#     [184]    (end of struct)       ctx_other             n_samplers
#     [192]                          (end of struct)       ctx_other
#
# localm ships all SEVEN layouts and picks one per loaded library at load time
# (`_abi.detect_context_params_layout`), same as the model_params split above.
# There is NO bare `LlamaContextParams` name: a caller must go through
# `_abi.context_params_class()` / `_api.llama_context_default_params()`.
#
# Every field is named identically in every class that has it, at that class's
# own correct offset.
#
# enum llama_context_type
LLAMA_CONTEXT_TYPE_DEFAULT = 0
LLAMA_CONTEXT_TYPE_MTP     = 1


class LlamaContextParamsV1(ctypes.Structure):
    _fields_ = [
        # --- batch / sequence limits ---
        ("n_ctx",             ctypes.c_uint32),   # [0]
        ("n_batch",           ctypes.c_uint32),   # [4]
        ("n_ubatch",          ctypes.c_uint32),   # [8]
        ("n_seq_max",         ctypes.c_uint32),   # [12]
        ("n_rs_seq",          ctypes.c_uint32),   # [16] recurrent-state snapshots
        ("n_outputs_max",     ctypes.c_uint32),   # [20] max outputs per ubatch
        # --- threading ---
        ("n_threads",         ctypes.c_int32),    # [24]
        ("n_threads_batch",   ctypes.c_int32),    # [28]
        # --- encoding type enums ---
        ("ctx_type",          ctypes.c_int32),    # [32] LLAMA_CONTEXT_TYPE_*
        ("rope_scaling_type", ctypes.c_int32),    # [36] default -1
        ("pooling_type",      ctypes.c_int32),    # [40] default -1
        ("attention_type",    ctypes.c_int32),    # [44] default -1
        ("flash_attn_type",   ctypes.c_int32),    # [48] default -1
        # --- RoPE / YaRN floats ---
        ("rope_freq_base",    ctypes.c_float),    # [52]
        ("rope_freq_scale",   ctypes.c_float),    # [56]
        ("yarn_ext_factor",   ctypes.c_float),    # [60] -1 = from model
        ("yarn_attn_factor",  ctypes.c_float),    # [64]
        ("yarn_beta_fast",    ctypes.c_float),    # [68]
        ("yarn_beta_slow",    ctypes.c_float),    # [72]
        ("yarn_orig_ctx",     ctypes.c_uint32),   # [76]
        ("defrag_thold",      ctypes.c_float),    # [80]
        # --- backend eval callback ---
        ("_pad1",             ctypes.c_uint32),   # [84] alignment pad
        ("cb_eval",           ctypes.c_void_p),   # [88]
        ("cb_eval_user_data", ctypes.c_void_p),   # [96]
        # --- KV cache types ---
        ("type_k",            ctypes.c_int32),    # [104] ggml_type
        ("type_v",            ctypes.c_int32),    # [108] ggml_type
        # --- abort callback ---
        ("abort_callback",      ctypes.c_void_p), # [112]
        ("abort_callback_data", ctypes.c_void_p), # [120]
        # --- boolean flags (kept together per llama.h comment) ---
        ("embeddings",  ctypes.c_bool),           # [128]
        ("offload_kqv", ctypes.c_bool),           # [129]
        ("no_perf",     ctypes.c_bool),           # [130]
        ("op_offload",  ctypes.c_bool),           # [131]
        ("swa_full",    ctypes.c_bool),            # [132]
        ("kv_unified",  ctypes.c_bool),           # [133]
        ("_pad2",       ctypes.c_uint8 * 2),      # [134-135]
        # --- sampler chain hooks ---
        ("samplers",    ctypes.c_void_p),         # [136]
        ("n_samplers",  ctypes.c_uint64),         # [144]
        # ctx_other is a trailing field older builds lack; they ignore it.
        # Naming it keeps the round-trip through
        # llama_context_default_params() correct on newer builds.
        ("ctx_other",   ctypes.c_void_p),         # [152] struct llama_context*
        # Forward-compat headroom: future trailing fields land here, keep their
        # native default via the default_params round-trip, and never cause
        # llama_init_from_model to read past us.
        ("_reserved",   ctypes.c_uint8 * 64),     # [160]
    ]


class LlamaContextParamsV2(ctypes.Structure):
    _fields_ = [
        # --- batch / sequence limits ---
        ("n_ctx",             ctypes.c_uint32),   # [0]
        ("n_batch",           ctypes.c_uint32),   # [4]
        ("n_ubatch",          ctypes.c_uint32),   # [8]
        ("n_seq_max",         ctypes.c_uint32),   # [12]
        ("n_rs_seq",          ctypes.c_uint32),   # [16] recurrent-state snapshots
        ("n_outputs_max",     ctypes.c_uint32),   # [20] max outputs per ubatch
        ("n_outputs_max_per_seq", ctypes.c_uint32), # [24] max outputs per sequence
        # --- threading ---
        ("n_threads",         ctypes.c_int32),    # [28]
        ("n_threads_batch",   ctypes.c_int32),    # [32]
        # --- encoding type enums ---
        ("ctx_type",          ctypes.c_int32),    # [36] LLAMA_CONTEXT_TYPE_*
        ("rope_scaling_type", ctypes.c_int32),    # [40] default -1
        ("pooling_type",      ctypes.c_int32),    # [44] default -1
        ("attention_type",    ctypes.c_int32),    # [48] default -1
        ("flash_attn_type",   ctypes.c_int32),    # [52] default -1
        # --- RoPE / YaRN floats ---
        ("rope_freq_base",    ctypes.c_float),    # [56]
        ("rope_freq_scale",   ctypes.c_float),    # [60]
        ("yarn_ext_factor",   ctypes.c_float),    # [64] -1 = from model
        ("yarn_attn_factor",  ctypes.c_float),    # [68]
        ("yarn_beta_fast",    ctypes.c_float),    # [72]
        ("yarn_beta_slow",    ctypes.c_float),    # [76]
        ("yarn_orig_ctx",     ctypes.c_uint32),   # [80]
        ("defrag_thold",      ctypes.c_float),    # [84]
        # --- backend eval callback ---
        # No manual pad here: defrag_thold ends at byte 88, already 8-byte
        # aligned for the pointer below.
        ("cb_eval",           ctypes.c_void_p),   # [88]
        ("cb_eval_user_data", ctypes.c_void_p),   # [96]
        # --- KV cache types ---
        ("type_k",            ctypes.c_int32),    # [104] ggml_type
        ("type_v",            ctypes.c_int32),    # [108] ggml_type
        # --- abort callback ---
        ("abort_callback",      ctypes.c_void_p), # [112]
        ("abort_callback_data", ctypes.c_void_p), # [120]
        # --- boolean flags (kept together per llama.h comment) ---
        ("embeddings",  ctypes.c_bool),           # [128]
        ("offload_kqv", ctypes.c_bool),           # [129]
        ("no_perf",     ctypes.c_bool),           # [130]
        ("op_offload",  ctypes.c_bool),           # [131]
        ("swa_full",    ctypes.c_bool),            # [132]
        ("kv_unified",  ctypes.c_bool),           # [133]
        ("_pad2",       ctypes.c_uint8 * 2),      # [134-135]
        # --- sampler chain hooks ---
        ("samplers",    ctypes.c_void_p),         # [136]
        ("n_samplers",  ctypes.c_uint64),         # [144]
        ("ctx_other",   ctypes.c_void_p),         # [152] struct llama_context*
        # Forward-compat headroom: future trailing fields land here, keep their
        # native default via the default_params round-trip, and never cause
        # llama_init_from_model to read past us.
        ("_reserved",   ctypes.c_uint8 * 64),     # [160]
    ]


class LlamaContextParamsV3(ctypes.Structure):
    _fields_ = [
        # --- batch / sequence limits ---
        ("n_ctx",             ctypes.c_uint32),   # [0]
        ("n_batch",           ctypes.c_uint32),   # [4]
        ("n_ubatch",          ctypes.c_uint32),   # [8]
        ("n_seq_max",         ctypes.c_uint32),   # [12]
        ("n_rs_seq",          ctypes.c_uint32),   # [16] recurrent-state snapshots
        ("n_outputs_max",     ctypes.c_uint32),   # [20] max outputs per ubatch
        ("n_outputs_max_per_seq", ctypes.c_uint32), # [24] max outputs per sequence
        # --- threading ---
        ("n_threads",         ctypes.c_int32),    # [28]
        ("n_threads_batch",   ctypes.c_int32),    # [32]
        # --- encoding type enums ---
        ("ctx_type",          ctypes.c_int32),    # [36] LLAMA_CONTEXT_TYPE_*
        ("rope_scaling_type", ctypes.c_int32),    # [40] default -1
        ("pooling_type",      ctypes.c_int32),    # [44] default -1
        ("attention_type",    ctypes.c_int32),    # [48] default -1
        ("flash_attn_type",   ctypes.c_int32),    # [52] default -1
        # --- RoPE / YaRN floats ---
        ("rope_freq_base",    ctypes.c_float),    # [56]
        ("rope_freq_scale",   ctypes.c_float),    # [60]
        ("yarn_ext_factor",   ctypes.c_float),    # [64] -1 = from model
        ("yarn_attn_factor",  ctypes.c_float),    # [68]
        ("yarn_beta_fast",    ctypes.c_float),    # [72]
        ("yarn_beta_slow",    ctypes.c_float),    # [76]
        ("yarn_orig_ctx",     ctypes.c_uint32),   # [80]
        ("defrag_thold",      ctypes.c_float),    # [84]
        # --- backend eval callback ---
        ("cb_eval",           ctypes.c_void_p),   # [88]
        ("cb_eval_user_data", ctypes.c_void_p),   # [96]
        # --- KV cache types ---
        ("type_k",            ctypes.c_int32),    # [104] ggml_type
        ("type_v",            ctypes.c_int32),    # [108] ggml_type
        # --- MoE expert cache ---
        ("moe_cache_size",    ctypes.c_size_t),   # [112] bytes, 0 = disabled
        # --- abort callback ---
        ("abort_callback",      ctypes.c_void_p), # [120]
        ("abort_callback_data", ctypes.c_void_p), # [128]
        # --- boolean flags (kept together per llama.h comment) ---
        ("embeddings",  ctypes.c_bool),           # [136]
        ("offload_kqv", ctypes.c_bool),           # [137]
        ("no_perf",     ctypes.c_bool),           # [138]
        ("op_offload",  ctypes.c_bool),           # [139]
        ("swa_full",    ctypes.c_bool),           # [140]
        ("kv_unified",  ctypes.c_bool),           # [141]
        ("_pad2",       ctypes.c_uint8 * 2),      # [142-143]
        # --- sampler chain hooks ---
        ("samplers",    ctypes.c_void_p),         # [144]
        ("n_samplers",  ctypes.c_uint64),         # [152]
        ("ctx_other",   ctypes.c_void_p),         # [160] struct llama_context*
        # Forward-compat headroom: 8 bytes shorter than V1/V2's so all three
        # classes allocate the same 224 bytes.
        ("_reserved",   ctypes.c_uint8 * 56),     # [168]
    ]


class LlamaContextParamsV4(ctypes.Structure):
    _fields_ = [
        # --- batch / sequence limits ---
        ("n_ctx",             ctypes.c_uint32),   # [0]
        ("n_batch",           ctypes.c_uint32),   # [4]
        ("n_ubatch",          ctypes.c_uint32),   # [8]
        ("n_seq_max",         ctypes.c_uint32),   # [12]
        ("n_rs_seq",          ctypes.c_uint32),   # [16] recurrent-state snapshots
        ("n_outputs_max",     ctypes.c_uint32),   # [20] max outputs per ubatch
        ("n_outputs_max_per_seq", ctypes.c_uint32), # [24] max outputs per sequence
        # --- threading ---
        ("n_threads",         ctypes.c_int32),    # [28]
        ("n_threads_batch",   ctypes.c_int32),    # [32]
        # --- encoding type enums ---
        ("ctx_type",          ctypes.c_int32),    # [36] LLAMA_CONTEXT_TYPE_*
        ("rope_scaling_type", ctypes.c_int32),    # [40] default -1
        ("pooling_type",      ctypes.c_int32),    # [44] default -1
        ("attention_type",    ctypes.c_int32),    # [48] default -1
        ("flash_attn_type",   ctypes.c_int32),    # [52] default -1
        # --- RoPE / YaRN floats ---
        ("rope_freq_base",    ctypes.c_float),    # [56]
        ("rope_freq_scale",   ctypes.c_float),    # [60]
        ("yarn_ext_factor",   ctypes.c_float),    # [64] -1 = from model
        ("yarn_attn_factor",  ctypes.c_float),    # [68]
        ("yarn_beta_fast",    ctypes.c_float),    # [72]
        ("yarn_beta_slow",    ctypes.c_float),    # [76]
        ("yarn_orig_ctx",     ctypes.c_uint32),   # [80]
        ("defrag_thold",      ctypes.c_float),    # [84]
        # --- backend eval callback ---
        ("cb_eval",           ctypes.c_void_p),   # [88]
        ("cb_eval_user_data", ctypes.c_void_p),   # [96]
        # --- KV cache types ---
        ("type_k",            ctypes.c_int32),    # [104] ggml_type
        ("type_v",            ctypes.c_int32),    # [108] ggml_type
        # --- MoE expert cache ---
        ("moe_cache_size",    ctypes.c_size_t),   # [112] bytes, 0 = disabled
        ("moe_cache_cpu_share", ctypes.c_float),  # [120] 0 = all misses uploaded
        ("_pad_moe",          ctypes.c_uint32),   # [124] alignment pad
        # --- abort callback ---
        ("abort_callback",      ctypes.c_void_p), # [128]
        ("abort_callback_data", ctypes.c_void_p), # [136]
        # --- boolean flags (kept together per llama.h comment) ---
        ("embeddings",  ctypes.c_bool),           # [144]
        ("offload_kqv", ctypes.c_bool),           # [145]
        ("no_perf",     ctypes.c_bool),           # [146]
        ("op_offload",  ctypes.c_bool),           # [147]
        ("swa_full",    ctypes.c_bool),           # [148]
        ("kv_unified",  ctypes.c_bool),           # [149]
        ("_pad2",       ctypes.c_uint8 * 2),      # [150-151]
        # --- sampler chain hooks ---
        ("samplers",    ctypes.c_void_p),         # [152]
        ("n_samplers",  ctypes.c_uint64),         # [160]
        ("ctx_other",   ctypes.c_void_p),         # [168] struct llama_context*
        # Forward-compat headroom: 16 bytes shorter than V1/V2's so all
        # classes allocate the same 224 bytes.
        ("_reserved",   ctypes.c_uint8 * 48),     # [176]
    ]


def _inserted(base, before: str, new: list, reserved: int) -> list:
    """The fields of *base* with *new* put directly before the field *before*, and
    the ``_reserved`` tail at *reserved* bytes."""
    fields = [f for f in base._fields_ if f[0] != "_reserved"]
    at = [f[0] for f in fields].index(before)
    return fields[:at] + new + fields[at:] + [("_reserved", ctypes.c_uint8 * reserved)]


class LlamaContextParamsV5(ctypes.Structure):
    """V4 plus ``const char * kv_offload_dir`` inserted after
    ``moe_cache_cpu_share`` (upstream b13576). NULL, the default, maps no
    directory for the K/V of sparse attention layers."""

    _fields_ = _inserted(LlamaContextParamsV4, "abort_callback",
                         [("kv_offload_dir", ctypes.c_void_p)], 40)   # [128]


class LlamaContextParamsV6(ctypes.Structure):
    """V5 plus ``enum ggml_type type_act`` inserted after ``type_v`` (upstream
    b13733 to b13757). F32 (0), the default, computes the activations as before."""

    _fields_ = _inserted(LlamaContextParamsV5, "moe_cache_size",
                         [("type_act", ctypes.c_int32),               # [112]
                          ("_pad_act", ctypes.c_uint32)], 32)         # [116]


class LlamaContextParamsV7(ctypes.Structure):
    """V6 plus ``size_t moe_cache_host_size`` inserted after
    ``moe_cache_cpu_share`` (upstream b13758). 0, the default, keeps no copies
    of MoE experts in RAM between the device cache and the model file."""

    _fields_ = _inserted(LlamaContextParamsV6, "kv_offload_dir",
                         [("moe_cache_host_size", ctypes.c_size_t)], 24)  # [136]


# Self-consistency guards ONLY (these do NOT validate against the DLL - that
# is _abi.verify_abi). All seven layouts land at 224 bytes: V2's extra 4-byte
# n_outputs_max_per_seq takes the place of V1's 4-byte alignment pad before
# cb_eval, V3's 8-byte moe_cache_size comes out of the reserved pad, and so do
# V4's 4-byte moe_cache_cpu_share and its 4-byte alignment pad, V5's 8-byte
# kv_offload_dir, V6's 4-byte type_act and its pad, and V7's 8-byte
# moe_cache_host_size.
assert ctypes.sizeof(LlamaContextParamsV1) == 224, (
    f"LlamaContextParamsV1 size mismatch: {ctypes.sizeof(LlamaContextParamsV1)} != 224"
)
assert ctypes.sizeof(LlamaContextParamsV2) == 224, (
    f"LlamaContextParamsV2 size mismatch: {ctypes.sizeof(LlamaContextParamsV2)} != 224"
)
assert ctypes.sizeof(LlamaContextParamsV3) == 224, (
    f"LlamaContextParamsV3 size mismatch: {ctypes.sizeof(LlamaContextParamsV3)} != 224"
)
assert ctypes.sizeof(LlamaContextParamsV4) == 224, (
    f"LlamaContextParamsV4 size mismatch: {ctypes.sizeof(LlamaContextParamsV4)} != 224"
)
assert ctypes.sizeof(LlamaContextParamsV5) == 224, (
    f"LlamaContextParamsV5 size mismatch: {ctypes.sizeof(LlamaContextParamsV5)} != 224"
)
assert ctypes.sizeof(LlamaContextParamsV6) == 224, (
    f"LlamaContextParamsV6 size mismatch: {ctypes.sizeof(LlamaContextParamsV6)} != 224"
)
assert ctypes.sizeof(LlamaContextParamsV7) == 224, (
    f"LlamaContextParamsV7 size mismatch: {ctypes.sizeof(LlamaContextParamsV7)} != 224"
)
for _cls, _off in (
    (LlamaContextParamsV1, {"n_outputs_max": 20, "n_threads": 24,
                            "n_threads_batch": 28, "ctx_type": 32,
                            "rope_scaling_type": 36, "pooling_type": 40,
                            "attention_type": 44, "flash_attn_type": 48,
                            "cb_eval": 88, "ctx_other": 152}),
    (LlamaContextParamsV2, {"n_outputs_max": 20, "n_outputs_max_per_seq": 24,
                            "n_threads": 28, "n_threads_batch": 32,
                            "ctx_type": 36, "rope_scaling_type": 40,
                            "pooling_type": 44, "attention_type": 48,
                            "flash_attn_type": 52, "cb_eval": 88,
                            "abort_callback": 112, "embeddings": 128,
                            "samplers": 136, "ctx_other": 152}),
    (LlamaContextParamsV3, {"n_outputs_max_per_seq": 24, "n_threads": 28,
                            "ctx_type": 36, "rope_scaling_type": 40,
                            "flash_attn_type": 52, "cb_eval": 88,
                            "type_v": 108, "moe_cache_size": 112,
                            "abort_callback": 120, "abort_callback_data": 128,
                            "embeddings": 136, "offload_kqv": 137,
                            "kv_unified": 141, "samplers": 144,
                            "n_samplers": 152, "ctx_other": 160}),
    (LlamaContextParamsV4, {"n_outputs_max_per_seq": 24, "n_threads": 28,
                            "ctx_type": 36, "rope_scaling_type": 40,
                            "flash_attn_type": 52, "cb_eval": 88,
                            "type_v": 108, "moe_cache_size": 112,
                            "moe_cache_cpu_share": 120,
                            "abort_callback": 128, "abort_callback_data": 136,
                            "embeddings": 144, "offload_kqv": 145,
                            "kv_unified": 149, "samplers": 152,
                            "n_samplers": 160, "ctx_other": 168}),
    (LlamaContextParamsV5, {"type_v": 108, "moe_cache_size": 112,
                            "moe_cache_cpu_share": 120, "kv_offload_dir": 128,
                            "abort_callback": 136, "abort_callback_data": 144,
                            "embeddings": 152, "offload_kqv": 153,
                            "kv_unified": 157, "samplers": 160,
                            "n_samplers": 168, "ctx_other": 176}),
    (LlamaContextParamsV6, {"type_v": 108, "type_act": 112, "moe_cache_size": 120,
                            "moe_cache_cpu_share": 128, "kv_offload_dir": 136,
                            "abort_callback": 144, "abort_callback_data": 152,
                            "embeddings": 160, "offload_kqv": 161,
                            "kv_unified": 165, "samplers": 168,
                            "n_samplers": 176, "ctx_other": 184}),
    (LlamaContextParamsV7, {"type_v": 108, "type_act": 112, "moe_cache_size": 120,
                            "moe_cache_cpu_share": 128, "moe_cache_host_size": 136,
                            "kv_offload_dir": 144, "abort_callback": 152,
                            "abort_callback_data": 160, "embeddings": 168,
                            "offload_kqv": 169, "kv_unified": 173,
                            "samplers": 176, "n_samplers": 184, "ctx_other": 192}),
):
    for _name, _want in _off.items():
        _got = getattr(_cls, _name).offset
        assert _got == _want, f"{_cls.__name__}.{_name} at {_got}, expected {_want}"
del _cls, _off, _name, _want, _got


# llama_sampler_chain_params  (1 byte + padding)

class LlamaSamplerChainParams(ctypes.Structure):
    _fields_ = [
        ("no_perf", ctypes.c_bool),
    ]


class LlamaTokenData(ctypes.Structure):
    """
    typedef struct llama_token_data {
        llama_token id;
        float logit;
        float p;
    } llama_token_data;                 (12 bytes)
    """
    _fields_ = [
        ("id",    ctypes.c_int32),
        ("logit", ctypes.c_float),
        ("p",     ctypes.c_float),
    ]


class LlamaTokenDataArray(ctypes.Structure):
    """
    typedef struct llama_token_data_array {
        llama_token_data * data;        a sampler may repoint this
        size_t size;
        int64_t selected;               index into data, not a token id
        bool sorted;
    } llama_token_data_array;           (32 bytes)
    """
    _fields_ = [
        ("data",     ctypes.POINTER(LlamaTokenData)),
        ("size",     ctypes.c_size_t),
        ("selected", ctypes.c_int64),
        ("sorted",   ctypes.c_bool),
    ]


assert ctypes.sizeof(LlamaTokenData) == 12
assert ctypes.sizeof(LlamaTokenDataArray) == 32


# llama_batch  (56 bytes)
#
# struct llama_batch {
#     int32_t     n_tokens;
#     llama_token * token;
#     float       * embd;
#     llama_pos   * pos;
#     int32_t     * n_seq_id;
#     llama_seq_id** seq_id;
#     int8_t      * logits;
# };
#
# Layout (64-bit):
#   [0]   int32  n_tokens
#   [4]   [4 pad]
#   [8]   ptr    token
#   [16]  ptr    embd
#   [24]  ptr    pos
#   [32]  ptr    n_seq_id
#   [40]  ptr    seq_id   (llama_seq_id**)
#   [48]  ptr    logits
# Total: 56 bytes

# llama_chat_message  (used by llama_chat_apply_template)

class LlamaChatMessage(ctypes.Structure):
    """
    typedef struct llama_chat_message {
        const char * role;
        const char * content;
    } llama_chat_message;
    """
    _fields_ = [
        ("role",    ctypes.c_char_p),
        ("content", ctypes.c_char_p),
    ]


# llama_batch  (56 bytes)
#
class LlamaBatch(ctypes.Structure):
    _fields_ = [
        ("n_tokens",  ctypes.c_int32),
        ("_pad",      ctypes.c_int32),
        ("token",     ctypes.c_void_p),    # llama_token*
        ("embd",      ctypes.c_void_p),    # float*
        ("pos",       ctypes.c_void_p),    # llama_pos*
        ("n_seq_id",  ctypes.c_void_p),    # int32_t*
        ("seq_id",    ctypes.c_void_p),    # llama_seq_id**
        ("logits",    ctypes.c_void_p),    # int8_t*
    ]
