# SPDX-License-Identifier: AGPL-3.0-or-later
"""Model weights in pieces of at most :data:`PIECE_BYTES` on Windows GPUs.

:func:`weight_pieces` gives each GPU device buffer type whose ``get_max_size``
is NULL (the CUDA and HIP backends) a size limit for the duration of one
``llama_model_load_from_file`` call, so ``ggml_backend_alloc_ctx_tensors_from_buft``
splits that device's weights into allocations of at most that size, and restores
the buffer type afterwards. Buffers allocated after the block (KV cache, compute)
are allocated as without it.

The layout of ``struct ggml_backend_buffer_type`` and its ``iface`` below is
checked against upstream by ``scripts/check_llama_abi.py`` and, at run time,
by :func:`weight_pieces` before anything is written.
"""

from __future__ import annotations

import contextlib
import ctypes
import sys
from dataclasses import dataclass, field
from typing import Optional

PIECE_BYTES = 1 << 30
# Largest allocation a context's memory module (KV cache, recurrent state) is made of.
CONTEXT_PIECE_BYTES = 256 << 20
# The line llama_context logs after its memory module is allocated and before its
# scheduler reads the buffer types' size limit (llama-context.cpp, b13170 to b13800).
MEMORY_DONE_LINE = "llama_context: enumerating backends"
# The line it logs before it allocates that memory a second time (from b13683 on, a device without
# flash attention for the model), and the first one it logs after that.
MEMORY_AGAIN_LINES = ("recreating the memory with transposed V", "graph_reserve: reserving a graph")
_SIZE_MAX = (1 << (8 * ctypes.sizeof(ctypes.c_size_t))) - 1

_GET_MAX_SIZE = ctypes.CFUNCTYPE(ctypes.c_size_t, ctypes.c_void_p)
_ALLOC_BUFFER = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t)


class BufferTypeIface(ctypes.Structure):
    """``struct ggml_backend_buffer_type_i``: eight function pointers."""
    _fields_ = [(name, ctypes.c_void_p) for name in (
        "get_name", "alloc_buffer", "alloc_buffer_n", "get_alignment", "get_max_size",
        "get_alloc_size", "get_alloc_size_n", "is_host")]


class BufferType(ctypes.Structure):
    """``struct ggml_backend_buffer_type``."""
    _fields_ = [
        ("iface", BufferTypeIface),
        ("device", ctypes.c_void_p),
        ("context", ctypes.c_void_p),
    ]


@dataclass
class WeightPieces:
    """What one :func:`weight_pieces` block did.

    ``devices``: names of the devices whose weights were split.
    ``pieces``: byte size of every allocation made through those buffer types
    during the block, in order.
    ``skipped``: ``(device name, reason)`` for each GPU device left as it was.
    ``lifted``: True while the limit is off, from the line the block was told to end
    it at; ``after``: byte size of every allocation made through the patched
    buffer types after that, in order.
    """
    devices: list = field(default_factory=list)
    pieces: list = field(default_factory=list)
    skipped: list = field(default_factory=list)
    lifted: bool = False
    after: list = field(default_factory=list)


def _registry():
    """The ggml device registry functions of the loaded runtime, or None when no
    runtime is loaded in this process or it lacks a device registry."""
    from . import _loader
    if _loader._loaded_lib is None:
        return None
    handles = _loader._ggml_dev_handles()
    _ggml_sym = _loader._ggml_sym
    names = ("ggml_backend_dev_count", "ggml_backend_dev_get", "ggml_backend_dev_name",
             "ggml_backend_dev_type", "ggml_backend_dev_buffer_type",
             "ggml_backend_buft_get_max_size")
    fns = {}
    for n in names:
        fn = _ggml_sym(handles, n)
        if fn is None:
            return None
        fns[n] = fn
    fns["ggml_backend_dev_count"].restype = ctypes.c_size_t
    fns["ggml_backend_dev_get"].restype = ctypes.c_void_p
    fns["ggml_backend_dev_get"].argtypes = [ctypes.c_size_t]
    fns["ggml_backend_dev_name"].restype = ctypes.c_char_p
    fns["ggml_backend_dev_name"].argtypes = [ctypes.c_void_p]
    fns["ggml_backend_dev_type"].restype = ctypes.c_int
    fns["ggml_backend_dev_type"].argtypes = [ctypes.c_void_p]
    fns["ggml_backend_dev_buffer_type"].restype = ctypes.c_void_p
    fns["ggml_backend_dev_buffer_type"].argtypes = [ctypes.c_void_p]
    fns["ggml_backend_buft_get_max_size"].restype = ctypes.c_size_t
    fns["ggml_backend_buft_get_max_size"].argtypes = [ctypes.c_void_p]
    return fns


@contextlib.contextmanager
def weight_pieces(piece_bytes: int = PIECE_BYTES, what: str = "weights",
                  until_line: Optional[str] = None, again: tuple = ()):
    """Split model weight allocations on unbounded GPU buffer types while active.

    Yields a :class:`WeightPieces`. Off Windows, when no llama runtime is loaded
    in this process, or when it has no device registry, yields one with nothing
    patched. A GPU device is patched only when its buffer type's ``device``
    field equals the device handle, its ``iface.get_max_size`` slot is NULL and
    ``ggml_backend_buft_get_max_size`` returns SIZE_MAX, and the patch is kept
    only when that function then returns *piece_bytes*; any other device is
    listed in ``skipped`` and left as it was. Every patched slot is restored on
    exit, also when the block or the patching raises (any exception).

    Precondition: no other thread of this process allocates on a GPU buffer type
    while the block runs (one model load per process at a time). ``pieces``
    counts successful allocations; a tensor larger than *piece_bytes* gets an
    allocation of its own size. *what* names the buffers in the log lines:
    ``"weights"`` logs them at INFO, anything else at DEBUG. Never raises from
    the patching itself.

    With *until_line*, the limit ends for the rest of the block once llama.cpp
    logs a line containing it (``_logtap.add_listener``): the buffer types then
    answer SIZE_MAX again and allocations made after it are listed in
    ``after``, not ``pieces``. When the log tap is not installed nothing is
    patched and a WARNING says so; when the line never came a WARNING says that
    every buffer of the block was split. *again*, a pair of lines, puts the limit back in
    force from the first of them to the second.
    """
    from localm.debuglog import logger
    from ._loader import GGML_DEV_TYPE_CPU
    say = logger.info if what == "weights" else logger.debug
    result = WeightPieces()
    if sys.platform != "win32":
        yield result
        return
    from . import _logtap
    if until_line is not None and not _logtap.installed():
        logger.warning("weight pieces: %s left as one allocation each: the llama.cpp log "
                       "tap is not installed, so the end of the split cannot be seen", what)
        yield result
        return
    try:
        fns = _registry()
    except Exception as e:  # noqa: BLE001 - a missing registry loads as before
        say("weight pieces: device registry unavailable (%s)", type(e).__name__)
        fns = None
    if fns is None:
        yield result
        return
    patched = []
    keep = []

    def _restore():
        while patched:
            st, saved = patched.pop()
            st.iface.get_max_size, st.iface.alloc_buffer = saved

    def _count(alloc):
        def _alloc(buft, size):
            buf = alloc(buft, size)
            if size and buf:
                (result.after if result.lifted else result.pieces).append(int(size))
            return buf
        return _alloc

    def _watch(line: str) -> None:
        if until_line is not None and until_line in line or again and again[1] in line:
            result.lifted = True
        elif again and again[0] in line:
            result.lifted = False
    max_cb = _GET_MAX_SIZE(lambda _buft: _SIZE_MAX if result.lifted else piece_bytes)
    keep.append(max_cb)
    if until_line is not None:
        _logtap.add_listener(_watch)
    try:
        try:
            for i in range(int(fns["ggml_backend_dev_count"]())):
                dev = fns["ggml_backend_dev_get"](i)
                if not dev or fns["ggml_backend_dev_type"](dev) == GGML_DEV_TYPE_CPU:
                    continue
                name = (fns["ggml_backend_dev_name"](dev) or b"?").decode("utf-8", "replace")
                buft = fns["ggml_backend_dev_buffer_type"](dev)
                if not buft:
                    result.skipped.append((name, "no buffer type"))
                    continue
                st = BufferType.from_address(buft)
                if st.device != dev:
                    result.skipped.append((name, "buffer type layout not recognised"))
                    continue
                if (st.iface.get_max_size
                        or fns["ggml_backend_buft_get_max_size"](buft) != _SIZE_MAX):
                    result.skipped.append((name, "has a size limit"))
                    continue
                if not st.iface.alloc_buffer:
                    result.skipped.append((name, "no alloc_buffer"))
                    continue
                alloc_cb = _ALLOC_BUFFER(_count(_ALLOC_BUFFER(st.iface.alloc_buffer)))
                keep.append(alloc_cb)
                saved = (st.iface.get_max_size, st.iface.alloc_buffer)
                patched.append((st, saved))
                st.iface.get_max_size = ctypes.cast(max_cb, ctypes.c_void_p).value
                st.iface.alloc_buffer = ctypes.cast(alloc_cb, ctypes.c_void_p).value
                if fns["ggml_backend_buft_get_max_size"](buft) != piece_bytes:
                    patched.pop()
                    st.iface.get_max_size, st.iface.alloc_buffer = saved
                    result.skipped.append((name, "size limit did not take"))
                    continue
                result.devices.append(name)
        except Exception as e:  # noqa: BLE001 - restore what was patched, load as before
            say("weight pieces: not applied (%s: %s)", type(e).__name__, e)
            _restore()
            result.devices.clear()
        for name, reason in result.skipped:
            say("weight pieces: %s left as one allocation (%s)", name, reason)
        yield result
    finally:
        _restore()
        if until_line is not None:
            _logtap.remove_listener(_watch)
            if result.devices and not result.lifted:
                logger.warning("weight pieces: llama.cpp did not log %r, so every %s "
                               "allocation of %s was split", until_line, what,
                               ", ".join(result.devices))
        if result.devices:
            say("weight pieces: %s %s in %d allocation(s) (limit %d MiB each, "
                        "a larger tensor gets its own; %d MiB in all)",
                        ", ".join(result.devices), what, len(result.pieces), piece_bytes >> 20,
                        sum(result.pieces) >> 20)
        del keep
