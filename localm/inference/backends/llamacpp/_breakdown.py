# SPDX-License-Identifier: AGPL-3.0-or-later
"""Per-device memory breakdown of a llama.cpp context.

``llama_get_memory_breakdown(ctx)`` returns, for each buffer type, the bytes of
model weights, context (KV cache and recurrent state) and compute buffers the
context holds. On a model loaded with ``no_alloc`` these are the sizes the same
context would allocate, so a load or a context grow can be sized before
anything is allocated.

The function returns a C++ ``std::map`` by value, so the result is read by the
layout of the standard library the runtime was built with: MSVC STL, libstdc++
or libc++, chosen from the spelling of the exported symbol. Every read is
checked (:func:`read_breakdown`) and refused, with the reason, when a check
fails; the caller then sizes from its analytical figures and says so.
"""
from __future__ import annotations

import ctypes
import os
import struct
import sys
from pathlib import Path
from typing import Callable, NamedTuple, Optional

SYMBOL = "llama_get_memory_breakdown"

# Bytes of the std::map object each library lays out, and of the return slot the
# call is given (the MSVC slot holds its 16-byte map in 32 bytes).
_MAP_BYTES = {"msvc": 32, "libstdc++": 48, "libc++": 24}

_MAX_NODES = 64
_LOG_ROUNDING_BYTES = 8192
_MAX_FIGURE_BYTES = 1 << 40


class BufferFigures(NamedTuple):
    """Bytes held by one buffer type (``model``, ``context``, ``compute``)."""
    model: int
    context: int
    compute: int


class BreakdownRead(NamedTuple):
    """*figures* maps a buffer type name (``"ROCm0"``, ``"CPU"``, ...) to its
    :class:`BufferFigures`, or is None when the read was refused, and *why*
    then says which check failed ("" otherwise)."""
    figures: Optional[dict]
    why: str


def layout_for(symbol: str, exported: list, platform: str = sys.platform) -> Optional[str]:
    """The standard library layout (``"msvc"``, ``"libstdc++"`` or ``"libc++"``)
    of the ``std::map`` the export *symbol* returns, or None when it cannot be
    told. *exported* is the runtime's export table (``_symbols.exported_names``):
    an MSVC symbol spells its return type, so the symbol alone decides; an
    Itanium symbol does not, so macOS (libc++ only) decides by platform and
    Linux by the C++ runtime library the shared object names in its dynamic
    string table."""
    if symbol.startswith("?"):
        return "msvc" if "@std@@" in symbol else None
    if symbol.lstrip("_").startswith("Z"):
        if platform == "darwin":
            return "libc++"
        if any(n.startswith("libc++.so") for n in exported):
            return "libc++"
        if any(n.startswith("libstdc++.so") for n in exported):
            return "libstdc++"
    return None


def safe_read(address: int, size: int) -> Optional[bytes]:
    """*size* bytes of this process's memory at *address*, or None when any of
    them is unmapped. Never faults."""
    if address <= 0 or size <= 0:
        return None
    try:
        if sys.platform == "win32":
            buf = ctypes.create_string_buffer(size)
            got = ctypes.c_size_t(0)
            kernel32 = ctypes.windll.kernel32
            kernel32.ReadProcessMemory.argtypes = [
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_size_t, ctypes.POINTER(ctypes.c_size_t)]
            kernel32.ReadProcessMemory.restype = ctypes.c_int
            kernel32.GetCurrentProcess.restype = ctypes.c_void_p
            ok = kernel32.ReadProcessMemory(kernel32.GetCurrentProcess(), address,
                                            buf, size, ctypes.byref(got))
            return buf.raw if ok and got.value == size else None
        if sys.platform == "darwin":
            libsys = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
            buf = ctypes.create_string_buffer(size)
            out = ctypes.c_uint64(0)
            libsys.mach_task_self.restype = ctypes.c_uint32
            libsys.mach_vm_read_overwrite.argtypes = [
                ctypes.c_uint32, ctypes.c_uint64, ctypes.c_uint64,
                ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint64)]
            libsys.mach_vm_read_overwrite.restype = ctypes.c_int
            rc = libsys.mach_vm_read_overwrite(libsys.mach_task_self(), address, size,
                                               ctypes.addressof(buf), ctypes.byref(out))
            return buf.raw if rc == 0 and out.value == size else None
        fd = os.open("/proc/self/mem", os.O_RDONLY)
        try:
            data = os.pread(fd, size, address)
        finally:
            os.close(fd)
        return data if len(data) == size else None
    except (OSError, OverflowError, ValueError, AttributeError):
        return None


def _u64(data: Optional[bytes], offset: int) -> Optional[int]:
    if data is None or len(data) < offset + 8:
        return None
    return struct.unpack_from("<Q", data, offset)[0]


def _msvc_sentinel(raw) -> bool:
    """Whether the node bytes *raw* are the tree's sentinel node (MSVC)."""
    return raw[25] != 0


def _no_sentinel(raw) -> bool:
    """False: this library's tree has no sentinel node to skip."""
    return False


def parse_map(obj: bytes, layout: str,
              read: Callable[[int, int], Optional[bytes]] = safe_read) -> tuple:
    """``(entries, why)`` for the ``std::map<buffer type pointer,
    llama_memory_breakdown_data>`` laid out in *obj* (the bytes the call
    returned): *entries* is a list of ``(key, model, context, compute)`` with
    the key the buffer type pointer, or None with *why* naming the structural
    check that failed. Memory is read through *read*, which returns None for
    an unreadable range; nothing else is dereferenced."""
    if layout == "msvc":
        head = _u64(obj, 0)
        expected = _u64(obj, 8)
        root = _u64(read(head, 64) if head else None, 8)
        children = (0, 16)
        sentinel = _msvc_sentinel
    elif layout == "libstdc++":
        expected = _u64(obj, 40)
        root = _u64(obj, 16)
        children = (16, 24)
        sentinel = _no_sentinel
    elif layout == "libc++":
        expected = _u64(obj, 16)
        root = _u64(obj, 8)
        children = (0, 8)
        sentinel = _no_sentinel
    else:
        return None, "unknown standard library layout %r" % (layout,)
    if expected is None or root is None:
        return None, "the returned map object is unreadable"
    if expected > _MAX_NODES:
        return None, "the map claims %d entries" % expected
    entries: list = []
    seen: set = set()
    stack = [root]
    while stack:
        node = stack.pop()
        if not node:
            continue
        raw = read(node, 64)
        if raw is None:
            return None, "a map node at 0x%x is unreadable" % node
        if sentinel(raw):
            continue
        if node in seen or len(seen) > _MAX_NODES:
            return None, "the map has a cycle or more than %d nodes" % _MAX_NODES
        seen.add(node)
        entries.append(struct.unpack_from("<QQQQ", raw, 32))
        for off in children:
            stack.append(struct.unpack_from("<Q", raw, off)[0])
    if len(entries) != expected:
        return None, "the map holds %d entries but its size field says %d" % (
            len(entries), expected)
    return entries, ""


def check_breakdown(figures: dict, logged_compute: list) -> str:
    """The first failed content check of *figures* ({name: BufferFigures}), or
    "" when all hold: every buffer type with compute bytes has the compute
    buffer line the context creation logged (*logged_compute*, ``[(name,
    bytes)]``) at the same size, to the log's rounding of each of its lines,
    every logged line has
    its entry, and no figure exceeds 1 TiB."""
    if not logged_compute:
        return "the context creation logged no compute buffer line to check against"
    logged: dict = {}
    lines: dict = {}
    for name, size in logged_compute:
        logged[name] = logged.get(name, 0) + size
        lines[name] = lines.get(name, 0) + 1
    for name, fig in figures.items():
        if max(fig) > _MAX_FIGURE_BYTES:
            return "%s reports an implausible %d bytes" % (name, max(fig))
        rounding = _LOG_ROUNDING_BYTES * max(1, lines.get(name, 0))
        if fig.compute and abs(fig.compute - logged.get(name, 0)) > rounding:
            return "%s compute is %d bytes but the runtime logged %d" % (
                name, fig.compute, logged.get(name, 0))
    for name, size in logged.items():
        got = figures.get(name)
        rounding = _LOG_ROUNDING_BYTES * lines[name]
        if size > rounding and (got is None or abs(got.compute - size) > rounding):
            return "the runtime logged a %d byte compute buffer for %s that the map lacks" % (
                size, name)
    return ""


def count_shared_compute_once(figures: dict, logged_compute: list) -> dict:
    """*figures* with the compute bytes of a buffer type that logged the same
    size more than once divided by the number of its lines: llama.cpp's
    estimate for a metadata-only model counts a compute buffer shared by
    several backends of one buffer type once per backend, each logging it,
    while a real context holds it once. See test_a_shared_compute_buffer_is_counted_once."""
    sizes: dict = {}
    for name, size in logged_compute:
        sizes.setdefault(name, []).append(size)
    out = dict(figures)
    for name, lines in sizes.items():
        if len(lines) > 1 and len(set(lines)) == 1 and name in out:
            out[name] = out[name]._replace(compute=out[name].compute // len(lines))
    return out


def _bind(lib, symbol: str, layout: str):
    """The breakdown function of *lib* with a return type of the map's size, so
    the call's return slot follows the platform's own convention."""
    class _Slot(ctypes.Structure):
        _fields_ = [("raw", ctypes.c_ubyte * _MAP_BYTES[layout])]
    fn = getattr(lib, symbol)
    fn.restype = _Slot
    fn.argtypes = [ctypes.c_void_p]
    return fn


def _buft_name_fn():
    """``ggml_backend_buft_name`` bound from the loaded ggml libraries, or None."""
    from . import _loader
    fn = _loader._ggml_sym(_loader._ggml_dev_handles(), "ggml_backend_buft_name")
    if fn is None:
        return None
    fn.restype = ctypes.c_char_p
    fn.argtypes = [ctypes.c_void_p]
    return fn


def read_live_compute_by_buffer(ctx, lib=None) -> Optional[dict]:
    """``{buffer type name: bytes}`` of the compute buffers the live llama
    context *ctx* holds now on each device (not host), from
    ``llama_get_memory_breakdown``: llama.cpp reallocates a compute buffer to
    the size of the graph in hand, so this can be less than the size its
    creation logged. None when the read is refused (the same checks as
    :func:`read_breakdown` except the comparison with the logged size). Must
    not run while another thread decodes on *ctx*. Never raises; about 100
    bytes per buffer type stay allocated per call."""
    try:
        from . import _api as api, _logtap, _symbols
        lib = lib or api.load_lib()
        image = getattr(lib, "_name", None)
        symbol = _symbols.mangled_name(Path(image), SYMBOL) if image else None
        if not image or symbol is None:
            return None
        layout = layout_for(symbol, _symbols.exported_names(Path(image))) if symbol != SYMBOL else None
        name_fn = _buft_name_fn()
        if layout is None or name_fn is None:
            return None
        entries, _why = parse_map(bytes(_bind(lib, symbol, layout)(ctx).raw), layout)
        if entries is None:
            return None
        held: dict = {}
        seen = set()
        for key, _model, _context, compute in entries:
            if safe_read(key, 8) is None:
                return None
            raw = name_fn(key)
            name = raw.decode("utf-8", "replace") if raw else ""
            if not name or name in seen or compute > _MAX_FIGURE_BYTES:
                return None
            seen.add(name)
            if not _logtap.is_host_device(name):
                held[name] = compute
        return held
    except Exception:
        return None


def read_live_compute(ctx, lib=None) -> Optional[int]:
    """The sum of :func:`read_live_compute_by_buffer` over every device, or
    None when that read is refused. Never raises."""
    held = read_live_compute_by_buffer(ctx, lib)
    return None if held is None else sum(held.values())


def read_breakdown(ctx, *, logged_compute: list, lib=None) -> BreakdownRead:
    """The memory breakdown of the llama context *ctx* (a ``llama_context *``),
    checked, or a refusal with the reason. *logged_compute* is the compute
    buffer lines the creation of *ctx* logged (``_logtap.lines_since``).

    Never raises. The map's nodes are allocated by the runtime, which exports
    no destructor, so about 100 bytes per buffer type stay allocated for every
    call; callers read a context once and keep the result."""
    try:
        from . import _api as api, _symbols
        lib = lib or api.load_lib()
        image = getattr(lib, "_name", None)
        symbol = _symbols.mangled_name(Path(image), SYMBOL) if image else None
        if not image or symbol is None:
            return BreakdownRead(None, "this runtime does not export %s" % SYMBOL)
        layout = layout_for(symbol, _symbols.exported_names(Path(image))) if symbol != SYMBOL else None
        if layout is None:
            return BreakdownRead(None, "the export %s has no known map layout" % symbol)
        name_fn = _buft_name_fn()
        if name_fn is None:
            return BreakdownRead(None, "ggml_backend_buft_name is not exported")
        slot = _bind(lib, symbol, layout)(ctx)
        entries, why = parse_map(bytes(slot.raw), layout)
        if entries is None:
            return BreakdownRead(None, why)
        figures: dict = {}
        for key, model, context, compute in entries:
            if safe_read(key, 8) is None:
                return BreakdownRead(None, "a buffer type pointer is unreadable")
            raw = name_fn(key)
            name = raw.decode("utf-8", "replace") if raw else ""
            if not name or name in figures:
                return BreakdownRead(None, "a buffer type has no name or appears twice")
            figures[name] = BufferFigures(model, context, compute)
        why = check_breakdown(figures, logged_compute)
        if why:
            return BreakdownRead(None, why)
        return BreakdownRead(count_shared_compute_once(figures, logged_compute), "")
    except Exception as exc:
        return BreakdownRead(None, "reading the breakdown failed (%s: %s)" % (
            type(exc).__name__, exc))
