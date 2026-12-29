# SPDX-License-Identifier: AGPL-3.0-or-later
"""The prefetch of a memory-mapped model file in pieces, on Windows.

llama.cpp maps a model file and hands the whole file to one
``PrefetchVirtualMemory`` call (``llama_mmap``, llama-mmap.cpp). Windows then queues
the reads of the whole file at once, and every other program that needs that disk
waits until they are done. :func:`prefetch_in_pieces` makes llama.dll use
:func:`_prefetch` during one ``llama_model_load_from_file`` call: it asks for at most
:data:`PIECE_BYTES` per ``PrefetchVirtualMemory`` call, so other requests get their
turn in between.

llama.dll looks the function up with ``GetProcAddress``. During the block its import
of ``GetProcAddress`` points at :func:`_get_proc_address`, which answers for
``PrefetchVirtualMemory`` with :func:`_prefetch` and passes every other request to
the real function. The import is restored when the last open block ends.
"""

from __future__ import annotations

import contextlib
import ctypes
import struct
import sys
import threading
from dataclasses import dataclass
from typing import Callable, Iterator, Optional

PIECE_BYTES = 64 << 20
_NAME = b"PrefetchVirtualMemory"
_PAGE_READWRITE = 0x04


@dataclass
class PrefetchPieces:
    """What one :func:`prefetch_in_pieces` block did: whether the import was
    replaced and *why* not, and the calls, bytes and pieces of the prefetches made on
    its thread."""
    hooked: bool = False
    why: str = ""
    calls: int = 0
    bytes: int = 0
    pieces: int = 0


class _Range(ctypes.Structure):
    """``WIN32_MEMORY_RANGE_ENTRY``."""
    _fields_ = [("address", ctypes.c_void_p), ("size", ctypes.c_size_t)]


# Held while the import of a library is replaced or restored, and _open read.
_lock = threading.Lock()
# Open blocks by library handle: [count, slots of the import, what they held].
_open: dict = {}
# The record of the block the thread is in.
_current = threading.local()
# The callbacks native code was given. They stay alive: llama_prefetch keeps the
# address it was given first for the rest of the process.
_callbacks: Optional[tuple] = None
_kernel32 = None


def _load_kernel32():
    """A ``kernel32`` of this module's own, with the argument types it calls."""
    global _kernel32
    if _kernel32 is None:
        from ctypes import wintypes
        k = ctypes.WinDLL("kernel32", use_last_error=True)  # type: ignore[attr-defined]
        k.GetProcAddress.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        k.GetProcAddress.restype = ctypes.c_void_p
        k.PrefetchVirtualMemory.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p,
                                            wintypes.ULONG]
        k.PrefetchVirtualMemory.restype = wintypes.BOOL
        k.VirtualProtect.argtypes = [ctypes.c_void_p, ctypes.c_size_t, wintypes.DWORD,
                                     ctypes.POINTER(wintypes.DWORD)]
        k.VirtualProtect.restype = wintypes.BOOL
        _kernel32 = k
    return _kernel32


def split(ranges: list, piece: int = PIECE_BYTES) -> Iterator[list]:
    """The ``(address, size)`` *ranges* in order, in lists of at most *piece* bytes:
    a larger range is cut, smaller ones share a list. Empty ranges are left out."""
    batch: list = []
    room = piece
    for address, size in ranges:
        while size > 0:
            take = min(size, room)
            batch.append((address, take))
            address, size, room = address + take, size - take, room - take
            if not room:
                yield batch
                batch, room = [], piece
    if batch:
        yield batch


def _prefetch(process, count, entries, flags) -> int:
    """``PrefetchVirtualMemory`` piece by piece. Stops at the first piece Windows
    refuses and returns 0 with its error code, as the call for the whole would. When
    the pieces cannot be made, the ranges go to Windows as they came."""
    k = _load_kernel32()
    record = getattr(_current, "record", None)
    try:
        table = ctypes.cast(entries, ctypes.POINTER(_Range))
        ranges = [(table[i].address or 0, table[i].size) for i in range(count)]
        if record is not None:
            record.calls += 1
            record.bytes += sum(size for _, size in ranges)
        for batch in split(ranges):
            array = (_Range * len(batch))(*batch)
            if record is not None:
                record.pieces += 1
            if not k.PrefetchVirtualMemory(process, len(batch), ctypes.cast(array, ctypes.c_void_p),
                                           flags):
                return 0
        return 1
    except Exception as exc:
        from localm.debuglog import logger
        logger.warning("model file: prefetching in pieces failed (%s: %s); the whole file is "
                       "prefetched at once", type(exc).__name__, exc)
        return int(k.PrefetchVirtualMemory(process, count, entries, flags))


def _get_proc_address(module, name):
    """``GetProcAddress`` with :func:`_prefetch` for ``PrefetchVirtualMemory``. *name*
    is an address, or an ordinal below 65536."""
    k = _load_kernel32()
    address = k.GetProcAddress(module, name)
    if address and name and name > 0xFFFF and ctypes.string_at(name) == _NAME:
        return _addresses()[1]
    return address


def _addresses() -> tuple:
    """The addresses of the two callbacks: ``(GetProcAddress, PrefetchVirtualMemory)``."""
    global _callbacks
    if _callbacks is None:
        proc_address = ctypes.WINFUNCTYPE(  # type: ignore[attr-defined]
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, use_last_error=True)
        prefetch = ctypes.WINFUNCTYPE(  # type: ignore[attr-defined]
            ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_ulong,
            use_last_error=True)
        _callbacks = (proc_address(_get_proc_address), prefetch(_prefetch))
    return tuple(ctypes.cast(c, ctypes.c_void_p).value for c in _callbacks)


def import_slots(base: int, name: bytes = b"GetProcAddress") -> list[int]:
    """The addresses in the loaded 64-bit PE image at *base* that hold the imported
    function *name*; empty when it does not import it by name."""
    def read(fmt: str, at: int) -> int:
        return struct.unpack(fmt, ctypes.string_at(base + at, struct.calcsize(fmt)))[0]

    pe = read("<I", 0x3C)
    if read("<H", 0) != 0x5A4D or read("<I", pe) != 0x4550 or read("<H", pe + 24) != 0x20B:
        return []
    entry, slots = read("<I", pe + 24 + 112 + 8), []
    while entry and read("<I", entry + 12):
        names, addresses = read("<I", entry), read("<I", entry + 16)
        index = 0
        while names:
            hint = read("<Q", names + 8 * index)
            if not hint:
                break
            if not hint >> 63 and ctypes.string_at(base + hint + 2) == name:
                slots.append(base + addresses + 8 * index)
            index += 1
        entry += 20
    return slots


def _write_slot(slot: int, address: int) -> None:
    """Put *address* into the import *slot*; OSError when Windows does not allow it."""
    from ctypes import wintypes
    k = _load_kernel32()
    before = wintypes.DWORD()
    if not k.VirtualProtect(slot, 8, _PAGE_READWRITE, ctypes.byref(before)):
        raise OSError(f"VirtualProtect failed (error {ctypes.get_last_error()})")  # type: ignore[attr-defined]
    try:
        ctypes.c_uint64.from_address(slot).value = address
    finally:
        k.VirtualProtect(slot, 8, before.value, ctypes.byref(before))


def _enter(base: int) -> str:
    """Point the import of the library at *base* at :func:`_get_proc_address`, or
    count one more open block for it. Returns why it could not, "" when it did."""
    with _lock:
        if base in _open:
            _open[base][0] += 1
            return ""
        try:
            slots = import_slots(base)
            if not slots:
                return "the library does not import GetProcAddress"
            held = [ctypes.c_uint64.from_address(s).value for s in slots]
            replacement = _addresses()[0]
            done: list = []
            try:
                for slot in slots:
                    _write_slot(slot, replacement)
                    done.append(slot)
            except OSError:
                for slot, address in zip(done, held, strict=False):
                    _write_slot(slot, address)
                raise
        except (OSError, ValueError, struct.error) as exc:
            return f"{type(exc).__name__}: {exc}"
        _open[base] = [1, slots, held]
        return ""


def _leave(base: int) -> None:
    """End one block for the library at *base*; the last one restores its import."""
    with _lock:
        entry = _open[base]
        entry[0] -= 1
        if entry[0]:
            return
        del _open[base]
        for slot, address in zip(entry[1], entry[2], strict=True):
            try:
                _write_slot(slot, address)
            except OSError as exc:
                from localm.debuglog import logger
                logger.warning("model file: the import of GetProcAddress was not restored (%s); "
                               "later prefetches are made in pieces too", exc)


@contextlib.contextmanager
def prefetch_in_pieces(handle: int, was_mapped: Callable[[], bool],
                       left_out: Callable[[], str] = str) -> Iterator[PrefetchPieces]:
    """While the block runs, prefetches of the llama library with the module *handle*
    are made in pieces. Yields the record of what happened on this thread.

    When the block ends without an exception and none was made in pieces although
    *was_mapped* says the model file was mapped, a WARNING says so; a debug line
    instead when *left_out* names the reason for which llama.cpp prefetches nothing in
    this load ("" for none). Neither callable may raise. Does nothing off Windows."""
    record = PrefetchPieces()
    if sys.platform != "win32":
        record.why = "not Windows"
        yield record
        return
    record.why = _enter(handle)
    record.hooked = not record.why
    outer = getattr(_current, "record", None)
    _current.record = record
    try:
        yield record
    finally:
        _current.record = outer
        if record.hooked:
            _leave(handle)
    from localm.debuglog import logger
    if record.calls:
        logger.debug("model file: %d MiB prefetched in %d piece(s)", record.bytes >> 20,
                     record.pieces)
    elif was_mapped():
        reason = left_out() if record.hooked else ""
        if reason:
            logger.debug("model file: mapped; llama.cpp prefetches nothing: %s", reason)
            return
        logger.warning("model file: the file was mapped but not prefetched in pieces (%s); other "
                       "programs that need the same disk may wait while it is read",
                       record.why or "llama.cpp did not ask for the prefetch function")
