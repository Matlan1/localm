# SPDX-License-Identifier: AGPL-3.0-or-later
"""A llama.cpp context is created only while its device allocations fit the
video memory left on the card under the budget Windows offers it.

:func:`alloc_guard` wraps ``alloc_buffer`` of the one GPU device buffer type for
the duration of one ``llama_init_from_model`` call (``_api.llama_init_from_model``
opens it for every context it creates). A device allocation that would take the
creation past the room returns NULL, as an allocation the driver refused does:
llama.cpp then fails the creation (the KV cache, recurrent state, MoE cache
and compute buffers throw, which frees what the creation allocated so far; the
optional layer input device buffer is left out with a warning and the creation
goes on), the caller gets a NULL context and decides what comes next (a system
RAM KV cache, a smaller context, an error). Host
buffer types are never touched, so a KV cache in system RAM is created as
without the guard. The wrapper is removed when the block exits, also on an
exception, and is off outside ``llama_init_from_model``: a buffer a decode
reserves again later is allocated as without it.

The room is the free video memory of ``VramSizingMixin._free_vram_bytes`` (the
card's own free figure less what its idle budget leaves out, all processes
counted). Inside an operation that frees a context to create another
(:func:`replaces_context`) the creations are also judged against the figure
read just before the first free plus the bytes the freed contexts held
(:func:`note_free`), less what the operation has allocated; the larger of the
two figures is the room. That credit belongs to the operation
and is dropped when it ends, however it ends.

The layout of ``struct ggml_backend_buffer_type`` is the one
``_weight_pieces`` checks against upstream.
"""

from __future__ import annotations

import contextlib
import ctypes
import functools
import sys
import threading
from dataclasses import dataclass, field
from typing import Optional

from ._weight_pieces import _ALLOC_BUFFER, BufferType, _registry

# The last block's result, for the code that created the context.
last: Optional[GuardRead] = None

# Device bytes the last :func:`create_with_ram_retry` knowingly let be created
# outside video memory, 0 when it did not.
born_outside = 0

# Held by a thread while it creates a context under the guard or with the guard
# suspended, so two such creations never run at once.
_lock = threading.RLock()

# Open :func:`suspended` blocks of the thread holding _lock; the guard is off
# while any is open.
_suspended = 0


@dataclass
class GuardRead:
    """What one :func:`alloc_guard` block did.

    ``acted``: the wrapper was installed. ``why``: why it was not, "" when it was.
    ``room``: bytes of device allocations the creation may make, ``cap``/
    ``held``/``source``: the idle budget, the bytes the card holds beyond it and
    where the budget was read. ``basis``: how the room was found ("read now" or
    "read before the free").
    ``allocated``: bytes of device allocations that went through.
    ``refused``: ``(size, allocated before it)`` of each allocation returned as
    NULL. ``budget``/``usage``: this process's live Windows video memory budget
    and use at the end of the block, logged only.
    """
    acted: bool = False
    why: str = ""
    room: Optional[int] = None
    cap: Optional[int] = None
    held: Optional[int] = None
    source: str = ""
    basis: str = ""
    allocated: int = 0
    refused: list = field(default_factory=list)
    budget: Optional[int] = None
    usage: Optional[int] = None

    def message(self) -> str:
        """One line naming the first refused allocation and the figures it was
        judged against."""
        size, before = self.refused[0]
        mib = 1024 ** 2
        return ("a %d MiB video memory allocation was refused: %d MiB of the card's "
                "memory under the budget Windows offers it (%d MiB, %s) is free (%s) "
                "and %d MiB of this context was already allocated"
                % (size // mib, (self.room or 0) // mib, (self.cap or 0) // mib,
                   self.source, self.basis, before // mib))


@dataclass
class _Credit:
    """What one operation that replaces a context may count on: the free figure
    read before its first free (None until it frees one), the bytes the freed
    contexts held and what its creations have allocated."""
    free_before: Optional[int] = None
    released: int = 0
    allocated: int = 0


_state = threading.local()
# Device bytes each live context created under the guard allocated, by pointer.
_context_bytes: dict = {}


def replaces_context(fn):
    """Decorator for a function that frees a context in order to create
    another: the frees and creations inside it share one credit (see the module
    docstring), used by those creations only and dropped when the function
    returns or raises. A nested call shares the outer one."""
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        if getattr(_state, "credit", None) is not None:
            return fn(*args, **kwargs)
        _state.credit = _Credit()
        try:
            return fn(*args, **kwargs)
        finally:
            _state.credit = None
    return wrapper


def _pointer(ctx) -> Optional[int]:
    value = getattr(ctx, "value", ctx)
    return int(value) if isinstance(value, int) and value else None


@contextlib.contextmanager
def suspended():
    """Keep :func:`alloc_guard` off while active, for a context of a model
    loaded without allocating its weights (it allocates no device memory), or
    for a creation that goes on without the guard. Thread-safe: it waits for a
    guarded creation on another thread to end and holds back the next one, so
    the guard is off for the calling thread only."""
    global _suspended
    with _lock:
        _suspended += 1
        try:
            yield
        finally:
            _suspended -= 1


def _free_and_cap():
    """``(free, (cap, held, source) or None)``: the free video memory now
    (``VramSizingMixin._free_vram_bytes``) and the idle budget figures this
    thread's reading was lowered by, each None when not readable."""
    from ._sizing import VramSizingMixin
    free = VramSizingMixin._free_vram_bytes()
    return free, getattr(VramSizingMixin._idle_cap_thread, "note", None)


def note_free(ctx) -> None:
    """Record that the context *ctx*, created under the guard, is about to be
    freed. Inside :func:`replaces_context` the first free reads the free video
    memory (before it is released, while the system still counts it as this
    process's) and every one adds the device bytes the context held to the
    operation's credit. Outside one, and for a context this module did not see
    created, it only forgets the context: a free with no creation behind it
    leaves no credit. Never raises."""
    try:
        key = _pointer(ctx)
        held = _context_bytes.pop(key, None) if key is not None else None
        credit = getattr(_state, "credit", None)
        if held is None or credit is None or sys.platform != "win32":
            return
        if credit.free_before is None:
            credit.free_before, _cap = _free_and_cap()
        credit.released += int(held)
    except Exception as e:  # noqa: BLE001 - a free is never held up by the bookkeeping
        from localm.debuglog import logger
        logger.debug("video memory guard: a free was not recorded (%s)", type(e).__name__)


def _room():
    """``(room, cap_note, basis)`` for a creation now, or ``(None, None, why)``."""
    free, cap = _free_and_cap()
    if free is None:
        return None, None, "the free video memory is not readable"
    if cap is None:
        return None, None, "no idle video memory budget lowers the free figure"
    credit = getattr(_state, "credit", None)
    if credit is not None and credit.free_before is not None:
        credited = credit.free_before + credit.released - credit.allocated
        if credited > free:
            return credited, cap, "read before the free"
    return max(0, free), cap, "read now"


def _live_reading():
    """``(budget, usage)`` of this process's Windows video memory, or
    ``(None, None)``."""
    from localm.gpu_usage import process_vram_budget
    reading = process_vram_budget()
    return reading if reading is not None else (None, None)


@contextlib.contextmanager
def alloc_guard():
    """:func:`_guarded` with the creation lock held, so no other thread creates a
    context or opens :func:`suspended` while the allocator is wrapped."""
    with _lock, _guarded() as result:
        yield result


@contextlib.contextmanager
def _guarded():
    """Refuse device allocations past the room the card has while active.

    Yields a :class:`GuardRead`, kept as :data:`last`. Does nothing, and says
    why in ``why``, inside :func:`suspended`, off Windows, with no device
    registry, with other than one GPU device, with no idle budget lowering the
    free figure or no readable free figure, or when the buffer type is not the
    layout checked. Logs the live Windows video memory budget and use beside
    every decision at DEBUG, a refusal at INFO; those two figures decide
    nothing. Precondition: no other thread of this process allocates on a GPU
    buffer type while the block runs; the allocations of the block are not freed
    inside it (a context creation allocates its buffers once). Never raises from
    the patching itself; the wrapper is removed on every exit."""
    global last
    from localm.debuglog import logger
    from ._loader import GGML_DEV_TYPE_CPU
    result = GuardRead()
    last = result
    if _suspended:
        result.why = "suspended"
        yield result
        return
    if sys.platform != "win32":
        result.why = "not Windows"
        yield result
        return
    saved = None
    keep = []
    try:
        try:
            fns = _registry()
            if fns is None:
                result.why = "no device registry"
            else:
                devices = []
                for i in range(int(fns["ggml_backend_dev_count"]())):
                    dev = fns["ggml_backend_dev_get"](i)
                    if dev and fns["ggml_backend_dev_type"](dev) != GGML_DEV_TYPE_CPU:
                        devices.append(dev)
                if len(devices) != 1:
                    result.why = "%d GPU devices" % len(devices)
                else:
                    dev = devices[0]
                    buft = fns["ggml_backend_dev_buffer_type"](dev)
                    st = BufferType.from_address(buft) if buft else None
                    if st is None or st.device != dev or not st.iface.alloc_buffer:
                        result.why = "buffer type layout not recognised"
                    elif st.iface.alloc_buffer_n:
                        result.why = "the buffer type allocates through alloc_buffer_n"
                    else:
                        room, cap, basis = _room()
                        if room is None:
                            result.why = basis
                        else:
                            result.room, result.basis = room, basis
                            result.cap, result.held, result.source = cap
                            orig = _ALLOC_BUFFER(st.iface.alloc_buffer)

                            def _alloc(b, size, _orig=orig, _r=result):
                                if size and _r.allocated + size > _r.room:
                                    _r.refused.append((int(size), _r.allocated))
                                    return None
                                buf = _orig(b, size)
                                if size and buf:
                                    _r.allocated += int(size)
                                return buf
                            cb = _ALLOC_BUFFER(_alloc)
                            keep.append((cb, orig))
                            saved = (st, st.iface.alloc_buffer)
                            st.iface.alloc_buffer = ctypes.cast(cb, ctypes.c_void_p).value
                            result.acted = True
        except Exception as e:  # noqa: BLE001 - a context is created as without the guard
            logger.info("video memory guard: not applied (%s: %s)", type(e).__name__, e)
            result.why = "%s" % type(e).__name__
            if saved is not None:
                saved[0].iface.alloc_buffer = saved[1]
                saved = None
            result.acted = False
        yield result
    finally:
        if saved is not None:
            saved[0].iface.alloc_buffer = saved[1]
        _finish(result, logger)
        del keep


# Reasons the guard stays off on Windows with one GPU although it should act.
_DEFEATED = ("no device registry", "buffer type layout not recognised",
             "the buffer type allocates through alloc_buffer_n",
             "the free video memory is not readable",
             "no idle video memory budget lowers the free figure")
_warned: set = set()


def _finish(result: GuardRead, logger) -> None:
    """Log the decision with the live readings. Never raises."""
    try:
        if not result.acted:
            if result.why in _DEFEATED and result.why not in _warned:
                _warned.add(result.why)
                logger.warning("video memory guard: not applied on Windows (%s); a context "
                               "that does not fit video memory is created as without it",
                               result.why)
            else:
                logger.debug("video memory guard: off (%s)", result.why)
            return
        result.budget, result.usage = _live_reading()
        mib = 1024 ** 2

        def _m(v):
            return "n/a" if v is None else "%d MiB" % (v // mib)
        logger.debug("video memory guard: room %s (%s), allocated %s, refused %d; live "
                     "budget %s, this process uses %s", _m(result.room), result.basis,
                     _m(result.allocated), len(result.refused), _m(result.budget),
                     _m(result.usage))
        if result.refused:
            logger.info("gguf context: %s (live budget %s, this process uses %s)",
                        result.message(), _m(result.budget), _m(result.usage))
    except Exception as e:  # noqa: BLE001 - log-only bookkeeping
        logger.debug("video memory guard: result not logged (%s)", type(e).__name__)


def _last_read() -> Optional[GuardRead]:
    """The last guard block's result, None when none ran since it was cleared."""
    return last


def _locked(fn):
    """Decorator: run *fn* with the creation lock held."""
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        with _lock:
            return fn(*args, **kwargs)
    return wrapper


@_locked
def create_with_ram_retry(create, params, ram_holds_kv=None):
    """``(ctx, in_ram)``: ``create(params)``; when it returns NULL because the
    guard refused a device allocation, and the context asked for its KV cache in
    VRAM (``params.offload_kqv``), again with the KV cache in system RAM
    (``params.offload_kqv`` set False). When the last attempt is again NULL
    only because the guard refused another device buffer (the MoE cache's), it
    runs once more with the guard suspended, as without the guard, and a
    WARNING names the figures. *in_ram* is True when the KV cache is in system
    RAM. A NULL the guard did not cause (the driver itself returned NULL) is
    returned as it is and never retried. With *ram_holds_kv*, a callable asked
    before the KV cache is moved to system RAM, a False answer returns the
    refused NULL as it is. ``born_outside`` holds the bytes the guard refused of
    an attempt made again without it, else 0."""
    global last, born_outside
    born_outside = 0
    from localm.debuglog import logger
    last = None
    ctx = create(params)
    refusal = _last_read()
    if ctx or refusal is None or not refusal.refused:
        return ctx, False
    in_ram = not params.offload_kqv
    if params.offload_kqv and ram_holds_kv is not None and not ram_holds_kv():
        logger.info("gguf context: %s, and system RAM does not hold the KV cache",
                    refusal.message())
        return ctx, False
    if params.offload_kqv:
        logger.info("gguf context: creating it again with the KV cache in system RAM")
        params.offload_kqv = False
        in_ram = True
        last = None
        ctx = create(params)
        refusal = _last_read()
        if ctx or refusal is None or not refusal.refused:
            return ctx, in_ram
    logger.warning("gguf context: %s even with the KV cache in system RAM; creating it "
                   "without the video memory guard", refusal.message())
    born_outside = sum(size for size, _before in refusal.refused)
    with suspended():
        return create(params), in_ram


def note_created(ctx, result: GuardRead) -> None:
    """Remember the device bytes the context *ctx* allocated under *result*, for
    :func:`note_free`. Does nothing for a creation the guard did not act on. A
    creation that went on after a refusal (llama.cpp continues without its
    optional layer input device buffer) records the bytes it did allocate."""
    key = _pointer(ctx)
    if key is not None and result.acted:
        _context_bytes[key] = result.allocated
        credit = getattr(_state, "credit", None)
        if credit is not None:
            credit.allocated += result.allocated
