# SPDX-License-Identifier: AGPL-3.0-or-later
"""Continuous batching for one loaded GGUF model: several text replies decode
together, one KV sequence each, in a single ``llama_decode`` per step.

:class:`SlotScheduler` owns ``n_slots`` sequences of one context whose KV cache
is unified (``kv_unified``), so all sequences draw on the same ``n_ctx`` cells.
One scheduler thread makes every native call. A caller :meth:`~SlotScheduler.submit`\\ s
a prompt with its own sampler and reads token ids from the returned
:class:`SlotStream`.

Each step builds one batch: the pending token of every decoding slot, then
prompt chunks of prefilling slots until ``n_batch`` tokens. After the decode,
every slot whose last row was computed samples its next token with its own
sampler (so a grammar applies to its own sequence only).

Admission reserves ``prompt + budget + RESERVE_PAD`` cells per request
(``prompt + UNLIMITED_STEP + RESERVE_PAD`` for a reply with no budget, extended
as it runs), never more than the context ceiling. A budgeted request admitted
while no reply runs reserves ``prompt + UNLIMITED_STEP + RESERVE_PAD`` instead
when ``ops.step_reserve`` says only that keeps the KV cache in VRAM; it is
promised its whole reservation and extended as it runs. A request that does not
fit first takes the cells idle slots keep for prefix reuse (least recently used
first), then a bigger context, and otherwise waits, FIFO, while the other
replies run; it also waits while it would take cells promised to a running
reply below the ceiling. Growing the context with replies in flight re-decodes
their cached tokens into the new context, and only happens when the VRAM check
says the bigger cache fits on the GPU, except to extend a promised reply: that
grows with the KV cache in system RAM when VRAM is short, and then to the
whole promise at once. A reply with no budget that needs more cells while
other replies hold or are promised them pauses until one of those ends; it ends
with "length" only when every other running reply is paused the same way. A
promised reply never pauses.

While one native decode runs for ``STEP_BEAT_S`` or longer, a second thread
repeats the last status to every cancelled reply and, for a decode that carries
prompt tokens or rebuilds the cache, to every reply that already produced a
token, for at most ``HEAVY_BEAT_LIMIT_S`` (``LIGHT_BEAT_LIMIT_S`` for any other
decode) per native call.

Lock order: the model's ``LlamaCpp._gen_lock`` (``ops.lock()``) is taken
before ``SlotScheduler._cond``, never after. See
test_exclusive_section_waits_for_active_slots_without_deadlock.
"""
from __future__ import annotations

import collections
import contextlib
import ctypes
import itertools
import queue
import threading
import time
from typing import Any, Callable, Iterator, Optional

from localm.inference.backends.base import WAITING_FOR_MODEL_STATUS, ContextCapacityExceededError
from localm.inference.protocol import WARN_STATUS_CODES as _WARN_STATUS_CODES

from ._vulkan_copy import MIN_BATCH_TOKENS

GENERATING_STATUS = "Generating response..."
PROCESSING_STATUS = "Processing prompt..."
UNLOADED_MESSAGE = "Model was unloaded during generation - request aborted."

RESERVE_PAD = 64          # cells reserved past prompt + budget
UNLIMITED_STEP = 512      # cells a reply with no budget reserves at a time
WAIT_HEARTBEAT_S = 5.0    # a waiting request receives its status this often
POLL_S = 0.25             # how often a reader blocked on its stream polls stop
BATCH_CAP = 2048          # most tokens one decode carries
STEP_BEAT_S = 1.0         # a native decode this long starts sending progress
HEAVY_BEAT_LIMIT_S = 900.0  # progress stops once a prompt-carrying decode runs this long
LIGHT_BEAT_LIMIT_S = 120.0  # same, for a decode of generated tokens only

# (token, position, sequence id, wants logits)
Entry = tuple[int, int, int, bool]


class ExclusiveCancelled(Exception):
    """Raised by :meth:`SlotScheduler.exclusive` when its stop check fired
    before the section was taken."""


class _Status:
    __slots__ = ("text",)

    def __init__(self, text: str) -> None:
        self.text = text


class _Heartbeat:
    __slots__ = ()


_HEARTBEAT = _Heartbeat()


class _End:
    __slots__ = ("reason", "error")

    def __init__(self, reason: str, error: Optional[BaseException] = None) -> None:
        self.reason = reason
        self.error = error


class SlotStream:
    """One submitted reply, iterated for its token ids.

    ``finish_reason`` is "stop" (end of generation, a cancel, or a stop the
    caller requested) or "length" (the budget or the context ran out) once
    iteration ends. Iteration raises the exception that ended the reply when
    one did. Status texts reach *on_status* on the iterating thread; the
    waiting status repeats every ``WAIT_HEARTBEAT_S`` while the request waits,
    and the last status that is not a warning (``protocol.WARN_STATUS_CODES``;
    ``PROCESSING_STATUS`` before any) repeats while the
    scheduler rebuilds the cache, while the reply waits for cells, and while a
    long native decode runs (see the module docstring).

    :meth:`close` cancels the reply; it is idempotent and safe from any
    thread. While blocked waiting for an item, the iterator polls
    *stop_requested* every ``POLL_S`` seconds and closes itself once it
    returns True."""

    def __init__(self, scheduler: SlotScheduler, prompt: list[int], budget: int,
                 sampler: Any, reserve: int,
                 on_status: Optional[Callable[[str], None]],
                 stop_requested: Optional[Callable[[], bool]],
                 scorer: Any = None) -> None:
        self.prompt = prompt
        self.budget = budget
        self.sampler = sampler
        self.scorer = scorer
        self.reserve = reserve
        self.finish_reason = "stop"
        self.timed = False
        self.cancelled = threading.Event()
        self.waiting_heard_at: Optional[float] = None
        self._scheduler = scheduler
        self._items: queue.SimpleQueue[Any] = queue.SimpleQueue()
        self._on_status = on_status
        self._stop_requested = stop_requested
        self._finished = False
        self._last_status: Optional[str] = None

    def _put(self, item: Any) -> None:
        self._items.put(item)

    def __iter__(self) -> SlotStream:
        return self

    def __next__(self) -> int:
        if self._finished:
            raise StopIteration
        while True:
            try:
                item = self._items.get(timeout=POLL_S)
            except queue.Empty:
                if (not self.cancelled.is_set() and self._stop_requested is not None
                        and self._stop_requested()):
                    self.close()
                continue
            if isinstance(item, int):
                return item
            if isinstance(item, _Status):
                if getattr(item.text, "code", None) not in _WARN_STATUS_CODES:
                    self._last_status = item.text
                if self._on_status is not None:
                    self._on_status(item.text)
                continue
            if isinstance(item, _Heartbeat):
                if self._on_status is not None:
                    self._on_status(self._last_status or PROCESSING_STATUS)
                continue
            self._finished = True
            self.finish_reason = item.reason
            if item.error is not None:
                raise item.error
            raise StopIteration

    def close(self) -> None:
        if not self.cancelled.is_set():
            self.cancelled.set()
            self._scheduler.wake()


class _Slot:
    """One KV sequence and the reply it is serving, if any."""

    def __init__(self, seq: int) -> None:
        self.seq = seq
        self.kv: list[int] = []           # tokens in the KV cache at positions 0..len-1
        self.stream: Optional[SlotStream] = None
        self.todo: list[int] = []         # prompt tokens still to prefill
        self.pending: Optional[int] = None  # emitted token not yet decoded
        self.generated = 0
        self.reserve = 0
        self.promise = 0                  # the stream's whole reservation when admitted with less, else 0
        self.first = False                # the next sample is the reply's first
        self.extend = False               # needs more reserved cells before its next decode
        self.room_wait = False            # paused until another reply frees cells
        self.room_seen: Optional[tuple[int, int]] = None  # (others' cells, capacity) at the last try
        self.short_want = 0               # context size a refused growth wanted, 0 for none
        self.order = 0                    # admission order
        self.last_used = 0.0
        self.prompt_len = 0               # tokens in the last prompt this slot prefilled
        self.progress_at = 0.0            # monotonic time of the last prompt-progress status
        self.rate_ok = False              # the reply's decode rate is reported when it ends
        self.rate_steps = 0               # decode steps it ran alone
        self.rate_s = 0.0                 # their native seconds
        self.rate_depth = 0               # the sum of the cache's cells at them
        self.checkpoints: list[Any] = []  # state checkpoints of this sequence, newest last
        self.ck_at = -1                   # cache length at which to take the next one, -1 for none


_WAIT = object()

# Tokens before the end of a prompt where a state checkpoint is taken, so a
# next prompt that re-renders the end of this one still finds it.
CHECKPOINT_TAIL = 4
# State checkpoints kept per sequence, newest last.
CHECKPOINTS_MAX = 3


class SlotScheduler:
    """Decodes the replies of up to ``n_slots`` requests together.

    *ops* is the native seam (:class:`LlamaSlotOps` for a loaded model):
    ``lock()``, ``stopped()``, ``capacity()``, ``max_capacity()``,
    ``ceiling_by_memory()``,
    ``target_ctx(n)``, ``vram_fit(n)``, ``ram_refusal(n, offload_kqv)``,
    ``recreate(n, offload_kqv)``,
    ``rightsize(need, others)``, ``step_reserve(need, step, others)``,
    ``note_decode(steps, seconds, depth)``,
    ``engine_copies()``, ``n_batch()``, ``decode(entries)`` and ``decode(entries, stop)``,
    ``sample(sampler, row)``,
    ``is_eog(tok)``, ``seq_rm(seq, p0, p1)``, ``clear_memory()``,
    ``checkpoints_wanted()``, ``state_get(seq)``, ``state_set(seq, data)``,
    ``state_copy_limit()``, ``state_get_all(seq, limit)``, ``state_set_all(seq, data)``,
    ``free_sampler(sampler)``, ``stderr_scope()``, and, for a reply submitted
    with a scorer, ``score(scorer, row, tok)``.

    A reply submitted with ``timed`` that ran alone for its whole decode and
    ended without an error reports its decode steps, their native seconds
    (*timer*) and the mean count of cells the cache held at them, every
    sequence's, to ``note_decode``.

    Not reentrant from the scheduler thread. Thread-safe otherwise."""

    def __init__(self, ops: Any, n_slots: int, *,
                 clock: Callable[[], float] = time.monotonic,
                 timer: Callable[[], float] = time.perf_counter) -> None:
        if n_slots < 1:
            raise ValueError("n_slots must be at least 1")
        self._ops = ops
        self._slots = [_Slot(i) for i in range(n_slots)]
        self._queue: collections.deque[SlotStream] = collections.deque()
        # Lock order: ops.lock() (LlamaCpp._gen_lock) before _cond, never after.
        self._cond = threading.Condition()
        self._thread: Optional[threading.Thread] = None
        self._closed = False
        self._exclusive_waiting = 0
        self._exclusive_held = False
        self._dirty = True      # the KV cache may hold tokens no slot records
        self._touched = False   # a slot decoded since the last exclusive section
        self._clock = clock
        self._timer = timer
        self._admissions = itertools.count()
        self._in_scope = False  # the scheduler thread is inside its stderr scope
        self._native: tuple[Optional[float], bool] = (None, False)
        self._beat_stop = threading.Event()

    @property
    def n_slots(self) -> int:
        return len(self._slots)

    # ------------------------------------------------------------------ #
    #  Caller side                                                         #
    # ------------------------------------------------------------------ #

    def submit(self, prompt: list[int], budget: int, sampler: Any, *,
               on_status: Optional[Callable[[str], None]] = None,
               stop_requested: Optional[Callable[[], bool]] = None,
               scorer: Any = None, timed: bool = False) -> SlotStream:
        """Queue a reply to *prompt* of at most *budget* tokens (<= 0 for no
        budget), sampled with *sampler*. With *scorer* (a
        ``LogprobScorer``) every token the stream yields is the scorer's
        ``ScoredToken`` for it. With *timed* the reply's decode rate is
        reported to ``ops.note_decode`` (see the class docstring). The
        scheduler owns *sampler* and *scorer* once
        this returns and frees them when the reply ends; when this raises, the
        caller still owns them. Raises RuntimeError once the scheduler is
        closed."""
        if not prompt:
            raise ValueError("prompt must not be empty")
        reserve = len(prompt) + (budget if budget > 0 else UNLIMITED_STEP) + RESERVE_PAD
        ceiling = self._ops.max_capacity()
        if ceiling:
            reserve = min(reserve, ceiling)
        stream = SlotStream(self, list(prompt), budget, sampler, reserve,
                            on_status, stop_requested, scorer)
        stream.timed = timed
        # Open native stderr scopes start redacting when this reply's mode withholds content.
        from localm.debuglog import refresh_native_content_gate
        refresh_native_content_gate()
        with self._cond:
            if self._closed:
                raise RuntimeError(UNLOADED_MESSAGE)
            self._queue.append(stream)
            if self._thread is None:
                self._thread = threading.Thread(
                    target=self._run, name="localm-gguf-slots", daemon=True)
                self._thread.start()
                threading.Thread(target=self._beat, name="localm-gguf-slots-beat",
                                 daemon=True).start()
            self._cond.notify_all()
        return stream

    def wake(self) -> None:
        with self._cond:
            self._cond.notify_all()

    def counts(self) -> tuple[int, int]:
        """(replies decoding or prefilling, replies waiting)."""
        with self._cond:
            return (sum(1 for s in self._slots if s.stream is not None),
                    len(self._queue))

    @contextlib.contextmanager
    def exclusive(self, on_wait: Optional[Callable[[], None]] = None,
                  stop_requested: Optional[Callable[[], bool]] = None) -> Iterator[None]:
        """Hold the model alone: admits nothing new, waits until every active
        reply has ended and the scheduler thread has left its stderr scope,
        empties the KV cache when a slot used it since the last
        exclusive section, and on exit marks the cache as holding tokens no slot
        records. While it waits, *on_wait* is called at once and then every
        ``WAIT_HEARTBEAT_S`` seconds. *stop_requested*, when given, is polled
        every ``POLL_S`` seconds on the calling thread, before the section is
        taken and while waiting for it; once it returns True the call raises
        :class:`ExclusiveCancelled` without entering the section. Raises
        RuntimeError once the scheduler is closed. Neither callback runs while
        the scheduler's lock is held."""
        with self._cond:
            if self._closed:
                raise RuntimeError(UNLOADED_MESSAGE)
            self._exclusive_waiting += 1
        try:
            last_beat = None
            while True:
                if stop_requested is not None and stop_requested():
                    raise ExclusiveCancelled()
                with self._cond:
                    if self._closed:
                        self._cond.notify_all()
                        raise RuntimeError(UNLOADED_MESSAGE)
                    if not (self._exclusive_held or self._busy() or self._in_scope):
                        self._exclusive_held = True
                        break
                now = time.monotonic()
                if on_wait is not None and (last_beat is None
                                            or now - last_beat >= WAIT_HEARTBEAT_S):
                    on_wait()
                    last_beat = now
                with self._cond:
                    if self._exclusive_held or self._busy() or self._in_scope:
                        self._cond.wait(WAIT_HEARTBEAT_S if stop_requested is None else POLL_S)
        finally:
            with self._cond:
                self._exclusive_waiting -= 1
                self._cond.notify_all()
        try:
            with self._ops.lock():
                if self._touched:
                    self._ops.clear_memory()
                    self._touched = False
                for slot in self._slots:
                    slot.kv = []
            yield
        finally:
            with self._cond:
                self._exclusive_held = False
                self._dirty = True
                self._cond.notify_all()

    def close(self, timeout: float = 10.0) -> None:
        """Stop the scheduler: every queued and active reply ends with a
        RuntimeError. Waits up to *timeout* seconds for the scheduler thread,
        which frees the samplers it owns."""
        with self._cond:
            self._closed = True
            self._cond.notify_all()
            thread = self._thread
        self._beat_stop.set()
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout)
        if thread is None or not thread.is_alive():
            self._abort(RuntimeError(UNLOADED_MESSAGE))

    # ------------------------------------------------------------------ #
    #  Scheduler thread                                                    #
    # ------------------------------------------------------------------ #

    def _busy(self) -> bool:
        return any(s.stream is not None for s in self._slots)

    def _admitting(self) -> bool:
        return not (self._exclusive_waiting or self._exclusive_held)

    def _has_work(self) -> bool:
        return self._busy() or (bool(self._queue) and self._admitting())

    def _run(self) -> None:
        from localm.debuglog import logger
        try:
            running = True
            while running:
                with self._cond:
                    while not self._closed and not self._has_work():
                        self._reap_queued()
                        self._heartbeat_queued()
                        self._cond.wait(WAIT_HEARTBEAT_S if self._queue else None)
                    if self._closed:
                        break
                    self._in_scope = True
                try:
                    with self._ops.stderr_scope():
                        while True:
                            with self._cond:
                                if self._closed or not self._has_work():
                                    break
                            if not self._step():
                                running = False
                                break
                finally:
                    with self._cond:
                        self._in_scope = False
                        self._cond.notify_all()
        except BaseException as exc:
            logger.exception("gguf slots: scheduler failed")
            self._abort(exc)
            return
        self._abort(RuntimeError(UNLOADED_MESSAGE))

    def _abort(self, error: BaseException) -> None:
        """End every active and queued reply with *error*, freeing their
        samplers."""
        with self._cond:
            self._closed = True
            queued = list(self._queue)
            self._queue.clear()
            active = [s for s in self._slots if s.stream is not None]
            self._cond.notify_all()
        self._beat_stop.set()
        for slot in active:
            self._end(slot, "error", error, drop=False)
        for stream in queued:
            self._release(stream, _End("error", error))

    def _step(self) -> bool:
        """One scheduling step. False when the scheduler must stop."""
        with self._ops.lock():
            if self._ops.stopped():
                return False
            self._reap()
            self._extend_pending()
            with self._cond:
                admitting = self._admitting() and not any(
                    s.room_wait for s in self._slots if s.stream is not None)
                if not admitting:
                    self._heartbeat_queued()
            if admitting:
                self._admit()
            plan = self._compose()
            if not plan:
                return True
            self._touched = True
            entries = [e for part in plan.values() for e in part[0]]
            solo = self._solo()
            depth = sum(len(s.kv) for s in self._slots) if solo is not None else 0
            t0 = self._timer() if solo is not None else 0.0
            heavy = len(entries) > len(plan)
            stop = self._all_cancelled(plan) if heavy else None
            rc = self._decode(entries, heavy, stop)
            if rc != 0 and stop is not None and stop():
                self._end_stopped(plan)
            elif rc == 0:
                offset = 0
                rows = {}
                for seq, (part, row) in plan.items():
                    if row is not None:
                        rows[seq] = offset + row
                    offset += len(part)
                self._commit(plan)
                self._sample(rows)
                if solo is not None and solo.stream is not None:
                    solo.rate_steps += 1
                    solo.rate_s += self._timer() - t0
                    solo.rate_depth += depth
            else:
                self._isolate(plan, rc)
        return True

    def _solo(self) -> Optional[_Slot]:
        """The one active slot when this step decodes only its pending token
        and the slot is timed, else None. With several active replies none of
        them is timed from then on."""
        active = [s for s in self._slots if s.stream is not None]
        if len(active) > 1:
            for slot in active:
                slot.rate_ok = False
            return None
        if not active:
            return None
        slot = active[0]
        if slot.pending is None or slot.room_wait or not slot.rate_ok:
            return None
        return slot

    def _decode(self, entries: list[Entry], heavy: bool,
                stop: Optional[Callable[[], bool]] = None) -> int:
        """``ops.decode(entries)``, recorded for :meth:`_beat`. *heavy* marks a
        decode that carries prompt or cached tokens. With *stop*, the decode
        is ``ops.decode(entries, stop)``, which ends early once *stop* returns
        True."""
        self._native = (time.monotonic(), heavy)
        try:
            if stop is None:
                return self._ops.decode(entries)
            return self._ops.decode(entries, stop)
        finally:
            self._native = (None, False)

    def _all_cancelled(self, plan: dict) -> Callable[[], bool]:
        """A check that is True once every reply with a part in *plan* is
        cancelled."""
        streams = [self._slots[seq].stream for seq in plan]
        return lambda: all(s is None or s.cancelled.is_set() for s in streams)

    def _end_stopped(self, plan: dict) -> None:
        """End every reply of *plan*, whose decode stopped because all of them
        were cancelled, and drop their caches."""
        from localm.debuglog import logger
        logger.info("gguf slots: a prompt decode of %d cancelled repl%s stopped early",
                    len(plan), "y" if len(plan) == 1 else "ies")
        for seq in plan:
            slot = self._slots[seq]
            slot.rate_ok = False
            self._end(slot, "stop", drop=True)

    def _beat(self) -> None:
        """Beat thread: every ``STEP_BEAT_S`` while one native decode has run
        that long and less than its limit, repeat the last status to the
        replies that are cancelled and, during a heavy decode, to the replies
        that already produced a token. Returns once the scheduler closes."""
        while not self._beat_stop.wait(STEP_BEAT_S):
            since, heavy = self._native
            if since is None:
                continue
            elapsed = time.monotonic() - since
            limit = HEAVY_BEAT_LIMIT_S if heavy else LIGHT_BEAT_LIMIT_S
            if elapsed < STEP_BEAT_S or elapsed >= limit:
                continue
            with self._cond:
                targets = [s.stream for s in self._slots if s.stream is not None
                           and (s.stream.cancelled.is_set() or (heavy and not s.first))]
                targets.extend(q for q in self._queue if q.cancelled.is_set())
            for stream in targets:
                stream._put(_HEARTBEAT)

    # -- admission ------------------------------------------------------- #

    def _reap(self) -> None:
        for slot in self._slots:
            if slot.stream is not None and slot.stream.cancelled.is_set():
                self._end(slot, "stop")
        with self._cond:
            self._reap_queued()

    def _reap_queued(self) -> None:
        """End the queued replies that were cancelled. Caller holds _cond."""
        gone = [s for s in self._queue if s.cancelled.is_set()]
        for stream in gone:
            self._queue.remove(stream)
            self._release(stream, _End("stop"))

    def _heartbeat_queued(self) -> None:
        now = self._clock()
        for stream in self._queue:
            heard = stream.waiting_heard_at
            if heard is None or now - heard >= WAIT_HEARTBEAT_S:
                stream.waiting_heard_at = now
                stream._put(_Status(WAITING_FOR_MODEL_STATUS))

    def _admit(self) -> None:
        if self._dirty:
            self._ops.clear_memory()
            for slot in self._slots:
                slot.kv = []
            self._dirty = False
            self._touched = True
        while True:
            with self._cond:
                if not self._queue:
                    return
                stream = self._queue[0]
            free = [s for s in self._slots if s.stream is None]
            if not free:
                with self._cond:
                    self._heartbeat_queued()
                return
            slot = self._pick(free, stream.prompt)
            need = stream.reserve
            if all(s.stream is None for s in self._slots):
                need = self._step_need(stream, slot)
                self._rightsize(need, slot, stream.prompt)
            fit = self._fit(need, slot, stream.reserve)
            if fit is _WAIT:
                with self._cond:
                    self._heartbeat_queued()
                return
            with self._cond:
                if not self._admitting():
                    self._heartbeat_queued()
                    return
                self._queue.popleft()
                if not isinstance(fit, BaseException):
                    slot.stream = stream
            if isinstance(fit, BaseException):
                self._release(stream, _End("error", fit))
                continue
            self._assign(slot, stream, need)
            self._announce_kv_ram()

    def _announce_kv_ram(self) -> None:
        """Put ``protocol.kv_in_ram_status`` on every running reply when a
        recreate since the last call moved the KV cache from VRAM to system
        RAM (``ops.take_kv_ram_notice``)."""
        tokens = self._ops.take_kv_ram_notice()
        if tokens is None:
            return
        from localm.inference import protocol
        status = _Status(protocol.kv_in_ram_status(tokens))
        for slot in self._slots:
            if slot.stream is not None:
                slot.stream._put(status)

    def _step_need(self, stream: SlotStream, slot: _Slot) -> int:
        """The cells a budgeted *stream* reserves at admission while no reply
        runs: ``ops.step_reserve`` of its whole reservation and
        ``prompt + UNLIMITED_STEP + RESERVE_PAD``. A raising call answers the
        whole reservation, logged at INFO."""
        step = len(stream.prompt) + UNLIMITED_STEP + RESERVE_PAD
        if stream.budget <= 0 or step >= stream.reserve:
            return stream.reserve
        others = sum(len(s.kv) for s in self._slots if s is not slot)
        try:
            need = int(self._ops.step_reserve(stream.reserve, step, others))
        except Exception as exc:
            from localm.debuglog import logger
            logger.info("gguf slots: reserving the whole reply, the VRAM check raised %s",
                        type(exc).__name__)
            return stream.reserve
        return need if step <= need <= stream.reserve else stream.reserve

    def _pick(self, free: list[_Slot], prompt: list[int]) -> _Slot:
        """The free slot whose cache shares the longest prefix with *prompt*,
        counting a shared prefix only when it covers at least half of the last
        prompt that slot prefilled (of its cache, when it has none recorded);
        among equals an empty slot, then the least recently used. A request
        that shares only a little of a long prompt (a short side request
        beside a conversation) so goes to another slot and leaves that cache
        whole, while a follow-up turn, which shares all of its previous prompt,
        keeps its slot."""
        best = None
        best_key = None
        for slot in free:
            prefix = _common_prefix_len(slot.kv, prompt)
            if prefix * 2 < (slot.prompt_len or len(slot.kv)):
                prefix = 0
            key = (prefix, 1 if not slot.kv else 0, -slot.last_used)
            if best_key is None or key > best_key:
                best, best_key = slot, key
        assert best is not None
        return best

    def _committed(self) -> int:
        return sum(s.reserve for s in self._slots if s.stream is not None)

    def _owed(self, but: Optional[_Slot] = None) -> int:
        """Cells promised to running replies (except *but*) beyond their
        reservations."""
        return sum(max(0, s.promise - s.reserve) for s in self._slots
                   if s.stream is not None and s is not but)

    def _fit(self, need: int, slot: _Slot, whole: Optional[int] = None) -> Any:
        """True when *need* cells fit beside the active replies (after dropping
        idle caches or growing the context), ``_WAIT`` when the request has to
        wait for active replies, or the exception a failed growth raised. With
        no active reply, a growth system RAM cannot hold is refused before any
        cache is dropped. When
        *whole* (the request's whole reservation) is more than *need*, a growth
        whose context cannot be created with the KV cache in VRAM is retried
        with it in system RAM, sized for *whole*."""
        cap = self._ops.capacity()
        committed = self._committed()
        owed = self._owed()
        ceiling = self._ops.max_capacity()
        if owed and ceiling and committed + owed + need > ceiling:
            return _WAIT
        idle = [s for s in self._slots
                if s.stream is None and s is not slot and s.kv]
        if committed + need + sum(len(s.kv) for s in idle) <= cap:
            return True
        if committed + need <= cap:
            for other in sorted(idle, key=lambda s: s.last_used):
                self._drop_cache(other)
                if committed + need + sum(len(s.kv) for s in idle) <= cap:
                    break
            return True
        total = committed + need
        target = self._ops.target_ctx(total)
        if target < total:
            return _WAIT
        busy = committed > 0
        decision = self._ops.vram_fit(target)
        if busy and (decision is False or not self._ram_fits(target, True)):
            return _WAIT
        if not busy and not self._ram_fits(target, decision is not False, 0):
            return self._ops.ram_refusal(target, decision is not False)
        ram_target = None
        if whole is not None and whole > need and decision is not False:
            ram_target = self._ops.target_ctx(committed + whole)
        try:
            self._grow(target, decision is not False, ram_target)
        except Exception as exc:
            return exc
        return True

    def _rightsize(self, need: int, slot: _Slot, prompt: list[int]) -> None:
        """Recreate the context per ``ops.rightsize`` before *slot* takes a
        request of *need* cells for *prompt*, while no reply is active. The
        other slots' caches, which the plan counts, and the part of *slot*'s
        cache that *prompt* shares are put into the new context again (see
        ``_copy_caches`` and ``_restore_caches``); a cache that cannot be put
        back is dropped. A context that cannot be created
        with the KV cache in VRAM is created with it in system RAM; when that
        fails too, the caches are put into the context of the previous size
        when ``ops.recreate`` kept one, else the model has no context and
        ``_fit`` grows a new one."""
        from localm.debuglog import logger
        others = sum(len(s.kv) for s in self._slots if s is not slot)
        try:
            plan = self._ops.rightsize(need, others)
        except Exception as exc:
            logger.info("gguf slots: keeping the live context, the VRAM check raised %s",
                        type(exc).__name__)
            return
        if plan is None:
            return
        target, offload_kqv = plan
        shared = min(_common_prefix_len(slot.kv, prompt), len(prompt) - 1)
        kept = [(s, list(s.kv) if s is not slot else list(s.kv[:max(0, shared)]))
                for s in self._slots]
        copies = self._copy_caches(kept)
        for other in self._slots:
            other.kv = []
        self._touched = True
        try:
            self._ops.recreate(target, offload_kqv)
        except Exception as exc:
            logger.info("gguf slots: a %d-token context (KV cache in %s) could not be "
                        "created: %s", target, "VRAM" if offload_kqv else "system RAM", exc)
            recreated = False
            if offload_kqv:
                try:
                    self._ops.recreate(target, False)
                    recreated = True
                except Exception as exc:
                    logger.info("gguf slots: a %d-token context with the KV cache in system "
                                "RAM could not be created either: %s", target, exc)
            if not recreated and not self._ops.capacity():
                return
        self._restore_caches(kept, copies)

    def _copy_caches(self, kept: list[tuple[_Slot, list[int]]]) -> dict[int, Any]:
        """Host copies of the sequence states of the ``(slot, tokens)`` of
        *kept* whose tokens are the slot's whole cache, keyed by sequence, while
        their total stays within ``ops.state_copy_limit()``; empty when that
        limit is None. A sequence whose state cannot be read is left out."""
        copies: dict[int, Any] = {}
        limit = self._ops.state_copy_limit()
        if limit is None:
            return copies
        for slot, tokens in kept:
            if not tokens or tokens != slot.kv:
                continue
            data = self._ops.state_get_all(slot.seq, limit)
            if data is None:
                continue
            limit -= len(data)
            copies[slot.seq] = data
        return copies

    def _load_copy(self, slot: _Slot, tokens: list[int], copies: dict[int, Any]) -> bool:
        """Put *slot*'s copy from ``_copy_caches`` into its sequence of the new
        context and record *tokens* as its cache. False, with the sequence
        emptied, when there is no copy or it does not load."""
        data = copies.get(slot.seq)
        if data is None:
            return False
        if self._ops.state_set_all(slot.seq, data):
            slot.kv = list(tokens)
            return True
        from localm.debuglog import logger
        logger.info("gguf slots: the cache of slot %d did not load into the new context; "
                    "decoding it again", slot.seq)
        if not self._ops.seq_rm(slot.seq, 0, -1):
            self._dirty = True
        return False

    def _restore_caches(self, kept: list[tuple[_Slot, list[int]]],
                        copies: Optional[dict[int, Any]] = None) -> None:
        """Put each ``(slot, tokens)`` of *kept* into its sequence of a freshly
        created context: from its copy in *copies* (``_copy_caches``) when it
        loads, else decoded in batches of ``ops.n_batch()``; a slot whose decode
        fails keeps an empty cache."""
        from localm.debuglog import logger
        step = max(1, self._ops.n_batch())
        restored = 0
        for slot, tokens in kept:
            if self._load_copy(slot, tokens, copies or {}):
                restored += len(slot.kv)
                continue
            for i in range(0, len(tokens), step):
                chunk = tokens[i:i + step]
                entries = [(tok, i + j, slot.seq, j == len(chunk) - 1)
                           for j, tok in enumerate(chunk)]
                rc = self._decode(entries, True)
                if rc != 0:
                    logger.info("gguf slots: the cache of slot %d was not restored into "
                                "the new context (llama_decode code %d)", slot.seq, rc)
                    self._drop_cache(slot)
                    break
                slot.kv.extend(chunk)
            restored += len(slot.kv)
        if restored:
            logger.info("gguf slots: %d cached token(s) restored into the new context",
                        restored)

    def _carried(self) -> int:
        """Cells of the running replies' caches that a growth copies to host
        RAM while it replaces the context (:meth:`_grow`)."""
        return sum(len(s.kv) for s in self._slots if s.stream is not None)

    def _ram_fits(self, target: int, offload_kqv: bool,
                  carried: Optional[int] = None) -> bool:
        """Whether system RAM holds a context of *target* cells with the KV
        cache placed by *offload_kqv* beside a host copy of *carried* cells
        (:meth:`_carried` when None) taken while it is created
        (``ops.ram_fit``; True for ops without one)."""
        fit = getattr(self._ops, "ram_fit", None)
        if fit is None:
            return True
        return bool(fit(target, offload_kqv, self._carried() if carried is None else carried))

    def _grow(self, target: int, offload_kqv: bool,
              ram_target: Optional[int] = None, copy: bool = True) -> None:
        """Recreate the context with *target* cells and put the cache of every
        active reply into it: from a host copy (``_copy_caches``) when it loads,
        else decoded again; with *copy* False no copy is taken and every one is
        decoded again. Idle caches are dropped. When the context cannot
        be created with the KV cache in VRAM, one of *ram_target* cells
        (*target* when None) is created with it in system RAM instead. A failed
        recreate re-raises: when the context of the previous size was kept
        (ContextCapacityExceededError with a context left), the active replies'
        caches are put into it the same way and they go on, the caller ending
        the reply that needed the growth; otherwise every active reply ends
        with the exception."""
        from localm.debuglog import logger
        active = [s for s in self._slots if s.stream is not None]
        for slot in active:
            slot.rate_ok = False
        logger.info("gguf slots: growing the context to %d tokens (%d active)",
                    target, len(active))
        copies = (self._copy_caches([(slot, list(slot.kv)) for slot in active])
                  if copy else {})
        try:
            try:
                self._ops.recreate(target, offload_kqv)
            except Exception as exc:
                if not offload_kqv:
                    raise
                fallback = target if ram_target is None else ram_target
                logger.info("gguf slots: a %d-token context with the KV cache in VRAM "
                            "could not be created (%s), creating a %d-token one with it "
                            "in system RAM", target, exc, fallback)
                self._ops.recreate(fallback, False)
        except Exception as exc:
            if isinstance(exc, ContextCapacityExceededError) and self._ops.capacity() > 0:
                logger.info("gguf slots: the %d-token context was kept; putting back the "
                            "caches of %d running repl%s", self._ops.capacity(), len(active),
                            "y" if len(active) == 1 else "ies")
                self._put_back(active, copies)
                raise
            for slot in self._slots:
                slot.kv = []
            for slot in active:
                self._end(slot, "error", exc, drop=False)
            raise
        self._put_back(active, copies)

    def _put_back(self, active: list[_Slot], copies: dict[int, Any]) -> None:
        """After the context was recreated, drop the idle caches and put the
        cache of every reply of *active* into it: from its host copy in
        *copies* when it loads, else decoded again (a failed decode ends that
        reply with the error). A reply whose cache is decoded again gets
        ``protocol.prefill_progress_status`` after each batch and
        ``GENERATING_STATUS`` when it is done."""
        self._touched = True
        for slot in self._slots:
            if slot.stream is None:
                slot.kv = []
        for slot in active:
            tokens, slot.kv = slot.kv, []
            if self._load_copy(slot, tokens, copies):
                continue
            step = max(1, self._ops.n_batch())
            for i in range(0, len(tokens), step):
                chunk = tokens[i:i + step]
                entries = [(tok, i + j, slot.seq, j == len(chunk) - 1)
                           for j, tok in enumerate(chunk)]
                rc = self._decode(entries, True)
                if rc != 0:
                    self._end(slot, "error", RuntimeError(
                        f"llama_decode failed while rebuilding the cache (code {rc})"))
                    break
                slot.kv.extend(chunk)
                if slot.stream is not None:
                    from localm.inference import protocol
                    slot.stream._put(_Status(protocol.prefill_progress_status(
                        len(slot.kv), len(tokens))))
                for other in active:
                    if other is not slot and other.stream is not None:
                        other.stream._put(_HEARTBEAT)
            else:
                if slot.stream is not None and tokens:
                    slot.stream._put(_Status(GENERATING_STATUS))

    def _assign(self, slot: _Slot, stream: SlotStream, reserve: int) -> None:
        """Set up *slot*, already claimed for *stream* with *reserve* cells, to
        prefill its prompt: keep the cached prefix the prompt shares, drop the
        rest. The rest of the stream's reservation is promised to it."""
        from localm.debuglog import logger
        slot.short_want = 0
        keep = min(_common_prefix_len(slot.kv, stream.prompt), len(stream.prompt) - 1)
        if keep <= 0:
            keep = 0
            if slot.kv:
                self._drop_cache(slot)
        elif keep < len(slot.kv):
            if not self._ops.seq_rm(slot.seq, keep, -1):
                keep = self._restore_checkpoint(slot, stream.prompt, keep)
                if keep == 0:
                    self._drop_cache(slot)
        slot.kv = slot.kv[:keep]
        slot.checkpoints = [c for c in slot.checkpoints if len(c.tokens) <= keep]
        cut = len(stream.prompt) - CHECKPOINT_TAIL
        slot.ck_at = cut if keep < cut and self._ops.checkpoints_wanted() else -1
        slot.todo = list(stream.prompt[keep:])
        slot.progress_at = time.monotonic()
        slot.pending = None
        slot.generated = 0
        slot.first = True
        slot.extend = False
        slot.room_wait = False
        slot.room_seen = None
        slot.reserve = reserve
        slot.promise = stream.reserve if reserve < stream.reserve else 0
        slot.prompt_len = len(stream.prompt)
        slot.order = next(self._admissions)
        slot.rate_ok = stream.timed and stream.scorer is None
        slot.rate_steps = 0
        slot.rate_s = 0.0
        slot.rate_depth = 0
        logger.info("gguf slots: slot %d prefill starting, %d prompt token(s), %d reused",
                    slot.seq, len(stream.prompt), keep)

    def _restore_checkpoint(self, slot: _Slot, prompt: list[int], keep: int) -> int:
        """Put *slot*'s sequence back to its newest checkpoint inside the first
        *keep* tokens of *prompt* and drop its cache past that. Returns the
        tokens the cache then holds, 0 when no checkpoint applies or the
        restore fails."""
        from .llama import newest_checkpoint
        best = newest_checkpoint(slot.checkpoints, prompt, keep)
        if best is None:
            return 0
        n = len(best.tokens)
        if self._ops.state_set(slot.seq, best.data) and self._ops.seq_rm(slot.seq, n, -1):
            return n
        from localm.debuglog import logger
        logger.info("gguf slots: slot %d state checkpoint at %d tokens could not be "
                    "restored", slot.seq, n)
        slot.checkpoints = []
        return 0

    def _save_checkpoint(self, slot: _Slot) -> None:
        """Keep *slot*'s state, which holds exactly ``slot.kv``, as its newest
        checkpoint, at most ``CHECKPOINTS_MAX``."""
        from .llama import _StateCheckpoint
        slot.ck_at = -1
        data = self._ops.state_get(slot.seq)
        if data is None:
            return
        slot.checkpoints = [c for c in slot.checkpoints if len(c.tokens) != len(slot.kv)]
        slot.checkpoints.append(_StateCheckpoint(list(slot.kv), data))
        del slot.checkpoints[:-CHECKPOINTS_MAX]

    def _drop_cache(self, slot: _Slot) -> None:
        slot.checkpoints = []
        if slot.kv and not self._ops.seq_rm(slot.seq, 0, -1):
            from localm.debuglog import logger
            logger.warning("gguf slots: sequence %d could not be removed from the "
                           "cache; the next request clears the whole cache", slot.seq)
            self._dirty = True
        slot.kv = []

    # -- one decode ------------------------------------------------------ #

    def _active(self) -> list[_Slot]:
        return sorted((s for s in self._slots if s.stream is not None),
                      key=lambda s: s.order)

    def _compose(self) -> dict[int, tuple[list[Entry], Optional[int]]]:
        """Per sequence: its batch entries and the index of its sampled row
        within them (None while its prompt is still being prefilled)."""
        plan: dict[int, tuple[list[Entry], Optional[int]]] = {}
        active = self._active()
        for slot in list(active):
            if slot.pending is None and not slot.todo:
                self._end(slot, "error", RuntimeError(
                    "the reply had nothing left to decode"))
                active.remove(slot)
        for slot in active:
            if slot.pending is not None and not slot.room_wait:
                plan[slot.seq] = ([(slot.pending, len(slot.kv), slot.seq, True)], 0)
        room = min(self._ops.n_batch(), BATCH_CAP) - len(plan)
        for slot in active:
            if slot.pending is not None or not slot.todo or room <= 0:
                continue
            base = len(slot.kv)
            n = min(room, len(slot.todo))
            if slot.ck_at > base:
                n = min(n, slot.ck_at - base)
            if self._ops.engine_copies():
                n = _unlike(n, [len(entries) for entries, _row in plan.values()])
            done = n == len(slot.todo)
            part = [(tok, base + i, slot.seq, done and i == n - 1)
                    for i, tok in enumerate(slot.todo[:n])]
            plan[slot.seq] = (part, n - 1 if done else None)
            room -= n
        return plan

    def _commit(self, plan: dict[int, tuple[list[Entry], Optional[int]]]) -> None:
        for seq, (part, _row) in plan.items():
            slot = self._slots[seq]
            if slot.pending is not None:
                slot.kv.append(slot.pending)
                slot.pending = None
            else:
                slot.kv.extend(slot.todo[:len(part)])
                slot.todo = slot.todo[len(part):]
                if slot.ck_at == len(slot.kv):
                    self._save_checkpoint(slot)
                self._report_prefill(slot)

    def _report_prefill(self, slot: Any) -> None:
        """Send *slot*'s reply ``protocol.prefill_progress_status`` for the
        prompt tokens in its cache while prompt tokens remain, at most once per
        ``protocol.PREFILL_PROGRESS_INTERVAL_S`` seconds."""
        stream = slot.stream
        if stream is None or not slot.todo:
            return
        from localm.inference import protocol
        now = time.monotonic()
        if now - slot.progress_at < protocol.PREFILL_PROGRESS_INTERVAL_S:
            return
        slot.progress_at = now
        stream._put(_Status(protocol.prefill_progress_status(
            len(slot.kv), len(slot.kv) + len(slot.todo))))

    def _sample(self, rows: dict[int, int]) -> None:
        for seq, row in rows.items():
            slot = self._slots[seq]
            stream = slot.stream
            if stream is None:
                continue
            try:
                token = self._ops.sample(stream.sampler, row)
            except OSError as exc:
                self._end(slot, "error", exc)
                continue
            if slot.first:
                slot.first = False
                stream._put(_Status(GENERATING_STATUS))
            if self._ops.is_eog(token):
                self._end(slot, "stop")
                continue
            emit: int = token
            if stream.scorer is not None:
                try:
                    emit = self._ops.score(stream.scorer, row, token)
                except (OSError, RuntimeError) as exc:
                    self._end(slot, "error", exc)
                    continue
            stream._put(emit)
            slot.generated += 1
            if stream.budget > 0 and slot.generated >= stream.budget:
                self._end(slot, "length")
                continue
            slot.pending = token
            if len(slot.kv) + 1 > slot.reserve:
                slot.extend = True

    def _extend_pending(self) -> None:
        """Reserve more cells for the replies whose next decode needs them. A
        reply whose cells other replies hold pauses while any running reply is
        not paused itself; otherwise it ends with "length". A paused reply tries
        again only once the cells the other replies hold or the context size
        have changed. Runs before a batch is composed, never while one is being
        sampled: a growth recreates the context the batch's rows are read from."""
        from localm.debuglog import logger
        for slot in self._active():
            stream = slot.stream
            if not slot.extend or stream is None:
                continue
            if slot.room_wait and slot.room_seen == self._room_key(slot):
                self._heartbeat_waiting(stream)
                continue
            got = self._extend(slot)
            stream = slot.stream
            if stream is None:
                continue
            if got is True:
                slot.extend = False
                slot.room_wait = False
                slot.room_seen = None
                continue
            if got is _WAIT and any(o is not slot and o.stream is not None
                                    and not o.room_wait for o in self._slots):
                slot.room_seen = self._room_key(slot)
                if not slot.room_wait:
                    slot.room_wait = True
                    stream.waiting_heard_at = self._clock()
                    logger.info("gguf slots: slot %d waits for cells other replies hold",
                                slot.seq)
                else:
                    self._heartbeat_waiting(stream)
                continue
            self._say_window_short(slot)
            self._end(slot, "length")

    def _short_at_ceiling(self, slot: _Slot, wanted: int) -> None:
        """Record on *slot* that its context could not grow to *wanted* cells
        because the ceiling had no room, when memory sets that ceiling
        (``ops.ceiling_by_memory``); a ceiling that is the model's trained
        window or a fixed ``n_ctx_max`` records nothing."""
        if self._ops.ceiling_by_memory():
            slot.short_want = int(wanted)

    def _say_window_short(self, slot: _Slot, wanted: int = 0) -> None:
        """Put ``protocol.window_short_status`` (the live context size and
        *wanted*, else the size the slot's refused growth wanted) on *slot*'s
        reply when its context could not grow; nothing when neither is set."""
        wanted = wanted or slot.short_want
        slot.short_want = 0
        if not wanted or slot.stream is None:
            return
        from localm.inference import protocol
        slot.stream._put(_Status(protocol.window_short_status(int(self._ops.capacity()),
                                                              int(wanted))))

    def _room_key(self, slot: _Slot) -> tuple[int, int]:
        """(cells the other running replies hold, context size)."""
        return self._committed() - slot.reserve, self._ops.capacity()

    def _heartbeat_waiting(self, stream: SlotStream) -> None:
        now = self._clock()
        if stream.waiting_heard_at is None or now - stream.waiting_heard_at >= WAIT_HEARTBEAT_S:
            stream.waiting_heard_at = now
            stream._put(_HEARTBEAT)

    def _extend(self, slot: _Slot) -> Any:
        """Reserve ``UNLIMITED_STEP`` more cells for a reply with no budget, or
        more of a promised reply's promise (``_extend_promised``). True once
        reserved, ``_WAIT`` when other running replies hold or are promised
        the cells it needs, False when neither the context nor its ceiling has
        room or a growth failed."""
        if slot.stream is None:
            return False
        if slot.promise > slot.reserve:
            return self._extend_promised(slot)
        if slot.stream.budget > 0:
            return False
        ceiling = self._ops.max_capacity()
        want = slot.reserve + UNLIMITED_STEP
        if ceiling:
            want = min(want, ceiling)
        if want <= slot.reserve:
            self._short_at_ceiling(slot, slot.reserve + UNLIMITED_STEP)
            return False
        extra = want - slot.reserve
        cap = self._ops.capacity()
        committed = self._committed()
        owed = self._owed(slot)
        if owed and ceiling and committed + extra + owed > ceiling:
            return _WAIT
        idle = [s for s in self._slots if s.stream is None and s.kv]
        if committed + extra > cap:
            for other in sorted(idle, key=lambda s: s.last_used):
                self._drop_cache(other)
            total = committed + extra
            target = self._ops.target_ctx(total)
            others = sum(1 for s in self._slots if s.stream is not None) > 1
            if target < total:
                if others:
                    return _WAIT
                self._short_at_ceiling(slot, total)
                return False
            decision = self._ops.vram_fit(target)
            if others and decision is False:
                return _WAIT
            copy = True
            if not self._ram_fits(target, decision is not False):
                if others:
                    return _WAIT
                if not self._ram_fits(target, decision is not False, 0):
                    slot.short_want = target
                    return False
                copy = False
            try:
                self._grow(target, decision is not False, copy=copy)
            except Exception:
                slot.short_want = target
                return False
            if slot.stream is None:
                return False
            self._announce_kv_ram()
        elif committed + extra + sum(len(s.kv) for s in idle) > cap:
            for other in sorted(idle, key=lambda s: s.last_used):
                self._drop_cache(other)
                if committed + extra + sum(len(s.kv) for s in idle) <= cap:
                    break
        slot.reserve = want
        return True

    def _ram_target_down(self, cap: int, target: int, offload_kqv: bool) -> Optional[int]:
        """The largest context above *cap* cells and below *target* that
        ``ops.target_ctx`` gives and system RAM holds with the KV cache placed
        by *offload_kqv* (``_ram_fits``); None when none does. Changes
        nothing."""
        sizes = set()
        need = cap + 1
        while True:
            size = self._ops.target_ctx(need)
            if size >= target or size <= cap or size in sizes:
                break
            sizes.add(size)
            need = size + 1
        for size in sorted(sizes, reverse=True):
            if self._ram_fits(size, offload_kqv):
                return size
        return None

    def _extend_promised(self, slot: _Slot) -> Any:
        """Reserve up to ``UNLIMITED_STEP`` more of *slot*'s promise, growing
        the context beside other running replies when it must: with the KV
        cache in VRAM when the VRAM check allows the bigger context, else with
        it in system RAM and to the whole promise at once, or to the ceiling
        when the whole promise is above it. When system RAM does not hold that
        context (``ops.ram_fit``) and no other reply runs, it grows to the
        largest smaller context RAM holds (:meth:`_ram_target_down`) and
        reserves what that gives. False when the ceiling has no room for one
        more cell (a step the ceiling cuts grows to the ceiling), RAM holds no
        larger context or a growth failed; ``_WAIT``
        when system RAM does not hold the larger context beside other running
        replies."""
        want = min(slot.reserve + UNLIMITED_STEP, slot.promise)
        cap = self._ops.capacity()
        committed = self._committed()
        idle = [s for s in self._slots if s.stream is None and s.kv]
        if committed + want - slot.reserve > cap:
            for other in sorted(idle, key=lambda s: s.last_used):
                self._drop_cache(other)
            total = committed + want - slot.reserve
            target = self._ops.target_ctx(total)
            if target < total:
                if target <= cap:
                    self._short_at_ceiling(slot, total)
                    return False
                want = slot.reserve + target - committed
                total = target
            decision = self._ops.vram_fit(target)
            if decision is False and want < slot.promise:
                whole = self._ops.target_ctx(committed + slot.promise - slot.reserve)
                if whole > target:
                    target = whole
                    want = min(slot.promise, slot.reserve + target - committed)
            ram_target = None
            if decision is not False:
                ram_target = self._ops.target_ctx(committed + slot.promise - slot.reserve)
            others = sum(1 for s in self._slots if s.stream is not None) > 1
            copy = True
            if not self._ram_fits(target, decision is not False):
                if others:
                    return _WAIT
                smaller = self._ram_target_down(cap, target, decision is not False)
                if smaller is not None:
                    target, ram_target = smaller, None
                elif self._ram_fits(target, decision is not False, 0):
                    copy, ram_target = False, None
                else:
                    slot.short_want = target
                    return False
                want = min(slot.promise, slot.reserve + target - committed)
            try:
                self._grow(target, decision is not False, ram_target, copy)
            except Exception:
                slot.short_want = target
                return False
            if ram_target is not None and self._ops.capacity() >= ram_target > target:
                want = slot.promise
            if slot.stream is None:
                return False
            self._announce_kv_ram()
        elif committed + want - slot.reserve + sum(len(s.kv) for s in idle) > cap:
            for other in sorted(idle, key=lambda s: s.last_used):
                self._drop_cache(other)
                if committed + want - slot.reserve + sum(len(s.kv) for s in idle) <= cap:
                    break
        slot.reserve = want
        return True

    def _isolate(self, plan: dict[int, tuple[list[Entry], Optional[int]]], rc: int) -> None:
        """The combined decode failed with *rc*: decode each sequence's part on
        its own so one failing sequence does not end the others."""
        from localm.debuglog import logger
        logger.warning("gguf slots: a decode of %d sequence(s) failed (code %d); "
                       "decoding them one at a time", len(plan), rc)
        for seq in plan:
            self._slots[seq].rate_ok = False
        for seq, (part, row) in plan.items():
            slot = self._slots[seq]
            if slot.stream is None:
                continue
            code = self._decode(part, len(part) > 1)
            if code == 0:
                self._commit({seq: (part, row)})
                if row is not None:
                    self._sample({seq: row})
                continue
            if slot.pending is not None:
                logger.info("gguf slots: slot %d reply cut short (decode code %d)",
                            seq, code)
                if code == 1:
                    self._say_window_short(slot, len(slot.kv) + len(part))
                self._end(slot, "length", drop=True)
            else:
                self._end(slot, "error", RuntimeError(
                    f"llama_decode failed during prefill (code {code})"))

    def _end(self, slot: _Slot, reason: str, error: Optional[BaseException] = None,
             *, drop: Optional[bool] = None) -> None:
        """Finish *slot*'s reply with *reason* (and *error*). Its cache is kept
        for prefix reuse unless *drop* (default: when there is an error)."""
        stream = slot.stream
        if stream is None:
            return
        if drop is None:
            drop = error is not None
        if error is None and slot.rate_ok and slot.rate_steps:
            self._ops.note_decode(slot.rate_steps, slot.rate_s,
                                  slot.rate_depth / slot.rate_steps)
        slot.rate_ok = False
        if drop:
            self._drop_cache(slot)
        slot.pending = None
        slot.todo = []
        slot.first = False
        slot.extend = False
        slot.room_wait = False
        slot.room_seen = None
        slot.reserve = 0
        slot.promise = 0
        slot.last_used = self._clock()
        with self._cond:
            slot.stream = None
            self._cond.notify_all()
        self._release(stream, _End(reason, error))

    def _release(self, stream: SlotStream, end: _End) -> None:
        sampler, stream.sampler = stream.sampler, None
        if sampler is not None:
            try:
                self._ops.free_sampler(sampler)
            except Exception:
                from localm.debuglog import logger
                logger.debug("gguf slots: freeing a sampler raised", exc_info=True)
        scorer, stream.scorer = stream.scorer, None
        if scorer is not None:
            try:
                scorer.close()
            except Exception:
                from localm.debuglog import logger
                logger.debug("gguf slots: freeing a logprob scorer raised", exc_info=True)
        stream._put(end)


def _common_prefix_len(a: list[int], b: list[int]) -> int:
    n = min(len(a), len(b))
    for i in range(n):
        if a[i] != b[i]:
            return i
    return n


def _unlike(n: int, taken: list[int]) -> int:
    """*n*, the prompt tokens a conversation puts into a batch, lowered until no
    part of length *taken* in the same batch is as long; parts under
    ``_vulkan_copy.MIN_BATCH_TOKENS`` stay. For parts of equal length the Vulkan
    runtime copies a layer of the longest conversation once per part, which can
    be more cells than the context has."""
    while n >= MIN_BATCH_TOKENS and n in taken:
        n -= 1
    return n


class LlamaSlotOps:
    """The native seam of :class:`SlotScheduler` over a loaded ``LlamaCpp``."""

    def __init__(self, llm: Any) -> None:
        self._llm = llm

    def lock(self):
        return self._llm._gen_lock

    def stopped(self) -> bool:
        return self._llm._stop.is_set() or not self._llm._model_ptr

    def capacity(self) -> int:
        llm = self._llm
        return int(llm._ctx_capacity) if llm._ctx_ptr else 0

    def max_capacity(self) -> Optional[int]:
        return self._llm._n_ctx_max or None

    def ceiling_by_memory(self) -> bool:
        return bool(getattr(self._llm, "_ctx_ceiling_by_memory", False))

    def engine_copies(self) -> bool:
        """Whether prompts read in one batch need parts of unlike length
        (:func:`_unlike`)."""
        return self._llm.engine_copies

    def target_ctx(self, needed: int) -> int:
        return self._llm._target_ctx(needed)

    def vram_fit(self, target: int) -> Optional[bool]:
        check = getattr(self._llm, "_vram_check", None)
        if check is None:
            return None
        return check(target, self.capacity())

    def recreate(self, target: int, offload_kqv: bool) -> None:
        self._llm._recreate_slots_context(target, offload_kqv)

    def ram_fit(self, target: int, offload_kqv: bool, carried: int = 0) -> bool:
        """False when ``_ram_check`` answers that system RAM cannot hold a
        context of *target* cells with the KV cache placed by *offload_kqv*
        beside a host copy of *carried* cells of KV state (``"no"``, or
        ``"fits_without_carry"`` with a copy); True otherwise or without a
        check. Changes nothing."""
        llm = self._llm
        check = getattr(llm, "_ram_check", None)
        if check is None:
            return True
        return check(target, offload_kqv, int(carried), self.capacity(),
                     llm._offload_kqv is not False) == "fits"

    def ram_refusal(self, target: int, offload_kqv: bool) -> ContextCapacityExceededError:
        return self._llm._ram_refusal(target, offload_kqv)

    def take_kv_ram_notice(self) -> Optional[int]:
        return self._llm.take_kv_ram_notice()

    def rightsize(self, need: int, others: int) -> Optional[tuple[int, bool]]:
        llm = self._llm
        plan = llm._rightsize_plan(need, others)
        if plan is not None:
            llm._log_rightsize(*plan)
        return plan

    def step_reserve(self, need: int, step: int, others: int) -> int:
        return self._llm._step_reserve(need, step, others)

    def note_decode(self, steps: int, seconds: float, depth: float) -> None:
        self._llm._note_decode_rate(steps, seconds, depth)

    def n_batch(self) -> int:
        return min(self.capacity() or BATCH_CAP, BATCH_CAP)

    def decode(self, entries: list[Entry],
               stop: Optional[Callable[[], bool]] = None) -> int:
        """``llama_decode`` of *entries*; with *stop*, ends early (code 2) once
        *stop* returns True (``LlamaCpp.abortable_decode``)."""
        from . import _api as api
        from ._structs import llama_token
        llm = self._llm
        if not llm._ctx_ptr:
            return -1
        n = len(entries)
        batch = api.llama_batch_init(n, 0, 1)
        try:
            batch.n_tokens = n
            tok = ctypes.cast(batch.token, ctypes.POINTER(llama_token))
            pos = ctypes.cast(batch.pos, ctypes.POINTER(ctypes.c_int32))
            n_seq = ctypes.cast(batch.n_seq_id, ctypes.POINTER(ctypes.c_int32))
            seq = ctypes.cast(batch.seq_id, ctypes.POINTER(ctypes.POINTER(ctypes.c_int32)))
            logits = ctypes.cast(batch.logits, ctypes.POINTER(ctypes.c_int8))
            for i, (t, p, s, want) in enumerate(entries):
                tok[i] = t
                pos[i] = p
                n_seq[i] = 1
                seq[i][0] = s
                logits[i] = 1 if want else 0
            with llm.stopping_decodes(stop), llm.abortable_decode():
                rc = int(api.llama_decode(llm._ctx_ptr, batch))
            if rc == 0:
                for _seq, part in itertools.groupby(entries, key=lambda e: e[2]):
                    of_one = list(part)
                    llm.note_batch(of_one[-1][1] + 1, len(of_one))
            return rc
        finally:
            api.llama_batch_free(batch)

    def sample(self, sampler: Any, row: int) -> int:
        from .llama import _sample_token
        return int(_sample_token(sampler, self._llm._ctx_ptr, row))

    def score(self, scorer: Any, row: int, token: int) -> int:
        return scorer.score(self._llm._ctx_ptr, row, token)

    def is_eog(self, token: int) -> bool:
        return bool(self._llm._tokenizer.is_eog(token))

    def seq_rm(self, seq: int, p0: int, p1: int) -> bool:
        from . import _api as api
        llm = self._llm
        if not llm._ctx_ptr:
            return True
        mem = api.llama_get_memory(llm._ctx_ptr)
        if p0 > 0 and p1 < 0:
            return llm._go_back(mem, seq, p0)
        return bool(api.llama_memory_seq_rm(mem, seq, p0, p1))

    def checkpoints_wanted(self) -> bool:
        return self._llm._state_checkpoints_wanted()

    def state_get(self, seq: int) -> Any:
        from . import _api as api
        if not self._llm._ctx_ptr:
            return None
        return self._llm._read_seq_state(seq, api.LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY)

    def state_set(self, seq: int, data: Any) -> bool:
        from . import _api as api
        if not self._llm._ctx_ptr:
            return False
        return self._llm._write_seq_state(seq, data, api.LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY)

    def state_copy_limit(self) -> Optional[int]:
        from . import _api as api
        llm = self._llm
        try:
            if not (llm._memory_api_available() and api.has_state_seq_ext_api() is True):
                return None
        except Exception:
            return None
        return llm._state_copy_limit()

    def state_get_all(self, seq: int, limit: int) -> Any:
        if not self._llm._ctx_ptr:
            return None
        return self._llm._read_seq_state(seq, 0, limit)

    def state_set_all(self, seq: int, data: Any) -> bool:
        if not self._llm._ctx_ptr:
            return False
        return self._llm._write_seq_state(seq, data, 0)

    def clear_memory(self) -> None:
        from . import _api as api
        llm = self._llm
        llm._cached_tokens = []
        if llm._ctx_ptr:
            api.llama_memory_clear(api.llama_get_memory(llm._ctx_ptr), True)

    def free_sampler(self, sampler: Any) -> None:
        from .llama import _free_sampler
        _free_sampler(sampler)

    def stderr_scope(self):
        from .llama import _stderr_ctx_for_generate
        return _stderr_ctx_for_generate(self._llm._verbose)()
