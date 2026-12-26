# SPDX-License-Identifier: AGPL-3.0-or-later
"""SlotScheduler against a simulated llama.cpp context.

``_SimContext`` keeps real per-sequence KV cells, refuses a batch whose
positions do not continue a sequence or that overflows the cells, and its
model's next token depends only on the tokens of the sequence it is computed
for. So every reply decoded beside others must equal the same reply decoded
alone (``_reference``): a sequence id, position or row mixed up anywhere in the
scheduler changes the tokens.
"""
from __future__ import annotations

import contextlib
import logging
import os
import sys
import threading
import time

import pytest

from localm.inference.backends.base import WAITING_FOR_MODEL_STATUS, ContextCapacityExceededError
from localm.inference.backends.llamacpp import _slots
from localm.inference.backends.llamacpp._slots import (
    RESERVE_PAD, UNLIMITED_STEP, UNLOADED_MESSAGE, ExclusiveCancelled, SlotScheduler)

EOG = 0
VOCAB = 97


def _next_token(tokens):
    h = 0
    for t in tokens:
        h = (h * 131 + t + 7) % 1_000_003
    return 1 + h % (VOCAB - 1)


def _reference(prompt, budget, eog_at=None):
    tokens = list(prompt)
    out = []
    while budget <= 0 or len(out) < budget:
        if eog_at is not None and len(out) == eog_at:
            return out, "stop"
        tok = _next_token(tokens)
        out.append(tok)
        tokens.append(tok)
    return out, "length"


class _Sampler:
    """Picks the computed token; returns EOG once *eog_at* tokens were picked."""

    def __init__(self, eog_at=None, raise_at=None):
        self.eog_at = eog_at
        self.raise_at = raise_at
        self.picked = 0

    def pick(self, token):
        if self.raise_at is not None and self.picked == self.raise_at:
            raise OSError("sampler fault")
        if self.eog_at is not None and self.picked == self.eog_at:
            return EOG
        self.picked += 1
        return token


class _SimContext:
    def __init__(self, capacity=4096, n_ctx_max=None, base=None, grow=256,
                 vram_fits=None, partial_rm=True, recurrent=False):
        self._lock = threading.RLock()
        self.cap = capacity
        self.base = base if base is not None else capacity
        self.max = n_ctx_max
        self.grow = grow
        self.vram_fits = vram_fits
        self.partial_rm = partial_rm
        # A recurrent sequence's state has consumed its first rec[seq] cells and
        # cannot drop a range inside them; state_get/state_set copy it.
        self.recurrent = recurrent
        self.rec = {}
        self.state_fail = False
        self.state_sets = []
        self.cells = {}
        self.rows = {}
        self.calls = []
        self.freed = []
        self.recreated = []
        self.cleared = 0
        self.seq_rms = []
        self.rightsize_plan = None
        self.rightsize_calls = []
        self.step_choice = None   # (need, step, others) -> cells, or None for need
        self.step_calls = []
        self.recreate_fail = []
        self.recreate_keep = []
        self.ram_fits = None
        # Cells system RAM holds for a new context plus the host copy of the
        # caches a growth took (None: no limit); a recreate above it keeps the
        # context, as the native RAM check does once the copy is in RAM.
        self.ram_room = None
        self.copied = 0
        self.ram_asks = []
        self.keep_above = None
        self.by_memory = True
        self.stop = threading.Event()
        self.fail = None          # entries -> rc, or None to decode normally
        self.stops = []           # the stop check of each decode that had one
        self.copies = False       # engine_copies()
        self.during_decode = None  # entries -> None, called inside each decode
        self.step_delay = 0.0
        self.now = 0.0            # the scheduler's timer
        self.step_cost = 0.0      # timer seconds one decode takes
        self.notes = []
        self.kv_offload = True
        self.kv_ram_notice = None

    # SlotScheduler's ops seam
    def lock(self):
        return self._lock

    def stopped(self):
        return self.stop.is_set()

    def capacity(self):
        return self.cap

    def max_capacity(self):
        return self.max

    def ceiling_by_memory(self):
        return self.by_memory

    def target_ctx(self, needed):
        t = -(-needed // self.grow) * self.grow
        t = max(self.base, t)
        return min(t, self.max) if self.max else t

    def engine_copies(self):
        return self.copies

    def vram_fit(self, target):
        return self.vram_fits(target) if callable(self.vram_fits) else self.vram_fits

    def ram_fit(self, target, offload_kqv, carried=0):
        self.ram_asks.append((target, offload_kqv, carried))
        if self.ram_room is not None and target + carried > self.ram_room:
            return False
        return True if self.ram_fits is None else self.ram_fits(target, offload_kqv)

    def ram_refusal(self, target, offload_kqv):
        return ContextCapacityExceededError("Not enough system RAM; the context is kept")

    def step_reserve(self, need, step, others):
        self.step_calls.append((need, step, others))
        return need if self.step_choice is None else self.step_choice(need, step, others)

    def timer(self):
        return self.now

    def note_decode(self, steps, seconds, depth):
        self.notes.append((steps, seconds, depth))

    def rightsize(self, need, others):
        self.rightsize_calls.append((need, others))
        return self.rightsize_plan

    def take_kv_ram_notice(self):
        notice, self.kv_ram_notice = self.kv_ram_notice, None
        return notice

    def recreate(self, target, offload_kqv):
        if not offload_kqv and self.kv_offload is not False:
            self.kv_ram_notice = target
        self.kv_offload = offload_kqv
        self.recreated.append((target, offload_kqv))
        if (target, offload_kqv) in self.recreate_fail:
            self.cap = 0
            self.cells = {}
            raise RuntimeError("Not enough memory")
        copied, self.copied = self.copied, 0
        if ((target, offload_kqv) in self.recreate_keep
                or (self.keep_above is not None and target > self.keep_above)
                or (self.ram_room is not None and target + copied > self.ram_room)):
            self.cells = {}
            raise ContextCapacityExceededError("Not enough memory; the context is kept")
        self.cap = target
        self.cells = {}

    def n_batch(self):
        return min(self.cap, 2048)

    def decode(self, entries, stop=None):
        self.calls.append(list(entries))
        if stop is not None:
            self.stops.append(stop)
        if self.during_decode is not None:
            self.during_decode(entries)
        if stop is not None and stop():
            return 2
        self.now += self.step_cost
        if self.step_delay:
            time.sleep(self.step_delay)
        if self.fail is not None:
            rc = self.fail(entries)
            if rc:
                return rc
        if sum(len(v) for v in self.cells.values()) + len(entries) > self.cap:
            return 1
        staged = {s: list(v) for s, v in self.cells.items()}
        rows = {}
        for i, (tok, pos, seq, want) in enumerate(entries):
            cur = staged.setdefault(seq, [])
            if pos != len(cur):
                return -1
            if self.recurrent and self.rec.get(seq, 0) != pos:
                return -2
            cur.append(tok)
            if self.recurrent:
                self.rec[seq] = len(cur)
            if want:
                rows[i] = _next_token(cur)
        self.cells = staged
        self.rows = rows
        return 0

    def sample(self, sampler, row):
        return sampler.pick(self.rows[row])

    def is_eog(self, token):
        return token == EOG

    def seq_rm(self, seq, p0, p1):
        self.seq_rms.append((seq, p0, p1))
        if p0 > 0 and not self.partial_rm:
            return False
        if self.recurrent and 0 < p0 < self.rec.get(seq, 0):
            return False
        cur = self.cells.get(seq, [])
        self.cells[seq] = cur[:p0] if p0 > 0 else []
        if self.recurrent:
            self.rec[seq] = min(self.rec.get(seq, 0), len(self.cells[seq]))
        return True

    def clear_memory(self):
        self.cleared += 1
        self.cells = {}
        self.rec = {}

    def checkpoints_wanted(self):
        return self.recurrent

    def state_get(self, seq):
        return tuple(self.cells.get(seq, [])[:self.rec.get(seq, 0)])

    def state_set(self, seq, data):
        self.state_sets.append((seq, len(data)))
        if self.state_fail or tuple(self.cells.get(seq, [])[:len(data)]) != data:
            return False
        self.rec[seq] = len(data)
        return True

    # Whole-sequence copies across a context recreate: None turns them off.
    copy_limit = None
    copy_fail = False

    def state_copy_limit(self):
        return self.copy_limit

    def state_get_all(self, seq, limit):
        cells = tuple(self.cells.get(seq, []))
        if 0 < len(cells) <= limit:
            self.copied += len(cells)
            return cells
        return None

    def state_set_all(self, seq, data):
        if self.copy_fail:
            self.cells[seq] = list(data[:1])
            return False
        if sum(len(v) for s, v in self.cells.items() if s != seq) + len(data) > self.cap:
            return False
        self.cells[seq] = list(data)
        if self.recurrent:
            self.rec[seq] = len(data)
        return True

    def free_sampler(self, sampler):
        self.freed.append(sampler)

    def score(self, scorer, row, token):
        return scorer.score(row, token)

    def stderr_scope(self):
        return contextlib.nullcontext()


def _drain(stream):
    out = []
    for tok in stream:
        out.append(tok)
    return out, stream.finish_reason


def _collect(sched, prompt, budget, sampler=None, results=None, key=None, **kw):
    sampler = sampler or _Sampler()
    statuses = []
    stream = sched.submit(prompt, budget, sampler, on_status=statuses.append, **kw)
    out, reason = _drain(stream)
    rec = {"out": out, "reason": reason, "statuses": statuses, "sampler": sampler}
    if results is not None:
        results[key] = rec
    return rec


def _run_threads(targets, timeout=30):
    threads = [threading.Thread(target=t, daemon=True) for t in targets]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout)
        assert not t.is_alive(), "a consumer did not finish"


PROMPTS = [[3, 1, 4, 1, 5], [9, 2, 6, 5, 3, 5, 8], [2, 7, 1, 8], [1, 6, 1, 8, 3, 3]]


@pytest.fixture
def made():
    scheds = []

    def make(ctx, n_slots):
        s = SlotScheduler(ctx, n_slots, timer=ctx.timer)
        scheds.append(s)
        return s
    yield make
    for s in scheds:
        s.close(timeout=5)


def test_concurrent_replies_each_equal_the_reply_decoded_alone(made):
    ctx = _SimContext()
    ctx.step_delay = 0.002
    sched = made(ctx, 4)
    with ctx.lock():
        streams = [sched.submit(PROMPTS[i], 40, _Sampler()) for i in range(4)]
    results = {}
    _run_threads([lambda i=i: results.__setitem__(i, _drain(streams[i]))
                  for i in range(4)])
    for i, prompt in enumerate(PROMPTS):
        assert results[i] == _reference(prompt, 40)
    assert any(len({e[2] for e in call}) > 1 for call in ctx.calls), \
        "no decode carried more than one sequence"


def test_more_requests_than_slots_never_decode_more_sequences_than_slots(made):
    ctx = _SimContext()
    sched = made(ctx, 2)
    results = {}
    prompts = PROMPTS + [[4, 4, 4], [5, 1]]
    _run_threads([lambda i=i: _collect(sched, prompts[i], 12, results=results, key=i)
                  for i in range(len(prompts))])
    for i, prompt in enumerate(prompts):
        assert results[i]["out"] == _reference(prompt, 12)[0]
    assert max(len({e[2] for e in call}) for call in ctx.calls) <= 2
    assert {e[2] for call in ctx.calls for e in call} <= {0, 1}


def test_end_of_generation_stops_without_yielding_the_end_token(made):
    sched = made(_SimContext(), 2)
    rec = _collect(sched, PROMPTS[0], 50, sampler=_Sampler(eog_at=5))
    assert (rec["out"], rec["reason"]) == _reference(PROMPTS[0], 50, eog_at=5)
    assert EOG not in rec["out"]
    assert rec["statuses"][:1] == [_slots.GENERATING_STATUS]


def test_every_sampler_is_freed_exactly_once(made):
    ctx = _SimContext()
    sched = made(ctx, 2)
    samplers = [_Sampler(eog_at=3), _Sampler(), _Sampler()]
    _run_threads([lambda s=s, i=i: _collect(sched, PROMPTS[i], 6, sampler=s)
                  for i, s in enumerate(samplers)])
    assert sorted(map(id, ctx.freed)) == sorted(map(id, samplers))


def test_a_request_that_does_not_fit_waits_for_the_running_reply(made):
    # 200 cells, no growth: each request reserves 5 + 100 + RESERVE_PAD cells.
    ctx = _SimContext(capacity=200, n_ctx_max=200)
    ctx.step_delay = 0.01
    sched = made(ctx, 2)
    first = sched.submit(PROMPTS[0], 100, _Sampler())
    tok = next(first)
    results = {}
    waiter = threading.Thread(
        target=lambda: _collect(sched, PROMPTS[2], 100, results=results, key="b"),
        daemon=True)
    waiter.start()
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline and sched.counts()[1] == 0:
        time.sleep(0.01)
    assert sched.counts() == (1, 1)
    rest, reason = _drain(first)
    assert [tok] + rest == _reference(PROMPTS[0], 100)[0]
    waiter.join(10)
    assert results["b"]["out"] == _reference(PROMPTS[2], 100)[0]
    assert WAITING_FOR_MODEL_STATUS in results["b"]["statuses"]
    assert all(len({e[2] for e in call}) == 1 for call in ctx.calls)


def test_an_idle_cache_is_dropped_to_make_room(made):
    ctx = _SimContext(capacity=200, n_ctx_max=200)
    sched = made(ctx, 2)
    _collect(sched, PROMPTS[0], 100)
    assert sum(len(v) for v in ctx.cells.values()) > 0
    rec = _collect(sched, PROMPTS[2], 100)
    assert rec["out"] == _reference(PROMPTS[2], 100)[0]
    assert any(p0 == 0 for _seq, p0, _p1 in ctx.seq_rms)


def test_a_follow_up_turn_decodes_only_its_new_tokens(made):
    ctx = _SimContext()
    sched = made(ctx, 2)
    first = _collect(sched, PROMPTS[1], 6)
    follow = PROMPTS[1] + first["out"][:5] + [11, 12, 13]
    before = len(ctx.calls)
    rec = _collect(sched, follow, 4)
    assert rec["out"] == _reference(follow, 4)[0]
    prompt_entries = [e for call in ctx.calls[before:] for e in call if e[1] < len(follow)]
    assert [e[0] for e in prompt_entries] == [11, 12, 13]


def test_an_identical_prompt_re_decodes_only_its_last_token(made):
    ctx = _SimContext()
    sched = made(ctx, 1)
    _collect(sched, PROMPTS[1], 3)
    before = len(ctx.calls)
    rec = _collect(sched, PROMPTS[1], 3)
    assert rec["out"] == _reference(PROMPTS[1], 3)[0]
    prompt_entries = [e for call in ctx.calls[before:] for e in call
                      if e[1] < len(PROMPTS[1])]
    assert prompt_entries == [(PROMPTS[1][-1], len(PROMPTS[1]) - 1, 0, True)]


def test_a_cache_that_cannot_be_truncated_is_rebuilt_from_scratch(made):
    ctx = _SimContext(partial_rm=False)
    sched = made(ctx, 1)
    _collect(sched, PROMPTS[1], 3)
    rec = _collect(sched, PROMPTS[1] + [40, 41], 3)
    assert rec["out"] == _reference(PROMPTS[1] + [40, 41], 3)[0]


def _prefill_of(ctx, start, seq):
    return [e for call in ctx.calls[start:] for e in call if e[2] == seq and not e[3]]


def test_a_recurrent_follow_up_resumes_from_the_checkpoint_before_the_prompt_end(made):
    ctx = _SimContext(recurrent=True)
    sched = made(ctx, 2)
    first = list(range(10, 50))
    _collect(sched, first, 3)
    assert [len(c) for c in ctx.calls[:2]] == [len(first) - 4, 4]
    second = first[:-1] + [90, 91, 92, 93, 94, 95]
    before = len(ctx.calls)
    rec = _collect(sched, second, 3)
    assert rec["out"] == _reference(second, 3)[0]
    assert ctx.state_sets == [(0, len(first) - 4)]
    positions = [e[1] for call in ctx.calls[before:] for e in call if e[2] == 0]
    assert positions[0] == len(first) - 4


def test_a_recurrent_cache_without_checkpoints_is_prefilled_whole(made):
    ctx = _SimContext(recurrent=True)
    ctx.checkpoints_wanted = lambda: False
    sched = made(ctx, 1)
    first = list(range(10, 50))
    _collect(sched, first, 3)
    second = first[:-1] + [90, 91]
    before = len(ctx.calls)
    rec = _collect(sched, second, 3)
    assert rec["out"] == _reference(second, 3)[0]
    positions = [e[1] for call in ctx.calls[before:] for e in call]
    assert positions[0] == 0
    assert ctx.state_sets == []


def test_a_checkpoint_that_does_not_restore_falls_back_to_a_whole_prefill(made):
    ctx = _SimContext(recurrent=True)
    sched = made(ctx, 1)
    first = list(range(10, 50))
    _collect(sched, first, 3)
    ctx.state_fail = True
    second = first[:-1] + [90, 91]
    before = len(ctx.calls)
    rec = _collect(sched, second, 3)
    assert rec["out"] == _reference(second, 3)[0]
    assert [e[1] for call in ctx.calls[before:] for e in call][0] == 0


def test_a_prompt_diverging_before_the_checkpoint_does_not_restore_it(made):
    ctx = _SimContext(recurrent=True)
    sched = made(ctx, 1)
    first = list(range(10, 50))
    _collect(sched, first, 3)
    second = first[:20] + [90, 91]
    rec = _collect(sched, second, 3)
    assert rec["out"] == _reference(second, 3)[0]
    assert ctx.state_sets == []


def test_growing_the_context_replays_the_running_replies(made):
    ctx = _SimContext(capacity=256, n_ctx_max=4096, grow=256)
    ctx.step_delay = 0.005
    sched = made(ctx, 2)
    first = sched.submit(PROMPTS[0], 150, _Sampler())
    got = [next(first) for _ in range(5)]
    rec = _collect(sched, PROMPTS[1], 150)
    rest, reason = _drain(first)
    assert got + rest == _reference(PROMPTS[0], 150)[0]
    assert rec["out"] == _reference(PROMPTS[1], 150)[0]
    assert ctx.recreated and ctx.recreated[0][0] >= 2 * (150 + RESERVE_PAD)


def test_a_grown_context_takes_the_running_caches_without_decoding_them_again(made):
    ctx = _SimContext(capacity=256, n_ctx_max=4096, grow=256)
    ctx.copy_limit = 1 << 20
    ctx.step_delay = 0.005
    sched = made(ctx, 2)
    first = sched.submit(PROMPTS[0], 150, _Sampler())
    got = [next(first) for _ in range(5)]
    rec = _collect(sched, PROMPTS[1], 150)
    rest, _reason = _drain(first)
    assert got + rest == _reference(PROMPTS[0], 150)[0]
    assert rec["out"] == _reference(PROMPTS[1], 150)[0]
    assert ctx.recreated
    positions = {}
    for call in ctx.calls:
        for _tok, pos, seq, _want in call:
            positions.setdefault(seq, []).append(pos)
    for seq, seen in positions.items():
        assert len(seen) == len(set(seen)), f"sequence {seq} decoded a position twice"


def test_a_copy_that_does_not_load_is_decoded_again(made):
    ctx = _SimContext(capacity=256, n_ctx_max=4096, grow=256)
    ctx.copy_limit = 1 << 20
    ctx.copy_fail = True
    ctx.step_delay = 0.005
    sched = made(ctx, 2)
    first = sched.submit(PROMPTS[0], 150, _Sampler())
    got = [next(first) for _ in range(5)]
    rec = _collect(sched, PROMPTS[1], 150)
    rest, _reason = _drain(first)
    assert got + rest == _reference(PROMPTS[0], 150)[0]
    assert rec["out"] == _reference(PROMPTS[1], 150)[0]


def test_rightsizing_takes_the_idle_caches_without_decoding_them_again(made):
    ctx = _SimContext()
    ctx.copy_limit = 1 << 20
    sched = made(ctx, 2)
    _collect(sched, PROMPTS[0], 3)
    _collect(sched, PROMPTS[1], 3)
    ctx.rightsize_plan = (2048, True)
    before = len(ctx.calls)
    third = PROMPTS[0] + _reference(PROMPTS[0], 3)[0][:2] + [70, 71]
    rec = _collect(sched, third, 3)
    assert rec["out"] == _reference(third, 3)[0]
    assert ctx.recreated
    seq1 = [e for call in ctx.calls[before:] for e in call if e[2] == 1]
    assert seq1 == []


def _two_idle_caches(ctx):
    """A scheduler whose slots 0 and 1 hold PROMPTS[0] and PROMPTS[1] with
    their replies, and the prompt that extends slot 0's cache."""
    return PROMPTS[0] + _reference(PROMPTS[0], 3)[0][:2] + [70, 71]


def test_rightsizing_decodes_a_cache_whose_copy_does_not_load(made):
    ctx = _SimContext()
    ctx.copy_limit = 1 << 20
    sched = made(ctx, 2)
    _collect(sched, PROMPTS[0], 3)
    _collect(sched, PROMPTS[1], 3)
    ctx.rightsize_plan = (2048, True)
    ctx.copy_fail = True
    third = _two_idle_caches(ctx)
    rec = _collect(sched, third, 3)
    assert rec["out"] == _reference(third, 3)[0]
    after = _collect(sched, PROMPTS[1] + _reference(PROMPTS[1], 3)[0][:2] + [80], 3)
    assert after["out"] == _reference(PROMPTS[1] + _reference(PROMPTS[1], 3)[0][:2] + [80], 3)[0]


def test_copies_stop_at_the_ram_limit(made):
    ctx = _SimContext()
    ctx.copy_limit = len(PROMPTS[1]) + 3
    sched = made(ctx, 2)
    _collect(sched, PROMPTS[0], 3)
    _collect(sched, PROMPTS[1], 3)
    ctx.rightsize_plan = (2048, True)
    before = len(ctx.calls)
    third = _two_idle_caches(ctx)
    rec = _collect(sched, third, 3)
    assert rec["out"] == _reference(third, 3)[0]
    seq1 = [e for call in ctx.calls[before:] for e in call if e[2] == 1]
    assert seq1, "a copy over the limit was taken"


def test_a_recurrent_slot_cache_survives_rightsizing(made):
    ctx = _SimContext(recurrent=True)
    ctx.copy_limit = 1 << 20
    sched = made(ctx, 2)
    first = list(range(10, 50))
    _collect(sched, first, 3)
    _collect(sched, PROMPTS[1], 3)
    ctx.rightsize_plan = (2048, True)
    second = first + _reference(first, 3)[0][:2] + [90, 91]
    before = len(ctx.calls)
    rec = _collect(sched, second, 3)
    assert rec["out"] == _reference(second, 3)[0]
    seq0 = [e[1] for call in ctx.calls[before:] for e in call if e[2] == 0]
    assert seq0 and min(seq0) >= len(first)


def test_no_growth_beside_running_replies_when_vram_says_it_does_not_fit(made):
    ctx = _SimContext(capacity=256, n_ctx_max=4096, grow=256, vram_fits=False)
    ctx.step_delay = 0.01
    sched = made(ctx, 2)
    first = sched.submit(PROMPTS[0], 150, _Sampler())
    next(first)
    results = {}
    waiter = threading.Thread(
        target=lambda: _collect(sched, PROMPTS[1], 150, results=results, key="b"),
        daemon=True)
    waiter.start()
    time.sleep(0.3)
    assert sched.counts() == (1, 1)
    assert ctx.recreated == []
    _drain(first)
    waiter.join(10)
    assert results["b"]["out"] == _reference(PROMPTS[1], 150)[0]
    assert ctx.recreated == [] or all(offload is False for _t, offload in ctx.recreated)


def test_a_reply_with_no_budget_ends_with_length_at_the_ceiling(made):
    ceiling = len(PROMPTS[0]) + UNLIMITED_STEP + RESERVE_PAD + 100
    ctx = _SimContext(capacity=ceiling, n_ctx_max=ceiling)
    sched = made(ctx, 1)
    rec = _collect(sched, PROMPTS[0], 0)
    assert rec["reason"] == "length"
    assert rec["out"] == _reference(PROMPTS[0], len(rec["out"]))[0]
    assert len(PROMPTS[0]) + len(rec["out"]) >= ceiling - 1


def test_cancelling_one_reply_leaves_the_others_intact(made):
    ctx = _SimContext()
    ctx.step_delay = 0.002
    sched = made(ctx, 3)
    victim = sched.submit(PROMPTS[3], 200, _Sampler())
    results = {}
    others = [threading.Thread(target=lambda i=i: _collect(sched, PROMPTS[i], 60,
                                                           results=results, key=i),
                               daemon=True) for i in (0, 1)]
    for t in others:
        t.start()
    for _ in range(3):
        next(victim)
    victim.close()
    rest, reason = _drain(victim)
    assert reason == "stop"
    for t in others:
        t.join(10)
    for i in (0, 1):
        assert results[i]["out"] == _reference(PROMPTS[i], 60)[0]


def test_a_cancelled_queued_request_never_decodes(made):
    ctx = _SimContext()
    ctx.step_delay = 0.002
    sched = made(ctx, 1)
    running = sched.submit(PROMPTS[0], 50, _Sampler())
    next(running)
    sampler = _Sampler()
    queued = sched.submit([77, 78, 79], 50, sampler)
    queued.close()
    out, reason = _drain(queued)
    assert (out, reason) == ([], "stop")
    _drain(running)
    assert all(e[0] not in (77, 78, 79) for call in ctx.calls for e in call)
    assert sampler in ctx.freed


def test_a_stop_check_cancels_a_waiting_reply(made):
    ctx = _SimContext(capacity=200, n_ctx_max=200)
    ctx.step_delay = 0.01
    sched = made(ctx, 2)
    running = sched.submit(PROMPTS[0], 100, _Sampler())
    next(running)
    stop = threading.Event()
    waiting = sched.submit(PROMPTS[1], 100, _Sampler(), stop_requested=stop.is_set)
    stop.set()
    t0 = time.monotonic()
    out, reason = _drain(waiting)
    assert (out, reason) == ([], "stop")
    assert time.monotonic() - t0 < 5
    _drain(running)


def test_exclusive_section_waits_for_active_slots_without_deadlock(made):
    ctx = _SimContext()
    ctx.step_delay = 0.002
    sched = made(ctx, 2)
    running = sched.submit(PROMPTS[0], 80, _Sampler())
    next(running)
    entered = threading.Event()
    waits = []
    order = []

    def hold():
        with sched.exclusive(on_wait=lambda: waits.append(1)):
            entered.set()
            order.append(("exclusive", sched.counts()[0]))
            time.sleep(0.1)
            order.append(("exclusive-done", len(ctx.calls)))

    holder = threading.Thread(target=hold, daemon=True)
    holder.start()
    time.sleep(0.05)
    assert not entered.is_set()
    late = {}
    late_thread = threading.Thread(target=lambda: _collect(sched, PROMPTS[2], 5, results=late,
                                                       key="x"), daemon=True)
    late_thread.start()
    rest, _ = _drain(running)
    holder.join(10)
    late_thread.join(10)
    assert not holder.is_alive() and not late_thread.is_alive()
    assert order[0] == ("exclusive", 0)
    calls_at_exit = order[1][1]
    first_late = min(i for i, call in enumerate(ctx.calls)
                     if any(e[0] == PROMPTS[2][0] and e[1] == 0 for e in call))
    assert first_late >= calls_at_exit, "a new reply started inside the exclusive section"
    assert late["x"]["out"] == _reference(PROMPTS[2], 5)[0]
    assert waits, "on_wait was never called while waiting"
    assert ctx.cleared >= 1


def test_a_request_cancelled_behind_an_exclusive_section_ends_at_once(made):
    ctx = _SimContext()
    sched = made(ctx, 2)
    held = threading.Event()
    release = threading.Event()

    def hold():
        with sched.exclusive():
            held.set()
            release.wait(10)

    holder = threading.Thread(target=hold, daemon=True)
    holder.start()
    assert held.wait(5)
    sampler = _Sampler()
    queued = sched.submit(PROMPTS[0], 10, sampler)
    queued.close()
    t0 = time.monotonic()
    out, reason = _drain(queued)
    waited = time.monotonic() - t0
    release.set()
    holder.join(5)
    assert (out, reason) == ([], "stop")
    assert waited < 2, f"the cancel waited {waited:.1f}s for the exclusive section"
    assert sampler in ctx.freed


def test_close_ends_queued_and_active_replies_and_frees_their_samplers(made):
    ctx = _SimContext(capacity=200, n_ctx_max=200)
    ctx.step_delay = 0.005
    sched = made(ctx, 1)
    s1, s2 = _Sampler(), _Sampler()
    active = sched.submit(PROMPTS[0], 100, s1)
    next(active)
    queued = sched.submit(PROMPTS[1], 100, s2)
    ctx.stop.set()
    sched.close(timeout=5)
    for stream in (active, queued):
        with pytest.raises(RuntimeError) as err:
            _drain(stream)
        assert str(err.value) == UNLOADED_MESSAGE
    assert sorted(map(id, ctx.freed)) == sorted(map(id, [s1, s2]))
    with pytest.raises(RuntimeError):
        sched.submit(PROMPTS[2], 5, _Sampler())


def test_a_failing_sequence_does_not_end_its_neighbours(made):
    ctx = _SimContext()
    sched = made(ctx, 2)
    bad = 66
    ctx.fail = lambda entries: 1 if any(e[0] == bad for e in entries) else 0
    first = sched.submit(PROMPTS[0], 30, _Sampler())
    next(first)
    with pytest.raises(RuntimeError, match="prefill"):
        _drain(sched.submit([bad, 1, 2], 30, _Sampler()))
    rest, reason = _drain(first)
    assert reason == "length"
    assert len(rest) == 29


def test_a_sampler_fault_ends_only_its_own_reply(made):
    ctx = _SimContext()
    sched = made(ctx, 2)
    results = {}

    def faulty():
        try:
            _collect(sched, PROMPTS[1], 30, sampler=_Sampler(raise_at=2))
        except OSError as exc:
            results["fault"] = exc

    _run_threads([faulty,
                  lambda: _collect(sched, PROMPTS[0], 30, results=results, key="ok")])
    assert isinstance(results["fault"], OSError)
    assert results["ok"]["out"] == _reference(PROMPTS[0], 30)[0]


def test_growing_for_replies_with_no_budget_keeps_every_reply_correct(made):
    # Both replies run out of their reservation on the same step; the first one's
    # extension grows the context, and the second must still sample its own row.
    ctx = _SimContext(capacity=640, n_ctx_max=4096, base=640, grow=128)
    sched = made(ctx, 2)
    statuses = []
    with ctx.lock():
        streams = [sched.submit(PROMPTS[0], 0, _Sampler(), on_status=statuses.append),
                   sched.submit(PROMPTS[2], 0, _Sampler())]
    results = {}
    _run_threads([lambda i=i: results.__setitem__(i, _drain(streams[i])) for i in range(2)],
                 timeout=60)
    assert ctx.recreated, "the context never grew"
    for i, prompt in enumerate((PROMPTS[0], PROMPTS[2])):
        out, reason = results[i]
        assert reason == "length"
        assert len(out) > UNLIMITED_STEP
        assert out == _reference(prompt, len(out))[0]
    assert statuses.count(_slots.GENERATING_STATUS) >= 2, \
        "a running reply heard nothing while the cache was rebuilt"


def test_no_reply_starts_once_an_exclusive_section_got_in_during_admission(made):
    ctx = _SimContext()
    sched = made(ctx, 2)
    real_capacity = ctx.capacity
    fired = []

    def capacity_then_exclusive():
        if not fired:
            fired.append(1)
            with sched._cond:
                sched._exclusive_held = True
        return real_capacity()

    ctx.capacity = capacity_then_exclusive
    stream = sched.submit(PROMPTS[1], 5, _Sampler())
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline and not fired:
        time.sleep(0.01)
    time.sleep(0.2)
    assert fired
    assert sched.counts() == (0, 1), "a reply was admitted inside the exclusive section"
    assert not any(e[0] == PROMPTS[1][0] and e[1] == 0 for call in ctx.calls for e in call)
    with sched._cond:
        sched._exclusive_held = False
        sched._dirty = True
        sched._cond.notify_all()
    out, reason = _drain(stream)
    assert (out, reason) == _reference(PROMPTS[1], 5)


def test_queued_requests_hear_they_wait_while_an_exclusive_section_drains(made, monkeypatch):
    monkeypatch.setattr(_slots, "WAIT_HEARTBEAT_S", 0.05)
    ctx = _SimContext()
    ctx.step_delay = 0.01
    sched = made(ctx, 1)
    running = sched.submit(PROMPTS[0], 150, _Sampler())
    next(running)
    statuses = []
    queued = sched.submit(PROMPTS[1], 3, _Sampler(), on_status=statuses.append)
    watcher = threading.Thread(target=lambda: [None for _ in queued], daemon=True)
    watcher.start()
    holder = threading.Thread(target=lambda: sched.exclusive().__enter__(), daemon=True)
    holder.start()
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline and sched._exclusive_waiting == 0:
        time.sleep(0.01)
    assert sched._exclusive_waiting == 1
    time.sleep(0.3)
    before = statuses.count(WAITING_FOR_MODEL_STATUS)
    deadline = time.monotonic() + 1
    while time.monotonic() < deadline and statuses.count(WAITING_FOR_MODEL_STATUS) <= before:
        time.sleep(0.02)
    after = statuses.count(WAITING_FOR_MODEL_STATUS)
    queued.close()
    _drain(running)
    assert after > before, "a queued request heard nothing while the exclusive section waited"


def test_a_failed_context_recreate_ends_the_running_and_the_waiting_reply(made):
    ctx = _SimContext(capacity=256, n_ctx_max=4096, grow=256)
    ctx.step_delay = 0.005
    sched = made(ctx, 2)

    real_recreate = ctx.recreate
    refusals = []

    def refuse_both_placements(target, offload_kqv):
        refusals.append((target, offload_kqv))
        if len(refusals) == 2:
            ctx.recreate = real_recreate
        ctx.cap = 0
        ctx.cells = {}
        raise RuntimeError("Not enough memory to create a context")

    ctx.recreate = refuse_both_placements
    running = sched.submit(PROMPTS[0], 150, _Sampler())
    next(running)
    growing = sched.submit(PROMPTS[1], 150, _Sampler())
    for stream in (running, growing):
        with pytest.raises(RuntimeError, match="Not enough memory"):
            _drain(stream)
    assert [offload for _target, offload in refusals] == [True, False]
    rec = _collect(sched, PROMPTS[2], 5)
    assert rec["out"] == _reference(PROMPTS[2], 5)[0]


class _Scorer:
    """Scores a token as a ScoredToken holding its row; raises at *fail_at*."""

    def __init__(self, fail_at=None):
        self.scored = []
        self.closed = 0
        self.fail_at = fail_at

    def score(self, row, token):
        from localm.inference.backends.llamacpp._logprobs import ScoredToken
        if self.fail_at is not None and len(self.scored) == self.fail_at:
            raise RuntimeError("llama.cpp returned no logits for output row 0")
        self.scored.append(token)
        return ScoredToken(token, -float(len(self.scored)), ((token, -1.0),))

    def close(self):
        self.closed += 1


def test_a_scored_reply_yields_scored_tokens_and_closes_its_scorer_once(made):
    from localm.inference.backends.llamacpp._logprobs import ScoredToken
    sched = made(_SimContext(), 2)
    scorer = _Scorer()
    rec = _collect(sched, PROMPTS[0], 50, sampler=_Sampler(eog_at=6), scorer=scorer)
    assert (rec["out"], rec["reason"]) == _reference(PROMPTS[0], 50, eog_at=6)
    assert all(isinstance(t, ScoredToken) for t in rec["out"])
    assert [t.logprob for t in rec["out"]] == [-1.0, -2.0, -3.0, -4.0, -5.0, -6.0]
    assert scorer.scored == rec["out"] and EOG not in scorer.scored
    assert scorer.closed == 1


def test_a_scoring_fault_ends_that_reply_only(made):
    sched = made(_SimContext(), 2)
    scorer = _Scorer(fail_at=2)
    results = {}

    def faulty():
        try:
            _collect(sched, PROMPTS[0], 20, scorer=scorer)
        except RuntimeError as e:
            results["error"] = str(e)
    _run_threads([faulty, lambda: _collect(sched, PROMPTS[1], 20, results=results, key="ok")])
    assert "no logits" in results["error"]
    assert results["ok"]["out"] == _reference(PROMPTS[1], 20)[0]
    assert scorer.closed == 1


def test_a_cancelled_reply_closes_its_scorer(made):
    ctx = _SimContext()
    sched = made(ctx, 1)
    scorer = _Scorer()
    with ctx.lock():
        running = sched.submit(PROMPTS[0], 30, _Sampler())
        queued = sched.submit(PROMPTS[1], 30, _Sampler(), scorer=scorer)
        queued.close()
    _drain(running)
    _drain(queued)
    assert scorer.closed == 1


def test_an_exclusive_wait_cancelled_by_its_stop_check_never_takes_the_section(made):
    ctx = _SimContext()
    ctx.step_delay = 0.01
    sched = made(ctx, 2)
    running = sched.submit(PROMPTS[0], 120, _Sampler())
    head = next(running)
    stop = threading.Event()
    outcome = {}

    def wait_for_section():
        try:
            with sched.exclusive(stop_requested=stop.is_set):
                outcome["entered"] = True
        except ExclusiveCancelled:
            outcome["cancelled"] = True
    waiter = threading.Thread(target=wait_for_section, daemon=True)
    waiter.start()
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline and sched._exclusive_waiting == 0:
        time.sleep(0.01)
    assert sched._exclusive_waiting == 1
    time.sleep(0.1)
    assert waiter.is_alive(), "the section was taken while a reply was still running"
    t0 = time.monotonic()
    stop.set()
    waiter.join(5)
    waited = time.monotonic() - t0
    assert not waiter.is_alive()
    assert outcome == {"cancelled": True}
    assert waited < 1, f"the cancel waited {waited:.1f}s for the exclusive section"
    assert (sched._exclusive_waiting, sched._exclusive_held) == (0, False)
    out, reason = _drain(running)
    assert ([head] + out, reason) == _reference(PROMPTS[0], 120)
    assert _collect(sched, PROMPTS[1], 5)["out"] == _reference(PROMPTS[1], 5)[0]


def test_an_exclusive_call_whose_stop_check_already_fired_does_not_wait(made):
    sched = made(_SimContext(), 2)
    with pytest.raises(ExclusiveCancelled):
        with sched.exclusive(stop_requested=lambda: True):
            raise AssertionError("entered the section")
    assert (sched._exclusive_waiting, sched._exclusive_held) == (0, False)
    with sched.exclusive(stop_requested=lambda: False):
        assert sched._exclusive_held


def test_the_stop_check_and_the_wait_status_run_without_the_scheduler_lock(made, monkeypatch):
    monkeypatch.setattr(_slots, "WAIT_HEARTBEAT_S", 0.05)
    ctx = _SimContext()
    ctx.step_delay = 0.01
    sched = made(ctx, 1)
    running = sched.submit(PROMPTS[0], 400, _Sampler())
    next(running)
    held_during = []
    beats = []
    polls = []

    def check():
        polls.append(1)
        held_during.append(sched._cond._is_owned())
        return len(polls) > 3

    def beat():
        held_during.append(sched._cond._is_owned())
        beats.append(1)
    with pytest.raises(ExclusiveCancelled):
        with sched.exclusive(on_wait=beat, stop_requested=check):
            pass
    running.close()
    _drain(running)
    assert beats and polls
    assert held_during and not any(held_during)


@pytest.mark.parametrize("where", ["stop_requested", "on_wait"])
def test_a_callback_that_raises_leaves_the_exclusive_counters_clean(made, where):
    ctx = _SimContext()
    ctx.step_delay = 0.01
    sched = made(ctx, 2)
    running = sched.submit(PROMPTS[0], 400, _Sampler())
    next(running)

    def boom(*_args):
        raise ValueError("callback failed")
    kw = {"stop_requested": lambda: False, "on_wait": None}
    kw[where] = boom
    with pytest.raises(ValueError, match="callback failed"):
        with sched.exclusive(**kw):
            raise AssertionError("entered the section")
    assert (sched._exclusive_waiting, sched._exclusive_held) == (0, False)
    running.close()
    _drain(running)
    assert _collect(sched, PROMPTS[1], 5)["out"] == _reference(PROMPTS[1], 5)[0]


def test_the_wait_status_repeats_only_once_per_heartbeat_while_polling_the_stop_check(
        made, monkeypatch):
    monkeypatch.setattr(_slots, "WAIT_HEARTBEAT_S", 30.0)
    ctx = _SimContext()
    ctx.step_delay = 0.01
    sched = made(ctx, 1)
    running = sched.submit(PROMPTS[0], 400, _Sampler())
    next(running)
    polls = []
    beats = []

    def check():
        polls.append(1)
        return len(polls) > 4
    with pytest.raises(ExclusiveCancelled):
        with sched.exclusive(on_wait=lambda: beats.append(1), stop_requested=check):
            pass
    running.close()
    _drain(running)
    assert len(polls) > 4
    assert len(beats) == 1


def test_a_reply_with_no_budget_waits_for_cells_a_budgeted_reply_holds(made):
    ceiling = 2048
    ctx = _SimContext(capacity=ceiling, n_ctx_max=ceiling)
    sched = made(ctx, 2)
    with ctx.lock():
        budgeted = sched.submit(PROMPTS[1], 900, _Sampler())
        unlimited = sched.submit(PROMPTS[0], 0, _Sampler())
    results = {}
    _run_threads([lambda: results.__setitem__("b", _drain(budgeted)),
                  lambda: results.__setitem__("u", _drain(unlimited))], timeout=60)
    assert results["b"] == _reference(PROMPTS[1], 900)
    out, reason = results["u"]
    assert reason == "length"
    assert out == _reference(PROMPTS[0], len(out))[0]
    assert len(PROMPTS[0]) + len(out) >= ceiling - 1, \
        f"the reply stopped at {len(out)} tokens while the other reply held cells"


def test_no_new_reply_is_admitted_while_a_reply_waits_for_cells(made):
    ceiling = 2048
    ctx = _SimContext(capacity=ceiling, n_ctx_max=ceiling)
    ctx.step_delay = 0.002
    sched = made(ctx, 3)
    with ctx.lock():
        budgeted = sched.submit(PROMPTS[1], 900, _Sampler())
        unlimited = sched.submit(PROMPTS[0], 0, _Sampler())
    results = {}
    threads = [threading.Thread(target=lambda: results.__setitem__("b", _drain(budgeted)),
                                daemon=True),
               threading.Thread(target=lambda: results.__setitem__("u", _drain(unlimited)),
                                daemon=True)]
    for t in threads:
        t.start()
    deadline = time.monotonic() + 10
    while (not any(getattr(s, "room_wait", False) for s in sched._slots)
           and time.monotonic() < deadline):
        time.sleep(0.001)
    assert any(getattr(s, "room_wait", False) for s in sched._slots),         "the reply never waited for cells"
    late = _collect(sched, PROMPTS[2], 5)
    for t in threads:
        t.join(30)
    assert late["out"] == _reference(PROMPTS[2], 5)[0]
    assert results["b"][1] == "length"
    b_last = max(i for i, call in enumerate(ctx.calls) if any(e[2] == 0 for e in call))
    late_first = min(i for i, call in enumerate(ctx.calls) if any(e[2] == 2 for e in call))
    assert late_first > b_last, "a new reply was admitted while a reply waited for cells"


def test_two_replies_with_no_budget_at_a_fixed_ceiling_both_end(made):
    ceiling = 2048
    ctx = _SimContext(capacity=ceiling, n_ctx_max=ceiling)
    sched = made(ctx, 2)
    with ctx.lock():
        streams = [sched.submit(PROMPTS[0], 0, _Sampler()),
                   sched.submit(PROMPTS[2], 0, _Sampler())]
    results = {}
    _run_threads([lambda i=i: results.__setitem__(i, _drain(streams[i])) for i in range(2)],
                 timeout=60)
    for i, prompt in enumerate((PROMPTS[0], PROMPTS[2])):
        out, reason = results[i]
        assert reason == "length"
        assert out == _reference(prompt, len(out))[0]
    assert max(len(p) + len(results[i][0])
               for i, p in enumerate((PROMPTS[0], PROMPTS[2]))) >= ceiling - 1


PROCESSING = "Processing prompt..."


class _SlowPromptContext(_SimContext):
    """A decode carrying more than *threshold* entries takes *slow* seconds."""

    def __init__(self, slow, threshold, **kw):
        super().__init__(**kw)
        self.slow = slow
        self.threshold = threshold
        self.slow_started = threading.Event()

    def decode(self, entries, stop=None):
        if len(entries) > self.threshold:
            self.slow_started.set()
            time.sleep(self.slow)
        return super().decode(entries, stop)


def test_a_long_prompt_step_keeps_the_running_reply_hearing_progress(made, monkeypatch):
    monkeypatch.setattr(_slots, "STEP_BEAT_S", 0.05, raising=False)
    ctx = _SlowPromptContext(slow=0.8, threshold=50)
    ctx.step_delay = 0.005
    sched = made(ctx, 2)
    statuses = []
    running = sched.submit(PROMPTS[0], 400, _Sampler(), on_status=statuses.append)
    first = next(running)
    results = {}
    t = threading.Thread(target=lambda: results.__setitem__("r", _drain(running)),
                         daemon=True)
    t.start()
    long_prompt = [1 + (i * 7) % (VOCAB - 1) for i in range(90)]
    rec = _collect(sched, long_prompt, 3)
    t.join(10)
    assert rec["out"] == _reference(long_prompt, 3)[0]
    assert ctx.slow_started.is_set()
    assert [first] + results["r"][0] == _reference(PROMPTS[0], 400)[0]
    assert statuses.count(_slots.GENERATING_STATUS) >= 3, statuses


def test_a_reply_cancelled_during_a_long_step_hears_progress_until_it_ends(made, monkeypatch):
    monkeypatch.setattr(_slots, "STEP_BEAT_S", 0.05, raising=False)
    ctx = _SlowPromptContext(slow=0.8, threshold=50)
    sched = made(ctx, 2)
    statuses = []
    long_prompt = [1 + (i * 5) % (VOCAB - 1) for i in range(90)]
    stream = sched.submit(long_prompt, 5, _Sampler(), on_status=statuses.append)
    assert ctx.slow_started.wait(5)
    stream.close()
    out, reason = _drain(stream)
    assert reason == "stop"
    assert PROCESSING in statuses, statuses


def test_a_short_step_sends_no_progress(made, monkeypatch):
    monkeypatch.setattr(_slots, "STEP_BEAT_S", 0.05, raising=False)
    ctx = _SimContext()
    ctx.step_delay = 0.15
    sched = made(ctx, 2)
    rec = _collect(sched, PROMPTS[0], 6)
    assert rec["statuses"] == [_slots.GENERATING_STATUS]


def test_progress_stops_once_a_decode_runs_past_its_limit(made, monkeypatch):
    monkeypatch.setattr(_slots, "STEP_BEAT_S", 0.05, raising=False)
    monkeypatch.setattr(_slots, "HEAVY_BEAT_LIMIT_S", 0.3, raising=False)
    ctx = _SlowPromptContext(slow=1.2, threshold=50)
    sched = made(ctx, 2)
    statuses = []
    stamps = []
    long_prompt = [1 + (i * 3) % (VOCAB - 1) for i in range(90)]
    stream = sched.submit(long_prompt, 5, _Sampler(),
                          on_status=lambda s: (statuses.append(s), stamps.append(time.monotonic())))
    assert ctx.slow_started.wait(5)
    t0 = time.monotonic()
    stream.close()
    _drain(stream)
    beats = [ts - t0 for s, ts in zip(statuses, stamps, strict=True) if s == PROCESSING]
    assert beats, "no progress was sent"
    assert max(beats) < 0.3 + 0.2, beats


class _ScopeContext(_SimContext):
    def __init__(self, **kw):
        super().__init__(**kw)
        self.events = []

    @contextlib.contextmanager
    def stderr_scope(self):
        self.events.append("scope-enter")
        try:
            yield
        finally:
            time.sleep(0.2)
            self.events.append("scope-exit")


def test_an_exclusive_section_starts_after_the_scheduler_left_its_stderr_scope(made):
    ctx = _ScopeContext()
    sched = made(ctx, 1)
    running = sched.submit(PROMPTS[0], 5, _Sampler())
    next(running)

    def hold():
        with sched.exclusive():
            ctx.events.append("exclusive")

    holder = threading.Thread(target=hold, daemon=True)
    holder.start()
    _drain(running)
    holder.join(10)
    assert not holder.is_alive()
    assert ctx.events.index("scope-exit") < ctx.events.index("exclusive"), ctx.events


class _CountingFitContext(_SimContext):
    def __init__(self, **kw):
        super().__init__(**kw)
        self.fit_calls = 0

    def vram_fit(self, target):
        self.fit_calls += 1
        return super().vram_fit(target)


def test_a_reply_paused_for_vram_does_not_probe_on_every_step(made):
    ctx = _CountingFitContext(capacity=2048, n_ctx_max=4096, base=2048, vram_fits=False)
    sched = made(ctx, 2)
    with ctx.lock():
        budgeted = sched.submit(PROMPTS[1], 900, _Sampler())
        unlimited = sched.submit(PROMPTS[0], 0, _Sampler())
    results = {}
    _run_threads([lambda: results.__setitem__("b", _drain(budgeted)),
                  lambda: results.__setitem__("u", _drain(unlimited))], timeout=60)
    assert results["b"] == _reference(PROMPTS[1], 900)
    out, reason = results["u"]
    assert reason == "length"
    assert out == _reference(PROMPTS[0], len(out))[0]
    assert len(PROMPTS[0]) + len(out) >= 4096 - 1
    assert ctx.fit_calls <= 10, f"{ctx.fit_calls} VRAM checks while one reply waited"


def test_an_idle_context_is_recreated_to_the_rightsize_plan(made):
    ctx = _SimContext(capacity=2048, n_ctx_max=4096, base=256, grow=256)
    ctx.rightsize_plan = (256, True)
    sched = made(ctx, 2)
    rec = _collect(sched, PROMPTS[0], 20)
    assert rec["out"] == _reference(PROMPTS[0], 20)[0]
    assert ctx.rightsize_calls and ctx.rightsize_calls[0][1] == 0
    assert ctx.recreated[0] == (256, True)


def test_no_rightsize_while_a_reply_is_running(made):
    ctx = _SimContext(capacity=2048, n_ctx_max=4096, base=256, grow=256)
    ctx.step_delay = 0.005
    sched = made(ctx, 2)
    first = sched.submit(PROMPTS[0], 150, _Sampler())
    next(first)
    calls_before = len(ctx.rightsize_calls)
    ctx.rightsize_plan = (256, True)
    rec = _collect(sched, PROMPTS[1], 20)
    _drain(first)
    assert rec["out"] == _reference(PROMPTS[1], 20)[0]
    assert len(ctx.rightsize_calls) == calls_before
    assert (256, True) not in ctx.recreated


def test_rightsize_falls_back_to_system_ram_when_vram_creation_fails(made):
    ctx = _SimContext(capacity=2048, n_ctx_max=4096, base=256, grow=256)
    ctx.rightsize_plan = (2048, True)
    ctx.recreate_fail = [(2048, True)]
    sched = made(ctx, 2)
    rec = _collect(sched, PROMPTS[0], 20)
    assert rec["out"] == _reference(PROMPTS[0], 20)[0]
    assert ctx.recreated[:2] == [(2048, True), (2048, False)]
    assert ctx.cap == 2048


def test_rightsize_counts_the_other_slots_cached_cells(made):
    ctx = _SimContext(capacity=2048, n_ctx_max=4096, base=256, grow=256)
    sched = made(ctx, 2)
    _collect(sched, PROMPTS[0], 20)
    cached = sum(len(s.kv) for s in sched._slots)
    assert cached > 0
    ctx.rightsize_calls.clear()
    _collect(sched, PROMPTS[1], 20)
    assert ctx.rightsize_calls[0][1] == cached


def _conversation_then_side_request(made, n_slots):
    """A 600-token conversation turn, a short side request that shares only its
    first 3 tokens, then the conversation's next turn."""
    ctx = _SimContext(capacity=2048, n_ctx_max=4096, base=256, grow=256)
    sched = made(ctx, n_slots)
    convo = [5, 3, 8] + [(i * 7) % 90 + 1 for i in range(600)]
    first = _collect(sched, convo, 20)
    side = [5, 3, 8, 44, 45, 46]
    ctx.rightsize_calls.clear()
    _collect(sched, side, 10)
    side_others = ctx.rightsize_calls[0][1]
    next_turn = convo + first["out"] + [11, 12, 13]
    statuses = []
    stream = sched.submit(next_turn, 10, _Sampler(), on_status=statuses.append)
    out, _ = _drain(stream)
    conv_slot = max(sched._slots, key=lambda s: len(s.kv))
    return ctx, sched, side_others, out, next_turn, conv_slot


def test_a_short_side_request_leaves_the_conversation_cache_whole(made, caplog):
    import logging
    with caplog.at_level(logging.INFO, logger="localm"):
        ctx, sched, side_others, out, next_turn, _slot = _conversation_then_side_request(made, 4)
    assert out == _reference(next_turn, 10)[0]
    lines = [r.getMessage() for r in caplog.records if "prefill starting" in r.getMessage()]
    reused = int(lines[-1].rsplit(", ", 1)[1].split()[0])
    assert reused >= 600, lines[-1]


def test_the_rightsize_beside_a_side_request_counts_the_conversation(made):
    _ctx, _sched, side_others, *_ = _conversation_then_side_request(made, 4)
    assert side_others >= 600


def test_a_prompt_that_continues_a_cache_still_takes_that_slot(made):
    ctx = _SimContext(capacity=2048, n_ctx_max=4096, base=256, grow=256)
    sched = made(ctx, 4)
    convo = [(i * 5) % 90 + 1 for i in range(300)]
    first = _collect(sched, convo, 15)
    seq = next(s.seq for s in sched._slots if s.kv)
    _collect(sched, convo + first["out"] + [7, 8], 5)
    assert max(sched._slots, key=lambda s: len(s.kv)).seq == seq


def _last_reused(caplog) -> int:
    lines = [r.getMessage() for r in caplog.records if "prefill starting" in r.getMessage()]
    return int(lines[-1].rsplit(", ", 1)[1].split()[0])


def test_a_follow_up_without_the_long_reply_keeps_its_slot(made, caplog):
    import logging
    ctx = _SimContext(capacity=4096, n_ctx_max=8192, base=256, grow=256)
    sched = made(ctx, 4)
    prompt = [(i * 3) % 90 + 1 for i in range(250)]
    _collect(sched, prompt, 1500)
    follow = prompt + [61, 62, 63]
    with caplog.at_level(logging.INFO, logger="localm"):
        rec = _collect(sched, follow, 10)
    assert rec["out"] == _reference(follow, 10)[0]
    assert _last_reused(caplog) == 250


def test_a_shrink_before_a_side_request_keeps_the_conversation_cache(made, caplog):
    import logging
    ctx = _SimContext(capacity=4096, n_ctx_max=8192, base=256, grow=256)
    sched = made(ctx, 4)
    convo = [5, 3, 8] + [(i * 7) % 90 + 1 for i in range(600)]
    first = _collect(sched, convo, 20)
    ctx.rightsize_plan = (1024, True)
    _collect(sched, [5, 3, 8, 44, 45, 46], 10)
    assert ctx.recreated[-1] == (1024, True)
    ctx.rightsize_plan = None
    next_turn = convo + first["out"] + [11, 12, 13]
    with caplog.at_level(logging.INFO, logger="localm"):
        rec = _collect(sched, next_turn, 10)
    assert rec["out"] == _reference(next_turn, 10)[0]
    assert _last_reused(caplog) >= 600
class _RateContext(_SimContext):
    """A simulated context whose decode rate and refresh plan come from a real
    LlamaCpp's _note_decode_rate and _rightsize_plan."""

    def __init__(self, **kw):
        super().__init__(**kw)
        from tests._bare_llama import make_bare_llama
        self.llm = make_bare_llama(_model_ptr=111, _ctx_ptr=222, _n_ctx=self.base,
                                   _ctx_capacity=self.cap, _offload_kqv=True)

    def note_decode(self, steps, seconds, depth):
        super().note_decode(steps, seconds, depth)
        self.llm._note_decode_rate(steps, seconds, depth)

    def rightsize(self, need, others):
        self.rightsize_calls.append((need, others))
        plan = self.llm._rightsize_plan(need, others)
        if plan is not None:
            self.llm._log_rightsize(*plan)
        return plan

    def recreate(self, target, offload_kqv):
        super().recreate(target, offload_kqv)
        self.llm._consume_decode_refresh()
        self.llm._ctx_capacity = target


def test_a_timed_reply_alone_reports_its_decode_steps(made):
    ctx = _SimContext()
    ctx.step_cost = 0.02
    sched = made(ctx, 2)
    rec = _collect(sched, PROMPTS[0], 40, timed=True)
    assert rec["out"] == _reference(PROMPTS[0], 40)[0]
    assert len(ctx.notes) == 1
    steps, seconds, depth = ctx.notes[0]
    assert steps == 38
    assert seconds == pytest.approx(38 * 0.02)
    first = len(PROMPTS[0])
    assert depth == pytest.approx(first + 37 / 2)


def test_an_untimed_reply_reports_nothing(made):
    ctx = _SimContext()
    ctx.step_cost = 0.02
    sched = made(ctx, 2)
    _collect(sched, PROMPTS[0], 40)
    assert ctx.notes == []


def test_a_scored_reply_reports_nothing(made):
    ctx = _SimContext()
    sched = made(ctx, 2)
    _collect(sched, PROMPTS[0], 40, scorer=_Scorer(), timed=True)
    assert ctx.notes == []


def test_two_concurrent_timed_replies_report_nothing(made):
    ctx = _SimContext()
    ctx.step_cost = 0.02
    sched = made(ctx, 2)
    budgets = [40, 120]
    with ctx.lock():
        streams = [sched.submit(PROMPTS[i], budgets[i], _Sampler(), timed=True) for i in range(2)]
    results = {}
    _run_threads([lambda i=i: results.__setitem__(i, _drain(streams[i])) for i in range(2)])
    for i in range(2):
        assert results[i] == _reference(PROMPTS[i], budgets[i])
    assert any(len(call) == 1 and call[0][2] == 1 for call in ctx.calls), \
        "the longer reply never decoded alone"
    assert ctx.notes == []


def test_the_depth_counts_the_cells_idle_slots_keep(made):
    ctx = _SimContext()
    ctx.step_cost = 0.02
    sched = made(ctx, 2)
    _collect(sched, PROMPTS[0], 40, timed=True)
    kept = sum(len(s.kv) for s in sched._slots)
    assert kept > 0
    _collect(sched, PROMPTS[1], 40, timed=True)
    assert sum(1 for s in sched._slots if s.kv) == 2
    _steps, _seconds, depth = ctx.notes[1]
    assert depth == pytest.approx(kept + len(PROMPTS[1]) + 37 / 2)


def test_a_reply_whose_context_grew_reports_nothing(made):
    ctx = _SimContext(capacity=256, n_ctx_max=4096, base=256, grow=256)
    ctx.step_cost = 0.02
    sched = made(ctx, 1)
    rec = _collect(sched, PROMPTS[0], 0, sampler=_Sampler(eog_at=700), timed=True)
    assert len(rec["out"]) == 700
    assert len(ctx.recreated) >= 2
    assert ctx.notes == []


def test_a_reply_that_overlapped_another_at_its_start_reports_nothing(made):
    ctx = _SimContext()
    ctx.step_cost = 0.02
    sched = made(ctx, 2)
    with ctx.lock():
        short = sched.submit(PROMPTS[0], 3, _Sampler(), timed=True)
        long = sched.submit(PROMPTS[1], 80, _Sampler(), timed=True)
    assert _drain(short)[0] == _reference(PROMPTS[0], 3)[0]
    assert _drain(long)[0] == _reference(PROMPTS[1], 80)[0]
    assert ctx.notes == []


def test_a_reply_ended_by_an_error_reports_nothing(made):
    ctx = _SimContext()
    ctx.step_cost = 0.02
    sched = made(ctx, 2)
    with pytest.raises(OSError):
        _collect(sched, PROMPTS[0], 80, sampler=_Sampler(raise_at=50), timed=True)
    assert ctx.notes == []


def test_one_slow_solo_reply_refreshes_the_idle_context_once(made, caplog, monkeypatch):
    monkeypatch.setattr(sys, "platform", "win32")
    ctx = _RateContext(capacity=2048, n_ctx_max=4096, base=2048, grow=256)
    sched = made(ctx, 2)
    ctx.step_cost = 0.02
    _collect(sched, PROMPTS[0], 40, timed=True)
    ctx.step_cost = 0.2
    _collect(sched, PROMPTS[0], 40, timed=True)
    assert ctx.llm._decode_refresh is not None
    assert ctx.recreated == []
    ctx.step_cost = 0.02
    with caplog.at_level(logging.INFO, logger="localm"):
        rec = _collect(sched, PROMPTS[1], 40, timed=True)
    assert rec["out"] == _reference(PROMPTS[1], 40)[0]
    assert ctx.recreated == [(2048, True)]
    assert ctx.llm._decode_refresh is None
    assert sum("recreating the 2048-token context" in r.getMessage()
               for r in caplog.records) == 1
    _collect(sched, PROMPTS[2], 40, timed=True)
    assert ctx.recreated == [(2048, True)]


def test_a_slow_solo_reply_off_windows_never_refreshes(made, monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")
    ctx = _RateContext(capacity=2048, n_ctx_max=4096, base=2048, grow=256)
    sched = made(ctx, 2)
    for cost in (0.02, 0.2, 0.02):
        ctx.step_cost = cost
        _collect(sched, PROMPTS[0], 40, timed=True)
    assert len(ctx.notes) == 3
    assert ctx.llm._decode_refresh is None and ctx.recreated == []


def test_a_due_refresh_waits_while_replies_run(made):
    ctx = _RateContext(capacity=2048, n_ctx_max=4096, base=2048, grow=256)
    ctx.step_delay = 0.002
    sched = made(ctx, 2)
    first = sched.submit(PROMPTS[0], 150, _Sampler(), timed=True)
    next(first)
    ctx.llm._decode_refresh = (4.0, 40.0)
    rec = _collect(sched, PROMPTS[1], 20, timed=True)
    assert rec["out"] == _reference(PROMPTS[1], 20)[0]
    assert ctx.recreated == []
    _drain(first)
    assert ctx.recreated == []
    _collect(sched, PROMPTS[2], 20, timed=True)
    assert ctx.recreated == [(2048, True)]


def _take_step(need, step, others):
    return step


def test_a_budgeted_reply_reserves_one_step_and_still_reaches_its_budget(made):
    ctx = _SimContext(capacity=256, n_ctx_max=4096, grow=256, vram_fits=lambda t: t <= 768)
    ctx.step_choice = _take_step
    sched = made(ctx, 2)
    rec = _collect(sched, PROMPTS[0], 1000)
    assert (rec["out"], rec["reason"]) == _reference(PROMPTS[0], 1000)
    step = len(PROMPTS[0]) + UNLIMITED_STEP + RESERVE_PAD
    assert ctx.step_calls == [(len(PROMPTS[0]) + 1000 + RESERVE_PAD, step, 0)]
    assert ctx.recreated == [(768, True), (1280, False)]


def test_a_reply_whose_budget_fits_is_reserved_whole(made):
    ctx = _SimContext(capacity=256, n_ctx_max=4096, grow=256, vram_fits=True)
    sched = made(ctx, 2)
    rec = _collect(sched, PROMPTS[0], 1000)
    assert (rec["out"], rec["reason"]) == _reference(PROMPTS[0], 1000)
    assert ctx.recreated == [(1280, True)]


def test_a_small_budget_never_asks_for_a_step(made):
    ctx = _SimContext(capacity=4096)
    ctx.step_choice = _take_step
    sched = made(ctx, 2)
    _collect(sched, PROMPTS[0], UNLIMITED_STEP)
    _collect(sched, PROMPTS[0], 0, sampler=_Sampler(eog_at=3))
    assert ctx.step_calls == []


def test_a_raising_step_check_reserves_the_whole_budget(made):
    ctx = _SimContext(capacity=256, n_ctx_max=4096, grow=256, vram_fits=True)

    def boom(need, step, others):
        raise RuntimeError("probe failed")
    ctx.step_choice = boom
    sched = made(ctx, 2)
    rec = _collect(sched, PROMPTS[0], 1000)
    assert (rec["out"], rec["reason"]) == _reference(PROMPTS[0], 1000)
    assert ctx.recreated == [(1280, True)]


def test_a_request_admitted_beside_a_running_reply_reserves_its_whole_budget(made):
    ctx = _SimContext(capacity=4096, n_ctx_max=4096)
    ctx.step_delay = 0.005
    ctx.step_choice = _take_step
    sched = made(ctx, 2)
    first = sched.submit(PROMPTS[0], 100, _Sampler())
    next(first)
    rec = _collect(sched, PROMPTS[1], 1000)
    _drain(first)
    assert rec["out"] == _reference(PROMPTS[1], 1000)[0]
    assert ctx.step_calls == []


def test_a_promised_reply_grows_beside_another_reply_and_neither_is_cut(made):
    ctx = _SimContext(capacity=256, n_ctx_max=2048, grow=256, vram_fits=lambda t: t <= 1536)
    ctx.step_delay = 0.001
    ctx.step_choice = _take_step
    sched = made(ctx, 2)
    first = sched.submit(PROMPTS[0], 900, _Sampler())
    got = [next(first)]
    rec = _collect(sched, PROMPTS[1], 700)
    rest, reason = _drain(first)
    assert (got + rest, reason) == _reference(PROMPTS[0], 900)
    assert (rec["out"], rec["reason"]) == _reference(PROMPTS[1], 700)
    assert ctx.recreated == [(768, True), (1536, True), (1792, False)]


def test_a_request_waits_rather_than_take_cells_promised_below_the_ceiling(made):
    ctx = _SimContext(capacity=256, n_ctx_max=1300, grow=256, vram_fits=lambda t: t <= 1280)
    ctx.step_delay = 0.001
    ctx.step_choice = _take_step
    sched = made(ctx, 2)
    first = sched.submit(PROMPTS[0], 900, _Sampler())
    got = [next(first)]
    results = {}
    waiter = threading.Thread(
        target=lambda: _collect(sched, PROMPTS[1], 600, results=results, key="b"),
        daemon=True)
    waiter.start()
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline and sched.counts()[1] == 0:
        time.sleep(0.005)
    assert sched.counts() == (1, 1)
    rest, reason = _drain(first)
    assert (got + rest, reason) == _reference(PROMPTS[0], 900)
    waiter.join(30)
    assert results["b"]["out"] == _reference(PROMPTS[1], 600)[0]


def test_a_reply_with_no_budget_waits_for_cells_promised_to_another(made):
    ctx = _SimContext(capacity=256, n_ctx_max=1900, grow=256, vram_fits=True)
    ctx.step_delay = 0.001
    ctx.step_choice = lambda need, step, others: step + 200
    sched = made(ctx, 2)
    first = sched.submit(PROMPTS[0], 900, _Sampler())
    got = [next(first)]
    unlimited = sched.submit(PROMPTS[1], 0, _Sampler())
    results = {}
    _run_threads([lambda: results.__setitem__("p", _drain(first)),
                  lambda: results.__setitem__("u", _drain(unlimited))], timeout=60)
    rest, reason = results["p"]
    assert (got + rest, reason) == _reference(PROMPTS[0], 900)
    out, reason = results["u"]
    assert reason == "length"
    assert out == _reference(PROMPTS[1], len(out))[0]
    assert len(PROMPTS[1]) + len(out) >= 1900 - 1


def test_a_promised_reply_whose_growth_fails_ends_with_the_error(made):
    ctx = _SimContext(capacity=256, n_ctx_max=4096, grow=256, vram_fits=lambda t: t <= 768)
    ctx.step_choice = _take_step
    ctx.recreate_fail = [(1280, False)]
    sched = made(ctx, 2)
    stream = sched.submit(PROMPTS[0], 1000, _Sampler())
    out = []
    with pytest.raises(RuntimeError, match="Not enough memory"):
        for tok in stream:
            out.append(tok)
    assert out == _reference(PROMPTS[0], len(out))[0]
    assert len(out) > UNLIMITED_STEP


def test_a_request_whose_growth_ram_cannot_hold_waits_for_the_running_reply(made):
    ctx = _SimContext(capacity=256, n_ctx_max=4096, grow=256, vram_fits=True)
    ctx.ram_fits = lambda target, offload_kqv: target <= 512
    sched = made(ctx, 2)
    first = sched.submit(PROMPTS[0], 400, _Sampler())
    got = [next(first)]
    second = sched.submit(PROMPTS[1], 400, _Sampler())
    results = {}
    _run_threads([lambda: results.__setitem__("a", _drain(first)),
                  lambda: results.__setitem__("b", _drain(second))], timeout=60)
    rest, reason = results["a"]
    assert (got + rest, reason) == _reference(PROMPTS[0], 400)
    assert results["b"] == _reference(PROMPTS[1], 400)
    assert ctx.recreated and all(target <= 512 for target, _kqv in ctx.recreated)


def test_a_running_reply_grows_as_far_as_ram_holds_beside_the_copy_of_its_cache(made):
    ctx = _SimContext(capacity=256, n_ctx_max=4096, grow=256, vram_fits=lambda t: t <= 512)
    ctx.copy_limit = 1 << 20
    ctx.ram_room = 2304
    ctx.step_choice = _take_step
    rec = _collect(made(ctx, 1), PROMPTS[0], 2000)
    assert (rec["out"], rec["reason"]) == _reference(PROMPTS[0], 2000)
    assert ctx.recreated == [(768, False), (1536, False), (2304, False)]
    assert (2304, False, 581) in ctx.ram_asks and (1536, False, 581) in ctx.ram_asks


def test_a_growth_that_fits_only_without_the_copy_decodes_the_cache_again(made):
    ctx = _SimContext(capacity=256, n_ctx_max=1024, grow=256, vram_fits=False)
    ctx.copy_limit = 1 << 20
    ctx.ram_room = 1024
    rec = _collect(made(ctx, 1), PROMPTS[0], 0)
    assert ctx.recreated == [(768, False), (1024, False)]
    assert ctx.ram_asks[-2:] == [(1024, False, 581), (1024, False, 0)]
    assert rec["out"] == _reference(PROMPTS[0], len(rec["out"]))[0]
    assert len(PROMPTS[0]) + len(rec["out"]) == 1025
    said = [str(s) for s in rec["statuses"]]
    progress = [i for i, s in enumerate(said) if s.startswith("Processing prompt... (")]
    assert progress and said[progress[-1]].endswith("(581 of 581 tokens)")
    assert "Generating response..." in said[progress[-1] + 1:]


def test_a_reply_promised_the_whole_window_stays_in_vram_while_it_is_short(made):
    ctx = _SimContext(capacity=256, n_ctx_max=65536, grow=256, vram_fits=lambda t: t <= 2048)

    def _like_llamacpp(need, step, others):
        small, full = ctx.target_ctx(step), ctx.target_ctx(need)
        return step if ctx.vram_fit(small) and not ctx.vram_fit(full) else need
    ctx.step_choice = _like_llamacpp
    rec = _collect(made(ctx, 1), PROMPTS[0], 60000, sampler=_Sampler(eog_at=300))
    assert len(rec["out"]) == 300 and rec["reason"] == "stop"
    assert ctx.recreated and all(kqv for _target, kqv in ctx.recreated)
    assert max(target for target, _k in ctx.recreated) <= 2048


def test_a_refused_growth_leaves_the_running_reply_going(made):
    ctx = _SimContext(capacity=256, n_ctx_max=4096, grow=256, vram_fits=True)
    ctx.keep_above = 1024
    ctx.step_choice = _take_step
    ctx.step_delay = 0.002
    sched = made(ctx, 2)
    small = sched.submit(PROMPTS[0], 200, _Sampler())
    got = [next(small)]
    big = sched.submit(PROMPTS[1], 1000, _Sampler())
    results = {}

    def _big():
        try:
            _drain(big)
        except ContextCapacityExceededError as exc:
            results["big"] = exc
    _run_threads([lambda: results.__setitem__("small", _drain(small)), _big], timeout=60)
    rest, reason = results["small"]
    assert (got + rest, reason) == _reference(PROMPTS[0], 200)
    assert isinstance(results["big"], ContextCapacityExceededError)
    assert ctx.cap <= 1024 and any(target > 1024 for target, _k in ctx.recreated)


def test_a_growth_vram_cannot_create_is_made_in_system_ram_at_the_same_size(made):
    ctx = _SimContext(capacity=256, n_ctx_max=1024, grow=256, vram_fits=True)
    ctx.recreate_fail = [(768, True)]
    sched = made(ctx, 1)
    rec = _collect(sched, PROMPTS[0], 0)
    assert ctx.recreated[:2] == [(768, True), (768, False)]
    assert rec["reason"] == "length" and len(rec["out"]) > 256
    assert rec["out"] == _reference(PROMPTS[0], len(rec["out"]))[0]


def test_a_promised_reply_whose_growth_ram_cannot_hold_ends_there_and_the_next_completes(made):
    ctx = _SimContext(capacity=256, n_ctx_max=4096, grow=256,
                      vram_fits=lambda t: t <= 1536)
    ctx.ram_fits = lambda target, offload_kqv: target <= 1536
    ctx.step_choice = _take_step
    ctx.step_delay = 0.002
    sched = made(ctx, 2)
    first = sched.submit(PROMPTS[0], 2000, _Sampler())
    got = [next(first)]
    second = sched.submit(PROMPTS[1], 700, _Sampler())
    results = {}
    _run_threads([lambda: results.__setitem__("a", _drain(first)),
                  lambda: results.__setitem__("b", _drain(second))], timeout=90)
    rest, reason = results["a"]
    out = got + rest
    assert reason == "length" and out == _reference(PROMPTS[0], len(out))[0]
    assert 768 < len(PROMPTS[0]) + len(out) <= 1536
    assert results["b"] == _reference(PROMPTS[1], 700)
    assert not [target for target, _k in ctx.recreated if target > 1536]


def test_a_growth_refused_with_the_context_kept_ends_the_reply_with_length(made):
    ctx = _SimContext(capacity=256, n_ctx_max=4096, grow=256, vram_fits=lambda t: t <= 768)
    ctx.step_choice = _take_step
    ctx.recreate_keep = [(1280, False)]
    sched = made(ctx, 2)
    rec = _collect(sched, PROMPTS[0], 1000)
    assert rec["reason"] == "length"
    assert 0 < len(rec["out"]) < 1000
    assert rec["out"] == _reference(PROMPTS[0], len(rec["out"]))[0]
    assert ctx.cap == 768
    assert _window_short(rec) == [{"have": 768, "wanted": 1280}]
    again = _collect(sched, PROMPTS[1], 8)
    assert (again["out"], again["reason"]) == _reference(PROMPTS[1], 8)
    assert _window_short(again) == []


def _window_short(rec):
    return [{k: int(v) for k, v in st.args.items()} for st in rec["statuses"]
            if getattr(st, "code", None) == "window_short"]


def test_a_reply_with_no_budget_whose_growth_is_refused_says_the_window_is_short(made):
    ctx = _SimContext(capacity=256, n_ctx_max=4096, grow=256, vram_fits=True)
    ctx.keep_above = 768
    sched = made(ctx, 1)
    rec = _collect(sched, PROMPTS[0], 0)
    assert rec["reason"] == "length" and 256 < len(rec["out"]) <= 768
    assert rec["out"] == _reference(PROMPTS[0], len(rec["out"]))[0]
    assert ctx.cap == 768
    assert _window_short(rec) == [{"have": 768, "wanted": 1280}]


def test_a_reply_that_fills_the_models_trained_window_says_nothing_of_the_window(made):
    ctx = _SimContext(capacity=256, n_ctx_max=768, grow=256, vram_fits=True)
    ctx.by_memory = False
    sched = made(ctx, 1)
    full = _collect(sched, PROMPTS[0], 0)
    assert full["reason"] == "length" and ctx.cap == 768
    assert full["out"] == _reference(PROMPTS[0], len(full["out"]))[0]
    assert _window_short(full) == []


def test_a_reply_at_a_ceiling_memory_sets_says_the_window_is_short(made):
    ctx = _SimContext(capacity=256, n_ctx_max=768, grow=256, vram_fits=True)
    sched = made(ctx, 1)
    full = _collect(sched, PROMPTS[0], 0)
    assert full["reason"] == "length" and ctx.cap == 768
    assert full["out"] == _reference(PROMPTS[0], len(full["out"]))[0]
    assert _window_short(full) == [{"have": 768, "wanted": 1280}]


def test_a_reply_that_reaches_its_budget_says_nothing_of_the_window(made):
    ctx = _SimContext(capacity=256, n_ctx_max=768, grow=256, vram_fits=True)
    sched = made(ctx, 1)
    budget = _collect(sched, PROMPTS[1], 40)
    assert (budget["out"], budget["reason"]) == _reference(PROMPTS[1], 40)
    assert _window_short(budget) == []


def test_a_reply_cut_because_its_decode_finds_no_cells_says_the_window_is_short(made):
    ctx = _SimContext(capacity=1024, n_ctx_max=1024, grow=256, vram_fits=True)
    ctx.fail = lambda entries: 1 if any(seq == 0 and pos >= 40
                                        for _t, pos, seq, _w in entries) else 0
    sched = made(ctx, 1)
    rec = _collect(sched, PROMPTS[0], 200)
    assert rec["reason"] == "length" and 0 < len(rec["out"]) < 200
    assert [w["have"] for w in _window_short(rec)] == [1024]


def test_a_step_context_that_vram_cannot_hold_is_created_in_system_ram(made):
    ctx = _SimContext(capacity=256, n_ctx_max=4096, grow=256, vram_fits=lambda t: t <= 768)
    ctx.step_choice = _take_step
    ctx.recreate_fail = [(768, True)]
    sched = made(ctx, 2)
    rec = _collect(sched, PROMPTS[0], 1000)
    assert (rec["out"], rec["reason"]) == _reference(PROMPTS[0], 1000)
    assert ctx.recreated == [(768, True), (1280, False)]


def test_a_promised_growth_that_vram_cannot_hold_continues_in_system_ram(made):
    ctx = _SimContext(capacity=256, n_ctx_max=4096, grow=256, vram_fits=lambda t: t <= 1280)
    ctx.step_choice = _take_step
    ctx.recreate_fail = [(1280, True)]
    sched = made(ctx, 2)
    rec = _collect(sched, PROMPTS[0], 1000)
    assert (rec["out"], rec["reason"]) == _reference(PROMPTS[0], 1000)
    assert ctx.recreated == [(768, True), (1280, True), (1280, False)]


def test_a_promised_reply_beside_another_without_a_ceiling(made):
    ctx = _SimContext(capacity=256, n_ctx_max=None, grow=256, vram_fits=lambda t: t <= 1536)
    ctx.step_delay = 0.001
    ctx.step_choice = _take_step
    sched = made(ctx, 2)
    first = sched.submit(PROMPTS[0], 900, _Sampler())
    got = [next(first)]
    rec = _collect(sched, PROMPTS[1], 700)
    rest, reason = _drain(first)
    assert (got + rest, reason) == _reference(PROMPTS[0], 900)
    assert (rec["out"], rec["reason"]) == _reference(PROMPTS[1], 700)
    assert (1792, False) in ctx.recreated


def test_a_promised_reply_cancelled_after_it_grew_frees_its_cells(made):
    ctx = _SimContext(capacity=256, n_ctx_max=1100, grow=256, vram_fits=lambda t: t <= 768)
    ctx.step_choice = _take_step
    ctx.step_delay = 0.002
    sched = made(ctx, 2)
    stream = sched.submit(PROMPTS[0], 1000, _Sampler())
    got = [next(stream) for _ in range(UNLIMITED_STEP + 100)]
    assert got == _reference(PROMPTS[0], len(got))[0]
    assert (1100, False) in ctx.recreated
    stream.close()
    rest, reason = _drain(stream)
    assert reason == "stop"
    rec = _collect(sched, PROMPTS[1], 1000)
    assert (rec["out"], rec["reason"]) == _reference(PROMPTS[1], 1000)
    assert sched.counts() == (0, 0)


def test_two_requests_queued_while_idle_step_only_the_first(made):
    ctx = _SimContext(capacity=256, n_ctx_max=4096, grow=256, vram_fits=True)
    ctx.step_choice = _take_step
    ctx.step_delay = 0.001
    sched = made(ctx, 2)
    with ctx.lock():
        first = sched.submit(PROMPTS[0], 900, _Sampler())
        second = sched.submit(PROMPTS[1], 900, _Sampler())
    results = {}
    _run_threads([lambda: results.__setitem__("a", _drain(first)),
                  lambda: results.__setitem__("b", _drain(second))], timeout=60)
    assert results["a"] == _reference(PROMPTS[0], 900)
    assert results["b"] == _reference(PROMPTS[1], 900)
    assert len(ctx.step_calls) == 1


class _TracingSampler(_Sampler):
    """Writes llama.cpp's lazy-grammar trace line, carrying *piece*, to fd 2
    for every token it picks, as a native grammar sampler does."""

    def __init__(self, piece, **kw):
        super().__init__(**kw)
        self.piece = piece
        self.writes = 0

    def pick(self, token):
        os.write(2, f"Grammar still awaiting trigger after token {token} "
                    f"(`{self.piece}`)\n".encode())
        self.writes += 1
        return super().pick(token)


def test_a_privacy_reply_joining_a_running_reply_keeps_its_text_out_of_the_debug_log(
        made, monkeypatch, tmp_path):
    from localm import audit, debuglog
    log = tmp_path / "debug.log"
    monkeypatch.setattr(debuglog, "_stable_console_stream", lambda: None)
    monkeypatch.setattr(
        debuglog, "native_stderr_target",
        lambda: os.open(str(log), os.O_WRONLY | os.O_APPEND | os.O_CREAT
                          | getattr(os, "O_BINARY", 0)))
    monkeypatch.setattr(debuglog, "debug_enabled", lambda: True)
    monkeypatch.setenv(audit.MODE_ENV_VAR, "full")
    monkeypatch.setattr(audit, "_active_coder_privacy_count", 0)
    monkeypatch.setattr(audit, "_inherited_coder_privacy", None)
    assert debuglog.debug_content_enabled() is True

    ctx = _SimContext()
    ctx.step_delay = 0.005
    ctx.stderr_scope = debuglog.dedup_native_stderr
    sched = made(ctx, 2)
    full_sampler = _TracingSampler("full mode reply")
    first = sched.submit(PROMPTS[0], 200, full_sampler)
    next(first)
    private_sampler = _TracingSampler("ZQX private reply")
    with audit.request_privacy(True):
        out, reason = _drain(sched.submit(PROMPTS[1], 5, private_sampler))
    assert (out, reason) == _reference(PROMPTS[1], 5)
    _drain(first)
    sched.close(timeout=10)

    data = log.read_bytes()
    assert private_sampler.writes >= len(out) == 5
    assert data.count(b"Grammar still awaiting trigger after token ") == (
        full_sampler.writes + private_sampler.writes), data
    assert b"ZQX" not in data, data


def test_a_reply_past_vram_grows_with_its_kv_cache_in_system_ram(made):
    ctx = _SimContext(capacity=256, n_ctx_max=4096, grow=256, vram_fits=lambda t: t <= 768)
    sched = made(ctx, 2)
    rec = _collect(sched, PROMPTS[0], 1000)
    assert (rec["out"], rec["reason"]) == _reference(PROMPTS[0], 1000)
    assert [r for r in ctx.recreated if r[1] is False]


def test_a_promised_reply_past_vram_grows_with_its_kv_cache_in_system_ram(made):
    ctx = _SimContext(capacity=256, n_ctx_max=4096, grow=256, vram_fits=lambda t: t <= 768)
    ctx.step_choice = _take_step
    sched = made(ctx, 2)
    rec = _collect(sched, PROMPTS[0], 1000)
    assert (rec["out"], rec["reason"]) == _reference(PROMPTS[0], 1000)
    assert (1280, False) in ctx.recreated


def test_a_promised_reply_ram_cannot_hold_whole_grows_as_far_as_ram_holds(made):
    ctx = _SimContext(capacity=256, n_ctx_max=4096, grow=256, vram_fits=lambda t: t <= 768)
    ctx.ram_fits = lambda target, offload_kqv: offload_kqv or target <= 1024
    ctx.step_choice = _take_step
    sched = made(ctx, 2)
    rec = _collect(sched, PROMPTS[0], 2000)
    ref, _ = _reference(PROMPTS[0], 2000)
    assert (1024, False) in ctx.recreated
    assert not [r for r in ctx.recreated if r[0] > 1024]
    assert rec["out"] == ref[:len(rec["out"])]
    assert len(PROMPTS[0]) + len(rec["out"]) > 768
    assert rec["reason"] == "length" and _window_short(rec)


def test_a_promised_reply_with_no_ram_for_a_larger_context_ends_and_says_why(made):
    ctx = _SimContext(capacity=256, n_ctx_max=4096, grow=256, vram_fits=lambda t: t <= 768)
    ctx.ram_fits = lambda target, offload_kqv: offload_kqv
    ctx.step_choice = _take_step
    sched = made(ctx, 2)
    rec = _collect(sched, PROMPTS[0], 1000)
    ref, _ = _reference(PROMPTS[0], 1000)
    assert not [r for r in ctx.recreated if r[1] is False]
    assert rec["out"] == ref[:len(rec["out"])]
    assert rec["reason"] == "length"
    assert _window_short(rec) and _window_short(rec)[0]["have"] == 768


def test_a_promised_reply_whose_promise_is_above_the_ceiling_grows_to_the_ceiling(made):
    ctx = _SimContext(capacity=256, n_ctx_max=4096, grow=256)

    def _vram_then_the_ceiling_falls(target):
        if target > 512:
            ctx.max = 1024
            return False
        return True
    ctx.vram_fits = _vram_then_the_ceiling_falls
    ctx.step_choice = _take_step
    sched = made(ctx, 2)
    rec = _collect(sched, PROMPTS[0], 2000)
    ref, _ = _reference(PROMPTS[0], 2000)
    assert (1024, False) in ctx.recreated
    assert rec["out"] == ref[:len(rec["out"])]
    assert len(PROMPTS[0]) + len(rec["out"]) > 900
    assert rec["reason"] == "length"
