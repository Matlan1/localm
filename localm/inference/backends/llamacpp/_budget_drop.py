# SPDX-License-Identifier: AGPL-3.0-or-later
"""Whether a loaded model's Windows video memory budget fell, whether other
processes' VRAM grew with it, and how much of the model's memory Windows moved
out of VRAM since: the budget fell after the model's last context creation, and
this process's shared GPU memory grew past a threshold since."""

from __future__ import annotations

import threading
from typing import Optional


class BudgetDropTracker:
    """Readings of a loaded model's video memory budget and shared GPU memory,
    taken at each context creation (:meth:`rebase`) and at each budget change
    or check (:meth:`observe`).

    ``base_budget`` is the budget at the first reading; a later reading or
    rebase raises it to a higher budget, and a rebase lowers it to a budget at
    most *spill_bytes* lower. ``low`` is True while the latest budget is more
    than *spill_bytes* below ``base_budget``. ``dropped`` is True from the
    first low reading until a reading that is not low finds shared GPU memory
    back within *spill_bytes* of ``base_shared``. ``evicted`` is the largest
    growth of shared GPU memory over ``base_shared`` seen while ``dropped``,
    counted only above *spill_bytes*; 0 otherwise. ``base_shared`` is the
    shared GPU memory at the last rebase that found no drop under way; a rebase
    during a drop moves it by the change of shared GPU memory since the reading
    before it, so this process's own change at a context creation is never
    counted as moved out. ``shared`` is the latest shared GPU memory reading.
    ``budget`` is the latest budget. ``others`` is the latest reading of the
    VRAM every other process holds, ``base_others`` that reading at the last
    rebase or reading that found no drop under way; :attr:`by_other` says
    whether a drop came with their growth. Every method takes the tracker's lock, so
    readings from a watch thread and checks from the worker's thread never
    interleave. Never raises."""

    def __init__(self, spill_bytes: int):
        self._spill = int(spill_bytes)
        self._lock = threading.Lock()
        self.base_budget: Optional[int] = None
        self.base_shared: Optional[int] = None
        self.budget: Optional[int] = None
        self.shared: Optional[int] = None
        self.dropped = False
        self.low = False
        self.evicted = 0
        self.others: Optional[int] = None
        self.base_others: Optional[int] = None

    @property
    def by_other(self) -> Optional[bool]:
        """Whether the drop under way came with other processes' VRAM growing
        more than *spill_bytes* over ``base_others``: False with no drop,
        None when either reading of other processes' VRAM is missing."""
        with self._lock:
            if not self.dropped:
                return False
            if self.others is None or self.base_others is None:
                return None
            return self.others - self.base_others > self._spill

    def _take_others(self, others: Optional[int]) -> None:
        if others is not None:
            self.others = others
            if not self.dropped:
                self.base_others = others

    def _take_budget(self, budget: int, lower_by: int) -> None:
        self.budget = budget
        if self.base_budget is None or budget > self.base_budget or (
                self.base_budget - lower_by <= budget):
            self.base_budget = budget
        self.low = budget < self.base_budget - self._spill
        if self.low:
            self.dropped = True

    def rebase(self, reading: Optional[tuple[int, int]], shared: Optional[int],
               others: Optional[int] = None) -> None:
        """Take *reading* (``(budget, usage)`` bytes, or None), *shared*
        (bytes, or None) and *others* (other processes' VRAM in bytes, or
        None) right after a context creation. A budget more than
        *spill_bytes* below ``base_budget`` is a drop, not a new base; while a
        drop is under way ``evicted`` is kept and ``base_shared`` moves by the
        change of *shared* since the previous reading."""
        with self._lock:
            if reading:
                self._take_budget(reading[0], self._spill)
            if not self.dropped:
                self.base_shared = shared
                self.evicted = 0
            elif (shared is not None and self.shared is not None
                  and self.base_shared is not None):
                self.base_shared += shared - self.shared
            self.shared = shared
            self._take_others(others)

    def observe(self, reading: Optional[tuple[int, int]], shared: Optional[int],
                others: Optional[int] = None) -> int:
        """Record a later *reading*, *shared* and *others*; returns the bytes
        newly found pushed out by this reading (0 when none or no more than
        before)."""
        with self._lock:
            if shared is not None:
                self.shared = shared
            if reading:
                self._take_budget(reading[0], 0)
            self._take_others(others)
            if not self.dropped:
                return 0
            moved = (None if shared is None or self.base_shared is None
                     else shared - self.base_shared)
            if not self.low and (moved is None or moved <= self._spill):
                self.dropped = False
                self.evicted = 0
                self._take_others(others)
                return 0
            if moved is None or moved <= self._spill or moved <= self.evicted:
                return 0
            grew, self.evicted = moved - self.evicted, moved
            return grew
