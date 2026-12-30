# SPDX-License-Identifier: AGPL-3.0-or-later
"""Whether something took graphics memory while a model was loading: what the drivers call free before the
load and, once the failed one is gone, after it, and what of LocaLM itself lay on the cards then."""

from __future__ import annotations

import threading
import time
from typing import Callable, NamedTuple, Optional

from localm.inference.backends.base import ModelLoadCancelled

#: A card with this much less free than before the load has been taken from.
TAKEN_BYTES = 256 * 1024 ** 2
#: Two readings this close to each other, ``STILL_S`` apart, say that the memory stands still.
STILL_BYTES = 64 * 1024 ** 2
STILL_S = 0.5
#: How long to wait for that.
AT_MOST_S = 10.0


class Before(NamedTuple):
    """``free`` bytes of each card by its number, and the names of LocaLM's ``own`` models beside the load."""

    free: dict
    own: frozenset


def own_beside(runner: object = None) -> frozenset:
    """What this process has loaded beside the model of *runner*: a name for each. Takes no lock."""
    from localm.inference import embedder, reranker, speech
    from localm.vram import loaded_native_media_runtimes
    from ._runner import others_alive
    names = {f"the {name}" for name in loaded_native_media_runtimes()}
    names.update(name for name, model in (
        ("the embedding model", getattr(embedder, "_EMBEDDER", None)),
        ("the reranker model", getattr(reranker, "_RERANKER", None)),
        ("the speech model", getattr(speech, "_ENGINE", None))) if model is not None)
    if others_alive(runner):
        names.add("another chat model")
    return frozenset(names)


def at_rest(read: Callable[[], dict], cancel: Optional[threading.Event] = None) -> dict:
    """``read()``, the free bytes of each card, once they stand still, or as they are after ``AT_MOST_S``.
    {} when they cannot be read. Raises ModelLoadCancelled when *cancel* is set."""
    until, last = time.monotonic() + AT_MOST_S, read()
    while last and time.monotonic() < until:
        if (cancel or threading.Event()).wait(STILL_S):
            raise ModelLoadCancelled("the model load was superseded")
        now = read()
        if now.keys() == last.keys() and all(abs(now[i] - free) <= STILL_BYTES for i, free in last.items()):
            return now
        last = now
    return last


def taken(before: dict, now: dict, cards: Optional[set] = None) -> dict:
    """``{card: bytes}`` of the cards with clearly less free *now* than *before*, of *cards* when given."""
    return {i: free - now[i] for i, free in before.items()
            if i in now and (not cards or i in cards) and free - now[i] > TAKEN_BYTES}
