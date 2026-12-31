# SPDX-License-Identifier: AGPL-3.0-or-later
"""Whether something took graphics memory while a model was loading: what the drivers call free before the
load and, once the failed one is gone, after it, and what of LocaLM itself lay on the cards then."""

from __future__ import annotations

import sys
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

_EMBEDDING, _RERANKER = "the embedding model", "the reranker model"
#: What of LocaLM holds the same memory for as long as it is loaded.
_SAME_SIZE = frozenset({_EMBEDDING, _RERANKER})


class Before(NamedTuple):
    """``free`` bytes of each card by its number, and the names of LocaLM's ``own`` models beside the load."""

    free: dict
    own: frozenset


def _search_model(name: str, model: object) -> str:
    """*name* for a GGUF *model*, whose memory is given out when it loads; another one for PyTorch's, which
    takes more as it works; "" for none."""
    if model is None:
        return ""
    return name if str(getattr(model, "model_path", "")).lower().endswith(".gguf") else f"{name} of PyTorch"


def own_beside(backend: object = None) -> frozenset:
    """What LocaLM has on the cards beside the model of *backend*: a name for each."""
    from localm.inference import embedder, engine, reranker, speech
    from localm.vram import loaded_native_media_runtimes, other_media_jobs
    comfy = sys.modules.get("localm.media.comfy_client")
    names = {name for name, held in (
        (_search_model(_EMBEDDING, embedder._EMBEDDER), True),
        (_search_model(_RERANKER, reranker._RERANKER), True),
        ("the speech model", speech._ENGINE is not None),
        ("another chat model", engine.others_loaded(backend)),
        ("a picture, music or video job", other_media_jobs() > 0),
        ("ComfyUI", bool(getattr(comfy, "_spawned_procs", None)))) if held and name}
    from localm.discover import load_card_numbers
    media = loaded_native_media_runtimes(cards=load_card_numbers())
    return frozenset(names).union(f"the {name}" for name in media)


def by_another(before: frozenset, now: frozenset) -> bool:
    """Whether what was taken cannot have been LocaLM: nothing of it came beside the load, and what lay
    there (:func:`own_beside`) keeps its size."""
    return now <= before <= _SAME_SIZE


def at_rest(read: Callable[[], dict], given_up: Callable[[], bool] = lambda: False) -> dict:
    """``read()``, the free bytes of each card, once they stand still, or as they are after ``AT_MOST_S``.
    {} when they cannot be read. Raises ModelLoadCancelled once *given_up* says so."""
    until, last = time.monotonic() + AT_MOST_S, read()
    while last and time.monotonic() < until:
        time.sleep(STILL_S)
        if given_up():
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
