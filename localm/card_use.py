# SPDX-License-Identifier: AGPL-3.0-or-later
"""The graphics cards one engine process sees.

The parent chooses the cards of a load and builds the environment that shows them and no other one
(``discover.shown_cards``); the process narrows itself to them as its first act (:func:`enter`).
Inside it the cards count from 0, in the order given."""

from __future__ import annotations

import os
import sys
from typing import Optional

from localm.debuglog import logger

_entered = False


def entries(name: str) -> list:
    """The cards visibility variable *name* lists in this process, [] when it is unset or empty."""
    return [e.strip() for e in os.environ.get(name, "").split(",") if e.strip()]


def enter(env: Optional[dict]) -> None:
    """Show this process only the cards of *env* (``discover.shown_cards``; None: nothing is changed). Raises
    RuntimeError when PyTorch or the llama.cpp runtime is loaded already: they no longer read it."""
    global _entered
    if not env:
        return
    loader = sys.modules.get("localm.inference.backends.llamacpp._loader")
    if "torch" in sys.modules or (loader is not None and loader.native_lib_loaded()):
        raise RuntimeError("the graphics cards of this process cannot be chosen any more: its engine is loaded")
    for name, value in env.items():
        if value is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = value
    _entered = True
    logger.debug("cards shown to this process: %s", env)


def entered() -> bool:
    """Whether :func:`enter` narrowed this process."""
    return _entered


def divide(need: int, free: list, shares: Optional[list], spare: int) -> Optional[list]:
    """How many bytes of a model of *need* bytes each card may take when an engine fills them one after
    another: its part of *need* by *shares*, without them by *free* (the bytes each has to give),
    and *spare* for the piece that no longer fits, at least twice the largest piece; the last card all it
    has. None when the cards cannot hold the model that way or one has less than *spare*: an engine goes
    past such a card. Then each may take all it has."""
    parts = shares or free
    total = sum(parts)
    if need <= 0 or total <= 0:
        return None
    caps = [min(have, int(need * part / total) + spare) for have, part in zip(free, parts, strict=True)]
    caps[-1] = free[-1]
    return caps if min(caps[:-1], default=spare) >= spare and sum(caps) >= need + spare * len(caps) else None
