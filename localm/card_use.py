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


def identity(number: int, cfg: dict | None = None) -> object:
    """The card with *number* as the settings *cfg* (the saved ones when None) know it now: the
    number, or ``(number, id)`` where ``gpu_choice`` keeps an id of it."""
    from localm.config import load_config
    kept = (cfg if cfg is not None else load_config()).get("gpu_choice")
    ids = kept.get("ids") if isinstance(kept, dict) else None
    ids = ids if isinstance(ids, dict) else {}
    return (number, ids[str(number)]) if ids.get(str(number)) else number


def is_chosen(card: object) -> bool:
    """Whether *card*, an :func:`identity`, is one of the chosen cards (gpu_split_indices, else
    main_gpu_index), True when none is chosen. A card of which both have an id is told by it, so
    one whose number changed stays the same card."""
    from localm.config import load_config
    cfg = load_config()
    numbers = cfg.get("gpu_split_indices") or [cfg.get("main_gpu_index")]
    if numbers == [None]:
        return True
    return any(_same_card(card, identity(n, cfg)) for n in numbers if n is not None)


def choice() -> tuple:
    """The cards the person chose, as the settings have them now, to compare a running engine with:
    ``("split", cards, shares)``, without ticked cards ``("main", card)``, () for none. A card is its
    number, or ``(number, id)`` where ``gpu_choice`` keeps an id of it."""
    from localm.config import load_config
    cfg = load_config()

    def card(number: int) -> object:
        return identity(number, cfg)
    split, main = cfg.get("gpu_split_indices"), cfg.get("main_gpu_index")
    if isinstance(split, list) and split:
        return ("split", tuple(card(n) for n in split), tuple(cfg.get("gpu_split_ratios") or ()))
    return () if main is None else ("main", card(main))


def _same_card(a: object, b: object) -> bool:
    """Whether *a* and *b*, cards of a :func:`choice`, are one card: by their ids when both have one of the
    same kind (a UUID, a slot), else by their numbers. A reading that leaves out the ids changes no card."""
    (one, its), (two, other) = ((x if isinstance(x, tuple) else (x, "")) for x in (a, b))
    return its == other if its and other and its[:4] == other[:4] else one == two


def _same_choice(a: tuple, b: tuple) -> bool:
    if a[:1] != b[:1] or a[2:] != b[2:]:
        return False
    if a[:1] != ("split",):
        return a[1:] == b[1:] or (bool(a[1:]) and bool(b[1:]) and _same_card(a[1], b[1]))
    return len(a[1]) == len(b[1]) and all(map(_same_card, a[1], b[1]))


def moved(since: object) -> bool:
    """Whether other cards were chosen since *since*, the :func:`choice` an engine was started with;
    False for anything else (an engine that uses no chosen card) and while the settings cannot be read."""
    if not isinstance(since, tuple):
        return False
    from localm.config import ConfigReadSlow
    try:
        return not _same_choice(choice(), since)
    except (ConfigReadSlow, OSError) as e:
        logger.debug("the chosen graphics cards could not be read: %s", e)
        return False


def apart(since: object) -> bool:
    """Whether an engine started with the :func:`choice` *since* lies on none of the cards chosen now."""
    def cards(chosen: tuple) -> tuple:
        return chosen[1] if chosen[0] == "split" else (chosen[1],)
    now = choice()
    return bool(isinstance(since, tuple) and since and now
                and not any(_same_card(a, b) for a in cards(since) for b in cards(now)))


def divide(need: int, free: list, shares: Optional[list], spare: int,
           layer: Optional[int] = None) -> Optional[list]:
    """How many bytes of a model of *need* bytes each card may take when an engine fills them one after
    another: its part of *need* by *shares*, without them by *free* (the bytes each has to give),
    and *spare* for the piece that no longer fits, at least twice the largest piece; the last card all it
    has. None when the cards cannot hold the model that way or one has less than *spare*: an engine goes
    past such a card. Then each may take all it has.

    With *layer*, the bytes of one layer, the limits lie closer to the parts where every card has room for
    its part and half of *spare* for each card and one more: half a layer above the part, on the first card
    also half of *spare*, which accelerate keeps free there."""
    parts = shares or free
    total = sum(parts)
    if need <= 0 or total <= 0:
        return None
    caps = [min(have, int(need * part / total) + spare) for have, part in zip(free, parts, strict=True)]
    if layer and all(have >= int(need * part / total) + (len(free) + 1) * spare // 2
                     for have, part in zip(free, parts, strict=True)):
        caps = [int(need * part / total) + layer // 2 for part in parts]
        caps[0] += spare // 2
        return [*caps[:-1], free[-1]]
    caps[-1] = free[-1]
    return caps if min(caps[:-1], default=spare) >= spare and sum(caps) >= need + spare * len(caps) else None
