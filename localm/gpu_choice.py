# SPDX-License-Identifier: AGPL-3.0-or-later
"""The graphics cards behind the saved GPU numbers.

After a change of cards or of the runtime a number can stand for another card. ``gpu_choice``
keeps the names of the chosen cards, and :func:`settle` compares them with those that are there.
With ``gpu_choice_follows`` "card" the saved numbers follow the cards, with "number" they stay.
``gpu_choice["news"]`` has an entry for each number that changed or has another card:
``{"number", "card"}`` and ``before`` (the card's last number) or ``was`` (the number's last card).
"""

import copy
import os
import threading
from typing import Callable, Optional

from localm import config
from localm.debuglog import logger

_VISIBILITY = ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "CUDA_DEVICE_ORDER",
               "GGML_VK_VISIBLE_DEVICES", "ONEAPI_DEVICE_SELECTOR")

_lock = threading.Lock()
_settled: Optional[tuple] = None    # the choice and the runtime last compared


def _chosen(cfg: dict) -> list:
    split = cfg.get("gpu_split_indices")
    numbers = [cfg.get("main_gpu_index"), *(split if isinstance(split, list) else [])]
    return list(dict.fromkeys(n for n in numbers if type(n) is int))


def _state(cfg: dict) -> dict:
    """``gpu_choice`` of *cfg*, {} when it is not what localm writes there."""
    state = cfg.get("gpu_choice")
    if isinstance(state, dict) and isinstance(state.get("names"), dict) and all(
            isinstance(x, dict) and {"number", "card"} < x.keys() for x in state.get("news", [])):
        return dict(state)
    return {}


def _compare(cfg: dict, cards: dict) -> None:
    """Bring the choice in *cfg* and its names up to *cards*. A number is changed when exactly
    one other card has the name, and only when no two chosen numbers become one."""
    state = _state(cfg)
    names, chosen, follow = state.get("names", {}), _chosen(cfg), cfg.get("gpu_choice_follows") != "number"
    other = [n for n in chosen if names.get(str(n), cards.get(n)) != cards.get(n)]
    places = {n: [i for i, card in cards.items() if card == names[str(n)]] for n in other}
    moved = {n: at[0] for n, at in places.items() if len(at) == 1 and follow}
    if len({moved.get(n, n) for n in chosen}) < len(chosen):
        moved = {}
    if cfg.get("main_gpu_index") in moved:
        cfg["main_gpu_index"] = moved[cfg["main_gpu_index"]]
    if cfg.get("gpu_split_indices"):
        cfg["gpu_split_indices"] = [moved.get(n, n) for n in cfg["gpu_split_indices"]]
    news = [{"number": moved[n], "card": cards[moved[n]], "before": n} if n in moved else
            {"number": n, "card": cards[n], "was": names[str(n)]} for n in other if n in moved or n in cards]
    kept = [x for x in state.get("news", []) if x["number"] in _chosen(cfg) and cards.get(x["number"]) == x["card"]]
    if [x for x in news if x not in kept]:
        state.update(news=news, seen=False, told=False)
    else:
        state["news"] = kept
    now = {moved.get(n, n): names[str(n)] if n in other and (follow or n not in cards) else cards.get(n)
           for n in chosen}
    cfg["gpu_choice"] = {**state, "names": {str(n): name for n, name in now.items() if name}}


def settle(cards_now: Callable[[], Optional[dict]], runtime: object) -> None:
    """Compare the saved choice, if any, with the cards, once for the same choice and *runtime*;
    not where the environment hides or orders cards. *cards_now* reads ``{number: name}``, None
    when the cards cannot be told now. A failure is logged."""
    global _settled
    try:
        with _lock:
            cfg = config.load_config()
            if (not _chosen(cfg) or any(os.environ.get(name) for name in _VISIBILITY)
                    or (_chosen(cfg), cfg.get("gpu_choice_follows"), runtime) == _settled
                    or not (cards := cards_now())):
                return
            after = copy.deepcopy(cfg)
            _compare(after, cards)
            if after != cfg:
                cfg = config.update_config(lambda now: _compare(now, cards))
                for text in map(sentence, unseen(cfg)):
                    logger.info("%s", text)
            _settled = (_chosen(cfg), cfg.get("gpu_choice_follows"), runtime)
    except Exception as e:      # never stops the load it runs before
        logger.warning("the saved GPU numbers could not be compared with the cards: %s: %s", type(e).__name__, e)


def sentence(news: dict) -> str:
    """*news* for the terminal and the log."""
    said = (f"LocaLM keeps using your {news['card']}: it is GPU {news['number']} now and was GPU {news['before']}."
            if "before" in news else
            f"GPU {news['number']} is your {news['card']} now and was your {news['was']}.")
    return f"Your graphics cards have other numbers now. {said} Main GPU and Split across GPUs choose the card."


def unseen(cfg: Optional[dict] = None) -> list:
    """The news the page still shows."""
    state = _state(cfg or config.load_config())
    return [] if state.get("seen") else state.get("news", [])


def lines() -> list:
    """The :func:`sentence` of each news for a terminal, once."""
    cfg = config.load_config()
    news = [] if _state(cfg).get("told") else unseen(cfg)
    if news:
        config.update_config(lambda now: now["gpu_choice"].update(told=True))
    return [sentence(x) for x in news]


def answer() -> None:
    """The news was read."""
    config.update_config(lambda cfg: cfg.update(gpu_choice={**_state(cfg), "seen": True}))
