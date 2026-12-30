# SPDX-License-Identifier: AGPL-3.0-or-later
"""The graphics cards behind the saved GPU numbers.

After a change of cards or of the runtime a number can stand for another card. ``gpu_choice``
keeps the names of the chosen cards and, of NVIDIA cards, their ids, and :func:`settle` compares them
with those that are there. With ``gpu_choice_follows`` "card" the saved numbers follow the cards, with
"number" they stay. ``gpu_choice["news"]`` has an entry for each number that changed, has another card or
none: ``{"number", "card"}`` and ``before`` (the card's last number), ``was`` (the number's last card) or
``missing`` (the last number of a card that is not there). ``gpu_choice["listed"]`` has, for a number, the
``[id, name]`` of the card in the runtime's list that was chosen by the same number.
"""

import copy
import os
import threading
from typing import Callable, Optional

from localm import config
from localm.debuglog import logger

_VISIBILITY = ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES",
               "GGML_VK_VISIBLE_DEVICES", "ONEAPI_DEVICE_SELECTOR")

_lock = threading.Lock()
_settled: Optional[tuple] = None    # the choice and the runtime last compared
_untold: list = []                  # the chosen numbers of which :func:`settle` could not tell the card
RUNTIME = "runtime"                 # the *namer* of a card chosen from the runtime's list by :func:`choose`


def _chosen(cfg: dict) -> list:
    split = cfg.get("gpu_split_indices")
    numbers = [cfg.get("main_gpu_index"), *(split if isinstance(split, list) else [])]
    return list(dict.fromkeys(n for n in numbers if type(n) is int))


def is_made() -> bool:
    """Whether the person chose any card."""
    return bool(_chosen(config.load_config()))


def hidden_from_outside() -> bool:
    """Whether the environment hides cards, so that the numbers are its own."""
    return any(os.environ.get(name) for name in _VISIBILITY)


def _state(cfg: dict) -> dict:
    """``gpu_choice`` of *cfg*, {} when it is not what localm writes there."""
    state = cfg.get("gpu_choice")
    if (isinstance(state, dict) and isinstance(state.get("names"), dict) and isinstance(state.get("ids", {}), dict)
            and isinstance(state.get("slots", {}), dict) and isinstance(state.get("listed", {}), dict)
            and all(isinstance(x, list) and len(x) == 2 for x in state.get("listed", {}).values())
            and all(isinstance(x, dict) and {"number", "card"} < x.keys() for x in state.get("news", []))):
        return dict(state)
    return {}


def _place(number: int, cards: dict, ids: dict, state: dict, follow: bool, namer: str) -> Optional[int]:
    """The number the chosen card *number* has among *cards* now, None when it is not there or cannot
    be told from another. By its id where one was kept and the ids are known: a UUID is the card, a slot
    (``pci:``) is it with the same name. Else by its name, where a card that stood in its slot with that
    name before is another one. A name another *namer* wrote and no card has leaves the slot, without one
    known the number, unless the id of the card there is another."""
    name, ident = state["names"].get(str(number)), state["ids"].get(str(number))
    if not follow or (name is None and ident is None):
        return number if number in cards else None
    renamed, at = state.get("namer", namer) != namer, None
    if ident is not None and any(i[:4] == ident[:4] for i in ids.values()):
        at = next((n for n, i in ids.items() if i == ident), None)
        if not ident.startswith("pci:"):
            return at
        if at is not None and (name is None or cards[at] == name):
            return at
    stood = state["slots"]
    same = [n for n, card in cards.items() if card == name and (ident is None or stood.get(ids.get(n)) != name)]
    if same:
        return number if number in same else same[0] if len(same) == 1 else None
    if renamed and at is not None:
        return at
    return number if renamed and number in cards and (ident is None or number not in ids) else None


def _counts(cfg: dict) -> list:
    """The chosen numbers that count: those of ``gpu_split_indices``, without any that of ``main_gpu_index``."""
    return list(dict.fromkeys(cfg.get("gpu_split_indices") or [cfg.get("main_gpu_index")]))


def _not_told(cfg: dict, cards: dict, ids: dict) -> list:
    """The chosen numbers that count and were taken from the runtime's list (:data:`RUNTIME`), of which
    *cards* and *ids* (as for :func:`_compare`) do not say which card it is. They say it when one of
    *ids* is the kept one, or when it is of none of *cards* and each of them has an id, one of that kind among
    them. Without an id of that kind the name says it, where one card alone has it now and had it in the
    runtime's list. None with one card alone, and with ``gpu_choice_follows`` "number"."""
    state = _state(cfg)
    if state.get("namer") != RUNTIME or len(cards) < 2 or cfg.get("gpu_choice_follows") == "number":
        return []

    def told(number: int) -> bool:
        ident, name = state.get("ids", {}).get(str(number)), state["names"].get(str(number))
        if ident is None or ident in ids.values():
            return True
        if any(i[:4] == ident[:4] for i in ids.values()):
            return all(n in ids for n in cards)
        return all(list(x.values()).count(name) == 1 for x in (cards, state.get("slots", {})))
    return [n for n in _counts(cfg) if not told(n)]


def _compare(cfg: dict, cards: dict, ids: Optional[dict] = None, namer: str = "") -> None:
    """Bring the choice in *cfg* and what is kept about it up to *cards* (``{number: name}``), *ids*
    (``{number: id}`` of those that have one) and *namer*, who gave the names. The number of a card that is not there stays when no
    other card has it, else it becomes one that no card has; its last number is the ``missing`` of its
    news. Two chosen numbers never become one."""
    ids = ids or {}
    state = {"ids": {}, "names": {}, "news": [], "slots": {}, **_state(cfg)}
    follow, chosen = cfg.get("gpu_choice_follows") != "number", _chosen(cfg)
    last = {x["number"]: x["missing"] for x in state["news"] if "missing" in x}
    places: dict = {}
    for n in chosen:
        at = _place(n, cards, ids, state, follow, namer)
        places[n] = None if at in places.values() else at
    free = max([*cards, *chosen], default=-1) + 1
    news, moved, names, kept_ids, listed = [], {}, {}, {}, {}
    for n, at in places.items():
        name, before = state["names"].get(str(n)), last.get(n, n)
        if at is None:
            moved[n], ident = (n if n not in cards else free), state["ids"].get(str(n))
            free += moved[n] == free
            news.append({"number": moved[n], "card": name or "", "missing": before})
        else:
            moved[n], ident = at, ids.get(at)
            if at == n and not ident and name in (None, cards[at]) and str(n) in state.get("listed", {}):
                listed[str(n)] = state["listed"][str(n)]
            if name is not None and cards[at] != name and not follow and state.get("namer") != RUNTIME:
                news.append({"number": at, "card": cards[at], "was": name})
            elif at != before:
                news.append({"number": at, "card": cards[at], "before": before})
            name = cards[at]
        names.update({str(moved[n]): name} if name else {})
        kept_ids.update({str(moved[n]): ident} if ident else {})
    if cfg.get("main_gpu_index") in moved:
        cfg["main_gpu_index"] = moved[cfg["main_gpu_index"]]
    if cfg.get("gpu_split_indices"):
        cfg["gpu_split_indices"] = [moved.get(n, n) for n in cfg["gpu_split_indices"]]
    if [x for x in news if x not in state["news"]]:
        state.update(seen=False, told=False)
    else:
        said = {x["number"] for x in news}
        news += [x for x in state["news"] if "missing" not in x and x["number"] not in said
                 and x["number"] in moved.values() and cards.get(x["number"]) == x["card"]]
    cfg["gpu_choice"] = {**state, "news": news, "names": names, "ids": kept_ids, "namer": namer, "listed": listed,
                         "slots": {i: cards[n] for n, i in ids.items() if i.startswith("pci:")}}


def settle(cards_now: Callable[[], Optional[dict]], runtime: object, ids_now: Callable[[], dict] = dict,
           namer: str = "") -> None:
    """Compare the saved choice, if any, with the cards, once for the same choice and *runtime* (all
    that says whether they can have changed); not where the environment hides cards.
    *cards_now* reads ``{number: name}``, None when the cards cannot be told now, *ids_now* the ids of
    the cards that have one: ``{number: id}``, *namer* who gives the names. Where they do not say which
    card a chosen number is (:func:`_not_told`), nothing is changed and :func:`untold` has it. A failure is logged."""
    global _settled, _untold
    try:
        with _lock:
            cfg = config.load_config()
            if not _chosen(cfg) or hidden_from_outside():
                _untold = []
                return
            if ((_chosen(cfg), cfg.get("gpu_choice_follows"), runtime) == _settled
                    and _state(cfg).get("namer") == namer):
                _untold = []
                return
            if not (cards := cards_now()):
                return
            known = {n: i for n, i in ids_now().items() if n in cards}
            _untold = _not_told(cfg, cards, known)
            if _untold:
                return
            after = copy.deepcopy(cfg)
            _compare(after, cards, known, namer)
            if after != cfg:
                cfg = config.update_config(lambda now: _compare(now, cards, known, namer))
                for text in map(sentence, unseen(cfg)):
                    logger.info("%s", text)
            _settled = (_chosen(cfg), cfg.get("gpu_choice_follows"), runtime)
    except Exception as e:      # never stops the load it runs before
        logger.warning("the saved GPU numbers could not be compared with the cards: %s: %s", type(e).__name__, e)


def missing(cfg: Optional[dict] = None) -> tuple[list, bool]:
    """``(the news of the missing cards that count, whether every card that counts is missing)``. The
    cards of ``gpu_split_indices`` count, without any that of ``main_gpu_index``."""
    cfg = cfg or config.load_config()
    counts = _counts(cfg)
    gone = {x["number"]: x for x in _state(cfg).get("news", []) if "missing" in x}
    found = [gone[n] for n in counts if n in gone]
    return found, len(found) == len(counts)


def untold() -> list:
    """The chosen numbers of which the last :func:`settle` could not tell the card."""
    counts = _counts(config.load_config()) if _untold else []
    return [n for n in _untold if n in counts]


def others(cfg: Optional[dict] = None) -> list:
    """The numbers of the ticked cards that are there."""
    cfg = cfg or config.load_config()
    gone = {x["number"] for x in _state(cfg).get("news", []) if "missing" in x}
    return [n for n in cfg.get("gpu_split_indices") or [] if n not in gone]


def card_text(news: dict) -> str:
    """The missing card of *news* by its name and its last number: ``RTX A4000 (GPU 2)``."""
    return f"{news['card']} (GPU {news['missing']})" if news["card"] else f"GPU {news['missing']}"


def named(numbers: list) -> str:
    """The chosen *numbers*, a missing card as :func:`card_text` names it."""
    gone = {x["number"]: x for x in _state(config.load_config()).get("news", []) if "missing" in x}
    return ", ".join(card_text(gone[n]) if n in gone else f"GPU {n}" for n in numbers)


def refusal(news: list) -> str:
    """What stands in place of a load when the cards of *news* are missing and no other was chosen."""
    cards = ", ".join(map(card_text, news))
    if len(news) == 1:
        return f"Your chosen graphics card is missing: {cards}. Nothing was started on another card."
    return f"Your chosen graphics cards are missing: {cards}. Nothing was started on another card."


def sentence(news: dict) -> str:
    """*news* for the terminal and the log."""
    if "missing" in news:
        return f"Your chosen graphics card is missing: {card_text(news)}. When it is back, LocaLM uses it again."
    said = (f"LocaLM keeps using your {news['card']}: it is GPU {news['number']} now and was GPU {news['before']}."
            if "before" in news else
            f"GPU {news['number']} is your {news['card']} now and was your {news['was']}.")
    return f"Your graphics cards have other numbers now. {said} Main GPU and Split across GPUs choose the card."


def unseen(cfg: Optional[dict] = None) -> list:
    """The news the page still shows about the cards that are chosen: until they were read, and for as
    long as every card that counts is missing."""
    cfg = cfg or config.load_config()
    state, chosen = _state(cfg), _chosen(cfg)
    if not state.get("seen"):
        return [x for x in state.get("news", []) if x["number"] in chosen]
    gone, every = missing(cfg)
    return gone if every else []


def lines() -> list:
    """The :func:`sentence` of each news for a terminal, once."""
    cfg = config.load_config()
    news = [] if _state(cfg).get("told") else unseen(cfg)
    if news:
        config.update_config(lambda now: now["gpu_choice"].update(told=True))
    return [sentence(x) for x in news]


def choose(number: Optional[int], card: str = "", ident: str = "", listed: Optional[dict] = None) -> None:
    """Use the card *number* alone in place of the cards chosen so far, None: every card again. *card*
    and *ident*, its name and its id in the runtime's list, are kept, with *listed*, ``{id: name}`` of
    every card there. The choice is compared with the cards anew. The same number chosen in both, by the
    cards' numbers and from the runtime's list, keeps what both say of the card."""
    def change(cfg: dict) -> None:
        single, before = bool(cfg.get("gpu_split_indices")), _state(cfg)
        cfg.update(gpu_split_indices=[number] if single and number is not None else None, gpu_split_ratios=None,
                   main_gpu_index=None if single else number, gpu_choice=None)
        n = str(number)
        if (ident and card and before.get("namer") != RUNTIME and before.get("names", {}).get(n) == card
                and before.get("ids", {}).get(n) in (None, ident)):
            cfg["gpu_choice"] = {"names": {n: card}, "ids": {}, "news": [], "listed": {n: [ident, card]}}
        elif ident:
            cfg["gpu_choice"] = {"names": {n: card} if card else {}, "ids": {n: ident},
                                 "news": [], "namer": RUNTIME, "slots": listed or {ident: card}}
        else:
            cfg["gpu_choice"] = before
            given(cfg)
    global _untold
    config.update_config(change)
    _untold = []


def on_the_list(cfg: dict) -> dict:
    """``{number: (id, name, whether the runtime gave the name)}`` of the chosen cards in *cfg* that are kept
    by an id: from the cards' own numbers, else from the runtime's list."""
    state = _state(cfg)
    names = state.get("names", {})
    return {**{n: (i, name, True) for n, (i, name) in state.get("listed", {}).items()},
            **{n: (i, names.get(n), state.get("namer") == RUNTIME) for n, i in state.get("ids", {}).items()}}


def given(cfg: dict) -> None:
    """The person gave the numbers in *cfg* themself: they count as they stand. What the runtime's list
    said of these numbers stays, for the times when only that list tells the cards, and so does a UUID."""
    listed = {n: [i, name or ""] for n, (i, name, own) in on_the_list(cfg).items()
              if (own or not i.startswith("pci:")) and n in map(str, _chosen(cfg))}
    cfg["gpu_choice"] = {"names": {}, "ids": {}, "news": [], "listed": listed} if listed else None


def answer() -> None:
    """The news was read."""
    config.update_config(lambda cfg: cfg.update(gpu_choice={**_state(cfg), "seen": True}))
