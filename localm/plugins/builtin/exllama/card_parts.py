# SPDX-License-Identifier: AGPL-3.0-or-later
"""Which card each piece of an EXL2 or EXL3 model goes on.

ExLlamaV3 loads a model piece by piece (its top modules: the embedding, each layer, the output) and fills
one card after the other. Here each card gets its share: :func:`plan` says with which piece it ends, and
:class:`Borders` makes the pieces behind that end refuse the card while the model loads, which ExLlamaV3 answers
by going on to the next one. Its own measuring of what a piece needs while it computes stays."""

from __future__ import annotations

from typing import Optional

# What a card keeps free beside its pieces for what a layer needs while it computes, and beside that
# this part of the model.
SPARE_BYTES = 1024 ** 3
SPARE_PART = 20


def piece_bytes(module, stc, pieces=()) -> int:
    """Video memory the piece *module* takes: its tensors in the file, those of another name where it takes
    them from there (an output that shares the embedding), and its cache. 0 for one that stays in RAM; a part of
    it that does, and another one of *pieces* whose name begins with its own, are not counted."""
    if module.caps.get("prefer_cpu"):
        return 0

    def tensors(key: str) -> int:
        return sum(stc.get_tensor_sizes(key))
    size = tensors(module.key)
    apart = {part.key for part in module if part is not module and part.caps.get("prefer_cpu")}
    apart |= {piece.key for piece in pieces if piece.key.startswith(f"{module.key}.")}
    size -= sum(tensors(key) for key in apart if not any(key.startswith(f"{other}.") for other in apart))
    for part in module:
        other = part.alt_key
        if other and not stc.get_tensor_sizes(part.key):
            size += sum(tensors(key) for key in (other if isinstance(other, list) else [other]))
        if part.caps.get("kv_cache"):
            size += sum(layer.storage_size() for layer in part.cache_layers)
    return int(size)


def unpacked_bytes(module, stc) -> int:
    """The largest matrix of the piece *module* that is unpacked to half precision each time it computes: of an
    EXL2 layer. 0 without one."""
    return max((2 * int(part.in_features) * int(part.out_features) for part in module
                if stc.get_tensor_sizes(f"{part.key}.q_weight")), default=0)


def cards_of(sizes: list, parts: list) -> list:
    """The card of each piece: pieces of *sizes* bytes in their order, divided over the cards in the
    proportion *parts*. A piece goes where its middle lies."""
    whole, ends, at, card, out = sum(sizes), [], 0, 0, []
    for part in parts:
        ends.append((ends[-1] if ends else 0) + part)
    for size in sizes:
        while card < len(parts) - 1 and (at + size / 2) * ends[-1] > ends[card] * whole:
            card += 1
        out.append(card)
        at += size
    return out


def _within(whole: int, parts: list, room: list) -> list:
    """The bytes of *whole* on each card: by *parts*, a card at most its *room*, and what does not fit
    there goes on the others by theirs."""
    full: list = []
    while True:
        left = whole - sum(room[i] for i in full)
        others = sum(part for i, part in enumerate(parts) if i not in full)
        want = [room[i] if i in full else left * part / others if others else 0 for i, part in enumerate(parts)]
        over = [i for i, part in enumerate(want) if i not in full and part > room[i]]
        if not over:
            return want
        full += over


def plan(model, stc, free: list, shares: Optional[list]) -> tuple[Optional[list], list, str]:
    """``(the card of each piece of *model*, the cards that get less than their part, "")`` by the typed
    *shares*, without them by *free*, the bytes each card has to give. A card without room for its part gets what
    fits. ``(None, [], why)`` where ExLlamaV3 has to divide the model itself: the cards do not hold it with room
    to compute, or the model keeps its attention on one card."""
    pieces = list(model.modules)
    if any(part.caps.get("attn_device") for piece in pieces for part in piece):
        return None, [], "this model keeps its attention on one card"
    sizes = [piece_bytes(piece, stc, pieces) for piece in pieces]
    whole = sum(sizes)
    if not whole:
        return None, [], "the sizes of its layers are not in the file"
    unpacked = [unpacked_bytes(piece, stc) for piece in pieces]

    def held(cards: list) -> list:
        return [sum(size for size, on in zip(sizes, cards, strict=True) if on == card) for card in range(len(free))]

    def needs(cards: list) -> list:
        return [max((size for size, on in zip(unpacked, cards, strict=True) if on == card), default=0)
                for card in range(len(free))]

    def goes(cards: list) -> bool:
        return all(not has or has + SPARE_BYTES + need <= have
                   for has, need, have in zip(held(cards), needs(cards), free, strict=True))
    parts = [int(part * 2 ** 20) for part in shares or free]
    wanted = cards_of(sizes, parts)
    if goes(wanted):
        return wanted, [], ""
    for unpacks in (needs(wanted), [max(unpacked)] * len(free)):
        room = [max(0, have - SPARE_BYTES - whole // SPARE_PART - need) for have, need in zip(free, unpacks, strict=True)]
        cards = cards_of(sizes, _within(whole, parts, room))
        if goes(cards):
            return cards, [i for i, (has, part) in enumerate(zip(held(cards), held(wanted), strict=True)) if has < part], ""
    return None, [], "the GPUs have too little room for the model"


class Borders:
    """While active, each piece of *model* refuses the cards before its own (*cards*, from :func:`plan`), before
    it takes anything, with *error*, PyTorch's error for a full card."""

    def __init__(self, model, cards: list, error: type) -> None:
        self._pieces = [(piece, card) for piece, card in zip(model.modules, cards, strict=True) if card]
        self._error = error

    def __enter__(self) -> None:
        for piece, card in self._pieces:
            piece.load = self._refusing(piece.load, card)

    def __exit__(self, *exc) -> None:
        for piece, _card in self._pieces:
            piece.__dict__.pop("load", None)

    def _refusing(self, load, card: int):
        def refusing(device, **kwargs):
            if device.type == "cuda" and device.index < card:
                raise self._error(f"this piece belongs on card {card}")
            return load(device, **kwargs)
        return refusing


def went_elsewhere(model, cards: list) -> bool:
    """Whether a piece of the loaded *model* lies on another card than *cards* says."""
    return any(piece.device is not None and piece.device.type == "cuda" and piece.device.index != card
               for piece, card in zip(model.modules, cards, strict=True))
