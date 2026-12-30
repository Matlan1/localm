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


def piece_bytes(module, stc) -> int:
    """Video memory the piece *module* takes: its tensors in the file, those of another name where it takes
    them from there (an output that shares the embedding), and its cache. 0 for one that stays in RAM."""
    if module.caps.get("prefer_cpu"):
        return 0
    size = sum(stc.get_tensor_sizes(module.key))
    for part in module:
        other = part.alt_key
        if other and not stc.get_tensor_sizes(part.key):
            size += sum(sum(stc.get_tensor_sizes(key)) for key in (other if isinstance(other, list) else [other]))
        if part.caps.get("kv_cache"):
            size += sum(layer.storage_size() for layer in part.cache_layers)
    return size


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


def plan(model, stc, free: list, shares: Optional[list]) -> tuple[Optional[list], str]:
    """``(the card of each piece of *model*, "")`` by the typed *shares*, without them by *free*, the bytes each
    card has to give. ``(None, why)`` where ExLlamaV3 has to divide the model itself: a card
    without the room for its pieces, or attention that the model keeps on one card."""
    if any(part.caps.get("attn_device") for piece in model.modules for part in piece):
        return None, "this model keeps its attention on one card"
    sizes = [piece_bytes(piece, stc) for piece in model.modules]
    if not sum(sizes):
        return None, "the sizes of its layers are not in the file"
    cards = cards_of(sizes, shares or free)
    spare = SPARE_BYTES + sum(sizes) // SPARE_PART
    for card, room in enumerate(free):
        held = sum(size for size, on in zip(sizes, cards, strict=True) if on == card)
        if held and held + spare > room:
            return None, f"card {card} has no room for its part"
    return cards, ""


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
