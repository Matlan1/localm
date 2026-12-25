# SPDX-License-Identifier: AGPL-3.0-or-later
"""The weights an EXL2 or EXL3 model folder stores, under the names of a plain model.

ExLlama stores a quantized layer as several tensors beside each other (``<layer>.trellis``
with its scales for EXL3, ``<layer>.q_weight`` with its tables for EXL2) in place of
``<layer>.weight``. :func:`folder_view` reads the safetensors headers of a folder, no
weight, and gives each such group back as one ``<layer>.weight`` with the size its tensors
name, so the folder can be compared with the model that loads it. Imports neither torch
nor transformers.
"""
from __future__ import annotations

import json
import math
import struct
from pathlib import Path
from typing import NamedTuple, Optional

METHODS = ("exl2", "exl3")
# The longest safetensors header read, in bytes.
_MAX_HEADER = 100 << 20
# Weights one entry of a packed EXL3 scale (``su``, ``sv``) or of ``q_groups`` stands for.
_GROUP = 16


class View(NamedTuple):
    """``weights``: ``{name: shape}``, the shape None where the files do not tell it.
    ``broken``: one line per quantized layer that lacks a tensor its format needs."""
    weights: dict
    broken: tuple


def quant_method(config) -> str:
    """The ``quant_method`` a model ``config.json`` mapping declares (its own or its
    ``text_config``'s), lower case; ``quantized`` when it declares a quantization without
    one, else an empty string."""
    for owner in (config, config.get("text_config") if isinstance(config, dict) else None):
        section = owner.get("quantization_config") if isinstance(owner, dict) else None
        if isinstance(section, dict):
            return str(section.get("quant_method") or "quantized").lower()
    return ""


def stored_shapes(folder: Path) -> dict:
    """``{tensor name: shape}`` of every safetensors header under *folder*. Raises
    ValueError for a file whose header cannot be read."""
    shapes: dict = {}
    for path in sorted(Path(folder).rglob("*.safetensors")):
        try:
            with open(path, "rb") as file:
                length = struct.unpack("<Q", file.read(8))[0]
                if length > _MAX_HEADER:
                    raise ValueError("its header is too long")
                header = json.loads(file.read(length))
            for name, entry in header.items():
                if name != "__metadata__":
                    shapes[name] = tuple(int(n) for n in entry["shape"])
        except (ValueError, KeyError, TypeError, AttributeError, RecursionError, struct.error) as exc:
            raise ValueError(f"{path.name} has no readable safetensors header ({type(exc).__name__})") from exc
    return shapes


def _count(shape: Optional[tuple]) -> Optional[int]:
    return None if shape is None else math.prod(shape)


def _exl3(layer: str, shapes: dict) -> tuple:
    """``(names of the group, shape or None, names it lacks)`` of the EXL3 group of *layer*."""
    def have(leaf):
        return shapes.get(f"{layer}.{leaf}")

    used = [f"{layer}.{leaf}" for leaf in ("trellis", "su", "suh", "sv", "svh", "signs", "mcg", "mul1", "scale")
            if have(leaf) is not None]
    if have("signs") is not None:          # a quantized embedding
        return used, None, []
    lacks = [one for one, other in (("suh", "su"), ("svh", "sv")) if have(one) is None and have(other) is None]
    if lacks:
        return used, None, lacks
    wide = _count(have("suh")) if have("suh") is not None else _GROUP * _count(have("su"))
    tall = _count(have("svh")) if have("svh") is not None else _GROUP * _count(have("sv"))
    return used, (tall, wide), []


def _exl2(layer: str, shapes: dict) -> tuple:
    """:func:`_exl3` for the EXL2 group of *layer*."""
    def have(leaf):
        return shapes.get(f"{layer}.{leaf}")

    leaves = ("q_weight", "q_scale", "q_scale_max", "q_groups", "q_perm", "q_invperm", "q_group_map")
    used = [f"{layer}.{leaf}" for leaf in leaves if have(leaf) is not None]
    lacks = [leaf for leaf in ("q_scale", "q_scale_max", "q_groups") if have(leaf) is None]
    if lacks or len(have("q_weight")) != 2:
        return used, None, lacks
    wide = (_count(have("q_invperm")) if have("q_invperm") is not None
            else _GROUP * _count(have("q_groups")))
    return used, (have("q_weight")[1], wide), []


def folder_view(folder: Path, method: str) -> View:
    """The :class:`View` of the EXL folder *folder*, whose ``config.json`` names *method*.
    A group beside a stored ``<layer>.weight`` keeps its own names, as does every tensor
    of a group without its main tensor. Raises ValueError as :func:`stored_shapes`."""
    shapes = stored_shapes(folder)
    main, group = (".trellis", _exl3) if method == "exl3" else (".q_weight", _exl2)
    weights = dict(shapes)
    broken = []
    for name in sorted(shapes):
        layer = name.removesuffix(main)
        if layer == name or f"{layer}.weight" in shapes:
            continue
        used, shape, lacks = group(layer, shapes)
        for tensor in used:
            del weights[tensor]
        weights[f"{layer}.weight"] = shape
        if lacks:
            broken.append(f"{layer} lacks {', '.join(lacks)}")
    return View(weights, tuple(broken))
