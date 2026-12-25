# SPDX-License-Identifier: AGPL-3.0-or-later
"""How an EXL2 or EXL3 model folder stores a compressed layer.

ExLlama keeps a compressed layer as several tensors beside each other (``<layer>.trellis``
with its scales for EXL3, ``<layer>.q_weight`` with its tables for EXL2) in place of
``<layer>.weight``. This module names those tensors and finds the layers that lack one. It
reads safetensors headers only, and imports neither torch nor transformers.
"""
from __future__ import annotations

import json
import struct
from pathlib import Path

# Method -> the last part of the name of every tensor that only a compressed layer holds.
PARTS = {"exl3": ("trellis", "su", "suh", "sv", "svh", "signs", "mcg", "mul1"),
         "exl2": ("q_weight", "q_scale", "q_scale_max", "q_groups", "q_perm", "q_invperm", "q_group_map")}
METHODS = tuple(PARTS)
# The longest safetensors header read, in bytes.
_MAX_HEADER = 100 << 20


def quant_method(config) -> str:
    """The ``quant_method`` a model ``config.json`` mapping declares (its own or its
    ``text_config``'s), lower case; ``quantized`` when it declares a quantization without
    one, else an empty string."""
    if not isinstance(config, dict):
        return ""
    for owner in (config, config.get("text_config")):
        section = owner.get("quantization_config") if isinstance(owner, dict) else None
        if isinstance(section, dict):
            return str(section.get("quant_method") or "quantized").lower()
    return ""


def tensor_names(folder: Path) -> set:
    """The tensor names of every safetensors header under *folder*. Raises ValueError for
    a file whose header cannot be read."""
    names: set = set()
    for path in sorted(Path(folder).rglob("*.safetensors")):
        try:
            with open(path, "rb") as file:
                length = struct.unpack("<Q", file.read(8))[0]
                if length > _MAX_HEADER:
                    raise ValueError("its header is too long")
                header = json.loads(file.read(length))
            names.update(name for name in header if name != "__metadata__")
        except (ValueError, TypeError, RecursionError, struct.error) as exc:
            raise ValueError(f"{path.name} has no readable safetensors header ({type(exc).__name__})") from exc
    return names


def _missing_parts(method: str, has) -> list:
    """What a compressed layer of *method* lacks, where ``has(part)`` says which it holds."""
    if method == "exl2":
        return [part for part in ("q_weight", "q_scale", "q_scale_max", "q_groups") if not has(part)]
    lacks = [] if has("trellis") else ["trellis"]
    if has("signs"):          # a compressed embedding
        return lacks
    return lacks + [one for one, other in (("suh", "su"), ("svh", "sv")) if not (has(one) or has(other))]


def incomplete_layers(folder: Path, method: str) -> list:
    """One line per compressed layer of the EXL folder *folder* that lacks a tensor its
    *method* needs. Raises ValueError as :func:`tensor_names`."""
    names = tensor_names(folder)
    layers: dict = {}
    for name in names:
        layer, _, part = name.rpartition(".")
        # ``mcg`` and ``mul1`` only mark the codebook of a layer.
        if part in PARTS[method] and part not in ("mcg", "mul1"):
            layers.setdefault(layer, set()).add(part)
    lines = []
    for layer in sorted(layers):
        lacks = _missing_parts(method, layers[layer].__contains__)
        if lacks:
            lines.append(f"{layer} lacks {', '.join(lacks)}")
    return lines
