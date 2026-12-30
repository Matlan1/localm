# SPDX-License-Identifier: AGPL-3.0-or-later
"""How an EXL2 or EXL3 model folder stores a compressed layer.

ExLlama keeps a compressed layer as several tensors beside each other (``<layer>.trellis``
with its scales for EXL3, ``<layer>.q_weight`` with its tables for EXL2) in place of
``<layer>.weight``. This module names those tensors and finds the layers that lack one. It
reads safetensors headers only, and imports neither torch nor transformers.
"""
from __future__ import annotations

import json
import re
import struct
from pathlib import Path

# Method -> the last part of the name of every tensor that only a compressed layer holds.
PARTS = {"exl3": ("trellis", "su", "suh", "sv", "svh", "signs", "mcg", "mul1"),
         "exl2": ("q_weight", "q_scale", "q_scale_max", "q_groups", "q_perm", "q_invperm", "q_group_map")}
METHODS = tuple(PARTS)
# The tensors an EXL3 n-gram table holds beside its ``trellis``, under the table's own name.
TABLE_PARTS = ("head_bias", "head_offsets", "head_vocab_sizes", "layer_multipliers")
# The longest safetensors header read, in bytes.
_MAX_HEADER = 100 << 20
# A tensor name of a numbered layer: what stands before the number, and the number.
_LAYER = re.compile(r"(.*?(?:^|\.)layers)\.(\d{1,6})\.")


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
    """The tensor names of the weight files ExLlama reads: every safetensors header directly
    in *folder*, adapter files left out. Raises ValueError for a file whose header cannot
    be read."""
    names: set = set()
    for path in sorted(Path(folder).glob("*.safetensors")):
        if path.name.startswith("adapter_"):
            continue
        try:
            with open(path, "rb") as file:
                length = struct.unpack("<Q", file.read(8))[0]
                if length > _MAX_HEADER:
                    raise ValueError("its header is too long")
                header = json.loads(file.read(length))
            if not isinstance(header, dict):
                raise ValueError("its header is not a table")
            names.update(name for name in header if name != "__metadata__")
        except (OSError, ValueError, RecursionError, struct.error) as exc:
            raise ValueError(f"{path.name} has no readable safetensors header ({type(exc).__name__})") from exc
    return names


def runtime_format(folder) -> str:
    """The ExLlama format the model folder *folder* is run as: ``exl2`` or ``exl3`` where its
    ``config.json`` names that ``quantization_config.quant_method`` (any case) without
    ``load_in_4bit`` / ``load_in_8bit``; ``exl2`` also where the config declares no
    quantization and the weight files hold EXL2's tensors; else an empty string. Never
    raises."""
    folder = Path(folder)
    try:
        config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError, RecursionError):
        return ""
    if not isinstance(config, dict):
        return ""
    if "quantization_config" not in config:
        return "exl2" if method_of_tensors(folder) == "exl2" else ""
    section = config["quantization_config"]
    if not isinstance(section, dict) or section.get("load_in_4bit") or section.get("load_in_8bit"):
        return ""
    method = section.get("quant_method")
    method = method.lower() if isinstance(method, str) else ""
    return method if method in METHODS else ""


def method_of_tensors(folder: Path) -> str:
    """The EXL method whose tensors the weight files of *folder* hold, for a folder whose
    ``config.json`` declares no quantization: ``exl2``, ``exl3``, or an empty string, also
    when a header cannot be read."""
    try:
        names = tensor_names(folder)
    except ValueError:
        return ""
    for name in names:
        layer, _, part = name.rpartition(".")
        if part == "q_weight" and f"{layer}.q_scale_max" in names:
            return "exl2"
        if part == "trellis" and (f"{layer}.svh" in names or f"{layer}.sv" in names):
            return "exl3"
    return ""


def _missing_parts(method: str, has) -> list:
    """What a compressed layer of *method* lacks, where ``has(part)`` says which it holds."""
    if method == "exl2":
        return [part for part in ("q_weight", "q_scale", "q_scale_max", "q_groups") if not has(part)]
    lacks = [] if has("trellis") else ["trellis"]
    if has("signs"):          # a compressed embedding
        return lacks
    return lacks + [one for one, other in (("suh", "su"), ("svh", "sv")) if not (has(one) or has(other))]


def _numbered(names) -> set:
    """``(list, number)`` of every numbered layer the tensor *names* name."""
    return {(match[1], int(match[2])) for name in names if (match := _LAYER.match(name)) is not None}


def covers(present: set, indexed) -> bool:
    """Whether the tensors *present* hold every numbered layer the tensor names *indexed*
    name; with no numbered layer among them, every module they name."""
    wanted = _numbered(indexed)
    if wanted:
        return wanted <= _numbered(present)
    return {name.rpartition(".")[0] for name in indexed} <= {name.rpartition(".")[0] for name in present}


def missing_layers(names: set) -> list:
    """One line per run of layer numbers missing between 0 and the highest number the tensor
    *names* give the layers of one list (``<list>.layers.<number>.``)."""
    lists: dict = {}
    for stem, number in _numbered(names):
        lists.setdefault(stem, set()).add(number)
    lines = []
    for stem, have in sorted(lists.items()):
        below = -1
        for number in sorted(have):
            if number > below + 1:
                first, last = below + 1, number - 1
                lines.append(f"{stem}.{first} is not there" if first == last
                             else f"{stem}.{first} to {stem}.{last} are not there")
            below = number
    return lines


def incomplete_layers(folder: Path, method: str) -> list:
    """One line per compressed layer of the EXL folder *folder* that lacks a tensor its
    *method* needs, and per missing layer (:func:`missing_layers`). Raises ValueError as
    :func:`tensor_names`."""
    names = tensor_names(folder)
    layers: dict = {}
    for name in names:
        layer, _, part = name.rpartition(".")
        # ``mcg`` and ``mul1`` only mark the codebook of a layer.
        if part in PARTS[method] and part not in ("mcg", "mul1"):
            layers.setdefault(layer, set()).add(part)
    lines = missing_layers(names)
    for layer in sorted(layers):
        table, _, last = layer.rpartition(".")
        if f"{layer}.head_offsets" in names or (last.startswith("shard_") and f"{table}.head_offsets" in names):
            continue
        lacks = _missing_parts(method, layers[layer].__contains__)
        if lacks:
            lines.append(f"{layer} lacks {', '.join(lacks)}")
    return lines
