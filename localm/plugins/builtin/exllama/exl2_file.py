# SPDX-License-Identifier: AGPL-3.0-or-later
"""The EXL2 tensors of one linear layer: checked against the layer's shape and turned into
what :mod:`exl2_kernel` reads. PyTorch only.

The stored rows are cut into groups. Each group has one bit width (2, 3, 4, 5, 6 or 8) and
one scale code per column, and holds its rows in blocks: a block of 32 rows (16 rows at
2 bit) is, for every column, one little-endian bit stream over ``bits`` words (1 word at
2 bit). ``q_invperm[i]`` is the stored row that is row i of the weight."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from localm.inference.backends.base import ModelRefusedError

REQUIRED = ("q_weight", "q_invperm", "q_scale", "q_scale_max", "q_groups")
NAMES = REQUIRED + ("q_group_map",)
BIT_WIDTHS = (2, 3, 4, 5, 6, 8)
WRONG_FILE = "This model file does not fit the model, so it was not loaded. Layer {key}: {what}."


@dataclass
class PackedWeight:
    """One layer ready for the kernel. *words* is ``q_weight`` as stored; *scales* is
    (groups, width) float32; *rows* is (6, count) int32 and names, for every stored row, its
    bit width, the first word row of its block, its place in the block, the block's word
    rows, its group and the row of the weight it is."""

    words: torch.Tensor
    scales: torch.Tensor
    rows: torch.Tensor

    @property
    def width(self) -> int:
        return self.words.shape[1]

    @property
    def count(self) -> int:
        return self.rows.shape[1]


def block_shape(bits: int) -> tuple[int, int]:
    """``(rows, words)`` of one block of *bits* bit values."""
    return (16, 1) if bits == 2 else (32, bits)


def read_layer(tensors: dict, in_features: int, out_features: int, key: str) -> PackedWeight:
    """The layer *key* of *tensors* (names without the layer prefix), *in_features* by
    *out_features*. Raises ModelRefusedError for a tensor that is missing or does not fit."""

    def need(ok, what: str) -> None:
        if not ok:
            raise ModelRefusedError(WRONG_FILE.format(key=key, what=what))

    def shaped(name: str, dtypes: tuple, shape: tuple) -> torch.Tensor:
        t = tensors[name]
        need(t.dtype in dtypes, f"{name} holds {t.dtype}")
        need(tuple(t.shape) == shape, f"{name} has shape {list(t.shape)}, the layer needs {list(shape)}")
        return t

    for name in REQUIRED:
        need(name in tensors, f"the file has no {name}")
    width = out_features + (-out_features % 32)
    words = tensors["q_weight"]
    need(words.dtype == torch.int32 and words.dim() == 2 and words.shape[1] == width,
         f"q_weight has shape {list(words.shape)} and type {words.dtype}, the layer needs {width} columns")
    pairs = tensors["q_groups"]
    need(pairs.dtype == torch.int16 and pairs.dim() == 1 and pairs.numel() >= 2 and pairs.numel() % 2 == 0,
         "q_groups is not a list of pairs")
    pairs = pairs.to("cpu").tolist()
    bits, starts = pairs[0::2], pairs[1::2]
    need(all(b in BIT_WIDTHS for b in bits), f"q_groups names a bit width that does not exist: {sorted(set(bits))}")
    ends = starts[1:] + [words.shape[0]]
    need(starts[0] == 0 and all(a < b for a, b in zip(starts, ends, strict=True)), "q_groups does not divide q_weight")

    sizes = []
    for width_bits, start, end in zip(bits, starts, ends, strict=True):
        per_block, per_words = block_shape(width_bits)
        need((end - start) % per_words == 0, f"a {width_bits} bit group of {end - start} word rows is cut off")
        sizes.append((end - start) // per_words * per_block)
    need(sum(sizes) == in_features, f"the groups hold {sum(sizes)} rows, the layer has {in_features}")
    groups = len(sizes)

    codes = shaped("q_scale", (torch.int32,), (groups, width // 8))
    largest = shaped("q_scale_max", (torch.float16,), (groups,))
    if "q_group_map" in tensors:
        given = shaped("q_group_map", (torch.int16,), (2 * in_features,))
        expected = [v for group, size in enumerate(sizes) for left in range(size, 0, -1) for v in (group, left)]
        need(given.to("cpu").tolist() == expected, "q_group_map does not match q_groups")
    order = shaped("q_invperm", (torch.int16, torch.int32), (in_features,))
    order = order.to("cpu", torch.int64)
    if tensors["q_invperm"].dtype == torch.int16:
        order = order & 0xFFFF
    need(torch.equal(order.sort().values, torch.arange(in_features)), "q_invperm does not name every row once")

    return PackedWeight(words, column_scales(codes, largest), row_table(bits, starts, sizes, order).to(words.device))


def column_scales(codes: torch.Tensor, largest: torch.Tensor) -> torch.Tensor:
    """(groups, columns) float32: what a column's values are multiplied with. A column's code
    c is four bits of ``q_scale`` and stands for ``(c + 1) ** 2`` parts of 256 of the group's
    largest scale, each step rounded to half precision."""
    nibbles = torch.arange(8, device=codes.device) * 4
    c = ((codes.to(torch.int64).unsqueeze(-1) >> nibbles) & 0xF).reshape(codes.shape[0], -1)
    part = (largest.float() / 256).half().float().unsqueeze(1)
    return (((c + 1) ** 2).float() * part).half().float().contiguous()


def row_table(bits: list, starts: list, sizes: list, order: torch.Tensor) -> torch.Tensor:
    """:attr:`PackedWeight.rows`, on the CPU. *order* is ``q_invperm`` as row numbers."""
    columns: list[list[torch.Tensor]] = [[], [], [], [], []]
    for group, (width_bits, start, size) in enumerate(zip(bits, starts, sizes, strict=True)):
        per_block, per_words = block_shape(width_bits)
        row = torch.arange(size)
        values = (torch.full_like(row, width_bits), start + row // per_block * per_words, row % per_block,
                  torch.full_like(row, per_words), torch.full_like(row, group))
        for column, value in zip(columns, values, strict=True):
            column.append(value)
    # Stored row order[i] is row i, so stored row k is row argsort(order)[k].
    table = torch.stack([torch.cat(column) for column in columns] + [torch.argsort(order)])
    return table.to(torch.int32).contiguous()
