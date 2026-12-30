# SPDX-License-Identifier: AGPL-3.0-or-later
"""The Triton kernel that writes a :class:`exl2_file.PackedWeight` out as half precision."""

from __future__ import annotations

from typing import Any

import torch
import triton
import triton.language as tl

_BLOCK_ROWS, _BLOCK_COLS = 32, 128


@triton.jit
def _unpack(out, words, rows_of, scales, out_stride, width, rows,
            BLOCK_ROWS: tl.constexpr, BLOCK_COLS: tl.constexpr):
    """Stored rows ``program_id(0)`` against columns ``program_id(1)``."""
    r = tl.program_id(0) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    c = tl.program_id(1) * BLOCK_COLS + tl.arange(0, BLOCK_COLS)
    row_ok, col_ok = r < rows, c < width
    mask = row_ok[:, None] & col_ok[None, :]
    bits = tl.load(rows_of + r, mask=row_ok, other=2)
    first = tl.load(rows_of + rows + r, mask=row_ok, other=0)
    place = tl.load(rows_of + 2 * rows + r, mask=row_ok, other=0)
    per_words = tl.load(rows_of + 3 * rows + r, mask=row_ok, other=1)
    group = tl.load(rows_of + 4 * rows + r, mask=row_ok, other=0)
    target = tl.load(rows_of + 5 * rows + r, mask=row_ok, other=0)
    # The row's field starts at bit place * bits of the block's stream and may cross a word.
    at = place * bits
    word, shift = at // 32, at % 32
    low = tl.load(words + (first + word)[:, None] * width + c[None, :], mask=mask, other=0)
    high = tl.load(words + (first + tl.minimum(word + 1, per_words - 1))[:, None] * width + c[None, :],
                   mask=mask, other=0)
    s = shift[:, None].to(tl.uint32)
    above = tl.where(s == 0, 0, high.to(tl.uint32) << (32 - s))
    field = ((low.to(tl.uint32) >> s) | above).to(tl.int32) & ((1 << bits) - 1)[:, None]
    value = field - (1 << (bits - 1))[:, None]
    scale = tl.load(scales + group[:, None] * width + c[None, :], mask=mask, other=0.0)
    tl.store(out + target[:, None] * out_stride + c[None, :],
             (value.to(tl.float32) * scale).to(tl.float16), mask=mask)


def unpack_into(out: torch.Tensor, packed) -> torch.Tensor:
    """Write *packed* into the first ``count`` rows and ``width`` columns of *out*, a half
    precision (rows, columns) tensor on the same card, at least that large."""
    grid = (triton.cdiv(packed.count, _BLOCK_ROWS), triton.cdiv(packed.width, _BLOCK_COLS))
    with torch.cuda.device(out.device):
        kernel: Any = _unpack
        kernel[grid](out, packed.words, packed.rows, packed.scales, out.stride(0), packed.width, packed.count,
                      BLOCK_ROWS=_BLOCK_ROWS, BLOCK_COLS=_BLOCK_COLS)
    return out
