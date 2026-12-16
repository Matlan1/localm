"""The ggml quantizer harness yields honest, valid blocks of every type the
shipped runtime can quantize."""
from __future__ import annotations

import math
import random

import pytest

from localm.model_manager.gguf import GGML_TYPE_BLOCKS

from tests.gguf_quantizer_harness import HarnessUnavailable, Quantizer


@pytest.fixture(scope="module")
def quantizer():
    try:
        return Quantizer()
    except HarnessUnavailable as exc:
        pytest.skip(f"no usable ggml library: {exc}")


def _rows(blk: int) -> dict[str, list[float]]:
    rng = random.Random(blk)
    n = blk * 4
    padded = [rng.uniform(-1, 1) for _ in range(n)]
    padded[blk:2 * blk] = [0.0] * blk
    return {
        "zero": [0.0] * n,
        "constant": [0.25] * n,
        "tiny": [rng.uniform(-1, 1) * 1e-8 for _ in range(n)],
        "padded": padded,
        "random": [rng.gauss(0, 0.05) for _ in range(n)],
    }


def _types(quantizer):
    return [t for t in sorted(GGML_TYPE_BLOCKS)
            if quantizer.can_quantize(t) and quantizer.can_dequantize(t)]


def test_the_runtime_quantizes_the_common_types(quantizer):
    assert {2, 8, 12, 14}.issubset(set(_types(quantizer)))


def test_every_quantizable_type_gives_valid_finite_blocks(quantizer):
    for type_id in _types(quantizer):
        blk, size = GGML_TYPE_BLOCKS[type_id][1:]
        for label, row in _rows(blk).items():
            for imatrix in (None, [1.0] * len(row)):
                data = quantizer.quantize(type_id, row, imatrix=imatrix)
                name = GGML_TYPE_BLOCKS[type_id][0]
                assert len(data) == len(row) // blk * size, (name, label)
                assert quantizer.valid(type_id, data), (name, label)
                values = quantizer.dequantize(type_id, data, len(row))
                assert all(math.isfinite(v) for v in values), (name, label)


def test_a_zero_row_dequantizes_to_zero(quantizer):
    for type_id in _types(quantizer):
        blk = GGML_TYPE_BLOCKS[type_id][1]
        data = quantizer.quantize(type_id, [0.0] * blk * 2)
        assert not any(quantizer.dequantize(type_id, data, blk * 2)), GGML_TYPE_BLOCKS[type_id][0]


def test_the_layout_check_refuses_a_wrong_block_size(quantizer, monkeypatch):
    monkeypatch.setitem(GGML_TYPE_BLOCKS, 8, ("Q8_0", 32, 35))
    assert not quantizer.known(8)
    with pytest.raises(ValueError):
        quantizer.quantize(8, [0.0] * 32)
