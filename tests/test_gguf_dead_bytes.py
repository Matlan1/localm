"""The per-type rules of the GGUF integrity scan flag data no dequantizer reads,
stay silent on blocks the real ggml quantizer writes, and stay cheap on a file
made of nothing else."""
from __future__ import annotations

import random
import struct
import time

import numpy as np
import pytest

from localm.model_manager import gguf_dead_bytes as dead
from localm.model_manager.gguf import GGML_TYPE_BLOCKS, scan_gguf
from tests.gguf_quantizer_harness import HarnessUnavailable, Quantizer
from tests.test_gguf_integrity_scan import write_gguf


@pytest.fixture(scope="module")
def quantizer():
    try:
        return Quantizer()
    except HarnessUnavailable as exc:
        pytest.skip(f"no usable ggml library: {exc}")


def _judged(quantizer):
    return [t for t in sorted(dead.RULES) if dead.RULES[t].high and quantizer.can_quantize(t)]


def _rows(blk: int, rng: random.Random) -> dict:
    n = blk * 64
    rows = {"zero": [0.0] * n, "const": [0.3] * n, "neg": [-0.3] * n}
    for mag in (1.0, 0.05, 1e-3, 3e-4):
        rows[f"normal-{mag}"] = [rng.gauss(0, mag) for _ in range(n)]
        rows[f"sparse-{mag}"] = [rng.gauss(0, mag) if rng.random() < 0.1 else 0.0 for _ in range(n)]
    padded = [rng.gauss(0, 0.05) for _ in range(n)]
    for k in range(0, n, blk * 4):
        padded[k:k + blk] = [0.0] * blk
    rows["padded"] = padded
    return rows


def test_blocks_the_ggml_quantizer_writes_are_never_flagged(quantizer):
    rng = random.Random(11)
    flagged = []
    for type_id in _judged(quantizer):
        blk = GGML_TYPE_BLOCKS[type_id][1]
        for label, row in _rows(blk, rng).items():
            for imatrix in (None, [1.0] * len(row)):
                hits = dead.RULES[type_id].high(quantizer.quantize(type_id, row, imatrix=imatrix))
                flagged += [(GGML_TYPE_BLOCKS[type_id][0], label, h.reason) for h in hits]
    assert flagged == []


def test_weights_too_small_for_the_scale_are_never_a_high_finding(quantizer):
    rng = random.Random(5)
    for type_id in _judged(quantizer):
        blk = GGML_TYPE_BLOCKS[type_id][1]
        row = [rng.gauss(0, 1e-9) for _ in range(blk * 32)]
        for imatrix in (None, [1.0] * len(row)):
            hits = dead.RULES[type_id].high(quantizer.quantize(type_id, row, imatrix=imatrix))
            assert not [h for h in hits if h.severity == dead.HIGH], GGML_TYPE_BLOCKS[type_id][0]


# (type id, offset of the byte to set in the block an all-zero row quantizes to,
# value, severity of the finding)
_TAMPER = [
    (2, 6, 0x13, dead.MEDIUM), (3, 8, 0x21, dead.MEDIUM), (6, 9, 0x11, dead.MEDIUM),
    (7, 12, 0x11, dead.MEDIUM), (10, 30, 0x01, dead.MEDIUM), (11, 50, 0x01, dead.MEDIUM),
    (12, 40, 0x01, dead.MEDIUM), (13, 90, 0x01, dead.MEDIUM), (14, 20, 0x01, dead.MEDIUM),
    (16, 10, 0x01, dead.MEDIUM), (17, 20, 0x01, dead.MEDIUM), (18, 30, 0x01, dead.MEDIUM),
    (19, 12, 0x01, dead.MEDIUM), (20, 7, 0x01, dead.MEDIUM), (21, 40, 0x01, dead.MEDIUM),
    (22, 40, 0x01, dead.MEDIUM), (23, 40, 0x01, dead.MEDIUM), (41, 7, 0x00, dead.MEDIUM),
    (42, 7, 0x00, dead.MEDIUM),
]


@pytest.mark.parametrize("type_id, offset, value, severity", _TAMPER,
                         ids=[GGML_TYPE_BLOCKS[t[0]][0] for t in _TAMPER])
def test_data_behind_a_zero_scale_is_flagged(quantizer, type_id, offset, value, severity):
    blk, size = GGML_TYPE_BLOCKS[type_id][1:]
    clean = bytearray(quantizer.quantize(type_id, [0.0] * blk * 4))
    assert dead.RULES[type_id].high(bytes(clean)) == []
    tampered = bytearray(clean)
    tampered[size + offset] = value
    hits = dead.RULES[type_id].high(bytes(tampered))
    assert [(h.offset, h.severity) for h in hits] == [(size, severity)]
    assert "zero scale" in hits[0].reason


def test_a_scale_that_is_not_a_number_is_flagged(quantizer):
    for type_id in (2, 12, 14, 16):
        blk, size = GGML_TYPE_BLOCKS[type_id][1:]
        data = bytearray(quantizer.quantize(type_id, [0.5] * blk * 4))
        data[size + (0 if type_id != 14 else 208)] = 0x00
        data[size + (1 if type_id != 14 else 209)] = 0x7E
        hits = dead.RULES[type_id].high(bytes(data))
        assert [h.reason for h in hits] == ["a scale that is not a number"], type_id


def test_a_trit_byte_no_encoder_writes_is_flagged(quantizer):
    block = bytearray(quantizer.quantize(34, [0.0] * 256))
    block[10] = 20
    block[49] = 0x01
    hits = dead.RULES[34].high(bytes(block))
    assert {h.reason for h in hits} >= {"a trit byte no encoder writes"}
    assert dead.RULES[34].high(bytes(quantizer.quantize(34, [0.0] * 256))) == []


def test_a_two_bit_code_of_three_is_flagged_in_ternary_2bit(quantizer):
    block = bytearray(quantizer.quantize(35, [0.3] * 256))
    assert dead.RULES[35].high(bytes(block)) == []
    block[5] = 0xFF
    assert [h.reason for h in dead.RULES[35].high(bytes(block))] == ["a 2-bit code no encoder writes"]


def test_mxfp4_flags_a_non_number_scale_and_not_a_minus_zero_code(quantizer):
    block = bytearray(quantizer.quantize(39, [0.5] * 32))
    assert dead.RULES[39].high(bytes(block)) == []
    block[3] = 0x88
    assert dead.RULES[39].high(bytes(block)) == []
    block[0] = 0xFF
    assert [h.reason for h in dead.RULES[39].high(bytes(block))] == ["a scale that is not a number"]


def test_nvfp4_flags_the_unused_top_bit_and_quants_behind_a_zero_scale(quantizer):
    base = bytearray(quantizer.quantize(40, [0.5] * 64))
    assert dead.RULES[40].high(bytes(base)) == []
    top = bytearray(base)
    top[1] |= 0x80
    assert [h.reason for h in dead.RULES[40].high(bytes(top))] == [
        "a scale with its unused top bit set"]
    zero = bytearray(base)
    zero[2] = 0
    zero[4 + 16] = 0x31
    assert [h.reason for h in dead.RULES[40].high(bytes(zero))] == ["quants behind a zero scale"]


def _floats(dtype, values) -> bytes:
    return np.array(values, dtype=dtype).tobytes()


def test_nan_weights_are_flagged_and_other_special_floats_are_not():
    cases = {
        "float32": _floats(np.float32, [1.0, np.nan, np.inf, -np.inf, 0.0, -0.0, 1e-40]),
        "float16": _floats(np.float16, [1.0, np.nan, np.inf, -np.inf, 0.0, -0.0, 6e-8]),
        "float64": _floats(np.float64, [1.0, np.nan, np.inf, -np.inf, 0.0, -0.0, 1e-310]),
    }
    for name, data in cases.items():
        hits, inf = dead._float_hits(data, name)
        assert [h.offset // dead._FLOAT_LAYOUTS[name][0] for h in hits] == [1], name
        assert inf == 2, name
    bf16 = np.array([0x3F80, 0x7FC0, 0x7F80, 0xFF80, 0x0000, 0x7F81], dtype=np.uint16).tobytes()
    assert [h.offset // 2 for h in dead._float_hits(bf16, "bfloat16")[0]] == [1, 5]
    payload = np.array([0x7C01, 0x7D00], dtype=np.uint16).tobytes()
    assert len(dead._float_hits(payload, "float16")[0]) == 2


def test_a_file_of_nothing_but_flagged_blocks_costs_no_more_than_a_clean_one():
    chunk = struct.pack("<H", 0) + bytes(range(1, 33))
    data = chunk * 200_000
    started = time.perf_counter()
    hits = dead.RULES[8].high(data)
    assert len(hits) == dead.MAX_HITS_PER_TENSOR
    nan = bytes([0xFF, 0x7F]) * 2_000_000
    assert len(dead.RULES[30].high(nan)) == dead.MAX_HITS_PER_TENSOR
    assert time.perf_counter() - started < 5


def test_every_type_has_a_state(quantizer):
    for type_id, (name, _blk, size) in GGML_TYPE_BLOCKS.items():
        rule = dead.rules_for(type_id, name, size)
        assert rule.high or rule.notes or rule.every_bit_live or rule.not_judged, name


def _gguf_with(tmp_path, type_id: int, data: bytes, name: str = "blk.0.ffn_down.weight"):
    blk = GGML_TYPE_BLOCKS[type_id][1]
    return write_gguf(tmp_path / "m.gguf", [(name, (blk * len(data) // GGML_TYPE_BLOCKS[type_id][2],),
                                              type_id, data)])


def test_the_scan_names_the_tensor_and_block_that_hold_hidden_data(tmp_path, quantizer):
    size = GGML_TYPE_BLOCKS[12][2]
    data = bytearray(quantizer.quantize(12, [0.5] * 256 * 4))
    data[2 * size] = 0x00
    data[2 * size + 1] = 0x7E
    path = _gguf_with(tmp_path, 12, bytes(data))
    report = scan_gguf(path)
    finding = next(f for f in report.findings if f.code == "gguf-dead-bytes")
    assert finding.severity == "high"
    assert "Q4_K" in finding.message and "blk.0.ffn_down.weight" in finding.message
    offset = int(finding.message.rsplit("at byte ", 1)[1])
    assert path.read_bytes()[offset:offset + 2] == b"\x00\x7e"


def test_content_behind_a_zero_scale_that_quantizers_also_write_is_counted_not_a_finding(
        tmp_path, quantizer):
    size = GGML_TYPE_BLOCKS[12][2]
    data = bytearray(quantizer.quantize(12, [0.0] * 256 * 4))
    data[2 * size + 40] = 0x01
    report = scan_gguf(_gguf_with(tmp_path, 12, bytes(data)))
    assert not report.findings
    assert any("Q4_K" in line and "1 block(s)" in line and "counted, not a finding" in line
               for line in report.not_judged)


def test_a_clean_file_reads_every_judged_tensor_and_lists_the_unjudged(tmp_path, quantizer):
    good = quantizer.quantize(12, [random.Random(1).gauss(0, 0.05) for _ in range(256 * 4)])
    other = bytes(18 * 2)
    report = scan_gguf(write_gguf(tmp_path / "m.gguf", [
        ("a.weight", (256 * 4,), 12, good), ("b.weight", (64,), 142, other)]))
    assert not report.findings
    assert any("Q4_K" in line and "read in full" in line for line in report.checked)


def test_progress_covers_the_bytes_read_and_a_callback_can_stop_the_scan(tmp_path, quantizer):
    size = GGML_TYPE_BLOCKS[8][2]
    data = quantizer.quantize(8, [0.1] * 32 * 64)
    path = write_gguf(tmp_path / "m.gguf", [("a.weight", (32 * 64,), 8, data)])
    seen = []
    scan_gguf(path, progress=lambda done, total: seen.append((done, total)))
    assert seen[-1][0] == seen[-1][1] >= size * 64

    class Stop(Exception):
        pass

    def stop(done, total):
        raise Stop

    with pytest.raises(Stop):
        scan_gguf(path, progress=stop)


def test_a_five_dimensional_tensor_is_read_in_full(tmp_path):
    data = struct.pack("<32f", *range(32))
    path = write_gguf(tmp_path / "m.gguf", [("patch_embedding.weight", (2, 2, 2, 2, 2), 0, data)])
    report = scan_gguf(path)
    assert report.incomplete == [] and report.findings == []
    assert any("F32" in line and "read in full" in line for line in report.checked)


def test_a_nan_weight_in_a_five_dimensional_tensor_is_found(tmp_path):
    data = struct.pack("<32f", *range(32))[:20] + struct.pack("<I", 0x7FC00000) + bytes(104)
    path = write_gguf(tmp_path / "m.gguf", [("patch_embedding.weight", (2, 2, 2, 2, 2), 0, data)])
    report = scan_gguf(path)
    finding = next(f for f in report.findings if f.code == "gguf-dead-bytes")
    offset = int(finding.message.rsplit("at byte ", 1)[1])
    assert path.read_bytes()[offset:offset + 4] == struct.pack("<I", 0x7FC00000)
