"""What the integrity scan judges in the tensor data of a GGUF file.

Every tensor type has a ``TypeRules`` entry. A rule inspects whole blocks and
lists the ones that hold bytes no dequantizer reads in a form no quantizer
writes: data behind a zero scale, a code the encoder never emits, a NaN. The
rules work on one chunk of a tensor at a time with byte operations that run in
C (strided slices, ``find``, ``translate``, ``count``); Python looks only at the
rare blocks those pick out. Each rule stops listing hits at
``MAX_HITS_PER_TENSOR``, so a file made only of such blocks costs no more to
scan than an honest one.

What a rule treats as dead is what the dequantizer in ggml multiplies by zero or
never reads: with a zero scale ``d`` every quant of the block, with a zero
sub-block scale that sub-block, and so on per format (``describe`` says which).
A block with a zero scale is clean when its other bytes are what the quantizers
write for an all-zero block. Otherwise it is severity ``medium``: quantizers also
write content behind a zero scale for weights too small for the scale and for
experts the importance matrix never reached, and nothing in such a block tells
that from hidden data. The scan counts those blocks and does not call them a
finding. Severity ``high`` is for what no quantizer writes: NaN weights, a scale
that is not a number, and codes an encoder never emits.

Each type is in one of three states: a rule flags blocks, a rule only counts a
case honest files also produce, or the type is not judged (``not_judged`` says
why). A type whose every bit is a live weight bit has ``every_bit_live`` set.

What no rule can see: data placed in the low bits of weights that still count,
in a sub-block whose scale is small but not zero, or in a tensor the model
never reads.
"""
from __future__ import annotations

import struct
from dataclasses import dataclass
from typing import Callable, NamedTuple, Optional

# Most hits one tensor lists.
MAX_HITS_PER_TENSOR = 1000
# Bytes of tensor data handed to a rule at a time, rounded down to whole blocks.
CHUNK_BYTES = 4 * 1024 * 1024
# Distinct blocks whose verdict is remembered while one chunk is scanned.
_CACHE_MAX = 4096

HIGH = "high"
MEDIUM = "medium"


class Hit(NamedTuple):
    """A flagged block: its byte *offset* in the chunk, what is wrong, and the
    severity (``high`` or ``medium``)."""
    offset: int
    reason: str
    severity: str = HIGH


@dataclass(frozen=True)
class TypeRules:
    """The checks of one tensor type. ``high`` lists blocks to flag; ``notes``
    returns a count to mention; ``code`` names the finding; ``every_bit_live``
    marks a type with nothing to hide; ``not_judged`` says why a type has no
    rule."""
    name: str
    block_bytes: int
    high: Optional[Callable[[bytes], list[Hit]]] = None
    notes: Optional[Callable[[bytes], int]] = None
    code: str = "gguf-dead-bytes"
    describe: str = ""
    every_bit_live: bool = False
    not_judged: str = ""


# ---------------------------------------------------------------------------
# Helpers.
# ---------------------------------------------------------------------------

def _marks(values: bytes, mask: int, want: Optional[int] = None) -> bytes:
    """1 where ``value & mask == want`` (every bit of *mask* when *want* is None),
    else 0, for each byte of *values*."""
    want = mask if want is None else want
    return values.translate(bytes(1 if (i & mask) == want else 0 for i in range(256)))


def _value_marks(values: bytes, members) -> bytes:
    """1 where the byte is one of *members*, else 0."""
    wanted = frozenset(members)
    return values.translate(bytes(1 if i in wanted else 0 for i in range(256)))


def _same(data: bytes, value: int) -> bool:
    return data.count(value) == len(data)


# ---------------------------------------------------------------------------
# Floats.
# ---------------------------------------------------------------------------

# (width, top byte exponent bits, next byte exponent bits, top byte mantissa
# bits, next byte mantissa bits) of little-endian floats.
_FLOAT_LAYOUTS = {
    "float16": (2, 0x7C, 0x00, 0x03, 0xFF),
    "bfloat16": (2, 0x7F, 0x80, 0x00, 0x7F),
    "float32": (4, 0x7F, 0x80, 0x00, 0x7F),
    "float64": (8, 0x7F, 0xF0, 0x00, 0x0F),
}


def _float_hits(chunk: bytes, name: str) -> tuple[list, int]:
    """``(NaN hits, infinity count)`` in the little-endian floats of *chunk*."""
    width, top_exp, nxt_exp, top_mant, nxt_mant = _FLOAT_LAYOUTS[name]
    n = len(chunk) // width
    if not n:
        return [], 0
    span = n * width
    top = chunk[width - 1:span:width]
    nxt = chunk[width - 2:span:width]
    marks = _marks(top, top_exp)
    hits: list = []
    inf = 0
    i = marks.find(1)
    while i != -1 and len(hits) < MAX_HITS_PER_TENSOR and inf < MAX_HITS_PER_TENSOR:
        if (nxt[i] & nxt_exp) == nxt_exp:
            base = i * width
            if (top[i] & top_mant) or (nxt[i] & nxt_mant) or any(chunk[base:base + width - 2]):
                hits.append(Hit(base, f"a NaN {name} weight"))
            else:
                inf += 1
        i = marks.find(1, i + 1)
    return hits, inf


def _float_rule(name: str, block: int, type_name: str) -> TypeRules:
    return TypeRules(
        type_name, block, lambda c: _float_hits(c, name)[0], lambda c: _float_hits(c, name)[1],
        describe="NaN weights are flagged; an infinite weight is counted; -0.0 and "
                 "subnormals are honest")


# ---------------------------------------------------------------------------
# Blocks with a zero scale.
# ---------------------------------------------------------------------------

class _Zero(NamedTuple):
    """One scale of a block: where its f16 sits, what a quantizer writes in the
    block when the scale is zero for an all-zero input (``canon``), and what the
    scale kills."""
    offset: int
    canon: Callable[[bytes], bool]
    what: str


def _zero_scale_hits(chunk: bytes, block: int, zeros: tuple[_Zero, ...]) -> list[Hit]:
    n = len(chunk) // block
    if not n:
        return []
    span = n * block
    hits: list = []
    cache: dict = {}
    for z in zeros:
        lo = chunk[z.offset:span:block]
        hi = chunk[z.offset + 1:span:block]
        i = lo.find(0)
        while i != -1 and len(hits) < MAX_HITS_PER_TENSOR:
            if not hi[i] & 0x7F:
                start = i * block
                blk = chunk[start:start + block]
                key = (z.offset, blk)
                verdict = cache.get(key)
                if verdict is None:
                    verdict = 0 if z.canon(blk) else 1
                    if len(cache) < _CACHE_MAX:
                        cache[key] = verdict
                if verdict:
                    hits.append(Hit(start, f"{z.what} behind a zero scale", MEDIUM))
            i = lo.find(0, i + 1)
        marks = _marks(hi, 0x7C)
        i = marks.find(1)
        while i != -1 and len(hits) < MAX_HITS_PER_TENSOR:
            hits.append(Hit(i * block, "a scale that is not a number"))
            i = marks.find(1, i + 1)
    hits.sort(key=lambda h: h.offset)
    return hits[:MAX_HITS_PER_TENSOR]


def _scaled(name: str, block: int, zeros: tuple[_Zero, ...], describe: str) -> TypeRules:
    return TypeRules(name, block, lambda c: _zero_scale_hits(c, block, zeros), describe=describe)


_ZERO_SCALE = "a zero scale with content no quantizer writes"


def _q4_0() -> TypeRules:
    return _scaled("Q4_0", 18, (_Zero(
        0, lambda b: _same(b[2:18], 0x88) or _same(b[2:18], 0),
        "quants"),), _ZERO_SCALE)


def _q4_1() -> TypeRules:
    return _scaled("Q4_1", 20, (_Zero(0, lambda b: _same(b[4:20], 0), "quants"),),
                   _ZERO_SCALE)


def _q5_0() -> TypeRules:
    def canon(b):
        return _same(b[6:22], 0) and (_same(b[2:6], 0) or _same(b[2:6], 0xFF))
    return _scaled("Q5_0", 22, (_Zero(0, canon, "quants"),), _ZERO_SCALE)


def _q5_1() -> TypeRules:
    return _scaled("Q5_1", 24, (_Zero(0, lambda b: _same(b[4:24], 0), "quants"),),
                   _ZERO_SCALE)


def _scales_k4(raw: bytes) -> tuple[list, list]:
    """The eight 6-bit scales and mins of Q4_K/Q5_K from their 12 packed bytes."""
    sc, mn = [], []
    for j in range(8):
        if j < 4:
            sc.append(raw[j] & 63)
            mn.append(raw[j + 4] & 63)
        else:
            sc.append((raw[j + 4] & 15) | ((raw[j - 4] >> 6) << 4))
            mn.append((raw[j + 4] >> 4) | ((raw[j] >> 6) << 4))
    return sc, mn


def _q4_k_family(name: str, block: int) -> TypeRules:
    def d_canon(b):
        return not any(_scales_k4(b[4:16])[0]) and _same(b[16:], 0)

    def m_canon(b):
        return not any(_scales_k4(b[4:16])[1])

    return _scaled(name, block, (_Zero(0, d_canon, "sub-block scales and quants"),
                                 _Zero(2, m_canon, "sub-block minimums")), _ZERO_SCALE)


def _q2_k() -> TypeRules:
    return _scaled("Q2_K", 84, (
        _Zero(80, lambda b: not any(x & 15 for x in b[:16]) and _same(b[16:80], 0),
              "sub-block scales and quants"),
        _Zero(82, lambda b: not any(x >> 4 for x in b[:16]), "sub-block minimums")),
        _ZERO_SCALE)


def _q3_k() -> TypeRules:
    return _scaled("Q3_K", 110, (_Zero(
        108, lambda b: _same(b[:108], 0), "scales and quants"),), _ZERO_SCALE)


def _q6_k() -> TypeRules:
    return _scaled("Q6_K", 210, (_Zero(
        208, lambda b: _same(b[:208], 0), "scales and quants"),),
        _ZERO_SCALE)


def _iq(name: str, block: int) -> TypeRules:
    return _scaled(name, block, (_Zero(0, lambda b: _same(b[2:], 0), "quants"),), _ZERO_SCALE)


def _iq1_m_hits(chunk: bytes) -> list[Hit]:
    """IQ1_M keeps its f16 scale in the top nibble of four 16-bit words at bytes
    48 to 55: the block has a zero scale when those nibbles read as zero (not
    counting the sign) and a scale that is not a number when its exponent bits are
    all one."""
    n = len(chunk) // 56
    if not n:
        return []
    span = n * 56
    top = [chunk[o:span:56] for o in (49, 51, 53, 55)]
    zero = int.from_bytes(_marks(top[0], 0xF0, 0), "little")
    for col, mask in ((top[1], 0xF0), (top[2], 0xF0), (top[3], 0x70)):
        zero &= int.from_bytes(_marks(col, mask, 0), "little")
    hits: list = []
    candidates = zero.to_bytes(n, "little")
    i = candidates.find(1)
    while i != -1 and len(hits) < MAX_HITS_PER_TENSOR:
        if not _same(chunk[i * 56:(i + 1) * 56], 0):
            hits.append(Hit(i * 56, "quants behind a zero scale that look like weights too "
                                    "small for the scale", MEDIUM))
        i = candidates.find(1, i + 1)
    flagged = int.from_bytes(_marks(top[3], 0x70), "little") & int.from_bytes(
        _marks(top[2], 0xC0), "little")
    candidates = flagged.to_bytes(n, "little")
    i = candidates.find(1)
    while i != -1 and len(hits) < MAX_HITS_PER_TENSOR:
        hits.append(Hit(i * 56, "a scale that is not a number"))
        i = candidates.find(1, i + 1)
    hits.sort(key=lambda h: h.offset)
    return hits[:MAX_HITS_PER_TENSOR]


def _iq4_xs() -> TypeRules:
    def ls(b):
        h = struct.unpack_from("<H", b, 2)[0]
        return [((b[4 + j // 2] >> (4 * (j % 2))) & 15) | (((h >> (2 * j)) & 3) << 4)
                for j in range(8)]

    def canon(b):
        return all(s == 32 and _same(b[8 + 16 * j:24 + 16 * j], 0x88)
                   for j, s in enumerate(ls(b)))

    return _scaled("IQ4_XS", 136, (_Zero(0, canon, "quants"),), _ZERO_SCALE)


# ---------------------------------------------------------------------------
# Ternary and 4-bit float types.
# ---------------------------------------------------------------------------

def _encoded_trits(v: int) -> int:
    return (v * 256 + 242) // 243


# The byte values the TQ1_0 encoder writes for five trits (qs) and for four (qh).
_TQ_QS_EMITTED = frozenset(_encoded_trits(v) for v in range(243))
_TQ_QH_EMITTED = frozenset(_encoded_trits(3 * v) for v in range(81))
_TQ_QS_ALIASES = tuple(sorted(set(range(256)) - _TQ_QS_EMITTED))
_TQ_QH_ALIASES = tuple(sorted(set(range(256)) - _TQ_QH_EMITTED))


def _tq1_0_aliases(chunk: bytes, block: int, qs_bytes: int, qh_bytes: int) -> list[Hit]:
    n = len(chunk) // block
    if not n:
        return []
    hits: list = []
    span = n * block
    marks = _value_marks(chunk[:span], _TQ_QS_ALIASES)
    i = marks.find(1)
    while i != -1 and len(hits) < MAX_HITS_PER_TENSOR:
        if i % block < qs_bytes:
            hits.append(Hit(i - i % block, "a trit byte no encoder writes"))
        i = marks.find(1, i + 1)
    for k in range(qh_bytes):
        col = chunk[qs_bytes + k:span:block]
        marks = _value_marks(col, _TQ_QH_ALIASES)
        i = marks.find(1)
        while i != -1 and len(hits) < MAX_HITS_PER_TENSOR:
            hits.append(Hit(i * block, "a trit byte no encoder writes"))
            i = marks.find(1, i + 1)
    hits.sort(key=lambda h: h.offset)
    return hits[:MAX_HITS_PER_TENSOR]


def _tq1_0() -> TypeRules:
    zero = _Zero(52, lambda b: _same(b[:48], 0x80) and _same(b[48:52], 0x7F),
                 "trits")

    def high(chunk):
        found = _tq1_0_aliases(chunk, 54, 48, 4) + _zero_scale_hits(chunk, 54, (zero,))
        found.sort(key=lambda h: h.offset)
        return found[:MAX_HITS_PER_TENSOR]
    return TypeRules("TQ1_0", 54, high,
                     describe="trit bytes no encoder writes, and a zero scale with trits")


_TQ2_TABLES = tuple(bytes(1 if ((i >> shift) & 3) == 3 else 0 for i in range(256))
                    for shift in (0, 2, 4, 6))


def _tq2_0() -> TypeRules:
    zero = _Zero(64, lambda b: _same(b[:64], 0x55), "quants")

    def high(chunk):
        n = len(chunk) // 66
        span = n * 66
        found = list(_zero_scale_hits(chunk, 66, (zero,)))
        coded: set = set()
        for table in _TQ2_TABLES:
            marks = chunk[:span].translate(table)
            i = marks.find(1)
            while i != -1 and len(coded) < MAX_HITS_PER_TENSOR:
                if i % 66 < 64:
                    coded.add(i - i % 66)
                i = marks.find(1, i + 1)
        found += [Hit(o, "a 2-bit code no encoder writes") for o in coded]
        found.sort(key=lambda h: h.offset)
        return found[:MAX_HITS_PER_TENSOR]
    return TypeRules("TQ2_0", 66, high, describe="a 2-bit code of 3, and a zero scale with codes")


def _mxfp4_high(chunk: bytes) -> list[Hit]:
    n = len(chunk) // 17
    col = chunk[0:n * 17:17]
    hits = []
    i = col.find(0xFF)
    while i != -1 and len(hits) < MAX_HITS_PER_TENSOR:
        hits.append(Hit(i * 17, "a scale that is not a number"))
        i = col.find(0xFF, i + 1)
    return hits


_NVFP4_SCALE_BYTES = (0x00, 0x7F) + tuple(range(0x80, 0x100))


def _nvfp4_high(chunk: bytes) -> list[Hit]:
    n = len(chunk) // 36
    span = n * 36
    hits: list = []
    for s in range(4):
        col = chunk[s:span:36]
        marks = _value_marks(col, _NVFP4_SCALE_BYTES)
        i = marks.find(1)
        while i != -1 and len(hits) < MAX_HITS_PER_TENSOR:
            start = i * 36
            d = col[i]
            qs = chunk[start + 4 + 8 * s:start + 12 + 8 * s]
            if d & 0x80:
                hits.append(Hit(start, "a scale with its unused top bit set"))
            elif (d & 0x7F) in (0, 0x7F) and any(qs):
                hits.append(Hit(start, "quants behind a zero scale"))
            i = marks.find(1, i + 1)
    hits.sort(key=lambda h: h.offset)
    return hits[:MAX_HITS_PER_TENSOR]


def _q1_0() -> TypeRules:
    return _scaled("Q1_0", 18, (_Zero(0, lambda b: _same(b[2:18], 0xFF), "signs"),), _ZERO_SCALE)


def _q2_0() -> TypeRules:
    return _scaled("Q2_0", 18, (_Zero(
        0, lambda b: _same(b[2:18], 0x55), "quants"),), _ZERO_SCALE)


def _q8_0_high(chunk: bytes) -> list[Hit]:
    from .gguf import _q8_0_hidden_offsets
    return [Hit(o, "data behind a zero scale")
            for o in _q8_0_hidden_offsets(chunk)[:MAX_HITS_PER_TENSOR]]


_LIVE = "every bit is part of the value"

RULES: dict[int, TypeRules] = {
    0: _float_rule("float32", 4, "F32"),
    1: _float_rule("float16", 2, "F16"),
    28: _float_rule("float64", 8, "F64"),
    30: _float_rule("bfloat16", 2, "BF16"),
    24: TypeRules("I8", 1, every_bit_live=True, describe=_LIVE),
    25: TypeRules("I16", 2, every_bit_live=True, describe=_LIVE),
    26: TypeRules("I32", 4, every_bit_live=True, describe=_LIVE),
    27: TypeRules("I64", 8, every_bit_live=True, describe=_LIVE),
    43: TypeRules("F8_E4M3", 1, every_bit_live=True, describe=_LIVE),
    2: _q4_0(),
    3: _q4_1(),
    6: _q5_0(),
    7: _q5_1(),
    8: TypeRules("Q8_0", 34, _q8_0_high, code="gguf-q8-zero-scale-data", describe=_ZERO_SCALE),
    10: _q2_k(),
    11: _q3_k(),
    12: _q4_k_family("Q4_K", 144),
    13: _q4_k_family("Q5_K", 176),
    14: _q6_k(),
    16: _iq("IQ2_XXS", 66),
    17: _iq("IQ2_XS", 74),
    18: _iq("IQ3_XXS", 98),
    19: _iq("IQ1_S", 50),
    29: TypeRules("IQ1_M", 56, _iq1_m_hits, describe=_ZERO_SCALE),
    20: _scaled("IQ4_NL", 18, (_Zero(
        0, lambda b: _same(b[2:18], 0x88) or _same(b[2:18], 0), "quants"),),
        _ZERO_SCALE),
    21: _iq("IQ3_S", 110),
    22: _iq("IQ2_S", 82),
    23: _iq4_xs(),
    34: _tq1_0(),
    35: _tq2_0(),
    39: TypeRules("MXFP4", 17, _mxfp4_high,
                  describe="a scale that is not a number; a -0.0 code is honest"),
    40: TypeRules("NVFP4", 36, _nvfp4_high,
                  describe="a scale with its unused top bit set, and quants behind a zero scale"),
    41: _q1_0(),
    42: _q2_0(),
}


# What a scan says about the blocks of a type without rules.
NO_RULE = "no check for hidden data in this type's blocks"


def rules_for(type_id: int, name: str, block_bytes: int) -> TypeRules:
    """The rules of *type_id*, or a NOT JUDGED entry for a type with none."""
    found = RULES.get(type_id)
    if found is not None:
        return found
    return TypeRules(name, block_bytes,
                     not_judged=NO_RULE)


def chunk_size(block_bytes: int) -> int:
    """A chunk length for a type of *block_bytes* bytes per block: whole blocks
    close to ``CHUNK_BYTES``."""
    return max(block_bytes, CHUNK_BYTES // block_bytes * block_bytes)
