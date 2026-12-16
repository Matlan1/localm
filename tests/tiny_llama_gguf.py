"""A minimal llama-architecture GGUF file that llama.cpp accepts in a metadata-only load."""
from __future__ import annotations

import struct
from pathlib import Path

from tests.test_gguf_integrity_scan import F32, _s, write_gguf

_U32, _F32, _STR, _ARR = 4, 6, 8, 9
N_EMBD, N_FF, N_VOCAB, N_HEAD = 16, 32, 8, 2


def _u32(key: str, value: int) -> bytes:
    return _s(key) + struct.pack("<II", _U32, value)


def _f32(key: str, value: float) -> bytes:
    return _s(key) + struct.pack("<If", _F32, value)


def _array(key: str, elem_type: int, packed: bytes, count: int) -> bytes:
    return _s(key) + struct.pack("<IIQ", _ARR, elem_type, count) + packed


def _tensor(name: str, dims: tuple) -> tuple:
    count = 1
    for d in dims:
        count *= d
    return (name, dims, F32, struct.pack(f"<{count}f", *([0.01] * count)))


def tiny_llama_tensors(extra: tuple = ()) -> list:
    layer = [("attn_norm.weight", (N_EMBD,)), ("attn_q.weight", (N_EMBD, N_EMBD)),
             ("attn_k.weight", (N_EMBD, N_EMBD)), ("attn_v.weight", (N_EMBD, N_EMBD)),
             ("attn_output.weight", (N_EMBD, N_EMBD)), ("ffn_norm.weight", (N_EMBD,)),
             ("ffn_gate.weight", (N_EMBD, N_FF)), ("ffn_down.weight", (N_FF, N_EMBD)),
             ("ffn_up.weight", (N_EMBD, N_FF))]
    tensors = [_tensor("token_embd.weight", (N_EMBD, N_VOCAB)), _tensor("output_norm.weight", (N_EMBD,)),
               _tensor("output.weight", (N_EMBD, N_VOCAB))]
    tensors += [_tensor(f"blk.{i}.{name}", dims) for i in range(2) for name, dims in layer]
    tensors += [_tensor(name, dims) for name, dims in extra]
    return tensors


def write_tiny_llama(path: Path, extra: tuple = ()) -> Path:
    tokens = [f"t{i}".encode() for i in range(N_VOCAB)]
    kvs = (
        _s("general.name") + struct.pack("<I", _STR) + _s("tiny"),
        _u32("llama.context_length", 64), _u32("llama.embedding_length", N_EMBD),
        _u32("llama.block_count", 2), _u32("llama.feed_forward_length", N_FF),
        _u32("llama.attention.head_count", N_HEAD), _u32("llama.attention.head_count_kv", N_HEAD),
        _f32("llama.attention.layer_norm_rms_epsilon", 1e-5), _u32("llama.rope.dimension_count", N_EMBD // N_HEAD),
        _s("tokenizer.ggml.model") + struct.pack("<I", _STR) + _s("llama"),
        _array("tokenizer.ggml.tokens", _STR, b"".join(struct.pack("<Q", len(t)) + t for t in tokens), N_VOCAB),
        _array("tokenizer.ggml.scores", _F32, struct.pack(f"<{N_VOCAB}f", *([0.0] * N_VOCAB)), N_VOCAB),
        _array("tokenizer.ggml.token_type", 5, struct.pack(f"<{N_VOCAB}i", *([1] * N_VOCAB)), N_VOCAB),
    )
    return write_gguf(path, tiny_llama_tensors(extra), extra_kvs=kvs)
