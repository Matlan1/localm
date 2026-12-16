"""A minimal llama-architecture GGUF file that llama.cpp accepts in a metadata-only load."""
from __future__ import annotations

import struct
from pathlib import Path

from tests.test_gguf_integrity_scan import F32, _s, write_gguf

_U32, _F32, _STR, _ARR = 4, 6, 8, 9
N_VOCAB, N_HEAD = 8, 2
NVFP4 = 40
NVFP4_BLOCK, NVFP4_BYTES = 64, 36


def _u32(key: str, value: int) -> bytes:
    return _s(key) + struct.pack("<II", _U32, value)


def _f32(key: str, value: float) -> bytes:
    return _s(key) + struct.pack("<If", _F32, value)


def _array(key: str, elem_type: int, packed: bytes, count: int) -> bytes:
    return _s(key) + struct.pack("<IIQ", _ARR, elem_type, count) + packed


def _tensor(name: str, dims: tuple, quant: bool = False) -> tuple:
    count = 1
    for d in dims:
        count *= d
    if quant:
        return (name, dims, NVFP4, bytes(count // NVFP4_BLOCK * NVFP4_BYTES))
    return (name, dims, F32, struct.pack(f"<{count}f", *([0.01] * count)))


def tiny_llama_tensors(extra: tuple = (), nvfp4: bool = False) -> list:
    """The tensors of a two-layer llama model; with *nvfp4* the weight matrices are NVFP4 and
    stored without their scale tensors, as a file converted by an old llama.cpp holds them."""
    n_embd, n_ff = (64, 128) if nvfp4 else (16, 32)
    layer = [("attn_norm.weight", (n_embd,), False), ("attn_q.weight", (n_embd, n_embd), nvfp4),
             ("attn_k.weight", (n_embd, n_embd), nvfp4), ("attn_v.weight", (n_embd, n_embd), nvfp4),
             ("attn_output.weight", (n_embd, n_embd), nvfp4), ("ffn_norm.weight", (n_embd,), False),
             ("ffn_gate.weight", (n_embd, n_ff), nvfp4), ("ffn_down.weight", (n_ff, n_embd), nvfp4),
             ("ffn_up.weight", (n_embd, n_ff), nvfp4)]
    tensors = [_tensor("token_embd.weight", (n_embd, N_VOCAB)), _tensor("output_norm.weight", (n_embd,)),
               _tensor("output.weight", (n_embd, N_VOCAB))]
    tensors += [_tensor(f"blk.{i}.{name}", dims, quant) for i in range(2) for name, dims, quant in layer]
    tensors += [_tensor(name, dims) for name, dims in extra]
    return tensors


def write_tiny_llama(path: Path, extra: tuple = (), nvfp4: bool = False) -> Path:
    n_embd, n_ff = (64, 128) if nvfp4 else (16, 32)
    tokens = [f"t{i}".encode() for i in range(N_VOCAB)]
    kvs = (
        _s("general.name") + struct.pack("<I", _STR) + _s("tiny"),
        _u32("llama.context_length", 64), _u32("llama.embedding_length", n_embd),
        _u32("llama.block_count", 2), _u32("llama.feed_forward_length", n_ff),
        _u32("llama.attention.head_count", N_HEAD), _u32("llama.attention.head_count_kv", N_HEAD),
        _f32("llama.attention.layer_norm_rms_epsilon", 1e-5), _u32("llama.rope.dimension_count", n_embd // N_HEAD),
        _s("tokenizer.ggml.model") + struct.pack("<I", _STR) + _s("llama"),
        _array("tokenizer.ggml.tokens", _STR, b"".join(struct.pack("<Q", len(t)) + t for t in tokens), N_VOCAB),
        _array("tokenizer.ggml.scores", _F32, struct.pack(f"<{N_VOCAB}f", *([0.0] * N_VOCAB)), N_VOCAB),
        _array("tokenizer.ggml.token_type", 5, struct.pack(f"<{N_VOCAB}i", *([1] * N_VOCAB)), N_VOCAB),
    )
    return write_gguf(path, tiny_llama_tensors(extra, nvfp4), extra_kvs=kvs)
