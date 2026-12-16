"""A Qwen (first generation) GGUF is only correct up to the window the model was
trained on, so localm reads that window from the file's shape and keeps the
context at it."""
from __future__ import annotations

import pytest

from localm.model_manager.gguf import QWEN_V1_WINDOWS, gguf_window_limit
from tests.test_model_capabilities import _kv_string, _kv_uint32, write_gguf


def _qwen(path, *, arch="qwen", embedding=5120, blocks=40, ctx=8192):
    return write_gguf(path, [
        ("general.architecture", _kv_string(arch)),
        (f"{arch}.context_length", _kv_uint32(ctx)),
        (f"{arch}.embedding_length", _kv_uint32(embedding)),
        (f"{arch}.block_count", _kv_uint32(blocks)),
    ])


def test_a_14b_file_is_limited_to_its_trained_window(tmp_path):
    window, reason = gguf_window_limit(_qwen(tmp_path / "m.gguf"))
    assert window == 2048
    assert "2048 tokens" in reason and "8192" in reason and "Hugging Face" in reason


def test_a_7b_file_is_limited_below_its_declared_context(tmp_path):
    path = _qwen(tmp_path / "m.gguf", embedding=4096, blocks=32, ctx=32768)
    assert gguf_window_limit(path)[0] == 8192


@pytest.mark.parametrize("shape,ctx", [((2048, 24), 8192), ((8192, 80), 32768)])
def test_a_file_whose_window_equals_its_declared_context_is_not_limited(tmp_path, shape, ctx):
    assert QWEN_V1_WINDOWS[shape] == ctx
    assert gguf_window_limit(_qwen(tmp_path / "m.gguf", embedding=shape[0], blocks=shape[1],
                                   ctx=ctx)) is None


def test_other_architectures_are_not_limited(tmp_path):
    assert gguf_window_limit(_qwen(tmp_path / "a.gguf", arch="qwen2")) is None


def test_a_qwen_file_of_another_shape_is_warned_not_capped(tmp_path):
    window, reason = gguf_window_limit(_qwen(tmp_path / "b.gguf", embedding=1234, blocks=7))
    assert window is None
    assert "does not say" in reason and "Hugging Face" in reason


def test_an_unreadable_file_is_not_limited(tmp_path):
    (tmp_path / "c.gguf").write_bytes(b"not a gguf")
    assert gguf_window_limit(tmp_path / "c.gguf") is None


def _backend(path, *, n_ctx_max, ctx_auto, free=int(80e9)):
    from localm.inference.backends.gguf import GgufBackend
    b = GgufBackend.__new__(GgufBackend)
    b.model_path = str(path)
    b.n_ctx, b.n_ctx_max, b.ctx_auto = 4096, n_ctx_max, ctx_auto
    b._free_vram_bytes = lambda: free
    b._model_bytes = lambda: int(2e9)
    return b


@pytest.mark.parametrize("ctx_auto,n_ctx_max", [(False, 0), (False, 100000), (True, 0), (True, 100000)])
def test_the_backends_context_ceiling_never_passes_the_window(tmp_path, ctx_auto, n_ctx_max):
    backend = _backend(_qwen(tmp_path / "m.gguf"), n_ctx_max=n_ctx_max, ctx_auto=ctx_auto)
    assert backend._effective_ctx_max() == 2048
    assert backend._trained_ctx() == 2048


def test_a_model_without_a_window_limit_keeps_its_ceiling(tmp_path):
    backend = _backend(_qwen(tmp_path / "m.gguf", arch="qwen2"), n_ctx_max=100000, ctx_auto=False)
    assert backend._effective_ctx_max() == 100000
    assert backend._trained_ctx() == 8192
