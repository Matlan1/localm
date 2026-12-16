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
