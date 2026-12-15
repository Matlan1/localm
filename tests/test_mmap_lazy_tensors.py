# SPDX-License-Identifier: AGPL-3.0-or-later
"""The weight bytes the runtime keeps file-mapped even when a load reads the
model into memory (``gguf_lazy_mapped_bytes``), and the pin of the upstream
source that list was derived from.

The byte count runs against REAL GGUF files built byte by byte
(``tests.test_gguf_moe_vram_sizing._gguf_with_tensors``); the size threshold is
lowered through ``min_bytes`` so a fixture needs thousands of bytes, not 4 GiB.
"""

import pytest

from localm.model_manager import gguf as gguf_mod
from localm.model_manager.gguf import (LAZY_PER_LAYER_EMBD_ARCHES,
                                       LAZY_TENSOR_MIN_BYTES,
                                       gguf_lazy_mapped_bytes)
from tests.test_gguf_moe_vram_sizing import _T_STRING, _gguf_with_tensors

TABLE = "per_layer_token_embd.weight"


def _kv(arch):
    return [("general.architecture", _T_STRING, arch)]


class TestLazyMappedBytes:
    def test_a_marked_architectures_big_table_is_counted(self, tmp_path):
        path = _gguf_with_tensors(tmp_path / "m.gguf", _kv("qwen4exp"), [
            ("blk.0.attn_q.weight", [4], 0, 100),
            ("token_embd.weight", [4], 0, 3000),
            (TABLE, [4], 0, 5000)])
        assert gguf_lazy_mapped_bytes(path, min_bytes=4000) == 5000

    def test_a_table_at_or_under_the_threshold_is_read_in_full(self, tmp_path):
        path = _gguf_with_tensors(tmp_path / "m.gguf", _kv("qwen4exp"),
                                  [(TABLE, [4], 0, 4000)])
        assert gguf_lazy_mapped_bytes(path, min_bytes=4000) == 0

    def test_an_architecture_that_does_not_mark_the_table_counts_nothing(self, tmp_path):
        path = _gguf_with_tensors(tmp_path / "m.gguf", _kv("gemma3n"),
                                  [(TABLE, [4], 0, 5000)])
        assert gguf_lazy_mapped_bytes(path, min_bytes=4000) == 0

    def test_a_big_token_embedding_is_not_a_marked_tensor(self, tmp_path):
        path = _gguf_with_tensors(tmp_path / "m.gguf", _kv("qwen4exp"),
                                  [("token_embd.weight", [4], 0, 5000)])
        assert gguf_lazy_mapped_bytes(path, min_bytes=4000) == 0

    def test_a_table_in_a_later_split_part_is_found_from_the_first(self, tmp_path):
        first = _gguf_with_tensors(tmp_path / "m-00001-of-00002.gguf", _kv("qwen4exp"),
                                   [("blk.0.attn_q.weight", [4], 0, 100)])
        _gguf_with_tensors(tmp_path / "m-00002-of-00002.gguf", _kv("qwen4exp"),
                           [(TABLE, [4], 0, 5000)])
        assert gguf_lazy_mapped_bytes(first, min_bytes=4000) == 5000

    @pytest.mark.parametrize("content", [b"", b"GGUF", b"not a gguf at all"])
    def test_an_unreadable_file_is_unknown_not_zero(self, tmp_path, content):
        path = tmp_path / "m.gguf"
        path.write_bytes(content)
        assert gguf_lazy_mapped_bytes(path, min_bytes=4000) is None

    def test_a_missing_file_is_unknown_not_zero(self, tmp_path):
        assert gguf_lazy_mapped_bytes(tmp_path / "absent.gguf") is None

    def test_the_default_threshold_is_four_gib(self):
        assert LAZY_TENSOR_MIN_BYTES == 4 * 1024 ** 3


class TestLazyListIsPinnedToTheRuntimeSource:
    def test_the_list_names_the_architectures_marked_at_the_pinned_build(self):
        assert LAZY_PER_LAYER_EMBD_ARCHES == frozenset(
            {"qwen4exp", "gemma4", "deepseek41", "hy_v4_flash"})

    def test_the_source_tag_equals_the_provisioned_pin(self):
        """A runtime bump fails here until the list is re-derived from upstream's
        TENSOR_READ_LAZY users at the new tag and LAZY_TENSOR_SOURCE_TAG is
        updated with it."""
        from localm.setup_llama import pins
        assert gguf_mod.LAZY_TENSOR_SOURCE_TAG == pins._PINNED_TAG
