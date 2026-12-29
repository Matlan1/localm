# SPDX-License-Identifier: AGPL-3.0-or-later
"""The weight bytes the runtime keeps file-mapped even when a load reads the
model into memory (``gguf_lazy_mapped_bytes``), and the pin of the upstream
source that list was derived from.

The byte count runs against REAL GGUF files built byte by byte
(``tests.test_gguf_moe_vram_sizing._gguf_with_tensors``); the size threshold is
lowered through ``min_bytes`` so a fixture needs thousands of bytes, not 4 GiB.
"""

from pathlib import Path
from unittest.mock import patch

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


class TestHostileOffsets:
    """A damaged or crafted header cannot make a tensor larger than the file."""

    def test_offsets_past_the_data_section_are_clamped_to_it(self):
        parsed = ([("a", 0), (TABLE, 100), ("z", 10 ** 15)], 1000, 0)
        sizes = gguf_mod._tensor_sizes_by_name(Path("m.gguf"), parsed)
        assert sizes == {"a": 100, TABLE: 900, "z": 0}

    def test_the_data_section_starts_after_the_header(self):
        parsed = ([("a", 0), (TABLE, 100)], 1000, 600)
        sizes = gguf_mod._tensor_sizes_by_name(Path("m.gguf"), parsed)
        assert sizes[TABLE] == 300 and sum(sizes.values()) == 400

    def test_a_table_declared_past_the_file_counts_nothing(self):
        parsed = ([("a", 0), (TABLE, 5000)], 1000, 0)
        assert gguf_mod._tensor_sizes_by_name(Path("m.gguf"), parsed)[TABLE] == 0

    def test_a_table_as_big_as_the_whole_load_is_not_subtracted(self):
        from localm.inference.backends.llamacpp._sizing import VramSizingMixin
        backend = type("B", (VramSizingMixin,), {})()
        with patch.object(VramSizingMixin, "_lazy_mapped_bytes", return_value=1000):
            assert backend._mmap_plain_bytes(1000, True) is None
            assert backend._mmap_plain_bytes(900, True) is None
            assert backend._mmap_plain_bytes(1001, True) == 1


class TestLazyBuildsArePinned:
    def test_every_build_this_release_installs_is_a_checked_build(self):
        from localm.setup_llama import pins
        assert {pins._PINNED_TAG, pins._MACOS_X64_TAG, pins._HIP_LINUX_TAG, pins._ROCM_TAG,
                pins._ROCM_BUILD} <= gguf_mod.LAZY_CHECKED_BUILDS

    def test_the_checked_builds_are_exactly_the_ones_whose_source_was_read(self):
        assert gguf_mod.LAZY_CHECKED_BUILDS == {
            "b13800", "b13683", "b13361", "b13170", "b1404", "b1404-cpu-b13170",
            "b13029", "b1400", "b1400-cpu-b13029",
            "b1415", "b1415-cpu-b13614", "b1422", "b1422-cpu-b13800"}
