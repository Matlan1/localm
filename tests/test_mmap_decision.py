# SPDX-License-Identifier: AGPL-3.0-or-later
"""The RAM-aware mmap decision for a GGUF load.

A load with every layer on the GPU reads its host-resident weights (the input
layer and any routed experts n_cpu_moe pins to system RAM) into memory when
they fit available RAM, and keeps the runtime's mmap default when they do not,
so a model whose CPU-resident part is larger than RAM pages from the file
instead of failing or swapping. A configured use_mmap of on or off always wins.

The decision runs against REAL GGUF files built byte by byte; only the system
RAM reading is patched. The load-param layer drives LlamaCpp.__init__ with the
real llama_model_params structs of every layout.
"""

import contextlib
from unittest.mock import MagicMock, patch

import pytest

from localm.inference.backends.gguf import GgufBackend
from localm.inference.backends.llamacpp import llama as llama_mod
from localm.inference.backends.llamacpp._sizing import (
    HOST_RAM_HEADROOM_BYTES, MmapDecision, decide_use_mmap, loaded_runtime_build,
    runtime_maps_lazy_tensors)
from localm.inference.backends.llamacpp._structs import (
    LLAMA_LOAD_MODE_AUTO, LLAMA_LOAD_MODE_MMAP, LLAMA_LOAD_MODE_NONE,
    LlamaModelParamsV1, LlamaModelParamsV2, LlamaModelParamsV3)
from tests.test_moe_auto_placement import EXPERT_BYTES, _dense_model, _moe_model

GIB = 1024 ** 3
PINNED_TWO = EXPERT_BYTES[0] + EXPERT_BYTES[1]


# --------------------------------------------------------------------------- #
#  decide_use_mmap: the rule itself                                           #
# --------------------------------------------------------------------------- #

class TestDecideUseMmap:
    @pytest.mark.parametrize("setting", ["on", "ON", " On "])
    @pytest.mark.parametrize("full", [True, False])
    def test_on_forces_mmap_whatever_the_ram(self, setting, full):
        d = decide_use_mmap(setting, full, 1, 64 * GIB, 64 * GIB)
        assert (d.use_mmap, d.reason) == (True, "user_on")

    @pytest.mark.parametrize("setting", ["off", "OFF"])
    @pytest.mark.parametrize("full", [True, False])
    def test_off_forces_no_mmap_even_when_the_weights_exceed_ram(self, setting, full):
        d = decide_use_mmap(setting, full, 100 * GIB, 8 * GIB, 1 * GIB)
        assert (d.use_mmap, d.reason) == (False, "user_off")

    def test_auto_full_offload_that_fits_reads_the_weights_into_memory(self):
        d = decide_use_mmap("auto", True, 4 * GIB, 32 * GIB, 16 * GIB)
        assert d == MmapDecision(False, "fits_ram", 4 * GIB, 32 * GIB, 16 * GIB)

    def test_auto_full_offload_that_exceeds_keeps_the_runtime_default(self):
        d = decide_use_mmap("auto", True, 40 * GIB, 32 * GIB, 16 * GIB)
        assert d == MmapDecision(None, "exceeds_ram", 40 * GIB, 32 * GIB, 16 * GIB)

    def test_the_headroom_boundary_is_inclusive(self):
        avail = 10 * GIB
        fits = decide_use_mmap("auto", True, avail - HOST_RAM_HEADROOM_BYTES, None, avail)
        over = decide_use_mmap("auto", True, avail - HOST_RAM_HEADROOM_BYTES + 1, None, avail)
        assert (fits.use_mmap, fits.reason) == (False, "fits_ram")
        assert (over.use_mmap, over.reason) == (None, "exceeds_ram")

    def test_unknown_ram_is_never_read_as_plenty(self):
        d = decide_use_mmap("auto", True, 1, None, None)
        assert (d.use_mmap, d.reason) == (None, "ram_unknown")

    def test_unknown_host_bytes_keep_the_runtime_default(self):
        d = decide_use_mmap("auto", True, None, 64 * GIB, 64 * GIB)
        assert (d.use_mmap, d.reason) == (None, "host_unknown")

    def test_auto_partial_offload_keeps_the_runtime_default(self):
        d = decide_use_mmap("auto", False, 1 * GIB, 64 * GIB, 32 * GIB)
        assert d == MmapDecision(None, "partial_offload", 1 * GIB, 64 * GIB, 32 * GIB)

    def test_a_partial_offload_whose_cpu_weights_exceed_ram_says_so(self):
        d = decide_use_mmap("auto", False, 100 * GIB, 8 * GIB, 1 * GIB)
        assert d == MmapDecision(None, "cpu_exceeds_ram", 100 * GIB, 8 * GIB, 1 * GIB)

    def test_the_partial_offload_headroom_boundary_is_inclusive(self):
        avail = 10 * GIB
        fits = decide_use_mmap("auto", False, avail - HOST_RAM_HEADROOM_BYTES, None, avail)
        over = decide_use_mmap("auto", False, avail - HOST_RAM_HEADROOM_BYTES + 1, None, avail)
        assert fits.reason == "partial_offload"
        assert over.reason == "cpu_exceeds_ram"

    @pytest.mark.parametrize("host, avail", [(None, 1), (100 * GIB, None)])
    def test_a_partial_offload_with_an_unknown_reading_is_not_flagged(self, host, avail):
        d = decide_use_mmap("auto", False, host, None, avail)
        assert (d.use_mmap, d.reason) == (None, "partial_offload")

    def test_off_keeps_the_ram_reading_for_the_load_warning(self):
        d = decide_use_mmap("off", False, 100 * GIB, 8 * GIB, 1 * GIB)
        assert d == MmapDecision(False, "user_off", 100 * GIB, 8 * GIB, 1 * GIB)

    @pytest.mark.parametrize("setting", [None, True, False, "", "maybe", 1])
    def test_anything_but_on_or_off_reads_as_auto(self, setting):
        d = decide_use_mmap(setting, True, 4 * GIB, 32 * GIB, 16 * GIB)
        assert (d.use_mmap, d.reason) == (False, "fits_ram")


# --------------------------------------------------------------------------- #
#  The sizing layer: host-resident bytes from the real file, RAM read once    #
# --------------------------------------------------------------------------- #

GPU = [{"index": 0, "name": "GPU 0", "total": 24 * GIB, "free": 20 * GIB}]


@pytest.fixture(autouse=True)
def _gpu_runtime():
    """A native runtime that ships a GPU backend, on a build whose GPU index
    space list_gpus can see."""
    with patch("localm.discover.native_backend_has_gpu", return_value=True), \
         patch("localm.discover._native_gpu_index_space_is_opaque", return_value=False):
        yield


def _backend(path, **kw):
    return GgufBackend(str(path), n_ctx=64, **kw)


@contextlib.contextmanager
def _ram(total, available, commit=None):
    """System RAM reads ``(total, available)``; the machine can commit *commit*
    more bytes, by default *available* (no page file beyond RAM). Yields the
    system_ram mock."""
    with patch("localm.sysstats.system_ram",
               MagicMock(return_value=(total, available))) as probe, \
            patch("localm.sysstats.commit_available",
                  MagicMock(return_value=available if commit is None else commit)):
        yield probe


class TestSplitAndAdapterBytes:
    def _split(self, tmp_path):
        from tests.test_gguf_moe_vram_sizing import _T_STRING, _gguf_with_tensors
        kv = [("general.architecture", _T_STRING, "llama")]
        first = _gguf_with_tensors(tmp_path / "m-00001-of-00002.gguf", kv,
                                   [("blk.0.attn_q.weight", [4], 0, 4096)])
        _gguf_with_tensors(tmp_path / "m-00002-of-00002.gguf", kv,
                           [("token_embd.weight", [4], 0, 5000)])
        return first

    def test_an_input_tensor_in_a_later_split_part_is_host_resident(self, tmp_path):
        first = self._split(tmp_path)
        assert _backend(first)._host_resident_bytes() == 5000

    def test_adapter_bytes_are_vram_weights_and_not_host_resident(self, tmp_path):
        model = _dense_model(tmp_path)
        adapter = tmp_path / "adapter.gguf"
        adapter.write_bytes(b"\0" * 7000)
        base = _backend(model)
        tuned = GgufBackend(str(model), n_ctx=64, adapters=[(str(adapter), 1.0)])
        assert tuned._vram_model_bytes(0) - base._vram_model_bytes(0) == 7000
        assert (tuned._effective_model_bytes_for_vram()
                - base._effective_model_bytes_for_vram()) == 7000
        assert tuned._host_resident_bytes() == base._host_resident_bytes()

    def test_a_missing_adapter_file_adds_nothing(self, tmp_path):
        model = _dense_model(tmp_path)
        base = _backend(model)
        tuned = GgufBackend(str(model), n_ctx=64,
                            adapters=[(str(tmp_path / "gone.gguf"), 1.0)])
        assert tuned._vram_model_bytes(0) == base._vram_model_bytes(0)

    def test_two_adapters_add_both(self, tmp_path):
        model = _dense_model(tmp_path)
        a, b = tmp_path / "a.gguf", tmp_path / "b.gguf"
        a.write_bytes(b"\0" * 100)
        b.write_bytes(b"\0" * 250)
        base = _backend(model)
        tuned = GgufBackend(str(model), n_ctx=64, adapters=[(str(a), 1.0), (str(b), 0.5)])
        assert tuned._vram_model_bytes(0) - base._vram_model_bytes(0) == 350


class TestHostResidentBytes:
    def test_a_dense_full_offload_keeps_only_the_input_layer_in_ram(self, tmp_path):
        host = _backend(_dense_model(tmp_path))._host_resident_bytes()
        assert 5_000 <= host < 5_000 + 32   # token_embd, padded to the alignment

    def test_pinned_experts_add_exactly_their_bytes(self, tmp_path):
        path = _moe_model(tmp_path)
        none_pinned = _backend(path)._host_resident_bytes()
        two_pinned = _backend(path, n_cpu_moe=2)._host_resident_bytes()
        assert two_pinned - none_pinned == PINNED_TWO

    def test_an_auto_chosen_n_cpu_moe_counts_like_a_configured_one(self, tmp_path):
        b = _backend(_moe_model(tmp_path))
        b.effective_n_cpu_moe = 2
        assert b._host_resident_bytes() == _backend(
            _moe_model(tmp_path), n_cpu_moe=2)._host_resident_bytes()

    def test_pinned_experts_with_an_unreadable_header_are_unknown(self, tmp_path):
        bad = tmp_path / "bad.gguf"
        bad.write_bytes(b"\0" * 4096)
        assert _backend(bad, n_cpu_moe=2)._host_resident_bytes() is None

    def test_a_missing_file_is_unknown(self, tmp_path):
        assert _backend(tmp_path / "gone.gguf")._host_resident_bytes() is None


class TestCpuHeldWeightBytes:
    """llama.cpp puts blocks from n_layer + 1 - n_gpu_layers up, and the
    output layer, on the GPU; the rest stays in system RAM."""

    def test_no_gpu_layers_hold_the_whole_file(self, tmp_path):
        b = _backend(_dense_model(tmp_path))
        assert b._cpu_held_weight_bytes(0) == b._model_bytes()

    def test_each_gpu_layer_takes_the_next_block_off_the_cpu(self, tmp_path):
        b = _backend(_moe_model(tmp_path))
        blocks = b._block_bytes()
        assert len({total for total, _ in blocks.values()}) == len(blocks)
        assert b._cpu_held_weight_bytes(1) - b._cpu_held_weight_bytes(2) == blocks[3][0]
        assert b._cpu_held_weight_bytes(2) - b._cpu_held_weight_bytes(3) == blocks[2][0]
        assert b._cpu_held_weight_bytes(4) - b._cpu_held_weight_bytes(5) == blocks[0][0]

    def test_every_block_on_the_gpu_leaves_the_input_layer(self, tmp_path):
        b = _backend(_dense_model(tmp_path))
        assert b._cpu_held_weight_bytes(5) == b._host_resident_bytes()
        assert b._cpu_held_weight_bytes(98) == b._host_resident_bytes()

    def test_pinned_experts_in_gpu_blocks_stay_in_ram(self, tmp_path):
        path = _moe_model(tmp_path)
        two = _backend(path, n_cpu_moe=2)._cpu_held_weight_bytes(3)
        three = _backend(path, n_cpu_moe=3)._cpu_held_weight_bytes(3)
        assert three - two == _backend(path)._block_bytes()[2][1]

    def test_pinned_experts_in_cpu_blocks_are_not_counted_twice(self, tmp_path):
        path = _moe_model(tmp_path)
        assert (_backend(path, n_cpu_moe=2)._cpu_held_weight_bytes(2)
                == _backend(path)._cpu_held_weight_bytes(2))

    @pytest.mark.parametrize("adapter_size", [700, 7_000_000])
    def test_an_attached_adapter_leaves_the_input_layer_count_unchanged(
            self, tmp_path, adapter_size):
        model = _dense_model(tmp_path)
        adapter = tmp_path / "adapter.gguf"
        adapter.write_bytes(b"\0" * adapter_size)
        base = _backend(model)
        tuned = GgufBackend(str(model), n_ctx=64, adapters=[(str(adapter), 1.0)])
        for gpu_layers in (2, 5, 98):
            assert (tuned._cpu_held_weight_bytes(gpu_layers)
                    == base._cpu_held_weight_bytes(gpu_layers))
        assert tuned._cpu_held_weight_bytes(98) == base._host_resident_bytes()

    def test_an_unreadable_header_is_unknown(self, tmp_path):
        bad = tmp_path / "bad.gguf"
        bad.write_bytes(b"\0" * 4096)
        assert _backend(bad)._cpu_held_weight_bytes(24) is None
        assert _backend(bad)._cpu_held_weight_bytes(0) == 4096

    def test_a_missing_file_is_unknown(self, tmp_path):
        assert _backend(tmp_path / "gone.gguf")._cpu_held_weight_bytes(0) is None


class TestCpuDraftWeightBytes:
    def _draft_backend(self, tmp_path, on_gpu):
        draft = tmp_path / "draft.gguf"
        draft.write_bytes(b"\0" * 7_000)
        b = _backend(_dense_model(tmp_path))
        b.spec_source = "draft"
        b.spec_draft_model = str(draft)
        b.draft_model_on_gpu = on_gpu
        return b

    def test_a_cpu_draft_model_counts_its_file(self, tmp_path):
        assert self._draft_backend(tmp_path, False)._cpu_draft_weight_bytes() == 7_000

    def test_a_gpu_draft_model_counts_nothing(self, tmp_path):
        assert self._draft_backend(tmp_path, True)._cpu_draft_weight_bytes() == 0

    def test_a_missing_draft_file_counts_nothing(self, tmp_path):
        b = self._draft_backend(tmp_path, False)
        b.spec_draft_model = str(tmp_path / "gone.gguf")
        assert b._cpu_draft_weight_bytes() == 0

    def test_a_cpu_draft_joins_the_ram_check(self, tmp_path):
        b = self._draft_backend(tmp_path, False)
        base = b._host_resident_bytes()
        with _ram(64 * GIB, 7_000 + HOST_RAM_HEADROOM_BYTES - 1):
            d = b._resolve_use_mmap(99, GPU)
        assert (d.reason, d.host_bytes, d.cpu_read_bytes) == (
            "cpu_exceeds_ram", base + 7_000, 7_000)

    def test_a_cpu_draft_that_fits_is_a_plain_full_offload(self, tmp_path):
        b = self._draft_backend(tmp_path, False)
        with _ram(64 * GIB, 32 * GIB):
            d = b._resolve_use_mmap(99, GPU)
        assert d.reason == "fits_ram"

    def test_with_no_gpu_the_draft_counts_wherever_it_was_placed(self, tmp_path):
        b = self._draft_backend(tmp_path, True)
        with _ram(64 * GIB, 64 * GIB):
            d = b._resolve_use_mmap(99, [])
        assert (d.reason, d.host_bytes) == ("no_gpu", b._model_bytes() + 7_000)


class TestResolveUseMmap:
    def test_moe_experts_that_fit_ram_load_unmapped(self, tmp_path):
        b = _backend(_moe_model(tmp_path), n_cpu_moe=2)
        host = b._host_resident_bytes()
        with _ram(64 * GIB, host + HOST_RAM_HEADROOM_BYTES) as probe:
            d = b._resolve_use_mmap(99, GPU)
        assert d == MmapDecision(False, "fits_ram", host, 64 * GIB,
                                 host + HOST_RAM_HEADROOM_BYTES, PINNED_TWO)
        assert b.last_mmap_decision == d
        assert probe.call_count == 1

    def test_moe_experts_larger_than_ram_keep_mmap(self, tmp_path):
        b = _backend(_moe_model(tmp_path), n_cpu_moe=2)
        host = b._host_resident_bytes()
        with _ram(64 * GIB, PINNED_TWO + HOST_RAM_HEADROOM_BYTES - 1):
            d = b._resolve_use_mmap(99, GPU)
        assert (d.use_mmap, d.reason, d.host_bytes) == (None, "cpu_exceeds_ram", host)

    def test_an_unreadable_ram_reading_keeps_mmap(self, tmp_path):
        b = _backend(_moe_model(tmp_path), n_cpu_moe=2)
        with _ram(None, None):
            d = b._resolve_use_mmap(99, GPU)
        assert (d.use_mmap, d.reason) == (None, "ram_unknown")

    def test_a_dense_full_offload_with_room_stays_unmapped(self, tmp_path):
        b = _backend(_dense_model(tmp_path))
        with _ram(16 * GIB, 8 * GIB):
            d = b._resolve_use_mmap(99, GPU)
        assert (d.use_mmap, d.reason) == (False, "fits_ram")

    def test_a_dense_full_offload_on_a_full_box_keeps_mmap(self, tmp_path):
        b = _backend(_dense_model(tmp_path))
        with _ram(16 * GIB, 1 * GIB):
            d = b._resolve_use_mmap(99, GPU)
        assert (d.use_mmap, d.reason) == (None, "exceeds_ram")

    def test_on_wins_and_reads_no_ram(self, tmp_path):
        b = _backend(_moe_model(tmp_path), n_cpu_moe=2)
        b.use_mmap = "on"
        with _ram(64 * GIB, 1024 * GIB) as probe:
            d = b._resolve_use_mmap(99, GPU)
        assert d.use_mmap is True
        assert probe.call_count == 0

    def test_off_wins_and_keeps_the_ram_reading(self, tmp_path):
        b = _backend(_moe_model(tmp_path), n_cpu_moe=2)
        b.use_mmap = "off"
        with _ram(64 * GIB, 1) as probe:
            d = b._resolve_use_mmap(99, GPU)
        assert d == MmapDecision(False, "user_off", b._host_resident_bytes(), 64 * GIB, 1,
                                 PINNED_TWO)
        assert probe.call_count == 1

    @pytest.mark.parametrize("layers", [0, 3, 98])
    def test_a_partial_offload_keeps_the_default(self, tmp_path, layers):
        b = _backend(_moe_model(tmp_path))
        with _ram(64 * GIB, 64 * GIB) as probe:
            d = b._resolve_use_mmap(layers, GPU)
        held = b._cpu_held_weight_bytes(layers)
        # With no GPU layer the tied output reads token_embd in full.
        read = held if layers == 0 else held - 5_000
        assert d == MmapDecision(None, "partial_offload", held, 64 * GIB, 64 * GIB, read)
        assert probe.call_count == 1

    @pytest.mark.parametrize("layers", [0, 3, 98])
    def test_a_partial_offload_whose_cpu_weights_exceed_ram_says_so(self, tmp_path, layers):
        b = _backend(_moe_model(tmp_path))
        held = b._cpu_held_weight_bytes(layers)
        read = held if layers == 0 else held - 5_000
        with _ram(64 * GIB, read + HOST_RAM_HEADROOM_BYTES - 1):
            d = b._resolve_use_mmap(layers, GPU)
        assert (d.use_mmap, d.reason, d.host_bytes, d.cpu_read_bytes) == (
            None, "cpu_exceeds_ram", held, read)

    def test_a_failing_host_byte_count_never_raises(self, tmp_path):
        b = _backend(_moe_model(tmp_path))
        with patch.object(GgufBackend, "_host_resident_bytes",
                          side_effect=ValueError("corrupt")), _ram(64 * GIB, 64 * GIB) as probe:
            d = b._resolve_use_mmap(99, GPU)
        assert (d.use_mmap, d.reason) == (None, "host_unknown")
        assert probe.call_count == 0


class TestNoGpu:
    """99 GPU layers with no GPU to hold them puts the whole model in system
    RAM, so the load keeps the runtime default however little the input layer
    and experts weigh."""

    def test_no_gpu_reading_keeps_the_default(self, tmp_path):
        b = _backend(_dense_model(tmp_path))
        with _ram(64 * GIB, 64 * GIB) as probe:
            d = b._resolve_use_mmap(99, [])
        assert d == MmapDecision(None, "no_gpu", b._model_bytes(), 64 * GIB, 64 * GIB,
                                 b._model_bytes())
        assert probe.call_count == 1

    def test_no_gpu_with_a_model_larger_than_ram_says_so(self, tmp_path):
        b = _backend(_dense_model(tmp_path))
        with _ram(64 * GIB, b._model_bytes() + HOST_RAM_HEADROOM_BYTES - 1):
            d = b._resolve_use_mmap(99, [])
        assert (d.use_mmap, d.reason) == (None, "cpu_exceeds_ram")

    def test_a_cpu_only_runtime_keeps_the_default_despite_a_gpu_reading(self, tmp_path):
        b = _backend(_dense_model(tmp_path))
        with patch("localm.discover.native_backend_has_gpu", return_value=False), \
             _ram(64 * GIB, 64 * GIB):
            d = b._resolve_use_mmap(99, GPU)
        assert (d.use_mmap, d.reason) == (None, "no_gpu")

    def test_an_unreadable_runtime_dir_falls_back_to_the_gpu_reading(self, tmp_path):
        b = _backend(_dense_model(tmp_path))
        with patch("localm.discover.native_backend_has_gpu", return_value=None), \
             _ram(64 * GIB, 64 * GIB):
            d = b._resolve_use_mmap(99, GPU)
        assert (d.use_mmap, d.reason) == (False, "fits_ram")

    @pytest.mark.parametrize("registry, want", [
        (None, "no_gpu"), ([], "no_gpu"), ([{"index": 0, "name": "Vulkan0"}], "fits_ram")])
    def test_a_vulkan_or_sycl_build_asks_the_native_registry(self, tmp_path, registry, want):
        b = _backend(_dense_model(tmp_path))
        with patch("localm.discover._native_gpu_index_space_is_opaque", return_value=True), \
             patch("localm.discover.native_gpu_devices", return_value=registry), \
             _ram(64 * GIB, 64 * GIB):
            d = b._resolve_use_mmap(99, [])
        assert d.reason == want

    def test_a_failing_gpu_check_never_raises(self, tmp_path):
        b = _backend(_dense_model(tmp_path))
        with patch("localm.discover.native_backend_has_gpu",
                   side_effect=OSError("unreadable")), _ram(64 * GIB, 64 * GIB):
            d = b._resolve_use_mmap(99, GPU)
        assert (d.use_mmap, d.reason) == (None, "no_gpu")

    @pytest.mark.parametrize("layers", [1, 3, 98])
    def test_partial_layers_with_no_gpu_count_the_whole_file(self, tmp_path, layers):
        b = _backend(_moe_model(tmp_path))
        with _ram(64 * GIB, 64 * GIB):
            d = b._resolve_use_mmap(layers, [])
        assert (d.use_mmap, d.reason, d.host_bytes) == (None, "no_gpu", b._model_bytes())

    def test_partial_layers_with_no_gpu_and_a_model_larger_than_ram_say_so(self, tmp_path):
        b = _backend(_moe_model(tmp_path))
        with _ram(64 * GIB, b._model_bytes() + HOST_RAM_HEADROOM_BYTES - 1):
            d = b._resolve_use_mmap(3, [])
        assert d.reason == "cpu_exceeds_ram"

    def test_an_explicit_off_still_wins_without_a_gpu(self, tmp_path):
        b = _backend(_dense_model(tmp_path))
        b.use_mmap = "off"
        with _ram(64 * GIB, 64 * GIB):
            d = b._resolve_use_mmap(99, [])
        assert (d.use_mmap, d.reason, d.host_bytes) == (False, "user_off", b._model_bytes())


# --------------------------------------------------------------------------- #
#  GgufBackend._load_native: the decision reaches the worker, the report back #
# --------------------------------------------------------------------------- #

def _load(backend, meta_mmap, gpus=GPU):
    seen = {}

    def _spawn(params, **_kw):
        seen.update(params)
        return {"n_layers": 4, "kv_bytes_per_token": 0, "supports_images": False,
                "weight_placement": [], "moe_skip_reason": None, "mmap": meta_mmap}

    with patch("localm.discover.list_gpus", return_value=(list(gpus), "ok")), \
         patch("localm.inference.backends.llamacpp._runner.ModelRunner."
               "spawn_and_load", side_effect=_spawn):
        backend._load_native()
    return seen


class TestLoadNativeWiring:
    def test_experts_larger_than_ram_reach_the_worker_as_the_default(self, tmp_path):
        b = _backend(_moe_model(tmp_path), n_cpu_moe=2)
        with _ram(64 * GIB, 1 * GIB):
            params = _load(b, True)
        assert "use_mmap" in params and params["use_mmap"] is None
        assert b.effective_use_mmap is True
        assert b.mmap_forced_by_ram is True

    def test_experts_that_fit_reach_the_worker_as_forced_off(self, tmp_path):
        b = _backend(_moe_model(tmp_path), n_cpu_moe=2)
        with _ram(64 * GIB, 32 * GIB):
            params = _load(b, None)
        assert params["use_mmap"] is False
        assert b.effective_use_mmap is False
        assert b.mmap_forced_by_ram is False

    @pytest.mark.parametrize("ram", [1 * GIB, 32 * GIB], ids=["ram-short", "ram-free"])
    def test_a_windows_load_passes_no_no_host_and_carries_the_learned_margin(
            self, tmp_path, ram):
        import sys
        b = _backend(_moe_model(tmp_path), n_cpu_moe=2)
        b.vram_margin = 2000 * 1024 ** 2
        with _ram(64 * GIB, ram), patch.object(sys, "platform", "win32"):
            params = _load(b, None)
        assert "no_host" not in params
        assert params["vram_margin"] == 2000 * 1024 ** 2

    def test_the_worker_report_wins_over_the_requested_mode(self, tmp_path):
        b = _backend(_moe_model(tmp_path), n_cpu_moe=2)
        b.use_mmap = "on"
        with _ram(64 * GIB, 32 * GIB):
            params = _load(b, False)
        assert params["use_mmap"] is True
        assert b.effective_use_mmap is False
        assert b.mmap_forced_by_ram is False

    def test_an_unreported_default_stays_unknown(self, tmp_path):
        b = _backend(_moe_model(tmp_path), n_cpu_moe=2)
        with _ram(64 * GIB, 1 * GIB):
            _load(b, None)
        assert b.effective_use_mmap is None
        assert b.mmap_forced_by_ram is False

    @pytest.mark.parametrize("setting, want", [("off", False), ("on", True)])
    def test_the_configured_setting_reaches_the_worker_through_the_constructor(
            self, tmp_path, setting, want):
        b = _backend(_moe_model(tmp_path), n_cpu_moe=2, use_mmap=setting)
        free = 1 * GIB if setting == "off" else 64 * GIB
        with _ram(64 * GIB, free):
            params = _load(b, want)
        assert params["use_mmap"] is want
        assert b.last_mmap_decision.reason == f"user_{setting}"
        assert b.effective_use_mmap is want
        assert b.mmap_forced_by_ram is False

    def test_the_loads_own_gpu_reading_decides_whether_layers_reach_a_gpu(self, tmp_path):
        b = _backend(_moe_model(tmp_path), n_cpu_moe=2)
        with _ram(64 * GIB, 32 * GIB):
            params = _load(b, True, gpus=[])
        assert "use_mmap" in params and params["use_mmap"] is None
        assert b.last_mmap_decision.reason == "no_gpu"
        assert b.effective_use_mmap is True
        assert b.mmap_forced_by_ram is False

    def test_a_mapped_load_with_an_unknown_ram_reading_is_not_flagged(self, tmp_path):
        b = _backend(_moe_model(tmp_path))
        with _ram(None, None):
            _load(b, True)
        assert b.effective_use_mmap is True
        assert b.mmap_forced_by_ram is False

    def test_a_partial_load_whose_cpu_weights_exceed_ram_is_flagged(self, tmp_path):
        b = _backend(_moe_model(tmp_path), n_gpu_layers=2)
        with _ram(64 * GIB, 1 * GIB):
            params = _load(b, True)
        assert params["n_gpu_layers"] == 2 and params["use_mmap"] is None
        assert b.last_mmap_decision.reason == "cpu_exceeds_ram"
        assert b.mmap_forced_by_ram is True
        assert b.mmap_cpu_from_disk is True

    def test_a_partial_load_that_fits_is_not_flagged(self, tmp_path):
        b = _backend(_moe_model(tmp_path), n_gpu_layers=2)
        with _ram(64 * GIB, 32 * GIB):
            _load(b, True)
        assert b.mmap_forced_by_ram is False
        assert b.mmap_cpu_from_disk is False

    def test_a_dense_full_offload_exceeding_ram_is_not_a_cpu_layer_load(self, tmp_path):
        b = _backend(_dense_model(tmp_path))
        with _ram(64 * GIB, 1 * GIB):
            _load(b, True)
        assert b.mmap_forced_by_ram is True
        assert b.mmap_cpu_from_disk is False

    def test_a_full_offload_with_pinned_experts_exceeding_ram_reads_them_every_token(
            self, tmp_path):
        b = _backend(_moe_model(tmp_path), n_cpu_moe=2)
        with _ram(64 * GIB, 1 * GIB):
            _load(b, True)
        assert b.mmap_forced_by_ram is True
        assert b.mmap_cpu_from_disk is True

    def test_an_unmapped_load_larger_than_ram_warns_before_it_starts(self, tmp_path):
        b = _backend(_moe_model(tmp_path), use_mmap="off")
        order = []
        with _ram(64 * GIB, 1 * GIB), \
             patch("localm.inference.backends.gguf.console.print",
                   lambda *a, **k: order.append(str(a[0]) if a else "")), \
             patch("localm.debuglog.logger.warning") as warned:
            _load_ordered(b, order)
        first = next(i for i, line in enumerate(order) if "use_mmap is off" in line)
        assert first < order.index("spawn")
        assert "may fail or swap" in order[first]
        assert warned.call_count == 1
        assert b.mmap_ram_short_note and "may fail or swap" in b.mmap_ram_short_note

    def test_an_unmapped_load_that_fits_does_not_warn(self, tmp_path):
        b = _backend(_moe_model(tmp_path), use_mmap="off")
        order = []
        with _ram(64 * GIB, 32 * GIB), \
             patch("localm.inference.backends.gguf.console.print",
                   lambda *a, **k: order.append(str(a[0]) if a else "")):
            _load_ordered(b, order)
        assert not any("use_mmap is off" in line for line in order)
        assert b.mmap_ram_short_note == ""


def _load_ordered(backend, order):
    def _spawn(params, **_kw):
        order.append("spawn")
        return {"n_layers": 4, "kv_bytes_per_token": 0, "supports_images": False,
                "weight_placement": [], "moe_skip_reason": None, "mmap": False}

    with patch("localm.discover.list_gpus", return_value=(list(GPU), "ok")), \
         patch("localm.inference.backends.llamacpp._runner.ModelRunner."
               "spawn_and_load", side_effect=_spawn):
        backend._load_native()


# --------------------------------------------------------------------------- #
#  LlamaCpp.__init__: the load mode written into the real struct              #
# --------------------------------------------------------------------------- #

def _native_default(cls):
    """A llama_model_params of *cls* with the native default load mode: V1
    use_mmap true, V2 (b10270) MMAP, V3 (b11118) AUTO."""
    mp = cls()
    mp.use_extra_bufts = True
    if cls is LlamaModelParamsV1:
        mp.use_mmap = True
    elif cls is LlamaModelParamsV2:
        mp.load_mode = LLAMA_LOAD_MODE_MMAP
    else:
        mp.load_mode = LLAMA_LOAD_MODE_AUTO
    return mp


def _load_params(monkeypatch, cls, **kw):
    """The params LlamaCpp.__init__ hands llama_model_load_from_file for *kw*
    (the native load is faked to return NULL, ending __init__)."""
    seen = []
    monkeypatch.setattr(llama_mod.api, "llama_backend_init", lambda: None)
    monkeypatch.setattr(llama_mod.api, "llama_model_default_params",
                        lambda: _native_default(cls))
    monkeypatch.setattr(llama_mod.api, "llama_model_load_from_file",
                        lambda path, params: seen.append(params))
    with patch("localm.discover.apply_main_gpu", lambda mp, **_k: None), \
         patch("localm.discover.apply_gpu_split", lambda mp, ratios_override=None: None):
        with pytest.raises(RuntimeError, match="Failed to load model"):
            llama_mod.LlamaCpp("m.gguf", n_ctx=64, verbose=False, **kw)
    (mp,) = seen
    return mp


def _mode(mp):
    return mp.use_mmap if isinstance(mp, LlamaModelParamsV1) else mp.load_mode


LAYOUTS = [LlamaModelParamsV1, LlamaModelParamsV2, LlamaModelParamsV3]


class TestLoadParamLayer:
    @pytest.mark.parametrize("cls", LAYOUTS)
    def test_false_writes_no_mmap(self, monkeypatch, cls):
        mp = _load_params(monkeypatch, cls, n_gpu_layers=99, use_mmap=False)
        assert _mode(mp) == (False if cls is LlamaModelParamsV1 else LLAMA_LOAD_MODE_NONE)

    @pytest.mark.parametrize("cls", LAYOUTS)
    def test_true_writes_mmap(self, monkeypatch, cls):
        mp = _load_params(monkeypatch, cls, n_gpu_layers=24, use_mmap=True)
        assert _mode(mp) == (True if cls is LlamaModelParamsV1 else LLAMA_LOAD_MODE_MMAP)

    @pytest.mark.parametrize("cls", LAYOUTS)
    def test_none_at_full_offload_keeps_the_native_default(self, monkeypatch, cls):
        mp = _load_params(monkeypatch, cls, n_gpu_layers=99, use_mmap=None)
        assert _mode(mp) == _mode(_native_default(cls))


# --------------------------------------------------------------------------- #
#  _CapturedStderr.mapped: what the native load log says                      #
# --------------------------------------------------------------------------- #

def _mapped(tmp_path, text):
    p = tmp_path / "captured.log"
    p.write_text(text, encoding="utf-8")
    return llama_mod._CapturedStderr(str(p)).mapped()


class TestMappedFromTheLoadLog:
    @pytest.mark.parametrize("mode, want", [
        ("mmap", True), ("mmap+mlock", True),
        ("none", False), ("mlock", False), ("dio", False),
    ])
    def test_the_reported_load_mode(self, tmp_path, mode, want):
        line = (f"load_tensors: loading model tensors, this can take a while... "
                f"(load_mode = {mode})\n")
        assert _mapped(tmp_path, line) is want

    @pytest.mark.parametrize("value, want", [("true", True), ("false", False)])
    def test_the_older_mmap_flag_report(self, tmp_path, value, want):
        line = f"load_tensors: loading model tensors, this can take a while... (mmap = {value})\n"
        assert _mapped(tmp_path, line) is want

    def test_auto_falls_back_to_a_mapped_cpu_buffer(self, tmp_path):
        text = ("load_tensors: loading model tensors, this can take a while... "
                "(load_mode = auto)\n"
                "load_tensors:   CPU_Mapped model buffer size =   200.00 MiB\n")
        assert _mapped(tmp_path, text) is True

    def test_an_unsupported_platform_is_unmapped_whatever_was_asked(self, tmp_path):
        text = ("llama_model_loader: mmap is not supported on this platform\n"
                "load_tensors: loading model tensors, this can take a while... "
                "(load_mode = mmap)\n")
        assert _mapped(tmp_path, text) is False

    def test_nothing_reported_is_unknown(self, tmp_path):
        text = "load_tensors:        ROCm0 model buffer size =   3.35 MiB\n"
        assert _mapped(tmp_path, text) is None

    def test_a_missing_capture_is_unknown(self, tmp_path):
        assert llama_mod._CapturedStderr(str(tmp_path / "gone.log")).mapped() is None

    def test_adversarial_input_stays_linear_time(self, tmp_path):
        import time
        text = "(load_mode = " + "mmap" * 200_000 + "(mmap = " * 50_000
        start = time.perf_counter()
        assert _mapped(tmp_path, text) is None
        assert time.perf_counter() - start < 2.0


# --------------------------------------------------------------------------- #
#  Row-lookup tables: kept in RAM, but a token reads one row of them          #
# --------------------------------------------------------------------------- #

PER_LAYER_EMBD = 3_000_000
TOKEN_EMBD = 5_000


def _per_layer_model(tmp_path, *, tied=False, name="ple.gguf"):
    """Four MoE blocks plus a per-layer embedding table far larger than every
    block together, the shape of the reported 110 GB model."""
    from tests.test_gguf_moe_vram_sizing import _gguf_with_tensors
    from tests.test_moe_auto_placement import _kv
    tensors = [("token_embd.weight", [4], 0, TOKEN_EMBD),
               ("per_layer_token_embd.weight", [4], 0, PER_LAYER_EMBD)]
    for il, size in enumerate(EXPERT_BYTES):
        tensors += [(f"blk.{il}.attn_q.weight", [4], 0, 2_000),
                    (f"blk.{il}.ffn_gate_exps.weight", [4], 0, size)]
    if not tied:
        tensors += [("output.weight", [4], 0, 7_000)]
    return _gguf_with_tensors(tmp_path / name, _kv("testmoe"), tensors)


class TestRowLookupBytes:
    def test_both_embedding_tables_are_lookups_with_a_separate_output(self, tmp_path):
        b = _backend(_per_layer_model(tmp_path))
        assert b._cpu_row_lookup_bytes(3) == PER_LAYER_EMBD + TOKEN_EMBD
        assert b._cpu_row_lookup_bytes(0) == PER_LAYER_EMBD + TOKEN_EMBD

    def test_a_tied_output_on_the_cpu_reads_the_token_table_in_full(self, tmp_path):
        b = _backend(_per_layer_model(tmp_path, tied=True))
        assert b._cpu_row_lookup_bytes(0) == PER_LAYER_EMBD
        assert b._cpu_row_lookup_bytes(1) == PER_LAYER_EMBD + TOKEN_EMBD

    def test_a_split_model_counts_a_table_in_a_later_part(self, tmp_path):
        from tests.test_gguf_moe_vram_sizing import _T_STRING, _gguf_with_tensors
        kv = [("general.architecture", _T_STRING, "llama")]
        first = _gguf_with_tensors(tmp_path / "m-00001-of-00002.gguf", kv,
                                   [("blk.0.attn_q.weight", [4], 0, 4096),
                                    ("output.weight", [4], 0, 512)])
        _gguf_with_tensors(tmp_path / "m-00002-of-00002.gguf", kv,
                           [("per_layer_token_embd.weight", [4], 0, 9000)])
        assert _backend(first)._cpu_row_lookup_bytes(0) == 9000

    def test_a_missing_split_part_is_unknown(self, tmp_path):
        from tests.test_gguf_moe_vram_sizing import _T_STRING, _gguf_with_tensors
        kv = [("general.architecture", _T_STRING, "llama")]
        first = _gguf_with_tensors(tmp_path / "m-00001-of-00002.gguf", kv,
                                   [("token_embd.weight", [4], 0, 4096)])
        assert _backend(first)._cpu_row_lookup_bytes(3) is None

    def test_an_unreadable_header_is_unknown(self, tmp_path):
        bad = tmp_path / "bad.gguf"
        bad.write_bytes(b"\0" * 4096)
        assert _backend(bad)._cpu_row_lookup_bytes(3) is None


class TestCpuReadBytesDecideTheDiskWarning:
    """The RAM check for a partial offload compares the weights the CPU reads
    while generating, not the row-lookup tables it keeps beside them."""

    def test_the_reported_shape_counts_the_cpu_blocks_and_the_lookups_apart(self, tmp_path):
        b = _backend(_per_layer_model(tmp_path))
        blocks = b._block_bytes()
        # 2 GPU layers: the output layer and block 3; blocks 0..2 stay on the CPU.
        cpu_blocks = sum(blocks[i][0] for i in range(3))
        with _ram(64 * GIB, 64 * GIB):
            d = b._resolve_use_mmap(2, GPU)
        assert d.host_bytes == PER_LAYER_EMBD + TOKEN_EMBD + cpu_blocks
        assert d.cpu_read_bytes == cpu_blocks
        assert d.host_bytes < b._model_bytes()

    def test_lookup_tables_larger_than_ram_alone_are_not_flagged(self, tmp_path):
        b = _backend(_per_layer_model(tmp_path))
        with _ram(64 * GIB, 64 * GIB):
            read = b._resolve_use_mmap(2, GPU).cpu_read_bytes
        with _ram(64 * GIB, read + HOST_RAM_HEADROOM_BYTES):
            d = b._resolve_use_mmap(2, GPU)
        assert d.host_bytes + HOST_RAM_HEADROOM_BYTES > d.ram_available
        assert (d.use_mmap, d.reason) == (None, "partial_offload")

    def test_cpu_blocks_larger_than_ram_are_flagged(self, tmp_path):
        b = _backend(_per_layer_model(tmp_path))
        with _ram(64 * GIB, 64 * GIB):
            read = b._resolve_use_mmap(2, GPU).cpu_read_bytes
        with _ram(64 * GIB, read + HOST_RAM_HEADROOM_BYTES - 1):
            d = b._resolve_use_mmap(2, GPU)
        assert (d.use_mmap, d.reason) == (None, "cpu_exceeds_ram")

    def test_a_failing_lookup_probe_counts_every_held_byte(self, tmp_path):
        b = _backend(_per_layer_model(tmp_path))
        with patch.object(GgufBackend, "_cpu_row_lookup_bytes", return_value=None), \
             _ram(64 * GIB, 64 * GIB):
            d = b._resolve_use_mmap(2, GPU)
        assert d.cpu_read_bytes == d.host_bytes

    def test_pinned_experts_that_fit_ram_are_not_read_from_disk(self, tmp_path):
        b = _backend(_per_layer_model(tmp_path), n_cpu_moe=2)
        pinned = EXPERT_BYTES[0] + EXPERT_BYTES[1]
        with _ram(64 * GIB, pinned + HOST_RAM_HEADROOM_BYTES):
            d = b._resolve_use_mmap(99, GPU)
        assert d.cpu_read_bytes == pinned
        assert d.host_bytes == pinned + PER_LAYER_EMBD + TOKEN_EMBD
        assert (d.use_mmap, d.reason) == (None, "exceeds_ram")

    def test_pinned_experts_larger_than_ram_are_read_from_disk(self, tmp_path):
        b = _backend(_per_layer_model(tmp_path), n_cpu_moe=2)
        pinned = EXPERT_BYTES[0] + EXPERT_BYTES[1]
        with _ram(64 * GIB, pinned + HOST_RAM_HEADROOM_BYTES - 1):
            d = b._resolve_use_mmap(99, GPU)
        assert (d.use_mmap, d.reason) == (None, "cpu_exceeds_ram")

    def test_decide_prefers_the_cpu_read_figure(self):
        fits = decide_use_mmap("auto", False, 100 * GIB, 32 * GIB, 16 * GIB, 4 * GIB)
        over = decide_use_mmap("auto", False, 1 * GIB, 32 * GIB, 16 * GIB, 20 * GIB)
        assert fits == MmapDecision(None, "partial_offload", 100 * GIB, 32 * GIB,
                                    16 * GIB, 4 * GIB)
        assert over.reason == "cpu_exceeds_ram"

    def test_a_full_offload_still_reads_every_host_byte_into_memory(self):
        d = decide_use_mmap("auto", True, 40 * GIB, 64 * GIB, 16 * GIB, 1 * GIB)
        assert (d.use_mmap, d.reason) == (None, "exceeds_ram")


# --------------------------------------------------------------------------- #
#  What the load says: debug line, pre-load warning, post-load note           #
# --------------------------------------------------------------------------- #

# The reported load: 113,620,020,480 bytes kept in RAM, 26,183,057,408 of
# 34,278,871,040 available, 54.52 GB of them read by the CPU layers.
REPORTED = MmapDecision(None, "cpu_exceeds_ram", 113_620_020_480, 34_278_871_040,
                        26_183_057_408, 58_544_328_960)


class TestDescribeMmapDecision:
    def test_the_reported_load_says_on_and_why_in_words(self):
        from localm.inference.backends.llamacpp._sizing import describe_mmap_decision
        line = describe_mmap_decision("auto", REPORTED)
        assert line.startswith("mmap: use_mmap=auto -> on (llama.cpp default): ")
        assert ("the 54.5 GB of weights the CPU reads (105.8 GB of weights kept in "
                "system RAM) do not fit 24.4 GB of 31.9 GB RAM available") in line
        assert "from the model file on disk" in line
        assert "None" not in line

    @pytest.mark.parametrize("decision, mode, phrase", [
        (MmapDecision(True, "user_on"), "on", "use_mmap is on"),
        (MmapDecision(False, "user_off", 4 * GIB, 8 * GIB, 6 * GIB), "off",
         "4.0 GB of weights kept in system RAM are read into memory"),
        (MmapDecision(False, "fits_ram", 4 * GIB, 8 * GIB, 6 * GIB), "off",
         "fit 6.0 GB of 8.0 GB RAM available, so they are read into memory"),
        (MmapDecision(None, "exceeds_ram", 9 * GIB, 8 * GIB, 6 * GIB),
         "on (llama.cpp default)", "stay mapped from the model file"),
        (MmapDecision(None, "partial_offload", 9 * GIB, 8 * GIB, 6 * GIB, 3 * GIB),
         "on (llama.cpp default)", "not every layer is on the GPU; the 3.0 GB of "
         "weights the CPU reads (9.0 GB of weights kept in system RAM) fit 6.0 GB"),
        (MmapDecision(None, "partial_offload", 9 * GIB, None, None, 3 * GIB),
         "on (llama.cpp default)", "the weights the CPU reads were not compared with RAM"),
        (MmapDecision(None, "no_gpu", None, None, None),
         "on (llama.cpp default)", "the weights the CPU reads were not compared with RAM"),
        (MmapDecision(None, "no_gpu", 4 * GIB, 8 * GIB, 6 * GIB),
         "on (llama.cpp default)", "no GPU takes the layers"),
        (MmapDecision(None, "host_unknown"), "on (llama.cpp default)",
         "could not be counted"),
        (MmapDecision(None, "ram_unknown", 4 * GIB), "on (llama.cpp default)",
         "available RAM could not be read"),
    ])
    def test_every_reason_names_the_mode_and_the_cause(self, decision, mode, phrase):
        from localm.inference.backends.llamacpp._sizing import describe_mmap_decision
        line = describe_mmap_decision("auto", decision)
        assert line.startswith(f"mmap: use_mmap=auto -> {mode}: ")
        assert phrase in line
        assert line.endswith(f"[{decision.reason}]")
        assert "-> None" not in line

    def test_the_resolver_logs_it(self, tmp_path):
        b = _backend(_per_layer_model(tmp_path))
        with _ram(64 * GIB, 1 * GIB), patch("localm.debuglog.logger.debug") as dbg:
            b._resolve_use_mmap(2, GPU)
        lines = [c.args[0] % c.args[1:] for c in dbg.call_args_list]
        assert any(line.startswith("mmap: use_mmap=auto -> on (llama.cpp default): ")
                   and "[cpu_exceeds_ram]" in line for line in lines)


class TestDiskSpeedWarning:
    def test_the_reported_load_warns_with_sizes_and_levers(self):
        with patch("localm.inference.backends.gguf.console.print") as printed, \
             patch("localm.debuglog.logger.warning") as warned:
            note = GgufBackend._warn_cpu_reads_from_disk(REPORTED)
        assert note.startswith("mmap on: the 54.5 GB of weights the CPU reads")
        assert "24.4 GB of available RAM with 2 GB to spare" in note
        assert "generation is slower than with the weights in memory" in note
        assert "limited by the disk" not in note
        for lever in ("Free more RAM", "a smaller quant", "more of the model on the GPU"):
            assert lever in note
        assert printed.call_count == 1 and warned.call_count == 1

    @pytest.mark.parametrize("decision", [
        MmapDecision(None, "partial_offload", 4 * GIB, 8 * GIB, 6 * GIB, 1 * GIB),
        MmapDecision(None, "exceeds_ram", 9 * GIB, 8 * GIB, 6 * GIB, 1 * GIB),
        MmapDecision(False, "user_off", 9 * GIB, 8 * GIB, 1 * GIB, 9 * GIB),
        MmapDecision(True, "user_on"),
        MmapDecision(None, "cpu_exceeds_ram", 9 * GIB, None, None, 9 * GIB),
    ])
    def test_nothing_is_said_when_the_weights_fit_or_the_mode_is_forced(self, decision):
        with patch("localm.inference.backends.gguf.console.print") as printed:
            assert GgufBackend._warn_cpu_reads_from_disk(decision) == ""
        printed.assert_not_called()

    def test_a_load_warns_before_it_starts_and_not_again_after(self, tmp_path):
        b = _backend(_per_layer_model(tmp_path), n_gpu_layers=2)
        order = []
        with _ram(64 * GIB, 1 * GIB), \
             patch("localm.inference.backends.gguf.console.print",
                   lambda *a, **k: order.append(str(a[0]) if a else "")):
            _load_mapped_ordered(b, order)
        hits = [i for i, line in enumerate(order) if "slower than with the weights in memory" in line]
        assert len(hits) == 1 and hits[0] < order.index("spawn")
        assert not any("every token slower" in line for line in order)
        assert b.mmap_cpu_from_disk is True
        assert b.mmap_disk_note and "slower than with the weights in memory" in b.mmap_disk_note

    def test_a_partial_load_that_fits_does_not_warn(self, tmp_path):
        b = _backend(_per_layer_model(tmp_path), n_gpu_layers=2)
        order = []
        with _ram(64 * GIB, 32 * GIB), \
             patch("localm.inference.backends.gguf.console.print",
                   lambda *a, **k: order.append(str(a[0]) if a else "")):
            _load_mapped_ordered(b, order)
        assert not any("slower than with the weights in memory" in line for line in order)
        assert b.mmap_disk_note == ""

    def test_the_api_note_is_the_warning(self, tmp_path):
        from localm.inference.engine import Engine
        b = _backend(_per_layer_model(tmp_path), n_gpu_layers=2)
        with _ram(64 * GIB, 1 * GIB), \
             patch("localm.inference.backends.gguf.console.print"):
            _load_mapped_ordered(b, [])
        e = Engine.__new__(Engine)
        e._backend = b
        state = e.mmap_state
        assert state["mmap_cpu_from_disk"] is True
        assert state["mmap_note"] == b.mmap_disk_note
        assert state["mmap_cpu_read_bytes"] == b.last_mmap_decision.cpu_read_bytes
        assert state["mmap_ram_available_bytes"] == 1 * GIB

    def test_a_runtime_that_did_not_map_the_model_withdraws_the_warning(self, tmp_path):
        b = _backend(_per_layer_model(tmp_path), n_gpu_layers=2)
        order = []

        def _spawn(params, **_kw):
            order.append("spawn")
            return {"n_layers": 4, "kv_bytes_per_token": 0, "supports_images": False,
                    "weight_placement": [], "moe_skip_reason": None, "mmap": False}

        with _ram(64 * GIB, 1 * GIB),              patch("localm.inference.backends.gguf.console.print",
                   lambda *a, **k: order.append(str(a[0]) if a else "")),              patch("localm.discover.list_gpus", return_value=(list(GPU), "ok")),              patch("localm.inference.backends.llamacpp._runner.ModelRunner."
                   "spawn_and_load", side_effect=_spawn):
            b._load_native()
        warned = next(i for i, line in enumerate(order) if "slower than with the weights in memory" in line)
        withdrawn = next(i for i, line in enumerate(order)
                         if "warning above does not apply" in line)
        assert warned < order.index("spawn") < withdrawn
        assert b.mmap_cpu_from_disk is False


class TestFullOffloadNeedsWording:
    """The partial-offload notice for weights larger than the card names what
    the figure counts and, with a configured n_cpu_moe, the lever."""

    def _cause(self, b):
        from localm.inference.backends.llamacpp._sizing import _AutoLayerBudget
        model, kv, overhead = b._full_offload_parts(1)
        budget = _AutoLayerBudget(1, 1_000, 1_000, model, kv, overhead, 1)
        return model, b._auto_gpu_layers_cause(budget)[0]

    def test_a_configured_n_cpu_moe_is_named_with_its_lever(self, tmp_path):
        b = _backend(_moe_model(tmp_path), n_cpu_moe=2)
        model, cause = self._cause(b)
        assert model == b._model_bytes() - TOKEN_EMBD - PINNED_TWO
        assert (f"every layer on the GPU needs {model / GIB:.1f} GB of VRAM for its "
                f"weights at any context size with n_cpu_moe 2; a higher n_cpu_moe, or 0 "
                f"to size it automatically, keeps more experts in system RAM") in cause

    def test_a_dense_model_never_mentions_n_cpu_moe(self, tmp_path):
        b = _backend(_dense_model(tmp_path), n_cpu_moe=2)
        model, cause = self._cause(b)
        assert model == b._model_bytes() - TOKEN_EMBD
        assert cause.endswith("GB of VRAM for its weights at any context size")
        assert "n_cpu_moe" not in cause

    def test_an_automatic_n_cpu_moe_says_the_figure_has_every_expert_on_the_gpu(
            self, tmp_path):
        b = _backend(_moe_model(tmp_path))
        model, cause = self._cause(b)
        assert model == b._model_bytes() - TOKEN_EMBD
        assert cause.endswith("at any context size with every expert on the GPU")
        assert "n_cpu_moe" not in cause and "regardless" not in cause


def _load_mapped_ordered(backend, order):
    def _spawn(params, **_kw):
        order.append("spawn")
        return {"n_layers": 4, "kv_bytes_per_token": 0, "supports_images": False,
                "weight_placement": [], "moe_skip_reason": None, "mmap": True}

    with patch("localm.discover.list_gpus", return_value=(list(GPU), "ok")), \
         patch("localm.inference.backends.llamacpp._runner.ModelRunner."
               "spawn_and_load", side_effect=_spawn):
        backend._load_native()


# --------------------------------------------------------------------------- #
#  Bytes a plain-memory load really allocates decide the mode                  #
# --------------------------------------------------------------------------- #

# The two snapshots of the Qwen4-35B-A3B-UD-Q6K load on a 32 GB box.
QWEN4_HOST = 39533694976
QWEN4_LAZY = 21760489553
QWEN4_READ = 17356029952
QWEN4_TOTAL = 34278871040
SLOW_AVAILABLE, SLOW_COMMIT = 17810202624, 41140740096
FAST_AVAILABLE, FAST_COMMIT = 21184802816, 46069141504
LAZY_GATE = "localm.inference.backends.llamacpp._sizing.runtime_maps_lazy_tensors"
LAZY_COUNT = "localm.model_manager.gguf.gguf_lazy_mapped_bytes"
REGISTRY = "localm.inference.backends.llamacpp._loader.gpu_devices_isolated"


class TestPlainBytesDecideTheMode:
    def _decide(self, available, commit, plain=QWEN4_HOST - QWEN4_LAZY, total=QWEN4_TOTAL):
        return decide_use_mmap("auto", True, QWEN4_HOST, total, available, QWEN4_READ, commit,
                               plain)

    def test_the_slow_snapshot_reads_into_memory_once_the_mapped_table_is_not_counted(self):
        d = self._decide(SLOW_AVAILABLE, SLOW_COMMIT)
        assert (d.use_mmap, d.reason) == (False, "fits_commit")
        assert (d.host_bytes, d.cpu_read_bytes, d.plain_bytes) == (
            QWEN4_HOST, QWEN4_READ, QWEN4_HOST - QWEN4_LAZY)

    def test_the_same_snapshot_with_the_table_counted_keeps_mmap(self):
        d = self._decide(SLOW_AVAILABLE, SLOW_COMMIT, plain=None)
        assert (d.use_mmap, d.reason) == (None, "exceeds_ram")

    def test_the_fast_snapshot_reads_into_memory_from_available_ram(self):
        d = self._decide(FAST_AVAILABLE, FAST_COMMIT)
        assert (d.use_mmap, d.reason) == (False, "fits_ram")

    def test_commit_alone_does_not_read_a_set_larger_than_physical_ram(self):
        d = decide_use_mmap("auto", True, 10 * GIB, 11 * GIB, 1 * GIB, 10 * GIB, 100 * GIB,
                            10 * GIB)
        assert (d.use_mmap, d.reason) == (None, "exceeds_ram")

    def test_commit_reads_a_set_that_fits_physical_ram(self):
        d = decide_use_mmap("auto", True, 10 * GIB, 16 * GIB, 1 * GIB, 10 * GIB, 100 * GIB,
                            10 * GIB)
        assert (d.use_mmap, d.reason) == (False, "fits_commit")

    def test_an_unknown_physical_total_does_not_refuse_the_commit_arm(self):
        d = decide_use_mmap("auto", True, 10 * GIB, None, 1 * GIB, 10 * GIB, 100 * GIB, 10 * GIB)
        assert (d.use_mmap, d.reason) == (False, "fits_commit")

    def test_user_off_keeps_plain_bytes_for_the_load_warning(self):
        d = decide_use_mmap("off", True, QWEN4_HOST, QWEN4_TOTAL, SLOW_AVAILABLE, QWEN4_READ,
                            SLOW_COMMIT, 5)
        assert (d.use_mmap, d.reason, d.plain_bytes) == (False, "user_off", 5)


class TestRuntimeLazyGate:
    @pytest.mark.parametrize("build,expected", [
        ("b13029", True), ("b1400", True), ("b1400-cpu-b13029", True),
        ("b13800", True), ("b13799", False), ("b13361", True), ("b13170", True), ("b1404", True), ("b1404-cpu-b13170", True),
        ("b1415", True), ("b1415-cpu-b13614", True), ("b1415-cpu-b13170", False),
        ("b1422", True), ("b1422-cpu-b13800", True),
        ("b13360", False), ("b1404-cpu-b13361", False), ("b13030", False), ("b20000", False), ("b10653", False), ("b1399", False),
        ("b1288", False), ("b1400-cpu-b13030", False), ("latest", False),
        ("garbage", False), ("", False)])
    def test_only_a_build_whose_source_was_read_switches_the_rule_on(self, build, expected):
        assert runtime_maps_lazy_tensors(build) is expected

    def test_a_runtime_with_no_recorded_build_keeps_the_old_rule(self):
        with patch("localm.inference.backends.llamacpp._sizing.loaded_runtime_build",
                   return_value=None):
            assert runtime_maps_lazy_tensors() is False

    @pytest.mark.parametrize("backend,build", [
        ("cpu", "b13361"), ("vulkan", "b13361"), ("cuda", "b13361"), ("hip", "b13361"),
        ("sycl", "b13361"), ("metal", "b13361"), ("cpu", "b13170"),
        ("amd-rocm", "b1404"), ("amd-rocm", "b1404-cpu-b13170"),
        ("amd-rocm", "b1415-cpu-b13614"), ("amd-rocm", "b1422-cpu-b13800"),
        ("vulkan", "b13029"), ("amd-rocm", "b1400-cpu-b13029")])
    def test_the_marker_every_pinned_backend_writes_is_read_back(self, tmp_path, backend, build):
        from localm.setup_llama import _record_provisioned_backend
        _record_provisioned_backend(tmp_path, backend, build,
                                    "gfx110X" if backend == "amd-rocm" else None)
        with patch("localm.inference.backends.llamacpp._loader.runtime_binary_dir",
                   return_value=tmp_path):
            assert loaded_runtime_build() == build
            assert runtime_maps_lazy_tensors() is True

    def test_the_rocm_build_this_install_provisions_is_a_checked_build(self):
        from localm.setup_llama import pins
        assert runtime_maps_lazy_tensors(pins._ROCM_BUILD) is True
        assert runtime_maps_lazy_tensors(pins._ROCM_TAG) is True
        assert runtime_maps_lazy_tensors(pins._PINNED_TAG) is True
        assert runtime_maps_lazy_tensors(pins._MACOS_X64_TAG) is True

    @pytest.mark.parametrize("marker", [None, "cpu\n", "vulkan b99999\n"])
    def test_an_unrecorded_or_unchecked_build_keeps_the_old_rule(self, tmp_path, marker):
        if marker is not None:
            (tmp_path / ".localm-backend").write_text(marker)
        with patch("localm.inference.backends.llamacpp._loader.runtime_binary_dir",
                   return_value=tmp_path):
            assert runtime_maps_lazy_tensors() is False

    def test_nothing_provisioned_keeps_the_old_rule(self):
        with patch("localm.inference.backends.llamacpp._loader.runtime_binary_dir",
                   return_value=None):
            assert loaded_runtime_build() is None
            assert runtime_maps_lazy_tensors() is False

    def test_the_gate_never_loads_the_runtime_library(self, tmp_path):
        (tmp_path / ".localm-backend").write_text("amd-rocm b1400\n")
        with patch("localm.inference.backends.llamacpp._loader.runtime_binary_dir",
                   return_value=tmp_path), \
             patch("localm.inference.backends.llamacpp._loader.load_lib") as load_lib:
            runtime_maps_lazy_tensors()
        load_lib.assert_not_called()


class TestAnUncheckedRuntimeBuildIsSaid:
    def _count(self, tmp_path, lazy=3000):
        b = _backend(_moe_model(tmp_path), n_cpu_moe=2)
        with patch(LAZY_GATE, return_value=False), patch(LAZY_COUNT, return_value=lazy), \
             patch("localm.inference.backends.llamacpp._sizing.loaded_runtime_build",
                   return_value="b99999"):
            return b._lazy_mapped_bytes()

    def test_a_model_with_an_on_demand_table_logs_the_build_once(self, tmp_path):
        from localm.inference.backends.llamacpp import _sizing
        _sizing._unchecked_builds_noted.discard("b99999")
        with patch("localm.debuglog.logger") as log:
            assert self._count(tmp_path) == 0
            assert self._count(tmp_path) == 0
        info = [c for c in log.info.call_args_list if "b99999" in str(c)]
        assert len(info) == 1
        assert "not one whose on-demand tensor rule was checked" in str(info[0])

    def test_a_model_without_the_table_logs_nothing(self, tmp_path):
        from localm.inference.backends.llamacpp import _sizing
        _sizing._unchecked_builds_noted.discard("b99999")
        with patch("localm.debuglog.logger") as log:
            assert self._count(tmp_path, lazy=0) == 0
        log.info.assert_not_called()

class TestLazyMappedBytesInTheSizingLayer:
    LAZY = 3000

    @staticmethod
    def _device(name="ROCm0", dev_type=1):
        return {"index": 0, "name": name, "description": name, "type": dev_type,
                "free": 20 * GIB, "total": 24 * GIB}

    def _decide(self, tmp_path, *, gate=True, inventory="discrete", extra=0):
        if inventory == "discrete":
            inventory = [self._device()]
        b = _backend(_moe_model(tmp_path), n_cpu_moe=2)
        host = b._host_resident_bytes()
        with _ram(64 * GIB, host - self.LAZY + HOST_RAM_HEADROOM_BYTES + extra), \
             patch(LAZY_GATE, return_value=gate), \
             patch(LAZY_COUNT, return_value=self.LAZY), \
             patch.object(type(b), "_commit_reading", return_value=None), \
             patch(REGISTRY, return_value=inventory):
            return host, b._resolve_use_mmap(99, GPU)

    def test_a_discrete_gpu_and_a_lazy_runtime_subtract_the_mapped_table(self, tmp_path):
        host, d = self._decide(tmp_path)
        assert (d.use_mmap, d.reason) == (False, "fits_ram")
        assert (d.host_bytes, d.plain_bytes) == (host, host - self.LAZY)

    @pytest.mark.parametrize("name", ["CUDA0", "CUDA1", "ROCm0", "HIP0", "Vulkan0", "SYCL0"])
    def test_every_backend_whose_discrete_devices_report_mmap_support_subtracts(
            self, tmp_path, name):
        _host, d = self._decide(tmp_path, inventory=[self._device(name)])
        assert d.plain_bytes is not None

    def test_the_cpu_read_bytes_do_not_shrink_with_the_subtraction(self, tmp_path):
        _host, with_lazy = self._decide(tmp_path)
        _host, without = self._decide(tmp_path, gate=False)
        assert with_lazy.cpu_read_bytes == without.cpu_read_bytes == PINNED_TWO

    def test_a_runtime_without_lazy_reads_subtracts_nothing(self, tmp_path):
        _host, d = self._decide(tmp_path, gate=False)
        assert (d.reason, d.plain_bytes) == ("exceeds_ram", None)

    def test_an_integrated_gpu_alone_subtracts_nothing(self, tmp_path):
        _host, d = self._decide(tmp_path, inventory=[self._device("Vulkan0", dev_type=2)])
        assert d.plain_bytes is None and d.use_mmap is None

    def test_an_integrated_gpu_beside_a_discrete_one_is_not_a_load_device(self, tmp_path):
        _host, d = self._decide(tmp_path, inventory=[
            self._device("Vulkan0", dev_type=2), dict(self._device("Vulkan1"), index=1)])
        assert d.plain_bytes is not None

    @pytest.mark.parametrize("name", ["Metal0", "OpenCL0", "Kompute0", ""])
    def test_a_backend_not_known_to_report_mmap_support_subtracts_nothing(self, tmp_path, name):
        _host, d = self._decide(tmp_path, inventory=[self._device(name)])
        assert d.plain_bytes is None

    @pytest.mark.parametrize("inventory", [None, []])
    def test_a_registry_that_cannot_answer_or_lists_no_device_subtracts_nothing(
            self, tmp_path, inventory):
        _host, d = self._decide(tmp_path, inventory=inventory)
        assert d.plain_bytes is None

    def test_a_failing_registry_read_subtracts_nothing(self, tmp_path):
        b = _backend(_moe_model(tmp_path), n_cpu_moe=2)
        with _ram(64 * GIB, 1 * GIB), patch(LAZY_GATE, return_value=True), \
             patch(LAZY_COUNT, return_value=self.LAZY), \
             patch(REGISTRY, side_effect=OSError("daemon gone")):
            d = b._resolve_use_mmap(99, GPU)
        assert d.plain_bytes is None

    def test_a_failing_count_subtracts_nothing(self, tmp_path):
        b = _backend(_moe_model(tmp_path), n_cpu_moe=2)
        with _ram(64 * GIB, 1 * GIB), patch(LAZY_GATE, return_value=True), \
             patch(REGISTRY, return_value=[self._device()]), \
             patch(LAZY_COUNT, side_effect=OSError("gone")):
            d = b._resolve_use_mmap(99, GPU)
        assert d.plain_bytes is None

    def test_predict_placement_agrees_with_the_load_and_does_not_ask(self, tmp_path):
        from localm.inference import switch_admission
        b = _backend(_moe_model(tmp_path), n_cpu_moe=2)
        host = b._host_resident_bytes()
        available = host - self.LAZY + HOST_RAM_HEADROOM_BYTES
        with patch(LAZY_GATE, return_value=True), patch(LAZY_COUNT, return_value=self.LAZY), \
             patch(REGISTRY, return_value=[self._device()]):
            placement = b.predict_placement(
                free_vram=20 * GIB, total_vram=24 * GIB, ram_available=available,
                ram_total=64 * GIB)
        assert placement["mmap"] == "fits_ram"
        assert (placement["host_bytes"], placement["cpu_read_bytes"]) == (host, PINNED_TWO)
        assert placement["reads_from_disk"] is False
        assert switch_admission.ram_shortfall(placement, HOST_RAM_HEADROOM_BYTES) is None

    def test_a_slow_snapshot_that_fits_commit_is_not_a_disk_read_and_is_not_asked_about(
            self, tmp_path):
        import sys

        from localm.inference import switch_admission
        b = _backend(_moe_model(tmp_path), n_cpu_moe=2)
        host = b._host_resident_bytes()
        plain = host - self.LAZY
        available = plain  # below plain + headroom, so only commit can admit it
        with patch(LAZY_GATE, return_value=True), patch(LAZY_COUNT, return_value=self.LAZY), \
             patch(REGISTRY, return_value=[self._device()]), \
             patch.object(sys, "platform", "win32"), \
             patch("localm.sysstats.commit_available", MagicMock(return_value=100 * GIB)):
            placement = b.predict_placement(
                free_vram=20 * GIB, total_vram=24 * GIB, ram_available=available,
                ram_total=64 * GIB)
        assert placement["mmap"] == "fits_commit"
        assert placement["reads_from_disk"] is False
        assert switch_admission.ram_shortfall(placement, HOST_RAM_HEADROOM_BYTES) is None

    @pytest.mark.parametrize("platform,reason", [
        ("win32", "fits_commit"), ("linux", "fits_commit"), ("darwin", "cpu_exceeds_ram")])
    def test_the_commit_room_admits_a_plain_read_on_windows_and_linux_only(
            self, tmp_path, platform, reason):
        import sys
        b = _backend(_moe_model(tmp_path), n_cpu_moe=2)
        host = b._host_resident_bytes()
        plain = host - self.LAZY
        with patch(LAZY_GATE, return_value=True), patch(LAZY_COUNT, return_value=self.LAZY), \
             patch(REGISTRY, return_value=[self._device()]), \
             patch.object(sys, "platform", platform), \
             patch("localm.sysstats.commit_available", MagicMock(return_value=100 * GIB)):
            placement = b.predict_placement(
                free_vram=20 * GIB, total_vram=24 * GIB, ram_available=plain,
                ram_total=64 * GIB)
        assert placement["mmap"] == reason

    def test_the_pin_check_still_receives_the_unreduced_host_bytes(self, tmp_path):
        host, d = self._decide(tmp_path)
        assert d.host_bytes == host


class TestMachinesOfEveryCommonSize:
    """The decision table on 8, 16, 32 and 64 GB machines: weights that fit
    available RAM or the commit room within physical RAM are read, any other
    stays mapped. Sizes in GiB."""

    @pytest.mark.parametrize("total,avail,commit,weights,reason", [
        (8, 6, 12, 3, "fits_ram"), (8, 3, 12, 5, "fits_commit"),
        (8, 3, 12, 6.5, "exceeds_ram"), (8, 3, 12, 6, "fits_commit"),
        (16, 6, 20, 12, "fits_commit"), (16, 6, 20, 14, "fits_commit"),
        (16, 6, 20, 14.1, "exceeds_ram"), (16, 12, 13, 12, "exceeds_ram"),
        (32, 16.6, 38.3, 16.55, "fits_commit"), (32, 12, 40, 28.8, "fits_commit"),
        (32, 12, 40, 30.5, "exceeds_ram"), (32, 12, 20, 18.5, "exceeds_ram"),
        (64, 30, 90, 40, "fits_commit"), (64, 30, 90, 62.1, "exceeds_ram")])
    def test_the_reason_follows_available_commit_and_physical_room(
            self, total, avail, commit, weights, reason):
        d = decide_use_mmap("auto", True, int(weights * GIB), int(total * GIB), int(avail * GIB),
                            None, int(commit * GIB))
        assert d.reason == reason
        assert d.use_mmap is (False if reason.startswith("fits") else None)

    def test_a_read_bigger_than_available_ram_is_flagged_by_its_reason(self):
        d = decide_use_mmap("auto", True, 17 * GIB, 32 * GIB, 12 * GIB, None, 40 * GIB)
        assert d.reason == "fits_commit"
        assert d.commit_available == 40 * GIB
