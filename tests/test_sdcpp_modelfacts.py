# SPDX-License-Identifier: AGPL-3.0-or-later
"""The load facts read from model files' tensor headers
(``localm.media.sdcpp.modelfacts``): the VAE decoder width and Wan VAE
convolution kind, the diffusion model's hidden size, head count and patch size,
and the Wan model description. Tensor dicts are PyTorch-order shapes; the
file-level tests write header-only safetensors files."""

from __future__ import annotations

import json
import struct
from pathlib import Path

import pytest

from localm.media.sdcpp import modelfacts as mf

P = "model.diffusion_model."


def _write(path: Path, shapes: dict) -> Path:
    header = {name: {"dtype": "F16", "shape": list(shape), "data_offsets": [0, 0]}
              for name, shape in shapes.items()}
    raw = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(raw)) + raw + b"\0" * 16)
    return path


# --------------------------------------------------------------------------- #
#  VAE                                                                        #
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("name", ["decoder.conv_in.weight",
                                  "first_stage_model.decoder.conv_in.weight",
                                  "vae.decoder.conv_in.weight"])
def test_the_kl_decoder_width_is_the_conv_in_output_channels_over_four(name):
    assert mf.vae_decoder_ch({name: (512, 4, 3, 3)}) == 128
    assert mf.vae_decoder_ch({name: (256, 16, 3, 3)}) == 64


@pytest.mark.parametrize("tensors", [
    {},
    {"decoder.conv_in.weight": (510, 4, 3, 3)},
    {"decoder.conv_in.weight": (512, 4)},
    {"decoder.conv_in.weight": (0, 4, 3, 3)},
    {"encoder.conv_in.weight": (512, 3, 3, 3)},
    {"not_a_decoder.conv_in.weight": (512, 4, 3, 3)},
])
def test_no_kl_decoder_width_when_the_tensor_is_absent_or_does_not_divide(tensors):
    assert mf.vae_decoder_ch(tensors) is None


def test_the_last_decoder_tensor_in_file_order_decides():
    tensors = {"a.decoder.conv_in.weight": (512, 4, 3, 3),
               "b.decoder.conv_in.weight": (256, 4, 3, 3)}
    assert mf.vae_decoder_ch(tensors) == 64


@pytest.mark.parametrize("shape,want", [
    ((384, 16, 3, 3, 3), "3D"),
    ((384, 3, 3, 3, 3), "3D"),
    ((384, 16, 4, 3, 3), "2D"),
    ((384, 16, 3, 3), "2D"),
    ((384, 48, 3, 3), "2D"),
])
def test_a_wan_vae_is_2d_when_the_third_dim_from_the_end_exceeds_three(shape, want):
    assert mf.wan_vae_conv({"decoder.conv1.weight": shape}) == want


@pytest.mark.parametrize("tensors", [{}, {"decoder.conv_in.weight": (512, 4, 3, 3)},
                                     {"decoder.conv1.weight": (384, 16)}])
def test_no_wan_vae_kind_without_a_decoder_conv1(tensors):
    assert mf.wan_vae_conv(tensors) is None


# --------------------------------------------------------------------------- #
#  diffusion models                                                           #
# --------------------------------------------------------------------------- #

def test_the_diffusion_tensors_are_those_under_the_prefix_when_the_file_has_any():
    tensors = {P + "a": (1,), "first_stage_model.b": (2,), "cond_stage_model.c": (3,)}
    assert mf.diffusion_tensors(tensors) == {P + "a": (1,)}
    bare = {"a": (1,), "b": (2,)}
    assert mf.diffusion_tensors(bare) == bare


def test_flux_hidden_is_the_text_input_width_and_the_head_dim_is_the_key_norm_length():
    tensors = {P + "txt_in.weight": (4096, 4096),
               P + "single_blocks.0.norm.key_norm.scale": (64,)}
    assert mf.flux_shape(tensors) == (4096, 64)


def test_flux_head_dim_can_come_from_the_double_block_text_norm():
    tensors = {"txt_in.weight": (3072, 4096),
               "double_blocks.0.txt_attn.norm.key_norm.scale": (128,)}
    assert mf.flux_shape(tensors) == (3072, 24)
    tensors["double_blocks.0.txt_attn.norm.key_norm.scale"] = (192,)
    assert mf.flux_shape(tensors) == (3072, 16)


@pytest.mark.parametrize("tensors,want", [
    ({}, (3072, 24)),
    ({"txt_in.weight": (2048, 4096)}, (2048, 24)),
    ({"single_blocks.0.norm.key_norm.scale": (64,)}, (3072, 48)),
    ({"txt_in.weight": (4096,)}, (3072, 24)),
    ({"single_blocks.0.norm.key_norm.scale": (0,)}, (3072, 24)),
])
def test_flux_falls_back_to_3072_hidden_and_24_heads_for_what_the_file_lacks(tensors, want):
    assert mf.flux_shape(tensors) == want


def _joint(depth: int) -> dict:
    return {f"joint_blocks.{i}.x_block.attn.qkv.weight": (4608, 1536) for i in range(depth)}


def test_mmdit_depth_is_the_highest_joint_block_index_plus_one():
    tensors = {**_joint(3), "joint_blocks.23.context_block.attn.qkv.weight": (4608, 1536),
               "joint_blocks.x.y": (1,)}
    depth = mf.mmdit_shape(tensors)[1]
    assert depth == 24


@pytest.mark.parametrize("name,shape", [
    ("x_embedder.proj.weight", (1536, 16, 2, 2)),
    ("t_embedder.mlp.0.weight", (1536, 256)),
    ("y_embedder.mlp.0.weight", (1536, 2048)),
    ("final_layer.linear.weight", (64, 1536)),
    ("pos_embed", (1, 4096, 1536)),
])
def test_mmdit_hidden_comes_from_the_embedders_and_the_final_layer(name, shape):
    assert mf.mmdit_shape({**_joint(24), P + name: shape}) == (1536, 24)


@pytest.mark.parametrize("name,shape", [
    ("x_embedder.proj.weight", (1536, 16, 2)),
    ("t_embedder.mlp.0.weight", (1536,)),
    ("final_layer.linear.weight", (64, 1536, 1)),
    ("pos_embed", (4096, 1536)),
])
def test_an_mmdit_tensor_of_the_wrong_rank_gives_no_hidden_size(name, shape):
    assert mf.mmdit_shape({**_joint(24), name: shape}) == (64 * 24, 24)


@pytest.mark.parametrize("depth", [24, 38])
def test_mmdit_hidden_falls_back_to_64_per_layer(depth):
    assert mf.mmdit_shape(_joint(depth)) == (64 * depth, depth)


def test_a_model_without_joint_blocks_is_not_an_mmdit():
    assert mf.mmdit_shape({"x_embedder.proj.weight": (1536, 16, 2, 2)}) is None


def test_hunyuan_hidden_and_spatial_patch_come_from_the_5d_input_projection():
    assert mf.hunyuan_shape({P + "img_in.proj.weight": (2048, 16, 1, 4, 3)}) == (2048, 4)
    assert mf.hunyuan_shape({"img_in.proj.weight": (3072, 16, 1, 2, 2)}) == (3072, 2)


@pytest.mark.parametrize("tensors", [{}, {"img_in.proj.weight": (3072, 16, 2, 2)},
                                     {"img_in.proj.weight": (3072, 64)}])
def test_hunyuan_gives_nothing_without_a_5d_input_projection(tensors):
    assert mf.hunyuan_shape(tensors) == (None, None)


# --------------------------------------------------------------------------- #
#  Wan description                                                            #
# --------------------------------------------------------------------------- #

def _wan(layers: int, *extra: str, vace: int = 0) -> dict:
    out = {f"blocks.{i}.self_attn.q.weight": (1536, 1536) for i in range(layers)}
    out.update({f"vace_blocks.{i}.self_attn.q.weight": (1536, 1536) for i in range(vace)})
    out.update({name: (8, 8) for name in extra})
    return out


@pytest.mark.parametrize("tensors,version,want", [
    (_wan(30), "Wan 2.1", "Wan2.1-T2V-1.3B"),
    (_wan(30, "img_emb.proj.0.weight"), "Wan 2.1", "Wan2.1-I2V-1.3B"),
    (_wan(30, vace=8), "Wan 2.1", "Wan2.1-VACE-1.3B"),
    (_wan(30), "Wan 2.2 TI2V", "Wan2.2-TI2V-5B"),
    (_wan(30, vace=8), "Wan 2.2 TI2V", "Wan2.2-TI2V-5B"),
    (_wan(40), "Wan 2.1", "Wan2.x-T2V-14B"),
    (_wan(40), "Wan 2.2 I2V", "Wan2.2-I2V-14B"),
    (_wan(40, vace=8), "Wan 2.1", "Wan2.x-VACE-14B"),
    (_wan(40, "img_emb.proj.0.weight"), "Wan 2.1", "Wan2.1-I2V-14B"),
    (_wan(40, "img_emb.proj.0.weight", "img_emb.emb_pos"), "Wan 2.1", "Wan2.1-FLF2V-14B"),
    (_wan(40, "audio_injector.proj.weight"), "Wan 2.2 S2V", "Wan2.2-S2V-14B"),
    (_wan(40), "Wan 2.2 S2V", "Wan2.2-S2V-14B"),
])
def test_the_wan_description_follows_layers_extras_and_the_version_string(tensors, version, want):
    assert mf.wan_desc(tensors, version) == want


def test_the_wan_layer_count_comes_from_the_highest_block_index():
    tensors = {"blocks.0.x": (1,), "blocks.39.x": (1,), "vace_blocks.15.x": (1,)}
    assert mf.wan_desc(tensors, "Wan 2.1") == "Wan2.x-VACE-14B"
    assert mf.wan_desc({"blocks.0.x": (1,), "blocks.29.x": (1,)}, "Wan 2.1") == "Wan2.1-T2V-1.3B"


@pytest.mark.parametrize("layers", [0, 1, 32, 48])
def test_a_wan_layer_count_the_library_does_not_know_has_no_description(layers):
    assert mf.wan_desc(_wan(layers), "Wan 2.1") is None


# --------------------------------------------------------------------------- #
#  load_facts                                                                 #
# --------------------------------------------------------------------------- #

NONE_FACTS = {"vae_decoder_ch": None, "wan_vae_conv": None, "dit_hidden": None,
              "dit_heads": None, "dit_patch": None, "desc": ""}

FLUX_DIT = {"txt_in.weight": (3072, 4096), "double_blocks.0.img_attn.qkv.weight": (9216, 3072),
            "single_blocks.0.norm.key_norm.scale": (128,)}
KL_VAE = {"decoder.conv_in.weight": (512, 4, 3, 3), "decoder.up.0.block.0.conv1.weight": (128,)}


def test_a_checkpoint_gives_its_vae_and_its_diffusion_tensors_under_the_prefix(tmp_path):
    ckpt = _write(tmp_path / "ckpt.safetensors", {
        **{P + k: v for k, v in FLUX_DIT.items()},
        "txt_in.weight": (999, 4096),
        "first_stage_model.decoder.conv_in.weight": (512, 4, 3, 3)})
    facts = mf.load_facts({"model_path": str(ckpt)}, "Flux")
    assert facts == {**NONE_FACTS, "vae_decoder_ch": 128, "dit_hidden": 3072, "dit_heads": 24}


def test_the_vae_file_is_read_in_place_of_the_checkpoints_own_vae(tmp_path):
    ckpt = _write(tmp_path / "ckpt.safetensors", {
        **{P + k: v for k, v in FLUX_DIT.items()},
        "first_stage_model.decoder.conv_in.weight": (512, 4, 3, 3)})
    vae = _write(tmp_path / "vae.safetensors", {"decoder.conv_in.weight": (256, 16, 3, 3)})
    facts = mf.load_facts({"model_path": str(ckpt), "vae_path": str(vae)}, "Flux")
    assert facts["vae_decoder_ch"] == 64


def test_a_wan_vae_file_gives_its_kind_and_no_kl_width(tmp_path):
    ckpt = _write(tmp_path / "ckpt.safetensors", {
        "first_stage_model.decoder.conv_in.weight": (512, 4, 3, 3)})
    vae = _write(tmp_path / "wan_vae.safetensors", {
        "decoder.conv1.weight": (384, 16, 3, 3, 3), "decoder.conv_in.weight": (512, 4, 3, 3)})
    facts = mf.load_facts({"model_path": str(ckpt), "vae_path": str(vae)}, "Qwen Image")
    assert (facts["wan_vae_conv"], facts["vae_decoder_ch"]) == ("3D", None)


def test_the_diffusion_model_file_is_read_in_place_of_the_model_path(tmp_path):
    other = _write(tmp_path / "other.safetensors", {"txt_in.weight": (1024, 4096)})
    dit = _write(tmp_path / "dit.safetensors", FLUX_DIT)
    facts = mf.load_facts({"model_path": str(other), "diffusion_model_path": str(dit)}, "Flux")
    assert (facts["dit_hidden"], facts["dit_heads"]) == (3072, 24)


def test_a_separate_diffusion_file_without_a_vae_leaves_the_vae_facts_to_the_model_path(tmp_path):
    ckpt = _write(tmp_path / "ckpt.safetensors", {
        "first_stage_model.decoder.conv_in.weight": (512, 4, 3, 3)})
    dit = _write(tmp_path / "dit.safetensors", FLUX_DIT)
    facts = mf.load_facts({"model_path": str(ckpt), "diffusion_model_path": str(dit)}, "Flux")
    assert facts["vae_decoder_ch"] == 128 and facts["dit_hidden"] == 3072


def test_a_wan_model_gives_its_description_and_no_shape(tmp_path):
    dit = _write(tmp_path / "wan.safetensors", {P + k: v for k, v in _wan(40).items()})
    facts = mf.load_facts({"diffusion_model_path": str(dit)}, "Wan 2.2 I2V")
    assert facts == {**NONE_FACTS, "desc": "Wan2.2-I2V-14B"}


def test_a_wan_layer_count_nobody_knows_gives_an_empty_description(tmp_path):
    dit = _write(tmp_path / "wan.safetensors", _wan(7))
    assert mf.load_facts({"diffusion_model_path": str(dit)}, "Wan 2.1")["desc"] == ""


def test_a_hunyuan_video_model_gives_hidden_size_and_patch(tmp_path):
    dit = _write(tmp_path / "hy.safetensors", {P + "img_in.proj.weight": (3072, 16, 1, 2, 2)})
    facts = mf.load_facts({"diffusion_model_path": str(dit)}, "Hunyuan Video")
    assert facts == {**NONE_FACTS, "dit_hidden": 3072, "dit_patch": 2}


def test_an_sd3_model_gives_hidden_size_and_depth_as_heads(tmp_path):
    dit = _write(tmp_path / "sd3.safetensors", {
        **{P + k: v for k, v in _joint(24).items()}, P + "x_embedder.proj.weight": (1536, 16, 2, 2)})
    facts = mf.load_facts({"diffusion_model_path": str(dit)}, "SD3.5 Medium")
    assert (facts["dit_hidden"], facts["dit_heads"]) == (1536, 24)


def test_an_sd3_file_without_joint_blocks_gives_no_shape(tmp_path):
    dit = _write(tmp_path / "x.safetensors", {"txt_in.weight": (3072, 4096)})
    facts = mf.load_facts({"diffusion_model_path": str(dit)}, "SD3.5 Medium")
    assert (facts["dit_hidden"], facts["dit_heads"]) == (None, None)


def test_a_flux_layout_model_is_recognised_by_its_double_blocks_or_text_input(tmp_path):
    dit = _write(tmp_path / "a.safetensors", {"double_blocks.0.img_attn.qkv.weight": (9216, 3072)})
    assert mf.load_facts({"diffusion_model_path": str(dit)}, "Flux")["dit_hidden"] == 3072
    plain = _write(tmp_path / "b.safetensors", {"input_blocks.0.0.weight": (320, 4, 3, 3)})
    assert mf.load_facts({"diffusion_model_path": str(plain)}, "SD 1.x") == NONE_FACTS


@pytest.mark.parametrize("ctx", [{}, {"model_path": "no/such/file.safetensors"},
                                 {"diffusion_model_path": "", "vae_path": None}])
def test_files_that_are_missing_or_unnamed_give_no_facts(ctx):
    assert mf.load_facts(ctx, "Flux") == NONE_FACTS


def test_a_file_whose_header_cannot_be_read_gives_no_facts(tmp_path):
    bad = tmp_path / "bad.safetensors"
    bad.write_bytes(b"not a safetensors file")
    assert mf.load_facts({"model_path": str(bad)}, "Flux") == NONE_FACTS


# --------------------------------------------------------------------------- #
#  the worker's load reply and the build log                                  #
# --------------------------------------------------------------------------- #

@pytest.fixture
def worker(monkeypatch):
    import queue

    from localm.media.sdcpp import _child
    from tests._sdcpp_fake import FakeSdLib

    def use(**kw):
        lib = FakeSdLib(**kw)
        for name, value in (("lib", lib), ("ctx", None), ("redact", ()), ("paths", ()),
                            ("last_errors", []), ("budgeted", False), ("header_facts", {}),
                            ("ctx_fields", {}), ("compute_names", ()), ("model_desc", ""),
                            ("flash_auto_by_name", {}), ("vae_decoder_ch", None),
                            ("wan_vae_conv", None), ("dit_hidden", None), ("dit_heads", None),
                            ("dit_patch", None)):
            monkeypatch.setattr(_child._State, name, value)
        log_cb, progress_cb = _child._make_callbacks(queue.Queue())
        monkeypatch.setattr(_child._State, "progress_cb", progress_cb)
        return lib, log_cb
    return use


def _wan_files(tmp_path):
    dit = _write(tmp_path / "wan.safetensors",
                 {f"blocks.{i}.self_attn.q.weight": (1536, 1536) for i in range(30)})
    vae = _write(tmp_path / "vae.safetensors", {"decoder.conv1.weight": (384, 16, 3, 3, 3)})
    return dit, vae


def test_the_load_reply_carries_the_facts_read_from_the_model_files(worker, tmp_path):
    from localm.media.sdcpp import _child
    worker(version="Wan 2.x", image=False, video=True)
    dit, vae = _wan_files(tmp_path)
    info = _child._do_load({"runtime_dir": "x", "ctx": {
        "diffusion_model_path": str(dit), "vae_path": str(vae)}})
    assert info["desc"] == "Wan2.1-T2V-1.3B" and info["wan_vae_conv"] == "3D"
    assert info["vae_decoder_ch"] is None and info["video"] is True


def test_a_build_log_value_that_differs_from_the_file_is_warned_and_wins(worker, tmp_path,
                                                                        monkeypatch):
    from localm.media.sdcpp import _binding as b
    from localm.media.sdcpp import _child
    _lib, log_cb = worker(version="Wan 2.x", image=False, video=True)
    dit, vae = _wan_files(tmp_path)
    _child._do_load({"runtime_dir": "x", "ctx": {"diffusion_model_path": str(dit),
                                                  "vae_path": str(vae)}})
    warned: list = []
    from localm.debuglog import logger
    monkeypatch.setattr(logger, "warning", lambda msg, *a: warned.append(msg % a))
    log_cb(b.SD_LOG_VERBOSE, b"Wan VAE convolution type: 2D --- wan_vae.hpp:1328", None)
    facts = _child._checked_facts()
    assert facts["wan_vae_conv"] == "2D"
    assert any("differ" in w and "wan_vae_conv" in w for w in warned)


def test_a_build_log_that_agrees_with_the_file_warns_nothing(worker, tmp_path, monkeypatch):
    from localm.media.sdcpp import _binding as b
    from localm.media.sdcpp import _child
    _lib, log_cb = worker(version="Wan 2.x", image=False, video=True)
    dit, vae = _wan_files(tmp_path)
    _child._do_load({"runtime_dir": "x", "ctx": {"diffusion_model_path": str(dit),
                                                  "vae_path": str(vae)}})
    warned: list = []
    from localm.debuglog import logger
    monkeypatch.setattr(logger, "warning", lambda msg, *a: warned.append(msg % a))
    log_cb(b.SD_LOG_INFO, b"Wan2.1-T2V-1.3B --- wan.hpp:957", None)
    assert _child._checked_facts()["desc"] == "Wan2.1-T2V-1.3B" and warned == []


@pytest.mark.parametrize("suffix", [".ckpt", ".bin"])
def test_a_zip_checkpoint_gives_its_vae_and_diffusion_facts_without_unpickling(
        tmp_path, monkeypatch, suffix):
    from tests.test_folder_add_loose_media import write_pth
    ckpt = write_pth(tmp_path / f"model{suffix}", {
        "first_stage_model.decoder.conv_in.weight": (512, 4, 3, 3),
        P + "joint_blocks.0.x_block.attn.qkv.weight": (4608, 1536),
        P + "joint_blocks.23.x_block.attn.qkv.weight": (4608, 1536),
        P + "x_embedder.proj.weight": (1536, 16, 2, 2)}, wrapper="state_dict",
        monkeypatch=monkeypatch)
    facts = mf.load_facts({"model_path": str(ckpt)}, "SD3.x")
    assert facts["vae_decoder_ch"] == 128
    assert (facts["dit_hidden"], facts["dit_heads"]) == (1536, 24)


def test_a_legacy_non_zip_checkpoint_gives_no_facts(tmp_path):
    legacy = tmp_path / "old.ckpt"
    legacy.write_bytes(b"\x80\x02}q\x00.")
    assert mf.load_facts({"model_path": str(legacy)}, "SD 1.x")["vae_decoder_ch"] is None
