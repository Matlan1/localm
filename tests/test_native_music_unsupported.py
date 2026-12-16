# SPDX-License-Identifier: AGPL-3.0-or-later
"""The Music picker offers every registered ACE-Step file the native backend runs (an
ACE-Step v1 transformer names the parts it still lacks, an ACE-Step 1.5 safetensors DiT is
converted), and lists only a file it cannot convert, with the exact reason."""

import json
import struct

from fastapi import FastAPI
from fastapi.testclient import TestClient

from localm.media import native_models
from localm.media.sdcpp import families


def _safetensors(path, names):
    header = {"__metadata__": {}}
    offset = 0
    for n in names:
        header[n] = {"dtype": "F16", "shape": [1], "data_offsets": [offset, offset + 2]}
        offset += 2
    raw = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(raw)) + raw + b"\x00" * offset)
    return path


V1_TENSORS = [
    "text_encoders.umt5base.logit_scale",
    "model.diffusion_model.genre_embedder.weight",
    "model.diffusion_model.lyric_embs.weight",
    "model.diffusion_model.final_layer.linear.bias",
]


def _reg(tmp_path):
    v1 = _safetensors(tmp_path / "ace_step_v1_3.5b.safetensors", V1_TENSORS)
    sd = _safetensors(tmp_path / "sd15.safetensors", ["model.diffusion_model.input_blocks.0.0.weight"])
    partial = _safetensors(tmp_path / "partial.safetensors", V1_TENSORS[:2])
    gguf = tmp_path / "acestep-v15-turbo.gguf"
    gguf.write_bytes(b"GGUF")
    lora = _safetensors(tmp_path / "v1-lora.safetensors", V1_TENSORS)
    return {
        "ace_step_v1_3.5b.safetensors": {"path": str(v1), "model_type": "diffusion-unet"},
        "sd15": {"path": str(sd), "model_type": "diffusion-unet"},
        "partial": {"path": str(partial), "model_type": "diffusion-unet"},
        "acestep-v15-turbo": {"path": str(gguf), "model_type": "diffusion-unet",
                              "architecture": "acestep-dit"},
        "v1-lora": {"path": str(lora), "model_type": "lora"},
        "gone": {"path": str(tmp_path / "missing.safetensors"), "model_type": "diffusion-unet"},
        "llm": {"path": str(tmp_path / "x.gguf"), "model_type": "llm"},
        "bad-entry": "not-a-dict",
    }


V1_DIT_ONLY = ["model.diffusion_model.genre_embedder.weight",
               "model.diffusion_model.lyric_embs.weight"]


def test_the_acestep_v1_checkpoint_is_runnable_so_it_is_not_listed_as_unsupported(tmp_path):
    assert native_models.unsupported_music(_reg(tmp_path)) == []


def test_a_v1_transformer_without_the_other_parts_is_offered_not_listed_as_unrunnable(tmp_path):
    p = _safetensors(tmp_path / "dit_only.safetensors", V1_DIT_ONLY)
    reg = {"dit_only": {"path": str(p), "model_type": "diffusion-unet"}}
    assert native_models.unsupported_music(reg) == []
    (row,) = native_models.music_options(reg)["dit"]
    assert row["engine"] == "acestep-v1" and "vocoder" in row["missing"]


def _music(path):
    return families.music_entry({"path": str(path), "model_type": "diffusion-unet"})


def test_a_header_with_only_some_v1_markers_is_not_flagged(tmp_path):
    p = _safetensors(tmp_path / "x.safetensors", V1_TENSORS[:2])
    assert _music(p) is None


def test_the_v1_checkpoint_is_music_and_says_it_is_the_whole_checkpoint(tmp_path):
    info = _music(_safetensors(tmp_path / "v1.safetensors", V1_TENSORS))
    assert info is not None and info.kind == "music"
    assert info.detail == {"acestep": "v1", "checkpoint": True}


def test_unreadable_and_oversize_headers_are_not_flagged(tmp_path, monkeypatch):
    short = tmp_path / "short.safetensors"
    short.write_bytes(b"\x01\x02")
    assert _music(short) is None
    assert _music(tmp_path / "nope.safetensors") is None
    huge = tmp_path / "huge.safetensors"
    huge.write_bytes(struct.pack("<Q", 1 << 40) + b"{}")
    assert _music(huge) is None


def test_the_music_route_reports_the_unsupported_list(tmp_path, monkeypatch):
    import localm.config as cfgmod
    reg = _reg(tmp_path)
    monkeypatch.setattr(cfgmod, "load_registry", lambda: reg)

    class _Backend:
        @staticmethod
        def settings(_cfg):
            return {"native": {}}

    app = FastAPI()
    app.include_router(native_models.make_music_router(_Backend()))
    with TestClient(app) as c:
        body = c.get("/api/music/native-models").json()
    assert body["unsupported"] == []
    dits = {row["name"]: row.get("engine") for row in body["components"]["dit"]}
    assert dits == {"ace_step_v1_3.5b.safetensors": "acestep-v1", "acestep-v15-turbo": None}


# One tensor of each group the official ACE-Step 1.5 turbo checkpoint carries, with
# its real shape: the header of ACE-Step/Ace-Step1.5 acestep-v15-turbo/model.safetensors.
ACESTEP_15_OFFICIAL = {
    "decoder.condition_embedder.bias": (2048,),
    "decoder.layers.0.cross_attn.k_norm.weight": (128,),
    "decoder.norm_out.weight": (2048,),
    "decoder.proj_in.1.bias": (2048,),
    "decoder.proj_out.1.bias": (64,),
    "decoder.scale_shift_table": (1, 2, 2048),
    "decoder.time_embed.linear_1.bias": (2048,),
    "decoder.time_embed_r.linear_1.bias": (2048,),
    "detokenizer.embed_tokens.bias": (2048,),
    "detokenizer.layers.0.input_layernorm.weight": (2048,),
    "detokenizer.norm.weight": (2048,),
    "detokenizer.proj_out.bias": (64,),
    "detokenizer.special_tokens": (1, 5, 2048),
    "encoder.lyric_encoder.embed_tokens.bias": (2048,),
    "encoder.text_projector.weight": (2048, 1024),
    "encoder.timbre_encoder.embed_tokens.bias": (2048,),
    "null_condition_emb": (1, 1, 2048),
    "tokenizer.attention_pooler.embed_tokens.bias": (2048,),
    "tokenizer.audio_acoustic_proj.bias": (2048,),
    "tokenizer.quantizer.project_in.bias": (6,),
    "decoder.layers.0.self_attn.q_proj.weight": (2048, 2048),
    "decoder.layers.0.self_attn.k_proj.weight": (1024, 2048),
    "decoder.layers.0.mlp.gate_proj.weight": (6144, 2048),
    **{f"decoder.layers.{i}.input_layernorm.weight": (2048,) for i in range(1, 24)},
}


def _shaped(path, shapes):
    header = {name: {"dtype": "BF16", "shape": list(shape), "data_offsets": [0, 0]}
              for name, shape in shapes.items()}
    raw = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(raw)) + raw + b"\x00" * 16)
    return path


def test_the_official_acestep_15_checkpoint_is_music_15(tmp_path):
    info = _music(_shaped(tmp_path / "model.safetensors", ACESTEP_15_OFFICIAL))
    assert info is not None and info.kind == "music"
    assert info.detail == {"acestep": "1.5"}


def test_a_registered_acestep_15_safetensors_is_offered_for_conversion(tmp_path):
    p = _shaped(tmp_path / "model.safetensors", ACESTEP_15_OFFICIAL)
    reg = {"acestep-v15-turbo-st": {"path": str(p), "model_type": "diffusion-unet"}}
    assert native_models.unsupported_music(reg) == []
    assert native_models.music_options(reg)["dit"] == [
        {"name": "acestep-v15-turbo-st", "file": "model.safetensors", "convert": True,
         "variant_needed": True, "variant_guess": "turbo"}]


def test_an_acestep_15_safetensors_that_cannot_be_converted_says_exactly_why(tmp_path):
    shapes = dict(ACESTEP_15_OFFICIAL, null_condition_emb=(1, 1, 1536))
    p = _shaped(tmp_path / "model.safetensors", shapes)
    reg = {"odd-size": {"path": str(p), "model_type": "diffusion-unet"}}
    (row,) = native_models.unsupported_music(reg)
    assert row["name"] == "odd-size" and "hidden size 1536 (official 2048)" in row["reason"]
    assert "config.json" in row["reason"]
    assert native_models.music_options(reg)["dit"] == []
