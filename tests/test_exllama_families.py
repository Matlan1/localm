# SPDX-License-Identifier: AGPL-3.0-or-later
"""The model families the ExLlama plugin adds to ExLlamaV3, against stand-ins for
ExLlamaV3's classes that record what they were built with."""

from __future__ import annotations

import importlib.util
import json
import math
import sys
import types
from pathlib import Path

import pytest

FAMILIES_FILE = Path(__file__).resolve().parents[1] / "localm" / "plugins" / "builtin" / "exllama" / "families.py"

_NO_DEFAULT = object()


class _Recorded:
    """A module stand-in: keeps the keyword arguments it was built with."""

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.key = kwargs.get("key")


class _Linear(_Recorded):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.post_scale = kwargs.get("post_scale", 1.0)


class _Attention(_Recorded):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.o_proj = _Linear(key=f"{self.key}.o_proj")


class _GatedMLP(_Recorded):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.downs = [_Linear(key=f"{self.key}.down_proj")]


class _Block(_Recorded):
    pass


class _RMSNorm(_Recorded):
    pass


class _LayerNorm(_Recorded):
    pass


class _Embedding(_Recorded):
    pass


class _Config:
    def __init__(self, directory, derived_model, **kwargs):
        self.config_dict = json.loads((Path(directory) / "config.json").read_text(encoding="utf-8"))
        self.model_classes = derived_model
        self.vocab_size = self.read_cfg(int, ["vocab_size", "text_config->vocab_size"], None)

    def read_cfg(self, _types, keys, default=_NO_DEFAULT):
        for key in [keys] if isinstance(keys, str) else keys:
            value = self.config_dict
            for part in key.split("->"):
                value = value.get(part) if isinstance(value, dict) else None
            if value is not None:
                return value
        if default is _NO_DEFAULT:
            raise ValueError(f"missing {keys}")
        return default

    def read_rope_settings_default(self, style, config_dict=None):
        config = config_dict or self.config_dict
        return types.SimpleNamespace(style=style, theta=config.get("rope_theta"),
                                     rope_scaling=config.get("rope_scaling"))


class _Model:
    def __init__(self, config, **kwargs):
        self.config = config
        self.modules = []


@pytest.fixture
def known():
    return {"LlamaForCausalLM": {"architecture": "LlamaForCausalLM"}}


@pytest.fixture
def families(monkeypatch, known):
    """families.py imported against stand-ins for torch and ExLlamaV3."""

    def module(name, **values):
        mod = types.ModuleType(name)
        mod.__dict__.update(values)
        monkeypatch.setitem(sys.modules, name, mod)
        return mod

    module("torch", float="float32", half="float16")
    module("exllamav3")
    module("exllamav3.architecture")
    module("exllamav3.architecture.architectures", get_architectures=lambda: known)
    module("exllamav3.model")
    module("exllamav3.model.config", Config=_Config, no_default=_NO_DEFAULT)
    module("exllamav3.model.model", Model=_Model)
    module("exllamav3.modules", Attention=_Attention, Embedding=_Embedding, GatedMLP=_GatedMLP,
           LayerNorm=_LayerNorm, Linear=_Linear, RMSNorm=_RMSNorm, TransformerBlock=_Block)
    module("exllamav3.modules.attn", prepare_for_attn=lambda ids, params: ids)
    module("exllamav3.util")
    module("exllamav3.util.rope", RopeStyle=types.SimpleNamespace(NEOX="neox"))
    name = "_localm_test_exllama_families"
    spec = importlib.util.spec_from_file_location(name, FAMILIES_FILE)
    loaded = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, loaded)
    spec.loader.exec_module(loaded)
    loaded.add_families()
    return loaded


PLAIN = {"hidden_size": 256, "num_attention_heads": 4, "num_key_value_heads": 2, "intermediate_size": 512,
         "num_hidden_layers": 4, "vocab_size": 100, "rms_norm_eps": 1e-5, "rope_theta": 5000.0}


def _build(known, tmp_path, name, config, stored=()):
    """The family's model for *config*, with *stored* as the file's tensor names."""
    (tmp_path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    entry = known[name]
    built = entry["config_class"](str(tmp_path))
    built.stc = types.SimpleNamespace(has_tensor=set(stored).__contains__)
    return built.model_classes["text"](built)


def _parts(model):
    embedding, *blocks, norm, head = model.modules
    return embedding, blocks, norm, head


def test_every_family_is_added_once(families, known):
    assert set(families.FAMILIES) <= set(known)
    entries = dict(known)
    families.add_families()
    assert known == entries


def test_a_family_exllamav3_knows_keeps_its_own_definition(families, known):
    own = {"architecture": "YiForCausalLM"}
    known["YiForCausalLM"] = own
    families.add_families()
    assert known["YiForCausalLM"] is own


def test_index_is_llama_without_any_scale(families, known, tmp_path):
    model = _build(known, tmp_path, "IndexForCausalLM", PLAIN)
    embedding, blocks, norm, head = _parts(model)
    assert embedding.key == "model.embed_tokens" and embedding.kwargs["multiplier"] == 1.0
    assert embedding.kwargs["normalize"] is False
    assert len(blocks) == 4 and blocks[3].key == "model.layers.3"
    attention, mlp = blocks[0].kwargs["attn"], blocks[0].kwargs["mlp"]
    assert attention.kwargs["sm_scale"] is None and attention.kwargs["head_dim"] == 64
    assert attention.kwargs["num_kv_heads"] == 2 and mlp.kwargs["activation_fn"] == "silu"
    assert attention.o_proj.post_scale == 1.0 and mlp.downs[0].post_scale == 1.0
    assert blocks[0].kwargs["attn_norm"].key == "model.layers.0.input_layernorm"
    assert norm.key == "model.norm" and head.key == "lm_head"
    assert head.kwargs["alt_key"] is None and head.post_scale == 1.0
    assert (model.first_block_idx, model.last_kv_module_idx, model.logit_layer_idx) == (1, 4, 6)


def test_yi_reads_both_names_of_its_block_norms(families, known, tmp_path):
    usual = [f"model.layers.{i}.{n}.weight" for i in range(4)
             for n in ("input_layernorm", "post_attention_layernorm")]
    for stored, first, second in ((usual, "input_layernorm", "post_attention_layernorm"), ((), "ln1", "ln2")):
        _, blocks, _, _ = _parts(_build(known, tmp_path, "YiForCausalLM", PLAIN, stored))
        assert blocks[2].kwargs["attn_norm"].key == f"model.layers.2.{first}"
        assert blocks[2].kwargs["mlp_norm"].key == f"model.layers.2.{second}"
        assert "alt_keys" not in blocks[2].kwargs["attn_norm"].kwargs


def test_granite_applies_the_scales_its_config_names(families, known, tmp_path):
    config = {**PLAIN, "embedding_multiplier": 12.0, "residual_multiplier": 0.25, "logits_scaling": 8,
              "attention_multiplier": 0.5, "tie_word_embeddings": True}
    embedding, blocks, _, head = _parts(_build(known, tmp_path, "GraniteForCausalLM", config))
    assert embedding.kwargs["multiplier"] == 12.0
    attention, mlp = blocks[1].kwargs["attn"], blocks[1].kwargs["mlp"]
    assert attention.kwargs["sm_scale"] == 0.5
    assert attention.o_proj.post_scale == 0.25 and mlp.downs[0].post_scale == 0.25
    assert head.post_scale == 0.125 and head.kwargs["alt_key"] == "model.embed_tokens"


def test_minicpm_scales_by_depth_and_by_its_base_width(families, known, tmp_path):
    config = {**PLAIN, "scale_emb": 16, "scale_depth": 4.0, "dim_model_base": 64}
    embedding, blocks, _, head = _parts(_build(known, tmp_path, "MiniCPMForCausalLM", config))
    assert embedding.kwargs["multiplier"] == 16.0
    assert blocks[0].kwargs["attn"].o_proj.post_scale == 4.0 / math.sqrt(4)
    assert blocks[0].kwargs["mlp"].downs[0].post_scale == 2.0
    assert head.post_scale == 64 / 256


def test_orion_uses_layer_norm_everywhere(families, known, tmp_path):
    _, blocks, norm, _ = _parts(_build(known, tmp_path, "OrionForCausalLM", PLAIN))
    for part in (blocks[0].kwargs["attn_norm"], blocks[0].kwargs["mlp_norm"], norm):
        assert isinstance(part, _LayerNorm) and part.kwargs["layernorm_eps"] == 1e-5


def test_gemma_adds_one_to_its_norms_and_ties_its_output(families, known, tmp_path):
    embedding, blocks, norm, head = _parts(_build(known, tmp_path, "GemmaForCausalLM", PLAIN))
    assert embedding.kwargs["normalize"] is True
    for part in (blocks[0].kwargs["attn_norm"], blocks[0].kwargs["mlp_norm"], norm):
        assert isinstance(part, _RMSNorm) and part.kwargs["constant_bias"] == 1.0
    assert blocks[0].kwargs["mlp"].kwargs["activation_fn"] == "gelu"
    assert head.kwargs["alt_key"] == "model.embed_tokens"


LLAVA = {"vocab_size": 100, "text_config": {**PLAIN, "model_type": "mistral", "head_dim": 40},
         "vision_config": {"model_type": "pixtral"}}


def test_llava_is_its_text_model_under_the_language_model_names(families, known, tmp_path):
    embedding, blocks, norm, head = _parts(_build(known, tmp_path, "LlavaForConditionalGeneration", LLAVA))
    assert embedding.key == "language_model.model.embed_tokens"
    assert blocks[0].key == "language_model.model.layers.0"
    assert blocks[0].kwargs["attn"].kwargs["head_dim"] == 40
    rope = blocks[0].kwargs["attn"].kwargs["rope_settings"]
    assert (rope.style, rope.theta) == ("neox", 5000.0)
    assert norm.key == "language_model.model.norm" and head.key == "language_model.lm_head"


@pytest.mark.parametrize("scaling, kept", [
    ({"type": "dynamic", "factor": 4.0}, None),
    ({"rope_type": "dynamic", "factor": 4.0}, None),
    ({"type": "linear", "factor": 4.0}, {"type": "linear", "factor": 4.0}),
])
def test_dynamic_rope_scaling_is_dropped_and_other_scaling_kept(families, known, tmp_path, scaling, kept):
    model = _build(known, tmp_path, "MiniCPMForCausalLM", {**PLAIN, "rope_scaling": scaling})
    assert model.config.rope_settings.rope_scaling == kept
