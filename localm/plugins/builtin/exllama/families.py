# SPDX-License-Identifier: AGPL-3.0-or-later
"""The model families LocaLM adds to ExLlamaV3 for EXL2 folders: Yi, Index, Granite,
MiniCPM, Orion, Gemma (the first one) and the text part of Llava. :func:`add_families` before
a ``Config`` is read."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from exllamav3.architecture.architectures import get_architectures
from exllamav3.model.config import Config, no_default
from exllamav3.model.model import Model
from exllamav3.modules import (
    Attention,
    Embedding,
    GatedMLP,
    LayerNorm,
    Linear,
    RMSNorm,
    TransformerBlock,
)
from exllamav3.modules.attn import prepare_for_attn
from exllamav3.util.rope import RopeStyle


@dataclass(frozen=True)
class Family:
    """What a family differs from Llama in. *prefix* precedes every tensor name,
    *config_prefix* every ``config.json`` key of the text model. *norm_bias* is added to the
    stored RMS norm weight. *old_norms* are the names the two block norms have where a file
    does not hold the usual ones. *tied* is
    the default of ``tie_word_embeddings``. *text_types* are the ``text_config.model_type`` values the definition reads."""

    prefix: str = ""
    config_prefix: str = ""
    layer_norm: bool = False
    norm_bias: float = 0.0
    old_norms: tuple = ()
    scaled_embedding: bool = False
    activation: str = "silu"
    tied: bool = False
    text_types: tuple = ()


FAMILIES = {
    "YiForCausalLM": Family(old_norms=("ln1", "ln2")),
    "IndexForCausalLM": Family(),
    "GraniteForCausalLM": Family(),
    "MiniCPMForCausalLM": Family(),
    "OrionForCausalLM": Family(layer_norm=True),
    "GemmaForCausalLM": Family(norm_bias=1.0, scaled_embedding=True, activation="gelu", tied=True),
    "LlavaForConditionalGeneration": Family(prefix="language_model.", config_prefix="text_config->",
                                            text_types=("llama", "mistral")),
}


class FamilyConfig(Config):
    """The text model of one of :data:`FAMILIES`. Besides Llama's values it reads the
    constant scales ``config.json`` may name: ``embedding_scale``, ``residual_scale``,
    ``logit_scale`` and ``attention_scale`` (None for the usual one)."""

    arch_string = ""
    family = Family()

    def __init__(self, directory: str, derived_model: dict | None = None, **kwargs):
        super().__init__(directory, derived_model or {"text": FamilyModel}, **kwargs)
        family, p = self.family, self.family.config_prefix

        self.hidden_size = self.read_cfg(int, p + "hidden_size", no_default)
        self.num_q_heads = self.read_cfg(int, p + "num_attention_heads", no_default)
        self.num_kv_heads = self.read_cfg(int, p + "num_key_value_heads", self.num_q_heads)
        self.head_dim = self.read_cfg(int, p + "head_dim", None) or self.hidden_size // self.num_q_heads
        self.intermediate_size = self.read_cfg(int, p + "intermediate_size", no_default)
        self.num_hidden_layers = self.read_cfg(int, p + "num_hidden_layers", no_default)
        self.tie_word_embeddings = self.read_cfg(bool, p + "tie_word_embeddings", family.tied)
        eps = "layer_norm_eps" if family.layer_norm else "rms_norm_eps"
        self.norm_eps = self.read_cfg(float, [p + "rms_norm_eps", p + eps], 1e-6)

        number = [float, int]
        self.embedding_scale = float(self.read_cfg(number, [p + "scale_emb", p + "embedding_multiplier"], 1.0))
        residual = self.read_cfg(number, p + "residual_multiplier", None)
        depth = self.read_cfg(number, p + "scale_depth", None)
        self.residual_scale = float(residual) if residual else (
            float(depth) / math.sqrt(self.num_hidden_layers) if depth else 1.0)
        divided = self.read_cfg(number, p + "logits_scaling", None)
        self.logit_scale = 1.0 / divided if divided else float(self.read_cfg(number, p + "logit_scale", 1.0))
        base = self.read_cfg(int, p + "dim_model_base", None)
        if base:
            self.logit_scale *= base / self.hidden_size
        attention = self.read_cfg(number, p + "attention_multiplier", None)
        self.attention_scale = float(attention) if attention else None

        if family.config_prefix:
            text = self.read_cfg(dict, "text_config", no_default)
            self.rope_settings = self.read_rope_settings_default(RopeStyle.NEOX, config_dict=text)
        else:
            self.rope_settings = self.read_rope_settings_default(RopeStyle.NEOX)
        scaling = self.rope_settings.rope_scaling or {}
        if scaling.get("rope_type", scaling.get("type")) == "dynamic":
            # Dynamic scaling changes nothing up to max_position_embeddings, which caps the context.
            self.rope_settings.rope_scaling = None


class FamilyModel(Model):
    """Llama's arrangement of ExLlamaV3's modules with the differences of the config's family."""

    config_class = FamilyConfig

    def __init__(self, config: FamilyConfig, **kwargs):
        super().__init__(config, **kwargs)
        family, p = config.family, config.family.prefix

        def norm(key, old="", **more):
            if family.layer_norm:
                return LayerNorm(config=config, key=key, layernorm_eps=config.norm_eps, **more)
            if old and not config.stc.has_tensor(f"{key}.weight"):
                key = key.rsplit(".", 1)[0] + "." + old
            return RMSNorm(config=config, key=key, rms_norm_eps=config.norm_eps,
                           constant_bias=family.norm_bias, **more)

        def block(index):
            key = f"{p}model.layers.{index}"
            attention = Attention(
                config=config, key=f"{key}.self_attn", layer_idx=index,
                hidden_size=config.hidden_size, head_dim=config.head_dim,
                num_q_heads=config.num_q_heads, num_kv_heads=config.num_kv_heads,
                rope_settings=config.rope_settings, sm_scale=config.attention_scale,
                key_q="q_proj", key_k="k_proj", key_v="v_proj", key_o="o_proj",
                qmap="block.attn", out_dtype=torch.float)
            mlp = GatedMLP(
                config=config, key=f"{key}.mlp", hidden_size=config.hidden_size,
                intermediate_size=config.intermediate_size, key_up="up_proj", key_gate="gate_proj",
                key_down="down_proj", activation_fn=family.activation, qmap="block.mlp",
                out_dtype=torch.float, interm_dtype=torch.float)
            # A residual scaled by a constant is the same as scaling what is added to it.
            attention.o_proj.post_scale = config.residual_scale
            for down in mlp.downs:
                down.post_scale = config.residual_scale
            old = family.old_norms or ("", "")
            return TransformerBlock(
                config=config, key=key, layer_idx=index,
                attn_norm=norm(f"{key}.input_layernorm", old[0]), attn=attention,
                mlp_norm=norm(f"{key}.post_attention_layernorm", old[1]), mlp=mlp)

        embedding = f"{p}model.embed_tokens"
        self.modules += [Embedding(config=config, key=embedding, vocab_size=config.vocab_size,
                                   hidden_size=config.hidden_size, normalize=family.scaled_embedding,
                                   multiplier=config.embedding_scale)]
        self.first_block_idx = len(self.modules)
        self.modules += [block(index) for index in range(config.num_hidden_layers)]
        self.last_kv_module_idx = len(self.modules) - 1
        self.modules += [
            norm(f"{p}model.norm", out_dtype=torch.half),
            Linear(config=config, key=f"{p}lm_head", qbits_key="head_bits",
                   alt_key=embedding if config.tie_word_embeddings else None,
                   in_features=config.hidden_size, out_features=config.vocab_size, qmap="block",
                   post_scale=config.logit_scale, caps={"logits_output": True}),
        ]
        self.logit_layer_idx = len(self.modules) - 1

    def prepare_inputs(self, input_ids, params: dict):
        return prepare_for_attn(input_ids, params)


def add_families() -> None:
    """Make ExLlamaV3 know :data:`FAMILIES`; a family it knows already stays its own. A second
    call changes nothing."""
    known = get_architectures()
    for name, family in FAMILIES.items():
        if name in known:
            continue
        config_class = type(f"{name}Config", (FamilyConfig,), {"arch_string": name, "family": family})
        known[name] = {"architecture": name, "config_class": config_class, "model_class": FamilyModel}
