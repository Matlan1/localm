# SPDX-License-Identifier: AGPL-3.0-or-later
"""Ouro (``model_type`` ``ouro``) on localm's own code.

Ouro is a looped language model: one stack of decoder layers runs
``total_ut_steps`` times over the same weights. Each layer has four RMS norms
(one after the attention and the feed-forward block as well as before them), the
key/value cache holds one slot per loop and layer, and a gate over the normed
output of each loop gives the probability of exiting there. The logits come from
the output of the loop the exit rule picks.

transformers has no Ouro classes, so a checkpoint normally runs through the
Python bundled in its folder, which localm runs only when the owner turns on
``hf_trust_remote_code``. :func:`register` adds these classes to the Auto
mappings instead, so the checkpoint loads without running anything from its
folder. Checkpoint key names are those of the bundled code. Runs in the HF worker
process; nothing here is imported by the parent.
"""
from __future__ import annotations

from typing import Optional

import torch
from torch import nn
from transformers import GenerationMixin, PretrainedConfig, PreTrainedModel
from transformers.activations import ACT2FN
from transformers.cache_utils import Cache
from transformers.modeling_outputs import CausalLMOutputWithPast

MODEL_TYPE = "ouro"


class OuroConfig(PretrainedConfig):
    """Settings of an Ouro checkpoint, named as in its ``config.json``."""

    model_type = MODEL_TYPE

    def __init__(self, vocab_size=49152, hidden_size=2048, intermediate_size=5632,
                 num_hidden_layers=24, num_attention_heads=16, num_key_value_heads=16,
                 head_dim=None, hidden_act="silu", max_position_embeddings=65536,
                 rms_norm_eps=1e-6, use_cache=True, rope_theta=10000.0, rope_scaling=None,
                 use_sliding_window=False, sliding_window=None, layer_types=None,
                 attention_dropout=0.0, total_ut_steps=4, early_exit_threshold=1.0,
                 early_exit_step=None, **kwargs):
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads or num_attention_heads
        self.head_dim = head_dim or hidden_size // num_attention_heads
        self.hidden_act = hidden_act
        self.max_position_embeddings = max_position_embeddings
        self.rms_norm_eps = rms_norm_eps
        self.use_cache = use_cache
        self.rope_theta = rope_theta
        self.rope_scaling = rope_scaling
        self.use_sliding_window = use_sliding_window
        self.sliding_window = sliding_window
        self.layer_types = layer_types or ["full_attention"] * num_hidden_layers
        self.attention_dropout = attention_dropout
        self.total_ut_steps = total_ut_steps
        self.early_exit_threshold = early_exit_threshold
        self.early_exit_step = early_exit_step
        super().__init__(**kwargs)
        if (self.rope_scaling or {}).get("rope_type", (self.rope_scaling or {}).get("type")) \
                not in (None, "default"):
            raise ValueError("Ouro rope scaling other than the default is not supported")
        if self.use_sliding_window or any(t != "full_attention" for t in self.layer_types):
            raise ValueError("Ouro sliding-window attention is not supported")


class OuroCache(Cache):
    """Keys and values of every (loop, layer) pair: slot ``loop * layers + layer``."""

    def __init__(self) -> None:
        self.layers: list = []
        self.keys: list = []
        self.values: list = []

    def update(self, key_states, value_states, layer_idx, cache_kwargs=None):
        while len(self.keys) <= layer_idx:
            self.keys.append(None)
            self.values.append(None)
        if self.keys[layer_idx] is None:
            self.keys[layer_idx], self.values[layer_idx] = key_states, value_states
        else:
            self.keys[layer_idx] = torch.cat([self.keys[layer_idx], key_states], dim=2)
            self.values[layer_idx] = torch.cat([self.values[layer_idx], value_states], dim=2)
        return self.keys[layer_idx], self.values[layer_idx]

    def get_seq_length(self, layer_idx: Optional[int] = 0) -> int:
        layer_idx = layer_idx or 0
        if layer_idx >= len(self.keys) or self.keys[layer_idx] is None:
            return 0
        return self.keys[layer_idx].shape[2]

    def get_mask_sizes(self, query_length, layer_idx: int = 0):
        query = query_length if isinstance(query_length, int) else query_length.shape[0]
        return self.get_seq_length(layer_idx) + query, 0

    def get_max_length(self, layer_idx: Optional[int] = None) -> int:
        return -1

    def reorder_cache(self, beam_idx: torch.LongTensor) -> None:
        for i, (k, v) in enumerate(zip(self.keys, self.values, strict=True)):
            if k is not None:
                self.keys[i] = k.index_select(0, beam_idx.to(k.device))
                self.values[i] = v.index_select(0, beam_idx.to(v.device))

    @property
    def is_compileable(self) -> bool:
        return False


class OuroRMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        x = x.to(torch.float32)
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.variance_epsilon)
        return self.weight * x.to(dtype)


class OuroMLP(nn.Module):
    def __init__(self, config: OuroConfig):
        super().__init__()
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)
        self.act_fn = ACT2FN[config.hidden_act]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


class OuroAttention(nn.Module):
    def __init__(self, config: OuroConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.num_layers = config.num_hidden_layers
        self.head_dim = config.head_dim
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.q_proj = nn.Linear(config.hidden_size, self.num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(config.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(config.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, config.hidden_size, bias=False)

    def forward(self, x, cos, sin, mask, cache: Optional[OuroCache], loop: int):
        shape = (*x.shape[:-1], -1, self.head_dim)
        q = self.q_proj(x).view(shape).transpose(1, 2)
        k = self.k_proj(x).view(shape).transpose(1, 2)
        v = self.v_proj(x).view(shape).transpose(1, 2)
        cos, sin = cos.unsqueeze(1), sin.unsqueeze(1)
        q = q * cos + _rotate_half(q) * sin
        k = k * cos + _rotate_half(k) * sin
        if cache is not None:
            k, v = cache.update(k, v, loop * self.num_layers + self.layer_idx)
        groups = self.num_heads // self.num_kv_heads
        if groups > 1:
            k = k.repeat_interleave(groups, dim=1)
            v = v.repeat_interleave(groups, dim=1)
        out = nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        return self.o_proj(out.transpose(1, 2).reshape(*x.shape[:-1], -1))


class OuroDecoderLayer(nn.Module):
    def __init__(self, config: OuroConfig, layer_idx: int):
        super().__init__()
        self.self_attn = OuroAttention(config, layer_idx)
        self.mlp = OuroMLP(config)
        eps = config.rms_norm_eps
        self.input_layernorm = OuroRMSNorm(config.hidden_size, eps)
        self.input_layernorm_2 = OuroRMSNorm(config.hidden_size, eps)
        self.post_attention_layernorm = OuroRMSNorm(config.hidden_size, eps)
        self.post_attention_layernorm_2 = OuroRMSNorm(config.hidden_size, eps)

    def forward(self, x, cos, sin, mask, cache, loop):
        h = self.input_layernorm(x)
        h = self.self_attn(h, cos, sin, mask, cache, loop)
        x = x + self.input_layernorm_2(h)
        h = self.post_attention_layernorm(x)
        h = self.mlp(h)
        return x + self.post_attention_layernorm_2(h)


class OuroPreTrainedModel(PreTrainedModel):
    config_class = OuroConfig
    base_model_prefix = "model"
    _no_split_modules = ["OuroDecoderLayer"]
    _supports_sdpa = True

    def _init_weights(self, module):
        std = getattr(self.config, "initializer_range", 0.02)
        if isinstance(module, nn.Linear):
            module.weight.data.normal_(mean=0.0, std=std)
            if module.bias is not None:
                module.bias.data.zero_()
        elif isinstance(module, nn.Embedding):
            module.weight.data.normal_(mean=0.0, std=std)


class OuroModel(OuroPreTrainedModel):
    def __init__(self, config: OuroConfig):
        super().__init__(config)
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size,
                                         getattr(config, "pad_token_id", None))
        self.layers = nn.ModuleList(
            [OuroDecoderLayer(config, i) for i in range(config.num_hidden_layers)])
        self.norm = OuroRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.early_exit_gate = nn.Linear(config.hidden_size, 1)
        self.total_ut_steps = config.total_ut_steps
        self.post_init()

    def _inv_freq(self, device) -> torch.Tensor:
        """The rotary frequencies, computed on use so a model built on the meta
        device by ``from_pretrained`` has the same values as one built directly."""
        head = self.config.head_dim
        steps = torch.arange(0, head, 2, dtype=torch.int64, device=device).float() / head
        return 1.0 / (self.config.rope_theta ** steps)

    def _rotary(self, x: torch.Tensor, position_ids: torch.Tensor):
        inv_freq = self._inv_freq(x.device)
        freqs = (inv_freq[None, :, None].expand(position_ids.shape[0], -1, 1)
                 @ position_ids[:, None, :].float()).transpose(1, 2)
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos().to(x.dtype), emb.sin().to(x.dtype)

    @staticmethod
    def _mask(attention_mask, q_len: int, past: int, dtype, device):
        """Additive mask ``(batch or 1, 1, q_len, past + q_len)``: a query sees the
        keys at or before its position that the 2D *attention_mask* keeps."""
        kv = past + q_len
        q_pos = torch.arange(past, kv, device=device)[:, None]
        allowed = (torch.arange(kv, device=device)[None, :] <= q_pos)[None, None]
        if attention_mask is not None:
            allowed = allowed & attention_mask[:, None, None, :kv].to(device).bool()
        return torch.zeros(allowed.shape, dtype=dtype, device=device).masked_fill(
            ~allowed, torch.finfo(dtype).min)

    def forward(self, input_ids=None, attention_mask=None, position_ids=None,
                past_key_values=None, inputs_embeds=None, use_cache=None, **_ignored):
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")
        x = self.embed_tokens(input_ids) if inputs_embeds is None else inputs_embeds
        use_cache = self.config.use_cache if use_cache is None else use_cache
        cache = None
        if use_cache:
            cache = past_key_values if isinstance(past_key_values, OuroCache) else OuroCache()
        past = cache.get_seq_length() if cache is not None else 0
        if position_ids is None:
            position_ids = torch.arange(past, past + x.shape[1], device=x.device)[None]
        mask = self._mask(attention_mask, x.shape[1], past, x.dtype, x.device)
        cos, sin = self._rotary(x, position_ids)
        outputs, gates = [], []
        for loop in range(self.total_ut_steps):
            for layer in self.layers:
                x = layer(x, cos, sin, mask, cache, loop)
            x = self.norm(x)
            outputs.append(x)
            gates.append(self.early_exit_gate(x))
        return x, outputs, gates, cache


class OuroForCausalLM(OuroPreTrainedModel, GenerationMixin):
    _tied_weights_keys = {"lm_head.weight": "model.embed_tokens.weight"}

    def __init__(self, config: OuroConfig):
        super().__init__(config)
        self.model = OuroModel(config)
        self.vocab_size = config.vocab_size
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.early_exit_step = config.early_exit_step
        self.early_exit_threshold = config.early_exit_threshold
        self.post_init()

    @classmethod
    def _supports_default_dynamic_cache(cls) -> bool:
        return False

    def _exit_hidden(self, outputs, gates, exit_at_step, exit_threshold, weighted):
        """The hidden states the logits come from: the exit step's output per
        token, or None for the last loop's output."""
        pdf, remaining = [], torch.ones_like(gates[0].squeeze(-1))
        for i, gate in enumerate(gates):
            lam = torch.sigmoid(gate.squeeze(-1))
            if i < len(gates) - 1:
                pdf.append(lam * remaining)
                remaining = remaining * (1.0 - lam)
            else:
                pdf.append(remaining)
        pdf = torch.stack(pdf, dim=2)
        if exit_at_step is not None and 0 <= exit_at_step < len(outputs):
            return outputs[exit_at_step], None
        if exit_threshold is not None:
            reached = torch.cumsum(pdf, dim=2) >= exit_threshold
            steps = torch.argmax(reached.float(), dim=2)
            steps[~reached.any(dim=2)] = pdf.shape[2] - 1
            stacked = torch.stack(outputs, dim=2)
            index = steps.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, 1, stacked.size(-1))
            return torch.gather(stacked, 2, index).squeeze(2), None
        if weighted:
            return None, pdf
        return None, None

    def forward(self, input_ids=None, attention_mask=None, position_ids=None,
                past_key_values=None, inputs_embeds=None, use_cache=None, logits_to_keep=0,
                use_weighted_exit=False, exit_at_step=None, exit_threshold=None, **kwargs):
        if kwargs.get("labels") is not None:
            raise ValueError("training is not supported")
        if past_key_values is None:
            past_key_values = kwargs.get("cache")
        last, outputs, gates, cache = self.model(
            input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids,
            past_key_values=past_key_values, inputs_embeds=inputs_embeds, use_cache=use_cache)
        keep = (slice(-logits_to_keep, None) if isinstance(logits_to_keep, int)
                else logits_to_keep)

        def positions(t: torch.Tensor) -> torch.Tensor:
            return t[:, keep, ...] if isinstance(keep, slice) else t.index_select(1, keep)

        step = self.early_exit_step if exit_at_step is None else exit_at_step
        threshold = self.early_exit_threshold if exit_threshold is None else exit_threshold
        hidden, pdf = self._exit_hidden(outputs, gates, step, threshold, use_weighted_exit)
        if pdf is not None:
            weights = positions(pdf)
            logits = torch.stack([self.lm_head(positions(h)) * weights[..., i].unsqueeze(-1).to(h.dtype)
                                  for i, h in enumerate(outputs)]).sum(dim=0)
        else:
            logits = self.lm_head(positions(last if hidden is None else hidden))
        cache_field = "cache" if "cache" in CausalLMOutputWithPast.__dataclass_fields__ else "past_key_values"
        return CausalLMOutputWithPast(**{"logits": logits, cache_field: cache})


def register() -> bool:
    """Make ``AutoConfig`` and the Auto model classes resolve ``model_type``
    ``ouro`` to the classes above. Returns False, changing nothing, when the
    installed transformers already has an ``ouro`` model."""
    from transformers import AutoConfig, AutoModel, AutoModelForCausalLM
    from transformers.models.auto.configuration_auto import CONFIG_MAPPING
    if MODEL_TYPE in CONFIG_MAPPING and CONFIG_MAPPING[MODEL_TYPE] is not OuroConfig:
        return False
    AutoConfig.register(MODEL_TYPE, OuroConfig, exist_ok=True)
    AutoModel.register(OuroConfig, OuroModel, exist_ok=True)
    AutoModelForCausalLM.register(OuroConfig, OuroForCausalLM, exist_ok=True)
    return True
