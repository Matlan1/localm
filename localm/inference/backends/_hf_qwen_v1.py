# SPDX-License-Identifier: AGPL-3.0-or-later
"""Qwen v1 (``model_type`` ``qwen``, the original Qwen-1.8B/7B/14B/72B) on localm's own code.

transformers has no ``qwen`` model, so a checkpoint normally runs through the
Python bundled in its folder, which localm runs only when the owner turns on
``hf_trust_remote_code``. :func:`register` adds these classes to the Auto mappings
instead, so the checkpoint loads without running anything from its folder.
Checkpoint key names are those of the bundled code. The tokenizer (:class:`QWenTokenizer`)
reads the folder's ``qwen.tiktoken`` file. Runs in the HF worker process; nothing here is
imported by the parent.

What the model does that a plain decoder does not, past ``seq_length`` tokens:

* Dynamic NTK scaling. On a forward that starts a sequence (no cache), the rotary
  base becomes ``base * alpha ** (dim / (dim - 2))`` with
  ``alpha = max(2 ** ceil(log2(length / seq_length) + 1) - 1, 1)``, where ``length``
  is the number of tokens of that forward (per row from the attention mask when
  one is given). Later forwards that continue the sequence reuse the alphas of the
  forward that started it; keys already in the cache keep the rotation they got.
* Log-n attention scaling. When the keys of a forward outnumber ``seq_length``,
  each query at (1-based) position ``p > seq_length`` is multiplied by
  ``log(p) / log(seq_length)``.

Both are exact ports of the bundled code; the cache object carries the alphas so
two sequences never share them.
"""
from __future__ import annotations

import base64
import math
import os
import unicodedata
from typing import Any, Collection, Literal, Optional, Union, cast

import torch
import torch.nn.functional as F
from torch import nn
from transformers import GenerationMixin, PretrainedConfig, PreTrainedModel, PreTrainedTokenizer
from transformers.cache_utils import Cache
from transformers.modeling_outputs import CausalLMOutputWithPast

MODEL_TYPE = "qwen"


class QwenV1Config(PretrainedConfig):
    """Settings of a Qwen v1 checkpoint, named as in its ``config.json``."""

    model_type = MODEL_TYPE
    keys_to_ignore_at_inference = ["past_key_values"]

    def __init__(self, vocab_size=151936, hidden_size=4096, num_hidden_layers=32,
                 num_attention_heads=32, emb_dropout_prob=0.0, attn_dropout_prob=0.0,
                 layer_norm_epsilon=1e-6, initializer_range=0.02, max_position_embeddings=8192,
                 scale_attn_weights=True, use_cache=True, kv_channels=128, rotary_pct=1.0,
                 rotary_emb_base=10000, use_dynamic_ntk=True, use_logn_attn=True,
                 intermediate_size=22016, no_bias=True, tie_word_embeddings=False,
                 use_cache_quantization=False, softmax_in_fp32=False, seq_length=None,
                 **kwargs):
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.emb_dropout_prob = emb_dropout_prob
        self.attn_dropout_prob = attn_dropout_prob
        self.layer_norm_epsilon = layer_norm_epsilon
        self.initializer_range = initializer_range
        self.scale_attn_weights = scale_attn_weights
        self.use_cache = use_cache
        self.max_position_embeddings = max_position_embeddings
        self.kv_channels = kv_channels
        self.rotary_pct = rotary_pct
        self.rotary_emb_base = rotary_emb_base
        self.use_dynamic_ntk = use_dynamic_ntk
        self.use_logn_attn = use_logn_attn
        self.no_bias = no_bias
        self.use_cache_quantization = use_cache_quantization
        self.softmax_in_fp32 = softmax_in_fp32
        self.seq_length = seq_length
        kwargs["tie_word_embeddings"] = tie_word_embeddings
        super().__init__(**kwargs)
        if not isinstance(seq_length, int) or seq_length < 2:
            raise ValueError("Qwen v1 config.json has no usable seq_length")
        if use_cache_quantization:
            raise ValueError("Qwen v1 use_cache_quantization is not supported")
        if kv_channels * num_attention_heads != hidden_size:
            raise ValueError("Qwen v1 kv_channels * num_attention_heads must equal hidden_size")
        if rotary_pct != 1.0 and not 0 < rotary_pct < 1:
            raise ValueError("Qwen v1 rotary_pct must be in (0, 1]")


def ntk_alpha(length: int, seq_length: int) -> int:
    """The NTK alpha of a forward over *length* tokens of a model trained on
    *seq_length*: 1 up to *seq_length*, then 3, 7, 15, ... as the length doubles."""
    return max(2 ** math.ceil(math.log(length / seq_length, 2) + 1) - 1, 1)


class QwenV1Cache(Cache):
    """Keys and values of every layer, laid out ``(batch, tokens, heads, head_dim)``
    with the rotation of the forward that stored them, plus the NTK alphas of the
    forward that started the sequence."""

    def __init__(self) -> None:
        self.layers: list = []
        self.keys: list = []
        self.values: list = []
        self.alphas: list = [1]

    def update(self, key_states, value_states, layer_idx, cache_kwargs=None):
        while len(self.keys) <= layer_idx:
            self.keys.append(None)
            self.values.append(None)
        if self.keys[layer_idx] is None:
            self.keys[layer_idx], self.values[layer_idx] = key_states, value_states
        else:
            self.keys[layer_idx] = torch.cat([self.keys[layer_idx], key_states], dim=1)
            self.values[layer_idx] = torch.cat([self.values[layer_idx], value_states], dim=1)
        return self.keys[layer_idx], self.values[layer_idx]

    def get_seq_length(self, layer_idx: Optional[int] = 0) -> int:
        layer_idx = layer_idx or 0
        if layer_idx >= len(self.keys) or self.keys[layer_idx] is None:
            return 0
        return self.keys[layer_idx].shape[1]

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
        if len(self.alphas) > 1:
            self.alphas = [self.alphas[int(i)] for i in beam_idx.tolist()]

    @property
    def is_compileable(self) -> bool:
        return False


class QwenV1RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        normed = x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps)
        return normed.type_as(x) * self.weight


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


def _apply_rotary(t: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotate the first ``cos.shape[-1]`` channels of *t* ``(batch, tokens, heads, dim)``;
    *cos* and *sin* are ``(1, tokens, 1, rotary_dim)``."""
    rot = cos.shape[-1]
    t_float = t.float()
    t_rot, t_pass = t_float[..., :rot], t_float[..., rot:]
    t_rot = t_rot * cos + _rotate_half(t_rot) * sin
    return torch.cat((t_rot, t_pass), dim=-1).type_as(t)


class QwenV1Attention(nn.Module):
    def __init__(self, config: QwenV1Config):
        super().__init__()
        self.seq_length = cast(int, config.seq_length)
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.head_dim = config.hidden_size // config.num_attention_heads
        self.use_logn_attn = config.use_logn_attn
        self.c_attn = nn.Linear(config.hidden_size, 3 * config.hidden_size)
        self.c_proj = nn.Linear(config.hidden_size, config.hidden_size, bias=not config.no_bias)

    def forward(self, x, rotary, cache: Optional[QwenV1Cache], layer_idx: int, mask):
        batch, q_len, _ = x.shape
        query, key, value = self.c_attn(x).split(self.hidden_size, dim=2)
        query = query.view(batch, q_len, self.num_heads, self.head_dim)
        key = key.view(batch, q_len, self.num_heads, self.head_dim)
        value = value.view(batch, q_len, self.num_heads, self.head_dim)
        query, key = self._rotate(query, key, rotary)
        if cache is not None:
            key, value = cache.update(key, value, layer_idx)
        key_len = key.shape[1]
        if key_len > self.seq_length and self.use_logn_attn and not self.training:
            positions = torch.arange(key_len - q_len + 1, key_len + 1, dtype=torch.float64)
            scale = torch.where(positions > self.seq_length,
                                torch.log(positions) / math.log(self.seq_length),
                                torch.ones_like(positions))
            query = query * scale.to(device=query.device, dtype=torch.float32).type_as(
                query)[None, :, None, None]
        out = F.scaled_dot_product_attention(
            query.permute(0, 2, 1, 3), key.permute(0, 2, 1, 3), value.permute(0, 2, 1, 3),
            attn_mask=mask).transpose(1, 2)
        return self.c_proj(out.reshape(batch, q_len, self.hidden_size))

    @staticmethod
    def _rotate(query, key, rotary):
        cur = query.shape[1]
        if len(rotary) == 1:
            cos, sin = rotary[0]
            cos, sin = cos[:, -cur:], sin[:, -cur:]
            return _apply_rotary(query, cos, sin), _apply_rotary(key, cos, sin)
        queries, keys = [], []
        for row, (cos, sin) in enumerate(rotary):
            cos, sin = cos[:, -cur:], sin[:, -cur:]
            queries.append(_apply_rotary(query[row:row + 1], cos, sin))
            keys.append(_apply_rotary(key[row:row + 1], cos, sin))
        return torch.cat(queries, dim=0), torch.cat(keys, dim=0)


class QwenV1MLP(nn.Module):
    def __init__(self, config: QwenV1Config):
        super().__init__()
        bias = not config.no_bias
        half = config.intermediate_size // 2
        self.w1 = nn.Linear(config.hidden_size, half, bias=bias)
        self.w2 = nn.Linear(config.hidden_size, half, bias=bias)
        self.c_proj = nn.Linear(half, config.hidden_size, bias=bias)

    def forward(self, x):
        return self.c_proj(self.w1(x) * F.silu(self.w2(x)))


class QwenV1Block(nn.Module):
    def __init__(self, config: QwenV1Config):
        super().__init__()
        self.ln_1 = QwenV1RMSNorm(config.hidden_size, config.layer_norm_epsilon)
        self.attn = QwenV1Attention(config)
        self.ln_2 = QwenV1RMSNorm(config.hidden_size, config.layer_norm_epsilon)
        self.mlp = QwenV1MLP(config)

    def forward(self, x, rotary, cache, layer_idx, mask):
        x = x + self.attn(self.ln_1(x), rotary, cache, layer_idx, mask)
        return x + self.mlp(self.ln_2(x))


class QwenV1PreTrainedModel(PreTrainedModel):
    config_class = QwenV1Config
    base_model_prefix = "transformer"
    _no_split_modules = ["QwenV1Block"]
    _supports_sdpa = True

    def _init_weights(self, module):
        std = getattr(self.config, "initializer_range", 0.02)
        if isinstance(module, nn.Linear):
            module.weight.data.normal_(mean=0.0, std=std)
            if module.bias is not None:
                module.bias.data.zero_()
        elif isinstance(module, nn.Embedding):
            module.weight.data.normal_(mean=0.0, std=std)


class QwenV1Model(QwenV1PreTrainedModel):
    def __init__(self, config: QwenV1Config):
        super().__init__(config)
        self.wte = nn.Embedding(config.vocab_size, config.hidden_size)
        self.drop = nn.Dropout(config.emb_dropout_prob)
        self.h = nn.ModuleList([QwenV1Block(config) for _ in range(config.num_hidden_layers)])
        self.ln_f = QwenV1RMSNorm(config.hidden_size, config.layer_norm_epsilon)
        self.rotary_dim = (config.kv_channels if config.rotary_pct == 1.0
                           else int(config.kv_channels * config.rotary_pct))
        self.post_init()

    def get_input_embeddings(self):
        return self.wte

    def set_input_embeddings(self, value):
        self.wte = value

    def _rotary(self, length: int, alpha: float, device) -> tuple:
        """``cos`` and ``sin`` ``(1, length, 1, rotary_dim)`` at NTK *alpha*, computed on
        use so a model built on the meta device by ``from_pretrained`` has the same
        values as one built directly."""
        dim = self.rotary_dim
        base = self.config.rotary_emb_base * alpha ** (dim / (dim - 2))
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2, device=device).float() / dim))
        freqs = torch.outer(torch.arange(length, device=device).type_as(inv_freq), inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)[None, :, None, :]
        return emb.cos(), emb.sin()

    def _alphas(self, key_len: int, new_len: int, attention_mask, cache) -> list:
        if not self.config.use_dynamic_ntk or self.training:
            return [1.0]
        if key_len != new_len:
            return list(cache.alphas) if cache is not None else [1.0]
        seq = self.config.seq_length
        if attention_mask is not None and key_len > seq:
            lengths = attention_mask.to(torch.int64).sum(dim=-1).tolist()
            return [ntk_alpha(int(n), seq) for n in lengths]
        return [ntk_alpha(key_len, seq)]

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

    def forward(self, input_ids=None, attention_mask=None, past_key_values=None,
                inputs_embeds=None, use_cache=None, **_ignored):
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")
        x = self.wte(input_ids) if inputs_embeds is None else inputs_embeds
        use_cache = self.config.use_cache if use_cache is None else use_cache
        cache = past_key_values if isinstance(past_key_values, QwenV1Cache) else None
        if use_cache and cache is None:
            cache = QwenV1Cache()
        past = cache.get_seq_length() if cache is not None else 0
        q_len = x.shape[1]
        alphas = self._alphas(past + q_len, q_len, attention_mask, cache)
        if cache is not None:
            cache.alphas = alphas
        rotary = [self._rotary(past + q_len, alpha, x.device) for alpha in alphas]
        mask = self._mask(attention_mask, q_len, past, x.dtype, x.device)
        x = self.drop(x)
        for index, block in enumerate(self.h):
            x = block(x, rotary, cache if use_cache else _Unstored(cache), index, mask)
        return self.ln_f(x), (cache if use_cache else None)


class _Unstored:
    """Gives a layer the keys already cached without storing the forward's own."""

    def __init__(self, cache: Optional[QwenV1Cache]):
        self._cache = cache

    def update(self, key_states, value_states, layer_idx, cache_kwargs=None):
        if self._cache is None or layer_idx >= len(self._cache.keys) \
                or self._cache.keys[layer_idx] is None:
            return key_states, value_states
        return (torch.cat([self._cache.keys[layer_idx], key_states], dim=1),
                torch.cat([self._cache.values[layer_idx], value_states], dim=1))


class QwenV1ForCausalLM(QwenV1PreTrainedModel, GenerationMixin):
    _tied_weights_keys = {"lm_head.weight": "transformer.wte.weight"}

    def __init__(self, config: QwenV1Config):
        super().__init__(config)
        self.transformer = QwenV1Model(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.post_init()

    @classmethod
    def _supports_default_dynamic_cache(cls) -> bool:
        return False

    def get_output_embeddings(self):
        return self.lm_head

    def set_output_embeddings(self, new_embeddings):
        self.lm_head = new_embeddings

    def forward(self, input_ids=None, attention_mask=None, past_key_values=None,
                inputs_embeds=None, use_cache=None, logits_to_keep=0, **kwargs):
        if kwargs.get("labels") is not None:
            raise ValueError("training is not supported")
        if past_key_values is None:
            past_key_values = kwargs.get("cache")
        hidden, cache = self.transformer(
            input_ids=input_ids, attention_mask=attention_mask,
            past_key_values=past_key_values, inputs_embeds=inputs_embeds, use_cache=use_cache)
        keep = (slice(-logits_to_keep, None) if isinstance(logits_to_keep, int)
                else logits_to_keep)
        logits = self.lm_head(hidden[:, keep, :])
        cache_field = ("cache" if "cache" in CausalLMOutputWithPast.__dataclass_fields__
                       else "past_key_values")
        return CausalLMOutputWithPast(**{"logits": logits, cache_field: cache})


VOCAB_FILES_NAMES = {"vocab_file": "qwen.tiktoken"}
PAT_STR = (r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*"
           r"|\s*[\r\n]+|\s+(?!\S)|\s+")
ENDOFTEXT = "<|endoftext|>"
IMSTART = "<|im_start|>"
IMEND = "<|im_end|>"
SPECIAL_START_ID = 151643
SPECIAL_TOKENS = tuple(enumerate(
    (ENDOFTEXT, IMSTART, IMEND) + tuple(f"<|extra_{i}|>" for i in range(205)),
    start=SPECIAL_START_ID))
SPECIAL_TOKENS_SET = frozenset(token for _, token in SPECIAL_TOKENS)
CHATML_TEMPLATE = (
    "{% if messages[0]['role'] != 'system' %}"
    "{{ '<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n' }}{% endif %}"
    "{% for message in messages %}"
    "{{ '<|im_start|>' + message['role'] + '\n' + message['content'] + '<|im_end|>\n' }}"
    "{% endfor %}"
    "{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}")


def load_tiktoken_bpe(path: str) -> dict:
    """The ranks of a ``qwen.tiktoken`` file: one ``base64(token) rank`` per line."""
    with open(path, "rb") as f:
        lines = [line.split() for line in f.read().splitlines() if line]
    return {base64.b64decode(token): int(rank) for token, rank in lines}


class QWenTokenizer(PreTrainedTokenizer):
    """The byte-level BPE of Qwen v1: ``tiktoken`` over a ``qwen.tiktoken`` file with
    the Qwen split pattern. The 208 special tokens (``<|endoftext|>``, ``<|im_start|>``,
    ``<|im_end|>`` and ``<|extra_0|>`` to ``<|extra_204|>``) take the ids from 151643
    and are recognised inside ordinary text. A folder whose ``tokenizer_config.json``
    has no ``chat_template`` gets the ChatML template Qwen v1 chat models use.

    The class is named ``QWenTokenizer``, the ``tokenizer_class`` that Qwen v1 folders
    declare, so ``AutoTokenizer`` resolves that name to this class without trust."""

    vocab_files_names = VOCAB_FILES_NAMES
    model_input_names = ["input_ids", "attention_mask"]

    def __init__(self, vocab_file, errors="replace", extra_vocab_file=None, **kwargs):
        try:
            import tiktoken
        except ImportError as e:
            raise ImportError("The Qwen v1 tokenizer needs tiktoken: run setup again with "
                              "the Hugging Face option") from e
        self.errors = errors
        self.mergeable_ranks = load_tiktoken_bpe(vocab_file)
        self.special_tokens = {token: index for index, token in SPECIAL_TOKENS}
        if extra_vocab_file is not None:
            used = set(self.mergeable_ranks.values()) | set(self.special_tokens.values())
            for token, index in load_tiktoken_bpe(extra_vocab_file).items():
                if token not in self.mergeable_ranks and index not in used:
                    self.mergeable_ranks[token] = index
        if len(set(self.mergeable_ranks.values())) != len(self.mergeable_ranks):
            raise ValueError(f"{os.path.basename(vocab_file)} gives two tokens one rank")
        self._encoding = tiktoken.Encoding(
            "Qwen", pat_str=PAT_STR, mergeable_ranks=self.mergeable_ranks,
            special_tokens=self.special_tokens)
        if len(self.mergeable_ranks) + len(self.special_tokens) != self._encoding.n_vocab:
            raise ValueError(f"{os.path.basename(vocab_file)} does not number its tokens "
                             "from 0 without gaps")
        self.decoder = {v: k for k, v in self.mergeable_ranks.items()}
        self.decoder.update({v: k for k, v in self.special_tokens.items()})
        self.eod_id = self._encoding.eot_token
        self.im_start_id = self.special_tokens[IMSTART]
        self.im_end_id = self.special_tokens[IMEND]
        if kwargs.get("chat_template") is None:
            kwargs["chat_template"] = CHATML_TEMPLATE
        super().__init__(**kwargs)

    def __len__(self) -> int:
        return self._encoding.n_vocab

    @property
    def vocab_size(self) -> int:
        return self._encoding.n_vocab

    def get_vocab(self) -> dict:
        return self.mergeable_ranks

    def convert_tokens_to_ids(self, tokens) -> Any:
        if isinstance(tokens, (str, bytes)):
            return self._id_of(tokens)
        return [self._id_of(token) for token in tokens]

    def _id_of(self, token):
        if token in self.special_tokens:
            return self.special_tokens[token]
        return self.mergeable_ranks.get(token)

    def _add_tokens(self, new_tokens, special_tokens: bool = False) -> int:
        if not special_tokens and new_tokens:
            raise ValueError("Adding regular tokens is not supported")
        for token in new_tokens:
            surface = getattr(token, "content", token)
            if surface not in SPECIAL_TOKENS_SET:
                raise ValueError("Adding unknown special tokens is not supported")
        return 0

    def save_vocabulary(self, save_directory: str, filename_prefix: Optional[str] = None) -> tuple[str]:
        prefix = f"{filename_prefix}-" if filename_prefix else ""
        path = os.path.join(save_directory, prefix + "qwen.tiktoken")
        with open(path, "w", encoding="utf8") as out:
            for token, rank in self.mergeable_ranks.items():
                out.write(base64.b64encode(token).decode("utf8") + " " + str(rank) + "\n")
        return (path,)

    def tokenize(self, text: str, allowed_special: Union[set, Literal["all"]] = "all",
                 disallowed_special: Union[Collection, str] = (), **kwargs) -> list:
        text = unicodedata.normalize("NFC", text)
        return [self.decoder[t] for t in self._encoding.encode(
            text, allowed_special=allowed_special, disallowed_special=disallowed_special)]

    def convert_tokens_to_string(self, tokens) -> str:
        text, pending = "", b""
        for token in tokens:
            if isinstance(token, str):
                if pending:
                    text += pending.decode("utf-8", errors=self.errors)
                    pending = b""
                text += token
            elif isinstance(token, bytes):
                pending += token
            else:
                raise TypeError("token should only be of type bytes or str")
        if pending:
            text += pending.decode("utf-8", errors=self.errors)
        return text

    def _convert_id_to_token(self, index: int):
        if index in self.decoder:
            return self.decoder[index]
        raise ValueError("unknown ids")

    def _convert_token_to_id(self, token):
        if token in self.special_tokens:
            return self.special_tokens[token]
        if token in self.mergeable_ranks:
            return self.mergeable_ranks[token]
        raise ValueError("unknown token")

    def _tokenize(self, text: str, **kwargs):
        raise NotImplementedError

    def _decode(self, token_ids, skip_special_tokens: bool = False,
                clean_up_tokenization_spaces: Optional[bool] = None, **kwargs) -> str:
        if isinstance(token_ids, int):
            token_ids = [token_ids]
        if skip_special_tokens:
            token_ids = [i for i in token_ids if i < self.eod_id]
        return self._encoding.decode(token_ids, errors=kwargs.get("errors") or self.errors)


def register() -> bool:
    """Make ``AutoConfig`` and the Auto model classes resolve ``model_type``
    ``qwen`` to the classes above. Returns False, changing nothing, when the
    installed transformers already has a ``qwen`` model."""
    from transformers import AutoConfig, AutoModel, AutoModelForCausalLM, AutoTokenizer
    from transformers.models.auto.configuration_auto import CONFIG_MAPPING
    if MODEL_TYPE in CONFIG_MAPPING and CONFIG_MAPPING[MODEL_TYPE] is not QwenV1Config:
        return False
    AutoConfig.register(MODEL_TYPE, QwenV1Config, exist_ok=True)
    AutoTokenizer.register(QwenV1Config, slow_tokenizer_class=QWenTokenizer, exist_ok=True)
    AutoModel.register(QwenV1Config, QwenV1Model, exist_ok=True)
    AutoModelForCausalLM.register(QwenV1Config, QwenV1ForCausalLM, exist_ok=True)
    return True
