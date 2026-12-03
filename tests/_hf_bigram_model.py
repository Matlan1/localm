# SPDX-License-Identifier: AGPL-3.0-or-later
"""A tiny Hugging Face causal LM that writes a fixed text: each token is
followed by the token the *chain* names for it, under greedy decoding.

Built offline from the real transformers classes (a one-layer Llama whose
layers add nothing, so the logits depend only on the last token) and a
word-level tokenizer, so the HF backend runs on it for real, the model's own
chat template and special tokens included."""

from __future__ import annotations

from pathlib import Path

LLAMA3_TEMPLATE = (
    "{{ bos_token }}{% for m in messages %}<|start_header_id|>{{ m['role'] }}"
    "<|end_header_id|>\n\n{{ m['content'] }}<|eot_id|>{% endfor %}"
    "{% if add_generation_prompt %}<|start_header_id|>assistant<|end_header_id|>\n\n"
    "{% endif %}")
LLAMA3_SPECIALS = ("<|begin_of_text|>", "<|eot_id|>", "<|eom_id|>",
                   "<|start_header_id|>", "<|end_header_id|>", "<|python_tag|>")


def build(folder: Path, words: list[str], specials: tuple[str, ...], chain: dict[str, str], *,
          template: str, bos: str, eos: str, fuse: bool = False) -> Path:
    """Save the model to *folder*. *words* and *specials* make the vocabulary
    (``<unk>`` first); *chain* maps a token to the token written after it.
    *eos* is the model's only end-of-sequence token. With *fuse* the tokens
    decode without spaces between them."""
    import torch
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers
    from transformers import GenerationConfig, LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

    vocab_list = ["<unk>", *words, *specials]
    vocab = {w: i for i, w in enumerate(vocab_list)}
    tok = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    if fuse:
        tok.decoder = decoders.Fuse()
    fast = PreTrainedTokenizerFast(tokenizer_object=tok, unk_token="<unk>", bos_token=bos,
                                   eos_token=eos, pad_token="<unk>",
                                   additional_special_tokens=[s for s in specials
                                                              if s not in (bos, eos)])
    fast.chat_template = template
    hidden = max(64, ((len(vocab_list) + 63) // 64) * 64)
    cfg = LlamaConfig(vocab_size=len(vocab_list), hidden_size=hidden, intermediate_size=16,
                      num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=2,
                      max_position_embeddings=4096, tie_word_embeddings=False,
                      bos_token_id=vocab[bos], eos_token_id=vocab[eos], pad_token_id=0)
    model = LlamaForCausalLM(cfg).eval()
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "norm" not in name:
                param.zero_()
        for i in range(len(vocab_list)):
            model.model.embed_tokens.weight[i, i] = 1.0
        for src, dst in chain.items():
            model.lm_head.weight[vocab[dst], vocab[src]] = 10.0
    folder.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(folder)
    GenerationConfig(bos_token_id=vocab[bos], eos_token_id=vocab[eos],
                     pad_token_id=0).save_pretrained(folder)
    fast.save_pretrained(folder)
    return folder


def build_llama3(folder: Path) -> Path:
    """A Llama 3 style model (role headers and ``<|eot_id|>`` single special
    tokens, ``<|eot_id|>`` its only end-of-sequence token, as the Llama 3.0
    checkpoints ship) that answers "Hello world" and then writes a user turn:
    ``<|start_header_id|>user<|end_header_id|>`` and the answer again, without
    end."""
    chain = {"<|end_header_id|>": "Hello", "Hello": "world", "world": "<|start_header_id|>",
             "<|start_header_id|>": "user", "user": "<|end_header_id|>"}
    return build(folder, ["Hello", "world", "user", "assistant", "hi"], LLAMA3_SPECIALS, chain,
                 template=LLAMA3_TEMPLATE, bos="<|begin_of_text|>", eos="<|eot_id|>")


CHATML_TEMPLATE = (
    "{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n"
    "{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}")
CALL_HEAD = '{"name": "write_file", "arguments": {"path": "a.txt", "content": "'


def build_chatml_call(folder: Path, *, special: bool = True) -> Path:
    """A ChatML model that answers with a write_file call and, inside its
    content string, starts a made-up user turn, then closes the call and ends
    its turn. With *special* the turn opens with the ``<|im_start|>`` special
    token, as a real ChatML model writes it; else with that text as two
    ordinary tokens."""
    opener = {"hello": "<|im_start|>", "<|im_start|>": "user\n"} if special else {
        "hello": "<|im_", "<|im_": "start|>", "start|>": "user\n"}
    chain = {"assistant": "<tool_call>", "<tool_call>": CALL_HEAD, CALL_HEAD: "hello",
             **opener, "user\n": 'thanks"}}',
             'thanks"}}': "</tool_call>", "</tool_call>": "<|im_end|>"}
    return build(folder, ["assistant", "<tool_call>", CALL_HEAD, "hello", "<|im_", "start|>",
                          "user\n", 'thanks"}}', "</tool_call>"],
                 ("<|im_start|>", "<|im_end|>"), chain, template=CHATML_TEMPLATE,
                 bos="<|im_start|>", eos="<|im_end|>", fuse=True)


MISTRAL_V1_TEMPLATE =("{{ bos_token }}{% for m in messages %}[INST] {{ m['content'] }} "
                       "[/INST]{% endfor %}")


def build_text_stop(folder: Path) -> Path:
    """A model whose template writes ``[/INST]`` as plain text (several tokens)
    that answers "Done." and then writes ``[/INST]`` and more, without end."""
    chain = {"]": "Done", "Done": ".", ".": "[/", "[/": "INST]", "INST]": " fake", " fake": "]"}
    return build(folder, ["[", "]", "INST", "hi", "Done", ".", "[/", "INST]", " fake"],
                 ("<s>", "</s>"), chain, template=MISTRAL_V1_TEMPLATE, bos="<s>", eos="</s>",
                 fuse=True)
