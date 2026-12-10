# Qwen 4 chat template

`tokenizer-compat/chat_template.jinja` from Qwen's Qwen4-35B-A3B model repository on Hugging Face, licensed
under the Apache License 2.0, (c) Alibaba Cloud:

| File | Repository | Revision |
|---|---|---|
| `Qwen4-35B-A3B.jinja` | Qwen/Qwen4-35B-A3B | c93e56b88723 (2026-12-08) |

Unmodified. The template embedded in unsloth/Qwen4-35B-A3B-GGUF renders the same text for every case below;
the two differ only in where the `generation` blocks (the assistant training mask) start.

`expected.json` holds the template's output for each conversation in its `cases`, rendered with Jinja2 the
way Hugging Face transformers renders chat templates (sandboxed environment, `trim_blocks`, `lstrip_blocks`,
`raise_exception`, a `generation` tag that renders its body, `add_generation_prompt` true). `thinking` false
renders with `enable_thinking` false; `null` passes no thinking setting. `pairs` is the same conversation as
the `(role, text)` pairs localm renders, an assistant message's `reasoning_content` written in front of its
text as `<think>REASONING</think>`.
