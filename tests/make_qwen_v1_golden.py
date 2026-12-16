"""Write the tiny Qwen v1 model and the logits the bundled Qwen v1 code gives for it.

Usage: python tests/make_qwen_v1_golden.py QWEN_V1_MODEL_FOLDER

QWEN_V1_MODEL_FOLDER is a downloaded Qwen v1 checkpoint folder (it holds
``modeling_qwen.py``, ``configuration_qwen.py``, ``qwen_generation_utils.py`` and
``cpp_kernels.py``).
Its Python runs here to make the reference: run this only on a folder you trust.
Writes ``tests/data/qwen_v1_tiny_weights.safetensors`` and
``tests/data/qwen_v1_tiny_golden.json``, which ``tests/test_hf_qwen_v1_native.py``
compares localm's own Qwen v1 classes against. ``seq_length`` is 16, so prompts of
10 to 100 tokens cover the lengths inside the window, at the window, and past it at
NTK alphas 3, 7 and 15.
"""
from __future__ import annotations

import json
import os
import random
import shutil
import sys
import tempfile
from pathlib import Path

import torch
from safetensors.torch import save_file

REPO = Path(__file__).resolve().parent.parent
DATA = REPO / "tests" / "data"

CONFIG = {
    "architectures": ["QWenLMHeadModel"],
    "model_type": "qwen",
    "auto_map": {
        "AutoConfig": "configuration_qwen.QWenConfig",
        "AutoModelForCausalLM": "modeling_qwen.QWenLMHeadModel",
    },
    "vocab_size": 64, "hidden_size": 32, "intermediate_size": 48, "kv_channels": 16,
    "num_attention_heads": 2, "num_hidden_layers": 2, "seq_length": 16,
    "max_position_embeddings": 512, "layer_norm_epsilon": 1e-6, "rotary_emb_base": 10000,
    "rotary_pct": 1.0, "no_bias": True, "scale_attn_weights": True, "use_dynamic_ntk": True,
    "use_logn_attn": True, "use_flash_attn": False, "use_cache_quantization": False,
    "use_cache_kernel": False, "softmax_in_fp32": False, "fp32": True, "bf16": False,
    "fp16": False, "tie_word_embeddings": False, "emb_dropout_prob": 0.0,
    "attn_dropout_prob": 0.0, "initializer_range": 0.02, "use_cache": True,
}
PREFILL_LENGTHS = [10, 16, 17, 40, 100]
PAD = 8
BATCH_LENGTH = 40
DECODE = [(12, 8), (20, 6)]


def _tokens(n: int, seed: int) -> list:
    rng = random.Random(seed)
    return [rng.randrange(1, 64) for _ in range(n)]


def _cases(model) -> list:
    cases = []
    for n in PREFILL_LENGTHS:
        ids = _tokens(n, 100 + n)
        with torch.no_grad():
            logits = model(input_ids=torch.tensor([ids]), use_cache=False).logits.float()
        cases.append({"name": f"prefill-{n}", "input_ids": ids, "logits": logits.tolist()})
    rows = [[0] * PAD + _tokens(BATCH_LENGTH - PAD, 7), _tokens(BATCH_LENGTH, 8)]
    mask = [[0] * PAD + [1] * (BATCH_LENGTH - PAD), [1] * BATCH_LENGTH]
    with torch.no_grad():
        logits = model(input_ids=torch.tensor(rows), attention_mask=torch.tensor(mask),
                       use_cache=False).logits.float()
    cases.append({"name": "padded-batch", "input_ids": rows, "attention_mask": mask,
                  "logits": logits.tolist()})
    for prompt_len, new in DECODE:
        ids = _tokens(prompt_len, 200 + prompt_len)
        with torch.no_grad():
            out = model(input_ids=torch.tensor([ids]), use_cache=True)
            steps, fed = [], []
            past = out.past_key_values
            token = int(out.logits[0, -1].argmax())
            for _ in range(new):
                fed.append(token)
                out = model(input_ids=torch.tensor([[token]]), past_key_values=past,
                            use_cache=True)
                past = out.past_key_values
                steps.append(out.logits.float()[0, -1].tolist())
                token = int(out.logits[0, -1].argmax())
        cases.append({"name": f"cached-decode-{prompt_len}+{new}", "input_ids": ids,
                      "fed": fed, "logits": steps})
    return cases


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    source = Path(sys.argv[1])
    with tempfile.TemporaryDirectory() as tmp:
        os.environ["HF_MODULES_CACHE"] = str(Path(tmp) / "modules")
        from transformers import AutoConfig, AutoModelForCausalLM

        folder = Path(tmp) / "model"
        folder.mkdir()
        for name in ("modeling_qwen.py", "configuration_qwen.py", "qwen_generation_utils.py",
                     "cpp_kernels.py"):
            shutil.copy2(source / name, folder / name)
        (folder / "config.json").write_text(json.dumps(CONFIG))
        config = AutoConfig.from_pretrained(str(folder), trust_remote_code=True)
        torch.manual_seed(1234)
        model = AutoModelForCausalLM.from_config(config, trust_remote_code=True,
                                                 torch_dtype=torch.float32)
        type(model.transformer).get_head_mask = lambda self, head_mask, n, *a, **k: [None] * n
        with torch.no_grad():
            for block in model.transformer.h:
                width = CONFIG["hidden_size"]
                block.attn.c_attn.weight[:2 * width] *= 6.0
        model.eval()
        cases = _cases(model)
        DATA.mkdir(exist_ok=True)
        weights = {k: v.detach().clone().contiguous() for k, v in model.state_dict().items()}
        save_file(weights, str(DATA / "qwen_v1_tiny_weights.safetensors"))
    (DATA / "qwen_v1_tiny_golden.json").write_text(
        json.dumps({"config": CONFIG, "cases": cases}, separators=(",", ":")))
    print(f"wrote {len(cases)} cases and {len(weights)} tensors to {DATA}")


if __name__ == "__main__":
    main()
