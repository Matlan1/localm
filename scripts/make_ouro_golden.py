"""Write the tiny Ouro model and the logits the bundled Ouro code gives for it.

Usage: python scripts/make_ouro_golden.py OURO_MODEL_FOLDER

OURO_MODEL_FOLDER is a downloaded Ouro checkpoint folder (it holds
``modeling_ouro.py`` and ``configuration_ouro.py``). Its Python runs here, on
purpose, to make the reference: run this only on a folder you trust. Writes
``tests/data/ouro_tiny_weights.safetensors`` and ``tests/data/ouro_tiny_golden.json``,
which ``tests/test_hf_ouro_native.py`` compares localm's own Ouro classes against.
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

import torch
from safetensors.torch import save_file

REPO = Path(__file__).resolve().parent.parent
DATA = REPO / "tests" / "data"

CONFIG = {
    "architectures": ["OuroForCausalLM"],
    "model_type": "ouro",
    "auto_map": {
        "AutoConfig": "configuration_ouro.OuroConfig",
        "AutoModel": "modeling_ouro.OuroModel",
        "AutoModelForCausalLM": "modeling_ouro.OuroForCausalLM",
    },
    "vocab_size": 64, "hidden_size": 32, "intermediate_size": 48, "num_hidden_layers": 2,
    "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 8, "hidden_act": "silu",
    "max_position_embeddings": 128, "rms_norm_eps": 1e-6, "rope_theta": 10000.0,
    "rope_scaling": None, "use_sliding_window": False, "sliding_window": None,
    "total_ut_steps": 3, "early_exit_threshold": 1.0, "tie_word_embeddings": False,
    "use_cache": True, "attention_dropout": 0.0,
}
THRESHOLDS = [1.0, 0.9, 0.5]
PROMPT = [3, 17, 5, 41, 9]
BATCH = [[0, 0, 7, 21, 4], [8, 2, 33, 12, 6]]
BATCH_MASK = [[0, 0, 1, 1, 1], [1, 1, 1, 1, 1]]


def _logits(model, **kwargs) -> list:
    with torch.no_grad():
        out = model(**kwargs)
    return out.logits.float().tolist()


def _cases(model, dtype_name: str) -> list:
    cases = []
    ids = torch.tensor([PROMPT])
    batch = torch.tensor(BATCH)
    mask = torch.tensor(BATCH_MASK)
    for threshold in THRESHOLDS:
        model.early_exit_threshold = threshold
        label = f"{dtype_name}-threshold-{threshold}"
        cases.append({"name": f"{label}-prefill", "threshold": threshold,
                      "input_ids": PROMPT, "logits": _logits(model, input_ids=ids,
                                                             use_cache=False)})
        cases.append({"name": f"{label}-padded-batch", "threshold": threshold,
                      "input_ids": BATCH, "attention_mask": BATCH_MASK,
                      "logits": _logits(model, input_ids=batch, attention_mask=mask,
                                        use_cache=False)})
        first = model(input_ids=ids[:, :4], use_cache=True)
        step = _logits(model, input_ids=ids[:, 4:], past_key_values=first.past_key_values,
                       use_cache=True)
        cases.append({"name": f"{label}-cached-decode", "threshold": threshold,
                      "input_ids": PROMPT, "split": 4, "logits": step})
    return cases


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    source = Path(sys.argv[1])
    with tempfile.TemporaryDirectory() as tmp:
        os.environ["HF_MODULES_CACHE"] = str(Path(tmp) / "modules")
        from transformers import AutoConfig, AutoModelForCausalLM

        from localm.inference.backends import _hf_remote_compat

        folder = Path(tmp) / "model"
        folder.mkdir()
        for name in ("modeling_ouro.py", "configuration_ouro.py"):
            shutil.copy2(source / name, folder / name)
        (folder / "config.json").write_text(json.dumps(CONFIG))
        compat = _hf_remote_compat.for_model(str(folder), True)
        config = compat.config(__import__("transformers")) or AutoConfig.from_pretrained(
            str(folder), trust_remote_code=True)
        torch.manual_seed(1234)
        with compat.loading():
            model = AutoModelForCausalLM.from_config(config, trust_remote_code=True)
        compat.after_load(model)
        gate = model.model.early_exit_gate
        torch.nn.init.normal_(gate.weight, std=2.0)
        torch.nn.init.normal_(gate.bias, std=1.0)
        model.eval()
        cases = _cases(model, "float32")
        DATA.mkdir(exist_ok=True)
        weights = {k: v.detach().clone().contiguous() for k, v in model.state_dict().items()}
        save_file(weights, str(DATA / "ouro_tiny_weights.safetensors"))
        model.to(torch.bfloat16)
        cases += _cases(model, "bfloat16")
    (DATA / "ouro_tiny_golden.json").write_text(
        json.dumps({"config": CONFIG, "cases": cases}, separators=(",", ":")))
    print(f"wrote {len(cases)} cases and {len(weights)} tensors to {DATA}")


if __name__ == "__main__":
    main()
