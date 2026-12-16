"""A Kimi-Linear model folder loads and generates on the classes of transformers, with the
custom code setting off or on, and the folder's own code never runs."""
from __future__ import annotations

import json

import pytest

torch = pytest.importorskip("torch")
tr = pytest.importorskip("transformers")
if not hasattr(tr, "KimiLinearConfig"):
    pytest.skip("this transformers has no Kimi-Linear classes", allow_module_level=True)

from localm.inference.backends import hf as hf_backend  # noqa: E402

TRAP = "raise AssertionError('the code of the model folder ran')\n"


def _config():
    return tr.KimiLinearConfig(
        vocab_size=128, hidden_size=64, intermediate_size=96, moe_intermediate_size=32, num_hidden_layers=4,
        num_attention_heads=4, num_key_value_heads=4, head_dim=16, kv_lora_rank=16, qk_nope_head_dim=16,
        qk_rope_head_dim=8, v_head_dim=16, num_experts=4, num_experts_per_token=2, num_shared_experts=1,
        first_k_dense_replace=1, bos_token_id=1, eos_token_id=2, pad_token_id=0,
        linear_attn_config={"full_attn_layers": [3], "kda_layers": [1, 2, 4], "head_dim": 16, "num_heads": 4,
                            "short_conv_kernel_size": 4})


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    folder = tmp_path_factory.mktemp("kimi")
    torch.manual_seed(0)
    model = tr.KimiLinearForCausalLM(_config()).eval()
    model.save_pretrained(folder)
    data = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    data["auto_map"] = {"AutoConfig": "configuration_kimi.KimiLinearConfig",
                        "AutoModelForCausalLM": "modeling_kimi.KimiLinearForCausalLM"}
    (folder / "config.json").write_text(json.dumps(data), encoding="utf-8")
    (folder / "modeling_kimi.py").write_text(TRAP, encoding="utf-8")
    (folder / "configuration_kimi.py").write_text(TRAP, encoding="utf-8")
    return folder, model


def test_the_saved_weights_use_the_names_of_the_original_checkpoint(built):
    from safetensors import safe_open
    with safe_open(str(built[0] / "model.safetensors"), "pt") as f:
        keys = set(f.keys())
    assert "model.layers.1.block_sparse_moe.experts.0.w1.weight" in keys
    assert "model.layers.0.self_attn.A_log" in keys or "model.layers.1.self_attn.A_log" in keys


@pytest.mark.parametrize("trust", [True, False])
def test_the_folder_loads_on_transformers_classes_whatever_the_setting_says(built, monkeypatch, trust):
    monkeypatch.setattr(hf_backend, "_trust_remote_code_enabled", lambda: trust)
    folder, model = built
    assert hf_backend.uses_transformers_classes(str(folder)) is True
    assert hf_backend.runs_without_its_own_code(str(folder)) is False
    loaded = tr.AutoModelForCausalLM.from_pretrained(str(folder), trust_remote_code=False, dtype=torch.float32).eval()
    ids = torch.tensor([[5, 17, 99, 42, 8, 3]])
    with torch.no_grad():
        assert torch.equal(loaded(input_ids=ids).logits, model(input_ids=ids).logits)
        out = loaded.generate(ids, max_new_tokens=6, do_sample=False)
        assert out.shape == (1, 12)
        assert torch.equal(out, model.generate(ids, max_new_tokens=6, do_sample=False))
