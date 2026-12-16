"""localm's own Qwen v1 classes give the logits of Qwen v1's bundled code, inside the
window and past ``seq_length`` (dynamic NTK and log-n scaling)."""
from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
safetensors_torch = pytest.importorskip("safetensors.torch")

from localm.inference.backends import _hf_qwen_v1  # noqa: E402

DATA = Path(__file__).parent / "data"
GOLDEN = json.loads((DATA / "qwen_v1_tiny_golden.json").read_text())
CASES = {c["name"]: c for c in GOLDEN["cases"]}
SEQ = GOLDEN["config"]["seq_length"]
ATOL = 1e-4


def _config(**changes):
    values = {k: v for k, v in GOLDEN["config"].items()
              if k not in ("auto_map", "architectures", "model_type")}
    values.update(changes)
    return _hf_qwen_v1.QwenV1Config(**values)


@pytest.fixture(scope="module")
def model():
    instance = _hf_qwen_v1.QwenV1ForCausalLM(_config())
    instance.load_state_dict(
        safetensors_torch.load_file(str(DATA / "qwen_v1_tiny_weights.safetensors")),
        strict=True)
    return instance.eval()


def _ids(case):
    ids = case["input_ids"]
    return torch.tensor(ids if isinstance(ids[0], list) else [ids])


def test_the_cases_cover_inside_at_and_past_the_window():
    lengths = sorted(len(c["input_ids"]) for n, c in CASES.items() if n.startswith("prefill-"))
    assert lengths == [10, 16, 17, 40, 100]
    assert {_hf_qwen_v1.ntk_alpha(n, SEQ) for n in lengths} == {1, 3, 7, 15}
    assert "padded-batch" in CASES
    assert {n for n in CASES if n.startswith("cached-decode-")} == {
        "cached-decode-12+8", "cached-decode-20+6"}


@pytest.mark.parametrize("name", ["prefill-10", "prefill-16", "prefill-17", "prefill-40",
                                  "prefill-100"])
def test_prefill_logits_match_the_bundled_code(model, name):
    with torch.no_grad():
        got = model(input_ids=_ids(CASES[name]), use_cache=False).logits.float()
    want = torch.tensor(CASES[name]["logits"])
    assert got.shape == want.shape
    assert torch.allclose(got, want, atol=ATOL), (got - want).abs().max().item()


def test_a_left_padded_batch_gets_the_alpha_of_each_rows_own_length(model):
    case = CASES["padded-batch"]
    with torch.no_grad():
        got = model(input_ids=_ids(case), attention_mask=torch.tensor(case["attention_mask"]),
                    use_cache=False).logits.float()
    want = torch.tensor(case["logits"])
    keep = torch.tensor(case["attention_mask"]).bool()
    assert torch.allclose(got[keep], want[keep], atol=ATOL), (got - want)[keep].abs().max().item()


@pytest.mark.parametrize("name", ["cached-decode-12+8", "cached-decode-20+6"])
def test_cached_decode_steps_match_the_bundled_code(model, name):
    case = CASES[name]
    with torch.no_grad():
        out = model(input_ids=_ids(case), use_cache=True)
        for fed, want in zip(case["fed"], case["logits"], strict=True):
            out = model(input_ids=torch.tensor([[fed]]), past_key_values=out.cache
                        if hasattr(out, "cache") else out.past_key_values, use_cache=True)
            assert torch.allclose(out.logits.float()[0, -1], torch.tensor(want), atol=ATOL)


def test_generate_runs_with_the_cache_and_gives_the_bundled_tokens(model):
    for name in ("cached-decode-12+8", "cached-decode-20+6"):
        case = CASES[name]
        ids = _ids(case)
        out = model.generate(ids, max_new_tokens=len(case["fed"]), do_sample=False)
        assert out[0, ids.shape[1]:].tolist() == case["fed"], name


def test_two_sequences_do_not_share_their_alphas(model):
    case = CASES["cached-decode-20+6"]
    with torch.no_grad():
        first = model(input_ids=_ids(case), use_cache=True)
        short = model(input_ids=torch.tensor([[3, 4, 5, 6]]), use_cache=True)
        def cache_of(o):
            return o.cache if hasattr(o, "cache") else o.past_key_values
        assert cache_of(first).alphas == [3] and cache_of(short).alphas == [1]
        past = cache_of(first)
        for fed, want in zip(case["fed"], case["logits"], strict=True):
            out = model(input_ids=torch.tensor([[fed]]), past_key_values=past, use_cache=True)
            past = cache_of(out)
            assert torch.allclose(out.logits.float()[0, -1], torch.tensor(want), atol=ATOL)
            model(input_ids=torch.tensor([[7]]), past_key_values=cache_of(short), use_cache=True)


def test_the_ntk_alpha_and_logn_scale_follow_the_formulas():
    assert [_hf_qwen_v1.ntk_alpha(n, 16) for n in (1, 8, 16, 17, 32, 33, 64, 65, 100)] == [
        1, 1, 1, 3, 3, 7, 7, 15, 15]
    attention = _hf_qwen_v1.QwenV1Attention(_config()).eval()
    seen = []
    original = torch.nn.functional.scaled_dot_product_attention

    def spy(query, key, value, attn_mask=None, **kwargs):
        seen.append(query[0, 0, :, -1].clone())
        return original(query, key, value, attn_mask=attn_mask, **kwargs)

    x = torch.ones(1, 20, 32)
    cos = sin = torch.ones(1, 20, 1, 16)
    torch.nn.init.constant_(attention.c_attn.weight, 0.0)
    with torch.no_grad():
        attention.c_attn.bias.copy_(torch.cat([torch.ones(32), torch.zeros(64)]))
    mask = torch.zeros(1, 1, 20, 20)
    torch.nn.functional.scaled_dot_product_attention = spy
    try:
        attention(x, [(cos, sin)], None, 0, mask)
    finally:
        torch.nn.functional.scaled_dot_product_attention = original
    queries = seen[0]
    base = queries[0]
    for position in range(20):
        want = 1.0 if position + 1 <= 16 else math.log(position + 1) / math.log(16)
        ratio = float((queries[position] / base).detach())
        assert abs(ratio - want) < 1e-5 or position == 0, (position, ratio, want)


def test_the_config_refuses_what_the_port_does_not_do():
    with pytest.raises(ValueError, match="seq_length"):
        _config(seq_length=None)
    with pytest.raises(ValueError, match="use_cache_quantization"):
        _config(use_cache_quantization=True)
    with pytest.raises(ValueError, match="kv_channels"):
        _config(kv_channels=8)


def test_a_folder_with_its_own_qwen_code_loads_on_localm_classes_without_trust(tmp_path):
    from transformers import AutoModelForCausalLM
    folder = tmp_path / "Qwen-tiny"
    folder.mkdir()
    (folder / "config.json").write_text(json.dumps(GOLDEN["config"]))
    (folder / "model.safetensors").write_bytes(
        (DATA / "qwen_v1_tiny_weights.safetensors").read_bytes())
    assert _hf_qwen_v1.register() in (True, False)
    loaded = AutoModelForCausalLM.from_pretrained(str(folder), trust_remote_code=False).eval()
    assert type(loaded).__name__ == "QwenV1ForCausalLM"
    case = CASES["prefill-40"]
    with torch.no_grad():
        got = loaded(input_ids=_ids(case), use_cache=False).logits.float()
    assert torch.allclose(got, torch.tensor(case["logits"]), atol=ATOL)


@pytest.mark.parametrize("on", [True, False])
def test_the_setting_never_sends_a_qwen_folder_to_its_own_code(tmp_path, monkeypatch, on):
    import json

    from localm.inference.backends import hf as hf_backend
    (tmp_path / "config.json").write_text(json.dumps({
        "model_type": "qwen", "auto_map": {"AutoModelForCausalLM": "modeling_qwen.QWenLMHeadModel"}}))
    (tmp_path / "modeling_qwen.py").write_text("x = 1\n")
    monkeypatch.setattr(hf_backend, "_trust_remote_code_enabled", lambda: on)
    assert hf_backend.uses_transformers_classes(str(tmp_path)) is True
    assert hf_backend.runs_without_its_own_code(str(tmp_path)) is False
