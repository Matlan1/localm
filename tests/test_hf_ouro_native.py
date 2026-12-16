"""localm's own Ouro classes give the logits of Ouro's bundled code."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
safetensors_torch = pytest.importorskip("safetensors.torch")

from localm.inference.backends import _hf_ouro  # noqa: E402

DATA = Path(__file__).parent / "data"
GOLDEN = json.loads((DATA / "ouro_tiny_golden.json").read_text())


def _model(dtype):
    config = _hf_ouro.OuroConfig(**{k: v for k, v in GOLDEN["config"].items()
                                    if k not in ("auto_map", "architectures", "model_type")})
    model = _hf_ouro.OuroForCausalLM(config)
    model.load_state_dict(
        safetensors_torch.load_file(str(DATA / "ouro_tiny_weights.safetensors")), strict=True)
    return model.to(dtype).eval()


@pytest.fixture(scope="module", params=["float32", "bfloat16"])
def model(request):
    return _model(getattr(torch, request.param)), request.param


def _run(model, case):
    ids = torch.tensor(case["input_ids"] if isinstance(case["input_ids"][0], list)
                       else [case["input_ids"]])
    model.early_exit_threshold = case["threshold"]
    with torch.no_grad():
        if "split" in case:
            first = model(input_ids=ids[:, :case["split"]], use_cache=True)
            return model(input_ids=ids[:, case["split"]:], past_key_values=first.past_key_values,
                         use_cache=True).logits
        mask = case.get("attention_mask")
        return model(input_ids=ids, attention_mask=None if mask is None else torch.tensor(mask),
                     use_cache=False).logits


def test_the_cases_cover_three_thresholds_and_both_dtypes():
    names = {c["name"] for c in GOLDEN["cases"]}
    assert len(names) == len(GOLDEN["cases"]) == 18
    assert {c["threshold"] for c in GOLDEN["cases"]} == {1.0, 0.9, 0.5}


@pytest.mark.parametrize("case", GOLDEN["cases"], ids=lambda c: c["name"])
def test_logits_match_the_bundled_code(model, case):
    instance, dtype_name = model
    if not case["name"].startswith(dtype_name):
        pytest.skip("another dtype")
    atol = 1e-4 if dtype_name == "float32" else 5e-2
    got = _run(instance, case).float()
    want = torch.tensor(case["logits"])
    assert got.shape == want.shape
    if "attention_mask" in case:
        keep = torch.tensor(case["attention_mask"]).bool()
        got, want = got[:, -1], want[:, -1]
        assert keep[:, -1].all()
    assert torch.allclose(got, want, atol=atol), (got - want).abs().max().item()


def test_the_exit_rule_changes_the_logits(model):
    instance, _ = model
    ids = torch.tensor([GOLDEN["cases"][0]["input_ids"]])
    outs = []
    for threshold in (1.0, 0.5):
        instance.early_exit_threshold = threshold
        with torch.no_grad():
            outs.append(instance(input_ids=ids, use_cache=False).logits.float())
    assert not torch.allclose(outs[0], outs[1])


def test_register_makes_the_auto_classes_resolve_ouro(tmp_path):
    from transformers import AutoConfig, AutoModelForCausalLM
    assert _hf_ouro.register() in (True, False)
    folder = tmp_path / "m"
    folder.mkdir()
    cfg = dict(GOLDEN["config"])
    cfg.pop("auto_map")
    (folder / "config.json").write_text(json.dumps(cfg))
    config = AutoConfig.from_pretrained(str(folder))
    assert config.model_type == "ouro"
    assert isinstance(AutoModelForCausalLM.from_config(config), torch.nn.Module)


def test_a_sliding_window_config_is_refused():
    with pytest.raises(ValueError, match="sliding"):
        _hf_ouro.OuroConfig(use_sliding_window=True)


def _ouro_folder(tmp_path):
    folder = tmp_path / "Ouro-tiny"
    folder.mkdir()
    (folder / "config.json").write_text(json.dumps(GOLDEN["config"]))
    (folder / "model.safetensors").write_bytes((DATA / "ouro_tiny_weights.safetensors").read_bytes())
    return folder


def test_a_folder_with_its_own_ouro_code_loads_on_localm_classes_without_trust(tmp_path):
    from transformers import AutoModelForCausalLM
    folder = _ouro_folder(tmp_path)
    assert _hf_ouro.register() in (True, False)
    model = AutoModelForCausalLM.from_pretrained(str(folder), trust_remote_code=False)
    assert type(model).__module__ == _hf_ouro.__name__ or type(model).__name__ == "OuroForCausalLM"
    ids = torch.tensor([GOLDEN["cases"][0]["input_ids"]])
    model.early_exit_threshold = GOLDEN["cases"][0]["threshold"]
    with torch.no_grad():
        got = model(input_ids=ids, use_cache=False).logits.float()
    assert torch.allclose(got, torch.tensor(GOLDEN["cases"][0]["logits"]), atol=1e-4)


def test_generate_runs_with_the_cache_of_every_loop(tmp_path):
    from transformers import AutoModelForCausalLM
    folder = _ouro_folder(tmp_path)
    _hf_ouro.register()
    model = AutoModelForCausalLM.from_pretrained(str(folder), trust_remote_code=False).eval()
    ids = torch.tensor([GOLDEN["cases"][0]["input_ids"]])
    out = model.generate(ids, max_new_tokens=4, do_sample=False)
    assert out.shape == (1, ids.shape[1] + 4)
    with torch.no_grad():
        again = model.generate(ids, max_new_tokens=4, do_sample=False, use_cache=False)
    assert torch.equal(out, again)


def test_the_loader_runs_ouro_on_localms_classes_with_the_setting_on_or_off(tmp_path, monkeypatch):
    from localm.inference.backends import hf
    folder = tmp_path / "o"
    folder.mkdir()
    (folder / "config.json").write_text(json.dumps(
        {"model_type": "ouro", "auto_map": {"AutoModel": "modeling_ouro.OuroModel"}}))
    monkeypatch.setattr(hf, "_trust_remote_code_enabled", lambda: False)
    assert hf.uses_transformers_classes(str(folder)) and not hf.runs_without_its_own_code(str(folder))
    hf._check_custom_code_allowed(str(folder))
    monkeypatch.setattr(hf, "_trust_remote_code_enabled", lambda: True)
    assert hf.uses_transformers_classes(str(folder)) and not hf.runs_without_its_own_code(str(folder))
    (folder / "config.json").write_text(json.dumps({"model_type": "ouro"}))
    assert hf.uses_transformers_classes(str(folder))
