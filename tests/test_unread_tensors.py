"""A GGUF file that holds a tensor its architecture does not read is flagged: llama.cpp
refuses such a file without naming the tensor, so the scan asks the runtime and names the
tensors that look unused."""
from __future__ import annotations

import struct

import pytest

from localm.model_manager import model_scan, unread_tensors
from localm.model_manager.template_lint import Finding, ScanReport
from localm.model_manager.unread_tensors import LoaderAnswer
from tests.test_gguf_integrity_scan import _STR, _s, write_gguf
from tests.tiny_llama_gguf import tiny_llama_tensors, write_tiny_llama


def _answer(monkeypatch, answer):
    monkeypatch.setattr(unread_tensors, "ask_loader", lambda path: answer)


def _check(tmp_path, names=("token_embd.weight",), arch="llama"):
    report = ScanReport(path="m.gguf")
    unread_tensors.check_gguf(tmp_path / "m.gguf", names, arch, report, Finding, "medium")
    return report


def test_tensors_outside_the_layout_or_in_one_layer_only_are_the_candidates():
    names = [n for n, *_ in tiny_llama_tensors()] + ["blk.1.hidden.weight", "extra.payload", "token_embd.weight"]
    assert unread_tensors.unused_candidates(names) == ["blk.1.hidden.weight", "extra.payload"]


def test_a_refusal_for_an_extra_tensor_is_a_finding_naming_it(tmp_path, monkeypatch):
    _answer(monkeypatch, LoaderAnswer("refused", 22, 21, "wrong number"))
    report = _check(tmp_path, ("token_embd.weight", "extra.payload"))
    assert [f.code for f in report.findings] == ["gguf-unread-tensors"]
    text = report.findings[0].message
    assert "1 more tensor than the llama architecture reads" in text and "extra.payload" in text


def test_a_long_list_of_candidates_is_cut_and_counted(tmp_path, monkeypatch):
    _answer(monkeypatch, LoaderAnswer("refused", 60, 10, "wrong number"))
    names = [f"extra.t{i}" for i in range(30)]
    text = _check(tmp_path, names).findings[0].message
    assert "extra.t19" in text and "extra.t20" not in text and "and 10 more" in text


def test_a_refusal_for_another_reason_is_not_judged_not_a_finding(tmp_path, monkeypatch):
    _answer(monkeypatch, LoaderAnswer("refused", reason="key not found in model: llama.vocab_size"))
    report = _check(tmp_path)
    assert report.findings == []
    assert "key not found in model" in report.not_judged[0]


def test_an_unavailable_runtime_is_not_judged_with_its_reason(tmp_path, monkeypatch):
    _answer(monkeypatch, LoaderAnswer("unavailable", reason="Cannot find llama.dll"))
    report = _check(tmp_path)
    assert report.findings == [] and "Cannot find llama.dll" in report.not_judged[0]


def test_an_accepted_file_says_so(tmp_path, monkeypatch):
    _answer(monkeypatch, LoaderAnswer("accepted"))
    report = _check(tmp_path)
    assert report.findings == [] and report.not_judged == []
    assert any("accepts the tensor table" in line for line in report.checked)


def _needs_runtime(path):
    if unread_tensors.ask_loader(path).status == "unavailable":
        pytest.skip("the llama.cpp runtime is not provisioned here")


def test_the_real_runtime_accepts_an_honest_file_and_refuses_one_with_an_extra_tensor(tmp_path):
    honest = write_tiny_llama(tmp_path / "ok.gguf")
    _needs_runtime(honest)
    assert unread_tensors.ask_loader(honest).status == "accepted"
    extended = write_tiny_llama(tmp_path / "extra.gguf", extra=(("blk.1.hidden.weight", (4,)),))
    answer = unread_tensors.ask_loader(extended)
    assert (answer.status, answer.expected, answer.built) == ("refused", 22, 21)


def test_the_scan_of_a_model_reports_the_unread_tensor_and_leaves_an_honest_one_clean(tmp_path):
    honest = write_tiny_llama(tmp_path / "ok.gguf")
    _needs_runtime(honest)
    clean = model_scan.scan_model_path(honest)
    assert clean.findings == [] and clean.verdict == "clean"
    flagged = model_scan.scan_model_path(
        write_tiny_llama(tmp_path / "extra.gguf", extra=(("blk.1.hidden.weight", (4,)),)))
    assert [f.code for f in flagged.findings] == ["gguf-unread-tensors"]
    assert "blk.1.hidden.weight" in flagged.findings[0].message


@pytest.mark.parametrize("kvs", [
    (_s("general.architecture") + struct.pack("<I", _STR) + _s("clip"),),
    (_s("general.type") + struct.pack("<I", _STR) + _s("adapter"),),
])
def test_a_projector_and_an_adapter_are_named_as_not_judged(tmp_path, monkeypatch, kvs):
    monkeypatch.setattr(unread_tensors, "ask_loader",
                        lambda path: pytest.fail("the runtime must not be asked about this file"))
    report = model_scan.scan_model_path(write_gguf(tmp_path / "p.gguf", [], extra_kvs=kvs))
    assert report.findings == [] and len(report.not_judged) == 1
    assert "not compared" in report.not_judged[0]


# ------------------------------------------------------------------ #
#  Hugging Face folders                                              #
# ------------------------------------------------------------------ #

def _folder_check(folder, monkeypatch, answer=None, runs_code=False):
    if answer is not None:
        monkeypatch.setattr(unread_tensors, "ask_transformers", lambda f: answer)
    report = ScanReport(path=str(folder))
    unread_tensors.check_hf_folder(folder, runs_code, report, Finding, "medium")
    return report


@pytest.fixture
def folder(tmp_path):
    (tmp_path / "config.json").write_text("{}")
    return tmp_path


def test_weights_with_no_place_in_the_model_are_a_finding_naming_them(folder, monkeypatch):
    unexpected = tuple(f"model.hidden.{i}" for i in range(22))
    report = _folder_check(folder, monkeypatch, unread_tensors.FolderAnswer("answered", unexpected))
    assert [f.code for f in report.findings] == ["hf-unread-tensors"]
    text = report.findings[0].message
    assert "22 weights" in text and "model.hidden.19" in text and "model.hidden.20" not in text
    assert "and 2 more" in text


def test_a_folder_whose_weights_are_all_read_says_so(folder, monkeypatch):
    report = _folder_check(folder, monkeypatch, unread_tensors.FolderAnswer("answered"))
    assert report.findings == [] and report.not_judged == []
    assert any("none is left unused" in line for line in report.checked)


@pytest.mark.parametrize("answer, expected", [
    (unread_tensors.FolderAnswer("failed", reason="ValueError: bad config"), "bad config"),
    (unread_tensors.FolderAnswer("unavailable", reason="No module named 'torch'"), "No module named"),
])
def test_a_folder_that_cannot_be_asked_is_not_judged_with_the_reason(folder, monkeypatch, answer, expected):
    report = _folder_check(folder, monkeypatch, answer)
    assert report.findings == [] and expected in report.not_judged[0]


def test_a_folder_that_needs_its_own_code_is_never_asked(folder, monkeypatch):
    monkeypatch.setattr(unread_tensors, "ask_transformers",
                        lambda f: pytest.fail("a folder that runs its own code must not be built"))
    report = _folder_check(folder, monkeypatch, runs_code=True)
    assert report.findings == [] and "own code" in report.not_judged[0]


def test_a_folder_without_a_config_is_not_judged(tmp_path, monkeypatch):
    assert "no config.json" in _folder_check(tmp_path, monkeypatch).not_judged[0]


def _tiny_llama_folder(path, extra_key=None):
    torch = pytest.importorskip("torch")
    tr = pytest.importorskip("transformers")
    config = tr.LlamaConfig(hidden_size=16, num_attention_heads=2, num_hidden_layers=1, intermediate_size=16,
                            vocab_size=32)
    torch.manual_seed(0)
    tr.LlamaForCausalLM(config).save_pretrained(path)
    if extra_key:
        from safetensors.torch import load_file, save_file
        weights = load_file(str(path / "model.safetensors"))
        weights[extra_key] = torch.zeros(8)
        save_file(weights, str(path / "model.safetensors"), metadata={"format": "pt"})
    return path


def test_the_real_model_build_names_an_extra_weight_and_leaves_an_honest_folder_clean(tmp_path):
    honest = _tiny_llama_folder(tmp_path / "ok")
    clean = model_scan.scan_model_path(honest)
    assert clean.findings == [] and clean.not_judged == []
    assert any("none is left unused" in line for line in clean.checked)
    flagged = model_scan.scan_model_path(_tiny_llama_folder(tmp_path / "extra", "model.layers.0.hidden.weight"))
    assert [f.code for f in flagged.findings] == ["hf-unread-tensors"]
    assert "model.layers.0.hidden.weight" in flagged.findings[0].message
