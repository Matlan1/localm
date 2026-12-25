"""The integrity scan of an EXL2 or EXL3 folder: the several tensors of one compressed layer
are not unused weights, a layer lacking one of them is a finding, and an index file left from
the original model does not make a whole folder incomplete."""
from __future__ import annotations

import json
import struct

import pytest

from localm.model_manager import exl_layout, model_scan, unread_tensors
from localm.model_manager.template_lint import Finding, ScanReport

_WHOLE = {"exl3": ("trellis", "suh", "svh"), "exl2": ("q_weight", "q_scale", "q_scale_max", "q_groups", "q_invperm")}


def _write(path, names):
    """A safetensors file holding one zeroed one-number tensor per name."""
    header = {name: {"dtype": "F16", "shape": [1], "data_offsets": [2 * i, 2 * i + 2]} for i, name in enumerate(names)}
    raw = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(raw)) + raw + bytes(2 * len(names)))


def _layer(method, layer="model.layers.0.self_attn.q_proj", without=()):
    return [f"{layer}.{part}" for part in _WHOLE[method] if part not in without]


def _folder(path, method="exl3", names=None, files=("model.safetensors",)):
    path.mkdir(exist_ok=True)
    (path / "config.json").write_text(json.dumps({"quantization_config": {"quant_method": method}}))
    for file in files:
        _write(path / file, _layer(method) if names is None and method in _WHOLE else (names or ["a.weight"]))
    return path


@pytest.mark.parametrize("method", ["exl2", "exl3"])
def test_a_whole_compressed_layer_is_not_broken(tmp_path, method):
    names = [*_layer(method), "model.layers.0.self_attn.q_proj.bias", "model.norm.weight"]
    assert exl_layout.incomplete_layers(_folder(tmp_path, method, names), method) == []


@pytest.mark.parametrize("method,part", [("exl3", "trellis"), ("exl3", "svh"), ("exl2", "q_weight"), ("exl2", "q_scale")])
def test_a_layer_without_one_of_its_parts_is_named(tmp_path, method, part):
    folder = _folder(tmp_path, method, _layer(method, without=(part,)))
    assert exl_layout.incomplete_layers(folder, method) == [f"model.layers.0.self_attn.q_proj lacks {part}"]


def test_packed_scales_a_codebook_mark_and_a_compressed_embedding_are_whole(tmp_path):
    names = ["a.trellis", "a.su", "a.sv", "a.mul1", "e.trellis", "e.signs", "f.mcg"]
    assert exl_layout.incomplete_layers(_folder(tmp_path, "exl3", names), "exl3") == []


@pytest.mark.parametrize("numbers,lines", [
    ((0, 1, 2), []),
    ((0, 2), ["model.layers.1 is not there"]),
    ((3, 4), ["model.layers.0 to model.layers.2 are not there"]),
    ((0, 1, 47), ["model.layers.2 to model.layers.46 are not there"]),
])
def test_a_hole_in_the_layer_numbers_is_named(tmp_path, numbers, lines):
    names = [f"model.layers.{n}.input_layernorm.weight" for n in numbers]
    names += ["model.visual.blocks.3.norm.weight", "vision_tower.encoder.layers.0.norm.weight"]
    assert exl_layout.incomplete_layers(_folder(tmp_path, "exl3", names), "exl3") == lines


def _check(folder, monkeypatch, answer):
    monkeypatch.setattr(unread_tensors, "ask_transformers", lambda f: answer)
    report = ScanReport(path=str(folder))
    unread_tensors.check_hf_folder(folder, False, report, Finding, "medium")
    return report


@pytest.mark.parametrize("method", ["exl2", "exl3"])
def test_the_parts_transformers_does_not_know_are_not_unused_weights(tmp_path, monkeypatch, method):
    answer = unread_tensors.FolderAnswer("answered", tuple(_layer(method)))
    report = _check(_folder(tmp_path, method), monkeypatch, answer)
    assert report.findings == [] and report.incomplete == []
    assert any("beside the compressed layers" in line for line in report.checked)
    assert report.loader.endswith(unread_tensors.EXL_VIEW)


def test_a_stray_weight_of_an_exl_folder_is_still_named(tmp_path, monkeypatch):
    answer = unread_tensors.FolderAnswer("answered", (*_layer("exl3"), "model.layers.0.hidden.weight"))
    report = _check(_folder(tmp_path), monkeypatch, answer)
    assert [f.code for f in report.findings] == ["hf-unread-tensors"]
    assert "1 weight " in report.findings[0].message and "hidden.weight" in report.findings[0].message


def test_a_layer_lacking_a_part_is_a_finding_even_when_transformers_cannot_run(tmp_path, monkeypatch):
    folder = _folder(tmp_path, "exl3", _layer("exl3", without=("svh",)))
    report = _check(folder, monkeypatch, unread_tensors.FolderAnswer("unavailable", reason="no torch"))
    assert [f.code for f in report.findings] == ["hf-incomplete-layers"]
    assert "1 place where a layer is missing or incomplete" in report.findings[0].message


def test_the_same_names_in_another_kind_of_folder_are_unused_weights(tmp_path, monkeypatch):
    answer = unread_tensors.FolderAnswer("answered", ("a.trellis",))
    report = _check(_folder(tmp_path, "gptq"), monkeypatch, answer)
    assert [f.code for f in report.findings] == ["hf-unread-tensors"]


def _shard_report(folder, index_names):
    (folder / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {n: n for n in index_names}}))
    report = ScanReport(path=str(folder))
    model_scan._missing_shards(folder, report)
    return report.incomplete


_OLD_INDEX = ("model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors")


@pytest.mark.parametrize("method", ["exl2", "exl3"])
def test_an_index_left_from_the_original_model_is_not_a_missing_file(tmp_path, method):
    folder = _folder(tmp_path, method, files=("output-00001-of-00002.safetensors", "output-00002-of-00002.safetensors"))
    assert _shard_report(folder, _OLD_INDEX) == []


@pytest.mark.parametrize("files", [("model-00001-of-00002.safetensors",),
                                   ("output-00002-of-00002.safetensors",)])
def test_a_part_that_is_really_missing_is_still_named(tmp_path, files):
    folder = _folder(tmp_path, "exl3", files=files)
    assert _shard_report(folder, _OLD_INDEX)


def test_a_missing_file_of_a_series_is_still_named(tmp_path):
    folder = _folder(tmp_path, "exl2", files=("output-00002-of-00002.safetensors",))
    (line,) = _shard_report(folder, _OLD_INDEX)
    assert "output-00001-of-00002.safetensors" in line


@pytest.mark.parametrize("method,files", [("exl3", ("model-00001-of-00002.safetensors",)),
                                          ("gptq", ("output.safetensors",))])
def test_an_index_that_names_the_folders_own_files_still_counts(tmp_path, method, files):
    folder = _folder(tmp_path, method, files=files)
    assert any("model-00002-of-00002.safetensors" in line for line in _shard_report(folder, _OLD_INDEX))


def test_an_old_exl2_upload_that_declares_nothing_is_known_by_its_tensors(tmp_path, monkeypatch):
    weights = ("output-00001-of-00002.safetensors", "output-00002-of-00002.safetensors")
    for file, layer in zip(weights, ("model.layers.0.block_sparse_moe.experts.0.w1", "lm_head")):
        _write(tmp_path / file, _layer("exl2", layer))
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "mixtral"}))
    assert unread_tensors.quantization_method(tmp_path) == "exl2"
    assert _shard_report(tmp_path, [f"model-{n:05d}-of-00019.safetensors" for n in range(1, 20)]) == []
    report = _check(tmp_path, monkeypatch, unread_tensors.FolderAnswer("failed", reason="OSError: no file"))
    assert report.findings == [] and report.incomplete == [] and "exl2" in report.not_judged[0]


def test_a_folder_of_plain_weights_is_not_taken_for_exl(tmp_path):
    _write(tmp_path / "model.safetensors", ["model.layers.0.mlp.gate.weight", "a.q_weight", "b.trellis"])
    (tmp_path / "config.json").write_text("{}")
    assert unread_tensors.quantization_method(tmp_path) == ""


def _stored(folder, code, loader):
    report = ScanReport(path=str(folder))
    report.findings.append(Finding(code, "medium", "the weight files hold 2 weights the model has no place for"))
    report.loader = loader
    return {model_scan.INTEGRITY_KEY: model_scan.result_record(report, model_scan.file_stamp(folder))}


@pytest.mark.parametrize("method,code,old_view,state", [
    ("exl3", "hf-unread-tensors", True, "stale"),
    ("exl2", "hf-unread-tensors", True, "stale"),
    ("exl3", "hf-unread-tensors", False, "fresh"),
    ("exl3", "hf-bundled-code", True, "fresh"),
    ("gptq", "hf-unread-tensors", True, "fresh"),
])
def test_only_a_warning_from_before_exl_folders_were_understood_is_dropped(tmp_path, method, code, old_view, state):
    folder = _folder(tmp_path, method)
    loader = unread_tensors.transformers_identity() + ("" if old_view else unread_tensors.EXL_VIEW)
    entry = _stored(folder, code, loader)
    record = entry[model_scan.INTEGRITY_KEY]
    seen = (model_scan.stamp_current(folder, record["stamp"]), record["loader"], model_scan._loader_now(record["loader"]),
            record["hf_trust"], model_scan._trust_setting(), model_scan._record_valid(record))
    assert model_scan.integrity_state(entry, folder)[0] == state, seen
