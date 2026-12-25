"""The integrity scan of an EXL2 or EXL3 folder compares the weights the folder stores, not the
several tensors ExLlama keeps for one quantized layer, with the model that loads it."""
from __future__ import annotations

import json
import struct

import pytest

from localm.model_manager import exl_layout, model_scan, unread_tensors
from localm.model_manager.template_lint import Finding, ScanReport

_EXL3_LINEAR = {"trellis": lambda out, inp: (inp // 16, out // 16, 64), "suh": lambda out, inp: (inp,),
                "svh": lambda out, inp: (out,)}
_EXL2_LINEAR = {"q_weight": lambda out, inp: (8, out), "q_scale": lambda out, inp: (4, out // 8),
                "q_scale_max": lambda out, inp: (4,), "q_groups": lambda out, inp: (inp // 16,),
                "q_invperm": lambda out, inp: (inp,)}


def _write(path, shapes):
    """A safetensors file holding one zeroed F16 tensor per entry of *shapes*."""
    header, offset = {}, 0
    for name, shape in shapes.items():
        size = 2
        for n in shape:
            size *= n
        header[name] = {"dtype": "F16", "shape": list(shape), "data_offsets": [offset, offset + size]}
        offset += size
    raw = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(raw)) + raw + bytes(offset))


def _group(layer, parts, out, inp):
    return {f"{layer}.{leaf}": shape(out, inp) for leaf, shape in parts.items()}


@pytest.mark.parametrize("method,parts", [("exl3", _EXL3_LINEAR), ("exl2", _EXL2_LINEAR)])
def test_a_quantized_layer_is_one_weight_of_the_size_its_tensors_name(tmp_path, method, parts):
    _write(tmp_path / "model.safetensors", {**_group("a.q_proj", parts, 64, 32), "a.q_proj.bias": (64,),
                                            "a.norm.weight": (32,)})
    view = exl_layout.folder_view(tmp_path, method)
    assert view.weights == {"a.q_proj.weight": (64, 32), "a.q_proj.bias": (64,), "a.norm.weight": (32,)}
    assert view.broken == ()


@pytest.mark.parametrize("method,parts,dropped", [("exl3", _EXL3_LINEAR, "svh"), ("exl2", _EXL2_LINEAR, "q_scale")])
def test_a_layer_without_one_of_its_tensors_is_broken(tmp_path, method, parts, dropped):
    shapes = _group("a.q_proj", parts, 64, 32)
    del shapes[f"a.q_proj.{dropped}"]
    _write(tmp_path / "model.safetensors", shapes)
    view = exl_layout.folder_view(tmp_path, method)
    assert view.broken == (f"a.q_proj lacks {dropped}",)


@pytest.mark.parametrize("method,parts,main", [("exl3", _EXL3_LINEAR, "trellis"), ("exl2", _EXL2_LINEAR, "q_weight")])
def test_a_group_without_its_main_tensor_keeps_its_names(tmp_path, method, parts, main):
    shapes = _group("a.q_proj", parts, 64, 32)
    del shapes[f"a.q_proj.{main}"]
    _write(tmp_path / "model.safetensors", shapes)
    assert set(exl_layout.folder_view(tmp_path, method).weights) == set(shapes)


def test_packed_scales_and_a_quantized_embedding(tmp_path):
    _write(tmp_path / "model.safetensors", {
        "a.trellis": (2, 4, 64), "a.su": (2,), "a.sv": (4,), "e.trellis": (4, 2, 64), "e.signs": (64, 2)})
    assert exl_layout.folder_view(tmp_path, "exl3").weights == {"a.weight": (64, 32), "e.weight": None}


def test_a_file_with_no_readable_header_raises(tmp_path):
    (tmp_path / "model.safetensors").write_bytes(struct.pack("<Q", 1 << 40))
    with pytest.raises(ValueError, match="model.safetensors has no readable safetensors header"):
        exl_layout.folder_view(tmp_path, "exl3")


def _exl_folder(path, method="exl3"):
    path.mkdir(exist_ok=True)
    (path / "config.json").write_text(json.dumps({"quantization_config": {"quant_method": method}}))
    return path


def _check(folder, monkeypatch, answer):
    monkeypatch.setattr(unread_tensors, "ask_transformers", lambda f: answer)
    report = ScanReport(path=str(folder))
    unread_tensors.check_hf_folder(folder, False, report, Finding, "medium")
    return report


def test_weights_the_model_needs_and_the_files_lack_are_a_finding(tmp_path, monkeypatch):
    answer = unread_tensors.FolderAnswer("answered", broken=("a lacks svh",), missing=("b.weight",),
                                         misshaped=("c.weight",))
    report = _check(_exl_folder(tmp_path), monkeypatch, answer)
    assert [f.code for f in report.findings] == ["hf-missing-tensors"]
    text = report.findings[0].message
    assert "lack 3 weights" in text and "a lacks svh" in text and "b.weight" in text and "c.weight" in text
    assert report.checked == [] and report.loader.endswith(unread_tensors.EXL_VIEW)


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
    folder = _exl_folder(tmp_path, method)
    loader = unread_tensors.transformers_identity() + ("" if old_view else unread_tensors.EXL_VIEW)
    assert model_scan.integrity_state(_stored(folder, code, loader), folder)[0] == state
