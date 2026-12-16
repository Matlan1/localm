# SPDX-License-Identifier: AGPL-3.0-or-later
"""The vendored ACE-Step v1 model files: notice, layout and importability."""

import json
import struct
from pathlib import Path

import pytest

VENDOR = Path(__file__).resolve().parents[1] / "localm" / "media" / "acestep_v1" / "vendor"
DIT_TENSOR_COUNT = 874


def test_notice_header_names_source_revision_and_license():
    header = (VENDOR / "__init__.py").read_text(encoding="utf-8")
    assert "74121a5d8a9af2fd651ba70869e78868442f6329" in header
    assert "Apache-2.0" in header
    assert "ACE-Music-V1-Flash" in header
    license_text = (VENDOR / "LICENSE.ace-step").read_text(encoding="utf-8")
    assert "Apache License" in license_text and "Version 2.0" in license_text


def test_every_vendored_python_file_keeps_its_upstream_license_header():
    for name in ("ace_step_transformer.py", "attention.py", "customer_attention_processor.py",
                 "scheduling_euler.py", "scheduling_heun.py", "scheduling_pingpong.py"):
        head = (VENDOR / name).read_text(encoding="utf-8")[:600]
        assert "Apache License" in head, name
        assert "HuggingFace Team" in head, name


def test_the_four_configs_are_present_and_name_their_classes():
    expect = {"dit.json": "ACEStepTransformer2DModel", "dcae.json": "AutoencoderDC",
              "vocoder.json": "ADaMoSHiFiGANV1"}
    for name, cls in expect.items():
        assert json.loads((VENDOR / "configs" / name).read_text(encoding="utf-8"))["_class_name"] == cls
    assert json.loads((VENDOR / "configs" / "umt5.json").read_text(encoding="utf-8"))["model_type"] == "umt5"


def test_vendored_modules_import_with_the_pinned_diffusers():
    pytest.importorskip("torch")
    pytest.importorskip("diffusers")
    from localm.media.acestep_v1.vendor import (ace_step_transformer, music_vocoder,
                                                scheduling_euler, scheduling_heun,
                                                scheduling_pingpong)
    assert hasattr(scheduling_euler, "FlowMatchEulerDiscreteScheduler")
    assert hasattr(scheduling_heun, "FlowMatchHeunDiscreteScheduler")
    assert hasattr(scheduling_pingpong, "FlowMatchPingPongScheduler")
    assert hasattr(ace_step_transformer, "ACEStepTransformer2DModel")
    assert hasattr(music_vocoder, "ADaMoSHiFiGANV1")


def test_dit_config_builds_the_checkpoint_tensor_layout():
    torch = pytest.importorskip("torch")
    pytest.importorskip("diffusers")
    from localm.media.acestep_v1.vendor.ace_step_transformer import ACEStepTransformer2DModel
    config = json.loads((VENDOR / "configs" / "dit.json").read_text(encoding="utf-8"))
    config = {k: v for k, v in config.items() if not k.startswith("_")}
    with torch.device("meta"):
        model = ACEStepTransformer2DModel(**config)
    keys = set(model.state_dict())
    assert len(keys) == DIT_TENSOR_COUNT
    assert "transformer_blocks.0.attn.to_q.weight" in keys
    assert "lyric_encoder.after_norm.weight" in keys


def _header_keys(path: Path) -> set:
    with open(path, "rb") as f:
        size = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(size))
    header.pop("__metadata__", None)
    return set(header)


def test_dit_layout_equals_a_synthetic_checkpoint_header(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("diffusers")
    from localm.media.acestep_v1.vendor.ace_step_transformer import ACEStepTransformer2DModel
    config = json.loads((VENDOR / "configs" / "dit.json").read_text(encoding="utf-8"))
    config = {k: v for k, v in config.items() if not k.startswith("_")}
    with torch.device("meta"):
        keys = sorted(ACEStepTransformer2DModel(**config).state_dict())
    header = {f"model.diffusion_model.{k}": {"dtype": "BF16", "shape": [1], "data_offsets": [0, 2]}
              for k in keys}
    raw = json.dumps(header).encode()
    path = tmp_path / "synthetic.safetensors"
    path.write_bytes(struct.pack("<Q", len(raw)) + raw + b"\0\0")
    stripped = {k[len("model.diffusion_model."):] for k in _header_keys(path)}
    assert stripped == set(keys)
