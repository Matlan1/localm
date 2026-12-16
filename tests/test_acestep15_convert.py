# SPDX-License-Identifier: AGPL-3.0-or-later
"""ACE-Step 1.5 DiT from .safetensors to the native runtime's GGUF: what the file holds,
where the configuration and the silence latent come from, the reuse, the cancel, the
disk check, and the KoboldCpp model resolution that runs it."""

from __future__ import annotations

import io
import json
import math
import struct
import zipfile
from pathlib import Path

import numpy as np
import pytest

from localm.media.koboldcpp import convert15, models

TENSORS = {"decoder.layers.0.self_attn.q_proj.weight": ([4, 8], "BF16"),
           "decoder.norm.weight": ([8], "F32"),
           "detokenizer.embed_tokens.weight": ([8, 4], "F16"),
           "encoder.lyric_encoder.embed_tokens.weight": ([8, 2], "BF16"),
           "null_condition_emb": ([1, 1, 2048], "BF16")}
SIZES = {"BF16": 2, "F16": 2, "F32": 4, "F8_E4M3": 1, "F8_E5M2": 1, "I64": 8}


def _write(path: Path, tensors: dict, prefix: str = "", extra: dict | None = None) -> dict:
    """Write a safetensors file; returns ``{name: bytes}`` of every tensor."""
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(len(tensors))
    header, blobs, offset = {}, {}, 0
    for name, (shape, dtype) in {**{prefix + k: v for k, v in tensors.items()},
                                 **(extra or {})}.items():
        size = math.prod(shape) * SIZES[dtype]
        blobs[name] = rng.integers(0, 256, size, dtype=np.uint8).tobytes()
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + size]}
        offset += size
    raw = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(raw)) + raw + b"".join(blobs.values()))
    return blobs


def _silence_pt(path: Path) -> np.ndarray:
    latent = np.arange(64 * 15000, dtype="<f4").reshape(64, 15000) / 7.0
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("archive/data.pkl", b"x")
        z.writestr("archive/data/0", latent.tobytes())
    path.write_bytes(buf.getvalue())
    return latent


def _official(folder: Path, cfg: dict | None = None) -> dict:
    blobs = _write(folder / "model.safetensors", TENSORS)
    (folder / "config.json").write_text(json.dumps(cfg or dict(
        convert15.BUILTIN_CONFIGS[2048], is_turbo=True, model_version="turbo")), encoding="utf-8")
    _silence_pt(folder / "silence_latent.pt")
    return blobs


@pytest.fixture(autouse=True)
def out_dir(tmp_path, monkeypatch):
    target = tmp_path / "data" / "media" / "acestep15"
    monkeypatch.setattr(convert15, "output_dir", lambda: target)
    import localm.config as cfgmod
    monkeypatch.setattr(cfgmod, "load_registry", lambda: {})
    return target


def _tensor_bytes(path: Path, name: str) -> tuple[dict, bytes]:
    kv, tensors, start = convert15.read_gguf(path)
    t = tensors[name]
    size = math.prod(t["shape"]) * {0: 4, 1: 2, 30: 2}[t["type"]]
    with open(path, "rb") as f:
        f.seek(start + t["offset"])
        return t, f.read(size)


def test_the_official_folder_converts_to_the_dit_gguf_with_every_tensor_unchanged(tmp_path):
    folder = tmp_path / "acestep-v15-turbo"
    blobs = _official(folder)
    lines: list = []
    out = convert15.convert(folder, on_progress=lines.append)
    kv, tensors, _ = convert15.read_gguf(out)
    assert kv["general.architecture"] == "acestep-dit"
    assert kv["acestep-dit.embedding_length"] == 2048 and kv["acestep.is_turbo"] is True
    assert kv["acestep.fsq_input_levels"] == [8, 8, 8, 5, 5, 5]
    assert json.loads(kv["acestep.config_json"])["model_version"] == "turbo"
    assert set(tensors) == set(TENSORS) | {"silence_latent"}
    types = {"BF16": 30, "F16": 1, "F32": 0}
    for name, (shape, dtype) in TENSORS.items():
        info, raw = _tensor_bytes(out, name)
        assert info["shape"] == shape and info["type"] == types[dtype]
        assert raw == blobs[name], name
    info, raw = _tensor_bytes(out, "silence_latent")
    latent = np.arange(64 * 15000, dtype="<f4").reshape(64, 15000) / 7.0
    assert info["shape"] == [15000, 64] and raw == np.ascontiguousarray(latent.T).tobytes()
    assert any(line.startswith("Converting the ACE-Step 1.5 diffusion model") for line in lines)
    assert list(out.parent.iterdir()) == [out]


def test_the_metadata_matches_what_the_reference_converter_writes():
    cfg = dict(convert15.BUILTIN_CONFIGS[2048], is_turbo=True)
    keys = [k for k, _t, _v in convert15.metadata(cfg, "x")]
    assert keys[:2] == ["general.architecture", "general.name"]
    assert keys[2:12] == [f"acestep-dit.{k}" for k in (
        "block_count", "embedding_length", "feed_forward_length", "attention.head_count",
        "attention.head_count_kv", "attention.key_length", "vocab_size", "context_length",
        "attention.layer_norm_rms_epsilon", "rope.freq_base")]
    assert keys[-3:] == ["acestep.is_turbo", "acestep.fsq_input_levels", "acestep.config_json"]
    base = [k for k, _t, _v in convert15.metadata(dict(cfg, is_turbo=False), "x")]
    assert "acestep.is_turbo" not in base


def test_a_second_song_reuses_the_conversion(tmp_path, monkeypatch):
    folder = tmp_path / "acestep-v15-turbo"
    _official(folder)
    first = convert15.convert(folder)
    stamp = first.stat().st_mtime_ns
    monkeypatch.setattr(convert15, "_write", lambda *a, **k: pytest.fail("converted twice"))
    assert convert15.convert(folder) == first and first.stat().st_mtime_ns == stamp
    assert convert15.converted(folder) == first


def test_the_comfyui_all_in_one_converts_its_dit_part_only(tmp_path):
    path = tmp_path / "ace_step_1.5_turbo_aio.safetensors"
    blobs = _write(path, TENSORS, "model.diffusion_model.",
                   {"vae.decoder.conv.weight": ([4], "F32"),
                    "text_encoders.qwen3_06b.model.norm.weight": ([4], "BF16")})
    _silence_pt(tmp_path / "silence_latent.pt")
    out = convert15.convert(path, name_hint="ace_step_1.5_turbo_aio")
    kv, tensors, _ = convert15.read_gguf(out)
    assert set(tensors) == set(TENSORS) | {"silence_latent"}
    _info, raw = _tensor_bytes(out, "decoder.norm.weight")
    assert raw == blobs["model.diffusion_model.decoder.norm.weight"]
    assert kv["acestep.is_turbo"] is True


def test_without_a_config_the_official_one_of_that_size_is_used_and_turbo_follows_the_name(tmp_path):
    path = tmp_path / "acestep_v1.5_base.safetensors"
    _write(path, TENSORS)
    _silence_pt(tmp_path / "silence_latent.pt")
    kv, _t, _s = convert15.read_gguf(convert15.convert(path, name_hint="acestep_v1.5_base"))
    assert "acestep.is_turbo" not in kv and kv["acestep-dit.block_count"] == 24
    odd = dict(TENSORS, null_condition_emb=([1, 1, 1536], "BF16"))
    other = tmp_path / "o" / "odd.safetensors"
    _write(other, odd)
    with pytest.raises(convert15.ConvertError, match="hidden size \\(1536\\)"):
        convert15.convert(other)


def test_fp8_tensors_widen_to_f16_exactly_and_other_types_are_refused(tmp_path):
    path = tmp_path / "fp8.safetensors"
    _write(path, dict(TENSORS, **{"decoder.layers.0.self_attn.q_proj.weight": ([4, 8], "F8_E4M3")}))
    _silence_pt(tmp_path / "silence_latent.pt")
    out = convert15.convert(path)
    info, raw = _tensor_bytes(out, "decoder.layers.0.self_attn.q_proj.weight")
    assert info["type"] == 1
    table = convert15._fp8_table("F8_E4M3")
    assert table[0x38] == 1.0 and table[0x7E] == 448.0 and table[0x01] == 2.0 ** -9
    assert convert15._fp8_table("F8_E5M2")[0x3C] == 1.0
    assert len(raw) == 4 * 8 * 2
    bad = tmp_path / "b" / "bad.safetensors"
    _write(bad, dict(TENSORS, **{"decoder.norm.weight": ([8], "I64")}))
    with pytest.raises(convert15.ConvertError, match="decoder.norm.weight is stored as I64"):
        convert15.convert(bad)


def test_a_cancelled_or_failed_conversion_leaves_nothing_behind(tmp_path, out_dir):
    folder = tmp_path / "acestep-v15-turbo"
    _official(folder)
    with pytest.raises(convert15.ConvertCancelled):
        convert15.convert(folder, cancel_check=lambda: True)
    assert list(out_dir.iterdir()) == []
    assert convert15.converted(folder) is None


def test_too_little_disk_space_is_refused_with_the_figures_before_writing(tmp_path, out_dir,
                                                                          monkeypatch):
    folder = tmp_path / "acestep-v15-turbo"
    _official(folder)
    import shutil
    monkeypatch.setattr(shutil, "disk_usage", lambda p: shutil._ntuple_diskusage(10, 9, 1))
    with pytest.raises(convert15.ConvertError, match="needs .* GB free .* only 0.0 GB is free"):
        convert15.convert(folder)
    assert not out_dir.exists() or list(out_dir.iterdir()) == []


def test_without_a_pt_file_the_silence_latent_comes_from_a_registered_dit_gguf(tmp_path,
                                                                               monkeypatch):
    folder = tmp_path / "acestep-v15-turbo"
    _official(folder)
    donor = convert15.convert(folder)
    lonely = tmp_path / "x" / "acestep_v1.5_turbo.safetensors"
    _write(lonely, TENSORS)
    import localm.config as cfgmod
    monkeypatch.setattr(cfgmod, "load_registry", lambda: {
        "donor": {"path": str(donor), "architecture": "acestep-dit"}})
    raw, source = convert15.silence_latent(lonely, lambda m: None)
    assert source == str(donor) and raw == _tensor_bytes(donor, "silence_latent")[1]


def test_resolve_models_checks_at_prepare_and_converts_when_the_song_runs(tmp_path, out_dir,
                                                                          monkeypatch):
    folder = tmp_path / "acestep-v15-turbo"
    _official(folder)
    others = {}
    for comp in ("text_encoder", "vae"):
        p = tmp_path / f"{comp}.gguf"
        p.write_bytes(b"GGUF")
        others[comp] = p
    monkeypatch.setattr(models, "architecture_of",
                        lambda p: {others["text_encoder"]: "acestep-text-enc",
                                   others["vae"]: "acestep-vae"}.get(Path(p)))
    cfg = {"dit": str(folder), "text_encoder": str(others["text_encoder"]),
           "vae": str(others["vae"])}
    checked = models.resolve_models(cfg, use_lm=False, pull_missing=False)
    assert checked.dit == str(folder) and not out_dir.exists()
    ran = models.resolve_models(cfg, use_lm=False, pull_missing=False, convert=True)
    assert Path(ran.dit) == convert15.converted(folder)
    assert models.resolve_models(cfg, use_lm=False, pull_missing=False).dit == ran.dit


def test_a_conversion_failure_and_a_cancel_reach_the_music_job_as_its_own_errors(tmp_path,
                                                                                 monkeypatch):
    folder = tmp_path / "acestep-v15-turbo"
    _official(folder)
    with pytest.raises(models.Cancelled):
        models._converted_dit(folder, "mine", True, lambda m: None, lambda: True)
    monkeypatch.setattr(convert15, "silence_latent",
                        lambda *a: (_ for _ in ()).throw(convert15.ConvertError("no latent")))
    with pytest.raises(models.ModelError, match="'mine' could not be converted: no latent"):
        models._converted_dit(folder, "mine", True, lambda m: None, lambda: False)


def test_the_prefixed_all_in_one_is_classified_as_acestep_15_music(tmp_path):
    from localm.media.sdcpp import families
    path = tmp_path / "aio15.safetensors"
    _write(path, TENSORS, "model.diffusion_model.")
    info = families.music_entry({"path": str(path)})
    assert info is not None and info.detail == {"acestep": "1.5"}


def test_without_any_local_latent_the_official_file_is_downloaded_checked_and_kept(
        tmp_path, out_dir, monkeypatch):
    from localm.media.koboldcpp import runtime
    official = tmp_path / "official" / "silence_latent.pt"
    official.parent.mkdir()
    _silence_pt(official)
    data = official.read_bytes()
    monkeypatch.setattr(convert15, "SILENCE_SIZE", len(data))
    monkeypatch.setattr(convert15, "SILENCE_SHA256", convert15._sha256(official))
    fetched: list = []

    def fake_download(url, dest, say, label, cancel_check=None):
        fetched.append(url)
        dest.write_bytes(data)

    monkeypatch.setattr(runtime, "_download", fake_download)
    lonely = tmp_path / "x" / "acestep_v1.5_turbo.safetensors"
    _write(lonely, TENSORS)
    raw, source = convert15.silence_latent(lonely, lambda m: None)
    assert fetched == [convert15.SILENCE_URL] and source.startswith(convert15.SILENCE_REPO)
    assert raw == convert15._silence_from_pt(official)
    assert (out_dir / "silence_latent.pt").read_bytes() == data
    convert15.silence_latent(lonely, lambda m: None)
    assert len(fetched) == 1


def test_a_failed_or_wrong_latent_download_names_the_way_out_and_leaves_nothing(
        tmp_path, out_dir, monkeypatch):
    from localm.media.koboldcpp import runtime
    monkeypatch.setattr(runtime, "_download",
                        lambda url, dest, *a, **k: dest.write_bytes(b"not the latent"))
    lonely = tmp_path / "x" / "acestep_v1.5_turbo.safetensors"
    _write(lonely, TENSORS)
    with pytest.raises(convert15.ConvertError) as e:
        convert15.silence_latent(lonely, lambda m: None)
    assert "silence_latent.pt" in str(e.value) and "expected 3841215" in str(e.value)
    assert list(out_dir.iterdir()) == []


def test_the_job_converts_while_generating_and_the_preparation_only_checks(monkeypatch):
    from localm.media.koboldcpp import music
    seen: list = []

    class Stop(Exception):
        pass

    def fake_resolve(native_cfg, **kw):
        seen.append(kw.get("convert", False))
        raise Stop()

    monkeypatch.setattr(music, "resolve_models", fake_resolve)
    with pytest.raises(Stop):
        music.prepare({}, "vulkan")
    with pytest.raises(Stop):
        music.generate_wav({}, "vulkan", {}, cancel_check=lambda: False)
    assert seen == [False, True]
