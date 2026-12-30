# SPDX-License-Identifier: AGPL-3.0-or-later
"""ACE-Step v1 from separate parts: which file holds which part, where the parts of a
transformer are found, what the Music picker offers, the slot checks, and that a job
hands the part set to the engine."""

from __future__ import annotations

import json
import math
import struct
from pathlib import Path

import pytest

from localm.media import native_models
from localm.media.acestep_v1 import V1Error, choice, parts, runner, shared, weights
from localm.media.koboldcpp import music
from localm.plugins.builtin.music.backends import native

DIT = {"genre_embedder.weight": [4, 4], "lyric_embs.weight": [8, 4],
       "final_layer.linear.bias": [4]}
UMT5 = {"shared.weight": [16, 768], "encoder.final_layer_norm.weight": [768],
        "encoder.block.0.layer.0.SelfAttention.relative_attention_bias.weight": [32, 12]}
DCAE = {"decoder.conv_out.weight": [2, 4, 3, 3], "decoder.up_blocks.0.conv.weight": [4],
        "encoder.conv_in.weight": [4, 2, 3, 3]}
VOCODER = {"backbone.stages.0.0.weight": [4], "head.resblocks.0.weight": [4],
           "mel_transform.spectrogram.window": [4]}
AIO_PREFIX = {"dit": "model.diffusion_model.", "umt5": "text_encoders.umt5base.transformer.",
              "dcae": "vae.dcae.", "vocoder": "vae.vocoder."}
BY_ROLE = {"dit": DIT, "umt5": UMT5, "dcae": DCAE, "vocoder": VOCODER}


def _write(path: Path, shapes: dict, dtype: str = "BF16") -> Path:
    """A safetensors file of *shapes* (name -> shape, or name -> (shape, dtype)) in *dtype*."""
    path.parent.mkdir(parents=True, exist_ok=True)
    header, offset = {"__metadata__": {"format": "pt"}}, 0
    for name, spec in shapes.items():
        shape, kind = spec if isinstance(spec, tuple) else (spec, dtype)
        size = math.prod(shape) * {"F32": 4, "U8": 1}.get(kind, 2)
        header[name] = {"dtype": kind, "shape": shape, "data_offsets": [offset, offset + size]}
        offset += size
    raw = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(raw)) + raw + b"\x00" * offset)
    return path


def _aio(path: Path, roles=("dit", "umt5", "dcae", "vocoder"), spiece: bool = True) -> Path:
    shapes = {AIO_PREFIX[r] + k: v for r in roles for k, v in BY_ROLE[r].items()}
    if spiece:
        shapes[parts.SPIECE_KEY] = ([8], "U8")
    return _write(path, shapes)


def _upstream(root: Path, *, tokenizer: bool = True, skip=()) -> Path:
    """A folder laid out like ACE-Step/ACE-Step-v1-3.5B."""
    for role, folder in parts.UPSTREAM_DIRS.items():
        if role in skip:
            continue
        name = "model.safetensors" if role == "umt5" else "diffusion_pytorch_model.safetensors"
        _write(root / folder / name, BY_ROLE[role], "F32" if role == "umt5" else "BF16")
    if tokenizer and "umt5" not in skip:
        (root / "umt5-base" / "tokenizer.json").write_text("{}", encoding="utf-8")
    return root


def _entry(path: Path, **extra) -> dict:
    return {"path": str(path), "model_type": "diffusion-unet", **extra}


@pytest.fixture
def registry(monkeypatch):
    reg: dict = {}
    import localm.config as cfgmod
    monkeypatch.setattr(cfgmod, "load_registry", lambda: reg)
    monkeypatch.setattr(runner, "check_dependencies", lambda *a, **k: None)
    monkeypatch.setattr(shared, "runtime_cpu_reason", lambda choose_card=None: None)
    monkeypatch.setattr("localm.plugins.lookup.is_available", lambda name: True)
    return reg


def test_each_part_is_told_by_its_tensor_names_bare_or_under_the_all_in_one_prefixes(tmp_path):
    for role, shapes in BY_ROLE.items():
        assert parts.roles_of(_write(tmp_path / f"{role}.safetensors", shapes)) == {role: ""}
    whole = _aio(tmp_path / "aio.safetensors")
    assert parts.roles_of(whole) == AIO_PREFIX
    assert parts.roles_of(_aio(tmp_path / "half.safetensors", ("dit", "dcae"))) == {
        "dit": AIO_PREFIX["dit"], "dcae": AIO_PREFIX["dcae"]}
    assert parts.roles_of(_write(tmp_path / "other.safetensors", {"x.weight": [2]})) == {}


def test_the_parts_beside_the_transformer_in_the_upstream_folder_make_the_part_set(tmp_path):
    root = _upstream(tmp_path / "ACE-Step-v1-3.5B")
    transformer = root / "ace_step_transformer"
    found = parts.resolve(transformer, {}, {})
    assert found.missing == ()
    assert found.parts == {
        "dit": str(transformer / "diffusion_pytorch_model.safetensors"),
        "umt5": str(root / "umt5-base" / "model.safetensors"),
        "dcae": str(root / "music_dcae_f8c8" / "diffusion_pytorch_model.safetensors"),
        "vocoder": str(root / "music_vocoder" / "diffusion_pytorch_model.safetensors"),
        "tokenizer": str(root / "umt5-base" / "tokenizer.json"),
        "prefixes": {"dit": "", "umt5": "", "dcae": "", "vocoder": ""}}
    by_file = parts.resolve(transformer / "diffusion_pytorch_model.safetensors", {}, {})
    assert by_file.parts == found.parts


def test_a_missing_part_or_tokenizer_is_named(tmp_path):
    root = _upstream(tmp_path / "up", skip=("vocoder",), tokenizer=False)
    found = parts.resolve(root / "ace_step_transformer", {}, {})
    assert found.parts is None and found.missing == ("vocoder", "tokenizer")
    text = parts.missing_text(found.missing)
    assert "vocoder" in text and "tokenizer.json" in text and parts.OFFICIAL_REPO in text


def test_a_slot_wins_and_a_slot_naming_another_part_is_refused(tmp_path):
    root = _upstream(tmp_path / "up")
    other = _write(tmp_path / "elsewhere" / "vocoder.safetensors", VOCODER)
    reg = {"my-vocoder": _entry(other), "my-dcae": _entry(root / "music_dcae_f8c8")}
    found = parts.resolve(root / "ace_step_transformer", {"vocoder": "my-vocoder"}, reg)
    assert found.parts["vocoder"] == str(other)
    with pytest.raises(ValueError, match="DCAE autoencoder, not the ACE-Step v1 vocoder"):
        parts.resolve(root / "ace_step_transformer", {"vocoder": "my-dcae"}, reg)


def test_registered_parts_fill_in_and_a_dedicated_part_comes_before_an_all_in_one(tmp_path):
    transformer = _write(tmp_path / "t" / "transformer.safetensors", DIT)
    umt5 = _write(tmp_path / "u" / "model.safetensors", UMT5)
    (tmp_path / "u" / "tokenizer.json").write_text("{}", encoding="utf-8")
    reg = {"a-whole": _entry(_aio(tmp_path / "a" / "aio.safetensors")),
           "b-umt5": _entry(tmp_path / "u"),
           "c-dcae": _entry(_write(tmp_path / "d.safetensors", DCAE))}
    found = parts.resolve(transformer, {}, reg)
    assert found.parts["umt5"] == str(umt5)
    assert found.parts["dcae"] == str(tmp_path / "d.safetensors")
    assert found.parts["vocoder"] == str(tmp_path / "a" / "aio.safetensors")
    assert found.parts["prefixes"]["vocoder"] == AIO_PREFIX["vocoder"]


def test_a_transformer_file_carrying_other_parts_uses_them_and_its_own_sentencepiece(tmp_path):
    half = _aio(tmp_path / "half.safetensors", ("dit", "umt5", "dcae"))
    reg = {"voc": _entry(_write(tmp_path / "voc.safetensors", VOCODER))}
    found = parts.resolve(half, {}, reg)
    assert found.missing == ()
    assert found.parts["umt5"] == str(half) and found.parts["tokenizer"] == str(half)
    assert found.parts["prefixes"] == {"dit": AIO_PREFIX["dit"], "umt5": AIO_PREFIX["umt5"],
                                       "dcae": AIO_PREFIX["dcae"], "vocoder": ""}


def test_job_source_is_the_checkpoint_path_or_the_part_set(tmp_path, registry):
    registry["aio"] = _entry(_aio(tmp_path / "aio.safetensors"))
    registry["upstream"] = _entry(_upstream(tmp_path / "up"))
    registry["sd"] = _entry(_write(tmp_path / "sd.safetensors", {"x.weight": [2]}))
    assert choice.job_source({"dit": "aio"}).source == registry["aio"]["path"]
    js = choice.job_source({"dit": "upstream"})
    assert js.missing == () and js.source["dit"].endswith("diffusion_pytorch_model.safetensors")
    assert choice.job_source({"dit": "sd"}) is None
    assert choice.is_v1("upstream") and choice.is_v1("aio") and not choice.is_v1("sd")


def test_the_picker_offers_transformers_with_what_they_lack_and_the_parts_in_their_slots(
        tmp_path, registry):
    root = _upstream(tmp_path / "up")
    registry["aio"] = _entry(_aio(tmp_path / "aio.safetensors"))
    registry["transformer"] = _entry(root / "ace_step_transformer")
    registry["umt5"] = _entry(root / "umt5-base")
    registry["dcae"] = _entry(root / "music_dcae_f8c8")
    registry["vocoder"] = _entry(root / "music_vocoder")
    registry["lonely"] = _entry(_write(tmp_path / "lonely" / "t.safetensors", DIT))
    opts = native_models.music_options(registry)
    dits = {row["name"]: row for row in opts["dit"]}
    assert dits["aio"] == {"name": "aio", "file": "aio.safetensors", "engine": "acestep-v1",
                           "whole": True}
    assert dits["transformer"] == {"name": "transformer", "file": "ace_step_transformer",
                                   "engine": "acestep-v1"}
    assert "missing" not in dits["lonely"]
    assert [r["name"] for r in opts["text_encoder"]] == ["umt5"]
    assert [r["name"] for r in opts["vae"]] == ["dcae"]
    assert [r["name"] for r in opts["vocoder"]] == ["vocoder"]
    assert all(r["engine"] == "acestep-v1" for k in ("text_encoder", "vae", "vocoder")
               for r in opts[k])
    del registry["vocoder"], registry["aio"]
    lonely = {r["name"]: r for r in native_models.music_options(registry)["dit"]}["lonely"]
    assert lonely["missing"] == ["vocoder"]
    assert native_models.unsupported_music(registry) == []


def test_the_slots_a_transformer_cannot_take_are_refused(tmp_path, registry):
    root = _upstream(tmp_path / "up")
    registry["transformer"] = _entry(root / "ace_step_transformer")
    registry["dcae"] = _entry(root / "music_dcae_f8c8")
    registry["planner"] = {"path": str(tmp_path / "lm.gguf"), "architecture": "acestep-lm"}
    registry["aio"] = _entry(_aio(tmp_path / "aio.safetensors"))
    registry["gguf-dit"] = {"path": str(tmp_path / "dit.gguf"), "architecture": "acestep-dit"}
    ok = native_models.validate_choice({"dit": "transformer", "vae": "dcae"}, "music", registry)
    assert ok == {"dit": "transformer", "vae": "dcae"}
    with pytest.raises(ValueError, match="no planner"):
        native_models.validate_choice({"dit": "transformer", "lm": "planner"}, "music", registry)
    with pytest.raises(ValueError, match="not the ACE-Step v1 UMT5 text encoder"):
        native_models.validate_choice({"dit": "transformer", "text_encoder": "dcae"}, "music",
                                      registry)
    with pytest.raises(ValueError, match="vocoder"):
        native_models.validate_choice({"dit": "aio", "vocoder": "dcae"}, "music", registry)
    with pytest.raises(ValueError, match="ACE-Step 1.5 decodes with its VAE"):
        native_models.validate_choice({"dit": "gguf-dit", "vocoder": "dcae"}, "music", registry)


def test_a_job_dit_on_the_other_engine_drops_the_settings_slots(tmp_path, registry):
    registry["transformer"] = _entry(_upstream(tmp_path / "up") / "ace_step_transformer")
    registry["gguf-dit"] = {"path": str(tmp_path / "dit.gguf"), "architecture": "acestep-dit"}
    s = {"native": {"dit": "gguf-dit", "text_encoder": "qwen", "lm": "planner"}}
    assert native_models.apply_choice(s, {"dit": "transformer"})["native"] == {"dit": "transformer"}
    other15 = native_models.apply_choice(s, {"dit": "another-15"})["native"]
    assert other15 == {"dit": "another-15", "text_encoder": "qwen", "lm": "planner"}


@pytest.fixture
def engine_calls(monkeypatch):
    seen: dict = {}

    def fake_generate(self, model_path, request, out_path, **kw):
        seen["model_path"] = model_path
        import wave
        with wave.open(str(out_path), "wb") as w:
            w.setnchannels(2)
            w.setsampwidth(2)
            w.setframerate(48000)
            w.writeframes(b"\x01\x00\x02\x00" * 4800)
        return {"seconds": 3.0, "device": "cuda:0"}

    def kobold(*a, **k):
        raise AssertionError("an ACE-Step v1 job must not reach KoboldCpp")

    monkeypatch.setattr(runner.V1Runner, "generate", fake_generate)
    monkeypatch.setattr(music, "prepare", kobold)
    monkeypatch.setattr(music, "generate_wav", kobold)
    monkeypatch.setattr(shared, "after_job", lambda cancelled: None)
    return seen


def test_a_part_set_job_runs_on_the_v1_engine_with_every_part(tmp_path, registry, engine_calls):
    root = _upstream(tmp_path / "up")
    registry["transformer"] = _entry(root / "ace_step_transformer")
    s = {"backend": "native", "native": {"dit": "transformer"}, "plan": True}
    assert native.ensure_available(s)[0]
    assert native.status(s)["missing"] == []
    lines: list = []
    ok, msg = native.generate(s, "lofi", tmp_path / "t.wav", duration_seconds=3.0, seed=7,
                              on_progress=lines.append)
    assert ok, msg
    assert engine_calls["model_path"] == choice.job_source(s["native"]).source
    assert any(line.startswith("ACE-Step v1 from its parts:") for line in lines)


def test_a_job_with_a_missing_part_offers_the_official_part_set(tmp_path, registry, engine_calls):
    registry["lonely"] = _entry(_write(tmp_path / "lonely" / "t.safetensors", DIT))
    s = {"backend": "native", "native": {"dit": "lonely"}, "plan": True}
    assert native.refusal(s=s) is None
    ok, msg = native.ensure_available(s)
    assert not ok and "UMT5 text encoder, DCAE autoencoder, vocoder" in msg
    st = native.status(s)
    assert [m["file"] for m in st["missing"]] == [
        "umt5-base/model.safetensors", "music_dcae_f8c8/diffusion_pytorch_model.safetensors",
        "music_vocoder/diffusion_pytorch_model.safetensors", "umt5-base/tokenizer.json"]
    assert all(m["spec"] == f"{parts.OFFICIAL_REPO}@{parts.OFFICIAL_REVISION}:{m['file']}"
               and len(m["sha256"]) == 64 and m["size_bytes"] > 0 for m in st["missing"])
    assert st["missing_parts"] == ["UMT5 text encoder", "DCAE autoencoder", "vocoder"]
    from localm.media import native_offer
    offered = native_offer.from_music_status(s, st)["missing"]
    assert [o["source"]["spec"] for o in offered] == [m["spec"] for m in st["missing"]]
    assert "model_path" not in engine_calls


def test_only_the_missing_part_is_offered(tmp_path, registry):
    root = _upstream(tmp_path / "up", skip=("vocoder",))
    registry["transformer"] = _entry(root / "ace_step_transformer")
    st = native.status({"backend": "native", "native": {"dit": "transformer"}, "plan": True})
    assert [(m["file"], m["model_type"]) for m in st["missing"]] == [
        ("music_vocoder/diffusion_pytorch_model.safetensors", "vocoder")]
    assert st["missing"][0]["size_bytes"] == 206350988


def test_the_offered_files_land_where_the_transformer_finds_them(tmp_path):
    from localm.model_manager import pull
    models = tmp_path / "models"
    for role in ("dit", "umt5", "tokenizer", "dcae", "vocoder"):
        for file, _size, _sha, _t in parts.OFFICIAL_FILES[role]:
            folder, _, name = file.rpartition("/")
            target = pull.repo_folder_dir(models, parts.OFFICIAL_REPO, folder) / name
            shapes = {"dit": DIT, "umt5": UMT5, "dcae": DCAE, "vocoder": VOCODER}.get(role)
            if shapes is None:
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text("{}", encoding="utf-8")
            else:
                _write(target, shapes)
    transformer = models / "ACE-Music__ACE-Step-v1-3.5B" / "ace_step_transformer"
    found = parts.resolve(transformer / "diffusion_pytorch_model.safetensors", {}, {})
    assert found.missing == () and found.parts["tokenizer"].endswith("tokenizer.json")


def test_a_vocoder_chosen_for_an_acestep_15_job_is_refused(registry):
    s = {"backend": "native", "native": {"dit": "", "vocoder": "v"}, "plan": True}
    assert "vocoder slot applies to an ACE-Step v1 transformer" in native.refusal(s=s)


def test_the_loader_reads_each_part_from_its_own_file_under_its_prefix(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    half = _aio(tmp_path / "half.safetensors", ("dit", "umt5", "dcae"))
    voc = _write(tmp_path / "voc.safetensors", VOCODER)
    source = parts.resolve(half, {}, {"voc": _entry(voc)}).parts
    loads: dict = {}

    def fake_build(sources, device, dtype):
        for role, (handle, prefix) in sources.items():
            loads[role] = (handle, prefix, sorted(k for k in weights.names_of(handle)
                                                  if k.startswith(prefix) and k != parts.SPIECE_KEY))
        return ("dit", "umt5", "dcae", "vocoder")

    monkeypatch.setattr(weights, "_build_and_load", fake_build)
    monkeypatch.setattr(weights, "build_tokenizer", lambda spiece: ("spiece", len(spiece)))
    monkeypatch.setattr(weights, "_finish", lambda modules, tok: (modules, tok))
    modules, tok = weights.load_components(source, "cpu", None)
    assert loads["dit"][0] is loads["umt5"][0] is loads["dcae"][0]
    assert loads["vocoder"][0] is not loads["dit"][0]
    for role in ("dit", "umt5", "dcae"):
        assert loads[role][1] == AIO_PREFIX[role]
        assert loads[role][2] == sorted(AIO_PREFIX[role] + k for k in BY_ROLE[role])
    assert loads["vocoder"][1] == "" and loads["vocoder"][2] == sorted(VOCODER)
    assert tok == ("spiece", 8)


def test_the_header_checks_and_sizes_cover_every_part_file(tmp_path):
    source = parts.resolve(_upstream(tmp_path / "up") / "ace_step_transformer", {}, {}).parts
    weights.check_checkpoint(source)
    umt5_values = sum(math.prod(v) for v in UMT5.values())
    expected = (sum(math.prod(v) * 2 for r in ("dit", "dcae", "vocoder") for v in BY_ROLE[r].values())
                + umt5_values * 2)
    assert parts.source_bytes(source) == expected
    assert weights.float32_bytes(source) == 4 * sum(
        math.prod(v) for shapes in BY_ROLE.values() for v in shapes.values())
    bad = _write(tmp_path / "bad" / "music_vocoder" / "diffusion_pytorch_model.safetensors",
                 VOCODER, "F4")
    with pytest.raises(V1Error, match="F4"):
        weights.check_checkpoint(dict(source, vocoder=str(bad)))


def test_the_tokenizer_json_truncates_like_the_checkpoint_tokenizer(tmp_path):
    pytest.importorskip("tokenizers")
    from tokenizers import Tokenizer, models, pre_tokenizers, processors
    tok = Tokenizer(models.WordLevel({"<pad>": 0, "</s>": 1, "<unk>": 2, "a": 3}, unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok.post_processor = processors.TemplateProcessing(single="$A </s>",
                                                       special_tokens=[("</s>", 1)])
    path = tmp_path / "tokenizer.json"
    tok.save(str(path))
    loaded = weights._tokenizer_from_source(str(path), {})
    ids = loaded.encode("a " * 400).ids
    assert len(ids) == weights.TAG_MAX_TOKENS and ids[-1] == 1


def test_cli_music_runs_a_transformer_from_its_parts(tmp_path, registry, engine_calls, cli_runner,
                                                     monkeypatch):
    import localm.image_gen.comfy as comfy
    import localm.music_gen as music_gen
    from localm.cli import main
    from localm.media import comfy_client

    def never(*a, **k):
        raise AssertionError("the ComfyUI path ran for a native job")

    monkeypatch.setattr(comfy, "ensure_comfy", never)
    monkeypatch.setattr(music_gen, "generate_music", never)
    monkeypatch.setattr(comfy_client, "_comfy_alive", lambda *a, **k: False)
    monkeypatch.setattr(native, "free_vram", lambda s: True)
    registry["transformer"] = _entry(_upstream(tmp_path / "up") / "ace_step_transformer")
    out = tmp_path / "song.wav"
    result = cli_runner.invoke(main, ["music", "lofi", "-d", "5", "-o", str(out), "--seed", "9",
                                      "--diffusion-model", "transformer"])
    assert result.exit_code == 0, result.output
    assert engine_calls["model_path"] == choice.job_source({"dit": "transformer"}).source
    assert isinstance(engine_calls["model_path"], dict)


def test_a_truncated_or_oversized_file_in_the_registry_does_not_break_the_music_list(tmp_path):
    tiny = tmp_path / "tiny.safetensors"
    tiny.write_bytes(b"\x01\x02\x03")
    huge = tmp_path / "huge.safetensors"
    huge.write_bytes(struct.pack("<Q", 1 << 62) + b"{}")
    assert parts.roles_of(tiny) == {} and parts.roles_of(huge) == {}
    reg = {"tiny": _entry(tiny), "huge": _entry(huge),
           "transformer": _entry(_upstream(tmp_path / "up") / "ace_step_transformer")}
    dits = [row["name"] for row in native_models.music_options(reg)["dit"]]
    assert dits == ["transformer"]
