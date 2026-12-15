# SPDX-License-Identifier: AGPL-3.0-or-later
"""ACE-Step v1 on the native music backend: the picker data, the routing between the
two engines, the refusals and the sidecar."""

from __future__ import annotations

import json
import os
import shutil
import struct
from pathlib import Path

import pytest

from localm.media import native_models, native_offer
from localm.media.acestep_v1 import runner, shared
from localm.media.koboldcpp import music
from localm.plugins.builtin.music import backend as music_backend
from localm.plugins.builtin.music.backends import native

V1_TENSORS = [
    "text_encoders.umt5base.logit_scale",
    "model.diffusion_model.genre_embedder.weight",
    "model.diffusion_model.lyric_embs.weight",
    "model.diffusion_model.final_layer.linear.bias",
]
V1_DIT_ONLY = V1_TENSORS[1:3]


def _safetensors(path: Path, names) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    header, offset = {"__metadata__": {}}, 0
    for n in names:
        header[n] = {"dtype": "F16", "shape": [1], "data_offsets": [offset, offset + 2]}
        offset += 2
    raw = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(raw)) + raw + b"\x00" * offset)
    return path


def _entry(path: Path) -> dict:
    return {"path": str(path), "model_type": "diffusion-unet"}


@pytest.fixture
def reg(tmp_path, monkeypatch):
    registry = {"ace_step_v1_3.5b": _entry(_safetensors(tmp_path / "a" / "ace_step_v1_3.5b.safetensors", V1_TENSORS))}
    import localm.config as cfgmod
    monkeypatch.setattr(cfgmod, "load_registry", lambda: registry)
    monkeypatch.setattr("localm.plugins.lookup.is_available", lambda name: True)
    monkeypatch.setattr(runner, "check_dependencies", lambda *a, **k: None)
    return registry


V1_SETTINGS = {"backend": "native", "native": {"dit": "ace_step_v1_3.5b"}, "plan": True}


@pytest.fixture
def calls(monkeypatch):
    counts = {"runner": 0, "kobold_prepare": 0, "kobold_generate": 0}

    def fake_generate(self, model_path, request, out_path, **kw):
        counts["runner"] += 1
        counts["request"] = request
        import wave
        with wave.open(str(out_path), "wb") as w:
            w.setnchannels(2)
            w.setsampwidth(2)
            w.setframerate(48000)
            w.writeframes(b"\x01\x00\x02\x00" * 4800)
        return {"seconds": 3.0, "device": "cuda:0"}

    def fake_prepare(*a, **k):
        counts["kobold_prepare"] += 1
        return "vulkan", {}

    def fake_wav(*a, **k):
        counts["kobold_generate"] += 1
        raise music.NativeMusicError("kobold must not run")

    monkeypatch.setattr(runner.V1Runner, "generate", fake_generate)
    monkeypatch.setattr(music, "prepare", fake_prepare)
    monkeypatch.setattr(music, "generate_wav", fake_wav)
    monkeypatch.setattr(shared, "after_job", lambda cancelled: None)
    return counts


def test_v1_file_is_offered_as_runnable(reg):
    rows = native_models.music_options(reg)["dit"]
    assert rows == [{"name": "ace_step_v1_3.5b", "file": "ace_step_v1_3.5b.safetensors",
                     "engine": "acestep-v1"}]
    assert native_models.unsupported_music(reg) == []


def test_two_real_copies_at_two_paths_show_one_row(reg, tmp_path):
    second = _safetensors(tmp_path / "b" / "ace_step_v1_3.5b.safetensors", V1_TENSORS)
    reg["ace_step_v1_3.5b-2"] = _entry(second)
    assert os.path.realpath(reg["ace_step_v1_3.5b"]["path"]) != os.path.realpath(str(second))
    rows = native_models.music_options(reg)["dit"]
    assert [r["name"] for r in rows] == ["ace_step_v1_3.5b"]
    assert native_models.unsupported_music(reg) == []


def test_same_file_via_two_path_spellings_is_one_row(reg, tmp_path):
    spelled = str(tmp_path / "a" / ".." / "a" / "ace_step_v1_3.5b.safetensors")
    reg["alias"] = {"path": spelled, "model_type": "diffusion-unet"}
    assert [r["name"] for r in native_models.music_options(reg)["dit"]] == ["ace_step_v1_3.5b"]


def test_v1_job_gets_no_default_gguf_offer(reg):
    assert native_offer.job_missing("music", native, dict(V1_SETTINGS)) == []
    st = native.status(dict(V1_SETTINGS))
    assert st["runtime"]["engine"] == "acestep-v1" and st["missing"] == []


def test_v1_routes_to_the_runner_and_kobold_is_never_called(reg, calls, tmp_path):
    ok, msg = native.ensure_available(dict(V1_SETTINGS))
    assert ok, msg
    ok, msg = native.generate(dict(V1_SETTINGS), "lofi", tmp_path / "t.wav", lyrics=None,
                              duration_seconds=3.0, seed=7)
    assert ok, msg
    assert (calls["runner"], calls["kobold_prepare"], calls["kobold_generate"]) == (1, 0, 0)


def test_a_1_5_job_routes_to_kobold_and_never_to_the_runner(reg, calls, tmp_path):
    s = {"backend": "native", "native": {}, "plan": True}
    native.ensure_available(s)
    native.generate(s, "lofi", tmp_path / "t.wav", duration_seconds=3.0, seed=7)
    assert calls["runner"] == 0 and calls["kobold_prepare"] == 1 and calls["kobold_generate"] == 1


def test_mixed_v1_dit_and_15_encoder_is_refused(reg):
    reg["umt5"] = _entry(Path("x.gguf"))
    with pytest.raises(ValueError, match="text_encoder"):
        native_models.validate_choice({"dit": "ace_step_v1_3.5b", "text_encoder": "umt5"}, "music", reg)
    assert native_models.validate_choice({"dit": "ace_step_v1_3.5b"}, "music", reg) == {"dit": "ace_step_v1_3.5b"}


def test_v1_shift_and_lyrics_strength_reach_the_engine_and_the_sidecar(reg, calls, tmp_path):
    out = tmp_path / "t.wav"
    ok, msg = native.generate(dict(V1_SETTINGS), "lofi", out, shift=2.0, lyrics_strength=1.5,
                              duration_seconds=3.0)
    assert ok, msg
    assert calls["request"]["options"]["shift"] == 2.0 and calls["request"]["options"]["lyrics_strength"] == 1.5
    sidecar = json.loads(Path(str(out) + ".json").read_text(encoding="utf-8"))
    assert sidecar["shift"] == 2.0 and sidecar["lyrics_strength"] == 1.5


def test_v1_accepts_lyrics_strength_but_a_1_5_job_still_refuses_it_and_both_refuse_a_sampler(reg):
    v1 = dict(V1_SETTINGS)
    assert native.refusal(lyrics_strength=1.2, s=v1) is None
    assert "lyrics strength" in native.refusal(lyrics_strength=1.2, s={"native": {}})
    assert native.refusal(sampler_name="heun", s=v1) is None
    assert "samplers are euler, heun, pingpong" in native.refusal(sampler_name="euler_ancestral", s=v1)
    assert "no separate sigma scheduler" in native.refusal(scheduler="karras", s=v1)
    assert "sampler" in native.refusal(sampler_name="euler", s={"native": {}})
    assert "apply when an ACE-Step v1 checkpoint" in native.refusal(acestep_v1={"omega": 5}, s={"native": {}})
    assert native.refusal(acestep_v1={"omega": 5}, s=v1) is None


def test_v1_sampler_and_every_reference_option_reach_the_engine_and_the_sidecar(reg, calls, tmp_path):
    out = tmp_path / "t.wav"
    chosen = {"guidance_type": "cfg_star", "omega": 4.0, "guidance_interval": 0.8, "guidance_decay": 0.5,
              "min_guidance": 2.0, "text_guidance": 2.0, "lyric_guidance": 3.0, "erg_tag": False,
              "erg_lyric": False, "erg_diffusion": False}
    ok, msg = native.generate(dict(V1_SETTINGS), "lofi", out, sampler_name="pingpong",
                              acestep_v1=chosen, duration_seconds=3.0)
    assert ok, msg
    sent = calls["request"]["options"]
    assert sent["scheduler"] == "pingpong" and all(sent[k] == v for k, v in chosen.items())
    sidecar = json.loads(Path(str(out) + ".json").read_text(encoding="utf-8"))
    assert sidecar["acestep_v1"] == json.loads(json.dumps(sent))


def test_an_option_the_reference_cannot_take_is_reported_not_run(reg, calls, tmp_path):
    ok, msg = native.generate(dict(V1_SETTINGS), "lofi", tmp_path / "t.wav",
                              acestep_v1={"guidance_interval": 3.0}, duration_seconds=3.0)
    assert not ok and "guidance interval" in msg and calls["runner"] == 0


def test_v1_planner_note_is_announced(reg, calls, tmp_path):
    lines = []
    s = {"backend": "native", "native": {"dit": "ace_step_v1_3.5b", "plan": True}, "plan": True}
    ok, _ = native.generate(s, "lofi", tmp_path / "u.wav", on_progress=lines.append, duration_seconds=3.0)
    assert ok and any("no planner" in line for line in lines)


def test_incomplete_v1_names_the_missing_parts(tmp_path):
    p = _safetensors(tmp_path / "dit_only.safetensors", V1_DIT_ONLY)
    out = native_models.unsupported_music({"dit_only": _entry(p)})
    assert len(out) == 1 and "text encoder" in out[0]["reason"] and "vocoder" in out[0]["reason"]
    assert "works in ComfyUI only" not in out[0]["reason"]


def test_v1_sidecar_has_no_planner_key(reg, calls, tmp_path):
    out = tmp_path / "t.wav"
    ok, msg = native.generate(dict(V1_SETTINGS), "lofi", out, duration_seconds=3.0, seed=7,
                              steps=12, cfg=5.0)
    assert ok, msg
    sidecar = json.loads(Path(str(out) + ".json").read_text(encoding="utf-8"))
    assert "planner" not in sidecar and sidecar["backend"] == "native (acestep-v1 torch)"
    assert sidecar["steps"] == 12 and sidecar["cfg"] == 5.0
    assert calls["request"]["options"]["steps"] == 12 and calls["request"]["options"]["guidance"] == 5.0


def test_prepare_and_apply_choice_set_the_engine(reg, monkeypatch):
    s = {"backend": "native", "native": {}, "plan": True}
    monkeypatch.setattr("localm.plugins.media_config.resolve_config", lambda *a, **k: ({}, None))
    monkeypatch.setattr(native, "vram_estimate_bytes", lambda s: 1)
    music_backend._set_vram_estimate(s, {})
    assert s["native_engine"] == "koboldcpp"
    chosen = music_backend.apply_job_choice(s, {"dit": "ace_step_v1_3.5b"}, {})
    assert chosen["native_engine"] == "acestep_v1" and s["native_engine"] == "koboldcpp"


def test_v1_estimate_is_the_file_size_plus_decode_and_sampling(reg):
    size = Path(reg["ace_step_v1_3.5b"]["path"]).stat().st_size
    from localm.media.acestep_v1 import engine
    assert native.vram_estimate_bytes(dict(V1_SETTINGS)) == engine.estimate_bytes(size) > size


def test_free_vram_stops_both_engines(monkeypatch):
    stopped = []
    from localm.media.koboldcpp import server
    monkeypatch.setattr(server, "stop", lambda *a, **k: stopped.append("koboldcpp"))
    monkeypatch.setattr(shared, "free", lambda *a, **k: stopped.append("v1") or True)
    assert native.free_vram({}) is True
    assert stopped == ["koboldcpp", "v1"]


def test_missing_dependency_is_reported_not_hidden(reg, monkeypatch):
    def refuse(*a, **k):
        raise runner.V1Error("ACE-Step v1 music needs the Python package diffusers; add PyTorch")
    monkeypatch.setattr(runner, "check_dependencies", refuse)
    ok, msg = native.ensure_available(dict(V1_SETTINGS))
    assert not ok and "diffusers" in msg


def test_cli_music_passes_every_v1_option_and_the_diffusion_model(reg, calls, cli_runner, tmp_path, monkeypatch):
    import localm.image_gen.comfy as comfy
    import localm.music_gen as music_gen
    from localm.media import comfy_client
    from localm.cli import main

    def never(*a, **k):
        raise AssertionError("the ComfyUI path ran for a native job")

    monkeypatch.setattr(comfy, "ensure_comfy", never)
    monkeypatch.setattr(music_gen, "generate_music", never)
    monkeypatch.setattr(comfy_client, "_comfy_alive", lambda *a, **k: False)
    monkeypatch.setattr(native, "free_vram", lambda s: True)
    out = tmp_path / "song.wav"
    result = cli_runner.invoke(main, [
        "music", "lofi", "-d", "5", "-o", str(out), "--seed", "9", "--steps", "10", "--cfg", "6",
        "--diffusion-model", "ace_step_v1_3.5b", "--shift", "2", "--sampler", "heun",
        "--lyrics-strength", "1.5", "--guidance-type", "cfg", "--omega", "4", "--guidance-interval", "0.8",
        "--guidance-decay", "0.5", "--min-guidance", "2", "--text-guidance", "2", "--lyric-guidance", "3",
        "--no-erg-tag", "--no-erg-lyric", "--no-erg-diffusion"])
    assert result.exit_code == 0, result.output
    sent = calls["request"]["options"]
    assert (sent["steps"], sent["guidance"], sent["shift"], sent["scheduler"], sent["lyrics_strength"]) == (
        10, 6.0, 2.0, "heun", 1.5)
    assert (sent["guidance_type"], sent["omega"], sent["guidance_interval"], sent["guidance_decay"],
            sent["min_guidance"], sent["text_guidance"], sent["lyric_guidance"]) == ("cfg", 4.0, 0.8, 0.5, 2.0, 2.0, 3.0)
    assert (sent["erg_tag"], sent["erg_lyric"], sent["erg_diffusion"]) == (False, False, False)
    assert calls["runner"] == 1 and calls["kobold_prepare"] == 0


def test_cli_music_refuses_a_diffusion_model_that_is_not_registered(reg, cli_runner, tmp_path):
    from localm.cli import main
    result = cli_runner.invoke(main, ["music", "lofi", "-o", str(tmp_path / "x.wav"), "--diffusion-model", "nope"])
    assert result.exit_code == 2 and "not a registered model" in result.output


def test_repl_generate_music_runs_a_v1_default_model_on_the_v1_engine(reg, calls, tmp_path, monkeypatch):
    import io

    from rich.console import Console

    import localm.image_gen.comfy as comfy
    import localm.music_gen as music_gen
    from localm.cli import chat
    from localm.media import comfy_client

    def never(*a, **k):
        raise AssertionError("the ComfyUI path ran for a native job")

    monkeypatch.setattr(comfy, "ensure_comfy", never)
    monkeypatch.setattr(music_gen, "generate_music", never)
    monkeypatch.setattr(comfy_client, "_comfy_alive", lambda *a, **k: False)
    monkeypatch.setattr(native, "free_vram", lambda s: True)
    monkeypatch.setenv("LOCALM_MODE", "log")
    original = music_backend.settings
    monkeypatch.setattr(music_backend, "settings", lambda cfg: dict(
        original(cfg), backend="native", native={"dit": "ace_step_v1_3.5b"}))

    class Engine:
        unloaded = 0

        def unload(self):
            Engine.unloaded += 1

    console = Console(file=io.StringIO(), width=200)
    chat._cmd_generate_media("generate-music", "happy lo-fi", Engine(), console, tmp_path)
    assert len(list((tmp_path / "gui_music").glob("*_cli.wav"))) == 1 and Engine.unloaded == 1
    assert calls["runner"] == 1 and calls["kobold_prepare"] == 0
    assert "Track saved to" in console.file.getvalue()


def test_the_refusal_names_a_value_the_reference_cannot_take_before_any_work(reg):
    s = dict(V1_SETTINGS)
    msg = native.refusal(s=s, sampler_name="heun", acestep_v1={"oss_steps": [4, 8]})
    assert msg and "heun" in msg and "step list" in msg
    assert "guidance interval" in native.refusal(s=s, acestep_v1={"guidance_interval": 3.0})
    assert "lyrics strength" in native.refusal(s=s, lyrics_strength=11.0)
    assert "shift" in native.refusal(s=s, shift=0.0)
    assert native.refusal(s=s, sampler_name="pingpong", steps=20, cfg=7.0, shift=2.0, lyrics_strength=2.0,
                          acestep_v1={"oss_steps": [4, 8], "guidance_type": "cfg"}) is None


def test_a_settings_value_that_is_a_file_path_routes_to_the_v1_engine(reg, tmp_path):
    path = reg["ace_step_v1_3.5b"]["path"]
    from localm.media.acestep_v1 import choice
    assert choice.checkpoint_for(path, reg) == Path(path)
    assert native._engine({"native": {"dit": path}}) == "acestep_v1"
    other = _safetensors(tmp_path / "elsewhere" / "copy.safetensors", V1_TENSORS)
    assert choice.checkpoint_for(str(other), reg) == other
    assert choice.checkpoint_for(str(tmp_path / "missing.safetensors"), reg) is None


def test_comfyui_refuses_the_v1_options():
    refusal = music_backend._COMFY_REF.refusal
    assert "native backend only" in refusal(acestep_v1={"omega": 5.0}, sampler_name=None)
    assert refusal(sampler_name="euler", lyrics_strength=1.0) is None


def test_freeing_vram_reports_a_v1_worker_that_survived(monkeypatch):
    from localm.media.koboldcpp import server
    monkeypatch.setattr(server, "stop", lambda: None)
    monkeypatch.setattr(shared, "free", lambda cancel_check=None: False)
    assert native.free_vram({}) is False
    monkeypatch.setattr(shared, "free", lambda cancel_check=None: True)
    assert native.free_vram({}) is True


def test_refusal_names_a_song_length_the_engine_cannot_make(reg):
    s = dict(V1_SETTINGS)
    assert "3 to 240 seconds" in native.refusal(s=s, duration_seconds=300.0)
    assert "3 to 240 seconds" in native.refusal(s=s, duration_seconds=1.0)
    assert native.refusal(s=s, duration_seconds=240.0) is None


def test_the_route_refuses_before_any_handover(reg, tmp_path, monkeypatch, calls):
    from fastapi.testclient import TestClient
    from tests.test_music_native_backend import _key, _music_app
    touched = []
    for name in ("release_other_native_media", "unload_chat_for_media"):
        monkeypatch.setattr(f"localm.vram.{name}", lambda *a, _n=name, **k: touched.append(_n))
    app = _music_app(tmp_path, monkeypatch)
    h = _key(["music"])
    base = {"tags": "lofi", "native_models": {"dit": "ace_step_v1_3.5b"}}
    with TestClient(app) as c:
        for extra, words in (({"duration_seconds": 300}, "3 to 240 seconds"),
                             ({"duration_seconds": 10, "cfg": -5}, "guidance"),
                             ({"duration_seconds": 10, "shift": 500}, "shift")):
            r = c.post("/api/music", headers=h, json={**base, **extra})
            assert r.status_code == 400 and words in r.json()["detail"], r.text
    assert touched == [] and calls["runner"] == 0
