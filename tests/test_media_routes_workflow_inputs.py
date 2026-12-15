# SPDX-License-Identifier: AGPL-3.0-or-later
"""The /api/video, /api/imagine and /api/music handlers hand end_image, images,
workflow_inputs and the caller's owner status to a ComfyUI backend's generate."""

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from fastapi import HTTPException

from localm.media import paths as media_paths
from localm.plugins.builtin.image import plug as image_plug
from localm.plugins.builtin.music import plug as music_plug
from localm.plugins.builtin.video import plug as video_plug


class _Job:
    cancel_requested = False

    def __init__(self):
        self.lines = []
        self.result = None

    def push(self, ev):
        self.lines.append(ev)

    def progress(self, **k):
        pass

    def mark_outcome(self, status):
        pass

    def cancel(self):
        pass


def _drive(monkeypatch, plug, handler, req, *, owner, tmp_path, real_backend=False,
           native=False):
    """Run *handler* for *req* as a caller whose owner status is *owner*, run the
    job it starts, and return the kwargs the backend's generate received. With
    *real_backend* the plugin's own ComfyUI backend runs instead, and the job's
    lines are returned."""
    s = {"reload_after": False, "warning": "", "api_url": "http://127.0.0.1:8188",
         "backend": "comfy", "launch_cmd": "", "workdir": "", "output_dir": ""}
    monkeypatch.setattr(media_paths, "check_input_image", lambda raw, may_use=None: Path(raw))
    monkeypatch.setattr(plug, "_host", SimpleNamespace(caller_is_owner=lambda request: owner))
    monkeypatch.setattr(plug._backend, "settings", lambda cfg: s)
    if native:
        monkeypatch.setattr(plug._backend, "supports",
                            lambda s, name: name == "SUPPORTS_JOB_OPTIONS")
        monkeypatch.setattr(plug._backend, "apply_job_choice", lambda s, choice, cfg: s)
    elif not real_backend:
        monkeypatch.setattr(plug._backend, "supports", lambda s, name: False)
    if hasattr(plug._backend, "prepare_for_job"):
        monkeypatch.setattr(plug._backend, "prepare_for_job", lambda s, cfg: s)
    monkeypatch.setattr(plug._backend, "ensure_available",
                        lambda s, on_progress=None: (True, "up"))
    monkeypatch.setattr("localm.vram.decide_media_swap", lambda s: False)
    out = tmp_path / "out.bin"
    monkeypatch.setattr(plug.gallery, "job_output_path", lambda job, kind, name, keep: out)
    seen = {}

    def generate(s, prompt, out_path, **k):
        seen.update(k)
        return False, "stopped by the test"
    if not real_backend:
        monkeypatch.setattr(plug._backend, "generate", generate)
    captured = {}

    class _Jobs:
        def start_fn(self, kind, fn, result_path=None, owner=None, label=None):
            captured["fn"] = fn
            return MagicMock(id="job1")

    request = MagicMock()
    request.app.state.jobs = _Jobs()
    request.app.state.self_url = "http://127.0.0.1:8642/v1"
    request.app.state.instance_token = None
    request.headers = {}
    request.cookies = {}
    asyncio.run(handler(req, request))
    job = _Job()
    captured["fn"](job)
    if real_backend:
        return [ev.get("text", "") for ev in job.lines if isinstance(ev, dict)]
    assert seen, "the backend's generate was not called"
    return seen


@pytest.mark.parametrize("owner", [False, True])
def test_video_route_passes_end_image_inputs_fields_and_owner(monkeypatch, tmp_path, owner):
    req = video_plug.VideoRequest(prompt="p", input_image="s.png", end_image="e.png",
                                  images={"Style": "st.png"},
                                  workflow_inputs={"6": {"shift": 7.5}})
    seen = _drive(monkeypatch, video_plug, video_plug.video, req, owner=owner, tmp_path=tmp_path)
    assert seen["owner"] is owner
    assert seen["images"] == {"Style": Path("st.png"), "end_image": Path("e.png")}
    assert seen["workflow_inputs"] == {"6": {"shift": 7.5}}
    assert seen["input_image"] == Path("s.png")


@pytest.mark.parametrize("owner", [False, True])
def test_image_route_passes_inputs_fields_and_owner(monkeypatch, tmp_path, owner):
    req = image_plug.ImagineRequest(prompt="p", images={"Mask": "m.png"},
                                    workflow_inputs={"3": {"denoise": 0.5}})
    seen = _drive(monkeypatch, image_plug, image_plug.imagine, req, owner=owner,
                  tmp_path=tmp_path)
    assert seen["owner"] is owner
    assert seen["images"] == {"Mask": Path("m.png")}
    assert seen["workflow_inputs"] == {"3": {"denoise": 0.5}}


@pytest.mark.parametrize("owner", [False, True])
def test_music_route_passes_inputs_fields_and_owner(monkeypatch, tmp_path, owner):
    req = music_plug.MusicRequest(tags="t", reference_audio="r.wav",
                                  workflow_inputs={"5": {"seconds": 30}})
    seen = _drive(monkeypatch, music_plug, music_plug.music, req, owner=owner,
                  tmp_path=tmp_path)
    assert seen["owner"] is owner
    assert seen["images"] == {"reference_audio": Path("r.wav")}
    assert seen["workflow_inputs"] == {"5": {"seconds": 30}}


def test_music_reference_audio_given_twice_is_refused(monkeypatch, tmp_path):
    req = music_plug.MusicRequest(tags="t", reference_audio="r.wav",
                                  images={"reference_audio": "other.wav"})
    with pytest.raises(HTTPException) as exc:
        _drive(monkeypatch, music_plug, music_plug.music, req, owner=True, tmp_path=tmp_path)
    assert exc.value.status_code == 400 and "reference_audio" in exc.value.detail


FIXTURES = Path(__file__).parent / "fixtures" / "comfy"


def _stub_comfy(monkeypatch, gen, tmp_path, workflow, info):
    """Point generator module *gen* at *workflow* and *info* with ComfyUI up, and
    return the list of graphs submitted to it."""
    wf = tmp_path / "wf.json"
    wf.write_text(json.dumps(workflow), encoding="utf-8")
    monkeypatch.setattr(gen, "workflow_path", lambda: wf)
    monkeypatch.setattr(gen, "ensure_comfy", lambda *a, **k: (True, ""))
    monkeypatch.setattr(gen._comfy_client, "comfy_object_info", lambda url, **k: info)
    monkeypatch.setattr(gen, "preflight_models", lambda *a, **k: (True, ""))
    submitted = []
    monkeypatch.setattr(gen, "comfy_submit_prompt",
                        lambda url, graph: submitted.append(graph) or ("error", "stop"))
    return submitted


_UPSCALE_INFO = {"LatentUpscaleBy": {
    "input": {"required": {"samples": ["LATENT"],
                           "upscale_method": [["nearest-exact", "bilinear"], {}],
                           "scale_by": ["FLOAT", {"default": 1.5, "min": 0.01, "max": 8.0}]}},
    "output": ["LATENT"], "output_name": ["LATENT"], "output_node": False}}


def _flf_with_upscale():
    wf = json.loads((FIXTURES / "wan22_flf_api.json").read_text(encoding="utf-8"))
    info = json.loads((FIXTURES / "wan22_flf_object_info.json").read_text(encoding="utf-8"))
    info.update(_UPSCALE_INFO)
    wf["50"] = {"class_type": "LatentUpscaleBy",
                "inputs": {"samples": ["10", 2], "upscale_method": "nearest-exact",
                           "scale_by": 1.0}}
    wf["11"]["inputs"]["latent_image"] = ["50", 0]
    return wf, info


@pytest.mark.parametrize("fields, word", [
    ({"10": {"length": 16384}}, "at most"),
    ({"50": {"scale_by": 8.0}}, "only by the owner"),
])
def test_video_route_refuses_a_non_owner_field_past_its_bounds(monkeypatch, tmp_path,
                                                               fields, word):
    from localm.video_gen import comfy as gen
    wf, info = _flf_with_upscale()
    submitted = _stub_comfy(monkeypatch, gen, tmp_path, wf, info)
    for name in ("s.png", "e.png"):
        (tmp_path / name).write_bytes(b"\x89PNG\r\n\x1a\n")
    req = video_plug.VideoRequest(prompt="p", input_image=str(tmp_path / "s.png"),
                                  end_image=str(tmp_path / "e.png"), workflow_inputs=fields)
    lines = _drive(monkeypatch, video_plug, video_plug.video, req, owner=False,
                   tmp_path=tmp_path, real_backend=True)
    assert any(word in line for line in lines), lines
    assert submitted == []


def _image_graph():
    wf = {
        "4": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "m.safetensors"}},
        "6": {"class_type": "CLIPTextEncode", "inputs": {"text": "", "clip": ["4", 1]}},
        "7": {"class_type": "CLIPTextEncode", "inputs": {"text": "", "clip": ["4", 1]}},
        "5": {"class_type": "EmptyLatentImage",
              "inputs": {"width": 512, "height": 512, "batch_size": 1}},
        "10": {"class_type": "LatentUpscaleBy",
               "inputs": {"samples": ["5", 0], "upscale_method": "nearest-exact",
                          "scale_by": 1.0}},
        "3": {"class_type": "KSampler",
              "inputs": {"model": ["4", 0], "positive": ["6", 0], "negative": ["7", 0],
                         "latent_image": ["10", 0], "seed": 1, "steps": 20, "cfg": 7.0,
                         "sampler_name": "euler", "scheduler": "normal", "denoise": 1.0}},
        "8": {"class_type": "VAEDecode", "inputs": {"samples": ["3", 0], "vae": ["4", 2]}},
        "9": {"class_type": "SaveImage", "inputs": {"images": ["8", 0], "filename_prefix": "x"}},
    }
    big = {"min": 16, "max": 16384}
    info = {
        "CheckpointLoaderSimple": {"input": {"required": {"ckpt_name": [["m.safetensors"], {}]}},
                                   "output": ["MODEL", "CLIP", "VAE"],
                                   "output_name": ["MODEL", "CLIP", "VAE"], "output_node": False},
        "CLIPTextEncode": {"input": {"required": {"text": ["STRING", {"multiline": True}],
                                                  "clip": ["CLIP"]}},
                           "output": ["CONDITIONING"], "output_name": ["CONDITIONING"],
                           "output_node": False},
        "EmptyLatentImage": {"input": {"required": {
            "width": ["INT", big], "height": ["INT", big],
            "batch_size": ["INT", {"min": 1, "max": 4096}]}},
            "output": ["LATENT"], "output_name": ["LATENT"], "output_node": False},
        "KSampler": {"input": {"required": {
            "model": ["MODEL"], "positive": ["CONDITIONING"], "negative": ["CONDITIONING"],
            "latent_image": ["LATENT"], "seed": ["INT", {"min": 0, "max": 2 ** 64 - 1}],
            "steps": ["INT", {"min": 1, "max": 10000}],
            "cfg": ["FLOAT", {"min": 0.0, "max": 100.0}],
            "sampler_name": [["euler", "dpmpp_2m"], {}], "scheduler": [["normal", "karras"], {}],
            "denoise": ["FLOAT", {"min": 0.0, "max": 1.0}]}},
            "output": ["LATENT"], "output_name": ["LATENT"], "output_node": False},
        "VAEDecode": {"input": {"required": {"samples": ["LATENT"], "vae": ["VAE"]}},
                      "output": ["IMAGE"], "output_name": ["IMAGE"], "output_node": False},
        "SaveImage": {"input": {"required": {"images": ["IMAGE"],
                                             "filename_prefix": ["STRING", {}]}},
                      "output": [], "output_name": [], "output_node": True},
        **_UPSCALE_INFO,
    }
    return wf, info


@pytest.mark.parametrize("fields, word", [
    ({"5": {"width": 16384}}, "at most"),
    ({"5": {"batch_size": 64}}, "at most"),
    ({"10": {"scale_by": 8.0}}, "only by the owner"),
])
def test_image_route_refuses_a_non_owner_field_past_its_bounds(monkeypatch, tmp_path,
                                                               fields, word):
    from localm.image_gen import comfy as gen
    wf, info = _image_graph()
    submitted = _stub_comfy(monkeypatch, gen, tmp_path, wf, info)
    req = image_plug.ImagineRequest(prompt="p", workflow_inputs=fields)
    lines = _drive(monkeypatch, image_plug, image_plug.imagine, req, owner=False,
                   tmp_path=tmp_path, real_backend=True)
    assert any(word in line for line in lines), lines
    assert submitted == []


def test_image_route_takes_an_owner_field_and_a_harmless_guest_field(monkeypatch, tmp_path):
    from localm.image_gen import comfy as gen
    wf, info = _image_graph()
    submitted = _stub_comfy(monkeypatch, gen, tmp_path, wf, info)
    req = image_plug.ImagineRequest(prompt="p", workflow_inputs={"3": {"sampler_name": "dpmpp_2m"}})
    _drive(monkeypatch, image_plug, image_plug.imagine, req, owner=False, tmp_path=tmp_path,
           real_backend=True)
    assert len(submitted) == 1 and submitted[0]["3"]["inputs"]["sampler_name"] == "dpmpp_2m"
    req = image_plug.ImagineRequest(prompt="p", workflow_inputs={"10": {"scale_by": 8.0}})
    _drive(monkeypatch, image_plug, image_plug.imagine, req, owner=True, tmp_path=tmp_path,
           real_backend=True)
    assert len(submitted) == 2 and submitted[1]["10"]["inputs"]["scale_by"] == 8.0


def test_video_route_sends_the_end_image_to_the_native_backend(monkeypatch, tmp_path):
    req = video_plug.VideoRequest(prompt="p", input_image="s.png", end_image="e.png")
    seen = _drive(monkeypatch, video_plug, video_plug.video, req, owner=True,
                  tmp_path=tmp_path, native=True)
    assert seen["end_image"] == Path("e.png") and seen["input_image"] == Path("s.png")
    assert "images" not in seen and "workflow_inputs" not in seen


def test_video_route_refuses_other_files_on_the_native_backend(monkeypatch, tmp_path):
    req = video_plug.VideoRequest(prompt="p", images={"Style": "st.png"})
    with pytest.raises(AssertionError, match="generate was not called"):
        _drive(monkeypatch, video_plug, video_plug.video, req, owner=True, tmp_path=tmp_path,
               native=True)


def test_video_route_sends_loras_to_the_comfyui_backend(monkeypatch, tmp_path):
    import localm.config as cfg
    monkeypatch.setattr(cfg, "load_registry", lambda: {
        "style": {"model_type": "lora", "path": str(tmp_path / "style.safetensors")}})
    req = video_plug.VideoRequest(prompt="p", loras=[{"name": "style", "strength": 0.6}])
    seen = _drive(monkeypatch, video_plug, video_plug.video, req, owner=True, tmp_path=tmp_path)
    assert seen["loras"] == [{"name": "style", "strength": 0.6}]
