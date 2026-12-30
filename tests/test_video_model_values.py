# SPDX-License-Identifier: AGPL-3.0-or-later
"""A clip without a frame rate, steps, CFG or size of its own gets those of the model that
runs, on the built-in engine; on ComfyUI it keeps the workflow's own frame rate."""

import json
import time
from pathlib import Path
from unittest.mock import patch

import pytest

from localm.media import backend_choice, comfy_client
from localm.media import comfy_import as ci
from localm.media.comfy_client import video_rates
from localm.media.sdcpp import families, shared
from localm.media.sdcpp import runtime as sd_runtime
from localm.plugins.builtin.video import backend as video_backend
from localm.plugins.builtin.video.backends import native
from localm.video_gen import comfy
from tests.test_comfy_import import _ui
from tests.test_sdcpp_families import WAN21_I2V, WAN21_T2V, WAN22_5B, write_safetensors
from tests.test_sdcpp_gpu_reset_limit import pin_rx6900xt
from tests.test_video_gen import TestGenerateVideo as _Comfy

_PATCH = "model.diffusion_model.patch_embedding.weight"
WAN21_T2V_14B = dict(WAN21_T2V, **{_PATCH: (5120, 16, 1, 2, 2)})
WAN22_A14B_IMAGE = dict(WAN21_T2V, **{_PATCH: (5120, 36, 1, 2, 2)})

# shapes, with a high-noise model -> steps, CFG, size, flow shift, fps, boundary
VALUES = {
    "wan2.1-1.3b": (WAN21_T2V, False, (30, 6.0, 832, 480, 8.0, 16, None)),
    "wan2.1-14b": (WAN21_T2V_14B, False, (30, 5.0, 832, 480, 3.0, 16, None)),
    "wan2.1-14b-image": (WAN21_I2V, False, (30, 5.0, 832, 480, 3.0, 16, None)),
    "wan2.2-5b": (WAN22_5B, False, (30, 5.0, 1280, 704, 5.0, 24, None)),
    "wan2.2-a14b-image": (WAN22_A14B_IMAGE, True, (30, 3.5, 832, 480, 5.0, 16, 0.9)),
    "wan2.2-a14b-text": (WAN21_T2V_14B, True, (30, 3.5, 832, 480, 3.0, 16, 0.875)),
}


class _Runner:
    """The engine's worker: keeps what a clip was asked for and returns blank frames."""
    loaded_key, pid, alive = None, 4343, False

    def __init__(self):
        self.generates = []

    def is_alive(self):
        return self.alive

    card = None

    def choose(self, runtime_dir):
        self.shutdown()

    def stop_for_reload(self):
        self.shutdown()

    def held(self):
        return None

    def ensure_loaded(self, key, runtime_dir, ctx, **kw):
        self.loaded_key, self.alive = key, True
        return {"version": "Wan 2.x", "desc": "", "image": False, "video": True}

    def attention_rate(self, *a, **k):
        return 1e15

    def generate_video(self, params, **kw):
        self.generates.append(params)
        w, h = params["width"], params["height"]
        return {"width": w, "height": h, "channel": 3,
                "frames": [bytes(w * h * 3)] * params["video_frames"],
                "fps": params["fps"], "audio": None, "seed": params["seed"]}

    def shutdown(self, grace=5.0):
        self.alive = False

    def survivor_pid(self):
        return None


@pytest.fixture
def fake_video(tmp_path, monkeypatch):
    pin_rx6900xt(monkeypatch)
    monkeypatch.setattr("localm.plugins.lookup.is_available", lambda name: True)
    monkeypatch.setattr(backend_choice, "managed_comfy_active", lambda cfg=None: False)
    monkeypatch.setattr(comfy_client, "is_comfy_confirmed", lambda api_url=None: False)
    monkeypatch.setattr(comfy_client, "_comfy_alive", lambda url, timeout=3.0: False)
    runner = _Runner()
    monkeypatch.setattr(shared, "runner", runner)
    monkeypatch.setattr(shared, "arm_idle_timer", lambda seconds=None: None)
    monkeypatch.setattr(sd_runtime, "resolve", lambda choice="auto": sd_runtime.Runtime(
        backend="vulkan", path=tmp_path / "rt"))
    monkeypatch.setattr(native, "_pyav_problem", lambda: None)
    monkeypatch.setattr(native, "_write_mp4",
                        lambda out, result, fps: Path(out).write_bytes(b"clip"))
    blk = {}
    for slot in ("model", "t5xxl", "clip_vision", "vae"):
        blk[slot] = str(tmp_path / f"{slot}.gguf")
        Path(blk[slot]).write_bytes(b"w")
    return runner, {"backend": "native", "native": blk}


@pytest.fixture
def video_app(fake_video, tmp_path, monkeypatch):
    from fastapi import FastAPI

    from localm.config import update_config
    from localm.jobmanager import JobManager
    from localm.plugins.engine import PluginManager
    monkeypatch.setattr("localm.vram.decide_media_swap", lambda s: False)
    monkeypatch.setattr("localm.vram.media_single_device_shortfall", lambda s: None)
    runner, s = fake_video
    update_config(lambda cfg: cfg.setdefault("plugins", {}).setdefault(
        "video", {}).update({"backend": "native", "native": dict(s["native"])}))
    app = FastAPI()
    PluginManager(app, external_root=tmp_path / "noplugins").install("video")
    app.state.jobs = JobManager()
    app.state.self_url = "http://127.0.0.1:8642/v1"
    return app, runner


@pytest.fixture(params=sorted(VALUES))
def wan(request, fake_video, tmp_path):
    """``(runner, settings, values)`` with the model files of one Wan variant."""
    shapes, pair, values = VALUES[request.param]
    runner, s = fake_video
    blk = dict(s["native"], model=str(write_safetensors(tmp_path / "low.safetensors", shapes)))
    if pair:
        blk["high_noise_model"] = str(write_safetensors(
            tmp_path / "high.safetensors",
            {k.removeprefix("model.diffusion_model."): v for k, v in shapes.items()}))
    return runner, dict(s, native=blk), values


def _sent(runner):
    (p,) = runner.generates
    return (p["steps"], p["cfg_scale"], p["width"], p["height"], p["flow_shift"], p["fps"],
            p["moe_boundary"])


def test_a_clip_gets_the_values_of_its_model(wan, tmp_path):
    runner, s, values = wan
    lines = []
    ok, msg = native.generate(s, "p", tmp_path / "a.mp4", seconds=0.3, on_progress=lines.append)
    assert ok, msg
    assert _sent(runner) == values
    said = " ".join(lines)
    assert f"{values[5]} per second" in said and f"CFG {values[1]:g}" in said
    if values[6]:
        assert f"drops under {values[6]:g} (this model's own)" in said
    assert json.loads((tmp_path / "a.mp4.json").read_text(encoding="utf-8"))["fps"] == values[5]


def test_what_the_person_sets_wins(wan, tmp_path):
    runner, s, values = wan
    blk = dict(s["native"], flow_shift=7.5, **({"moe_boundary": 0.5} if values[6] else {}))
    ok, msg = native.generate(dict(s, native=blk), "p", tmp_path / "a.mp4", seconds=0.3, fps=12,
                              steps=4, cfg=2.5, width=128, height=96)
    assert ok, msg
    assert _sent(runner) == (4, 2.5, 128, 96, 7.5, 12, 0.5 if values[6] else None)


def test_the_page_shows_what_the_job_uses(wan):
    _runner, s, values = wan
    model, high = s["native"]["model"], s["native"].get("high_noise_model")
    from localm.media.sdcpp import pairing
    shown = (video_backend.preview_high_noise(model, high) if high
             else pairing.preview("video", model))["defaults"]
    assert (shown["steps"], shown["cfg_scale"], shown["width"], shown["height"],
            shown["flow_shift"], shown["fps"]) == values[:6]


def test_the_page_route_shows_the_values_of_a_pair_and_of_settings(video_app, tmp_path):
    from fastapi.testclient import TestClient

    from localm.config import update_config
    low = write_safetensors(tmp_path / "low.safetensors", WAN22_A14B_IMAGE)
    high = write_safetensors(tmp_path / "high.safetensors", {
        k.removeprefix("model.diffusion_model."): v for k, v in WAN22_A14B_IMAGE.items()})
    update_config(lambda cfg: cfg["plugins"]["video"]["native"].update(
        {"model": str(low), "high_noise_model": str(high), "flow_shift": 8.0}))
    with TestClient(video_app[0]) as c:
        shown = c.get("/api/video/native-models").json()["preview"]["defaults"]
    assert (shown["fps"], shown["cfg_scale"], shown["flow_shift"]) == (16, 3.5, 8.0)


def test_the_starter_model_and_an_unknown_model(fake_video, tmp_path):
    assert native.RECOMMENDED_VIDEO_MODELS[0].values == families.WAN21_SMALL
    assert native.job_fps(None, families.WAN21_SMALL) == 16
    runner, s = fake_video
    ok, msg = native.generate(s, "p", tmp_path / "a.mp4", seconds=0.2, width=64, height=64)
    assert ok, msg
    assert runner.generates[0]["fps"] == 24


def test_a_clip_too_long_at_the_models_own_rate_is_refused_before_anything_is_unloaded(wan):
    _runner, s, values = wan
    assert f"16 s at {values[5]} fps" in native.refusal(s=s, seconds=16)
    assert native.refusal(s=s, seconds=10) is None


def test_the_starter_models_values_follow_settings(fake_video):
    shown = native.status({"native": {"steps": 12, "flow_shift": 8.0}})["recommended"]
    assert (shown["steps"], shown["flow_shift"], shown["cfg_scale"], shown["fps"]) == (12, 8.0, 6.0, 16)


def test_the_route_takes_a_clip_without_a_frame_rate(video_app, tmp_path):
    from fastapi.testclient import TestClient

    from localm.config import update_config
    app, runner = video_app
    model = write_safetensors(tmp_path / "low.safetensors", WAN21_T2V)
    update_config(lambda cfg: cfg["plugins"]["video"]["native"].update({"model": str(model)}))
    body = {"prompt": "p", "seconds": 0.3, "width": 96, "height": 64}
    with TestClient(app) as c:
        assert c.post("/api/video", json={**body, "fps": 61}).status_code == 400
        assert c.post("/api/video", json=body).status_code == 200
        end = time.monotonic() + 30
        while not runner.generates and time.monotonic() < end:
            time.sleep(0.05)
    assert [p["fps"] for p in runner.generates] == [16]


def test_the_terminal_passes_a_frame_rate_only_when_given(monkeypatch, tmp_path):
    from click.testing import CliRunner

    from localm.cli import main, media
    calls = []
    monkeypatch.setattr("localm.plugins.lookup.is_available", lambda name: True)
    monkeypatch.setattr(media, "_via_backend", lambda *a, **k: calls.append(k))
    for extra in ([], ["--fps", "12"]):
        r = CliRunner().invoke(main, ["video", "a fox", "-o", str(tmp_path / "a.mp4"), *extra])
        assert r.exit_code == 0, r.output
    assert ["fps" in c for c in calls] == [False, True] and calls[1]["fps"] == 12


# --- ComfyUI ---------------------------------------------------------------------------

def _graph(fps=16, multiplier=None, node="FrameInterpolate"):
    graph = json.loads(comfy._WORKFLOW_PATH.read_text(encoding="utf-8"))
    save = graph["10"]["inputs"]
    save["fps"] = fps
    if multiplier:
        graph["90"] = {"class_type": node, "inputs": {"images": save["images"],
                                                      "multiplier": multiplier}}
        save["images"] = ["90", 0]
    return graph


@pytest.mark.parametrize("graph,rates", [
    (_graph(16), (16, 1)),
    (_graph(23.976), (23.976, 1)),
    (_graph(32, 2), (32, 2)),
    (_graph(48, 3, "RIFE VFI"), (48, 3)),
    (_graph(["91", 0]) | {"91": {"class_type": "PrimitiveFloat", "inputs": {"value": 30.0}}},
     (30, 1)),
    (_graph(["91", 0]) | {"91": {"class_type": "GetVideoComponents", "inputs": {}}}, (None, 1)),
    ({"1": {"class_type": "SaveImage", "inputs": {}}}, (None, 1)),
])
def test_the_frame_rate_of_a_workflow(graph, rates):
    assert video_rates(graph) == rates


def test_a_field_of_the_workflow_set_for_the_job_counts():
    assert video_rates(_graph(32, 2), {"10": {"fps": 48}, "90": {"multiplier": 3}}) == (48, 3)


def test_files_with_and_without_added_frames_keep_one_length():
    graph = _graph(32, 2)
    graph["95"] = {"class_type": "SaveWEBM", "inputs": {"images": ["9", 0], "fps": 16}}
    assert video_rates(graph) == (32, 2)
    comfy.set_video_fps(graph, 24)
    assert (graph["10"]["inputs"]["fps"], graph["95"]["inputs"]["fps"]) == (24, 12)


@pytest.mark.parametrize("graph,asked,written,frames", [
    (_graph(16), {}, 16, 81),
    (_graph(24), {}, 24, 121),
    (_graph(16), {"fps": 24}, 24, 121),
    (_graph(32, 2), {}, 32, 81),
    (_graph(32, 2), {"fps": 24}, 24, 61),
    (_graph(23.976), {}, 23.976, 121),
    (_graph(["91", 0]) | {"91": {"class_type": "GetVideoComponents", "inputs": {}}}, {}, 24, 121),
])
def test_a_comfyui_clip_keeps_its_length(tmp_path, graph, asked, written, frames):
    path = tmp_path / "wf.json"
    path.write_text(json.dumps(graph), encoding="utf-8")
    with patch.object(comfy, "workflow_path", return_value=path):
        ok, msg, captured = _Comfy()._run(tmp_path, seconds=5.0, **asked)
    assert ok, msg
    sent = captured["workflow"]
    assert (sent["10"]["inputs"]["fps"], sent["6"]["inputs"]["length"]) == (written, frames)
    sidecar = json.loads((tmp_path / "out.mp4.json").read_text(encoding="utf-8"))
    assert sidecar["fps"] == written and sidecar["seconds"] == pytest.approx(5.0, abs=0.13)


@pytest.mark.parametrize("ui", [False, True])
def test_an_imported_workflow_is_not_made_at_the_doubled_rate(ui):
    api = {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": "wan.safetensors"}},
        "7": {"class_type": "EmptyHunyuanLatentVideo",
              "inputs": {"width": 832, "height": 480, "length": 81, "batch_size": 1}},
        "8": {"class_type": "KSampler", "inputs": {"model": ["1", 0], "seed": 1, "steps": 30,
                                                   "cfg": 6.0, "latent_image": ["7", 0]}},
        "9": {"class_type": "VAEDecode", "inputs": {"samples": ["8", 0]}},
        "12": {"class_type": "RIFE VFI", "inputs": {
            "ckpt_name": "rife49.pth", "frames": ["9", 0], "clear_cache_after_n_frames": 10,
            "multiplier": 2}},
        "10": {"class_type": "CreateVideo", "inputs": {"images": ["12", 0], "fps": 32.0}},
    }
    wf, report = ci.convert(_ui(api) if ui else api, "video", reg={})
    assert (wf["params"]["fps"], wf["params"]["seconds"]) == (16, 5.06)
    assert any("RIFE VFI" in n and "keeps its length" in n for n in report["notes"])


def test_an_import_leaves_out_added_frames_of_another_file():
    api = {
        "7": {"class_type": "EmptyHunyuanLatentVideo",
              "inputs": {"width": 832, "height": 480, "length": 81, "batch_size": 1}},
        "8": {"class_type": "KSampler", "inputs": {"seed": 1, "steps": 30, "cfg": 6.0,
                                                   "latent_image": ["7", 0]}},
        "9": {"class_type": "VAEDecode", "inputs": {"samples": ["8", 0]}},
        "10": {"class_type": "CreateVideo", "inputs": {"images": ["9", 0], "fps": 16.0}},
        "12": {"class_type": "FILM VFI", "inputs": {"frames": ["9", 0], "multiplier": 2}},
        "13": {"class_type": "CreateVideo", "inputs": {"images": ["12", 0], "fps": 32.0}},
    }
    wf, _report = ci.convert(api, "video", reg={})
    assert (wf["params"]["fps"], wf["params"]["seconds"]) == (16, 5.06)
