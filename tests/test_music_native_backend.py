# SPDX-License-Identifier: AGPL-3.0-or-later
"""The music plugin's native backend and backend selection: ``auto`` keeps an
existing ComfyUI setup and picks native otherwise, an explicit choice is never
swapped, inputs only ComfyUI can honour are refused, the native backend writes a
metadata-free WAV plus a sidecar only outside privacy mode, and every entry point
(the route, ``/api/music/backend``, the GUI pre-check, ``localm music`` and the
chat REPL) follows the selected backend. The KoboldCpp process itself is covered
by test_koboldcpp_server; here the boundary is ``music.generate_wav`` /
``music.prepare``."""

from __future__ import annotations

import io
import json
import struct
import threading
import time as _time
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from localm.media.koboldcpp import models, music
from localm.plugins.builtin.music import backend as music_backend
from localm.plugins.builtin.music.backends import native


@pytest.fixture(autouse=True)
def _first_party_plugins_available(monkeypatch):
    """Every first-party plugin counts as installed and enabled, so code that
    reaches one through ``localm.plugins.lookup`` runs in this file's tests."""
    monkeypatch.setattr("localm.plugins.lookup.is_available", lambda name: True)



def _wav(seconds: float = 0.5, with_list: bool = True) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(48000)
        w.writeframes(b"\x01\x00\x02\x00" * int(48000 * seconds))
    raw = buf.getvalue()
    if not with_list:
        return raw
    info = b"INFOISFT" + struct.pack("<I", 4) + b"kcpp"
    lst = b"LIST" + struct.pack("<I", len(info)) + info
    body = raw[12:36] + lst + raw[36:]
    return b"RIFF" + struct.pack("<I", 4 + len(body)) + b"WAVE" + body


def _chunks(data: bytes) -> list:
    out, i = [], 12
    while i + 8 <= len(data):
        cid, size = data[i:i + 4], struct.unpack("<I", data[i + 4:i + 8])[0]
        out.append(cid)
        i += 8 + size + (size & 1)
    return out


class _Comfy(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        pass

    def do_GET(self):
        body = b'{"system": {}}'
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


@pytest.fixture
def comfy_answering():
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _Comfy)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()


@pytest.fixture
def no_comfy(monkeypatch):
    """Nothing about ComfyUI is set up and the ComfyUI path must never run."""
    import localm.image_gen.comfy as comfy
    import localm.music_gen as music_gen
    from localm.media import comfy_client

    def never(*a, **k):
        raise AssertionError("the ComfyUI path ran for a native job")

    monkeypatch.setattr(comfy, "ensure_comfy", never)
    monkeypatch.setattr(music_gen, "generate_music", never)
    monkeypatch.setattr(comfy_client, "_comfy_alive", lambda *a, **k: False)
    monkeypatch.delenv("FLUX_API_URL", raising=False)


# --------------------------------------------------------------------------- #
#  Backend selection                                                           #
# --------------------------------------------------------------------------- #

def test_auto_on_a_fresh_home_is_native_with_a_note(no_comfy):
    s = music_backend.settings({})
    assert s["backend"] == "native" and s["backend_choice"] == "auto"
    assert s["backend_note"] == "Music backend: native ACE-Step (auto: no ComfyUI is set up)."
    assert s["native_runtime"] == "auto" and s["plan"] is True and s["lowvram"] is False
    assert music_backend._impl(s) is native


@pytest.mark.parametrize("cfg", [
    {"comfy_target": "user", "comfy_api_url": "http://127.0.0.1:8190"},
    {"comfy_api_url": "http://127.0.0.1:8188"},
    {"plugins": {"music": {"comfy": {"workdir": "D:/path/to/ComfyUI"}}}},
])
def test_auto_keeps_an_existing_comfyui_setup(no_comfy, cfg):
    s = music_backend.settings(cfg)
    assert s["backend"] == "comfy" and "ComfyUI is set up" in s["backend_note"]


def test_auto_switches_to_a_comfyui_that_answers_in_the_job(monkeypatch, comfy_answering):
    monkeypatch.delenv("FLUX_API_URL", raising=False)
    cfg = {"plugins": {"music": {}}}
    s = music_backend.settings(cfg)
    s["api_url"] = comfy_answering
    assert s["backend"] == "native"
    music_backend.prepare_for_job(s, cfg)
    assert s["backend"] == "comfy" and comfy_answering in s["backend_note"]


@pytest.mark.parametrize("choice", ["native", "comfy"])
def test_an_explicit_choice_is_never_swapped(no_comfy, choice):
    cfg = {"comfy_target": "user", "plugins": {"music": {"backend": choice}}}
    s = music_backend.prepare_for_job(music_backend.settings(cfg), cfg)
    assert s["backend"] == choice and s["backend_note"] is None


def test_the_native_block_is_read(no_comfy):
    cfg = {"plugins": {"music": {"backend": "native",
                                 "native": {"runtime": "CPU", "plan": False, "lowvram": True}}}}
    s = music_backend.settings(cfg)
    assert s["native_runtime"] == "cpu" and s["plan"] is False and s["lowvram"] is True


def test_a_native_job_estimates_vram_from_its_model_files(no_comfy, tmp_path):
    from tests.test_gguf_architecture_roles import _gguf
    files = {}
    for comp, arch in models.ARCHITECTURES.items():
        if comp != "lm":
            files[comp] = str(_gguf(tmp_path / f"{comp}.gguf", arch))
    sizes = sum((tmp_path / f"{c}.gguf").stat().st_size for c in files)
    cfg = {"plugins": {"music": {"backend": "native", "native": dict(files, plan=False)}}}
    s = music_backend.prepare_for_job(music_backend.settings(cfg), cfg)
    assert s["vram_estimate_bytes"] == sizes + models._OVERHEAD_WITHOUT_LM
    cfg["plugins"]["music"]["vram_estimate_gb"] = 3
    s = music_backend.prepare_for_job(music_backend.settings(cfg), cfg)
    assert s["vram_estimate_bytes"] == 3 * 1024 ** 3


def test_without_downloaded_models_the_estimate_is_the_default_set(no_comfy):
    s = music_backend.prepare_for_job(music_backend.settings({}), {})
    assert s["vram_estimate_bytes"] == (sum(models.DEFAULT_SIZES.values())
                                        + models._OVERHEAD_WITH_LM)


# --------------------------------------------------------------------------- #
#  The native backend module                                                   #
# --------------------------------------------------------------------------- #

@pytest.fixture
def fake_generate(monkeypatch):
    calls = []

    def gen(native_cfg, choice, request, **kw):
        calls.append({"cfg": native_cfg, "choice": choice, "request": request, **kw})
        cut = 1.0 if kw.get("plan") and request["duration"] > 1.5 else 0.0
        return _wav(float(request["duration"]) - cut), "vulkan"

    monkeypatch.setattr(music, "generate_wav", gen)
    monkeypatch.setattr(music, "prepare", lambda *a, **k: ("vulkan", None))
    return calls


def _s(**over):
    s = {"backend": "native", "native": {}, "native_runtime": "auto", "plan": True,
         "lowvram": False}
    s.update(over)
    return s


def test_generate_writes_a_clean_wav_and_a_sidecar(tmp_path, fake_generate):
    out = tmp_path / "t.wav"
    ok, msg = native.generate(_s(native_runtime="cpu"), "calm piano", out, lyrics="la la",
                              duration_seconds=2.0, seed=42, steps=8, cfg=1.0, shift=3.0)
    assert ok, msg
    assert _chunks(out.read_bytes()) == [b"fmt ", b"data"]
    call = fake_generate[0]
    assert call["request"] == {"caption": "calm piano", "lyrics": "la la",
                               "instrumental": False, "duration": 2.0, "seed": 42,
                               "stereo": True, "inference_steps": 8,
                               "guidance_scale": 1.0, "shift": 3.0}
    assert call["plan"] is True and call["choice"] == "cpu"
    side = json.loads(out.with_suffix(".wav.json").read_text(encoding="utf-8"))
    assert side["tags"] == "calm piano" and side["lyrics"] == "la la"
    assert side["seed"] == 42 and side["backend"] == "native (vulkan)"
    assert side["length_seconds"] == pytest.approx(1.0)
    assert "requested 2 s" in msg and "seed 42" in msg


def test_generate_hands_koboldcpp_the_gpu_list_the_main_gpu_counts_in(tmp_path,
                                                                     fake_generate,
                                                                     monkeypatch):
    listed = [{"index": 0, "pci_bus_id": 3}]
    monkeypatch.setattr("localm.discover.list_gpus", lambda *a, **k: listed)
    ok, msg = native.generate(_s(), "x", tmp_path / "t.wav", duration_seconds=1.0)
    assert ok, msg
    assert fake_generate[0]["gpus"]() == listed
    from localm.discover import listed_gpus
    assert fake_generate[0]["gpus"] is listed_gpus


def test_privacy_mode_writes_no_sidecar(tmp_path, fake_generate):
    out = tmp_path / "t.wav"
    ok, _msg = native.generate(_s(), "x", out, write_sidecar=False, duration_seconds=1.0)
    assert ok and out.is_file()
    assert not out.with_suffix(".wav.json").exists()


def test_instrumental_and_a_random_seed_when_none_is_given(tmp_path, fake_generate):
    native.generate(_s(plan=False), "x", tmp_path / "t.wav", duration_seconds=1.0)
    req = fake_generate[0]["request"]
    assert req["lyrics"] == "[Instrumental]" and req["instrumental"] is True
    assert isinstance(req["seed"], int) and req["seed"] > 0
    assert "inference_steps" not in req and "guidance_scale" not in req


@pytest.mark.parametrize("kwargs,match", [
    ({"model_overrides": {"1": {"ckpt_name": "a"}}}, "Workflow model choices apply to ComfyUI"),
    ({"sampler_name": "euler"}, "sampler setting applies to the ComfyUI workflow"),
    ({"scheduler": "karras", "lyrics_strength": 1.2},
     "The scheduler and lyrics strength settings apply to the ComfyUI workflow only; "
     "leave them unset"),
    ({"sampler_name": "euler", "scheduler": "karras", "lyrics_strength": 1.2},
     "The sampler, scheduler and lyrics strength settings apply"),
])
def test_comfyui_only_inputs_are_refused_before_any_work(tmp_path, fake_generate, kwargs,
                                                        match):
    assert match in (native.refusal(**kwargs) or "")
    ok, msg = native.generate(_s(), "x", tmp_path / "t.wav", duration_seconds=1.0, **kwargs)
    assert ok is False and match in msg
    assert fake_generate == []


@pytest.mark.parametrize("exc,expected", [
    (music.NativeMusicError("cuda: no driver"), "Native music generation failed: cuda: no driver"),
    (music.ModelError("no dit"), "Native music generation failed: no dit"),
    (music.Cancelled(), "Cancelled."),
])
def test_failures_return_the_reason_and_write_nothing(tmp_path, monkeypatch, exc, expected):
    def boom(*a, **k):
        raise exc
    monkeypatch.setattr(music, "generate_wav", boom)
    out = tmp_path / "t.wav"
    ok, msg = native.generate(_s(), "x", out, duration_seconds=1.0)
    assert ok is False and msg == expected
    assert not out.exists()


def test_ensure_available_reports_why_it_cannot_run(monkeypatch):
    def boom(*a, **k):
        raise music.ProvisionError("the download was refused by the network policy")
    monkeypatch.setattr(music, "prepare", boom)
    ok, msg = native.ensure_available(_s())
    assert ok is False and "refused by the network policy" in msg
    monkeypatch.setattr(music, "prepare", lambda *a, **k: ("vulkan", None))
    ok, msg = native.ensure_available(_s())
    assert ok is True and "vulkan" in msg


def test_free_vram_stops_the_music_server(monkeypatch):
    from localm.media.koboldcpp import server
    stopped = []
    monkeypatch.setattr(server, "stop", lambda: stopped.append(1) or True)
    assert native.free_vram(_s()) is True and stopped == [1]


def test_status_lists_the_defaults_to_download(no_comfy):
    st = native.status(_s())
    assert [m["component"] for m in st["missing"]] == ["text_encoder", "dit", "vae", "lm"]
    for m in st["missing"]:
        assert m["spec"] == f"{models.DEFAULT_REPO}:{models.DEFAULT_FILES[m['component']]}"
        assert m["size_bytes"] == models.DEFAULT_SIZES[m["component"]]
        assert m["sha256"] == models.DEFAULT_SHA256[m["component"]]
        assert m["model_type"] == models.REGISTRY_TYPES[m["component"]]
    assert set(st["models"].values()) == {None}
    no_plan = native.status(_s(plan=False))
    assert "lm" not in no_plan["models"] and len(no_plan["missing"]) == 3


# --------------------------------------------------------------------------- #
#  Entry points                                                                #
# --------------------------------------------------------------------------- #

def _music_app(tmp_path, monkeypatch):
    monkeypatch.setattr("localm.audit.privacy_keeps", lambda kind: True)
    from fastapi import FastAPI
    from localm.plugins.engine import PluginManager
    from localm.plugins.gui.web import attach_gui
    monkeypatch.delenv("LOCALM_API_KEY", raising=False)
    app = FastAPI()
    PluginManager(app, external_root=tmp_path / "noplugins").install("music")

    async def switch_model(name):
        pass

    attach_gui(app, self_url="http://127.0.0.1:9/v1", switch_model=switch_model,
               active_model=lambda: "model-a")
    return app


def _wait_job(client, job_id, headers, timeout=30):
    lines, end = [], None
    deadline = _time.monotonic() + timeout
    with client.stream("GET", f"/api/jobs/{job_id}/events", headers=headers) as r:
        for raw in r.iter_lines():
            if _time.monotonic() > deadline:
                break
            if not raw.startswith("data: "):
                continue
            ev = json.loads(raw[6:])
            if ev["type"] == "line":
                lines.append(ev["text"])
            if ev["type"] == "end":
                end = ev
                break
    return end, lines


def _key(scopes):
    from localm import auth
    return {"Authorization": "Bearer " + auth.create_key("k", scopes)["key"]}


def test_route_generates_natively_on_a_fresh_home(tmp_path, monkeypatch, no_comfy,
                                                  fake_generate):
    from fastapi.testclient import TestClient
    monkeypatch.setattr("localm.vram.decide_media_swap", lambda *a, **k: False)
    monkeypatch.setattr("localm.vram.media_single_device_shortfall", lambda *a, **k: None)
    app = _music_app(tmp_path, monkeypatch)
    h = _key(["music"])
    with TestClient(app) as c:
        r = c.post("/api/music", headers=h, json={"tags": "lofi", "duration_seconds": 2})
        assert r.status_code == 200
        end, lines = _wait_job(c, r.json()["job_id"], h)
        assert end and end["status"] == "done", lines
        assert end["result"].endswith(".wav")
        assert "Music backend: native ACE-Step (auto: no ComfyUI is set up)." in lines
        f = c.get(f"/api/music/file/{end['result']}", headers=h)
        assert f.status_code == 200 and f.headers["content-type"] == "audio/wav"
        assert _chunks(f.content) == [b"fmt ", b"data"]
        names = [t["name"] for t in c.get("/api/music/history", headers=h).json()["tracks"]]
        assert end["result"] in names


def test_route_refuses_workflow_picks_for_native(tmp_path, monkeypatch, no_comfy,
                                                 fake_generate):
    from fastapi.testclient import TestClient
    prepared = []
    monkeypatch.setattr(music, "prepare",
                        lambda *a, **k: prepared.append(1) or ("vulkan", None))
    app = _music_app(tmp_path, monkeypatch)
    h = _key(["music"])
    with TestClient(app) as c:
        r = c.post("/api/music", headers=h, json={
            "tags": "lofi", "duration_seconds": 2,
            "model_overrides": {"1": {"ckpt_name": "ace.safetensors"}}})
        assert r.status_code == 400
        assert "Workflow model choices apply to ComfyUI" in r.json()["detail"]
        assert fake_generate == []
        assert prepared == []


def test_route_explicit_native_failure_fails_the_job_without_comfyui(tmp_path, monkeypatch,
                                                                    no_comfy):
    from fastapi.testclient import TestClient

    def refuse(*a, **k):
        raise music.ProvisionError("KoboldCpp publishes no build for this platform")
    monkeypatch.setattr(music, "prepare", refuse)
    from localm.config import load_config, save_config
    cfg = load_config()
    cfg.setdefault("plugins", {}).setdefault("music", {})["backend"] = "native"
    save_config(cfg)
    app = _music_app(tmp_path, monkeypatch)
    h = _key(["music"])
    with TestClient(app) as c:
        r = c.post("/api/music", headers=h, json={"tags": "lofi", "duration_seconds": 2})
        end, lines = _wait_job(c, r.json()["job_id"], h)
        assert end and end["status"] == "failed"
        assert any("no build for this platform" in ln for ln in lines)


def test_backend_route_reports_native_and_what_it_uses(tmp_path, monkeypatch, no_comfy):
    from fastapi.testclient import TestClient
    app = _music_app(tmp_path, monkeypatch)
    with TestClient(app) as c:
        r = c.get("/api/music/backend", headers=_key(["music"]))
        assert r.status_code == 200
        data = r.json()
        assert data["choice"] == "auto" and data["active"] == "native"
        assert data["note"].startswith("Music backend: native ACE-Step")
        assert len(data["native"]["missing"]) == 4


def test_preflight_offers_the_default_models_for_native(tmp_path, monkeypatch, no_comfy):
    from fastapi.testclient import TestClient
    import localm.media.comfy_client as cc
    comfy_checked = []
    monkeypatch.setattr(cc, "describe_missing_models",
                        lambda *a, **k: comfy_checked.append(1) or [])
    app = _music_app(tmp_path, monkeypatch)
    with TestClient(app) as c:
        r = c.post("/api/media/music/preflight", headers=_key(["models:write", "music"]),
                   json={})
        assert r.status_code == 200
        data = r.json()
        files = [m["filename"] for m in data["missing"]]
        assert files == [models.DEFAULT_FILES[c] for c in ("text_encoder", "dit", "vae", "lm")]
        assert all(m["native"] and m["source"]["spec"].startswith(models.DEFAULT_REPO)
                   for m in data["missing"])
        assert data["status"] == "verified" and data["warning"] is None
        by_file = {m["filename"]: m["source"]["sha256"] for m in data["missing"]}
        assert by_file == {models.DEFAULT_FILES[c]: models.DEFAULT_SHA256[c]
                           for c in models.COMPONENTS}
    assert comfy_checked == []


def test_cli_music_runs_through_the_backend_and_stops_the_runtime(tmp_path, monkeypatch,
                                                                  cli_runner, no_comfy,
                                                                  fake_generate):
    from localm.media.koboldcpp import server
    stopped = []
    monkeypatch.setattr(server, "stop", lambda: stopped.append(1) or True)
    from localm.cli import main
    out = tmp_path / "song.wav"
    result = cli_runner.invoke(main, ["music", "lofi", "-d", "1", "-o", str(out), "--seed", "5"])
    assert result.exit_code == 0, result.output
    assert out.is_file() and stopped == [1]
    assert fake_generate[0]["request"]["seed"] == 5
    assert "native ACE-Step" in result.output
    bad = cli_runner.invoke(main, ["music", "lofi", "-o", str(tmp_path / "song.flac")])
    assert bad.exit_code == 2 and "ending in .wav" in bad.output


def test_repl_generate_music_runs_through_the_backend(tmp_path, monkeypatch, no_comfy,
                                                      fake_generate):
    monkeypatch.setenv("LOCALM_MODE", "log")
    from rich.console import Console
    from localm.cli import chat
    from localm.media.koboldcpp import server
    monkeypatch.setattr(server, "stop", lambda: True)

    class Engine:
        unloaded = 0

        def unload(self):
            Engine.unloaded += 1

    console = Console(file=io.StringIO(), width=200)
    chat._cmd_generate_media("generate-music", "happy lo-fi", Engine(), console, tmp_path)
    files = list((tmp_path / "gui_music").glob("*_cli.wav"))
    assert len(files) == 1 and Engine.unloaded == 1
    assert "Track saved to" in console.file.getvalue()


def test_a_job_never_downloads_models_and_says_how_to_get_them(monkeypatch, no_comfy):
    from localm.media.koboldcpp import runtime

    def never(*a, **k):
        raise AssertionError("a job started a download")

    monkeypatch.setattr(models, "_pull", never)
    monkeypatch.setattr(runtime, "ensure_for_backend", never)
    ok, msg = native.ensure_available(_s())
    assert ok is False
    assert "not downloaded" in msg and "localm setup-music" in msg and "Music page" in msg
    assert "ACE-Step text encoder, diffusion, VAE and planner models are not" in msg
    size = sum(models.DEFAULT_SIZES.values()) / 1024 ** 3
    assert f"({size:.1f} GB)" in msg


def test_a_failed_save_returns_the_reason_and_leaves_no_partial_file(tmp_path, monkeypatch,
                                                                    fake_generate):
    from pathlib import Path

    def refuse(self, target):
        raise PermissionError("access denied")

    monkeypatch.setattr(Path, "replace", refuse)
    out = tmp_path / "gallery" / "t.wav"
    ok, msg = native.generate(_s(), "x", out, duration_seconds=1.0, write_sidecar=False)
    assert list((tmp_path / "gallery").iterdir()) == []
    assert ok is False and f"could not be saved to {out}" in msg and "access denied" in msg


def test_an_unexpected_error_never_escapes_generate(tmp_path, monkeypatch):
    def boom(*a, **k):
        raise OSError("no free port")

    monkeypatch.setattr(music, "generate_wav", boom)
    ok, msg = native.generate(_s(), "x", tmp_path / "t.wav", duration_seconds=1.0)
    assert (ok, msg) == (False, "Native music generation failed: OSError: no free port")


@pytest.mark.parametrize("answer,complaint", [({"status": "unloaded"}, False), (None, True)])
def test_swap_asks_the_server_to_unload_the_chat_model(tmp_path, monkeypatch, fake_generate,
                                                       answer, complaint):
    from localm.media import comfy_client
    calls = []

    def _unload(url, token=None, media=True, on_failure=None, label="media"):
        calls.append((url, token, media))
        if answer is None:
            on_failure(comfy_client.unload_failed_notice("HTTP 403", label))
        return answer

    monkeypatch.setattr(comfy_client, "_localm_unload", _unload)
    lines = []
    ok, _msg = native.generate(_s(), "x", tmp_path / "t.wav", duration_seconds=1.0,
                               self_url="http://127.0.0.1:9/v1", instance_token="tok",
                               swap=True, on_progress=lines.append)
    assert ok and calls == [("http://127.0.0.1:9/v1", "tok", False)]
    assert "Freeing VRAM: unloading the chat model..." in lines
    assert any("Could not unload the chat model" in ln for ln in lines) is complaint


def test_swap_without_a_server_says_the_chat_model_stays(tmp_path, monkeypatch, fake_generate):
    from localm.media import comfy_client
    monkeypatch.setattr(comfy_client, "_localm_unload",
                        lambda *a, **k: pytest.fail("unloaded without a server address"))
    lines = []
    ok, _msg = native.generate(_s(), "x", tmp_path / "t.wav", duration_seconds=1.0,
                               swap=True, on_progress=lines.append)
    assert ok and any("could not be unloaded first" in ln for ln in lines)


def test_cli_music_hands_the_gpu_over_through_localm_url(tmp_path, monkeypatch, cli_runner,
                                                        no_comfy, fake_generate):
    from localm.media import comfy_client
    from localm.media.koboldcpp import server
    monkeypatch.setattr(server, "stop", lambda: True)
    calls = []
    monkeypatch.setattr(comfy_client, "_localm_unload",
                        lambda url, token=None, media=True, **kw:
                        calls.append(url) or {"status": "unloaded"})
    monkeypatch.setenv("LOCALM_URL", "http://127.0.0.1:9")
    from localm.cli import main
    result = cli_runner.invoke(main, ["music", "lofi", "-d", "1", "-o", str(tmp_path / "s.wav")])
    assert result.exit_code == 0, result.output
    assert calls == ["http://127.0.0.1:9/v1"]


def test_an_unknown_backend_name_falls_back_to_comfyui_in_cli_and_repl(tmp_path, monkeypatch,
                                                                      cli_runner):
    from localm.config import load_config, save_config
    cfg = load_config()
    cfg.setdefault("plugins", {}).setdefault("music", {})["backend"] = "a1111"
    save_config(cfg)
    s = music_backend.prepare_for_job(music_backend.settings(load_config()), load_config())
    assert s["backend"] == "a1111" and music_backend.is_comfy(s)
    import localm.cli.media as media_cli
    import localm.image_gen.comfy as image_comfy
    import localm.music_gen as music_gen
    monkeypatch.setattr(image_comfy, "ensure_comfy", lambda *a, **k: (True, "up"))
    monkeypatch.setattr(image_comfy, "free_comfy_vram", lambda *a, **k: True)
    ran = []
    monkeypatch.setattr(music_gen, "generate_music",
                        lambda tags, out, **k: ran.append(tags) or (True, "saved"))
    monkeypatch.setattr(media_cli, "_generate_or_abort", lambda url, fn: fn())
    monkeypatch.setattr(media_cli, "_offer_open", lambda p: None)
    from localm.cli import main
    result = cli_runner.invoke(main, ["music", "lofi", "-d", "1",
                                      "-o", str(tmp_path / "s.flac")])
    assert result.exit_code == 0, result.output
    assert ran == ["lofi"]


def test_route_says_gpu_placement_is_comfyui_only_for_native(tmp_path, monkeypatch, no_comfy,
                                                            fake_generate):
    from fastapi.testclient import TestClient
    from localm.config import load_config, save_config
    monkeypatch.setattr("localm.vram.decide_media_swap", lambda *a, **k: False)
    monkeypatch.setattr("localm.vram.media_single_device_shortfall", lambda *a, **k: None)
    cfg = load_config()
    cfg["comfy_gpu_placement"] = True
    save_config(cfg)
    app = _music_app(tmp_path, monkeypatch)
    h = _key(["music"])
    with TestClient(app) as c:
        r = c.post("/api/music", headers=h, json={"tags": "lofi", "duration_seconds": 2})
        end, lines = _wait_job(c, r.json()["job_id"], h)
        assert end and end["status"] == "done", lines
        assert any("GPU placement applies to ComfyUI only" in ln for ln in lines)


def test_the_vram_gate_budgets_for_the_component_picked_for_the_job(tmp_path, monkeypatch,
                                                                     no_comfy, fake_generate):
    from fastapi.testclient import TestClient

    from localm.config import REGISTRY_FILE, update_config
    from tests.test_gguf_architecture_roles import _gguf
    files = {comp: str(_gguf(tmp_path / f"{comp}.gguf", arch))
             for comp, arch in models.ARCHITECTURES.items() if comp != "lm"}
    picked = _gguf(tmp_path / "picked-dit.gguf", models.ARCHITECTURES["dit"])
    with open(picked, "ab") as f:
        f.truncate(8 * 1024 * 1024)
    REGISTRY_FILE.parent.mkdir(parents=True, exist_ok=True)
    REGISTRY_FILE.write_text(json.dumps({"picked-dit": {
        "path": str(picked), "model_type": "diffusion-unet", "architecture": "acestep-dit"}}),
        encoding="utf-8")
    update_config(lambda cfg: cfg.setdefault("plugins", {}).setdefault("music", {}).update(
        {"backend": "native", "native": dict(files, plan=False)}))
    seen = []
    monkeypatch.setattr("localm.vram.decide_media_swap",
                        lambda s, *a, **k: seen.append(s.get("vram_estimate_bytes")) or False)
    monkeypatch.setattr("localm.vram.media_single_device_shortfall", lambda *a, **k: None)
    app = _music_app(tmp_path, monkeypatch)
    h = _key(["music"])
    with TestClient(app) as c:
        r = c.post("/api/music", headers=h, json={
            "tags": "lofi", "duration_seconds": 2, "native_models": {"dit": "picked-dit"}})
        assert r.status_code == 200, r.text
        end, lines = _wait_job(c, r.json()["job_id"], h)
    assert end and end["status"] == "done", lines
    want = (Path(files["text_encoder"]).stat().st_size + Path(files["vae"]).stat().st_size
            + picked.stat().st_size + models._OVERHEAD_WITHOUT_LM)
    assert seen and set(seen) == {want}


def test_route_applies_the_pages_component_choice_for_one_job(tmp_path, monkeypatch, no_comfy,
                                                              fake_generate):
    from fastapi.testclient import TestClient

    from localm.config import REGISTRY_FILE
    dit = tmp_path / "my-dit.gguf"
    dit.write_bytes(b"x")
    REGISTRY_FILE.parent.mkdir(parents=True, exist_ok=True)
    REGISTRY_FILE.write_text(json.dumps({"my-dit": {
        "path": str(dit), "model_type": "diffusion-unet", "architecture": "acestep-dit"}}),
        encoding="utf-8")
    seen = []
    monkeypatch.setattr(music, "prepare",
                        lambda blk, *a, **k: seen.append(dict(blk)) or ("vulkan", None))
    monkeypatch.setattr("localm.vram.decide_media_swap", lambda *a, **k: False)
    monkeypatch.setattr("localm.vram.media_single_device_shortfall", lambda *a, **k: None)
    app = _music_app(tmp_path, monkeypatch)
    h = _key(["music"])
    with TestClient(app) as c:
        opts = c.get("/api/music/native-models", headers=h).json()
        r = c.post("/api/music", headers=h, json={
            "tags": "lofi", "duration_seconds": 2, "native_models": {"dit": "my-dit"}})
        _wait_job(c, r.json()["job_id"], h)
        bad = c.post("/api/music", headers=h, json={
            "tags": "lofi", "native_models": {"dit": "not-registered"}})
        bad_slot = c.post("/api/music", headers=h, json={
            "tags": "lofi", "native_models": {"model": "my-dit"}})
    assert opts["components"]["dit"] == [{"name": "my-dit", "file": "my-dit.gguf", "turbo": None}]
    assert seen and seen[0]["dit"] == "my-dit"
    assert bad.status_code == 400 and "not a registered model" in bad.text
    assert bad_slot.status_code == 400


def test_a_job_with_no_models_carries_the_downloads_beside_the_text(tmp_path, monkeypatch,
                                                                    no_comfy):
    from fastapi.testclient import TestClient

    def not_downloaded(*a, **k):
        raise music.ModelError("the default ACE-Step models are not downloaded: run "
                               "'localm setup-music'")
    monkeypatch.setattr(music, "prepare", not_downloaded)
    app = _music_app(tmp_path, monkeypatch)
    h = _key(["music"])
    with TestClient(app) as c:
        r = c.post("/api/music", headers=h, json={"tags": "lofi", "duration_seconds": 2})
        end, lines = _wait_job(c, r.json()["job_id"], h)
        job = app.state.jobs.get(r.json()["job_id"])
    assert end and end["status"] == "failed", lines
    events = [e for e in job._history if e.get("type") == "missing_model"]
    [event] = events
    assert [m["filename"] for m in event["missing"]] == [
        models.DEFAULT_FILES[c] for c in ("text_encoder", "dit", "vae", "lm")]
    assert {m["filename"]: m["source"]["sha256"] for m in event["missing"]} == {
        models.DEFAULT_FILES[c]: models.DEFAULT_SHA256[c] for c in models.COMPONENTS}
    assert event["text"] in lines and "localm setup-music" in event["text"]


def test_music_preflight_marks_the_offer_blocked_when_net_mode_is_off(tmp_path, monkeypatch,
                                                                      no_comfy):
    from fastapi.testclient import TestClient
    monkeypatch.setenv("LOCALM_NET_MODE", "off")
    app = _music_app(tmp_path, monkeypatch)
    with TestClient(app) as c:
        data = c.post("/api/media/music/preflight",
                      headers=_key(["models:write", "music"]), json={}).json()
    assert data["missing"] and all(m["blocked"] == "net_mode_off" for m in data["missing"])


def test_the_job_asks_the_backend_for_its_refusal_again_before_it_loads_anything(tmp_path, monkeypatch, no_comfy,
                                                                                fake_generate):
    from fastapi.testclient import TestClient

    from localm.plugins.builtin.music import plug
    monkeypatch.setattr("localm.vram.decide_media_swap", lambda *a, **k: False)
    monkeypatch.setattr("localm.vram.media_single_device_shortfall", lambda *a, **k: None)
    answers = iter([None])
    monkeypatch.setattr(plug, "_request_refusal", lambda s, req, choice: next(answers, "late refusal"))
    app = _music_app(tmp_path, monkeypatch)
    h = _key(["music"])
    with TestClient(app) as c:
        r = c.post("/api/music", headers=h, json={"tags": "lofi", "duration_seconds": 2, "lyrics": "la"})
        assert r.status_code == 200
        end, lines = _wait_job(c, r.json()["job_id"], h)
    assert "late refusal" in lines and end["status"] != "done" and fake_generate == []


def test_request_refusal_covers_a_comfyui_backend(monkeypatch):
    from localm.plugins.builtin.music import plug
    from localm.plugins.builtin.music.plug import MusicRequest
    s = {"backend": "comfy"}
    refused = plug._request_refusal(s, MusicRequest(tags="x"), {"dit": "ace_step_v1_3.5b"})
    assert refused and "Settings > Media > Music" in refused
    refused = plug._request_refusal(s, MusicRequest(tags="x", acestep_v1={"omega": 3}), {})
    assert refused and "native backend only" in refused
    assert plug._request_refusal(s, MusicRequest(tags="x"), {}) is None
