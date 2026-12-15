# SPDX-License-Identifier: AGPL-3.0-or-later
"""Tests for the Wan video generation module (video_gen/comfy.py)."""

import json
import os
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from localm.media import comfy_client
from localm.video_gen import comfy


class TestSnapFrames:
    """Wan requires 4k+1 frames; durations snap to the nearest valid count."""

    @pytest.mark.parametrize("seconds,fps,expected", [
        (5.0, 24, 121),     # the native length: 24*5=120 -> 121
        (5.0, 16, 81),      # Wan 2.1 style: 16*5=80 -> 81
        (1.0, 24, 25),
        (0.1, 24, 5),       # floor: at least 5 frames
        (10.0, 24, 241),
        (4.9, 24, 117),     # 117.6 -> nearest 4k+1 is 117
    ])
    def test_snapping(self, seconds, fps, expected):
        frames = comfy._snap_frames(seconds, fps)
        assert frames == expected
        assert (frames - 1) % 4 == 0

    def test_always_valid(self):
        for tenth in range(1, 200):
            frames = comfy._snap_frames(tenth / 10, 24)
            assert frames >= 5 and (frames - 1) % 4 == 0


class TestFailFast:
    def test_dead_comfy_errors_without_unloading_llm(self, tmp_path):
        """A dead server must not cost the user an LLM unload+reload."""
        unload_spy = MagicMock()
        with patch.object(comfy, "ensure_comfy",
                          return_value=(False, "ComfyUI is not reachable (stub)")), \
             patch.object(comfy, "_localm_unload", unload_spy):
            ok, msg = comfy.generate_video("a fox", tmp_path / "out.mp4")
        assert ok is False
        assert "not reachable" in msg
        unload_spy.assert_not_called()

    def test_bad_duration_rejected(self, tmp_path):
        ok, msg = comfy.generate_video("a fox", tmp_path / "out.mp4",
                                       seconds=0)
        assert ok is False and "Duration" in msg

    def test_bad_fps_rejected(self, tmp_path):
        ok, msg = comfy.generate_video("a fox", tmp_path / "out.mp4", fps=0)
        assert ok is False and "FPS" in msg

    def test_missing_input_image_rejected(self, tmp_path):
        with patch.object(comfy, "ensure_comfy",
                          return_value=(True, "ComfyUI is running.")), \
             patch.object(comfy, "_localm_unload"):
            ok, msg = comfy.generate_video(
                "a fox", tmp_path / "out.mp4",
                input_image=tmp_path / "nope.png")
        assert ok is False and "not found" in msg


def _fake_comfy(captured, *, output_key="images", history_outputs=None,
                system_stats=None):
    """urlopen stub that records the queued workflow and plays a ComfyUI
    happy path: /prompt -> prompt_id, /history -> one finished output,
    /view -> fake video bytes, /system_stats -> *system_stats* (else ``{}``)."""
    outputs = history_outputs if history_outputs is not None else {
        "11": {output_key: [
            {"filename": "clip.mp4", "subfolder": "", "type": "output"}
        ], "animated": [True]}
    }

    def fake_urlopen(req, timeout=None):
        url = req if isinstance(req, str) else req.full_url
        m = MagicMock()
        m.__enter__ = lambda s=m: s
        m.__exit__ = MagicMock(return_value=False)
        if "/prompt" in url:
            captured["workflow"] = json.loads(req.data.decode())["prompt"]
            m.read.return_value = b'{"prompt_id": "p1"}'
        elif "/history/" in url:
            m.read.return_value = json.dumps({"p1": {"outputs": outputs}}).encode()
        elif "/view" in url:
            m.read.return_value = b"FAKE-MP4-BYTES"
        elif "/system_stats" in url and system_stats is not None:
            m.read.return_value = json.dumps(system_stats).encode()
        else:
            m.read.return_value = b"{}"
        return m

    return fake_urlopen


class TestGenerateVideo:
    def _run(self, tmp_path, output_key="images", history_outputs=None,
             **kwargs):
        captured = {}
        fake = _fake_comfy(captured, output_key=output_key,
                           history_outputs=history_outputs)
        # Pin COMFY_OUTPUT_DIR to a sandbox so the post-download cleanup can
        # never consult the developer's real config (and delete a real file).
        comfy_out = tmp_path / "comfy_out"
        with patch.object(comfy, "ensure_comfy",
                          return_value=(True, "ComfyUI is running.")), \
             patch.object(comfy, "_localm_unload"), \
             patch.object(comfy_client, "_comfy_urlopen", fake), \
             patch.object(comfy.time, "sleep"), \
             patch.dict(os.environ,
                        {"COMFY_OUTPUT_DIR": str(comfy_out)}):
            ok, msg = comfy.generate_video(
                "a red fox running", tmp_path / "out.mp4", **kwargs)
        return ok, msg, captured

    def test_instance_token_reaches_localm_unload(self, tmp_path):
        """The video route's instance_token (its own attach token, for
        keyless-mode auth on the localm_url unload call) must reach
        _localm_unload, never be dropped between the plug.py route and
        comfy.py's call site."""
        captured = {}
        fake = _fake_comfy(captured)
        unload_spy = MagicMock(return_value=None)
        comfy_out = tmp_path / "comfy_out"
        with patch.object(comfy, "ensure_comfy",
                          return_value=(True, "ComfyUI is running.")), \
             patch.object(comfy, "_localm_unload", unload_spy), \
             patch.object(comfy_client, "_comfy_urlopen", fake), \
             patch.object(comfy.time, "sleep"), \
             patch.dict(os.environ, {"COMFY_OUTPUT_DIR": str(comfy_out)}):
            ok, msg = comfy.generate_video(
                "a red fox running", tmp_path / "out.mp4",
                localm_url="http://127.0.0.1:9/v1", instance_token="tok-abc")
        assert ok, msg
        unload_spy.assert_called_once()
        assert unload_spy.call_args.args == ("http://127.0.0.1:9/v1", "tok-abc")

    def test_happy_path_saves_clip_and_sidecar(self, tmp_path):
        ok, msg, captured = self._run(tmp_path, seconds=5.0, fps=24, seed=42)
        assert ok, msg
        out = tmp_path / "out.mp4"
        assert out.read_bytes() == b"FAKE-MP4-BYTES"
        wf = captured["workflow"]
        assert wf["4"]["inputs"]["text"] == "a red fox running"
        assert wf["6"]["inputs"]["length"] == 121
        assert wf["8"]["inputs"]["seed"] == 42
        assert wf["10"]["inputs"]["fps"] == 24
        sidecar = json.loads(
            out.with_suffix(".mp4.json").read_text(encoding="utf-8"))
        assert sidecar["prompt"] == "a red fox running"
        assert sidecar["seed"] == 42
        assert sidecar["frames"] == 121

    def test_privacy_skips_sidecar(self, tmp_path):
        ok, _, _ = self._run(tmp_path, write_sidecar=False)
        assert ok
        assert (tmp_path / "out.mp4").is_file()
        assert not (tmp_path / "out.mp4.json").exists()

    def test_overrides_injected(self, tmp_path):
        ok, _, captured = self._run(
            tmp_path, negative_prompt="text, watermark",
            width=640, height=368, steps=20, cfg=4.0)
        assert ok
        wf = captured["workflow"]
        assert wf["5"]["inputs"]["text"] == "text, watermark"
        assert wf["6"]["inputs"]["width"] == 640
        assert wf["6"]["inputs"]["height"] == 368
        assert wf["8"]["inputs"]["steps"] == 20
        assert wf["8"]["inputs"]["cfg"] == 4.0

    def test_defaults_keep_template_values(self, tmp_path):
        """None overrides must not clobber the template's tuned defaults."""
        ok, _, captured = self._run(tmp_path)
        assert ok
        wf = captured["workflow"]
        assert wf["5"]["inputs"]["text"]          # template negative intact
        assert wf["6"]["inputs"]["width"] == 1280  # native 720p - see docs
        assert wf["8"]["inputs"]["steps"] == 30

    @pytest.mark.parametrize("key", ["videos", "gifs", "images"])
    def test_all_save_node_output_keys_found(self, tmp_path, key):
        """SaveVideo reports under 'images', VHS under 'gifs' - the poller
        must find the clip regardless of which save node the graph uses."""
        ok, msg, _ = self._run(tmp_path, output_key=key)
        assert ok, msg

    def test_no_output_is_a_clear_error(self, tmp_path):
        ok, msg, _ = self._run(tmp_path, history_outputs={"11": {}})
        assert not ok
        assert "no video output" in msg

    def test_comfy_side_copy_deleted_when_delete_outputs(self, tmp_path):
        """With delete_outputs=True, the duplicate in ComfyUI's own output dir is
        removed when COMFY_OUTPUT_DIR / comfy_output_dir points at it."""
        comfy_out = tmp_path / "comfy_out"
        comfy_out.mkdir()
        orig = comfy_out / "clip.mp4"          # matches the fake history
        orig.write_bytes(b"FAKE-MP4-BYTES")    # matches the fake /view
        ok, _, _ = self._run(tmp_path, delete_outputs=True)
        assert ok
        assert not orig.exists()
        assert (tmp_path / "out.mp4").is_file()   # local save unaffected

    def test_comfy_side_copy_kept_by_default(self, tmp_path):
        """By default (delete_outputs off) ComfyUI's own copy is LEFT in place -
        a user may run ComfyUI for its own gallery and want the file."""
        comfy_out = tmp_path / "comfy_out"
        comfy_out.mkdir()
        orig = comfy_out / "clip.mp4"
        orig.write_bytes(b"comfy-side copy")
        ok, _, _ = self._run(tmp_path)
        assert ok
        assert orig.exists()                       # kept by default
        assert (tmp_path / "out.mp4").is_file()

    def test_image_to_video_wires_start_image(self, tmp_path):
        img = tmp_path / "start.png"
        img.write_bytes(b"\x89PNG\r\n\x1a\nfake")
        with patch.object(comfy, "_upload_image",
                          return_value="uploaded.png") as up:
            ok, _, captured = self._run(tmp_path, input_image=img)
        assert ok
        up.assert_called_once()
        wf = captured["workflow"]
        # The LoadImage node is injected with a fresh (role-resolved) id, not a
        # hardcoded one - locate it by class and confirm the latent's start_image
        # points at it.
        load_nodes = [(nid, n) for nid, n in wf.items()
                      if n.get("class_type") == "LoadImage"]
        assert len(load_nodes) == 1
        load_id, load_node = load_nodes[0]
        assert load_node["inputs"]["image"] == "uploaded.png"
        assert wf["6"]["inputs"]["start_image"] == [load_id, 0]


class TestWorkflowTemplate:
    def test_committed_template_has_expected_nodes(self):
        """Sanity-check the committed template is well-formed. Injection is by
        ROLE (resolve_sampler_roles + find_node_by_class), so a local override
        need not preserve these ids; the shipped template does."""
        wf = json.loads(
            (comfy._WORKFLOW_PATH).read_text(encoding="utf-8"))
        assert wf["4"]["class_type"] == "CLIPTextEncode"      # positive
        assert wf["5"]["class_type"] == "CLIPTextEncode"      # negative
        assert "length" in wf["6"]["inputs"]                  # video latent
        assert wf["8"]["class_type"] == "KSampler"
        assert "fps" in wf["10"]["inputs"]                    # CreateVideo
        # 4k+1 default and /16 dimensions
        assert (wf["6"]["inputs"]["length"] - 1) % 4 == 0
        assert wf["6"]["inputs"]["width"] % 16 == 0
        assert wf["6"]["inputs"]["height"] % 16 == 0


_AMD_STATS = {
    "system": {"os": "win32", "pytorch_version": "2.9.1+rocm7.13.0"},
    "devices": [{"name": "cuda:0 AMD Radeon RX 6900 XT : native", "type": "cuda", "index": 0}],
}
_NVIDIA_STATS = {
    "system": {"os": "win32", "pytorch_version": "2.9.1+cu128"},
    "devices": [{"name": "cuda:0 NVIDIA GeForce RTX 4090 : cudaMallocAsync", "type": "cuda",
                 "index": 0}],
}


class TestAmdTiledDecode:
    """The shipped Wan workflow decodes in spatial tiles on an AMD GPU and keeps
    its plain VAEDecode everywhere else."""

    def _run(self, tmp_path, stats, **kwargs):
        captured = {}
        said = []
        fake = _fake_comfy(captured, system_stats=stats)
        with patch.object(comfy, "workflow_path", return_value=comfy._WORKFLOW_PATH), \
             patch.object(comfy, "ensure_comfy", return_value=(True, "ComfyUI is running.")), \
             patch.object(comfy, "_localm_unload"), \
             patch.object(comfy_client, "_comfy_urlopen", fake), \
             patch.object(comfy.time, "sleep"), \
             patch.dict(os.environ, {"COMFY_OUTPUT_DIR": str(tmp_path / "comfy_out")}):
            ok, msg = comfy.generate_video("a red fox running", tmp_path / "out.mp4",
                                           on_progress=said.append, **kwargs)
        assert ok, msg
        return captured["workflow"], said

    def test_shipped_workflow_decode_is_tiled_on_amd(self, tmp_path):
        shipped = json.loads(comfy._WORKFLOW_PATH.read_text(encoding="utf-8"))
        decode_id = next(k for k, n in shipped.items() if n["class_type"] == "VAEDecode")
        wf, said = self._run(tmp_path, _AMD_STATS, seconds=5.0, fps=24)
        node = wf[decode_id]
        assert node["class_type"] == "VAEDecodeTiled"
        assert node["inputs"]["samples"] == shipped[decode_id]["inputs"]["samples"]
        assert node["inputs"]["vae"] == shipped[decode_id]["inputs"]["vae"]
        assert node["inputs"]["tile_size"] == comfy.AMD_VAE_DECODE_TILE_PX
        assert node["inputs"]["overlap"] == comfy.AMD_VAE_DECODE_OVERLAP_PX
        assert node["inputs"]["temporal_size"] >= 121
        assert node["inputs"]["temporal_size"] % 4 == 0
        assert not any(n["class_type"] == "VAEDecode" for n in wf.values())
        create = next(n for n in wf.values() if n["class_type"] == "CreateVideo")
        assert create["inputs"]["images"] == [decode_id, 0]
        assert any("px tiles" in line for line in said)

    def test_tiled_inputs_are_within_comfy_bounds(self, tmp_path):
        wf, _ = self._run(tmp_path, _AMD_STATS, seconds=0.2, fps=24, width=640, height=352)
        node = next(n for n in wf.values() if n["class_type"] == "VAEDecodeTiled")
        inputs = node["inputs"]
        assert 64 <= inputs["tile_size"] <= 4096 and inputs["tile_size"] % 32 == 0
        assert 0 <= inputs["overlap"] <= 4096
        assert inputs["tile_size"] >= inputs["overlap"] * 4
        assert 8 <= inputs["temporal_size"] <= 4096
        assert 4 <= inputs["temporal_overlap"] <= 4096

    def test_shipped_workflow_decode_untouched_on_nvidia(self, tmp_path):
        shipped = json.loads(comfy._WORKFLOW_PATH.read_text(encoding="utf-8"))
        wf, said = self._run(tmp_path, _NVIDIA_STATS)
        for node_id, node in shipped.items():
            if node["class_type"] == "VAEDecode":
                assert wf[node_id] == node
        assert not any(n["class_type"] == "VAEDecodeTiled" for n in wf.values())
        assert not any("px tiles" in line for line in said)

    def test_unreadable_stats_keep_the_plain_decode(self, tmp_path):
        wf, _ = self._run(tmp_path, None)
        assert any(n["class_type"] == "VAEDecode" for n in wf.values())
        assert not any(n["class_type"] == "VAEDecodeTiled" for n in wf.values())


class TestComfyRunsOnAmd:
    def _ask(self, payload):
        def fake(url, timeout=None):
            if isinstance(payload, Exception):
                raise payload
            m = MagicMock()
            m.__enter__ = lambda s=m: s
            m.__exit__ = MagicMock(return_value=False)
            m.read.return_value = json.dumps(payload).encode()
            return m
        with patch.object(comfy_client, "_comfy_urlopen", fake):
            return comfy_client.comfy_runs_on_amd("http://127.0.0.1:8189")

    def test_rocm_torch_is_amd(self):
        assert self._ask(_AMD_STATS) is True

    def test_zluda_device_name_is_amd(self):
        stats = {"system": {"pytorch_version": "2.7.0+cu118"},
                 "devices": [{"name": "cuda:0 AMD Radeon RX 6800 [ZLUDA] : native"}]}
        assert self._ask(stats) is True

    def test_nvidia_is_not_amd(self):
        assert self._ask(_NVIDIA_STATS) is False

    def test_no_devices_is_unknown(self):
        assert self._ask({"system": {"pytorch_version": "2.9.1+cu128"}}) is None

    def test_unreachable_is_unknown(self):
        assert self._ask(OSError("refused")) is None


class TestReporterFirstLastFrameWorkflow:
    """The first-last-frame Wan 2.2 workflow of GitHub issue 3488."""

    @staticmethod
    def _wf():
        p = Path(__file__).parent / "fixtures" / "comfy" / "wan22_flf_api.json"
        return json.loads(p.read_text(encoding="utf-8"))

    @staticmethod
    def _build(wf, files, **kw):
        args = dict(prompt="MY PROMPT", negative_prompt="MY NEGATIVE", frames=17, fps=16,
                    width=None, height=None, steps=30, cfg=None, seed=7, float_type=None,
                    files=files, info=None)
        args.update(kw)
        return comfy._build_video_workflow(wf, **args)

    def test_each_image_prompt_and_both_stages(self, tmp_path):
        start, end = tmp_path / "s.png", tmp_path / "e.png"
        for f in (start, end):
            f.write_bytes(b"\x89PNG\r\n\x1a\n")
        wf = self._wf()
        ok, msg, prepared = self._build(wf, {"start_image": start, "end_image": end})
        assert ok, msg
        assert prepared.warnings == []
        from localm.media import comfy_inputs as ci
        ci.apply_media_bindings(wf, prepared.bindings, {"start_image": "up_s.png", "end_image": "up_e.png"})
        assert wf["1"]["inputs"]["image"] == "up_s.png"
        assert wf["17"]["inputs"]["image"] == "up_e.png"
        assert sum(1 for n in wf.values() if n["class_type"] == "LoadImage") == 2
        assert wf["8"]["inputs"]["text"] == "MY PROMPT"
        assert wf["9"]["inputs"]["text"] == "MY NEGATIVE"
        assert wf["10"]["inputs"]["length"] == 17
        hi, lo = wf["11"]["inputs"], wf["12"]["inputs"]
        assert (hi["steps"], hi["start_at_step"], hi["end_at_step"]) == (30, 0, 15)
        assert (lo["steps"], lo["start_at_step"], lo["end_at_step"]) == (30, 15, 30)
        assert hi["add_noise"] == "enable" and lo["add_noise"] == "disable"
        assert hi["return_with_leftover_noise"] == "enable"

    @staticmethod
    def _info():
        p = Path(__file__).parent / "fixtures" / "comfy" / "wan22_flf_object_info.json"
        return json.loads(p.read_text(encoding="utf-8"))

    def _images(self, tmp_path):
        start, end = tmp_path / "s.png", tmp_path / "e.png"
        for f in (start, end):
            f.write_bytes(b"\x89PNG\r\n\x1a\n")
        return {"start_image": start, "end_image": end}

    def test_request_values_win_over_workflow_fields_and_are_named(self, tmp_path):
        wf = self._wf()
        ok, msg, prepared = self._build(
            wf, self._images(tmp_path), info=self._info(),
            workflow_inputs={"10": {"length": 33}, "6": {"shift": 7.5}})
        assert ok, msg
        assert wf["10"]["inputs"]["length"] == 17 and wf["6"]["inputs"]["shift"] == 7.5
        notes = [w for w in prepared.warnings if "workflow field" in w]
        assert len(notes) == 1 and ".length" in notes[0]
        assert prepared.fields == {"10.length": 17, "6.shift": 7.5}
        assert prepared.record()["workflow_inputs"] == {"10.length": 17, "6.shift": 7.5}
        assert set(prepared.record()["input_files"]) == {"start_image", "end_image"}

    def test_negative_and_size_the_workflow_cannot_take_are_reported(self, tmp_path):
        wf = self._wf()
        del wf["9"]["inputs"]["text"]
        del wf["10"]["inputs"]["width"]
        ok, msg, prepared = self._build(wf, self._images(tmp_path), width=640)
        assert ok, msg
        assert any("negative prompt was not used" in w for w in prepared.warnings)
        assert any("width (640) was not used" in w for w in prepared.warnings)

    def test_end_image_given_twice_is_refused_before_comfyui_starts(self, tmp_path, monkeypatch):
        monkeypatch.setattr(comfy, "ensure_comfy",
                            lambda *a, **k: pytest.fail("ComfyUI was started"))
        img = tmp_path / "e.png"
        img.write_bytes(b"\x89PNG\r\n\x1a\n")
        ok, msg = comfy.generate_video("p", tmp_path / "o.mp4", end_image=img,
                                       images={"end_image": img})
        assert not ok and "end_image" in msg

    def test_missing_end_image_is_refused_by_title(self, tmp_path):
        start = tmp_path / "s.png"
        start.write_bytes(b"\x89PNG\r\n\x1a\n")
        ok, msg, _ = self._build(self._wf(), {"start_image": start})
        assert not ok
        assert "End image" in msg

    @pytest.mark.parametrize("steps, split", [(1, (1, 1)), (2, (1, 1)), (3, (2, 2)), (20, (10, 10))])
    def test_split_rescale_small_step_counts(self, tmp_path, steps, split):
        wf = self._wf()
        for nid in ("1", "17"):
            wf[nid]["inputs"]["image"] = "kept.png"
        ok, msg, _ = self._build(wf, {}, steps=steps)
        assert ok, msg
        hi, lo = wf["11"]["inputs"], wf["12"]["inputs"]
        assert (hi["end_at_step"], lo["start_at_step"]) == split
        assert lo["end_at_step"] == steps

    def test_end_sentinel_kept(self, tmp_path):
        wf = self._wf()
        for nid in ("1", "17"):
            wf[nid]["inputs"]["image"] = "kept.png"
        wf["12"]["inputs"]["end_at_step"] = 10000
        ok, msg, _ = self._build(wf, {}, steps=30)
        assert ok, msg
        assert wf["12"]["inputs"]["end_at_step"] == 10000


class TestVideoInputInventory:
    """Every input the video page, HTTP API and CLI offer reaches the graph, on the
    shipped template, the #3488 first-last-frame workflow and a user I2V workflow
    with a LoRA loader."""

    ARGS = dict(prompt="INV PROMPT", negative_prompt="INV NEGATIVE", frames=33, fps=12,
                width=640, height=368, steps=9, cfg=4.5, seed=4242, float_type="fp8_e4m3fn")

    @staticmethod
    def _load(name):
        if name == "shipped":
            return json.loads((Path(comfy.__file__).parent / "wan_workflow.json").read_text(encoding="utf-8"))
        if name == "flf":
            p = Path(__file__).parent / "fixtures" / "comfy" / "wan22_flf_api.json"
            return json.loads(p.read_text(encoding="utf-8"))
        return {
            "1": {"class_type": "UNETLoader", "inputs": {"unet_name": "wan.safetensors", "weight_dtype": "default"}},
            "2": {"class_type": "LoraLoaderModelOnly", "_meta": {"title": "Style LoRA"},
                  "inputs": {"model": ["1", 0], "lora_name": "style.safetensors", "strength_model": 1.0}},
            "3": {"class_type": "CLIPLoader", "inputs": {"clip_name": "umt5.safetensors", "type": "wan"}},
            "4": {"class_type": "VAELoader", "inputs": {"vae_name": "vae.safetensors"}},
            "5": {"class_type": "LoadImage", "_meta": {"title": "Photo"}, "inputs": {"image": "example.png"}},
            "6": {"class_type": "CLIPTextEncode", "inputs": {"text": "", "clip": ["3", 0]}},
            "7": {"class_type": "CLIPTextEncode", "inputs": {"text": "", "clip": ["3", 0]}},
            "8": {"class_type": "WanImageToVideo", "inputs": {
                "positive": ["6", 0], "negative": ["7", 0], "vae": ["4", 0], "start_image": ["5", 0],
                "width": 832, "height": 480, "length": 81, "batch_size": 1}},
            "9": {"class_type": "KSampler", "inputs": {
                "model": ["2", 0], "positive": ["8", 0], "negative": ["8", 1], "latent_image": ["8", 2],
                "seed": 1, "steps": 20, "cfg": 6.0, "sampler_name": "uni_pc", "scheduler": "simple",
                "denoise": 1.0}},
            "10": {"class_type": "VAEDecode", "inputs": {"samples": ["9", 0], "vae": ["4", 0]}},
            "11": {"class_type": "CreateVideo", "inputs": {"images": ["10", 0], "fps": 16}},
            "12": {"class_type": "SaveVideo", "inputs": {"video": ["11", 0], "filename_prefix": "v"}},
        }

    @staticmethod
    def _png(tmp_path, name):
        f = tmp_path / name
        f.write_bytes(b"\x89PNG\r\n\x1a\n")
        return f

    def _build(self, wf, files, **kw):
        args = dict(self.ARGS, files=files, info=None)
        args.update(kw)
        return comfy._build_video_workflow(wf, **args)

    @staticmethod
    def _nodes(wf, cls):
        return [n["inputs"] for n in wf.values() if n["class_type"] == cls]

    def test_shipped_template(self, tmp_path):
        from localm.media import comfy_inputs as ci
        wf = self._load("shipped")
        ok, msg, prepared = self._build(wf, {"start_image": self._png(tmp_path, "s.png")})
        assert ok, msg
        ci.apply_media_bindings(wf, prepared.bindings, {"start_image": "up_s.png"})
        assert wf["4"]["inputs"]["text"] == "INV PROMPT" and wf["5"]["inputs"]["text"] == "INV NEGATIVE"
        lat = wf["6"]["inputs"]
        assert (lat["width"], lat["height"], lat["length"]) == (640, 368, 33)
        src = lat["start_image"][0]
        assert wf[src]["class_type"] == "LoadImage" and wf[src]["inputs"]["image"] == "up_s.png"
        k = wf["8"]["inputs"]
        assert (k["steps"], k["cfg"], k["seed"]) == (9, 4.5, 4242)
        assert wf["10"]["inputs"]["fps"] == 12
        assert wf["1"]["inputs"]["weight_dtype"] == "fp8_e4m3fn"
        assert prepared.warnings == []

    def test_shipped_template_refuses_an_end_image_by_name(self, tmp_path):
        ok, msg, _ = self._build(self._load("shipped"), {"end_image": self._png(tmp_path, "e.png")})
        assert not ok and "end image" in msg.lower()

    def test_first_last_frame_workflow(self, tmp_path):
        from localm.media import comfy_inputs as ci
        wf = self._load("flf")
        info = json.loads((Path(__file__).parent / "fixtures" / "comfy" /
                           "wan22_flf_object_info.json").read_text(encoding="utf-8"))
        ok, msg, prepared = self._build(wf, {"start_image": self._png(tmp_path, "s.png"),
                                              "end_image": self._png(tmp_path, "e.png")},
                                        workflow_inputs={"6": {"shift": 7.5}}, info=info)
        assert ok, msg
        ci.apply_media_bindings(wf, prepared.bindings, {"start_image": "up_s.png", "end_image": "up_e.png"})
        assert (wf["1"]["inputs"]["image"], wf["17"]["inputs"]["image"]) == ("up_s.png", "up_e.png")
        assert wf["8"]["inputs"]["text"] == "INV PROMPT" and wf["9"]["inputs"]["text"] == "INV NEGATIVE"
        lat = wf["10"]["inputs"]
        assert (lat["width"], lat["height"], lat["length"]) == (640, 368, 33)
        for sid in ("11", "12"):
            k = wf[sid]["inputs"]
            assert (k["steps"], k["cfg"], k["noise_seed"]) == (9, 4.5, 4242)
        assert wf["11"]["inputs"]["end_at_step"] == wf["12"]["inputs"]["start_at_step"]
        assert wf["14"]["inputs"]["fps"] == 12
        assert (wf["6"]["inputs"]["shift"], wf["7"]["inputs"]["shift"]) == (7.5, 5)
        (note,) = prepared.warnings
        assert "fp8_e4m3fn" in note and "UNETLoader" in note

    def test_user_i2v_workflow_with_a_lora_loader(self, tmp_path):
        from localm.media import comfy_inputs as ci
        wf = self._load("user")
        info = {
            "LoraLoaderModelOnly": {"input": {"required": {
                "model": ["MODEL"], "lora_name": [["style.safetensors"]],
                "strength_model": ["FLOAT", {"min": -100.0, "max": 100.0}]}},
                "output": ["MODEL"], "output_name": ["MODEL"], "output_node": False},
            "KSampler": {"input": {"required": {
                "model": ["MODEL"], "seed": ["INT", {}], "steps": ["INT", {"min": 1}],
                "cfg": ["FLOAT", {}], "sampler_name": [["euler", "uni_pc"]],
                "scheduler": [["simple"]], "positive": ["CONDITIONING"],
                "negative": ["CONDITIONING"], "latent_image": ["LATENT"],
                "denoise": ["FLOAT", {}]}},
                "output": ["LATENT"], "output_name": ["LATENT"], "output_node": False},
        }
        ok, msg, prepared = self._build(wf, {"start_image": self._png(tmp_path, "s.png")},
                                        workflow_inputs={"2": {"strength_model": 0.6},
                                                         "9": {"sampler_name": "euler"}},
                                        info=info)
        assert ok, msg
        ci.apply_media_bindings(wf, prepared.bindings, {"start_image": "up_s.png"})
        assert wf["5"]["inputs"]["image"] == "up_s.png"
        assert self._nodes(wf, "LoadImage") == [wf["5"]["inputs"]]
        assert wf["6"]["inputs"]["text"] == "INV PROMPT" and wf["7"]["inputs"]["text"] == "INV NEGATIVE"
        lat = wf["8"]["inputs"]
        assert (lat["width"], lat["height"], lat["length"]) == (640, 368, 33)
        k = wf["9"]["inputs"]
        assert (k["steps"], k["cfg"], k["seed"], k["sampler_name"]) == (9, 4.5, 4242, "euler")
        assert wf["2"]["inputs"]["strength_model"] == 0.6
        assert wf["11"]["inputs"]["fps"] == 12
        assert wf["1"]["inputs"]["weight_dtype"] == "fp8_e4m3fn"

    _LORA_INFO = {"LoraLoaderModelOnly": {
        "input": {"required": {"model": ["MODEL"],
                               "lora_name": [["style.safetensors", "hi.safetensors"]],
                               "strength_model": ["FLOAT", {"min": -100.0, "max": 100.0}]}},
        "output": ["MODEL"], "output_name": ["MODEL"], "output_node": False}}

    @staticmethod
    def _lora(name, stage="both", strength=0.7):
        return {"name": name, "file": f"{name}.safetensors", "strength": strength, "stage": stage}

    def _model_path(self, wf, sid):
        """The node ids the sampler *sid*'s model link passes, sampler side first."""
        out, link = [], wf[sid]["inputs"]["model"]
        while isinstance(link, list):
            out.append(link[0])
            link = wf[link[0]]["inputs"].get("model")
        return out

    def test_a_lora_goes_after_the_model_loader_of_each_graph(self):
        from localm.media import comfy_inputs as ci
        for graph in ("shipped", "flf", "user"):
            wf = self._load(graph)
            chain = ci.sampler_chain(wf, None)
            roots = ci.model_roots(wf, chain)
            added = ci.insert_loras(wf, chain, [self._lora("style")], self._LORA_INFO)
            assert len(added) == len(roots) >= 1, graph
            for sid in chain:
                path = self._model_path(wf, sid)
                lora = path[-2]
                assert wf[lora]["class_type"] == "LoraLoaderModelOnly", (graph, path)
                assert wf[lora]["inputs"]["lora_name"] == "style.safetensors"
                assert wf[lora]["inputs"]["strength_model"] == 0.7
                assert (path[-1], 0) in roots
        user = self._load("user")
        chain = ci.sampler_chain(user, None)
        ci.insert_loras(user, chain, [self._lora("style")], self._LORA_INFO)
        assert [user[n]["class_type"] for n in self._model_path(user, chain[0])][-3:] == [
            "LoraLoaderModelOnly", "LoraLoaderModelOnly", user["1"]["class_type"]]

    def test_a_two_model_chain_takes_a_lora_per_stage(self):
        from localm.media import comfy_inputs as ci
        wf = self._load("flf")
        chain = ci.sampler_chain(wf, None)
        hi_root, lo_root = ci.model_roots(wf, chain)
        ci.insert_loras(wf, chain, [self._lora("hi", "high", 0.5), self._lora("style", "low")],
                        self._LORA_INFO)
        hi_path, lo_path = self._model_path(wf, chain[0]), self._model_path(wf, chain[-1])
        assert hi_path[-1] == hi_root[0] and lo_path[-1] == lo_root[0]
        assert wf[hi_path[-2]]["inputs"]["lora_name"] == "hi.safetensors"
        assert wf[lo_path[-2]]["inputs"]["lora_name"] == "style.safetensors"
        assert sum(1 for n in wf.values() if n["class_type"] == "LoraLoaderModelOnly") == 2

    @pytest.mark.parametrize("graph, lora, info, word", [
        ("shipped", {"stage": "high"}, None, "one diffusion model"),
        ("flf", {"file": "missing.safetensors"}, None, "does not list"),
        ("flf", {}, {}, "no LoraLoaderModelOnly"),
        ("flf", {"stage": "middle"}, None, "stage must be one of"),
    ])
    def test_a_lora_the_graph_or_comfyui_cannot_take_is_refused(self, graph, lora, info, word):
        from localm.media import comfy_inputs as ci
        wf = self._load(graph)
        chain = ci.sampler_chain(wf, None)
        with pytest.raises(ci.WorkflowInputError) as exc:
            ci.insert_loras(wf, chain, [{**self._lora("style"), **lora}],
                            self._LORA_INFO if info is None else info)
        assert word in str(exc.value)

    def test_the_builder_adds_the_requested_loras(self, tmp_path):
        wf = self._load("flf")
        info = json.loads((Path(__file__).parent / "fixtures" / "comfy" /
                           "wan22_flf_object_info.json").read_text(encoding="utf-8"))
        info.update(self._LORA_INFO)
        ok, msg, _ = self._build(wf, {"start_image": self._png(tmp_path, "s.png"),
                                      "end_image": self._png(tmp_path, "e.png")},
                                 info=info, loras=[self._lora("hi", "high")])
        assert ok, msg
        (lora,) = [n for n in wf.values() if n["class_type"] == "LoraLoaderModelOnly"]
        assert lora["inputs"]["lora_name"] == "hi.safetensors"
        ok, msg, _ = self._build(self._load("flf"), {}, info=info,
                                 loras=[self._lora("x", "high") | {"file": "nope"}])
        assert not ok and "does not list" in msg

    def test_user_i2v_workflow_without_its_image_is_refused_by_title(self):
        ok, msg, _ = self._build(self._load("user"), {})
        assert not ok and "Photo" in msg


def test_registered_lora_files_resolve_to_the_file_comfyui_lists(monkeypatch, tmp_path):
    import localm.config as cfg
    monkeypatch.setattr(cfg, "load_registry", lambda: {
        "style": {"model_type": "lora", "path": str(tmp_path / "Style v2.safetensors")},
        "chat": {"model_type": "llm", "path": str(tmp_path / "chat.gguf")}})
    files, refused = comfy._registered_lora_files([{"name": "style", "strength": 0.4,
                                                    "stage": "low"}])
    assert refused is None
    assert files == [{"name": "style", "file": "Style v2.safetensors", "strength": 0.4,
                      "stage": "low"}]
    assert comfy._registered_lora_files([{"name": "chat"}])[1] == "'chat' is not a registered LoRA."
    assert comfy._registered_lora_files(None) == ([], None)


@pytest.mark.parametrize("strength", ["0.5", float("nan"), float("inf"), True, None])
def test_a_lora_strength_that_is_not_a_finite_number_is_refused(strength):
    from localm.media import comfy_inputs as ci
    wf = TestVideoInputInventory._load("flf")
    chain = ci.sampler_chain(wf, None)
    lora = {"name": "style", "file": "style.safetensors", "strength": strength, "stage": "both"}
    with pytest.raises(ci.WorkflowInputError) as exc:
        ci.insert_loras(wf, chain, [lora], TestVideoInputInventory._LORA_INFO)
    assert "finite number" in str(exc.value)
    assert not any(n["class_type"] == "LoraLoaderModelOnly" for n in wf.values())
