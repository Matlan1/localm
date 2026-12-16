# SPDX-License-Identifier: AGPL-3.0-or-later
"""ComfyUI workflow import into native workflows: API and UI format, every
mapped node, and the report of what could not be kept."""

import copy

import pytest

from localm.media import comfy_import as ci
from localm.media import native_workflows as nw
from localm.media.sdcpp import sampling


@pytest.fixture(autouse=True)
def _first_party_plugins_available(monkeypatch):
    """Every first-party plugin counts as installed and enabled, so code that
    reaches one through ``localm.plugins.lookup`` runs in this file's tests."""
    monkeypatch.setattr("localm.plugins.lookup.is_available", lambda name: True)



def _flux_api():
    return {
        "10": {"class_type": "UNETLoader",
               "inputs": {"unet_name": "flux1-dev-Q8_0.gguf", "weight_dtype": "default"}},
        "11": {"class_type": "DualCLIPLoader",
               "inputs": {"clip_name1": "t5xxl_fp8_e4m3fn.safetensors",
                          "clip_name2": "clip_l.safetensors", "type": "flux"}},
        "12": {"class_type": "VAELoader", "inputs": {"vae_name": "ae.safetensors"}},
        "13": {"class_type": "LoraLoaderModelOnly",
               "inputs": {"model": ["10", 0], "lora_name": "styles/inkwash-style.safetensors",
                          "strength_model": 0.8}},
        "6": {"class_type": "CLIPTextEncode",
              "inputs": {"text": "a red fox", "clip": ["11", 0]}},
        "7": {"class_type": "CLIPTextEncode", "inputs": {"text": "blurry", "clip": ["11", 0]}},
        "26": {"class_type": "FluxGuidance",
               "inputs": {"conditioning": ["6", 0], "guidance": 3.0}},
        "27": {"class_type": "EmptySD3LatentImage",
               "inputs": {"width": 1024, "height": 768, "batch_size": 1}},
        "3": {"class_type": "KSampler",
              "inputs": {"model": ["13", 0], "seed": 42, "steps": 24, "cfg": 1.0,
                         "sampler_name": "euler", "scheduler": "simple", "denoise": 1.0,
                         "positive": ["26", 0], "negative": ["7", 0],
                         "latent_image": ["27", 0]}},
        "8": {"class_type": "VAEDecode", "inputs": {"samples": ["3", 0], "vae": ["12", 0]}},
        "9": {"class_type": "SaveImage", "inputs": {"images": ["8", 0],
                                                    "filename_prefix": "x"}},
        "40": {"class_type": "UpscaleModelLoader",
               "inputs": {"model_name": "4x.pth"}, "_meta": {"title": "Upscaler"}},
    }


def _ui(api: dict, *, control: bool = True, extra_nodes=()) -> dict:
    """The UI-format graph of API-format workflow *api*: widget values in the
    order ComfyUI keeps them, inputs wired through ``links``."""
    nodes, links = [], []
    link_id = 0
    for nid, node in api.items():
        widgets = []
        names = list(ci.WIDGETS.get(node["class_type"], ()))
        for name in names:
            if name == "control_after_generate":
                if control:
                    widgets.append("randomize")
                continue
            v = node["inputs"].get(name)
            if isinstance(v, list):
                v = None
            widgets.append(v)
        inputs = []
        for name, v in node["inputs"].items():
            if isinstance(v, list):
                link_id += 1
                links.append([link_id, int(v[0]), v[1], int(nid), len(inputs), "X"])
                inputs.append({"name": name, "type": "X", "link": link_id})
        nodes.append({"id": int(nid), "type": node["class_type"], "inputs": inputs,
                      "widgets_values": widgets, "mode": 0,
                      "title": (node.get("_meta") or {}).get("title")})
    nodes.extend(extra_nodes)
    return {"last_node_id": 99, "nodes": nodes, "links": links, "version": 0.4,
            "extra": {"title": "Fox"}}


def _check_flux(wf, report):
    assert wf["models"]["model"]["file"] == "flux1-dev-Q8_0.gguf"
    assert wf["models"]["model"]["source"]["sha256"] == (
        "129032f32224bf7138f16e18673d8008ba5f84c1ec74063bf4511a8bb4cf553d")
    assert wf["models"]["clip_l"]["file"] == "clip_l.safetensors"
    assert wf["models"]["t5xxl"]["file"] == "t5xxl_fp8_e4m3fn.safetensors"
    assert wf["models"]["vae"]["source"]["sha256"].startswith("afc8e282")
    (lora,) = wf["loras"]
    assert lora["file"] == "inkwash-style.safetensors" and lora["strength"] == 0.8
    assert lora["comfy"] == {"class_type": "LoraLoaderModelOnly", "input_name": "lora_name"}
    assert wf["params"] == {"steps": 24, "cfg": 1.0, "seed": 42, "sample_method": "euler",
                            "scheduler": "simple", "prompt": "a red fox",
                            "negative_prompt": "blurry", "guidance": 3.0,
                            "width": 1024, "height": 768}
    assert {i["class_type"] for i in report["implicit"]} == {"VAEDecode", "SaveImage"}
    assert report["unsupported"] == [{"node": "40", "class_type": "UpscaleModelLoader",
                                      "title": "Upscaler"}]
    assert "UpscaleModelLoader" in wf["description"]
    assert not any("seed" in n for n in report["notes"])


def test_api_format_flux_graph():
    wf, report = ci.convert(_flux_api(), "image", reg={})
    assert report["kind"] == "comfy-api"
    _check_flux(wf, report)
    assert wf["name"] == "Imported ComfyUI workflow"


@pytest.mark.parametrize("control", [True, False])
def test_ui_format_flux_graph_maps_the_same(control):
    wf, report = ci.convert(_ui(_flux_api(), control=control), "image", reg={})
    assert report["kind"] == "comfy-ui"
    _check_flux(wf, report)
    assert wf["name"] == "Fox"


def test_ui_widget_names_follow_the_seed_control():
    assert ci._widget_names("KSampler", [1, "fixed", 20])[:3] == ["seed",
                                                                   "control_after_generate",
                                                                   "steps"]
    assert ci._widget_names("KSampler", [1, 20])[:2] == ["seed", "steps"]


def test_every_mapped_sampler_and_scheduler_is_a_native_name():
    assert set(ci.SAMPLER_NAMES.values()) <= set(sampling.SAMPLE_METHODS)
    assert set(ci.SCHEDULER_NAMES.values()) <= set(sampling.SCHEDULERS)


def test_registered_file_keeps_its_registry_name(tmp_path):
    f = tmp_path / "flux1-dev-Q8_0.gguf"
    f.write_bytes(b"x")
    wf, _ = ci.convert(_flux_api(), "image",
                       reg={"my-flux": {"path": str(f), "model_type": "diffusion-unet"}})
    assert wf["models"]["model"]["name"] == "my-flux"


def test_wan_video_graph():
    api = {
        "1": {"class_type": "UNETLoader",
              "inputs": {"unet_name": "wan2.1_t2v_1.3B_fp16.safetensors",
                         "weight_dtype": "fp8_e4m3fn"}},
        "2": {"class_type": "CLIPLoader",
              "inputs": {"clip_name": "umt5_xxl_fp8_e4m3fn_scaled.safetensors", "type": "wan"}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": "wan_2.1_vae.safetensors"}},
        "4": {"class_type": "ModelSamplingSD3", "inputs": {"model": ["1", 0], "shift": 8.0}},
        "5": {"class_type": "CLIPTextEncode", "inputs": {"text": "a cat", "clip": ["2", 0]}},
        "6": {"class_type": "CLIPTextEncode", "inputs": {"text": "static", "clip": ["2", 0]}},
        "7": {"class_type": "EmptyHunyuanLatentVideo",
              "inputs": {"width": 832, "height": 480, "length": 33, "batch_size": 1}},
        "8": {"class_type": "KSampler",
              "inputs": {"model": ["4", 0], "seed": 1, "steps": 30, "cfg": 6.0,
                         "sampler_name": "uni_pc", "scheduler": "ddim_uniform",
                         "denoise": 1.0, "positive": ["5", 0], "negative": ["6", 0],
                         "latent_image": ["7", 0]}},
        "9": {"class_type": "VAEDecode", "inputs": {"samples": ["8", 0], "vae": ["3", 0]}},
        "10": {"class_type": "CreateVideo", "inputs": {"images": ["9", 0], "fps": 16.0}},
        "11": {"class_type": "SaveVideo", "inputs": {"video": ["10", 0]}},
    }
    for data in (api, _ui(api)):
        wf, report = ci.convert(data, "video", reg={})
        assert set(wf["models"]) == {"model", "t5xxl", "vae"}
        assert wf["models"]["model"]["source"]["sha256"].startswith("be531024")
        assert wf["models"]["t5xxl"]["source"]["repo"] == "Comfy-Org/Wan-2.2"
        assert wf["params"] == {"steps": 30, "cfg": 6.0, "seed": 1, "prompt": "a cat",
                                "negative_prompt": "static", "flow_shift": 8.0,
                                "width": 832, "height": 480, "fps": 16, "seconds": 2.06}
        notes = " ".join(report["notes"])
        assert "uni_pc" in notes and "ddim_uniform" in notes and "fp8_e4m3fn" in notes
        assert report["unsupported"] == []


def test_seconds_round_trip_to_the_same_frame_count():
    from localm.plugins.builtin.video.backends.native import frame_count
    for length, fps in ((33, 16), (81, 16), (49, 24), (121, 24)):
        assert frame_count(round(length / fps, 2), fps) == length


def test_music_graph_keeps_params_and_explains_the_checkpoint():
    api = {
        "1": {"class_type": "CheckpointLoaderSimple",
              "inputs": {"ckpt_name": "ace_step_v1_3.5b.safetensors"}},
        "2": {"class_type": "TextEncodeAceStepAudio",
              "inputs": {"clip": ["1", 1], "tags": "lofi, piano", "lyrics": "[verse]\nla",
                         "lyrics_strength": 0.9}},
        "3": {"class_type": "EmptyAceStepLatentAudio", "inputs": {"seconds": 95.0,
                                                                  "batch_size": 1}},
        "4": {"class_type": "ModelSamplingSD3", "inputs": {"model": ["1", 0], "shift": 5.0}},
        "5": {"class_type": "KSampler",
              "inputs": {"model": ["4", 0], "seed": 3, "steps": 50, "cfg": 5.0,
                         "sampler_name": "euler", "scheduler": "simple", "denoise": 1.0,
                         "positive": ["2", 0], "negative": ["2", 0],
                         "latent_image": ["3", 0]}},
        "6": {"class_type": "VAEDecodeAudio", "inputs": {"samples": ["5", 0], "vae": ["1", 2]}},
        "7": {"class_type": "SaveAudio", "inputs": {"audio": ["6", 0]}},
    }
    wf, report = ci.convert(api, "music", reg={})
    assert wf["models"] == {}
    assert wf["params"] == {"steps": 50, "cfg": 5.0, "seed": 3, "shift": 5.0, "duration_seconds": 95.0,
                            "tags": "lofi, piano", "lyrics": "[verse]\nla"}
    notes = " ".join(report["notes"])
    assert "ACE-Step 1.5" in notes and "lyrics strength 0.9" in notes
    assert report["unsupported"] == []


def test_dropped_values_are_reported():
    api = _flux_api()
    api["3"]["inputs"].update(denoise=0.6, sampler_name="dpm_fast", steps=500)
    api["50"] = copy.deepcopy(api["3"])
    api["13"]["inputs"]["strength_model"] = 9.0
    api["60"] = {"class_type": "CLIPLoader",
                 "inputs": {"clip_name": "mystery.safetensors", "type": "sd3"}}
    api["61"] = {"class_type": "CLIPTextEncode", "inputs": {"text": "orphan"}}
    wf, report = ci.convert(api, "image", reg={})
    notes = " ".join(report["notes"])
    for needle in ("denoise 0.6", "dpm_fast", "between", "2 samplers", "clamped",
                   "mystery.safetensors", "not connected"):
        assert needle in notes, needle
    assert "steps" not in wf["params"] and wf["loras"][0]["strength"] == 4.0


def test_slot_without_a_place_in_the_media_is_reported():
    api = {"1": {"class_type": "DualCLIPLoader",
                 "inputs": {"clip_name1": "clip_l.safetensors",
                            "clip_name2": "t5xxl_fp8_e4m3fn.safetensors", "type": "flux"}},
           "2": {"class_type": "VAELoader", "inputs": {"vae_name": "ae.safetensors"}}}
    wf, report = ci.convert(api, "video", reg={})
    assert set(wf["models"]) == {"t5xxl", "vae"}
    assert any("no video slot" in n for n in report["notes"])


def test_primitive_linked_values_and_muted_nodes():
    api = _flux_api()
    ui = _ui(api)
    prim = {"id": 70, "type": "PrimitiveNode", "inputs": [], "widgets_values": [12],
            "mode": 0}
    muted = {"id": 71, "type": "LoraLoader", "inputs": [],
             "widgets_values": ["x.safetensors", 1, 1], "mode": 4}
    ui["nodes"] += [prim, muted]
    for node in ui["nodes"]:
        if node["type"] == "KSampler":
            ui["links"].append([500, 70, 0, node["id"], 9, "INT"])
            node["inputs"].append({"name": "steps", "type": "INT", "link": 500})
    wf, report = ci.convert(ui, "image", reg={})
    assert wf["params"]["steps"] == 12 and len(wf["loras"]) == 1
    assert any("bypassed" in n and "LoraLoader #71" in n for n in report["notes"])


def test_value_from_a_non_primitive_link_is_reported():
    api = _flux_api()
    api["6"]["inputs"]["text"] = ["80", 0]
    api["80"] = {"class_type": "StringConcat", "inputs": {}}
    wf, report = ci.convert(api, "image", reg={})
    assert "prompt" not in wf["params"]
    assert any("'text' comes from StringConcat #80" in n for n in report["notes"])
    assert {"node": "80", "class_type": "StringConcat", "title": ""} in report["unsupported"]


def test_cycles_and_dangling_links_terminate():
    api = {"1": {"class_type": "KSampler",
                 "inputs": {"model": ["2", 0], "positive": ["3", 0], "steps": 5,
                            "latent_image": ["9", 0]}},
           "2": {"class_type": "ModelSamplingSD3", "inputs": {"model": ["2", 0], "shift": 1}},
           "3": {"class_type": "FluxGuidance", "inputs": {"conditioning": ["3", 0],
                                                          "guidance": 2}}}
    wf, report = ci.convert(api, "image", reg={})
    assert wf["params"]["steps"] == 5 and wf["params"]["guidance"] == 2.0


def test_not_a_workflow_or_nothing_mapped():
    for data in ({}, [], {"nodes": "x"}, {"a": 1}, "text"):
        assert not ci.is_comfy_workflow(data)
        with pytest.raises(ValueError):
            ci.convert(data, "image", reg={})
    with pytest.raises(ValueError, match="maps to"):
        ci.convert({"1": {"class_type": "Wobble", "inputs": {}}}, "image", reg={})
    big = {str(i): {"class_type": "Note", "inputs": {}} for i in range(ci.MAX_NODES + 1)}
    with pytest.raises(ValueError, match="more than"):
        ci.convert(big, "image", reg={})


def test_import_stores_the_converted_workflow():
    wid, report = nw.import_workflow("image", _flux_api())
    assert report["kind"] == "comfy-api"
    wf = nw.get_workflow("image", wid)
    res = nw.resolve(wf, "image", {})
    lora = next(m for m in res["missing"] if m["slot"] == "lora 1")
    assert lora["searchable"] is True and lora["class_type"] == "LoraLoaderModelOnly"
    main = next(m for m in res["missing"] if m["slot"] == "model")
    assert main["source"]["origin"] == "curated"
    assert main["source"]["spec"] == "city96/FLUX.1-dev-gguf:flux1-dev-Q8_0.gguf"


def test_title_with_a_control_character_still_imports():
    ui = _ui(_flux_api())
    ui["extra"]["title"] = "Fox\x07 graph"
    wf, _ = ci.convert(ui, "image", reg={})
    assert wf["name"] == "Fox graph"


def test_more_dropped_values_are_reported():
    api = _flux_api()
    api["3"] = {"class_type": "KSamplerAdvanced",
                "inputs": {"model": ["13", 0], "add_noise": "disable", "noise_seed": 1,
                           "steps": 20, "cfg": 1.0, "sampler_name": "euler",
                           "scheduler": "simple", "positive": ["26", 0], "negative": ["7", 0],
                           "latent_image": ["27", 0], "start_at_step": 0, "end_at_step": 10000,
                           "return_with_leftover_noise": "enable"}}
    api["90"] = {"class_type": "ModelSamplingSD3", "inputs": {"shift": 2.0}}
    api["91"] = {"class_type": "ModelSamplingSD3", "inputs": {"shift": 3.0}}
    wf, report = ci.convert(api, "video", reg={})
    notes = " ".join(report["notes"])
    assert "add_noise 'disable'" in notes and "return_with_leftover_noise 'enable'" in notes
    assert "ModelSamplingSD3 #91: a second sampling shift" in notes
    assert wf["params"]["flow_shift"] == 2.0


def test_music_duration_conflict_and_second_encoder_are_reported():
    api = {
        "1": {"class_type": "EmptyAceStepLatentAudio", "inputs": {"seconds": 60.0}},
        "2": {"class_type": "TextEncodeAceStepAudio15",
              "inputs": {"tags": "a", "lyrics": "", "duration": 90.0}},
        "3": {"class_type": "TextEncodeAceStepAudio", "inputs": {"tags": "b", "lyrics": ""}},
    }
    wf, report = ci.convert(api, "music", reg={})
    notes = " ".join(report["notes"])
    assert wf["params"]["duration_seconds"] == 60.0 and wf["params"]["tags"] == "a"
    assert "duration 90 differs" in notes and "#3: a second one was not used" in notes


def test_huge_and_non_dict_values_are_notes_not_crashes():
    api = _flux_api()
    api["27"]["inputs"]["width"] = 10 ** 400
    api["13"]["inputs"]["strength_model"] = 10 ** 400
    api["50"] = {"class_type": "VAELoader", "inputs": ["ae.safetensors"]}
    wf, report = ci.convert(api, "image", reg={})
    assert "width" not in wf["params"] and wf["loras"][0]["strength"] == 1.0
    assert any("VAELoader #50: its inputs are not readable" in n for n in report["notes"])



def test_the_shipped_example_workflow_keeps_model_steps_guidance_and_prompt():
    import json
    from pathlib import Path

    import localm.image_gen as image_gen
    example = Path(image_gen.__file__).with_name("flux_workflow.example.json")
    wf, report = ci.convert(json.loads(example.read_text(encoding="utf-8")), "image", reg={})
    assert wf["models"]["model"]["file"] == "flux1-dev-Q8_0.gguf"
    assert {k: wf["params"][k] for k in ("steps", "sample_method", "scheduler", "guidance",
                                         "prompt", "width", "height")} == {
        "steps": 20, "sample_method": "euler", "scheduler": "simple", "guidance": 3.5,
        "prompt": "PROMPT_PLACEHOLDER", "width": 1024, "height": 1024}
    assert {u["class_type"] for u in report["unsupported"]} == {"ModelSamplingFlux"}


def test_a_custom_sampler_with_a_cfg_guider_keeps_cfg_and_both_prompts():
    graph = {
        "1": {"class_type": "UnetLoaderGGUFAdvanced", "inputs": {"unet_name": "sd3.gguf"}},
        "2": {"class_type": "CLIPTextEncode", "inputs": {"text": "a lighthouse"}},
        "3": {"class_type": "CLIPTextEncode", "inputs": {"text": "fog"}},
        "4": {"class_type": "CFGGuider", "inputs": {"model": ["1", 0], "positive": ["2", 0],
                                                    "negative": ["3", 0], "cfg": 4.5}},
        "5": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "dpmpp_2m"}},
        "6": {"class_type": "BasicScheduler", "inputs": {"model": ["1", 0], "steps": 28,
                                                         "scheduler": "karras",
                                                         "denoise": 0.6}},
        "7": {"class_type": "RandomNoise", "inputs": {"noise_seed": 7}},
        "8": {"class_type": "EmptySD3LatentImage",
              "inputs": {"width": 832, "height": 1216, "batch_size": 1}},
        "9": {"class_type": "SamplerCustomAdvanced",
              "inputs": {"noise": ["7", 0], "guider": ["4", 0], "sampler": ["5", 0],
                         "sigmas": ["6", 0], "latent_image": ["8", 0]}},
    }
    wf, report = ci.convert(graph, "image", reg={})
    assert wf["models"]["model"]["file"] == "sd3.gguf"
    assert wf["params"]["cfg"] == 4.5 and wf["params"]["steps"] == 28
    assert wf["params"]["sample_method"] == "dpm++2m"
    assert wf["params"]["scheduler"] == "karras"
    assert wf["params"]["prompt"] == "a lighthouse"
    assert wf["params"]["negative_prompt"] == "fog"
    assert any("denoise 0.6" in n for n in report["notes"])
    assert report["unsupported"] == []


def test_import_reads_prompt_on_second_combine_branch():
    api = _flux_api()
    api["70"] = {"class_type": "CLIPTextEncode", "inputs": {"text": "style", "clip": ["11", 0]}}
    api["71"] = {"class_type": "ConditioningCombine",
                 "inputs": {"conditioning_1": ["70", 0], "conditioning_2": ["26", 0]}}
    api["3"]["inputs"]["positive"] = ["71", 0]
    wf, report = ci.convert(api, "image", reg={})
    notes = " ".join(report["notes"])
    assert wf["params"]["prompt"] == "style"
    assert "a further prompt joined on the positive side" in notes
    assert "not connected" not in notes


_FIXTURES = __import__("pathlib").Path(__file__).parent / "fixtures" / "comfy"
_HIGH = "Wan2.2-I2V-A14B-HighNoise-Q4_K_M.gguf"
_LOW = "Wan2.2-I2V-A14B-LowNoise-Q4_K_M.gguf"


def _flf(name="wan22_flf_api.json"):
    import json
    return json.loads((_FIXTURES / name).read_text(encoding="utf-8"))


@pytest.mark.parametrize("name", ["wan22_flf_api.json", "wan22_flf_ui.json"])
def test_wan22_first_last_frame_imports_as_the_native_pair(name, tmp_path):
    files = {}
    for stem in (_HIGH, _LOW, "umt5-xxl-encoder-Q4_K_M.gguf"):
        files[stem] = tmp_path / stem
        files[stem].write_bytes(b"x")
    reg = {"wan-high": {"path": str(files[_HIGH])}, "wan-low": {"path": str(files[_LOW])},
           "umt5": {"path": str(files["umt5-xxl-encoder-Q4_K_M.gguf"])}}
    wf, report = ci.convert(_flf(name), "video", reg=reg)
    assert wf["models"]["model"]["name"] == "wan-low"
    assert wf["models"]["high_noise_model"]["name"] == "wan-high"
    assert wf["models"]["t5xxl"]["name"] == "umt5"
    assert wf["models"]["vae"]["file"] == "wan_2.1_vae.safetensors"
    assert wf["inputs"] == ["start_image", "end_image"]
    assert wf["params"]["steps"] == 20 and wf["params"]["flow_shift"] == 5.0
    assert wf["params"]["high_noise_steps"] == 10
    assert wf["params"]["seed"] == 301371747828270
    assert (wf["params"]["width"], wf["params"]["height"]) == (832, 480)
    assert report["unsupported"] == []
    to = {m["node"]: m["to"] for m in report["mapped"]}
    assert to["1"].startswith("start image: pick it in the Start image field")
    assert "'example.png', which is not part of the workflow file" in to["1"]
    assert to["17"].startswith("end image: pick it in the End image field")
    assert to["10"].endswith("start image conditioning; end image conditioning")
    assert to["12"] == "low-noise stage, steps 10-20"
    assert to["11"] == ("steps, CFG, sampler, scheduler, seed "
                        "(high-noise stage; high-noise steps: 10 of 20)")
    assert report["notes"] == []
    assert "Nodes without a native equivalent" not in wf["description"]
    res = nw.resolve(wf, "video", reg)
    assert res["native_models"] == {"model": "wan-low", "high_noise_model": "wan-high",
                                    "t5xxl": "umt5"}
    assert res["inputs"] == ["start_image", "end_image"]


def test_wan22_pair_is_read_from_the_graph_not_the_file_names():
    data = _flf()
    data["4"]["inputs"]["unet_name"], data["5"]["inputs"]["unet_name"] = _LOW, _HIGH
    renumbered = copy.deepcopy({{"11": "31", "12": "30"}.get(k, k): v for k, v in data.items()})
    renumbered["30"]["inputs"]["latent_image"] = ["31", 0]
    renumbered["13"]["inputs"]["samples"] = ["30", 0]
    for graph in (data, renumbered):
        wf, report = ci.convert(graph, "video", reg={})
        assert wf["models"]["high_noise_model"]["file"] == _LOW
        assert wf["models"]["model"]["file"] == _HIGH


def test_wan22_lora_on_one_half_keeps_its_stage(tmp_path):
    data = _flf()
    data["20"] = {"class_type": "LoraLoaderModelOnly",
                  "inputs": {"model": ["4", 0], "lora_name": "lightx2v_high.safetensors",
                             "strength_model": 1.0}}
    data["21"] = {"class_type": "LoraLoaderModelOnly",
                  "inputs": {"model": ["5", 0], "lora_name": "lightx2v_low.safetensors",
                             "strength_model": 0.5}}
    data["6"]["inputs"]["model"] = ["20", 0]
    data["7"]["inputs"]["model"] = ["21", 0]
    wf, report = ci.convert(data, "video", reg={})
    stages = {x["file"]: x.get("stage") for x in wf["loras"]}
    assert stages == {"lightx2v_high.safetensors": "high", "lightx2v_low.safetensors": "low"}
    lora = tmp_path / "lightx2v_high.safetensors"
    lora.write_bytes(b"x")
    res = nw.resolve(wf, "video", {"hi": {"path": str(lora), "model_type": "lora"}})
    assert res["loras"] == [{"name": "hi", "strength": 1.0, "stage": "high"}]


def test_wan22_pair_that_does_not_hand_over_at_one_step_says_why():
    data = _flf()
    data["12"]["inputs"]["start_at_step"] = 12
    data["11"]["inputs"]["cfg"] = 3.5
    wf, report = ci.convert(data, "video", reg={})
    assert wf["models"]["high_noise_model"]["file"] == _HIGH
    notes = " ".join(report["notes"])
    assert "runs steps 0-10 and the low-noise one 12-20 of 20" in notes
    assert ("KSamplerAdvanced #12: CFG 1 differs from KSamplerAdvanced #11's 3.5; "
            "stable-diffusion.cpp samples both halves of a two-model job on one schedule with "
            "one CFG, so 3.5 was kept for both.") in notes
    assert "start/end steps 0-10 were not kept" in notes
    assert "high_noise_steps" not in wf["params"]


def test_wan22_pair_with_different_shifts_keeps_the_high_noise_one_and_says_why():
    data = _flf()
    data["7"]["inputs"]["shift"] = 8
    wf, report = ci.convert(data, "video", reg={})
    assert wf["params"]["flow_shift"] == 5.0
    assert report["notes"] == [
        "ModelSamplingSD3 #7: shift 8 differs from ModelSamplingSD3 #6's 5; stable-diffusion.cpp "
        "samples both halves of a two-model job on one schedule with one flow shift, so 5 was "
        "kept for both."]


@pytest.mark.parametrize("media", ["image", "music"])
def test_the_seed_is_kept_for_every_media(media):
    api = _flux_api()
    wf, _report = ci.convert(api, media, reg={})
    assert wf["params"]["seed"] == 42


def test_a_seed_from_random_noise_and_a_seed_out_of_range():
    graph = {
        "1": {"class_type": "UnetLoaderGGUF", "inputs": {"unet_name": "sd3.gguf"}},
        "7": {"class_type": "RandomNoise", "inputs": {"noise_seed": 7}},
        "9": {"class_type": "SamplerCustomAdvanced", "inputs": {"noise": ["7", 0]}},
    }
    wf, report = ci.convert(graph, "image", reg={})
    assert wf["params"]["seed"] == 7
    assert {"node": "7", "class_type": "RandomNoise", "to": "sampling settings"} in report["mapped"]
    graph["7"]["inputs"]["noise_seed"] = 2 ** 64 - 1
    wf, report = ci.convert(graph, "image", reg={})
    assert "seed" not in wf["params"]
    assert any(f"seed {2 ** 64 - 1} is not a whole number from 0 to {nw.MAX_SEED}" in n
               for n in report["notes"])


def test_two_samplers_on_one_loader_stay_a_single_model():
    data = _flf()
    data["7"]["inputs"]["model"] = ["4", 0]
    del data["5"]
    wf, report = ci.convert(data, "video", reg={})
    assert "high_noise_model" not in wf["models"]
    assert wf["models"]["model"]["file"] == _HIGH
    assert any("The workflow has 2 samplers" in n for n in report["notes"])


def test_image_media_keeps_the_first_sampler_and_takes_no_image_inputs():
    wf, report = ci.convert(_flf(), "image", reg={})
    assert set(wf["models"]) == {"model", "t5xxl", "vae"}
    assert "inputs" not in wf
    assert {u["class_type"] for u in report["unsupported"]} == {"LoadImage"}
