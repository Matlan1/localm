# SPDX-License-Identifier: AGPL-3.0-or-later
"""Graph walks over ComfyUI API workflows: sampler chain, prompt trace,
reachability, media loaders and widget inputs."""

import copy
import json
from pathlib import Path


from localm.media import comfy_client
from localm.media import comfy_inputs as ci

FIXTURES = Path(__file__).parent / "fixtures" / "comfy"


def _flf() -> dict:
    return json.loads((FIXTURES / "wan22_flf_api.json").read_text(encoding="utf-8"))


def _enc(text, clip="clip"):
    return {"class_type": "CLIPTextEncode", "inputs": {"text": text, "clip": [clip, 0]}}


def _save(src):
    return {"class_type": "SaveImage", "inputs": {"images": [src, 0], "filename_prefix": "x"}}


# --- prompt trace ------------------------------------------------------------

def test_trace_reaches_text_through_flf_node():
    wf = _flf()
    assert ci.trace_text_nodes(wf, wf["11"]["inputs"]["positive"], "positive", None) == ["8"]
    assert ci.trace_text_nodes(wf, wf["11"]["inputs"]["negative"], "negative", None) == ["9"]


def test_trace_through_guider_and_flux_guidance():
    wf = {
        "p": _enc("p"), "n": _enc("n"),
        "fg": {"class_type": "FluxGuidance", "inputs": {"conditioning": ["p", 0], "guidance": 3.5}},
        "g": {"class_type": "CFGGuider", "inputs": {"model": ["m", 0], "positive": ["fg", 0],
                                                   "negative": ["n", 0], "cfg": 1.0}},
        "s": {"class_type": "SamplerCustomAdvanced",
              "inputs": {"noise": ["rn", 0], "guider": ["g", 0], "sampler": ["ks", 0],
                         "sigmas": ["sg", 0], "latent_image": ["lat", 0]}},
    }
    pos, neg = ci.sampler_text_nodes(wf, "s", None)
    assert pos == ["p"] and neg == ["n"]


def test_trace_controlnet_apply_advanced():
    wf = {"p": _enc("p"), "n": _enc("n"),
          "cn": {"class_type": "ControlNetApplyAdvanced",
                 "inputs": {"positive": ["p", 0], "negative": ["n", 0], "control_net": ["c", 0],
                            "image": ["img", 0], "strength": 1.0}}}
    assert ci.trace_text_nodes(wf, ["cn", 0], "positive", None) == ["p"]
    assert ci.trace_text_nodes(wf, ["cn", 1], "negative", None) == ["n"]


def test_trace_combine_returns_both_primary_first():
    wf = {"a": _enc("a"), "b": _enc("b"),
          "c": {"class_type": "ConditioningCombine",
                "inputs": {"conditioning_1": ["a", 0], "conditioning_2": ["b", 0]}}}
    assert ci.trace_text_nodes(wf, ["c", 0], "positive", None) == ["a", "b"]


def test_zero_out_ends_the_negative_trace():
    wf = {"p": _enc("p"),
          "z": {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": ["p", 0]}},
          "s": {"class_type": "KSampler", "inputs": {"positive": ["p", 0], "negative": ["z", 0],
                                                     "latent_image": ["l", 0]}}}
    pos, neg = ci.sampler_text_nodes(wf, "s", None)
    assert pos == ["p"] and neg == []


def test_negative_never_writes_a_node_on_the_positive_trace():
    wf = {"p": _enc("p"),
          "s": {"class_type": "KSampler", "inputs": {"positive": ["p", 0], "negative": ["p", 0],
                                                     "latent_image": ["l", 0]}}}
    pos, neg = ci.sampler_text_nodes(wf, "s", None)
    assert pos == ["p"] and neg == []


def test_dual_cfg_guider_maps_roles():
    wf = {"a": _enc("a"), "b": _enc("b"), "n": _enc("n"),
          "g": {"class_type": "DualCFGGuider",
                "inputs": {"model": ["m", 0], "cond1": ["a", 0], "cond2": ["b", 0],
                           "negative": ["n", 0]}},
          "s": {"class_type": "SamplerCustomAdvanced",
                "inputs": {"guider": ["g", 0], "latent_image": ["l", 0]}}}
    pos, neg = ci.sampler_text_nodes(wf, "s", None)
    assert pos == ["a", "b"] and neg == ["n"]


def test_trace_uses_object_info_output_name():
    wf = {"p": _enc("p"), "n": _enc("n"),
          "x": {"class_type": "CustomCond", "inputs": {"cond_a": ["n", 0], "cond_b": ["p", 0]}}}
    info = {"CustomCond": {"input": {"required": {"cond_a": ["CONDITIONING"],
                                                  "cond_b": ["CONDITIONING"]}},
                           "output": ["CONDITIONING", "CONDITIONING"],
                           "output_name": ["cond_b", "cond_a"]}}
    assert ci.trace_text_nodes(wf, ["x", 0], "positive", info) == ["p"]
    assert ci.trace_text_nodes(wf, ["x", 1], "negative", info) == ["n"]


def test_text_input_linked_to_a_string_node():
    wf = {"str": {"class_type": "PrimitiveStringMultiline", "inputs": {"value": "hi"}},
          "p": {"class_type": "CLIPTextEncode", "inputs": {"text": ["str", 0], "clip": ["c", 0]}}}
    assert ci.prompt_targets(wf, ["p"], None) == [("str", "value")]


# --- sampler chain -----------------------------------------------------------

def test_sampler_chain_ignores_dict_order():
    wf = _flf()
    reordered = {"12": wf.pop("12")}
    reordered.update(wf)
    assert ci.sampler_chain(reordered) == ["11", "12"]


def test_sampler_chain_through_latent_upscale():
    wf = _flf()
    wf["up"] = {"class_type": "LatentUpscaleBy",
                "inputs": {"samples": ["11", 0], "upscale_method": "nearest-exact", "scale_by": 1.5}}
    wf["12"]["inputs"]["latent_image"] = ["up", 0]
    reordered = {"12": wf.pop("12")}
    reordered.update(wf)
    assert ci.sampler_chain(reordered) == ["11", "12"]


def test_resolve_sampler_roles_on_reporter_workflow():
    wf = _flf()
    reordered = {"12": wf.pop("12")}
    reordered.update(wf)
    roles = comfy_client.resolve_sampler_roles(reordered)
    assert roles["sampler"][0] == "11"
    assert roles["positive"][0] == "8"
    assert roles["negative"][0] == "9"
    assert roles["latent"][0] == "10"


def test_walks_survive_cycle_and_dangling_link():
    wf = {"a": {"class_type": "ConditioningCombine",
                "inputs": {"conditioning_1": ["b", 0], "conditioning_2": ["99", 0]}},
          "b": {"class_type": "ConditioningCombine",
                "inputs": {"conditioning_1": ["a", 0], "conditioning_2": ["a", 0]}},
          "s": {"class_type": "KSampler", "inputs": {"positive": ["a", 0], "negative": ["99", 0],
                                                     "latent_image": ["s", 0]}}}
    before = copy.deepcopy(wf)
    assert ci.trace_text_nodes(wf, ["a", 0], "positive", None) == []
    assert ci.sampler_chain(wf) == ["s"]
    assert ci.reachable(wf, None) == set(wf)
    assert wf == before


def test_reachable_skips_leftover_loader():
    wf = {"img": {"class_type": "LoadImage", "inputs": {"image": "example.png"}},
          "p": _enc("p"), "e": {"class_type": "EmptyLatentImage", "inputs": {}},
          "s": {"class_type": "KSampler", "inputs": {"positive": ["p", 0], "negative": ["p", 0],
                                                     "latent_image": ["e", 0]}},
          "d": {"class_type": "VAEDecode", "inputs": {"samples": ["s", 0]}},
          "out": _save("d")}
    assert "img" not in ci.reachable(wf, None)
    assert {"out", "d", "s", "p", "e"} <= ci.reachable(wf, None)


# --- media loaders, binding, widget inputs ------------------------------------

import pytest  # noqa: E402

INFO = {
    "LoadImage": {"input": {"required": {"image": [["example.png", "myref.png"], {"image_upload": True}]}},
                  "output": ["IMAGE", "MASK"], "output_name": ["IMAGE", "MASK"], "output_node": False},
    "WanFirstLastFrameToVideo": {
        "input": {"required": {"positive": ["CONDITIONING", {}], "negative": ["CONDITIONING", {}],
                               "vae": ["VAE", {}],
                               "width": ["INT", {"default": 832, "min": 16, "max": 16384, "step": 16}],
                               "height": ["INT", {"default": 480, "min": 16, "max": 16384, "step": 16}],
                               "length": ["INT", {"default": 81, "min": 1, "max": 16384, "step": 4}],
                               "batch_size": ["INT", {"default": 1, "min": 1, "max": 4096}]},
                  "optional": {"clip_vision_start_image": ["CLIP_VISION_OUTPUT", {}],
                               "clip_vision_end_image": ["CLIP_VISION_OUTPUT", {}],
                               "start_image": ["IMAGE", {}], "end_image": ["IMAGE", {}]}},
        "output": ["CONDITIONING", "CONDITIONING", "LATENT"],
        "output_name": ["positive", "negative", "latent"], "output_node": False},
    "ModelSamplingSD3": {"input": {"required": {"model": ["MODEL"],
                                                "shift": ["FLOAT", {"default": 3.0, "min": 0.0, "max": 100.0, "step": 0.01}]}},
                         "output": ["MODEL"], "output_name": ["MODEL"], "output_node": False},
    "CLIPTextEncode": {"input": {"required": {"text": ["STRING", {"multiline": True}], "clip": ["CLIP"]}},
                       "output": ["CONDITIONING"], "output_name": ["CONDITIONING"], "output_node": False},
    "KSamplerAdvanced": {"input": {"required": {
        "add_noise": [["enable", "disable"]], "noise_seed": ["INT", {"min": 0, "max": 2**64 - 1}],
        "steps": ["INT", {"min": 1, "max": 10000}], "cfg": ["FLOAT", {"min": 0.0, "max": 100.0}],
        "sampler_name": [["euler", "uni_pc"]], "scheduler": [["simple", "normal"]],
        "start_at_step": ["INT", {"min": 0, "max": 10000}], "end_at_step": ["INT", {"min": 0, "max": 10000}],
        "return_with_leftover_noise": [["disable", "enable"]], "model": ["MODEL"], "positive": ["CONDITIONING"],
        "negative": ["CONDITIONING"], "latent_image": ["LATENT"]}},
        "output": ["LATENT"], "output_name": ["LATENT"], "output_node": False},
    "UnetLoaderGGUF": {"input": {"required": {"unet_name": [["a.gguf", "b.gguf"]]}},
                       "output": ["MODEL"], "output_name": ["MODEL"], "output_node": False},
    "SaveVideo": {"input": {"required": {"video": ["VIDEO"], "filename_prefix": ["STRING", {"default": "video/ComfyUI"}],
                                         "format": [["auto", "mp4"]], "codec": [["auto", "h264"]]}},
                  "output": [], "output_name": [], "output_node": True},
}


def test_reporter_loaders_found_with_roles():
    wf = _flf()
    found = {m["node_id"]: m for m in ci.media_inputs(wf, INFO)}
    assert set(found) == {"1", "17"}
    assert (found["1"]["title"], found["1"]["role"]) == ("Start image", "start_image")
    assert (found["17"]["title"], found["17"]["role"]) == ("End image", "end_image")
    assert not found["1"]["filled"] and not found["17"]["filled"]
    assert found["1"]["required"] and found["17"]["required"]


def test_fill_writes_each_loader_its_own_upload():
    wf = _flf()
    b = ci.bind_media_inputs(wf, {"start_image": "s.png", "End image": "e.png"}, INFO)
    ci.apply_media_bindings(wf, b, {"start_image": "up_s.png", "End image": "up_e.png"})
    assert wf["1"]["inputs"]["image"] == "up_s.png"
    assert wf["17"]["inputs"]["image"] == "up_e.png"
    assert sum(1 for n in wf.values() if n["class_type"] == "LoadImage") == 2


def test_unfilled_required_loader_refused_by_title():
    wf = _flf()
    before = copy.deepcopy(wf)
    with pytest.raises(ci.MissingMediaInputs) as exc:
        ci.bind_media_inputs(wf, {"start_image": "s.png"}, INFO)
    assert exc.value.titles == ["End image"]
    assert "End image" in str(exc.value)
    assert wf == before


def test_loader_with_existing_input_file_is_filled():
    wf = _flf()
    wf["17"]["inputs"]["image"] = "myref.png"
    assert ci.bind_media_inputs(wf, {"1": "s.png"}, INFO)[0]["node_id"] == "1"
    wf["17"]["inputs"]["image"] = "gone.png"
    with pytest.raises(ci.MissingMediaInputs):
        ci.bind_media_inputs(wf, {"1": "s.png"}, INFO)
    assert ci.bind_media_inputs(wf, {"1": "s.png"}, None)


def test_leftover_loader_not_required():
    wf = _flf()
    wf["50"] = {"class_type": "LoadImage", "inputs": {"image": "example.png"}}
    assert ci.bind_media_inputs(wf, {"start_image": "s", "end_image": "e"}, INFO)


def test_keys_by_title_role_and_id_and_bad_keys():
    wf = _flf()
    for files in ({"1": "s", "17": "e"}, {"START IMAGE": "s", "end_image": "e"}):
        assert {b["node_id"] for b in ci.bind_media_inputs(wf, files, INFO)} == {"1", "17"}
    for files, word in (({"nope": "x", "17": "e", "1": "s"}, "nope"),
                        ({"1": "s", "Start image": "s2", "17": "e"}, "Two files")):
        with pytest.raises(ci.MediaInputError) as exc:
            ci.bind_media_inputs(wf, files, INFO)
        assert word in str(exc.value)


def test_role_links_a_new_loader_on_an_unlinked_input():
    wf = _flf()
    for nid in ("1", "17"):
        del wf[nid]
    del wf["10"]["inputs"]["start_image"], wf["10"]["inputs"]["end_image"]
    for info in (INFO, None):
        w = copy.deepcopy(wf)
        b = ci.bind_media_inputs(w, {"start_image": "s.png", "end_image": "e.png"}, info)
        ci.apply_media_bindings(w, b, {"start_image": "up_s", "end_image": "up_e"})
        s_id = w["10"]["inputs"]["start_image"][0]
        e_id = w["10"]["inputs"]["end_image"][0]
        assert w[s_id]["inputs"]["image"] == "up_s" and w[e_id]["inputs"]["image"] == "up_e"
    with pytest.raises(ci.MediaInputError) as exc:
        no_end = copy.deepcopy(wf)
        no_end["10"]["class_type"] = "WanImageToVideo"
        ci.bind_media_inputs(no_end, {"end_image": "e.png"}, None)
    assert "no end image input" in str(exc.value)


def test_widget_inputs_typed_from_object_info():
    wf = _flf()
    fields = {f["key"]: f for f in ci.widget_inputs(wf, INFO)}
    assert fields["6.shift"]["type"] == "FLOAT" and fields["6.shift"]["max"] == 100.0
    assert fields["10.length"]["step"] == 4
    assert fields["11.sampler_name"]["options"] == ["euler", "uni_pc"]
    assert "8.text" not in fields and "9.text" not in fields
    assert "4.unet_name" not in fields
    assert "1.image" not in fields
    assert "15.filename_prefix" not in fields
    assert ci.widget_inputs(wf, None) == []


@pytest.mark.parametrize("values, word", [
    ({"10": {"length": 0}}, "at least"),
    ({"6": {"shift": "x"}}, "number"),
    ({"11": {"sampler_name": "nope"}}, "choices"),
    ({"10": {"positive": ["8", 0]}}, "cannot be set"),
    ({"99": {"x": 1}}, "cannot be set"),
    ({"15": {"filename_prefix": "../x"}}, "cannot be set"),
    ({"4": {"unet_name": "b.gguf"}}, "cannot be set"),
    ({"1": {"image": "myref.png"}}, "cannot be set"),
    ({"10": {"length": 2.5}}, "whole number"),
])
def test_apply_workflow_inputs_refuses(values, word):
    wf = _flf()
    before = copy.deepcopy(wf)
    with pytest.raises(ci.WorkflowInputError) as exc:
        with_valid = values if "6" in values else {"6": {"shift": 7.0}, **values}
        ci.apply_workflow_inputs(wf, with_valid, INFO, owner=True)
    assert word in str(exc.value)
    assert wf == before


def _extra_text_graph():
    """The FLF graph plus a single-line ``label`` text on node 6 (not a prompt) and a
    second text encoder (node 60) that feeds the start-frame vision input, off the
    sampler's prompt branches."""
    wf, info = _flf(), copy.deepcopy(INFO)
    wf["6"]["inputs"]["label"] = ""
    info["ModelSamplingSD3"]["input"]["required"]["label"] = ["STRING", {}]
    wf["60"] = {"class_type": "CLIPTextEncode", "inputs": {"text": "", "clip": ["16", 0]}}
    wf["61"] = {"class_type": "CondNote", "inputs": {"cond": ["60", 0]}}
    wf["10"]["inputs"]["clip_vision_start_image"] = ["61", 0]
    info["CondNote"] = {"input": {"required": {"cond": ["CONDITIONING"]}},
                        "output": ["CLIP_VISION_OUTPUT"], "output_name": ["CLIP_VISION_OUTPUT"],
                        "output_node": False}
    return wf, info


def test_apply_workflow_inputs_writes_and_gates_single_line_text():
    wf = _flf()
    assert ci.apply_workflow_inputs(wf, {"6": {"shift": 7.5}, "10": {"length": 33}}, INFO,
                                    owner=False, media="video") == 2
    assert wf["6"]["inputs"]["shift"] == 7.5 and wf["10"]["inputs"]["length"] == 33
    with pytest.raises(ci.WorkflowInputError) as exc:
        ci.apply_workflow_inputs(wf, {"8": {"text": "x"}}, INFO, owner=True)
    assert "prompt" in str(exc.value)
    assert wf["8"]["inputs"]["text"] != "x"
    wf2, info2 = _extra_text_graph()
    assert ci.apply_workflow_inputs(wf2, {"60": {"text": "a style"}}, info2, owner=False) == 1
    with pytest.raises(ci.WorkflowInputError) as exc:
        ci.apply_workflow_inputs(wf2, {"6": {"label": "x"}}, info2, owner=False)
    assert "owner" in str(exc.value)
    assert ci.apply_workflow_inputs(wf2, {"6": {"label": "x"}}, info2, owner=True) == 1
    too_many = {str(i): {"x": 1} for i in range(ci.MAX_WORKFLOW_FIELDS + 1)}
    with pytest.raises(ci.WorkflowInputError):
        ci.apply_workflow_inputs(wf, too_many, INFO, owner=True)
    with pytest.raises(ci.WorkflowInputError):
        ci.apply_workflow_inputs(wf, {"6": {"shift": 1.0}}, None, owner=True)


def test_describe_inputs_for_the_page():
    from localm.media.comfy_inputs import describe_inputs
    wf = _flf()
    view = describe_inputs(wf, INFO, ["6.shift", "gone.x"], owner=False, media="video")
    assert [m["title"] for m in view["media_inputs"]] == ["Start image", "End image"]
    assert all("current" not in m and "options" not in m for m in view["media_inputs"])
    assert view["roles"] == {"start_image": True, "end_image": True}
    assert view["shown"] == ["6.shift"]
    assert {f["key"] for f in view["fields"]} >= {"6.shift", "10.length"}
    assert not {"8.text", "9.text"} & {f["key"] for f in view["fields"]}
    info = copy.deepcopy(INFO)
    info["CLIPTextEncode"]["input"]["required"]["text"] = ["STRING", {}]
    wf2, info2 = _extra_text_graph()
    guest = {f["key"]: f for f in describe_inputs(wf2, info2, [], owner=False)["fields"]}
    assert guest["60.text"]["owner_only"] is False and "6.label" not in guest
    owner_view = {f["key"]: f for f in describe_inputs(wf2, info2, [], owner=True)["fields"]}
    assert owner_view["6.label"]["owner_only"] is True
    offline = describe_inputs(wf, None, ["6.shift"], owner=True)
    assert offline["fields"] is None and offline["shown"] == ["6.shift"]
    assert len(offline["media_inputs"]) == 2


# --- review follow-ups -----------------------------------------------------------

def test_role_reached_through_a_resize_node():
    wf = {"li": {"class_type": "LoadImage", "inputs": {"image": "example.png"}, "_meta": {"title": "Photo"}},
          "sc": {"class_type": "ImageScale", "inputs": {"image": ["li", 0], "width": 832, "height": 480}},
          "p": _enc("p"),
          "i2v": {"class_type": "WanImageToVideo",
                  "inputs": {"positive": ["p", 0], "negative": ["p", 0], "start_image": ["sc", 0]}},
          "k": {"class_type": "KSampler", "inputs": {"positive": ["i2v", 0], "negative": ["i2v", 1],
                                                     "latent_image": ["i2v", 2]}},
          "d": {"class_type": "VAEDecode", "inputs": {"samples": ["k", 0]}},
          "out": {"class_type": "SaveAnimatedWEBP", "inputs": {"images": ["d", 0]}}}
    (m,) = ci.media_inputs(wf, None)
    assert m["role"] == "start_image"
    (b,) = ci.bind_media_inputs(wf, {"start_image": "s.png"}, None)
    assert (b["node_id"], b["new_loader"]) == ("li", False)


def test_upload_combos_are_not_fields():
    info = copy.deepcopy(INFO)
    info["VHS_LoadVideo"] = {"input": {"required": {"video": [["a.mp4", "secret_b.mp4"], {"video_upload": True}],
                                                    "frame_load_cap": ["INT", {"min": 0}]}},
                             "output": ["IMAGE"], "output_name": ["IMAGE"], "output_node": False}
    wf = _flf()
    wf["40"] = {"class_type": "VHS_LoadVideo", "inputs": {"video": "a.mp4", "frame_load_cap": 0}}
    wf["10"]["inputs"]["end_image"] = ["40", 0]
    keys = {f["key"] for f in ci.widget_inputs(wf, info)}
    assert "40.video" not in keys and "40.frame_load_cap" in keys
    with pytest.raises(ci.WorkflowInputError):
        ci.apply_workflow_inputs(wf, {"40": {"video": "secret_b.mp4"}}, info, owner=False)


def test_non_owner_sets_prompt_text_only():
    info = copy.deepcopy(INFO)
    info["RunCode"] = {"input": {"required": {"code": ["STRING", {"multiline": True}], "x": ["IMAGE"]}},
                       "output": ["IMAGE"], "output_name": ["IMAGE"], "output_node": False}
    wf = _flf()
    wf["50"] = {"class_type": "RunCode", "inputs": {"code": "", "x": ["1", 0]}}
    wf["10"]["inputs"]["start_image"] = ["50", 0]
    with pytest.raises(ci.WorkflowInputError) as exc:
        ci.apply_workflow_inputs(wf, {"50": {"code": "import os"}}, info, owner=False)
    assert "owner" in str(exc.value)
    assert ci.apply_workflow_inputs(wf, {"50": {"code": "pass"}}, info, owner=True) == 1
    view = ci.describe_inputs(wf, info, [], owner=False)
    assert "50.code" not in {f["key"] for f in view["fields"]}


def test_upload_bindings_records_each_upload_and_stops_on_a_failure():
    wf = _flf()
    b = ci.bind_media_inputs(wf, {"start_image": "s.png", "end_image": "e.png"}, INFO)
    recorded, calls = [], []

    def upload(path, kind):
        calls.append(path)
        if path == "e.png":
            raise OSError("disk full")
        return "up_" + path

    ok, msg = ci.upload_bindings(wf, ci.PreparedInputs(b), upload, recorded.append)
    assert not ok and "End image" in msg and "disk full" in msg
    assert recorded == ["up_s.png"]
    assert wf["1"]["inputs"]["image"] == "example.png"


def test_uploaded_copy_removes_every_name(monkeypatch):
    removed = []
    monkeypatch.setattr(comfy_client, "remove_uploaded_input",
                        lambda api_url, name, **kw: removed.append(name) or "")
    monkeypatch.setattr(comfy_client, "_input_in_use", lambda name, jobs: False)
    copy_ = comfy_client.UploadedInputCopy(None, "http://127.0.0.1:1", delete_outputs=True)
    copy_.add("a.png")
    copy_.add("b.png")
    ok, msg = copy_.run(lambda: (True, "done"))
    assert ok and msg == "done"
    assert removed == ["a.png", "b.png"]


@pytest.mark.parametrize("head, kind, expected", [
    (b"RIFF\x00\x00\x00\x00WAVEfmt ", "audio", True),
    (b"ID3\x04\x00\x00\x00\x00\x00\x00", "audio", True),
    (b"\xff\xfa\x90\x00", "audio", True),
    (b"\xff\xf1\x50\x80", "audio", True),
    (b"fLaC\x00\x00\x00\x22", "audio", True),
    (b"\x00\x00\x00\x18ftypmp42", "video", True),
    (b"\x1a\x45\xdf\xa3\x01\x00", "video", True),
    (b"token = plain text", "audio", False),
    (b"token = plain text", "video", False),
    (b"\x89PNG\r\n\x1a\n", "audio", False),
])
def test_looks_like_media(head, kind, expected):
    assert comfy_client.looks_like_media(head, kind) is expected


def test_upload_input_refuses_a_non_media_file_before_sending(tmp_path, monkeypatch):
    secret = tmp_path / "auth.key"
    secret.write_bytes(b"token = not-a-media-file\n")
    sent = []
    monkeypatch.setattr(comfy_client, "_comfy_urlopen", lambda *a, **k: sent.append(a))
    with pytest.raises(ValueError):
        comfy_client.upload_input(secret, "http://127.0.0.1:1", "audio")
    assert sent == []


# --- the reporter's workflow against ComfyUI's own /object_info (v0.47.0, ComfyUI-GGUF) ---

def _real_info() -> dict:
    return json.loads((FIXTURES / "wan22_flf_object_info.json").read_text(encoding="utf-8"))


def test_real_object_info_names_wan_flf_outputs():
    info = _real_info()
    assert info["WanFirstLastFrameToVideo"]["output_name"] == ["positive", "negative", "latent"]
    wf = _flf()
    chain = ci.sampler_chain(wf, info)
    assert chain == ["11", "12"]
    pos, neg = ci.sampler_text_nodes(wf, "11", info)
    assert (pos, neg) == (["8"], ["9"])


def test_real_object_info_inputs_and_fields():
    info, wf = _real_info(), _flf()
    loaders = ci.media_inputs(wf, info)
    assert [(m["node_id"], m["role"], m["filled"], m["required"]) for m in loaders] == [
        ("1", "start_image", False, True), ("17", "end_image", False, True)]
    keys = {f["key"] for f in ci.widget_inputs(wf, info)}
    assert {"6.shift", "7.shift", "11.sampler_name", "14.fps"} <= keys
    assert not {"8.text", "9.text"} & keys
    assert not keys & {"1.image", "17.image", "4.unet_name", "16.clip_name", "15.filename_prefix"}
    with pytest.raises(ci.MissingMediaInputs) as exc:
        ci.bind_media_inputs(wf, {"start_image": "s.png"}, info)
    assert "End image" in str(exc.value)


def test_non_owner_cannot_raise_job_size_past_the_request_bounds():
    info, wf = _real_info(), _flf()
    huge = {"10": {"length": 16384, "batch_size": 4096, "width": 16384}, "11": {"steps": 10000}}
    for nid, inputs in huge.items():
        for name, value in inputs.items():
            with pytest.raises(ci.WorkflowInputError) as exc:
                ci.apply_workflow_inputs(_flf(), {nid: {name: value}}, info, owner=False,
                                         media="video")
            assert "at most" in str(exc.value), (nid, name)
    assert wf["10"]["inputs"]["length"] != 16384
    assert ci.apply_workflow_inputs(wf, {"10": {"length": 81}, "11": {"steps": 30}}, info,
                                    owner=False, media="video") == 2
    owner_wf = _flf()
    assert ci.apply_workflow_inputs(owner_wf, huge, info, owner=True, media="video") == 4
    assert owner_wf["10"]["inputs"]["batch_size"] == 4096
    guest = {f["key"]: f for f in ci.describe_inputs(_flf(), info, [], owner=False,
                                                     media="video")["fields"]}
    assert guest["10.width"]["max"] == ci.NON_OWNER_CAPS["video"]["size"]
    assert guest["10.batch_size"]["max"] == 1


def test_non_owner_caps_keep_the_workflows_own_larger_value():
    field = {"input_name": "length", "type": "INT", "current": 2000, "max": 16384}
    assert ci.non_owner_field(field, "video")["max"] == 2000
    assert ci.non_owner_field({**field, "input_name": "shift"}, "video")["max"] == 16384


def test_non_owner_caps_match_the_request_bounds():
    from localm.media.native_models import MAX_BATCH
    from localm.plugins.builtin.image.plug import MAX_IMAGE_SIDE
    from localm.plugins.media_config import REQUEST_RANGES
    from localm.settings_schema import NATIVE_STEPS_MAX
    caps = ci.NON_OWNER_CAPS
    assert caps["image"]["size"] == MAX_IMAGE_SIDE and caps["image"]["batch"] == MAX_BATCH
    assert {c["steps"] for c in caps.values()} == {NATIVE_STEPS_MAX}
    assert caps["video"]["duration"] == REQUEST_RANGES["seconds"][1]
    assert caps["music"]["duration"] == REQUEST_RANGES["duration_seconds"][1]
    assert caps["video"]["frames"] == int(REQUEST_RANGES["seconds"][1] * caps["video"]["fps"]) + 1


def test_overridden_fields_name_each_field_the_request_replaced():
    wf = _flf()
    ci.apply_workflow_inputs(wf, {"10": {"length": 33}, "6": {"shift": 7.5}}, INFO, owner=True)
    written = ci.workflow_field_values(wf, {"10": {"length": 33}, "6": {"shift": 7.5}})
    wf["10"]["inputs"]["length"] = 17
    notes = ci.overridden_fields(wf, written)
    assert len(notes) == 1 and ".length" in notes[0] and "17" in notes[0]


def test_prompt_spread_note_names_the_extra_text_nodes():
    wf = _flf()
    wf["60"] = {"class_type": "CLIPTextEncode", "inputs": {"text": "style", "clip": ["16", 0]},
                "_meta": {"title": "Style text"}}
    assert ci.prompt_spread_note(wf, ["8"], INFO, "prompt") is None
    note = ci.prompt_spread_note(wf, ["8", "60"], INFO, "prompt")
    assert note and '"Style text"' in note and "prompt" in note


def test_a_non_owner_sets_only_fields_of_known_kinds():
    def field(name, t, **k):
        return {"input_name": name, "type": t, "current": k.pop("current", 1), **k}
    assert ci.non_owner_field(field("scale_by", "FLOAT", max=8.0), "video") is None
    assert ci.non_owner_field(field("megapixels", "FLOAT", max=16.0), "image") is None
    assert ci.non_owner_field(field("tile_width", "INT", max=16384), "image") is None
    assert ci.non_owner_field(field("tiled", "BOOLEAN"), "image") is None
    assert ci.non_owner_field(field("upscale_method", "COMBO", options=["a"]), "image") is None
    assert ci.non_owner_field(field("label", "STRING"), "image") is None
    assert ci.non_owner_field(field("text", "STRING", prompt_text=True), "image") is not None
    assert ci.non_owner_field(field("sampler_name", "COMBO", options=["a"]), "image") is not None
    assert ci.non_owner_field(field("seed", "INT", max=2 ** 64), "image")["max"] == 2 ** 64
    assert ci.non_owner_field(field("denoise", "FLOAT", max=5.0), "image")["max"] == 1.0
    assert ci.non_owner_field(field("width", "INT", max=16384), "") is None
    assert ci.non_owner_field(field("width", "INT", max=16384), "image")["max"] == 2048


def test_a_role_not_found_without_the_node_list_is_unknown_not_absent():
    from localm.media.comfy_inputs import describe_inputs
    wf = {
        "p": _enc("p"), "n": _enc("n"),
        "i": {"class_type": "SomeImageToVideo", "inputs": {"positive": ["p", 0]}},
        "s": {"class_type": "KSampler", "inputs": {"positive": ["p", 0], "negative": ["n", 0],
                                                   "latent_image": ["i", 0]}},
        "o": _save("s"),
    }
    unread = describe_inputs(wf, None, [], owner=True, media="video")
    assert unread["roles"] == {"start_image": None, "end_image": None}
    info = {"SomeImageToVideo": {"input": {"optional": {"end_image": ["IMAGE"]}}}}
    read = describe_inputs(wf, info, [], owner=True, media="video")
    assert read["roles"] == {"start_image": False, "end_image": True}
