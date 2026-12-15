# SPDX-License-Identifier: AGPL-3.0-or-later
"""The ComfyUI image builder on an imported workflow whose node ids differ from
the shipped template: img2img, LoRA, negative prompt and the workflow's own
image loaders are found by role."""

from localm.image_gen import comfy
from localm.media import comfy_inputs as ci

PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 8 + b"\x00\x00\x00\x40\x00\x00\x00\x30" + b"\x00" * 16


def _sd15():
    return {
        "a": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "sd15.safetensors"}},
        "p": {"class_type": "CLIPTextEncode", "inputs": {"text": "", "clip": ["a", 1]}},
        "n": {"class_type": "CLIPTextEncode", "inputs": {"text": "", "clip": ["a", 1]}},
        "e": {"class_type": "EmptyLatentImage", "inputs": {"width": 512, "height": 512, "batch_size": 1}},
        "k": {"class_type": "KSampler",
              "inputs": {"model": ["a", 0], "seed": 1, "steps": 20, "cfg": 7.0, "sampler_name": "euler",
                         "scheduler": "normal", "denoise": 1.0, "positive": ["p", 0],
                         "negative": ["n", 0], "latent_image": ["e", 0]}},
        "d": {"class_type": "VAEDecode", "inputs": {"samples": ["k", 0], "vae": ["a", 2]}},
        "s": {"class_type": "SaveImage", "inputs": {"images": ["d", 0], "filename_prefix": "x"}},
    }


def _build(wf, **kw):
    args = dict(prompt="a cat", guidance=None, negative_prompt=None, cfg=None, seed=1,
                clip_name1=None, clip_name2=None, lora_name=None, lora_strength_model=1.0,
                lora_strength_clip=0.5, input_image=None, denoise=None, fast_dequant=False,
                say=lambda t: None)
    args.update(kw)
    return comfy._build_image_workflow(wf, **args)


def _links_resolve(wf):
    for node in wf.values():
        for v in node["inputs"].values():
            if ci.is_link(v):
                assert str(v[0]) in wf, v


def test_img2img_on_imported_graph_with_other_ids(tmp_path):
    img = tmp_path / "in.png"
    img.write_bytes(PNG)
    wf = _sd15()
    ok, msg, prepared = _build(wf, input_image=img)
    assert ok, msg
    enc_id = wf["k"]["inputs"]["latent_image"][0]
    assert wf[enc_id]["class_type"] == "VAEEncode"
    assert wf[enc_id]["inputs"]["vae"] == ["a", 2]
    assert wf["k"]["inputs"]["denoise"] == 0.75
    (b,) = prepared.bindings
    assert (b["node_id"], b["input_name"], b["new_loader"]) == (enc_id, "pixels", True)
    ci.apply_media_bindings(wf, prepared.bindings, {"input_image": "up.png"})
    loader = wf[enc_id]["inputs"]["pixels"][0]
    assert wf[loader]["inputs"]["image"] == "up.png"
    _links_resolve(wf)


def test_lora_on_imported_graph_has_no_dangling_link():
    wf = _sd15()
    ok, msg, _ = _build(wf, lora_name="style.safetensors")
    assert ok, msg
    (lora_id,) = [nid for nid, n in wf.items() if n["class_type"] == "LoraLoader"]
    assert wf["k"]["inputs"]["model"] == [lora_id, 0]
    assert wf["p"]["inputs"]["clip"] == [lora_id, 1] and wf["n"]["inputs"]["clip"] == [lora_id, 1]
    assert wf[lora_id]["inputs"]["model"] == ["a", 0] and wf[lora_id]["inputs"]["clip"] == ["a", 1]
    _links_resolve(wf)


def test_prompt_and_negative_reach_ksampler_graph():
    wf = _sd15()
    ok, msg, prepared = _build(wf, negative_prompt="blurry", cfg=5.0)
    assert ok, msg
    assert wf["p"]["inputs"]["text"] == "a cat"
    assert wf["n"]["inputs"]["text"] == "blurry"
    assert wf["k"]["inputs"]["cfg"] == 5.0
    assert prepared.warnings == []


def test_workflow_loaders_filled_on_image_page(tmp_path):
    img = tmp_path / "in.png"
    img.write_bytes(PNG)
    wf = _sd15()
    wf["li"] = {"class_type": "LoadImage", "inputs": {"image": "example.png"},
                "_meta": {"title": "Photo"}}
    wf["ve"] = {"class_type": "VAEEncodeForInpaint",
                "inputs": {"pixels": ["li", 0], "vae": ["a", 2], "mask": ["li", 1], "grow_mask_by": 6}}
    wf["k"]["inputs"]["latent_image"] = ["ve", 0]
    ok, msg, prepared = _build(wf, input_image=img)
    assert ok, msg
    assert [b["node_id"] for b in prepared.bindings] == ["li"]
    assert not any(n["class_type"] == "VAEEncode" for n in wf.values())
    ok, msg, _ = _build(_sd15() | {"li": wf["li"], "ve": wf["ve"],
                                   "k": wf["k"]})
    assert not ok and "Photo" in msg
