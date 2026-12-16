# SPDX-License-Identifier: AGPL-3.0-or-later
"""A ComfyUI graph with several loaders or output nodes is handled as a whole."""
from localm.media import comfy_client as cc


def _two_unets(second="UNETLoader"):
    return {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": "high"}},
        "2": {"class_type": second, "inputs": {"unet_name": "low"}},
        "3": {"class_type": "KSamplerAdvanced", "inputs": {"model": ["1", 0]}},
        "4": {"class_type": "KSamplerAdvanced", "inputs": {"model": ["2", 0]}},
    }


def _placed(workflow):
    return {node["inputs"]["model"][0]: nid for nid, node in workflow.items()
            if node["class_type"] == "SelectModelDevice"}


def test_every_model_loader_is_placed():
    workflow = _two_unets()
    notes = cc.inject_device_placement(workflow, {"model": "gpu:1"})
    placed = _placed(workflow)
    assert set(placed) == {"1", "2"}
    assert workflow["3"]["inputs"]["model"] == [placed["1"], 0]
    assert workflow["4"]["inputs"]["model"] == [placed["2"], 0]
    assert notes == ["placing model on gpu:1"]


def test_a_loader_that_cannot_move_is_reported_beside_the_one_that_did():
    workflow = _two_unets("UnetLoaderGGUF")
    notes = cc.inject_device_placement(workflow, {"model": "gpu:1"})
    assert set(_placed(workflow)) == {"1"}
    assert notes[0] == "placing model on gpu:1"
    assert "UnetLoaderGGUF" in notes[1] and len(notes) == 2


def test_an_unwired_loader_output_is_not_placed_while_another_is_wired():
    workflow = {
        "1": {"class_type": "CheckpointLoaderSimple", "inputs": {}},
        "2": {"class_type": "VAELoader", "inputs": {}},
        "3": {"class_type": "VAEDecode", "inputs": {"vae": ["2", 0]}},
    }
    cc.inject_device_placement(workflow, {"vae": "gpu:1"})
    assert [node["inputs"]["vae"] for node in workflow.values()
            if node["class_type"] == "SelectVAEDevice"] == [["2", 0]]


def test_every_video_save_node_takes_the_frame_rate():
    workflow = {
        "1": {"class_type": "CreateVideo", "inputs": {"fps": 16}},
        "2": {"class_type": "CreateVideo", "inputs": {"fps": 16}},
        "3": {"class_type": "SaveWEBM", "inputs": {"fps": 16}},
        "4": {"class_type": "SaveAnimatedWEBP", "inputs": {"fps": 16}},
        "5": {"class_type": "SaveAnimatedPNG", "inputs": {"fps": 16}},
        "6": {"class_type": "VHS_VideoCombine", "inputs": {"frame_rate": 16}},
    }
    cc.set_video_fps(workflow, 24)
    assert [list(node["inputs"].values()) for node in workflow.values()] == [[24]] * 6


def test_the_video_workflow_builder_uses_the_frame_rate_on_a_webm_save():
    from localm.video_gen.comfy import _build_video_workflow
    workflow = {
        "1": {"class_type": "KSampler", "inputs": {"latent_image": ["2", 0], "seed": 1}},
        "2": {"class_type": "EmptyHunyuanLatentVideo", "inputs": {"length": 8}},
        "3": {"class_type": "SaveWEBM", "inputs": {"fps": 16}},
    }
    ok, message, _ = _build_video_workflow(
        workflow, prompt="x", negative_prompt=None, frames=9, fps=24, width=None,
        height=None, steps=None, cfg=None, seed=1, float_type=None)
    assert ok, message
    assert workflow["3"]["inputs"]["fps"] == 24


def _entry(*nodes):
    return {"outputs": {str(i): {"images": [{"filename": name, "type": kind}
                                             for name, kind in files]}
                        for i, files in enumerate(nodes)}}


def test_the_saved_file_wins_over_an_earlier_preview():
    entry = _entry([("preview.png", "temp")], [("saved.png", "output")])
    chosen = cc.select_output_info(entry, ("images",))
    assert chosen["filename"] == "saved.png"
    assert cc.unfetched_outputs_note(entry, ("images",), chosen) == ""


def test_the_files_left_behind_are_reported():
    entry = _entry([("a.png", "output"), ("b.png", "output")], [("c.png", "output")])
    chosen = cc.select_output_info(entry, ("images",))
    note = cc.unfetched_outputs_note(entry, ("images",), chosen)
    assert "3 files" in note and "a.png" in note
