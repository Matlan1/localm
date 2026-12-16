# SPDX-License-Identifier: AGPL-3.0-or-later
"""The media worker reads stable-diffusion.cpp's opaque generation results:
``sd_generate_image``, ``sd_upscale`` and ``sd_generate_video`` each hand back
one library-owned result through ``result_out``, the worker copies the pixels
(and the audio and frame rate of a video) out of its tensors and frees it exactly
once with ``sd_result_free``. A failed call (a non-OK status, or no result) is an
error unless the request was cancelled, and frees nothing it did not get. Every
tensor the worker creates for an input is freed after the call."""

from __future__ import annotations

import threading

import pytest


from localm.media.sdcpp import _binding as b
from localm.media.sdcpp import _child
from tests._sdcpp_fake import FakeSdLib


@pytest.fixture
def worker(monkeypatch):
    def use(lib):
        monkeypatch.setattr(_child._State, "lib", lib)
        monkeypatch.setattr(_child._State, "ctx", 1234)
        monkeypatch.setattr(_child._State, "redact", ())
        monkeypatch.setattr(_child._State, "paths", ())
        monkeypatch.setattr(_child._State, "last_errors", [])
        monkeypatch.setattr(_child._State, "budgeted", False)
        monkeypatch.setattr(_child._State, "progress_cb", None)
        monkeypatch.setattr(_child._State, "header_facts", {})
        return lib
    return use


IMAGE_REQUEST = {"prompt": "a fox", "negative_prompt": "", "width": 64, "height": 32,
                 "seed": 5, "steps": 2}
VIDEO_REQUEST = {"prompt": "a fox", "negative_prompt": "", "width": 64, "height": 32,
                 "video_frames": 3, "fps": 12, "seed": 5, "steps": 2}


def test_an_image_result_is_copied_out_and_freed_once(worker):
    lib = worker(FakeSdLib(images=((8, 4, 3, 7), (8, 4, 3, 9))))
    status, out = _child._do_generate_image(dict(IMAGE_REQUEST), threading.Event())
    assert status == "ok"
    assert (out["width"], out["height"], out["channel"]) == (8, 4, 3)
    assert out["data"] == bytes([7]) * (8 * 4 * 3)
    assert out["seed"] == 5
    assert len(lib.freed_results) == 1
    assert lib.last_options["width"] == 64 and lib.last_options["height"] == 32
    assert lib.last_options["seed"] == 5 and lib.last_options["sample.steps"] == 2
    assert lib.cancel_modes == [b.SD_CANCEL_RESET]


@pytest.mark.parametrize("status,null_result,images", [
    (b.SD_STATUS_GENERATION_FAILED, False, ((8, 4, 3, 7),)),
    (b.SD_STATUS_OK, True, ()),
    (b.SD_STATUS_OK, False, ()),
])
def test_a_failed_image_generation_is_an_error_and_frees_only_what_it_got(
        worker, status, null_result, images):
    lib = worker(FakeSdLib(status=status, null_result=null_result, images=images,
                           last_error="out of luck"))
    with pytest.raises(RuntimeError, match="generation failed|returned no image") as got:
        _child._do_generate_image(dict(IMAGE_REQUEST), threading.Event())
    assert "out of luck" in str(got.value)
    assert len(lib.freed_results) == (0 if null_result else 1)


def test_a_cancelled_image_generation_with_no_result_is_cancelled(worker):
    cancel = threading.Event()
    lib = worker(FakeSdLib(status=b.SD_STATUS_CANCELLED, null_result=True,
                           on_generate=cancel.set))
    assert _child._do_generate_image(dict(IMAGE_REQUEST), cancel) == (
        "cancelled", "Generation cancelled.")
    assert lib.freed_results == []


def test_a_cancelled_status_is_a_cancel_even_without_the_parent_event(worker):
    worker(FakeSdLib(status=b.SD_STATUS_CANCELLED, null_result=True))
    assert _child._do_generate_image(dict(IMAGE_REQUEST), threading.Event()) == (
        "cancelled", "Generation cancelled.")


def test_out_of_memory_on_a_budgeted_load_is_a_budget_refusal(worker, monkeypatch):
    worker(FakeSdLib(status=b.SD_STATUS_OUT_OF_MEMORY, null_result=True))
    monkeypatch.setattr(_child._State, "budgeted", True)
    with pytest.raises(_child._BudgetRefused):
        _child._do_generate_image(dict(IMAGE_REQUEST), threading.Event())


def test_out_of_memory_without_a_budget_is_a_plain_failure(worker):
    worker(FakeSdLib(status=b.SD_STATUS_OUT_OF_MEMORY, null_result=True))
    with pytest.raises(RuntimeError) as got:
        _child._do_generate_image(dict(IMAGE_REQUEST), threading.Event())
    assert not isinstance(got.value, _child._BudgetRefused)


def test_input_tensors_are_freed_after_the_generation(worker):
    lib = worker(FakeSdLib())
    rgb = {"width": 8, "height": 4, "channel": 3, "data": bytes(8 * 4 * 3)}
    mask = {"width": 8, "height": 4, "channel": 1, "data": bytes(8 * 4)}
    status, _out = _child._do_generate_image(
        dict(IMAGE_REQUEST, init_image=rgb, strength=0.5, mask_image=mask,
             ref_images=[rgb, rgb], control_image=rgb, control_strength=0.4),
        threading.Event())
    assert status == "ok"
    sent = lib.last_options
    assert sent["strength"] == 0.5 and sent["control_strength"] == 0.4
    assert sent["mask_image"].shape == (1, 8, 4) and len(sent["ref_images"]) == 2
    made = {id_ for id_, t in lib.tensors.items() if t in (
        sent["init_image"], sent["mask_image"], sent["control_image"], *sent["ref_images"])}
    assert made and made <= set(lib.freed_tensors)


def test_an_upscale_result_is_copied_out_and_freed_once(worker):
    lib = worker(FakeSdLib(images=((16, 8, 3, 200),)))
    src = {"width": 8, "height": 4, "channel": 3, "data": bytes(8 * 4 * 3)}
    out = _child._do_upscale_image({"model_path": "x.pth", "image": src})
    assert (out["width"], out["height"], out["scale"]) == (16, 8, 2)
    assert out["data"] == bytes([200]) * (16 * 8 * 3)
    assert len(lib.freed_results) == 1
    assert lib.upscaler_options == {"model_path": "x.pth", "tile_size": 128}
    assert lib.last_options["image"].shape == (3, 8, 4)


def test_a_failed_upscale_is_an_error(worker):
    lib = worker(FakeSdLib(null_result=True))
    src = {"width": 8, "height": 4, "channel": 3, "data": bytes(8 * 4 * 3)}
    with pytest.raises(RuntimeError, match="upscaling failed"):
        _child._do_upscale_image({"model_path": "x.pth", "image": src})
    assert lib.freed_results == []


def test_a_video_result_carries_frames_audio_and_the_library_frame_rate(worker):
    lib = worker(FakeSdLib(images=((8, 4, 3, 1), (8, 4, 3, 2), (8, 4, 3, 3)),
                           audio=[0.5, -0.5], fps=24))
    status, out = _child._do_generate_video(dict(VIDEO_REQUEST), threading.Event())
    assert status == "ok"
    assert [f[0] for f in out["frames"]] == [1, 2, 3]
    assert out["fps"] == 24
    assert out["audio"]["sample_count"] == 2 and len(out["audio"]["data"]) == 8
    assert out["audio"]["channels"] == 1 and out["audio"]["sample_rate"] == 48000
    assert len(lib.freed_results) == 1
    assert lib.last_options["video_frames"] == 3 and lib.last_options["fps"] == 12


def test_a_video_without_a_library_frame_rate_keeps_the_requested_one(worker):
    worker(FakeSdLib(images=((8, 4, 3, 1),), fps=0))
    status, out = _child._do_generate_video(dict(VIDEO_REQUEST), threading.Event())
    assert status == "ok" and out["fps"] == 12 and out["audio"] is None


def test_a_failed_video_generation_is_an_error_and_a_null_result_is_not_freed(worker):
    lib = worker(FakeSdLib(null_result=True))
    with pytest.raises(RuntimeError, match="video generation failed"):
        _child._do_generate_video(dict(VIDEO_REQUEST), threading.Event())
    assert lib.freed_results == []


def test_a_video_with_mismatched_frames_is_an_error_and_is_still_freed(worker):
    lib = worker(FakeSdLib(images=((8, 4, 3, 1), (4, 4, 3, 1))))
    with pytest.raises(RuntimeError, match="incomplete frame"):
        _child._do_generate_video(dict(VIDEO_REQUEST), threading.Event())
    assert len(lib.freed_results) == 1


def test_a_video_end_image_and_init_image_reach_the_library(worker):
    lib = worker(FakeSdLib(images=((8, 4, 3, 1),)))
    first = {"width": 8, "height": 4, "channel": 3, "data": bytes([10]) * 96}
    last = {"width": 8, "height": 4, "channel": 3, "data": bytes([20]) * 96}
    _child._do_generate_video(dict(VIDEO_REQUEST, init_image=first, end_image=last,
                                   moe_boundary=0.9, flow_shift=5.0), threading.Event())
    sent = lib.last_options
    assert bytes(sent["init_image"].buf)[:1] == bytes([10])
    assert bytes(sent["end_image"].buf)[:1] == bytes([20])
    assert sent["moe_boundary"] == 0.9 and sent["sample.flow_shift"] == 5.0


def test_a_cancel_already_set_skips_the_generation(worker):
    lib = worker(FakeSdLib())
    cancel = threading.Event()
    cancel.set()
    assert _child._do_generate_image(dict(IMAGE_REQUEST), cancel) == (
        "cancelled", "Generation cancelled.")
    assert lib.generated == []


def test_a_cancel_before_the_run_executes_is_sent_again_until_it_is_cleared(worker,
                                                                           monkeypatch):
    lib = worker(FakeSdLib())
    monkeypatch.setattr(_child, "_CANCEL_RESEND_SECONDS", 0.01)
    monkeypatch.setattr(_child._State, "generating", False)
    cancel = threading.Event()
    threading.Thread(target=_child._cancel_watcher, args=(cancel,), daemon=True).start()
    cancel.set()
    import time
    time.sleep(0.05)
    assert b.SD_CANCEL_ALL not in lib.cancel_modes
    monkeypatch.setattr(_child._State, "generating", True)
    deadline = time.monotonic() + 2
    while lib.cancel_modes.count(b.SD_CANCEL_ALL) < 2 and time.monotonic() < deadline:
        time.sleep(0.01)
    assert lib.cancel_modes.count(b.SD_CANCEL_ALL) >= 2
    cancel.clear()
    time.sleep(0.05)
    sent = len(lib.cancel_modes)
    time.sleep(0.05)
    assert len(lib.cancel_modes) == sent
