# SPDX-License-Identifier: AGPL-3.0-or-later
"""Every input of a native video job reaches stable-diffusion.cpp's video
generation options in the media worker."""

import threading

import pytest

from localm.media.sdcpp import _child
from tests._sdcpp_fake import FakeSdLib


@pytest.fixture
def worker(monkeypatch):
    lib = FakeSdLib(images=((8, 4, 3, 7),))
    monkeypatch.setattr(_child._State, "lib", lib)
    monkeypatch.setattr(_child._State, "ctx", 1)
    monkeypatch.setattr(_child._State, "redact", ())
    monkeypatch.setattr(_child._State, "paths", ())
    monkeypatch.setattr(_child._State, "last_errors", [])
    monkeypatch.setattr(_child._State, "budgeted", False)
    monkeypatch.setattr(_child._State, "progress_cb", None)
    monkeypatch.setattr(_child._State, "header_facts", {})
    return lib


PAYLOAD = {"prompt": "NATIVE PROMPT", "negative_prompt": "NATIVE NEG", "width": 480,
           "height": 272, "video_frames": 33, "fps": 12, "seed": 4242, "steps": 9,
           "cfg_scale": 4.5, "flow_shift": 3.25, "sample_method": "euler",
           "scheduler": "simple", "moe_boundary": 0.9, "high_noise_steps": 4,
           "loras": [{"path": "style.safetensors", "multiplier": 0.6},
                     {"path": "hi.safetensors", "multiplier": 0.5, "is_high_noise": True}],
           "init_image": {"width": 4, "height": 2, "channel": 3, "data": b"\x01" * 24},
           "end_image": {"width": 4, "height": 2, "channel": 3, "data": b"\x07" * 24}}


def test_the_documented_video_payload_is_the_one_the_test_sends():
    documented = (_child.__doc__.split('("generate_video", {', 1)[1].split("})", 1)[0]
                  .replace('"', "").replace("\n", " ").replace(" ", "").split(","))
    assert set(PAYLOAD) == set(documented)


def test_every_native_video_input_reaches_the_library(worker):
    status, _video = _child._do_generate_video(dict(PAYLOAD), threading.Event())
    assert status == "ok"
    sent = dict(worker.last_options)
    init, end = sent.pop("init_image"), sent.pop("end_image")
    assert (init.shape, bytes(init.buf)[0]) == ((3, 4, 2), 1)
    assert (end.shape, bytes(end.buf)[0]) == ((3, 4, 2), 7)
    loras = [(x["path"], round(x["multiplier"], 3), bool(x["is_high_noise"]))
             for x in sent.pop("loras")]
    assert loras == [("style.safetensors", 0.6, False), ("hi.safetensors", 0.5, True)]
    assert sent == {
        "prompt": "NATIVE PROMPT", "negative_prompt": "NATIVE NEG", "width": 480, "height": 272,
        "video_frames": 33, "fps": 12, "seed": 4242, "sample.steps": 5,
        "high_noise_sample.steps": 4,
        "sample.guidance.txt_cfg": 4.5, "sample.flow_shift": 3.25, "sample.method": "euler",
        "sample.scheduler": "simple", "moe_boundary": 0.9,
    }


def test_high_noise_steps_split_the_steps_and_must_leave_each_model_one(worker):
    status, _video = _child._do_generate_video(dict(PAYLOAD, steps=20, high_noise_steps=10),
                                               threading.Event())
    assert status == "ok"
    assert (worker.last_options["sample.steps"], worker.last_options["high_noise_sample.steps"]) \
        == (10, 10)
    for bad in (0, 20):
        with pytest.raises(ValueError, match=f"high_noise_steps {bad} is not between 1 and 19"):
            _child._do_generate_video(dict(PAYLOAD, steps=20, high_noise_steps=bad),
                                      threading.Event())


def test_a_video_without_the_optional_inputs_sets_only_what_it_has(worker):
    minimal = {k: PAYLOAD[k] for k in ("prompt", "negative_prompt", "width", "height",
                                       "video_frames", "fps", "seed")}
    status, _video = _child._do_generate_video(minimal, threading.Event())
    assert status == "ok"
    assert set(worker.last_options) == {"prompt", "negative_prompt", "width", "height",
                                        "video_frames", "fps", "seed"}


def test_every_input_buffer_is_freed_after_the_video_generation(worker):
    _child._do_generate_video(dict(PAYLOAD), threading.Event())
    inputs = {id_ for id_, t in worker.tensors.items()
              if t in (worker.last_options["init_image"], worker.last_options["end_image"])}
    assert len(inputs) == 2 and inputs <= set(worker.freed_tensors)


def test_a_video_input_image_whose_buffer_does_not_match_its_size_is_refused(worker):
    bad = dict(PAYLOAD, end_image={"width": 4, "height": 2, "channel": 3, "data": b"\x07" * 5})
    with pytest.raises(ValueError, match="end image buffer does not match its size"):
        _child._do_generate_video(bad, threading.Event())
    assert worker.generated == []
