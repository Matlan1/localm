# SPDX-License-Identifier: AGPL-3.0-or-later
"""Every input of a native video job reaches stable-diffusion.cpp's video
parameters in the media worker."""

import threading

import pytest

from localm.media.sdcpp import _child


class _Lib:
    """Records the sd_vid_gen_params_t the worker hands the library."""

    def __init__(self):
        self.seen = None

    def __getattr__(self, name):
        def call(*args):
            if name == "str_to_sample_method":
                return 3
            if name == "str_to_scheduler":
                return 2
            if name == "generate_video":
                p = args[1]._obj
                sp = p.sample_params
                self.seen = {
                    "prompt": p.prompt.decode(), "negative_prompt": p.negative_prompt.decode(),
                    "width": p.width, "height": p.height, "video_frames": p.video_frames,
                    "fps": p.fps, "seed": p.seed, "steps": sp.sample_steps,
                    "cfg": round(sp.guidance.txt_cfg, 3), "flow_shift": round(sp.flow_shift, 3),
                    "sample_method": sp.sample_method, "scheduler": sp.scheduler,
                    "init": (p.init_image.width, p.init_image.height, p.init_image.channel),
                    "init_px": p.init_image.data[0],
                    "end": (p.end_image.width, p.end_image.height, p.end_image.channel),
                    "end_px": p.end_image.data[0],
                    "moe_boundary": round(p.moe_boundary, 3),
                    "loras": [(p.loras[i].path.decode(), round(p.loras[i].multiplier, 3),
                               bool(p.loras[i].is_high_noise))
                              for i in range(p.lora_count)],
                }
                return False
            return None
        return call


def test_every_native_video_input_reaches_the_library(monkeypatch):
    lib = _Lib()
    monkeypatch.setattr(_child._State, "lib", lib)
    monkeypatch.setattr(_child._State, "ctx", 1)
    payload = {"prompt": "NATIVE PROMPT", "negative_prompt": "NATIVE NEG", "width": 480,
               "height": 272, "video_frames": 33, "fps": 12, "seed": 4242, "steps": 9,
               "cfg_scale": 4.5, "flow_shift": 3.25, "sample_method": "euler",
               "scheduler": "simple", "moe_boundary": 0.9,
               "loras": [{"path": "style.safetensors", "multiplier": 0.6},
                         {"path": "hi.safetensors", "multiplier": 0.5, "is_high_noise": True}],
               "init_image": {"width": 4, "height": 2, "channel": 3, "data": b"\x01" * 24},
               "end_image": {"width": 4, "height": 2, "channel": 3, "data": b"\x07" * 24}}
    assert set(payload) == set(_child.__doc__.split('("generate_video", {', 1)[1]
                                .split("})", 1)[0].replace('"', "").replace("\n", " ")
                                .replace(" ", "").split(","))
    with pytest.raises(RuntimeError):
        _child._do_generate_video(payload, threading.Event())
    assert lib.seen == {
        "prompt": "NATIVE PROMPT", "negative_prompt": "NATIVE NEG", "width": 480, "height": 272,
        "video_frames": 33, "fps": 12, "seed": 4242, "steps": 9, "cfg": 4.5, "flow_shift": 3.25,
        "sample_method": 3, "scheduler": 2, "init": (4, 2, 3), "init_px": 1,
        "end": (4, 2, 3), "end_px": 7, "moe_boundary": 0.9,
        "loras": [("style.safetensors", 0.6, False), ("hi.safetensors", 0.5, True)],
    }
