# SPDX-License-Identifier: AGPL-3.0-or-later
"""The native image job log during the VAE decode, and decode tiling on a GPU
runtime that refuses tensors above a size (Vulkan's maxBufferSize): the worker
reports the device limit and the decoder width, the backend picks a tile that
keeps every decode tensor under the limit, and the worker passes it to the
library."""

from __future__ import annotations

import queue

import pytest

from localm import discover
from localm.media.sdcpp import _binding as b
from localm.media.sdcpp import _child, shared, vaetile
from localm.media.sdcpp import budget as sd_budget
from localm.media.sdcpp import runtime as sd_runtime
from localm.plugins.builtin.image.backends import native as image_native
from tests._sdcpp_fake import FakeSdLib, progress_event


@pytest.fixture(autouse=True)
def _reference_box(monkeypatch):
    from tests.test_sdcpp_gpu_reset_limit import pin_rx6900xt
    pin_rx6900xt(monkeypatch)


GIB = 1024 ** 3


def _p(phase, step, steps, secs=0.0):
    return ("progress", {"phase": phase, "step": step, "steps": steps, "secs": secs})


PINNED = (b.SD_LOG_WARN, "ggml: ggml_vulkan: Failed to allocate pinned memory")

# Recorded from FLUX.1-dev Q8 1024x1024 on Vulkan (worker events, end of
# sampling to the start of the decode compute): the decoding-phase counts are
# the VAE weight load, after which the decode runs with no further event.
RECORDED_DECODE = [
    _p("sampling", 1, 2, 47.17), _p("sampling", 2, 2, 5.95),
    _p("decoding", 114, 138, 0.0036), _p("decoding", 138, 138, 0.0044),
    ("log", *PINNED), ("log", *PINNED),
]
# The same phase when the worker's rate limit dropped the first decoding count.
RECORDED_DECODE_THROTTLED = [
    _p("sampling", 19, 20, 5.86), _p("sampling", 20, 20, 5.85),
    _p("decoding", 138, 138, 0.0044), ("log", *PINNED), ("log", *PINNED),
]


@pytest.mark.parametrize("events", [RECORDED_DECODE, RECORDED_DECODE_THROTTLED],
                         ids=["recorded", "recorded-throttled"])
def test_the_job_log_says_decoding_until_the_decode_ends(events):
    said = []
    relay = image_native._event_relay(said.append)
    for event in events:
        relay(event)
    after = said[[i for i, line in enumerate(said) if line.startswith("Step ")][-1] + 1:]
    assert "Decoding..." in after
    assert not [line for line in said if "Decoding: done" in line]


def test_the_decode_after_sampling_is_reported_as_decoding_by_the_worker(monkeypatch):
    for name, value in (("sampled", False), ("upscaling", False), ("last_progress", 0.0)):
        monkeypatch.setattr(_child._State, name, value)
    q = queue.Queue()
    _log, progress_cb = _child._make_callbacks(q)
    for stage, step, steps in (("loading", 114, 138), ("sampling", 2, 2), ("tiling", 138, 138)):
        event, keep = progress_event(stage, step, steps)
        progress_cb(event, None)
    events = [q.get_nowait() for _ in range(q.qsize())]
    assert [(m[1]["phase"], m[1]["step"]) for m in events] == [
        ("loading", 114), ("sampling", 2), ("decoding", 138)]


# Recorded (FLUX.1-dev Q8, Vulkan): the first denoiser step streams the DiT's
# weights in blocks, after the step-0 sampling event.
RECORDED_FIRST_STEP = ([_p("loading", 219, 219), _p("sampling", 0, 2)]
                       + [e for _ in range(20) for e in (_p("loading", 16, 24),
                                                         _p("loading", 24, 24))]
                       + [_p("sampling", 1, 2, 46.35)])


def test_weights_streamed_during_the_first_step_add_no_lines():
    said = []
    relay = image_native._event_relay(said.append)
    for event in RECORDED_FIRST_STEP:
        relay(event)
    assert said == ["Loading weights: done", "Step 0/2", "Step 1/2 (46.35 s/step)"]


def test_weight_loads_before_sampling_still_say_done():
    said = []
    relay = image_native._event_relay(said.append)
    for event in (_p("loading", 0, 196), _p("loading", 196, 196), _p("sampling", 0, 2)):
        relay(event)
    assert said[:2] == ["Loading weights...", "Loading weights: done"]


def test_a_hires_pass_says_decoding_again_for_its_decode():
    said = []
    relay = image_native._event_relay(said.append)
    for event in (_p("sampling", 2, 2), _p("decoding", 138, 138), _p("upscaling", 1, 1),
                  _p("sampling", 2, 2), _p("decoding", 138, 138)):
        relay(event)
    assert said.count("Decoding...") == 2


# --------------------------------------------------------------------------- #
#  tile size                                                                  #
# --------------------------------------------------------------------------- #

def test_kl_decoder_peak_bytes_per_pixel():
    # Recorded at 1024x1024 (decoder ch 128): decoder.up.1.upsample.conv runs on a
    # 1 GiB F32 input of 256 channels, so its 3x3 im2col matrix is 9 GiB.
    assert 1024 * 1024 * 256 * 4 == 1 * GIB
    assert vaetile.kl_decode_bytes_per_pixel(128) * 1024 * 1024 == 9 * GIB


def test_a_2_gib_vulkan_limit_tiles_a_1024_decode_under_the_limit():
    limit, bpp = 2 * GIB, vaetile.kl_decode_bytes_per_pixel(128)
    tile = vaetile.decode_tile_size(1024, 1024, limit, 128)
    assert tile == 448
    assert tile * tile * bpp <= limit < (tile + vaetile.TILE_STEP) ** 2 * bpp


@pytest.mark.parametrize("w,h,limit,ch", [
    (448, 448, 2 * GIB, 128),
    (1024, 1024, b.TENSOR_PROBE_CEILING, 128),
    (1024, 1024, None, 128),
    (1024, 1024, 2 * GIB, None),
])
def test_no_tiling_when_the_image_fits_or_a_value_is_unknown(w, h, limit, ch):
    assert vaetile.decode_tile_size(w, h, limit, ch) is None


def test_a_tiny_limit_still_gives_the_smallest_tile():
    assert vaetile.decode_tile_size(1024, 1024, 64 * 1024 ** 2, 128) == vaetile.TILE_STEP


# --------------------------------------------------------------------------- #
#  device probe                                                               #
# --------------------------------------------------------------------------- #

class _Ggml:
    """The ggml functions ``max_tensor_bytes`` calls; ops over *limit* bytes are
    refused, as ggml-vulkan's supports_op does past maxBufferSize."""

    def __init__(self, limit, device="Vulkan0"):
        self.limit, self.device = limit, device
        self.contexts = 0
        self.tensors = {}

        def ggml_init(params):
            assert params.no_alloc
            self.contexts += 1
            return 1000 + self.contexts

        def ggml_free(ctx):
            self.contexts -= 1

        def ggml_new_tensor_1d(ctx, typ, ne):
            assert typ == 0
            key = len(self.tensors) + 1
            self.tensors[key] = ne * 4
            return key

        def ggml_scale(ctx, t, s):
            key = len(self.tensors) + 1
            self.tensors[key] = self.tensors[t]
            return key

        def ggml_backend_dev_by_name(name):
            return 7 if name == self.device.encode() else None

        def ggml_backend_dev_supports_op(dev, op):
            assert dev == 7
            return self.limit is None or self.tensors[op] <= self.limit

        for f in (ggml_init, ggml_free, ggml_new_tensor_1d, ggml_scale,
                  ggml_backend_dev_by_name, ggml_backend_dev_supports_op):
            setattr(self, f.__name__, f)


@pytest.fixture
def ggml(monkeypatch):
    fake = _Ggml(2 * GIB)
    monkeypatch.setattr(b, "_ggml_handles", lambda lib, runtime_dir: [fake])
    return fake


def test_the_probe_finds_the_devices_tensor_limit(ggml, tmp_path):
    assert b.max_tensor_bytes(None, tmp_path, "Vulkan0") == 2 * GIB
    assert ggml.contexts == 0


def test_the_probe_rounds_down_to_its_step(ggml, tmp_path):
    ggml.limit = 2 * GIB - 1
    assert b.max_tensor_bytes(None, tmp_path, "Vulkan0") == 2 * GIB - b._TENSOR_PROBE_STEP


def test_a_device_without_a_limit_reports_the_ceiling(ggml, tmp_path):
    ggml.limit = None
    assert b.max_tensor_bytes(None, tmp_path, "Vulkan0") == b.TENSOR_PROBE_CEILING


def test_an_unknown_device_or_missing_function_gives_none(ggml, tmp_path, monkeypatch):
    assert b.max_tensor_bytes(None, tmp_path, "Vulkan1") is None
    del ggml.ggml_scale
    assert b.max_tensor_bytes(None, tmp_path, "Vulkan0") is None


class _Lib:
    def __init__(self, devices):
        self.devices = devices

    def sd_list_devices(self, buf, size):
        text = "".join(f"{n}\t{d}\n" for n, d in self.devices).encode()
        if buf is not None:
            buf.value = text
        return len(text)


def test_the_worker_reports_the_smallest_gpu_limit(ggml, monkeypatch):
    limits = {"Vulkan0": 2 * GIB, "Vulkan1": 4 * GIB}
    monkeypatch.setattr(b, "max_tensor_bytes", lambda lib, rt, name: limits[name])
    lib = _Lib([("Vulkan0", "a"), ("Vulkan1", "b"), ("CPU", "cpu")])
    assert _child._max_tensor_bytes(lib, "rt") == 2 * GIB


def test_a_probe_error_reports_no_limit(monkeypatch, caplog):
    def broken(lib, rt, name):
        raise RuntimeError("ggml_init failed")
    monkeypatch.setattr(b, "max_tensor_bytes", broken)
    assert _child._max_tensor_bytes(_Lib([("Vulkan0", "a")]), "rt") is None


def test_the_worker_reads_the_decoder_width_from_the_load_log(monkeypatch):
    monkeypatch.setattr(_child._State, "vae_decoder_ch", None)
    log_cb, _progress = _child._make_callbacks(queue.Queue())
    log_cb(b.SD_LOG_INFO, b"vae decoder: ch = 128 --- auto_encoder_kl.hpp:529", None)
    assert _child._State.vae_decoder_ch == 128


@pytest.fixture
def worker(monkeypatch):
    def use(lib):
        for name, value in (("lib", lib), ("ctx", 1234), ("redact", ()), ("paths", ()),
                            ("last_errors", []), ("budgeted", False), ("progress_cb", None),
                            ("header_facts", {}), ("ctx_fields", {}), ("compute_names", ()),
                            ("flash_auto_by_name", {})):
            monkeypatch.setattr(_child._State, name, value)
        return lib
    return use


def test_the_worker_passes_the_tile_size_to_the_library(worker):
    import threading
    lib = worker(FakeSdLib())
    _child._do_generate_image({"prompt": "p", "width": 64, "height": 64, "vae_tile_size": 448},
                              threading.Event())
    sent = lib.last_options
    assert (sent["vae_tiling.enabled"], sent["vae_tiling.tile_size_w"],
            sent["vae_tiling.tile_size_h"]) == (True, 448, 448)
    _child._do_generate_image({"prompt": "p", "width": 64, "height": 64, "vae_tile_size": None},
                              threading.Event())
    assert not [k for k in lib.last_options if k.startswith("vae_tiling.")]


# --------------------------------------------------------------------------- #
#  backend                                                                    #
# --------------------------------------------------------------------------- #

class _Runner:
    def __init__(self, info):
        self.info = info
        self.loaded_key = self.loaded_ctx = None
        self.alive = False
        self.pid = 1
        self.params = []

    def is_alive(self):
        return self.alive

    def ensure_loaded(self, key, runtime_dir, ctx, **kw):
        self.loaded_key, self.loaded_ctx, self.alive = key, dict(ctx), True
        return dict(self.info)

    def attention_rate(self, runtime_dir, head_dim=128, timeout=None, devices=None):
        return 1e15

    def generate_image(self, params, *, on_event=None, cancel_check=None, timeout=None):
        self.params.append(params)
        w, h = params["width"], params["height"]
        return {"width": w, "height": h, "channel": 3, "data": bytes([9, 9, 9]) * (w * h),
                "seed": params["seed"]}

    def shutdown(self, grace=5.0):
        self.alive = False


def _generate(monkeypatch, tmp_path, info, backend="vulkan", **kw):
    runner = _Runner({"version": "Flux", "image": True, **info})
    monkeypatch.setattr(shared, "runner", runner)
    monkeypatch.setattr(shared, "arm_idle_timer", lambda seconds=None: None)
    monkeypatch.setattr(sd_runtime, "resolve", lambda choice="auto": sd_runtime.Runtime(
        backend=backend, path=tmp_path / "rt"))
    monkeypatch.setattr(sd_budget, "_platform", lambda: "linux")
    monkeypatch.setattr(discover, "list_gpus", lambda **k: ([], discover.GPU_PROBE_OK))
    model = tmp_path / "model.gguf"
    model.write_bytes(b"weights")
    said = []
    ok, msg = image_native.generate({"backend": "native", "native": {"model": str(model)}},
                                    "p", tmp_path / "a.png", write_sidecar=False,
                                    on_progress=said.append, **kw)
    assert ok, msg
    return runner.params, said


def test_a_decode_over_the_limit_is_tiled_and_says_so(monkeypatch, tmp_path):
    params, said = _generate(monkeypatch, tmp_path,
                             {"max_tensor_bytes": 2 * GIB, "vae_decoder_ch": 128},
                             width=64, height=64, hires={"upscaler": "lanczos", "scale": 16.0,
                                                         "steps": 1, "denoise": 0.5})
    assert params[0]["vae_tile_size"] == 448
    assert any(line.startswith("Decoding in 448 px tiles") and "1024x1024" in line
               for line in said)


def test_a_decode_that_fits_is_not_tiled(monkeypatch, tmp_path):
    params, said = _generate(monkeypatch, tmp_path,
                             {"max_tensor_bytes": 2 * GIB, "vae_decoder_ch": 128},
                             width=64, height=64)
    assert params[0]["vae_tile_size"] is None
    assert not [line for line in said if "tiles" in line]


@pytest.mark.parametrize("backend", ["rocm", "cuda"])
def test_a_runtime_without_a_limit_is_not_tiled(monkeypatch, tmp_path, backend):
    params, _said = _generate(monkeypatch, tmp_path,
                              {"max_tensor_bytes": None, "vae_decoder_ch": 128}, backend=backend,
                              width=64, height=64, hires={"upscaler": "lanczos", "scale": 16.0,
                                                          "steps": 1, "denoise": 0.5})
    assert params[0]["vae_tile_size"] is None


def test_a_wan_vae_image_model_is_tiled_by_the_wan_decoder(monkeypatch, tmp_path):
    params, said = _generate(monkeypatch, tmp_path,
                             {"version": "Qwen Image", "wan_vae_conv": "3D",
                              "max_tensor_bytes": 2 * GIB, "vae_decoder_ch": None},
                             width=1024, height=1024)
    assert params[0]["vae_tile_size"] == 640
    assert any(line.startswith("Decoding in 640 px tiles") for line in said)


def test_an_image_no_tile_fits_fails_naming_the_limit(monkeypatch, tmp_path):
    runner = _Runner({"version": "Qwen Image", "image": True, "wan_vae_conv": "3D",
                      "max_tensor_bytes": 1024 ** 2})
    monkeypatch.setattr(shared, "runner", runner)
    monkeypatch.setattr(shared, "arm_idle_timer", lambda seconds=None: None)
    monkeypatch.setattr(sd_runtime, "resolve", lambda choice="auto": sd_runtime.Runtime(
        backend="vulkan", path=tmp_path / "rt"))
    monkeypatch.setattr(sd_budget, "_platform", lambda: "linux")
    monkeypatch.setattr(discover, "list_gpus", lambda **k: ([], discover.GPU_PROBE_OK))
    model = tmp_path / "model.gguf"
    model.write_bytes(b"weights")
    ok, msg = image_native.generate({"backend": "native", "native": {"model": str(model)}},
                                    "p", tmp_path / "a.png", write_sidecar=False,
                                    width=1024, height=1024)
    assert not ok and "1 MB" in msg and "64 px tiles" in msg
    assert runner.params == []


# --------------------------------------------------------------------------- #
#  Wan VAE (video, Qwen-Image)                                                #
# --------------------------------------------------------------------------- #

MIB = 1024 ** 2
WAN21 = vaetile.wan_vae("Wan 2.x", "3D")


def test_wan_decode_peak_bytes_at_the_default_video_size():
    # The second upsample stage's 3x3 im2col at 832x480: 384 channels at
    # 416x240 over 4 frames, 2632 MiB in F16.
    assert vaetile._conv_bytes(384, 416, 240, 4, False) // MIB == 2632
    assert vaetile.wan_decode_peak_bytes(WAN21, 832, 480, 17) >= 384 * 9 * 2 * 416 * 240 * 4
    assert vaetile.wan_decode_peak_bytes(WAN21, 320, 320, 17) <= 2 * GIB


def test_the_default_video_is_tiled_under_a_2_gib_limit():
    assert vaetile.wan_decode_tile_size(832, 480, 81, 2 * GIB, WAN21) == 320
    for side in (320, 384):
        fits = vaetile.wan_decode_peak_bytes(WAN21, side, min(side, 480), 81) <= 2 * GIB
        assert fits == (side == 320)


@pytest.mark.parametrize("version,w,h,frames,tile", [
    ("Wan 2.2 TI2V", 1280, 704, 121, 256),
    ("Qwen Image", 1024, 1024, 1, 640),
    ("Qwen Image 2.1", 1024, 1024, 1, 320),
    ("Wan 2.x", 1920, 1088, 241, 320),
])
def test_every_wan_vae_shape_keeps_its_tile_under_the_limit(version, w, h, frames, tile):
    vae = vaetile.wan_vae(version, "3D")
    assert vaetile.wan_decode_tile_size(w, h, frames, 2 * GIB, vae) == tile
    assert vaetile.wan_decode_peak_bytes(vae, min(tile, w), min(tile, h), frames) <= 2 * GIB
    bigger = tile + vaetile.TILE_STEP
    assert vaetile.wan_decode_peak_bytes(vae, min(bigger, w), min(bigger, h), frames) > 2 * GIB


def test_one_latent_frame_is_decoded_at_a_time():
    assert (vaetile.wan_decode_peak_bytes(WAN21, 320, 320, 17)
            == vaetile.wan_decode_peak_bytes(WAN21, 320, 320, 81))
    assert (vaetile.wan_decode_peak_bytes(WAN21, 320, 320, 1)
            < vaetile.wan_decode_peak_bytes(WAN21, 320, 320, 17))


@pytest.mark.parametrize("w,h,limit,vae", [
    (256, 256, 2 * GIB, WAN21),
    (832, 480, None, WAN21),
    (832, 480, 2 * GIB, None),
])
def test_no_wan_tiling_when_the_clip_fits_or_a_value_is_unknown(w, h, limit, vae):
    assert vaetile.wan_decode_tile_size(w, h, 81, limit, vae) is None


def test_no_wan_tile_fits_a_tiny_limit():
    with pytest.raises(vaetile.DecodeTooLarge, match=r"64 px tiles .* up to 1 MB"):
        vaetile.wan_decode_tile_size(832, 480, 81, MIB, WAN21)


def test_a_model_without_a_wan_vae_has_no_wan_shape():
    assert vaetile.wan_vae("Wan 2.x", None) is None
    assert vaetile.wan_vae("Wan 2.2 TI2V", "3D").scale == 16
    assert vaetile.wan_vae("Qwen Image 2.1", "3D").scale == 16
    assert WAN21.scale == 8


def test_a_2d_wan_export_never_doubles_frames():
    vae = vaetile.wan_vae("Wan 2.x", "2D")
    assert vae.conv2d and not any(vae.temporal_up)
    assert (vaetile.wan_decode_peak_bytes(vae, 320, 320, 81)
            < vaetile.wan_decode_peak_bytes(WAN21, 320, 320, 81))


def test_a_2d_wan_export_peaks_at_its_last_upsample_conv():
    vae = vaetile.wan_vae("Qwen Image", "2D")
    assert vaetile.wan_decode_peak_bytes(vae, 1024, 1024, 1) == 192 * 9 * 2 * 1024 * 1024


def test_the_worker_reads_the_wan_vae_from_the_load_log(monkeypatch):
    monkeypatch.setattr(_child._State, "wan_vae_conv", None)
    log_cb, _progress = _child._make_callbacks(queue.Queue())
    log_cb(b.SD_LOG_VERBOSE, b"Wan VAE convolution type: 3D --- wan_vae.hpp:1338", None)
    assert _child._State.wan_vae_conv == "3D"


def test_the_worker_passes_the_tile_size_to_the_video_library(worker):
    import threading
    lib = worker(FakeSdLib(images=((8, 4, 3, 1),)))
    _child._do_generate_video({"prompt": "p", "width": 832, "height": 480,
                               "video_frames": 17, "vae_tile_size": 320}, threading.Event())
    sent = lib.last_options
    assert (sent["vae_tiling.enabled"], sent["vae_tiling.tile_size_w"],
            sent["vae_tiling.tile_size_h"]) == (True, 320, 320)
    assert lib.generated == ["video"]


class _VideoRunner(_Runner):
    rate = 1e15

    def attention_rate(self, runtime_dir, head_dim=128, timeout=None, devices=None):
        return self.rate

    def generate_video(self, params, *, on_event=None, cancel_check=None, timeout=None):
        self.params.append(params)
        w, h = params["width"], params["height"]
        return {"width": w, "height": h, "channel": 3, "fps": 16, "audio": None,
                "seed": params["seed"], "frames": [b"\0" * (w * h * 3)] * params["video_frames"]}


def _generate_video(monkeypatch, tmp_path, info, backend="vulkan", **kw):
    from localm.plugins.builtin.video.backends import native as video_native
    runner = _VideoRunner({"version": "Wan 2.x", "video": True, "wan_vae_conv": "3D", **info})
    monkeypatch.setattr(shared, "runner", runner)
    monkeypatch.setattr(shared, "arm_idle_timer", lambda seconds=None: None)
    monkeypatch.setattr(sd_runtime, "resolve", lambda choice="auto": sd_runtime.Runtime(
        backend=backend, path=tmp_path / "rt"))
    monkeypatch.setattr(sd_budget, "_platform", lambda: "linux")
    monkeypatch.setattr(discover, "list_gpus", lambda **k: ([], discover.GPU_PROBE_OK))
    monkeypatch.setattr(video_native, "_write_mp4", lambda out, result, fps: None)
    monkeypatch.setattr(video_native, "_pyav_problem", lambda: None)
    files = {}
    for k in ("dit", "t5", "vae"):
        files[k] = tmp_path / f"{k}.gguf"
        files[k].write_bytes(b"w")
    s = {"backend": "native", "native": {"model": str(files["dit"]), "t5xxl": str(files["t5"]),
                                         "vae": str(files["vae"])}}
    said = []
    ok, msg = video_native.generate(s, "p", tmp_path / "a.mp4", write_sidecar=False,
                                    on_progress=said.append, **kw)
    return ok, msg, runner.params, said


def test_a_default_size_video_over_the_limit_is_decoded_in_tiles(monkeypatch, tmp_path):
    ok, msg, params, said = _generate_video(monkeypatch, tmp_path, {"max_tensor_bytes": 2 * GIB},
                                            seconds=5, fps=16)
    assert ok, msg
    assert (params[0]["width"], params[0]["height"], params[0]["video_frames"]) == (832, 480, 81)
    assert params[0]["vae_tile_size"] == 320
    assert any(line.startswith("Decoding in 320 px tiles") and "832x480" in line
               for line in said)


@pytest.mark.parametrize("info,backend", [({"max_tensor_bytes": None}, "rocm"),
                                          ({"max_tensor_bytes": 2 * GIB, "wan_vae_conv": None},
                                           "vulkan")])
def test_a_video_is_not_tiled_without_a_limit_or_a_wan_vae(monkeypatch, tmp_path, info, backend):
    ok, msg, params, said = _generate_video(monkeypatch, tmp_path, info, backend=backend,
                                            seconds=5, fps=16)
    assert ok, msg
    assert params[0]["vae_tile_size"] is None
    assert not [line for line in said if "tiles" in line]


def test_a_video_no_tile_fits_is_refused_before_generating(monkeypatch, tmp_path):
    ok, msg, params, _said = _generate_video(monkeypatch, tmp_path, {"max_tensor_bytes": MIB},
                                             seconds=5, fps=16)
    assert not ok
    assert msg.startswith("This video cannot be decoded on the GPU") and "up to 1 MB" in msg
    assert params == []


def test_a_tiled_encode_before_sampling_says_it_encodes_the_image():
    said = []
    relay = image_native._event_relay(said.append)
    for event in (_p("loading", 196, 196), _p("encoding", 1, 4), _p("encoding", 4, 4),
                  _p("sampling", 0, 2)):
        relay(event)
    assert said == ["Loading weights: done", "Encoding the image...", "Step 0/2"]


def test_a_video_tiled_encode_says_it_encodes_the_image():
    from localm.plugins.builtin.video.backends import native as video_native
    said = []
    relay = video_native._event_relay(said.append)
    for event in (_p("encoding", 1, 4), _p("sampling", 0, 2), _p("decoding", 1, 4)):
        relay(event)
    assert said == ["Encoding the image...", "Step 0/2", "Decoding frames..."]


# --------------------------------------------------------------------------- #
#  Tiling by the VRAM budget                                                  #
# --------------------------------------------------------------------------- #

GIB = 1024 ** 3
MIB = 1024 ** 2

# The runtime's own decode buffer for an SD 2.x VAE (ch 128) with direct
# convolution on ROCm, from its "vae compute buffer size" lines at 1024, 1536
# and 2048 (master-1248).
RUNTIME_KL_BUFFER = {1024: 2816 * MIB, 1536: 6336 * MIB, 2048: 11264 * MIB}


def test_kl_decode_live_bytes_bounds_the_runtimes_own_buffer():
    for side, measured in RUNTIME_KL_BUFFER.items():
        assert vaetile.kl_decode_live_bytes(side, side, 128, True, 2) >= measured
        assert vaetile.kl_decode_live_bytes(side, side, 128, None, 2) >= measured


def test_kl_decode_live_bytes_is_the_widest_full_resolution_stage():
    c = 256
    assert vaetile.kl_decode_live_bytes(10, 10, 128, True, 2) == 100 * 16 * c
    assert vaetile.kl_decode_live_bytes(10, 10, 128, False, 4) == 100 * (16 * c + 36 * c)
    assert vaetile.kl_decode_live_bytes(10, 10, 128, None, 2) == 100 * (16 * c + 18 * c)


@pytest.mark.parametrize("setting,device,want", [
    ("13.15", "ROCm0", int(13.15 * GIB)),
    ("ROCm0=6.00,ROCm1=7.50", "ROCm1", int(7.5 * GIB)),
    ("ROCm0=6.00,ROCm1=7.50", "ROCm9", int(6.0 * GIB)),
    ("ROCm0=6.00,ROCm1=7.50", None, int(6.0 * GIB)),
    (None, "ROCm0", None),
    ("", "ROCm0", None),
    ("lots", "ROCm0", None),
])
def test_the_budget_setting_reads_as_bytes_for_the_compute_device(setting, device, want):
    assert vaetile.budget_bytes(setting, device) == want


def _kl_info(budget=13.15 * GIB, direct=None, kernel=2):
    return {"version": "SD 2.x", "vae_decoder_ch": 128, "wan_vae_conv": None,
            "decode_budget_bytes": int(budget), "vae_weight_bytes": 160 * MIB,
            "vae_kernel_bytes": kernel, "conv2d_direct": direct}


def test_a_plain_1024_image_on_a_16_gb_card_decodes_in_one_piece():
    assert vaetile.budget_tile(_kl_info(direct=None), 1024, 1024) == (None, None)
    assert vaetile.budget_tile(_kl_info(direct=True), 1024, 1024) == (None, None)


def test_a_2048_image_whose_bound_exceeds_the_budget_is_tiled_within_it():
    tile, note = vaetile.budget_tile(_kl_info(direct=True), 2048, 2048)
    assert tile is not None and tile % vaetile.TILE_STEP == 0
    room = int(13.15 * GIB) - 160 * MIB
    assert vaetile.kl_decode_live_bytes(tile, tile, 128, True, 2) <= room
    bigger = tile + vaetile.TILE_STEP
    assert vaetile.kl_decode_live_bytes(bigger, bigger, 128, True, 2) > room
    assert note and "2048x2048" in note and "tiles" in note


def test_a_small_budget_tiles_a_1024_image():
    tile, _note = vaetile.budget_tile(_kl_info(budget=6 * GIB, direct=None), 1024, 1024)
    assert tile is not None and tile < 1024


def test_the_vae_weights_come_off_the_budget():
    side = 1408
    bound = vaetile.kl_decode_live_bytes(side, side, 128, True, 2)
    info = _kl_info(budget=bound + 100 * MIB, direct=True)
    assert vaetile.budget_tile(info, side, side)[0] is not None
    info["vae_weight_bytes"] = 0
    assert vaetile.budget_tile(info, side, side) == (None, None)


def test_no_budget_or_no_known_vae_leaves_the_decode_to_the_runtime():
    assert vaetile.budget_tile(dict(_kl_info(), decode_budget_bytes=None), 4096, 4096) == (None, None)
    assert vaetile.budget_tile(dict(_kl_info(), vae_decoder_ch=None), 4096, 4096) == (None, None)


def test_a_wan_video_decode_is_bounded_per_latent_frame_group():
    vae = vaetile.wan_vae("Wan 2.x", "3D")
    assert vae is not None
    one = vaetile.wan_decode_live_bytes(vae, 832, 480, 1, 2)
    four = vaetile.wan_decode_live_bytes(vae, 832, 480, 33, 2)
    assert four > one >= vaetile.wan_decode_peak_bytes(vae, 832, 480, 1, 2)
    info = {"version": "Wan 2.x", "wan_vae_conv": "3D", "decode_budget_bytes": int(2 * GIB),
            "vae_weight_bytes": 240 * MIB, "vae_kernel_bytes": 2}
    tile, note = vaetile.budget_tile(info, 832, 480, 33)
    assert tile is not None and note


def test_the_image_backend_takes_the_smaller_of_the_buffer_and_the_budget_tile():
    said = []
    info = dict(_kl_info(direct=True), max_tensor_bytes=None)
    tile = image_native._decode_tile(info, 2048, 2048, None, said.append, "rocm")
    assert tile == vaetile.budget_tile(info, 2048, 2048)[0] and said and "VRAM" in said[0]
    said.clear()
    assert image_native._decode_tile(info, 1024, 1024, None, said.append, "rocm") is None
    assert said == []


def test_the_worker_reports_the_load_budget_and_the_logged_convolution_path(monkeypatch):
    lib = FakeSdLib(version="SD 2.x")
    for name, value in (("lib", lib), ("ctx", None), ("redact", ()), ("paths", ()),
                        ("last_errors", []), ("budgeted", False), ("header_facts", {}),
                        ("ctx_fields", {}), ("compute_names", ()), ("conv_direct", {}),
                        ("flash_auto_by_name", {}), ("model_desc", "")):
        monkeypatch.setattr(_child._State, name, value)
    log_cb, progress_cb = _child._make_callbacks(queue.Queue())
    monkeypatch.setattr(_child._State, "progress_cb", progress_cb)
    monkeypatch.setattr(_child, "_compute_devices", lambda lib, rt: [{"name": "ROCm0"}])
    info = _child._do_load({"runtime_dir": "x", "ctx": {"model_path": "m.gguf",
                                                         "max_vram": "13.15"}})
    assert info["decode_budget_bytes"] == int(13.15 * GIB)
    assert info["conv2d_direct"] is None
    log_cb(b.SD_LOG_INFO, b"conv2d direct auto: ROCm0 -> on (implicit GEMM) --- conv_direct.cpp:87",
           None)
    assert _child._logged_facts()["conv2d_direct"] is True


def test_without_a_budget_the_worker_takes_the_devices_free_memory(monkeypatch):
    lib = FakeSdLib(version="SD 2.x")
    for name, value in (("lib", lib), ("ctx", None), ("redact", ()), ("paths", ()),
                        ("last_errors", []), ("budgeted", False), ("header_facts", {}),
                        ("ctx_fields", {}), ("compute_names", ()), ("conv_direct", {}),
                        ("flash_auto_by_name", {}), ("model_desc", ""), ("progress_cb", None)):
        monkeypatch.setattr(_child._State, name, value)
    monkeypatch.setattr(_child, "_compute_devices", lambda lib, rt: [{"name": "CUDA0"}])
    monkeypatch.setattr(b, "device_free_bytes", lambda lib, name: 9 * GIB if name == "CUDA0" else None)
    info = _child._do_load({"runtime_dir": "x", "ctx": {"model_path": "m.gguf"}})
    assert info["decode_budget_bytes"] == 9 * GIB
