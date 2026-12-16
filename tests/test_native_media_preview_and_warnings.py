# SPDX-License-Identifier: AGPL-3.0-or-later
"""Native media: the live-preview pieces of the worker, the collapse of
recovered runtime warnings in the job log, and the component picker ordering.

The log lines below are the formats stable-diffusion.cpp writes at the pinned
commit (``file:line - message``), in the order a VAE decode that does not fit in
VRAM writes them before it recovers by tiling."""

from __future__ import annotations

import ctypes
import io
import queue
import threading
from pathlib import Path

import pytest

from localm.media.sdcpp import _binding as b
from localm.media.sdcpp import _child, families, logrelay, pairing
from localm.media.sdcpp.runner import SdRunner
from localm.plugins.builtin.image.backends import native as image_native
from localm.plugins.builtin.video.backends import native as video_native
from tests._sdcpp_fake import FakeSdLib, progress_event

GRAPH = "vae decode graph allocation failed --- execution_engine.cpp:1030"
COMPUTE_FAILED = "vae decode compute failed: ggml_status_alloc_failed --- execution_engine.cpp:510"
COMPUTE = "vae decode compute failed --- vae.hpp:396"
REDUCING = "Reducing VAE tiles from 768x768 to 256x256 image pixels --- backend_fit.cpp:42"
RETRY = "VAE ran out of memory; retrying with spatial tiling --- backend_fit.cpp:47"
TILE_FAILED = "vae decode compute failed while processing a tile --- vae.hpp:382"
RECORDED = [GRAPH, COMPUTE_FAILED, COMPUTE, REDUCING, RETRY]
TILES = "Not enough VRAM to decode in one piece; decoding in tiles."


class _DebugLog:
    def __init__(self):
        self.lines = []

    def debug(self, fmt, *args):
        self.lines.append(fmt % args if args else fmt)


@pytest.fixture
def debug_log(monkeypatch):
    log = _DebugLog()
    monkeypatch.setattr("localm.debuglog.logger", log)
    return log


def _relay():
    said = []
    return said, logrelay.RecoveredWarnings(said.append)


# --------------------------------------------------------------------------- #
#  recovered warnings                                                         #
# --------------------------------------------------------------------------- #

def test_the_recorded_vae_recovery_becomes_one_plain_line(debug_log):
    said, relay = _relay()
    for line in RECORDED:
        relay.line(line)
    relay.flush()
    assert said == [TILES]


def test_every_raw_line_is_kept_in_the_debug_log(debug_log):
    said, relay = _relay()
    for line in RECORDED:
        relay.line(line)
    assert debug_log.lines == [f"sd.cpp: {line}" for line in RECORDED]


def test_precursors_without_a_recovery_are_shown_unchanged_when_the_job_ends(debug_log):
    said, relay = _relay()
    for line in (GRAPH, COMPUTE_FAILED, COMPUTE):
        relay.line(line)
    assert said == []
    relay.flush()
    assert said == [f"stable-diffusion.cpp: {line}" for line in (GRAPH, COMPUTE_FAILED, COMPUTE)]


def test_sampling_resuming_shows_held_lines_so_an_early_warning_is_not_swallowed(debug_log):
    said, relay = _relay()
    relay.line(GRAPH)
    relay.sampling()
    relay.line(RETRY)
    assert said == [f"stable-diffusion.cpp: {GRAPH}", TILES]


def test_an_unrelated_warning_passes_through_after_held_lines(debug_log):
    said, relay = _relay()
    relay.line(COMPUTE)
    relay.line("sd.cpp: something else went wrong")
    assert said == [f"stable-diffusion.cpp: {COMPUTE}",
                    "stable-diffusion.cpp: sd.cpp: something else went wrong"]


def test_a_wan_vae_failure_is_collapsed_too(debug_log):
    said, relay = _relay()
    for line in (GRAPH,
                 "execution_engine.cpp:510  - wan_vae compute failed: ggml_status_failed",
                 "hunyuan_video_vae graph allocation failed --- execution_engine.cpp:1030",
                 COMPUTE, RETRY):
        relay.line(line)
    relay.flush()
    assert said == [TILES]


def test_two_separate_decodes_each_get_the_first_message(debug_log):
    said, relay = _relay()
    for line in RECORDED + RECORDED:
        relay.line(line)
    relay.flush()
    assert said == [TILES, TILES]


def test_a_model_without_a_preview_projection_says_so_once(debug_log):
    said, relay = _relay()
    line = "diffusion_engine.cpp:2017 - No latent to RGB projection known for this model (dim = 32)"
    for _ in range(3):
        relay.line(line)
    assert said == [logrelay.NO_PREVIEW]


def test_a_second_retry_says_the_tiles_are_getting_smaller(debug_log):
    said, relay = _relay()
    for line in RECORDED:
        relay.line(line)
    relay.line(TILE_FAILED)
    relay.line("Reducing VAE tiles from 256x256 to 128x128 image pixels "
               "--- backend_fit.cpp:42")
    relay.line(RETRY)
    assert said == [TILES, "Still not enough VRAM; decoding in smaller tiles."]


@pytest.mark.parametrize("mode,words", [("temporal", "time slices"),
                                        ("spatial+temporal", "tiles and time slices")])
def test_temporal_retries_are_worded_for_what_they_do(debug_log, mode, words):
    said, relay = _relay()
    relay.line(f"backend_fit.cpp:47 - VAE ran out of memory; retrying with {mode} tiling")
    assert said == [f"Not enough VRAM to decode in one piece; decoding in {words}."]


def test_a_vae_encode_recovery_is_worded_for_encoding(debug_log):
    said, relay = _relay()
    for line in ("vae encode compute failed --- vae.hpp:328",
                 "VAE ran out of memory; retrying with spatial tiling --- backend_fit.cpp:47"):
        relay.line(line)
    relay.flush()
    assert said == ["Not enough VRAM to encode in one piece; encoding in tiles."]


def test_a_failure_after_the_recovery_still_shows_its_lines(debug_log):
    said, relay = _relay()
    for line in RECORDED:
        relay.line(line)
    relay.line(TILE_FAILED)
    relay.flush()
    assert said == [TILES, f"stable-diffusion.cpp: {TILE_FAILED}"]


def test_a_retry_that_changes_the_mode_is_not_announced_as_a_first_failure(debug_log):
    said, relay = _relay()
    relay.line("VAE ran out of memory; retrying with temporal tiling --- backend_fit.cpp:47")
    relay.line("VAE ran out of memory; retrying with spatial+temporal tiling "
               "--- backend_fit.cpp:47")
    assert said == ["Not enough VRAM to decode in one piece; decoding in time slices.",
                    "Still not enough VRAM; decoding in tiles and time slices."]


def test_a_decode_after_sampling_resumes_gets_the_first_message_again(debug_log):
    said, relay = _relay()
    relay.line("VAE ran out of memory; retrying with temporal tiling --- backend_fit.cpp:47")
    relay.sampling()
    relay.line("VAE ran out of memory; retrying with spatial+temporal tiling "
               "--- backend_fit.cpp:47")
    assert said == ["Not enough VRAM to decode in one piece; decoding in time slices.",
                    "Not enough VRAM to decode in one piece; decoding in tiles and time slices."]


SAMPLING_FAILED = ("diffusion compute failed: ggml_status_failed --- execution_engine.cpp:510")
SAMPLING_FAILED_2 = ("Diffusion model sampling failed --- diffusion_engine.cpp:2730 "
                     "failed after 5.72s")


@pytest.mark.parametrize("module", [image_native, video_native])
def test_a_cancel_does_not_print_the_workers_failure_lines(debug_log, module):
    said, cancelled = [], [False]
    relay = module._event_relay(said.append, None, lambda: cancelled[0])
    cancelled[0] = True
    relay(("log", 4, SAMPLING_FAILED))
    relay(("log", 4, SAMPLING_FAILED_2))
    relay.flush()
    assert said == []
    assert debug_log.lines == [f"sd.cpp: {SAMPLING_FAILED}", f"sd.cpp: {SAMPLING_FAILED_2}"]


@pytest.mark.parametrize("module", [image_native, video_native])
def test_the_same_failure_lines_are_shown_when_nothing_was_cancelled(debug_log, module):
    said = []
    relay = module._event_relay(said.append, None, lambda: False)
    relay(("log", 4, SAMPLING_FAILED))
    relay(("log", 4, SAMPLING_FAILED_2))
    relay.flush()
    assert said == [f"stable-diffusion.cpp: {SAMPLING_FAILED}",
                    f"stable-diffusion.cpp: {SAMPLING_FAILED_2}"]


def test_held_precursors_are_dropped_with_a_cancel(debug_log):
    said, cancelled = [], [False]
    relay = logrelay.RecoveredWarnings(said.append, lambda: cancelled[0])
    relay.line(GRAPH)
    cancelled[0] = True
    relay.flush()
    assert said == []


@pytest.mark.parametrize("module", [image_native, video_native])
def test_the_backend_relays_collapse_the_recovery_and_flush_on_end(debug_log, module):
    said = []
    relay = module._event_relay(said.append)
    relay(("progress", {"phase": "sampling", "step": 1, "steps": 2, "secs": 0.5}))
    for line in RECORDED:
        relay(("log", 3, line))
    assert [s for s in said if "stable-diffusion.cpp" in s] == []
    assert TILES in said
    relay(("log", 4, COMPUTE))
    relay.flush()
    assert said[-1] == f"stable-diffusion.cpp: {COMPUTE}"


@pytest.mark.parametrize("module", [image_native, video_native])
def test_the_backend_relays_hand_preview_frames_to_the_preview_callback(module):
    said, frames = [], []
    relay = module._event_relay(said.append, frames.append)
    frame = {"step": 4, "steps": 20, "png": b"x"}
    relay(("preview", frame))
    assert frames == [frame] and said == []


@pytest.mark.parametrize("module", [image_native, video_native])
def test_the_backend_relays_ignore_a_preview_nobody_asked_for(module):
    said = []
    module._event_relay(said.append)(("preview", {"step": 1, "steps": 2, "png": b"x"}))
    assert said == []


# --------------------------------------------------------------------------- #
#  worker preview                                                             #
# --------------------------------------------------------------------------- #

def test_preview_interval_gives_about_eight_previews_per_pass():
    assert _child.preview_interval(20) == 3
    assert _child.preview_interval(8) == 1
    assert _child.preview_interval(2) == 1
    assert _child.preview_interval(0) == 1
    assert _child.preview_interval(100) == 13


def test_preview_png_is_a_small_png_of_the_same_aspect():
    from PIL import Image
    data = bytes([10, 200, 30]) * (1024 * 512)
    png = _child.preview_png(1024, 512, 3, data)
    with Image.open(io.BytesIO(png)) as im:
        assert im.format == "PNG"
        assert im.size == (256, 128)
        assert im.getpixel((0, 0)) == (10, 200, 30)


def test_preview_png_does_not_enlarge_a_small_frame():
    from PIL import Image
    png = _child.preview_png(16, 16, 3, bytes(16 * 16 * 3))
    with Image.open(io.BytesIO(png)) as im:
        assert im.size == (16, 16)


def test_preview_png_refuses_a_channel_count_it_cannot_show():
    with pytest.raises(ValueError):
        _child.preview_png(4, 4, 2, bytes(32))


@pytest.fixture
def worker_state(monkeypatch):
    """The worker's state for a generation that asked for previews, with a fake
    library, and the progress callback of ``_make_callbacks`` over a queue."""
    lib = FakeSdLib()
    for name, value in (("lib", lib), ("ctx", 1234), ("generating", True), ("previewing", True),
                        ("preview_failed", False), ("sampled", False), ("upscaling", False),
                        ("last_progress", 0.0), ("redact", ()), ("paths", ()),
                        ("progress_cb", None), ("budgeted", False), ("last_errors", []),
                        ("header_facts", {}), ("ctx_fields", {}), ("compute_names", ()),
                        ("flash_auto_by_name", {})):
        monkeypatch.setattr(_child._State, name, value)
    q = queue.Queue()
    _log, progress = _child._make_callbacks(q)
    return lib, q, progress


def _previews(q):
    out = []
    while not q.empty():
        out.append(q.get_nowait())
    return [m for m in out if m[0] == "preview"], [m for m in out if m[0] == "progress"]


def test_a_sampling_event_with_a_denoised_frame_queues_a_png_with_the_step(worker_state):
    from PIL import Image
    lib, q, progress = worker_state
    event, keep = progress_event("sampling", 6, 20, frames=[lib.new_image(64, 48, 3, 77)])
    progress(event, None)
    previews, progress_events = _previews(q)
    (kind, info), = previews
    assert (info["step"], info["steps"], info["width"], info["height"]) == (6, 20, 64, 48)
    with Image.open(io.BytesIO(info["png"])) as im:
        assert im.size == (64, 48) and im.getpixel((1, 1)) == (77, 77, 77)
    assert progress_events == [("progress", {"phase": "sampling", "step": 6, "steps": 20,
                                             "secs": 0.25})]
    del keep


def test_a_video_preview_shows_the_middle_frame(worker_state):
    from PIL import Image
    lib, q, progress = worker_state
    frames = [lib.new_image(8, 8, 3, fill) for fill in (10, 20, 30)]
    event, keep = progress_event("sampling", 3, 3, frames=frames)
    progress(event, None)
    (_kind, info), = _previews(q)[0]
    with Image.open(io.BytesIO(info["png"])) as im:
        assert im.getpixel((0, 0)) == (20, 20, 20)
    del keep


def test_a_second_order_sampler_preview_reports_a_positive_step(worker_state):
    lib, q, progress = worker_state
    event, keep = progress_event("sampling", -3, 20, frames=[lib.new_image(8, 8, 3)])
    progress(event, None)
    assert _previews(q)[0][0][1]["step"] == 3
    del keep


def test_a_sampling_event_without_frames_queues_progress_only(worker_state):
    _lib, q, progress = worker_state
    event, keep = progress_event("sampling", 1, 20)
    progress(event, None)
    previews, progress_events = _previews(q)
    assert previews == [] and len(progress_events) == 1
    del keep


@pytest.mark.parametrize("state", [{"generating": False}, {"previewing": False}])
def test_no_preview_is_queued_unless_a_generation_armed_one(worker_state, monkeypatch, state):
    lib, q, progress = worker_state
    for name, value in state.items():
        monkeypatch.setattr(_child._State, name, value)
    event, keep = progress_event("sampling", 1, 20, frames=[lib.new_image(8, 8, 3)])
    progress(event, None)
    previews, progress_events = _previews(q)
    assert previews == [] and len(progress_events) == 1
    del keep


def test_a_preview_that_cannot_be_made_is_logged_once_and_never_raises(worker_state,
                                                                       monkeypatch):
    warnings = []

    class _Log:
        def warning(self, fmt, *args):
            warnings.append(fmt % args)

    monkeypatch.setattr("localm.debuglog.logger", _Log())
    lib, q, progress = worker_state
    bad = lib.new_image(8, 8, 2)
    for step in (1, 2):
        event, keep = progress_event("sampling", step, 20, frames=[bad])
        progress(event, None)
    previews, progress_events = _previews(q)
    assert previews == [] and len(progress_events) >= 1
    assert len(warnings) == 1 and "live preview" in warnings[0]
    del keep


def test_a_frame_the_library_does_not_hold_as_an_image_is_skipped_quietly(worker_state):
    lib, q, progress = worker_state
    event, keep = progress_event("sampling", 1, 20, frames=[lib.new_tensor(
        b.SD_TENSOR_F32, (3, 4, 2), bytes(96))])
    progress(event, None)
    assert _previews(q)[0] == []
    del keep


class _TypedLib:
    """A library whose progress registration converts its arguments the way the
    real one does, and records the options it was given."""

    def __init__(self):
        self.seen = []
        proto = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, b.SD_PROGRESS_CB, ctypes.c_void_p,
                                 ctypes.POINTER(b.sd_progress_options_t))

        def register(ctx, cb, data, opts):
            preview = opts.contents.preview
            self.seen.append((ctx, bool(cb), preview.mode, preview.interval, preview.denoised,
                              preview.noisy, opts.contents.console_progress))
            return b.SD_STATUS_OK

        self.sd_ctx_set_progress_callback = proto(register)


def test_the_progress_registration_converts_through_the_ffi_prototype(monkeypatch):
    lib = _TypedLib()
    monkeypatch.setattr(_child._State, "progress_cb", b.SD_PROGRESS_CB(lambda *a: None))
    assert _child._arm_preview(lib, 55, {"preview": True}, 20) is True
    _child._disarm_preview(lib, 55)
    assert lib.seen == [(55, True, b"proj", 3, True, False, False),
                        (55, True, None, 0, False, False, False)]


def test_arming_the_preview_asks_the_library_for_projection_frames(monkeypatch):
    monkeypatch.setattr(_child._State, "progress_cb", object())
    monkeypatch.setattr(_child._State, "previewing", False)
    lib = FakeSdLib()
    assert _child._arm_preview(lib, 7, {"preview": True}, 20) is True
    assert lib.progress_registrations[-1]["preview"] == "proj"
    assert lib.progress_registrations[-1]["interval"] == 3
    assert lib.progress_registrations[-1]["denoised"] is True
    assert _child._State.previewing is True
    _child._disarm_preview(lib, 7)
    assert lib.progress_registrations[-1]["preview"] is None
    assert _child._State.previewing is False


def test_a_request_without_preview_leaves_the_library_alone(monkeypatch):
    monkeypatch.setattr(_child._State, "progress_cb", object())
    lib = FakeSdLib()
    assert _child._arm_preview(lib, 7, {"preview": False}, 20) is False
    assert _child._arm_preview(lib, 7, {}, 20) is False
    assert lib.progress_registrations == []


def test_no_preview_is_armed_before_the_progress_callback_exists(monkeypatch):
    monkeypatch.setattr(_child._State, "progress_cb", None)
    lib = FakeSdLib()
    assert _child._arm_preview(lib, 7, {"preview": True}, 20) is False
    assert lib.progress_registrations == []


def test_a_refused_progress_registration_is_logged_and_arms_nothing(monkeypatch):
    warnings = []

    class _Log:
        def warning(self, fmt, *args):
            warnings.append(fmt % args)

    class _Refusing(FakeSdLib):
        def sd_ctx_set_progress_callback(self, *args):
            self.error = "progress is busy"
            return b.SD_STATUS_BUSY

    monkeypatch.setattr("localm.debuglog.logger", _Log())
    monkeypatch.setattr(_child._State, "progress_cb", object())
    assert _child._arm_preview(_Refusing(), 7, {"preview": True}, 20) is False
    assert len(warnings) == 1 and "progress is busy" in warnings[0]
    assert _child._State.previewing is False


@pytest.fixture
def generating(monkeypatch):
    """A worker holding a fake library with the real callbacks wired, and the
    queue its events go to."""
    def make(lib):
        for name, value in (("lib", lib), ("ctx", 1234), ("generating", False),
                            ("previewing", False), ("sampled", False), ("upscaling", False),
                            ("last_progress", 0.0), ("redact", ()), ("paths", ()),
                            ("budgeted", False), ("last_errors", []), ("header_facts", {}),
                            ("preview_failed", False), ("ctx_fields", {}),
                            ("compute_names", ()), ("flash_auto_by_name", {})):
            monkeypatch.setattr(_child._State, name, value)
        q = queue.Queue()
        _log, progress = _child._make_callbacks(q)
        monkeypatch.setattr(_child._State, "progress_cb", progress)
        _child._register_progress(lib, 1234)
        return q
    return make


SAMPLING = [("sampling", n, 8) for n in range(1, 9)]


@pytest.mark.parametrize("runner_name,payload", [
    ("_do_generate_image", {"prompt": "p", "width": 64, "height": 64, "steps": 8}),
    ("_do_generate_video", {"prompt": "p", "width": 64, "height": 64, "video_frames": 5,
                           "steps": 8}),
])
def test_a_generation_arms_the_preview_before_and_disarms_it_after(generating, runner_name,
                                                                   payload):
    armed = []
    lib = FakeSdLib(events=SAMPLING, images=((8, 4, 3, 1),),
                    on_generate=lambda: armed.append(list(lib.progress_registrations)))
    q = generating(lib)
    status, _out = getattr(_child, runner_name)({**payload, "preview": True}, threading.Event())
    assert status == "ok"
    assert [r["preview"] for r in armed[0]] == [None, "proj"]
    assert [r["preview"] for r in lib.progress_registrations] == [None, "proj", None]
    assert lib.progress_registrations[1]["interval"] == 1
    previews, progress = _previews(q)
    assert [m[1]["step"] for m in previews] == list(range(1, 9))
    assert all(m[1]["png"].startswith(b"\x89PNG") for m in previews)
    assert progress[-1][1] == {"phase": "sampling", "step": 8, "steps": 8, "secs": 0.25}
    assert _child._State.previewing is False


def test_a_generation_that_did_not_ask_for_previews_never_touches_them(generating):
    lib = FakeSdLib(events=SAMPLING)
    q = generating(lib)
    _child._do_generate_image({"prompt": "p", "width": 64, "height": 64, "steps": 8},
                              threading.Event())
    assert [r["preview"] for r in lib.progress_registrations] == [None]
    previews, progress = _previews(q)
    assert previews == [] and progress


def test_the_preview_is_disarmed_when_the_generation_fails(generating):
    lib = FakeSdLib(events=SAMPLING, status=b.SD_STATUS_GENERATION_FAILED, null_result=True)
    generating(lib)
    with pytest.raises(RuntimeError):
        _child._do_generate_image({"prompt": "p", "width": 64, "height": 64, "steps": 8,
                                   "preview": True}, threading.Event())
    assert [r["preview"] for r in lib.progress_registrations] == [None, "proj", None]


def test_the_progress_callback_signature_matches_the_pinned_header():
    assert b.SD_PROGRESS_CB._argtypes_ == (ctypes.POINTER(b.sd_generation_progress_t),
                                           ctypes.c_void_p)
    assert (b.PREVIEW_NONE, b.PREVIEW_PROJ) == (None, b"proj")


# --------------------------------------------------------------------------- #
#  runner                                                                     #
# --------------------------------------------------------------------------- #

class _AliveProc:
    def is_alive(self):
        return True


def test_the_runner_relays_preview_events_and_returns_the_final_reply():
    runner = SdRunner()
    runner._proc = _AliveProc()
    runner._resp_q = queue.Queue()
    runner._cancel = threading.Event()
    frame = {"step": 3, "steps": 20, "png": b"p"}
    runner._resp_q.put(("preview", frame))
    runner._resp_q.put(("log", 3, "w"))
    runner._resp_q.put(("ok", {"seed": 1}))
    events = []
    assert runner._wait("generate_image", 5.0, on_event=events.append) == {"seed": 1}
    assert events == [("preview", frame), ("log", 3, "w")]


# --------------------------------------------------------------------------- #
#  component picker order                                                     #
# --------------------------------------------------------------------------- #

def _cand(name, kind, family=None, **detail):
    return pairing.Candidate(name, Path(f"/models/{name}.safetensors"),
                             families.FileInfo(kind, family, detail), "vae")


@pytest.fixture
def vaes():
    return [
        _cand("a-sdxl-vae", "vae", "sdxl", vae_dims="2d", latent=4),
        _cand("wan_2.1_vae", "vae", "wan2.1", vae_dims="3d", latent=16),
        _cand("flux-ae", "vae", "flux", vae_dims="2d", latent=16),
        _cand("ae", "vae", "flux", vae_dims="2d", latent=16),
    ]


def test_fitting_components_come_first_and_the_rest_are_marked(vaes):
    slot = pairing.native_options("image", vaes, {}, family="flux")["slots"]["vae"]
    assert [(o["name"], o["fits"]) for o in slot] == [
        ("ae", True), ("flux-ae", True), ("a-sdxl-vae", False), ("wan_2.1_vae", False)]


def test_without_a_known_family_every_component_is_listed_unmarked(vaes):
    for family in (None, "no-such-family"):
        slot = pairing.native_options("image", vaes, {}, family=family)["slots"]["vae"]
        assert [o["name"] for o in slot] == [c.name for c in vaes]
        assert all("fits" not in o for o in slot)


def test_the_wan22_small_variant_takes_its_own_vae():
    cands = [_cand("vae16", "vae", "wan2.1", vae_dims="3d", latent=16),
             _cand("vae48", "vae", "wan2.2", vae_dims="3d", latent=48)]
    slot = pairing.native_options("video", cands, {}, family="wan2.2", variant="5b")["slots"]["vae"]
    assert [(o["name"], o["fits"]) for o in slot] == [("vae48", True), ("vae16", False)]


@pytest.mark.parametrize("debug", [True, False])
def test_library_lines_below_warn_go_to_the_debug_log_redacted(monkeypatch, tmp_path, debug):
    from localm.debuglog import logger
    from localm.media.sdcpp import _binding as b
    monkeypatch.setenv("LOCALM_DEBUG", str(tmp_path / "debug.log") if debug else "")
    monkeypatch.setattr(_child._State, "redact", ("a secret prompt",))
    seen = []
    monkeypatch.setattr(logger, "debug", lambda fmt, *a: seen.append(fmt % a))
    q = queue.Queue()
    log_cb, _progress = _child._make_callbacks(q)
    log_cb(b.SD_LOG_VERBOSE, b"switching from high noise model at step 3 --- request.cpp:474",
           None)
    log_cb(b.SD_LOG_INFO, b"prompt 'a secret prompt' encoded --- x.cpp:1", None)
    if debug:
        assert seen == ["sd.cpp: switching from high noise model at step 3 --- request.cpp:474",
                        "sd.cpp: prompt '<prompt>' encoded --- x.cpp:1"]
    else:
        assert seen == []
    assert q.empty()
