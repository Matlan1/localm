"""The worker maps the library's progress stages to the phases a job log shows. An
image-to-image job runs the library's trimmed schedule and reports its own step
count, which the worker passes on unchanged, and the sidecar gets the steps that
ran."""

from __future__ import annotations

import queue

import pytest

from localm.media.sdcpp import _child
from localm.plugins.builtin.image.backends import native as image_native
from tests._sdcpp_fake import progress_event


@pytest.fixture
def progress_cb(monkeypatch):
    for name, value in (("sampled", False), ("upscaling", False), ("last_progress", 0.0),
                        ("generating", False), ("previewing", False), ("vae_phase", None)):
        monkeypatch.setattr(_child._State, name, value)
    q: queue.Queue = queue.Queue()
    _log, progress = _child._make_callbacks(q)

    def send(stage, completed, total, **kw):
        event, keep = progress_event(stage, completed, total, **kw)
        progress(event, None)
        del keep

    def drain():
        out = []
        while not q.empty():
            out.append(q.get_nowait())
        return out

    return send, drain


@pytest.mark.parametrize("stage,vae,phase", [
    ("vae_decode", None, "decoding"),
    ("audio_decode", None, "decoding"),
    ("vae_encode", None, "encoding"),
    ("tiling", "encoding", "encoding"),
    ("tiling", "decoding", "decoding"),
    ("preparing", None, None),
])
def test_the_vae_stages_name_their_phase_and_the_tiles_follow_them(monkeypatch, stage, vae,
                                                                    phase):
    monkeypatch.setattr(_child._State, "sampled", True)
    monkeypatch.setattr(_child._State, "upscaling", False)
    monkeypatch.setattr(_child._State, "vae_phase", vae)
    assert _child.progress_phase(stage) == phase


def test_a_hires_pass_reencode_after_sampling_is_encoding_and_its_tiles_too(monkeypatch):
    monkeypatch.setattr(_child._State, "upscaling", False)
    monkeypatch.setattr(_child._State, "sampled", True)
    monkeypatch.setattr(_child._State, "vae_phase", None)
    phases = [_child.progress_phase(s) for s in ("vae_decode", "tiling", "vae_encode", "tiling")]
    assert phases == ["decoding", "decoding", "encoding", "encoding"]


@pytest.mark.parametrize("stage,sampled,upscaling,phase", [
    ("sampling", False, False, "sampling"),
    ("loading", False, False, "loading"),
    ("loading", True, False, "loading"),
    ("tiling", False, False, "encoding"),
    ("tiling", True, False, "decoding"),
    ("tiling", False, True, "upscaling"),
    ("tiling", True, True, "upscaling"),
    ("executing", True, False, None),
    ("", False, False, None),
])
def test_a_library_stage_maps_to_the_phase_the_job_log_shows(monkeypatch, stage, sampled,
                                                             upscaling, phase):
    monkeypatch.setattr(_child._State, "sampled", sampled)
    monkeypatch.setattr(_child._State, "upscaling", upscaling)
    monkeypatch.setattr(_child._State, "vae_phase", None)
    assert _child.progress_phase(stage) == phase


def test_a_trimmed_schedule_reports_the_librarys_own_step_count(progress_cb):
    send, drain = progress_cb
    send("sampling", 1, 7)
    (kind, info), = drain()
    assert kind == "progress" and info["phase"] == "sampling" and info["steps"] == 7
    assert info["step"] == 1 and info["secs"] == 0.25


def test_a_tiling_before_sampling_is_an_encode_and_after_it_a_decode(progress_cb):
    send, drain = progress_cb
    send("tiling", 1, 4)
    send("sampling", 2, 2)
    send("tiling", 4, 4)
    phases = [m[1]["phase"] for m in drain()]
    assert phases == ["encoding", "sampling", "decoding"]


def test_a_stage_the_worker_does_not_report_queues_nothing(progress_cb):
    send, drain = progress_cb
    send("executing", 1, 10)
    assert drain() == []


def test_the_first_sampling_event_is_never_rate_limited(progress_cb):
    send, drain = progress_cb
    send("loading", 219, 219)
    send("sampling", 0, 2)
    send("sampling", 1, 2)
    events = drain()
    assert [(m[1]["phase"], m[1]["step"]) for m in events] == [
        ("loading", 219), ("sampling", 0), ("sampling", 1)]


def test_a_burst_of_middle_steps_is_rate_limited_but_the_last_step_is_not(progress_cb):
    send, drain = progress_cb
    send("sampling", 1, 5)
    for step in (2, 3, 4):
        send("sampling", step, 5)
    send("sampling", 5, 5)
    steps = [m[1]["step"] for m in drain()]
    assert steps == [1, 5]


def test_the_relay_hands_the_sidecar_the_steps_that_ran():
    said: list[str] = []
    relay = image_native._event_relay(said.append)
    relay(("progress", {"phase": "sampling", "step": 1, "steps": 6, "secs": 0.5}))
    relay(("progress", {"phase": "sampling", "step": 2, "steps": 6, "secs": 0.5}))
    assert said == ["Step 1/6 (0.50 s/step)", "Step 2/6 (0.50 s/step)"]
    assert relay.take_sampled_steps() == 6
    assert relay.take_sampled_steps() is None
