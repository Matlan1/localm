# SPDX-License-Identifier: AGPL-3.0-or-later
"""The /api/video, /api/imagine and /api/music handlers hand end_image, images,
workflow_inputs and the caller's owner status to a ComfyUI backend's generate."""

import asyncio
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from fastapi import HTTPException

from localm.media import paths as media_paths
from localm.plugins.builtin.image import plug as image_plug
from localm.plugins.builtin.music import plug as music_plug
from localm.plugins.builtin.video import plug as video_plug


class _Job:
    cancel_requested = False

    def __init__(self):
        self.lines = []
        self.result = None

    def push(self, ev):
        self.lines.append(ev)

    def progress(self, **k):
        pass

    def mark_outcome(self, status):
        pass

    def cancel(self):
        pass


def _drive(monkeypatch, plug, handler, req, *, owner, tmp_path):
    """Run *handler* for *req* as a caller whose owner status is *owner*, run the
    job it starts, and return the kwargs the backend's generate received."""
    s = {"reload_after": False, "warning": "", "api_url": "http://127.0.0.1:8188"}
    monkeypatch.setattr(media_paths, "check_input_image", lambda raw, may_use=None: Path(raw))
    monkeypatch.setattr(plug, "_host", SimpleNamespace(caller_is_owner=lambda request: owner))
    monkeypatch.setattr(plug._backend, "settings", lambda cfg: s)
    monkeypatch.setattr(plug._backend, "supports", lambda s, name: False)
    if hasattr(plug._backend, "prepare_for_job"):
        monkeypatch.setattr(plug._backend, "prepare_for_job", lambda s, cfg: s)
    monkeypatch.setattr(plug._backend, "ensure_available",
                        lambda s, on_progress=None: (True, "up"))
    monkeypatch.setattr("localm.vram.decide_media_swap", lambda s: False)
    out = tmp_path / "out.bin"
    monkeypatch.setattr(plug.gallery, "job_output_path", lambda job, kind, name, keep: out)
    seen = {}

    def generate(s, prompt, out_path, **k):
        seen.update(k)
        return False, "stopped by the test"
    monkeypatch.setattr(plug._backend, "generate", generate)
    captured = {}

    class _Jobs:
        def start_fn(self, kind, fn, result_path=None, owner=None, label=None):
            captured["fn"] = fn
            return MagicMock(id="job1")

    request = MagicMock()
    request.app.state.jobs = _Jobs()
    request.app.state.self_url = "http://127.0.0.1:8642/v1"
    request.app.state.instance_token = None
    request.headers = {}
    request.cookies = {}
    asyncio.run(handler(req, request))
    captured["fn"](_Job())
    assert seen, "the backend's generate was not called"
    return seen


@pytest.mark.parametrize("owner", [False, True])
def test_video_route_passes_end_image_inputs_fields_and_owner(monkeypatch, tmp_path, owner):
    req = video_plug.VideoRequest(prompt="p", input_image="s.png", end_image="e.png",
                                  images={"Style": "st.png"},
                                  workflow_inputs={"6": {"shift": 7.5}})
    seen = _drive(monkeypatch, video_plug, video_plug.video, req, owner=owner, tmp_path=tmp_path)
    assert seen["owner"] is owner
    assert seen["images"] == {"Style": Path("st.png"), "end_image": Path("e.png")}
    assert seen["workflow_inputs"] == {"6": {"shift": 7.5}}
    assert seen["input_image"] == Path("s.png")


@pytest.mark.parametrize("owner", [False, True])
def test_image_route_passes_inputs_fields_and_owner(monkeypatch, tmp_path, owner):
    req = image_plug.ImagineRequest(prompt="p", images={"Mask": "m.png"},
                                    workflow_inputs={"3": {"denoise": 0.5}})
    seen = _drive(monkeypatch, image_plug, image_plug.imagine, req, owner=owner,
                  tmp_path=tmp_path)
    assert seen["owner"] is owner
    assert seen["images"] == {"Mask": Path("m.png")}
    assert seen["workflow_inputs"] == {"3": {"denoise": 0.5}}


@pytest.mark.parametrize("owner", [False, True])
def test_music_route_passes_inputs_fields_and_owner(monkeypatch, tmp_path, owner):
    req = music_plug.MusicRequest(tags="t", reference_audio="r.wav",
                                  workflow_inputs={"5": {"seconds": 30}})
    seen = _drive(monkeypatch, music_plug, music_plug.music, req, owner=owner,
                  tmp_path=tmp_path)
    assert seen["owner"] is owner
    assert seen["images"] == {"reference_audio": Path("r.wav")}
    assert seen["workflow_inputs"] == {"5": {"seconds": 30}}


def test_music_reference_audio_given_twice_is_refused(monkeypatch, tmp_path):
    req = music_plug.MusicRequest(tags="t", reference_audio="r.wav",
                                  images={"reference_audio": "other.wav"})
    with pytest.raises(HTTPException) as exc:
        _drive(monkeypatch, music_plug, music_plug.music, req, owner=True, tmp_path=tmp_path)
    assert exc.value.status_code == 400 and "reference_audio" in exc.value.detail
