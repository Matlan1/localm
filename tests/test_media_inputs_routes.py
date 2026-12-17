# SPDX-License-Identifier: AGPL-3.0-or-later
"""The media routes' workflow inputs: the comfy-inputs routes and the request
parsing of end_image, images and workflow_inputs."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from localm import config as cfg
from localm import media_workflows as mw
from localm.media import comfy_client, request_inputs
from localm.plugins import media_inputs

FLF = Path(__file__).parent / "fixtures" / "comfy" / "wan22_flf_api.json"


@pytest.fixture
def home(tmp_path, monkeypatch):
    h = tmp_path / "home"
    h.mkdir()
    monkeypatch.setenv("LOCALM_HOME", str(h))
    monkeypatch.setattr(cfg, "HOME_DIR", h)
    monkeypatch.setattr(cfg, "CONFIG_FILE", h / "config.json")
    monkeypatch.setattr(cfg, "REGISTRY_FILE", h / "registry.json")
    monkeypatch.setattr(mw, "_media_locks", {})
    return h


def _client(monkeypatch, *, owner, info=None, workflow=None):
    mw.save_workflow("video", "flf.json",
                     json.dumps(workflow).encode() if workflow else FLF.read_bytes())
    mw.select_workflow("video", "flf.json")
    monkeypatch.setattr(comfy_client, "comfy_object_info", lambda url, **k: info)
    backend = SimpleNamespace(settings=lambda c: {"api_url": "http://127.0.0.1:1"})
    host = SimpleNamespace(caller_is_owner=lambda request: owner)
    app = FastAPI()
    app.include_router(media_inputs.make_inputs_router("video", "video", backend, host))
    return TestClient(app)


def test_comfy_inputs_lists_the_active_workflow_loaders(home, monkeypatch):
    r = _client(monkeypatch, owner=False).get("/api/video/comfy-inputs")
    assert r.status_code == 200, r.text
    data = r.json()
    assert data["workflow"] == "flf.json" and data["reachable"] is False
    assert [m["title"] for m in data["media_inputs"]] == ["Start image", "End image"]
    assert data["roles"] == {"start_image": True, "end_image": True}
    assert data["fields"] is None


def test_live_0_answers_from_the_workflow_file_without_asking_comfyui(home, monkeypatch):
    client = _client(monkeypatch, owner=True)
    asked = []
    monkeypatch.setattr(comfy_client, "comfy_object_info",
                        lambda url, **k: asked.append(url))
    data = client.get("/api/video/comfy-inputs?live=0").json()
    assert asked == []
    assert [m["title"] for m in data["media_inputs"]] == ["Start image", "End image"]
    assert data["roles"] == {"start_image": True, "end_image": True}
    assert data["fields"] is None and data["reachable"] is False
    assert client.get("/api/video/comfy-inputs").json()["revision"] == data["revision"]
    assert asked == ["http://127.0.0.1:1"]


def test_shown_fields_put_round_trips_and_checks_keys(home, monkeypatch):
    info = {"ModelSamplingSD3": {"input": {"required": {"model": ["MODEL"], "shift": ["FLOAT", {"min": 0}]}},
                                 "output": ["MODEL"], "output_name": ["MODEL"], "output_node": False},
            "SaveVideo": {"input": {"required": {"video": ["VIDEO"]}}, "output": [], "output_node": True}}
    client = _client(monkeypatch, owner=True, info=info)
    r = client.put("/api/video/comfy-inputs/shown", json={"keys": ["6.shift"]})
    assert r.status_code == 200, r.text
    assert client.get("/api/video/comfy-inputs").json()["shown"] == ["6.shift"]
    bad = client.put("/api/video/comfy-inputs/shown", json={"keys": ["99.nope"]})
    assert bad.status_code == 400 and "99.nope" in bad.text


def test_confined_files_and_shapes(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(request_inputs.media_paths, "confined_input_image",
                        lambda raw, may_use: calls.append(raw) or Path(raw))
    files = request_inputs.confined_files({"Style": "a.png"}, {"end_image": "e.png", "x": None}, None)
    assert files == {"Style": Path("a.png"), "end_image": Path("e.png")}
    assert calls == ["a.png", "e.png"]
    for images, named in (({"end_image": "a"}, {"end_image": "b"}), ({"": "a"}, {}),
                          ({f"k{i}": "a" for i in range(9)}, {})):
        with pytest.raises(HTTPException) as exc:
            request_inputs.confined_files(images, named, None)
        assert exc.value.status_code == 400
    with pytest.raises(HTTPException):
        request_inputs.check_workflow_inputs({"1": "not a dict"})
    assert request_inputs.check_workflow_inputs({}) is None


def test_native_backend_refuses_workflow_inputs_by_name():
    assert request_inputs.native_refusal(files={}, workflow_inputs=None) is None
    msg = request_inputs.native_refusal(files={"end_image": Path("e")}, workflow_inputs=None)
    assert "end image" in msg
    assert "Workflow fields" in request_inputs.native_refusal(files={}, workflow_inputs={"1": {"a": 1}})
    assert json.dumps(msg)


def _labelled():
    """The FLF workflow and ComfyUI's node list for it, with an owner-only text
    input (6.label) beside the numeric 6.shift."""
    wf = json.loads(FLF.read_text(encoding="utf-8"))
    wf["6"]["inputs"]["label"] = ""
    info = json.loads((FLF.parent / "wan22_flf_object_info.json").read_text(encoding="utf-8"))
    info["ModelSamplingSD3"]["input"]["required"]["label"] = ["STRING", {}]
    return wf, info


def test_a_non_owner_save_keeps_the_owners_hidden_fields(home, monkeypatch):
    wf, info = _labelled()
    owner = _client(monkeypatch, owner=True, info=info, workflow=wf)
    assert owner.put("/api/video/comfy-inputs/shown",
                     json={"keys": ["6.label", "6.shift"]}).status_code == 200
    guest = _client(monkeypatch, owner=False, info=info, workflow=wf)
    r = guest.put("/api/video/comfy-inputs/shown", json={"keys": ["7.shift"]})
    assert r.status_code == 200, r.text
    assert r.json()["shown"] == ["7.shift"]
    assert mw.read_shown_fields("video", "flf.json") == ["7.shift", "6.label"]
    denied = guest.put("/api/video/comfy-inputs/shown", json={"keys": ["6.label"]})
    assert denied.status_code == 400


def test_shown_fields_are_not_saved_unchecked_when_comfyui_is_down(home, monkeypatch):
    client = _client(monkeypatch, owner=True, info=None)
    r = client.put("/api/video/comfy-inputs/shown", json={"keys": ["99.anything"]})
    assert r.status_code == 503, r.text
    assert mw.read_shown_fields("video", "flf.json") == []
