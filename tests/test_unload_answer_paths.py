"""The answers that name the coder session using a model give its folder whole to
the owner only."""

from __future__ import annotations

import asyncio
import json

import pytest
from fastapi.testclient import TestClient

import localm.config as cfg
from localm import auth
from localm.inference import http_server as hs
from localm.plugins.engine import PluginManager
from localm.plugins.gui.web import attach_gui

OWNER = "owner-key-answer-paths-0123456789"


class Engine:
    loaded = True
    active_requests = 1
    display_name = "m"

    def unload(self):
        self.loaded = False


@pytest.fixture
def busy(tmp_path, monkeypatch, close_coder_sessions):
    """A server where a coder session of the owner is busy with model ``m``."""
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("LOCALM_HOME", str(home))
    for name, value in (("HOME_DIR", home), ("CONFIG_FILE", home / "config.json"),
                        ("REGISTRY_FILE", home / "registry.json"), ("MODELS_DIR", home / "models")):
        monkeypatch.setattr(cfg, name, value)
    monkeypatch.delenv("LOCALM_API_KEY", raising=False)
    root = tmp_path / "above-the-project" / "proj"
    root.mkdir(parents=True)
    (home / "m.gguf").write_bytes(b"GGUF")
    cfg.save_registry({"m": {"path": str(home / "m.gguf"), "model_type": "llm"}})
    auth.set_api_key(OWNER)
    shared = auth.create_key("shared", ["coder", "models:write"])["key"]
    app = hs.create_app(None)
    PluginManager(app, external_root=tmp_path / "none").install("coder")

    async def switch_model(name, **kwargs):
        return {"status": "confirm_required", "model": name, "detail": hs._in_use_description(name, hs._engines["m"])}

    attach_gui(app, self_url="http://127.0.0.1:9/v1", switch_model=switch_model, active_model=lambda: "m")
    app.state.root_dir = str(root)
    real_wait = hs._wait_for_pin_clear
    monkeypatch.setattr(hs, "_wait_for_pin_clear",
                        lambda engine, **kw: real_wait(engine, timeout=0.05, poll_interval=0.01))
    with TestClient(app) as client:
        made = client.post("/api/coder/sessions", headers={"Authorization": f"Bearer {OWNER}"}, json={"cwd": str(root)})
        live = app.state.coder_sessions.get(made.json()["id"])
        live.busy, live.model = True, "m"
        monkeypatch.setattr(hs, "_coder_session_manager", app.state.coder_sessions)   # as mount_gui_surface sets it
        for name, value in (("_engines", {"m": Engine()}), ("_engines_lru", ["m"]),
                            ("_inference_sems", {"m": asyncio.Semaphore(1)}), ("_active_model_name", "m")):
            monkeypatch.setattr(hs, name, value)
        monkeypatch.setattr(hs, "_engine", hs._engines["m"])
        yield client, shared, json.dumps(str(root.resolve()))[1:-1]


ROUTES = [("/v1/models/unload?model=m", None), ("/v1/models/unload?media=false", None),
          ("/api/models/unload", {"model": "m"}), ("/api/models/unload", {}),
          ("/api/models/load", {"model": "m"})]


@pytest.mark.parametrize("url, body", ROUTES)
def test_only_the_owner_is_told_the_whole_folder(busy, url, body):
    client, shared, root = busy
    for key, whole in ((shared, False), (OWNER, True)):
        said = client.post(url, headers={"Authorization": f"Bearer {key}"}, json=body)
        assert said.status_code == 200, said.text
        assert "a coder session in" in said.text, said.text
        assert (root in said.text) is whole, said.text
