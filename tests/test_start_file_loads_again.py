# SPDX-License-Identifier: AGPL-3.0-or-later
"""A server started with a model file that is not in the model list loads that file again
after it was unloaded or replaced, while the list has other models."""
from __future__ import annotations

import asyncio
import json

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from localm.inference import http_server as hs
from localm.inference.engine import Engine
from tests.conftest import probe_double
from tests.test_chat_reload_after_eviction import FakeEngine


class StartEngine(FakeEngine):
    """Stands in for the model backend; ``anew`` is what the server builds again."""
    built: list = []

    def __init__(self, name, path, mmproj=None):
        super().__init__(name)
        self.model_path, self.mmproj = str(path), mmproj
        self.unloading = False
        type(self).built.append(self)

    def anew(self):
        return StartEngine(self.display_name, self.model_path, self.mmproj)


@pytest.fixture
def server(monkeypatch, tmp_path):
    StartEngine.built = []
    loose = tmp_path / "loose.gguf"
    loose.write_bytes(b"x" * 10)
    listed = tmp_path / "listed.gguf"
    listed.write_bytes(b"x" * 10)
    registry = {"listed": {"path": str(listed), "source": "local"}}

    def factory(name):
        if name not in registry:
            raise ValueError(f"Model not found: {name}")
        engine = FakeEngine(name)
        engine.model_path = registry[name]["path"]
        return engine

    monkeypatch.setattr("localm.config.load_registry", lambda: registry)
    monkeypatch.setattr("localm.model_manager.load_registry", lambda: registry)
    monkeypatch.setattr("localm.discover.vram_info", probe_double(
        {"free": 10 * 1024 ** 3, "total": 16 * 1024 ** 3}))
    monkeypatch.setattr(hs, "_engine_factory", factory)
    monkeypatch.setattr(hs, "_start_file_engine", None)
    start = StartEngine("loose", loose, mmproj="eyes.gguf")
    start.load()
    client = TestClient(hs.create_app(start))
    yield client, registry, loose
    hs._init_engine_state(None)


def _ask(client, model):
    return client.post("/v1/chat/completions", json={
        "model": model, "messages": [{"role": "user", "content": "hi"}]})


def _said(r):
    assert r.status_code == 200, r.text
    return r.json()["choices"][0]["message"]["content"]


@pytest.mark.parametrize("asked", ["localm", "loose"])
def test_an_unloaded_start_file_answers_again(server, asked):
    client, _registry, _loose = server
    assert _said(_ask(client, asked)) == "Hello from loose"
    asyncio.run(hs.unload_all_models())
    assert not hs._engines["loose"].loaded
    assert _said(_ask(client, asked)) == "Hello from loose"
    assert hs._active_model_name == "loose" and "loose" not in hs._registered_seen


def test_a_start_file_replaced_by_a_listed_model_answers_again(server):
    client, _registry, _loose = server
    hs._switch_detach_victim("loose", hs._engines["loose"], activate=True)
    assert _said(_ask(client, "listed")) == "Hello from listed"
    assert _said(_ask(client, "loose")) == "Hello from loose"
    first, again = StartEngine.built
    assert hs._engines["loose"] is again is not first and again.mmproj == "eyes.gguf"
    assert hs._model_file_size("loose") == 10


def test_a_restart_is_told_the_file_of_a_start_model_that_was_replaced(server):
    _client, _registry, loose = server
    hs._switch_detach_victim("loose", hs._engines["loose"], activate=False)
    assert json.loads(hs.model_for_restart()) | {"by": ""} == {
        "model": str(loose), "loaded": False, "ended": False, "by": ""}


def test_a_start_file_that_is_gone_is_not_found(server):
    client, _registry, loose = server
    hs._switch_detach_victim("loose", hs._engines["loose"], activate=True)
    loose.unlink()
    r = _ask(client, "loose")
    assert r.status_code == 404 and r.json()["detail"] == "Model files not found: loose"


def test_a_model_of_the_same_name_in_the_list_is_the_one_that_loads(server):
    client, registry, _loose = server
    hs._switch_detach_victim("loose", hs._engines["loose"], activate=True)
    registry["loose"] = {"path": registry["listed"]["path"], "source": "local"}
    assert _said(_ask(client, "loose")) == "Hello from loose"
    assert len(StartEngine.built) == 1 and "loose" in hs._registered_seen
    del registry["loose"]


def test_only_the_file_the_server_was_started_with_loads_without_the_list(server, tmp_path):
    client, _registry, _loose = server
    other = tmp_path / "other.gguf"
    other.write_bytes(b"x")
    for name in ("other", str(other)):
        assert _ask(client, name).status_code == 404
        with pytest.raises(HTTPException) as refused:
            hs._switch_load_budget(name)
        assert refused.value.status_code == 404


def test_an_engine_built_anew_has_the_same_file_name_and_arguments(monkeypatch):
    seen = []
    monkeypatch.setattr("localm.inference.engine.create_backend",
                        lambda path, **kw: seen.append((path, kw)) or FakeEngine("backend"))
    engine = Engine("C:/models/x.gguf", n_ctx=2048, n_gpu_layers=3, device="cpu",
                    mmproj_path="eyes.gguf", display_name="mine")
    engine._backend_args["vram_margin"] = 512      # as a reload keeps what it learned
    again = engine.anew()
    assert again is not engine and again.display_name == "mine" and again.model_path == engine.model_path
    assert json.dumps(seen[0]) == json.dumps(seen[1]) and seen[1][1]["n_ctx"] == 2048
