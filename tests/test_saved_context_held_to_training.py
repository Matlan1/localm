# SPDX-License-Identifier: AGPL-3.0-or-later
"""A context size saved in the settings is held to what each model was trained for."""
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

import localm.config as cfg
from localm.inference import engine
from localm.inference.engine import held_to_training
from localm.plugins.gui.web import attach_gui
from tests.test_model_capabilities import _model_gguf


@pytest.fixture
def model(tmp_path):
    def write(trained, name="m"):
        return str(_model_gguf(tmp_path / f"{name}.gguf", arch="llama", ctx=trained))
    return write


@pytest.fixture
def home(tmp_path, monkeypatch):
    folder = tmp_path / ".localm"
    folder.mkdir()
    for name, value in (("HOME_DIR", folder), ("MODELS_DIR", folder / "models"),
                        ("CONFIG_FILE", folder / "config.json"),
                        ("REGISTRY_FILE", folder / "registry.json")):
        monkeypatch.setattr(cfg, name, value)
    return folder


def _save(**values):
    cfg.update_config(lambda c: c.update(values))


@pytest.mark.parametrize("trained, asked, held", [
    (8192, 65536, 8192), (131072, 65536, 65536), (None, 65536, 65536), (8192, 8192, 8192),
])
def test_a_size_is_held_to_what_the_file_states(model, trained, asked, held):
    assert held_to_training(asked, model(trained)) == held


def test_a_file_that_is_no_model_holds_nothing(tmp_path):
    (tmp_path / "x.gguf").write_bytes(b"\0" * 64)
    assert held_to_training(65536, str(tmp_path / "x.gguf")) == 65536
    assert held_to_training(65536, str(tmp_path / "missing.gguf")) == 65536
    assert held_to_training(0, str(tmp_path / "missing.gguf")) == 0


def test_a_load_uses_the_saved_size_up_to_the_trained_one(home, model):
    small, large = model(8192, name="small"), model(131072, name="large")
    _save(n_ctx=65536)

    held = engine.create_backend(small)
    assert held.n_ctx == 8192 and held.context_note.startswith("context 65536 held to the 8192 ")
    whole = engine.create_backend(large)
    assert whole.n_ctx == 65536 and not whole.context_note
    assert cfg.load_config()["n_ctx"] == 65536, "the setting itself stays"


def test_a_size_given_for_one_run_and_the_shipped_one_stay_as_they_are(home, model):
    tiny = model(2048)
    assert engine.create_backend(tiny).n_ctx == cfg.DEFAULT_CONFIG["n_ctx"]
    _save(n_ctx=65536)
    given = engine.create_backend(tiny, n_ctx=16384)
    assert given.n_ctx == 16384 and not given.context_note


def test_the_load_says_that_it_held_the_size(home, model, monkeypatch, capsys, caplog):
    _save(n_ctx=65536)
    eng = engine.Engine(model(8192), display_name="small")
    monkeypatch.setattr(eng, "_load_backend", lambda: None)
    with caplog.at_level("INFO", logger=engine.logger.name):
        eng._load_locked()
    said = "context 65536 held to the 8192 the model was trained for"
    assert said in " ".join(capsys.readouterr().out.split())
    assert any(said in r.getMessage() for r in caplog.records)


def test_the_estimate_is_made_for_the_size_a_load_would_use(home, model):
    cfg.save_registry({"m": {"path": model(8192), "source": "local"}})
    app = FastAPI()
    attach_gui(app, self_url="http://127.0.0.1:9/v1", switch_model=None, active_model=lambda: "m")
    with TestClient(app) as client:
        kv = {n: client.get("/api/vram-estimate", params={"model": "m", "n_ctx": n}).json()["kv_cache"]
              for n in (4096, 8192, 65536)}
    assert kv[4096] < kv[8192] == kv[65536]
