# SPDX-License-Identifier: AGPL-3.0-or-later
"""The "Show model scan marks" setting (models_show_scan_marks).

The model list answer carries it so the GUI can hide the small scan icons; it
never touches the per-model integrity data, which the findings badges need."""

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

import localm.config as cfg
from localm import settings_schema as ss
from localm.plugins.gui.web import attach_gui


@pytest.fixture
def client(tmp_path, monkeypatch):
    h = tmp_path / ".localm"
    h.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("LOCALM_HOME", str(h))
    monkeypatch.setattr(cfg, "HOME_DIR", h)
    monkeypatch.setattr(cfg, "CONFIG_FILE", h / "config.json")
    monkeypatch.setattr(cfg, "REGISTRY_FILE", h / "registry.json")
    app = FastAPI()
    attach_gui(app, self_url="http://127.0.0.1:9/v1",
               switch_model=lambda name: {"status": "loaded", "model": name},
               active_model=lambda: "")
    with TestClient(app) as c:
        yield c


def test_the_setting_is_on_by_default_and_in_the_models_group():
    assert cfg.DEFAULT_CONFIG["models_show_scan_marks"] is True
    field = next(f for f in ss.CORE_FIELDS if f.key == "models_show_scan_marks")
    assert field.group == "Models"
    assert field.label == "Show model scan marks"


def test_the_model_list_says_the_marks_are_shown_by_default(client):
    assert client.get("/api/models").json()["show_scan_marks"] is True


def test_the_model_list_says_when_the_marks_are_switched_off(client, monkeypatch):
    c = cfg.load_config()
    c["models_show_scan_marks"] = False
    cfg.save_config(c)
    body = client.get("/api/models").json()
    assert body["show_scan_marks"] is False
    cfg.save_config({**cfg.load_config(), "models_show_scan_marks": True})
    assert client.get("/api/models").json()["show_scan_marks"] is True
