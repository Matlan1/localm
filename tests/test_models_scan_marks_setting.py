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


def test_the_marks_start_off_and_the_unsafe_flag_on_in_the_models_group():
    assert cfg.DEFAULT_CONFIG["models_show_scan_marks"] is False
    assert cfg.DEFAULT_CONFIG["models_show_unsafe_flag"] is True
    fields = {f.key: f for f in ss.CORE_FIELDS}
    assert fields["models_show_scan_marks"].label == "Show model scan marks"
    assert fields["models_show_unsafe_flag"].label == "Show models flagged unsafe"
    assert {fields[k].group for k in ("models_show_scan_marks", "models_show_unsafe_flag")} == {"Models"}


def test_the_model_list_says_the_defaults(client):
    body = client.get("/api/models").json()
    assert body["show_scan_marks"] is False and body["show_unsafe_flag"] is True


@pytest.mark.parametrize("marks, unsafe", [(True, True), (False, True), (False, False)])
def test_the_model_list_says_what_is_switched(client, marks, unsafe):
    cfg.save_config({**cfg.load_config(), "models_show_scan_marks": marks, "models_show_unsafe_flag": unsafe})
    body = client.get("/api/models").json()
    assert (body["show_scan_marks"], body["show_unsafe_flag"]) == (marks, unsafe)
