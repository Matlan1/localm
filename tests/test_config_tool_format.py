# SPDX-License-Identifier: AGPL-3.0-or-later
"""GET /v1/config names the tool-call format of the loaded model's chat
template, and the coder_tool_format setting takes only auto or json."""

from __future__ import annotations

import types

import pytest

import localm.inference.http_server as hs
from localm.settings_schema import CORE_FIELDS, Widget, validate_update
from tests.test_model_capabilities import _model_gguf
from tests.test_tool_format_detection import HERMES, PLAIN, QWEN3_CODER, QWEN35


@pytest.fixture
def client():
    from fastapi.testclient import TestClient

    from localm.inference.http_server import create_app
    app = create_app(None)
    with TestClient(app) as c:
        c.headers["Authorization"] = f"Bearer {app.state.shell_token}"
        yield c


def _engine(path):
    return types.SimpleNamespace(model_path=str(path), display_name="m",
                                 effective_ctx_max=8192)


@pytest.mark.parametrize("template,fmt,reasoning", [
    (QWEN3_CODER, "qwen3_coder_xml", False),
    (QWEN35, "qwen3_coder_xml", True),
    (HERMES, "json", False),
    (PLAIN, "json", False),
    (None, "json", None),
])
def test_config_reports_the_loaded_model_s_tool_format(client, monkeypatch, tmp_path,
                                                       template, fmt, reasoning):
    path = _model_gguf(tmp_path / "m.gguf", template=template)
    monkeypatch.setattr(hs, "_engine", _engine(path))
    body = client.get("/v1/config").json()
    assert body["tool_format"] == fmt
    assert body["chat_template_reasoning"] is reasoning


def test_no_loaded_model_reports_no_format(client, monkeypatch):
    monkeypatch.setattr(hs, "_engine", None)
    body = client.get("/v1/config").json()
    assert body["tool_format"] is None and body["chat_template_reasoning"] is None


def test_an_unreadable_model_file_reports_json(client, monkeypatch, tmp_path):
    monkeypatch.setattr(hs, "_engine", _engine(tmp_path / "gone.gguf"))
    assert client.get("/v1/config").json()["tool_format"] == "json"


def test_the_read_only_fields_can_be_sent_back(client, monkeypatch, tmp_path):
    path = _model_gguf(tmp_path / "m.gguf", template=QWEN3_CODER)
    monkeypatch.setattr(hs, "_engine", _engine(path))
    body = client.get("/v1/config").json()
    resp = client.patch("/v1/config", json={
        "tool_format": body["tool_format"],
        "chat_template_reasoning": body["chat_template_reasoning"],
        "coder_tool_format": "json"})
    assert resp.status_code == 200, resp.text
    assert client.get("/v1/config").json()["coder_tool_format"] == "json"


def test_coder_tool_format_setting():
    from localm.config import DEFAULT_CONFIG
    assert DEFAULT_CONFIG["coder_tool_format"] == "auto"
    field = next(f for f in CORE_FIELDS if f.key == "coder_tool_format")
    assert field.widget == Widget.SELECT and field.options == ["auto", "json"]
    assert field.group == "Coder"
    assert validate_update({"coder_tool_format": "json"}) == {"coder_tool_format": "json"}
    with pytest.raises(ValueError):
        validate_update({"coder_tool_format": "xml"})
