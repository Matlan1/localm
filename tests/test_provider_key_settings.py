# SPDX-License-Identifier: AGPL-3.0-or-later
"""The Anthropic and OpenAI keys in Settings and `localm config`."""
from __future__ import annotations

import json
import subprocess
import sys

import pytest
from click.testing import CliRunner
from fastapi.testclient import TestClient

from localm.cli import models as cli_models
from localm.inference.http_server import create_app
from localm.model_source_credentials import (credentials_path, get_credential,
                                             set_credentials)

OWNER_KEY = "owner-admin-key-provider-abc123"
KEYS = ["anthropic_api_key", "openai_api_key"]


def _auth(key):
    return {"Authorization": f"Bearer {key}"}


@pytest.fixture
def home(tmp_path, monkeypatch):
    import localm.config as cfg
    folder = tmp_path / ".localm"
    folder.mkdir()
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setenv("LOCALM_HOME", str(folder))
    monkeypatch.setattr(cfg, "HOME_DIR", folder)
    monkeypatch.setattr(cfg, "MODELS_DIR", folder / "models")
    monkeypatch.setattr(cfg, "CONFIG_FILE", folder / "config.json")
    monkeypatch.setattr(cfg, "REGISTRY_FILE", folder / "registry.json")
    return folder


@pytest.fixture
def app_env(home, monkeypatch):
    monkeypatch.setenv("LOCALM_API_KEY", OWNER_KEY)
    from localm import auth
    scoped = auth.create_key("dev", ["config:read", "config:write"],
                             allow_privileged=True)["key"]
    with TestClient(create_app(None)) as client:
        yield client, scoped, home


@pytest.mark.parametrize("key", KEYS)
def test_the_owner_sees_a_secret_field_with_a_link_and_a_scoped_key_sees_none(app_env, key):
    client, scoped, _home = app_env
    fields = {f["key"]: f for f in client.get(
        "/v1/config/schema", headers=_auth(OWNER_KEY)).json()["fields"]}
    field = fields[key]
    assert (field["widget"], field["secret"], field["admin_only"]) == ("secret", True, True)
    assert field["group"] == "Coder" and field["is_set"] is False
    assert field["link"]["url"].startswith("https://")
    seen = client.get("/v1/config/schema", headers=_auth(scoped)).json()["fields"]
    assert key not in {f["key"] for f in seen}


@pytest.mark.parametrize("key", KEYS)
def test_a_scoped_key_cannot_set_the_key(app_env, key):
    client, scoped, _home = app_env
    r = client.patch("/v1/config", headers=_auth(scoped), json={key: "sk-test-scoped"})
    assert r.status_code == 403
    assert get_credential(key) is None


@pytest.mark.parametrize("key", KEYS)
def test_a_saved_key_is_never_answered_or_written_to_config(app_env, key):
    client, _scoped, home = app_env
    r = client.patch("/v1/config", headers=_auth(OWNER_KEY), json={key: "sk-test-CANARY"})
    assert r.status_code == 200
    assert get_credential(key) == "sk-test-CANARY"
    for response in (r, client.get("/v1/config", headers=_auth(OWNER_KEY)),
                     client.get("/v1/config/schema", headers=_auth(OWNER_KEY))):
        assert "CANARY" not in response.text
    config = home / "config.json"
    assert not config.is_file() or "CANARY" not in config.read_text(encoding="utf-8")
    fields = {f["key"]: f for f in client.get(
        "/v1/config/schema", headers=_auth(OWNER_KEY)).json()["fields"]}
    assert fields[key]["is_set"] is True and fields[key]["env_set"] is False


def test_a_badly_shaped_key_is_a_400_that_does_not_repeat_it(app_env):
    client, _scoped, _home = app_env
    r = client.patch("/v1/config", headers=_auth(OWNER_KEY),
                     json={"openai_api_key": "sk-test-CANARY with space"})
    assert r.status_code == 400
    assert "without spaces" in r.text
    assert "CANARY" not in r.text


def test_the_save_warns_when_the_file_is_not_limited_to_the_user(app_env, monkeypatch):
    from localm import storekit
    client, _scoped, _home = app_env
    monkeypatch.setattr(storekit, "is_owner_only", lambda path: False)
    r = client.patch("/v1/config", headers=_auth(OWNER_KEY),
                     json={"openai_api_key": "sk-test-x"})
    assert r.status_code == 200
    assert any("model_source_credentials.json" in w for w in r.json()["warnings"])


@pytest.mark.parametrize("key", KEYS)
def test_config_command_saves_and_removes_and_never_prints_the_key(home, key):
    result = CliRunner().invoke(cli_models.config_cmd, [key, "sk-test-CANARY"])
    assert result.exit_code == 0 and "CANARY" not in result.output
    assert get_credential(key) == "sk-test-CANARY"
    result = CliRunner().invoke(cli_models.config_cmd, [key, ""])
    assert result.exit_code == 0 and get_credential(key) is None


def test_config_command_prompts_hidden_for_a_key_given_without_a_value(home, monkeypatch):
    monkeypatch.setattr(cli_models, "_stdin_is_terminal", lambda: True)
    result = CliRunner().invoke(cli_models.config_cmd, ["openai_api_key"],
                                input="sk-test-CANARY\n")
    assert result.exit_code == 0, result.output
    assert "CANARY" not in result.output
    assert get_credential("openai_api_key") == "sk-test-CANARY"


def test_config_command_without_a_value_and_without_a_terminal_changes_nothing(
        home, monkeypatch):
    set_credentials({"openai_api_key": "sk-test-kept"})
    monkeypatch.setattr(cli_models, "_stdin_is_terminal", lambda: False)
    result = CliRunner().invoke(cli_models.config_cmd, ["openai_api_key"], input="x\n")
    assert result.exit_code != 0
    assert get_credential("openai_api_key") == "sk-test-kept"


def test_config_command_with_input_from_the_null_device_does_not_wait_for_a_key(home):
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    proc = subprocess.run(
        [sys.executable, "-m", "localm", "config", "openai_api_key"],
        stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=60,
        creationflags=flags)
    assert proc.returncode == 2, proc.stdout + proc.stderr
    assert "run this in a terminal" in " ".join(proc.stderr.split())
    assert get_credential("openai_api_key") is None


def test_config_command_still_needs_a_value_for_an_ordinary_setting(home):
    result = CliRunner().invoke(cli_models.config_cmd, ["n_ctx"])
    assert result.exit_code != 0


def test_saving_keeps_records_it_does_not_know(home):
    credentials_path().write_text(json.dumps({"later_key": "kept"}), encoding="utf-8")
    set_credentials({"openai_api_key": "sk-test-x"})
    assert json.loads(credentials_path().read_text(encoding="utf-8"))["later_key"] == "kept"
