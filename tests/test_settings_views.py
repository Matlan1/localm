# SPDX-License-Identifier: AGPL-3.0-or-later
"""The stored view of the Settings page and the length of its explanations: a new
install starts in Basic with short texts, an install from before them keeps showing
everything in full, and only the owner may change it."""

import json
import re
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import localm.config as cfg
from localm import settings_schema as ss
from localm.inference.http_server import create_app

OWNER_KEY = "owner-admin-key-views-abc123"


@pytest.fixture
def config_file(tmp_path, monkeypatch):
    f = tmp_path / "config.json"
    monkeypatch.setattr(cfg, "CONFIG_FILE", f)
    return f


def _stored(f):
    return json.loads(f.read_text(encoding="utf-8"))


def _look(config):
    return config["settings_view"], config["settings_help"]


def test_an_install_without_a_config_file_starts_in_basic(config_file):
    assert _look(cfg.load_config()) == ("basic", "short")


def test_an_install_whose_file_this_version_wrote_first_starts_in_basic(config_file):
    """Setup writes config.json before the first start of the server."""
    cfg.update_config(lambda c: c.update({"llama_runtime_history": [{"tag": "b1"}]}))

    assert _stored(config_file)["config_version"] == cfg.CURRENT_CONFIG_VERSION
    assert _look(cfg.load_config()) == ("basic", "short")


@pytest.mark.parametrize("before", [
    {"temperature": 0.5},
    {"temperature": 0.5, "config_version": 1},
], ids=["unstamped", "version 1"])
def test_an_older_install_keeps_showing_every_setting(config_file, before):
    config_file.write_text(json.dumps(before), encoding="utf-8")
    raw = config_file.read_bytes()

    assert _look(cfg.load_config()) == ("advanced", "full")
    assert config_file.read_bytes() == raw, "loading alone does not rewrite the file"

    cfg.update_config(lambda c: c.update({"port": 9123}))
    assert _look(_stored(config_file)) == ("advanced", "full")
    assert _look(cfg.load_config()) == ("advanced", "full")


def test_an_older_install_keeps_basic_once_it_is_chosen(config_file):
    config_file.write_text(json.dumps({"temperature": 0.5}), encoding="utf-8")

    cfg.update_config(lambda c: c.update({"settings_view": "basic"}))

    assert cfg.load_config()["settings_view"] == "basic"
    cfg.update_config(lambda c: c.update({"port": 9123}))
    assert cfg.load_config()["settings_view"] == "basic"


def test_only_known_views_are_accepted():
    for view in ("basic", "advanced", "custom"):
        assert ss.validate_update({"settings_view": view}) == {"settings_view": view}
    with pytest.raises(ValueError, match="settings_view"):
        ss.validate_update({"settings_view": "expert"})


def test_only_known_lengths_are_accepted():
    for length in ("off", "short", "full"):
        assert ss.validate_update({"settings_help": length}) == {"settings_help": length}
    with pytest.raises(ValueError, match="settings_help"):
        ss.validate_update({"settings_help": "long"})


def test_ticked_names_are_kept_in_order_without_duplicates():
    names = ["f:net_mode", "m:image:native_steps", "c:sec-server", "p:my.plug-in:API key", "f:net_mode"]
    assert ss.validate_update({"settings_custom": names}) == {"settings_custom": names[:4]}
    assert ss.validate_update({"settings_custom": []}) == {"settings_custom": []}


@pytest.mark.parametrize("bad", [
    "net_mode", "f:", "ff:net_mode", "F:net_mode", "f:a\nb", "f:" + "x" * 201])
def test_a_text_that_is_no_name_of_a_setting_is_refused(bad):
    with pytest.raises(ValueError, match="settings_custom"):
        ss.validate_update({"settings_custom": [bad]})


def _simple_forms():
    """The simple forms of the page, by name, as their source text."""
    static = Path(ss.__file__).parent / "plugins" / "gui" / "static"
    js = (static / "app" / "settings-simple.js").read_text(encoding="utf-8")
    table = re.search(r"const SIMPLE_FORMS = \[(.*?)\n\];", js, re.S).group(1)
    return {re.search(r'name: "(\w+)"', form).group(1): form
            for form in re.split(r"\n  \},\n", table) if "name:" in form}


def test_a_simple_form_saves_only_what_the_server_takes():
    """The forms name settings and values by hand: each must be one the server saves
    unchanged, and each setting's shipped value must be one of its form's choices."""
    import json
    choices = {}
    for form in _simple_forms().values():
        block = re.search(r"choices: \{(.*?)\n    (?:\},|now|also|other)|choices: (.*)", form, re.S).group(0)
        for key, value in re.findall(r'(\w+): (null|true|false|[\d.]+|"\w+")', block):
            choices.setdefault(key, []).append(json.loads(value))
    assert {"n_ctx", "n_gpu_layers", "mtp_enabled", "idle_unload_seconds",
            "model_autoswitch", "temperature", "max_tokens"} <= set(choices)
    for key, values in choices.items():
        for value in values:
            sent = cfg.DEFAULT_CONFIG[key] if value is None else value
            assert ss.validate_update({key: sent}) == {key: sent}
        assert None in values or cfg.DEFAULT_CONFIG[key] in values


def test_every_name_of_the_basic_view_is_on_the_page():
    """The Basic list is written by hand: a renamed setting or card must not silently
    drop out of it."""
    static = Path(ss.__file__).parent / "plugins" / "gui" / "static"
    js = (static / "app" / "settings-views.js").read_text(encoding="utf-8")
    block = re.search(r"export const SETTINGS_BASIC = \[(.*?)\];", js, re.S).group(1)
    basic = re.findall(r'"([^"]+)"', block)
    page = (static / "index.html").read_text(encoding="utf-8") + (
        static / "pages" / "settings.js").read_text(encoding="utf-8")

    known = {f"f:{f.key}" for f in ss.CORE_FIELDS if f.widget != ss.Widget.HIDDEN}
    known |= {f"t:{f.key}" for f in ss.TTS_FIELDS if f.gui}
    known |= {f"s:{name}" for name in _simple_forms()}
    known |= set(re.findall(r'data-view-item="([^"]+)"', page))
    known |= set(re.findall(r'dataset\.viewItem = "([^"]+)"', page))
    assert len(basic) == len(set(basic)) and 20 <= len(basic) <= 40
    assert set(basic) - known == set()


@pytest.fixture
def app_env(tmp_path, monkeypatch):
    """An app with an owner key and a second key that may read and write settings."""
    home = tmp_path / ".localm"
    home.mkdir()
    monkeypatch.setenv("LOCALM_HOME", str(home))
    monkeypatch.setattr(cfg, "HOME_DIR", home)
    monkeypatch.setattr(cfg, "MODELS_DIR", home / "models")
    monkeypatch.setattr(cfg, "CONFIG_FILE", home / "config.json")
    monkeypatch.setattr(cfg, "REGISTRY_FILE", home / "registry.json")
    monkeypatch.setenv("LOCALM_API_KEY", OWNER_KEY)
    from localm import auth
    limited = auth.create_key(
        "limited", ["config:read", "config:write"], allow_privileged=True)["key"]
    with TestClient(create_app(None)) as client:
        yield client, limited


def _bearer(key):
    return {"Authorization": f"Bearer {key}"}


def test_the_owner_stores_the_view_and_reads_it_back(app_env):
    client, _ = app_env
    r = client.patch("/v1/config", headers=_bearer(OWNER_KEY),
                     json={"settings_view": "custom", "settings_custom": ["f:net_mode"]})
    assert r.status_code == 200, r.text

    fields = {f["key"]: f for f in client.get(
        "/v1/config/schema", headers=_bearer(OWNER_KEY)).json()["fields"]}
    assert fields["settings_view"]["default"] == "custom"
    assert fields["settings_custom"]["default"] == ["f:net_mode"]


def test_another_key_neither_sees_nor_changes_the_owners_view(app_env):
    client, limited = app_env
    keys = {f["key"] for f in client.get(
        "/v1/config/schema", headers=_bearer(limited)).json()["fields"]}
    assert "temperature" in keys
    assert not {"settings_view", "settings_custom", "settings_help"} & keys
    for body in ({"settings_view": "basic"}, {"settings_help": "off"}, {"settings_custom": ["f:port"]}):
        assert client.patch("/v1/config", headers=_bearer(limited), json=body).status_code == 403
