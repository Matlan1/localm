# SPDX-License-Identifier: AGPL-3.0-or-later
"""The ``web_search_services`` setting and the first-time choice of search
services (``localm.web_retrieval.consent``)."""
from __future__ import annotations

import pytest
from click.testing import CliRunner
from fastapi.testclient import TestClient

from localm import settings_schema as ss
from localm.cli import models as cli_models
from localm.config import load_config, update_config
from localm.inference.http_server import create_app
from localm.web_retrieval import consent, services

OWNER_KEY = "owner-admin-key-search-abc123"
EVERY_NO_ACCOUNT = ["parallel", "keenable", "exa", "you", "wikipedia"]


def _auth(key):
    return {"Authorization": f"Bearer {key}"}


@pytest.fixture
def home(tmp_path, monkeypatch):
    import localm.config as cfg
    folder = tmp_path / ".localm"
    folder.mkdir()
    monkeypatch.setenv("LOCALM_HOME", str(folder))
    monkeypatch.setattr(cfg, "HOME_DIR", folder)
    monkeypatch.setattr(cfg, "MODELS_DIR", folder / "models")
    monkeypatch.setattr(cfg, "CONFIG_FILE", folder / "config.json")
    monkeypatch.setattr(cfg, "REGISTRY_FILE", folder / "registry.json")
    return folder


def _saved():
    return load_config().get("web_search_services")


def _save(value):
    return ss.validate_update({"web_search_services": value})["web_search_services"]


def test_the_setting_knows_exactly_the_services_of_the_table():
    assert ss.WEB_SEARCH_SERVICE_IDS == services.SERVICE_IDS
    field = {f.key: f for f in ss.CORE_FIELDS}["web_search_services"]
    assert tuple(field.options) == services.SERVICE_IDS
    assert tuple(_save("no-account")) == consent.ALL_NO_ACCOUNT


@pytest.mark.parametrize("value,kept", [
    ("exa,parallel", ["exa", "parallel"]),
    (["wikipedia", "brave"], ["wikipedia", "brave"]),
    (" Exa , exa,you,EXA", ["exa", "you"]),
    ("tavily,no-account", ["tavily", *EVERY_NO_ACCOUNT]),
])
def test_the_order_is_kept_and_repeats_are_dropped(value, kept):
    assert _save(value) == kept


@pytest.mark.parametrize("value", ["", "  ", [], None])
def test_blank_means_no_choice(value):
    assert _save(value) is None


def test_an_unknown_service_is_refused_with_the_list():
    with pytest.raises(ValueError) as caught:
        _save("parallel,google")
    said = str(caught.value)
    assert "'google'" in said
    for name in (*services.SERVICE_IDS, "no-account"):
        assert name in said


def test_only_the_owner_reads_or_sets_it(home, monkeypatch):
    monkeypatch.setenv("LOCALM_API_KEY", OWNER_KEY)
    from localm import auth
    scoped = auth.create_key("dev", ["config:read", "config:write"],
                             allow_privileged=True)["key"]
    with TestClient(create_app(None)) as client:
        refused = client.patch("/v1/config", headers=_auth(scoped),
                               json={"web_search_services": ["exa"]})
        assert refused.status_code == 403, refused.text
        assert _saved() is None
        ok = client.patch("/v1/config", headers=_auth(OWNER_KEY),
                          json={"web_search_services": "exa,wikipedia"})
        assert ok.status_code == 200, ok.text
        assert _saved() == ["exa", "wikipedia"]
        seen = client.get("/v1/config", headers=_auth(scoped)).json()
        assert "web_search_services" not in seen


def test_config_command_takes_the_short_form_and_a_blank_value(home):
    result = CliRunner().invoke(cli_models.config_cmd,
                                ["web_search_services", "no-account"])
    assert result.exit_code == 0, result.output
    assert _saved() == EVERY_NO_ACCOUNT
    result = CliRunner().invoke(cli_models.config_cmd, ["web_search_services", ""])
    assert result.exit_code == 0, result.output
    assert _saved() is None


@pytest.mark.parametrize("cfg,needed", [
    ({}, True),
    ({"web_search_services": None}, True),
    ({"web_search_services": []}, True),
    ({"web_search_services": ["no-such-service"]}, True),
    ({"web_search_services": ["wikipedia"]}, False),
    ({"web_search_services": ["exa"]}, False),
    ({"net_search_url": "https://searx.example"}, False),
])
def test_a_choice_is_needed_without_services_and_without_an_own_server(cfg, needed):
    assert consent.choice_needed(cfg) is needed


@pytest.mark.parametrize("wikipedia_only,kept", [
    (False, EVERY_NO_ACCOUNT), (True, ["wikipedia"])])
def test_keep_choice_saves_the_choice(home, wikipedia_only, kept):
    consent.keep_choice(wikipedia_only=wikipedia_only)
    assert _saved() == kept
    assert consent.choice_needed() is False


def test_keep_choice_leaves_a_choice_made_meanwhile_alone(home):
    update_config(lambda cfg: cfg.update(web_search_services=["exa"]))
    consent.keep_choice()
    assert _saved() == ["exa"]


def test_only_wikipedia_replaces_a_choice_made_meanwhile(home):
    update_config(lambda cfg: cfg.update(web_search_services=["parallel", "exa"]))
    consent.keep_choice(wikipedia_only=True)
    assert _saved() == ["wikipedia"]


def test_keep_choice_saves_nothing_with_an_own_server(home):
    update_config(lambda cfg: cfg.update(net_search_url="https://searx.example"))
    consent.keep_choice()
    assert _saved() is None
