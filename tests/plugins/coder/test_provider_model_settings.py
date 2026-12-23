# SPDX-License-Identifier: AGPL-3.0-or-later
"""The model settings of a provider key: the check on save and the listed ids."""
# ruff: noqa: F811
import pytest
from click.testing import CliRunner

from localm.plugins.coder import model_settings
from tests._provider_standin import point_at, serving
from tests.test_owner_only_settings import _owner, app_env  # noqa: F401

KEY = "sk-test-0000000000000000"


@pytest.fixture
def home(tmp_path, monkeypatch):
    folder = tmp_path / ".localm"
    folder.mkdir()
    monkeypatch.setenv("LOCALM_HOME", str(folder))
    return folder


@pytest.fixture
def standin(monkeypatch, home):
    with serving() as server:
        point_at(server, monkeypatch)
        monkeypatch.setenv("ANTHROPIC_API_KEY", KEY)
        monkeypatch.setenv("LOCALM_MODE", "log")
        server.model_rows = [{"id": "claude-sonnet-5-6"}, {"id": "claude-haiku-5-5"}]
        yield server


def configure(**values):
    from localm.config import update_config
    update_config(lambda cfg: cfg.update(values))


def test_a_name_the_key_has_is_saved(standin):
    assert model_settings.check_saved(
        {"coder_anthropic_model": "claude-haiku-5-5"}) == ("", [])


def test_a_name_the_key_lacks_is_refused_with_close_names(standin):
    refusal, warnings = model_settings.check_saved(
        {"coder_anthropic_model": "claude-haiku-55"})
    assert refusal.startswith("Anthropic has no model claude-haiku-55 for this key.")
    assert "claude-haiku-5-5" in refusal
    assert warnings == []


def test_a_name_that_cannot_be_checked_is_saved_and_said(standin):
    standin.model_status = 500
    refusal, warnings = model_settings.check_saved({"coder_anthropic_model": "x"})
    assert refusal == ""
    assert len(warnings) == 1 and warnings[0].startswith("x was not checked: ")


@pytest.mark.parametrize("updates", [
    {"coder_anthropic_model": ""},
    {"coder_openai_model": "gpt-x"},     # no OpenAI key is saved
    {"temperature": 0.5},
])
def test_nothing_is_asked_without_a_name_and_a_key(standin, monkeypatch, updates):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    assert model_settings.check_saved(updates) == ("", [])
    assert standin.requests == []


def test_privacy_mode_asks_nothing_off_this_machine(standin, monkeypatch):
    monkeypatch.setenv("LOCALM_MODE", "privacy")
    monkeypatch.setattr("localm.bindhost.is_loopback_host", lambda host: False)
    refusal, warnings = model_settings.check_saved({"coder_anthropic_model": "x"})
    assert refusal == ""
    assert warnings and warnings[0].startswith("x was not checked: ")
    assert standin.requests == []


@pytest.mark.parametrize("key", ["coder_anthropic_model", "coder_reviewer_model"])
def test_the_ids_of_the_keys_models_are_offered(standin, key):
    configure(coder_reviewer="anthropic")
    offered = model_settings.suggestions(key)
    assert offered == {"models": ["claude-sonnet-5-6", "claude-haiku-5-5"],
                       "problem": ""}


def test_the_reviewer_field_lists_what_a_reviewer_url_serves(standin):
    standin.model_rows = [{"id": "served-a"}]
    configure(coder_reviewer=f"{standin.url}/other")
    assert model_settings.suggestions("coder_reviewer_model")["models"] == ["served-a"]


def test_the_reviewer_field_lists_installed_models_for_local(standin, monkeypatch):
    configure(coder_reviewer="local")
    monkeypatch.setattr("localm.config.load_registry",
                        lambda: {"mini": {}})
    assert model_settings.suggestions("coder_reviewer_model")["models"] == ["mini"]


def test_the_reviewer_field_offers_nothing_for_the_agents_own_model(standin):
    assert model_settings.suggestions("coder_reviewer_model") == {
        "models": [], "problem": ""}
    assert standin.requests == []


def test_an_unknown_setting_offers_nothing(standin):
    assert model_settings.suggestions("hf_token") == {"models": [], "problem": ""}


# ---- through the server ------------------------------------------------------

def test_saving_a_wrong_name_over_the_api_is_refused(standin, app_env):
    client, _scoped, _ = app_env
    model_settings.register()
    r = client.patch("/v1/config", headers=_owner(),
                     json={"coder_anthropic_model": "claude-haiku-55"})
    assert r.status_code == 400
    assert "Anthropic has no model claude-haiku-55" in r.json()["detail"]
    assert client.get("/v1/config", headers=_owner()).json()[
        "coder_anthropic_model"] == ""
    r = client.patch("/v1/config", headers=_owner(),
                     json={"coder_anthropic_model": "claude-haiku-5-5"})
    assert r.status_code == 200


def test_the_three_model_boxes_name_where_their_ids_come_from():
    from localm.settings_schema import schema_json
    fields = {f["key"]: f for f in schema_json()}
    for key in ("coder_anthropic_model", "coder_openai_model",
                "coder_reviewer_model"):
        assert fields[key]["suggest"] == f"/api/coder/model-suggestions/{key}"


def test_a_key_saved_with_the_name_is_the_one_asked_with(standin, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    refusal, _ = model_settings.check_saved(
        {"coder_anthropic_model": "claude-haiku-55", "anthropic_api_key": "sk-new"})
    assert "claude-haiku-55" in refusal
    assert standin.requests[0]["headers"]["x-api-key"] == "sk-new"


def test_a_wrong_name_saved_with_a_new_key_stores_neither(
        standin, app_env, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    from localm.model_source_credentials import get_credential
    client, _scoped, _ = app_env
    model_settings.register()
    r = client.patch("/v1/config", headers=_owner(), json={
        "coder_anthropic_model": "claude-haiku-55", "anthropic_api_key": "sk-new"})
    assert r.status_code == 400
    assert "sk-new" not in r.text
    assert not get_credential("anthropic_api_key")


# ---- `localm config` for the two model settings ------------------------------

def config(*args):
    from localm.cli import main
    return CliRunner().invoke(main, ["config", *args])


def saved(key="coder_anthropic_model"):
    from localm.config import load_config
    return load_config().get(key)


@pytest.fixture
def at_a_terminal(monkeypatch):
    """Have the person answer *answers* to the prompts."""
    monkeypatch.setattr("localm.cli.models._stdin_is_terminal", lambda: True)

    def answer(*answers):
        replies = iter(answers)
        monkeypatch.setattr("click.termui.visible_prompt_func",
                            lambda prompt="": next(replies))
    return answer


def test_config_without_a_value_lists_the_models_and_saves_the_pick(
        standin, at_a_terminal):
    at_a_terminal("2")
    result = config("coder_anthropic_model")
    assert result.exit_code == 0, result.output
    assert "1. claude-sonnet-5-6" in result.output
    assert "coder_anthropic_model = claude-haiku-5-5" in result.output
    assert saved() == "claude-haiku-5-5"


def test_config_with_a_blank_answer_saves_nothing(standin, at_a_terminal):
    at_a_terminal("")
    assert config("coder_anthropic_model").exit_code == 0
    assert saved() == ""


def test_config_without_a_value_or_a_terminal_asks_for_one(standin, monkeypatch):
    monkeypatch.setattr("localm.cli.models._stdin_is_terminal", lambda: False)
    result = config("coder_anthropic_model")
    assert result.exit_code != 0
    assert "Give a value for coder_anthropic_model" in result.output
    assert standin.requests == []


def test_config_without_a_key_says_how_to_save_one(
        standin, at_a_terminal, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    at_a_terminal("1")
    result = config("coder_anthropic_model")
    assert result.exit_code != 0
    assert "localm config anthropic_api_key" in result.output


def test_config_refuses_a_name_the_key_lacks(standin):
    result = config("coder_anthropic_model", "claude-haiku-55")
    assert result.exit_code != 0
    assert "Anthropic has no model claude-haiku-55" in " ".join(result.output.split())
    assert saved() == ""
    assert config("coder_anthropic_model", "claude-haiku-5-5").exit_code == 0
    assert saved() == "claude-haiku-5-5"
