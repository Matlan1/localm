# SPDX-License-Identifier: AGPL-3.0-or-later
"""``localm coder --anthropic`` / ``--online`` use the saved key."""
from __future__ import annotations

import dataclasses

import click
import pytest
from click.core import ParameterSource

from localm.model_source_credentials import set_credentials
from localm.plugins.coder import doctor, providers
from localm.plugins.coder.cli import _main as cli_main
from tests._provider_standin import serving

NAMES = ["openai", "anthropic"]
ASK = [{"role": "user", "content": "hi"}]


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    folder = tmp_path / ".localm"
    folder.mkdir()
    monkeypatch.setenv("LOCALM_HOME", str(folder))
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    return folder


@pytest.fixture
def standin(monkeypatch):
    with serving() as server:
        for name, provider in list(providers.PROVIDERS.items()):
            monkeypatch.setitem(providers.PROVIDERS, name,
                                dataclasses.replace(provider, base_url=f"{server.url}/{name}"))
        yield server


def _build(name, tmp_path, *, ci=False):
    ctx = click.Context(click.Command("coder"))
    ctx.set_parameter_source("api_key", ParameterSource.DEFAULT)
    with ctx:
        return cli_main._build_backend(
            name, None, None, "localm", False, None, True, False, tmp_path, ci,
            session_mode="log")


@pytest.mark.parametrize("name", NAMES)
def test_the_provider_flag_uses_the_saved_key_and_the_default_model(standin, tmp_path, name):
    set_credentials({f"{name}_api_key": "sk-test-saved"})
    backend = _build(name, tmp_path)
    assert backend.chat(ASK) == "ok"
    assert standin.keys_seen == ["sk-test-saved"]
    sent = next(r for r in standin.requests if r["method"] == "POST")
    assert sent["body"]["model"] == providers.PROVIDERS[name].default_model


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("ci,code", [(False, 1), (True, 2)])
def test_without_a_key_the_run_ends_naming_both_ways_to_give_one(
        standin, tmp_path, capsys, name, ci, code):
    with pytest.raises(SystemExit) as caught:
        _build(name, tmp_path, ci=ci)
    assert caught.value.code == code
    printed = capsys.readouterr()
    said = " ".join((printed.out + printed.err).split())
    assert f"localm config {name}_api_key" in said
    assert f"{name.upper()}_API_KEY" in said
    assert standin.requests == []


@pytest.mark.parametrize("name", NAMES)
def test_the_environment_key_still_works(standin, tmp_path, monkeypatch, name):
    monkeypatch.setenv(f"{name.upper()}_API_KEY", "sk-test-env")
    _build(name, tmp_path).chat(ASK)
    assert standin.keys_seen == ["sk-test-env"]


@pytest.mark.parametrize("name", NAMES)
def test_doctor_names_where_the_key_comes_from_and_never_the_key(standin, tmp_path, name):
    set_credentials({f"{name}_api_key": "sk-test-CANARY"})
    check = doctor.check_key(_build(name, tmp_path))
    assert check is not None and check.status == doctor.OK
    assert "saved" in check.detail
    assert "CANARY" not in check.detail


@pytest.mark.parametrize("name", NAMES)
def test_doctor_without_a_model_asks_about_the_providers_default(standin, tmp_path,
                                                                capsys, name):
    set_credentials({f"{name}_api_key": "sk-test-CANARY"})
    model = providers.PROVIDERS[name].default_model
    standin.reply = {"data": [{"id": model}]}
    ctx = click.Context(click.Command("coder"))
    ctx.set_parameter_source("api_key", ParameterSource.DEFAULT)
    with ctx:
        try:
            cli_main._run_doctor(tmp_path, None, None, "localm", False, None, name,
                                 None, "json")
        except SystemExit:
            pass
    said = capsys.readouterr().out
    assert f"{model}: server reachable" in said
    assert "the saved key" in said
    assert "CANARY" not in said


def test_doctor_has_no_key_check_for_a_server_given_by_address(tmp_path):
    from localm.plugins.coder.backends.http import HTTPBackend
    assert doctor.check_key(HTTPBackend("http://127.0.0.1:1/v1", "m")) is None


@pytest.mark.parametrize("name", NAMES)
def test_at_a_terminal_without_a_key_the_run_goes_on_to_ask_for_one(
        standin, tmp_path, monkeypatch, name):
    monkeypatch.setattr("localm.bugreport.stdin_is_interactive", lambda: True)
    monkeypatch.delenv("CI", raising=False)
    backend = _build(name, tmp_path)
    assert backend.model_id == providers.PROVIDERS[name].default_model
    assert standin.requests == []


@pytest.mark.parametrize("name", NAMES)
def test_doctor_with_an_unreadable_store_says_whether_the_environment_key_is_used(
        standin, tmp_path, monkeypatch, name):
    from localm.model_source_credentials import credentials_path
    credentials_path().write_text("[]", encoding="utf-8")
    variable = f"{name.upper()}_API_KEY"
    monkeypatch.setenv(variable, "sk-test-CANARY")
    check = doctor.check_key(_build(name, tmp_path))
    assert check.status == doctor.WARN and f"using {variable}" in check.detail
    monkeypatch.delenv(variable)
    ctx = click.Context(click.Command("coder"))
    ctx.set_parameter_source("api_key", ParameterSource.DEFAULT)
    with ctx:
        backend = cli_main._build_backend(
            name, None, None, "localm", False, None, True, False, tmp_path, False,
            probe_only=True, session_mode="log")
    check = doctor.check_key(backend)
    assert check.status == doctor.WARN and f"{variable} is not set" in check.detail
    with pytest.raises(SystemExit):
        _build(name, tmp_path)

