# SPDX-License-Identifier: AGPL-3.0-or-later
"""The key of an online provider goes to that provider and nowhere else, is read
at each request, and never comes back in an error."""
from __future__ import annotations

import dataclasses
import logging

import pytest

from localm.model_source_credentials import set_credentials
from localm.plugins.coder import providers
from localm.plugins.coder.backends.http import (
    CoderAuthError,
    CoderServerError,
    HTTPBackend,
    make_anthropic_backend,
    make_openai_backend,
)
from tests._provider_standin import serving

FACTORIES = {"openai": make_openai_backend, "anthropic": make_anthropic_backend}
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
    """Both providers' base URLs point at a loopback stand-in."""
    with serving() as server:
        for name, provider in list(providers.PROVIDERS.items()):
            monkeypatch.setitem(providers.PROVIDERS, name,
                                dataclasses.replace(provider, base_url=f"{server.url}/{name}"))
        yield server


def _backend(name):
    return FACTORIES[name](api_key=providers.saved_key(name))


@pytest.mark.parametrize("name", ["openai", "anthropic"])
def test_the_saved_key_reaches_its_provider(standin, name):
    set_credentials({f"{name}_api_key": f"sk-test-saved-{name}"})
    assert _backend(name).chat(ASK) == "ok"
    assert standin.keys_seen == [f"sk-test-saved-{name}"]


@pytest.mark.parametrize("name", ["openai", "anthropic"])
def test_a_replaced_key_is_used_and_a_removed_one_is_gone_at_the_next_request(standin, name):
    set_credentials({f"{name}_api_key": "sk-test-first"})
    backend = _backend(name)
    backend.chat(ASK)
    set_credentials({f"{name}_api_key": "sk-test-second"})
    backend.chat(ASK)
    set_credentials({f"{name}_api_key": ""})
    with pytest.raises(CoderAuthError) as caught:
        backend.chat(ASK)
    assert standin.keys_seen == ["sk-test-first", "sk-test-second"]
    assert f"localm config {name}_api_key" in str(caught.value)


@pytest.mark.parametrize("name", ["openai", "anthropic"])
def test_an_environment_key_with_a_newline_is_refused_without_being_printed(
        standin, monkeypatch, caplog, name):
    monkeypatch.setenv(f"{name.upper()}_API_KEY", "sk-test-CANARY\nsecond")
    backend = FACTORIES[name]()
    with caplog.at_level(logging.DEBUG), pytest.raises(CoderAuthError) as caught:
        backend.chat(ASK)
    assert "CANARY" not in str(caught.value)
    assert "CANARY" not in caplog.text
    assert standin.requests == []


def test_a_server_given_by_address_never_gets_a_saved_key(monkeypatch):
    set_credentials({"openai_api_key": "sk-test-saved",
                     "anthropic_api_key": "sk-test-saved"})
    with serving() as other:
        HTTPBackend(other.url, "m").chat(ASK)
    assert other.keys_seen == ["localm"]


@pytest.mark.parametrize("name", ["openai", "anthropic"])
def test_a_redirect_is_refused_and_the_key_is_sent_once(standin, name):
    set_credentials({f"{name}_api_key": "sk-test-saved"})
    standin.status = 307
    standin.reply_headers = {"Location": "http://127.0.0.1:1/elsewhere"}
    with pytest.raises(CoderServerError):
        _backend(name).chat(ASK)
    assert len(standin.requests) == 1


@pytest.mark.parametrize("name", ["openai", "anthropic"])
def test_the_key_is_removed_from_a_provider_error(standin, name):
    set_credentials({f"{name}_api_key": "sk-test-CANARY"})
    standin.status = 400
    standin.reply = {"error": {"message": "incorrect key sk-test-CANARY supplied"}}
    with pytest.raises(CoderServerError) as caught:
        _backend(name).chat(ASK)
    assert "CANARY" not in str(caught.value)
    assert "incorrect key" in str(caught.value)


@pytest.mark.parametrize("name", ["openai", "anthropic"])
def test_a_child_backend_reads_the_same_key(standin, name):
    set_credentials({f"{name}_api_key": "sk-test-saved"})
    _backend(name).for_model("another-model").chat(ASK)
    assert standin.keys_seen == ["sk-test-saved"]


@pytest.mark.parametrize("name", ["openai", "anthropic"])
def test_no_part_of_the_key_survives_a_cut_error_text(standin, name):
    set_credentials({f"{name}_api_key": "sk-test-CANARY" + "0" * 40})
    standin.status = 400
    standin.reply = {"error": {"message": "x" * 455 + "sk-test-CANARY" + "0" * 40}}
    with pytest.raises(CoderServerError) as caught:
        _backend(name).chat(ASK)
    assert "sk-test" not in str(caught.value)


@pytest.mark.parametrize("name", ["openai", "anthropic"])
def test_an_unreadable_store_is_named_in_the_missing_key_error(standin, name):
    from localm.model_source_credentials import credentials_path
    credentials_path().write_text("[]", encoding="utf-8")
    with pytest.raises(CoderAuthError) as caught:
        _backend(name).chat(ASK)
    assert "model_source_credentials.json cannot be read" in str(caught.value)

