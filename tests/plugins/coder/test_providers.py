# SPDX-License-Identifier: AGPL-3.0-or-later
"""The table of online model providers, and the saved key each one reads."""
from __future__ import annotations

import re
from pathlib import Path

import pytest

import localm

PACKAGE = Path(localm.__file__).resolve().parent


@pytest.fixture
def home(tmp_path, monkeypatch):
    folder = tmp_path / ".localm"
    folder.mkdir()
    monkeypatch.setenv("LOCALM_HOME", str(folder))
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    return folder


def test_the_table_is_the_only_copy_of_base_urls_and_default_models():
    literal = re.compile(
        r"""["'](?:https://api\.(?:openai|anthropic)\.com(?:/v1)?|gpt-6\.3-astra|claude-opus-5-6)["']""")
    found = sorted(
        path.relative_to(PACKAGE).as_posix()
        for path in (PACKAGE / "plugins").rglob("*.py")
        if literal.search(path.read_text(encoding="utf-8")))
    assert found == ["plugins/coder/providers.py"]


def test_each_provider_names_its_own_key_and_url():
    from localm.plugins.coder import providers
    assert {p.name: (p.base_url, p.credential_key) for p in providers.PROVIDERS.values()} == {
        "openai": ("https://api.openai.com/v1", "openai_api_key"),
        "anthropic": ("https://api.anthropic.com/v1", "anthropic_api_key"),
    }
    assert providers.by_base_url("https://api.openai.com/v1/").name == "openai"
    assert providers.by_base_url("http://127.0.0.1:11434/v1") is None


def test_saved_key_is_read_at_each_call(home):
    from localm.model_source_credentials import set_credentials
    from localm.plugins.coder.providers import saved_key
    read = saved_key("anthropic")
    assert read() == ""
    set_credentials({"anthropic_api_key": "sk-test-one"})
    assert read() == "sk-test-one"
    set_credentials({"anthropic_api_key": ""})
    assert read() == ""
