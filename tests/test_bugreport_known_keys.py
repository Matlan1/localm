# SPDX-License-Identifier: AGPL-3.0-or-later
"""The in-app report scrubber removes the Anthropic, OpenAI and web search keys
localm knows, whatever their shape."""
from __future__ import annotations

import pytest

from localm.bugreport import scrub
from localm.model_source_credentials import remember_secret, set_credentials
from localm.plugins.coder.backends.http import HTTPBackend
from tests._provider_standin import serving

ASK = [{"role": "user", "content": "hi"}]

KEYS = [("anthropic_api_key", "ANTHROPIC_API_KEY"),
        ("openai_api_key", "OPENAI_API_KEY"),
        ("tavily_api_key", "TAVILY_API_KEY"),
        ("exa_api_key", "EXA_API_KEY"),
        ("keenable_api_key", "KEENABLE_API_KEY"),
        ("brave_search_api_key", "BRAVE_API_KEY")]


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    folder = tmp_path / ".localm"
    folder.mkdir()
    monkeypatch.setenv("LOCALM_HOME", str(folder))
    for _key, env_name in KEYS:
        monkeypatch.delenv(env_name, raising=False)
    return folder


@pytest.mark.parametrize("key,env_name", KEYS)
def test_the_saved_and_the_environment_key_are_removed(monkeypatch, key, env_name):
    set_credentials({key: f"PLAINCANARY-saved-{key}"})
    monkeypatch.setenv(env_name, f"PLAINCANARY-env-{key}")
    out = scrub._scrub_secrets(
        f"a PLAINCANARY-saved-{key} b PLAINCANARY-env-{key} c")
    assert out == "a <redacted> b <redacted> c"
    assert scrub._scrub_secrets(out) == out


def test_a_key_the_process_sent_is_removed():
    with serving() as server:
        HTTPBackend(server.url, "m", api_key="PLAINCANARY-typed-for-a-run").chat(ASK)
    assert scrub._scrub_secrets("saw PLAINCANARY-typed-for-a-run") == "saw <redacted>"


def test_a_short_value_and_the_placeholder_are_left_alone():
    remember_secret("abc1234")
    remember_secret("")
    with serving() as server:
        HTTPBackend(server.url, "m").chat(ASK)
    assert scrub._scrub_secrets("abc1234 localm") == "abc1234 localm"


def test_a_saved_key_that_cannot_be_read_is_warned_about(monkeypatch):
    from localm import model_source_credentials as store
    from localm.debuglog import logger
    warned = []
    monkeypatch.setattr(logger, "warning", lambda *a, **k: warned.append(a))
    monkeypatch.setattr(store, "_unreadable_warned", False, raising=False)
    store.credentials_path().write_text("[]", encoding="utf-8")
    scrub._scrub_secrets("one")
    scrub._scrub_secrets("two")
    said = [a[0] % a[1:] for a in warned]
    assert sum("not removed from reports" in line for line in said) == 1

def test_the_store_file_is_read_again_only_when_it_changes(monkeypatch):
    from localm import model_source_credentials as store
    set_credentials({"openai_api_key": "PLAINCANARY-first-key"})
    reads = []
    real = store._read_all_checked
    monkeypatch.setattr(store, "_read_all_checked",
                        lambda: reads.append(1) or real())
    for _ in range(50):
        assert scrub._scrub_secrets("a PLAINCANARY-first-key b") == "a <redacted> b"
    assert len(reads) <= 1
    set_credentials({"openai_api_key": "PLAINCANARY-the-second-key"})
    reads.clear()
    assert scrub._scrub_secrets("PLAINCANARY-the-second-key") == "<redacted>"
    assert scrub._scrub_secrets("PLAINCANARY-the-second-key") == "<redacted>"
    assert len(reads) == 1
