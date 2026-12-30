# SPDX-License-Identifier: AGPL-3.0-or-later
"""A memory job works on the memory of the key that made it; a job of the owner, of the
terminal and one from before any key work on the owner's."""

from __future__ import annotations

import json
import time

import pytest

from localm.plugins.builtin.jobs import runner
from localm.plugins.builtin.jobs.store import Job
from localm.plugins.builtin.memory import plug

FACT = {"text": "The user lives in Bremen", "confidence": 0.9}


class _Engine:
    display_name = "m"
    loaded = True
    active_requests = 0


@pytest.fixture
def home(tmp_path, monkeypatch):
    import localm.config as cfg
    monkeypatch.setenv("LOCALM_HOME", str(tmp_path))
    monkeypatch.setenv("LOCALM_MODE", "log")
    monkeypatch.setattr(cfg, "HOME_DIR", tmp_path)
    monkeypatch.setattr(cfg, "CONFIG_FILE", tmp_path / "config.json")
    monkeypatch.setattr(plug, "_embed_fn", lambda: None)
    monkeypatch.setattr("localm.plugins.lookup.is_available", lambda name: name == "memory")
    (tmp_path / "sessions").mkdir()
    now = time.time() * 1000
    monkeypatch.setattr(plug, "_LOADED_MS", now - 60_000)
    monkeypatch.setattr("localm.inference.background_generation.background_complete",
                        lambda eng, prompt, **kw: json.dumps({"facts": [FACT]}))
    return tmp_path


def _said_with(key_hash):
    """What a key said, in the session log; None for the owner."""
    from localm.memory import key_code
    code, now = key_code(key_hash), time.time() * 1000
    (plug._home() / "sessions" / "2026-01-01_1_a_server.jsonl").write_text("".join(json.dumps(r) + "\n" for r in (
        {"t": now, "turn": 0, "type": "user", "data": {"content": "I live in Bremen.", "by": code}},
        {"t": now + 1, "turn": 0, "type": "llm", "data": {"content": "Good to know.", "by": code}})), encoding="utf-8")


def _run(owner=None, **more):
    job = Job(name="t", task_kind="memory", prompt="", schedule_kind="interval", schedule=60, owner=owner, **more)
    return runner._run_memory(job, engine=_Engine())


def _knows(principal) -> bool:
    return any("Bremen" in r.text for r in plug._chat_store(principal).all())


def _key(*scopes):
    from localm import auth
    return auth._hash_key(auth.create_key("k", list(scopes), allow_privileged=True)["key"])


def test_a_limited_key_s_job_fills_that_key_s_memory(home):
    key = _key("jobs", "memory", "chat")
    _said_with(key)
    assert "added 1 fact" in _run(key)
    assert _knows(key)
    assert not _knows(None)


def test_a_job_from_before_any_key_and_one_of_the_owner_fill_the_owner_s(home, monkeypatch):
    monkeypatch.setattr(runner, "_remember_owner_key_job", lambda job: None)
    _key("jobs", "memory")
    _said_with(None)
    assert "added 1 fact" in _run(None)
    assert _knows(None)


@pytest.mark.parametrize("made_by", ["the owner key", "an admin key"])
def test_the_owner_s_keys_share_the_owner_s_memory(home, made_by):
    if made_by == "an admin key":
        assert runner._memory_of(Job(name="t", task_kind="memory", prompt="", schedule_kind="interval",
                                     schedule=60, owner=_key("admin"))) is None
    else:
        _said_with(None)
        assert "added 1 fact" in _run("0" * 64, owner_is_owner_key=True)
        assert _knows(None)


def test_a_key_that_is_gone_never_counts_as_the_owner(home):
    _said_with(None)
    assert _run("f" * 64) and not _knows(None)
