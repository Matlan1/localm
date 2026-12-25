# SPDX-License-Identifier: AGPL-3.0-or-later
"""What the memory window asks of the server: a fact comes back as it was, privacy mode lets a
fact be deleted and nothing else, and what was read is read again only when asked for."""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import time
import types

import pytest
from fastapi import HTTPException
from pydantic import ValidationError

from localm.memory import MemoryRecord, position
from localm.plugins.builtin.memory import plug

NOW = time.time() * 1000 - 3_600_000
FACTS = {"nurse": "User is a nurse in Leeds.", "tennis": "User plays tennis on Friday."}
NURSE = [{"role": "user", "content": "I'm a nurse in Leeds."}, {"role": "assistant", "content": "Nice."}]
TENNIS = [{"role": "user", "content": "I play tennis on Friday."}, {"role": "assistant", "content": "Good."}]


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCALM_HOME", str(tmp_path))
    monkeypatch.setenv("LOCALM_MODE", "log")
    for name, value in (("_home", lambda: tmp_path), ("_embed_fn", lambda: None), ("_LOADED_MS", NOW),
                        ("_fill_vectors_later", lambda _store: None), ("_reload_if_unloaded", _nothing),
                        ("_live_engine", lambda: types.SimpleNamespace(loaded=True))):
        monkeypatch.setattr(plug, name, value)
    monkeypatch.setattr("localm.inference.http_server.driving_engine", lambda _e: contextlib.nullcontext())
    (tmp_path / "sessions").mkdir()
    return tmp_path


async def _nothing(*_a, **_kw):
    return None


@pytest.fixture
def read(monkeypatch):
    """The transcripts the model was given."""
    seen = []

    def model(_engine, prompt, **_kw):
        if '"facts"' not in prompt:
            return "{}"
        seen.append(prompt.split("=== conversation ===\n")[-1].split("\n=== end ===")[0])
        return json.dumps({"facts": [{"fact": f, "confidence": 0.9} for w, f in FACTS.items() if w in seen[-1]]})
    monkeypatch.setattr("localm.inference.background_generation.background_complete", model)
    return seen


def _log(home, name, at, text):
    path = home / "sessions" / f"{name}.jsonl"
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps({"t": NOW + at, "type": "user", "data": {"content": text}}) + "\n")
    os.utime(path, ((NOW + at) / 1000,) * 2)


def _press(rows, **more):
    return asyncio.run(plug.memory_consolidate(plug.MemoryConsolidate(messages=rows, **more), None))


def _items():
    return [i for i in asyncio.run(plug.memory_get(None))["items"] if i["kind"] == "semantic"]


def _delete_all():
    for item in _items():
        asyncio.run(plug.memory_delete(item["id"], None))


def _automatic_pass():
    from localm.inference import background_generation
    plug.synthesize_memory(lambda p: background_generation.background_complete(None, p))


def test_a_chat_that_was_read_by_itself_is_read_again_only_when_asked(home, read):
    _log(home, "s1", 1, NURSE[0]["content"])
    _automatic_pass()
    _delete_all()
    assert _press(NURSE) == {"status": "ask", "reason": "already_read", "added": 0, "read": 1}
    assert len(read) == 1 and _items() == []
    assert _press(NURSE, again=True)["added"] == 1 and [i["text"] for i in _items()] == [FACTS["nurse"]]


def test_of_a_chat_that_was_read_in_part_only_the_new_is_read(home, read):
    _log(home, "s1", 1, NURSE[0]["content"])
    _automatic_pass()
    _delete_all()
    answer = _press(NURSE + TENNIS)
    assert answer["status"] == "ok" and answer["read"] == 2
    assert read[1:] == ["Assistant: Nice.\nUser: I play tennis on Friday."]
    assert [i["text"] for i in _items()] == [FACTS["tennis"]]
    _delete_all()
    assert _press(NURSE + TENNIS, read=answer["read"])["status"] == "ask" and len(read) == 2


def test_a_fact_asked_for_and_deleted_does_not_come_back_without_a_question(home, read):
    chat = [{"role": "user", "content": "Remember that I like tea."}, {"role": "assistant", "content": "Ok."}]
    _press(chat)
    assert "I like tea" in [i["text"] for i in _items()]
    _delete_all()
    assert _press(chat, read=1)["status"] == "ask" and _items() == []


@pytest.mark.parametrize("kept_from", [True, False])
def test_a_chat_from_before_the_memory_learned_is_read_without_a_question(home, read, kept_from):
    _log(home, "s1", -90_000, NURSE[0]["content"])
    path = plug._chat_store(None).path
    position.read_up_to(path, "logs", NOW)
    if not kept_from:
        position._file(path).write_text(json.dumps({"logs": {"at": NOW, "tries": 0, "marks": []}}))
    assert _press(NURSE)["status"] == ("ok" if kept_from else "ask")


def test_without_a_chat_the_saved_ones_are_read_on_and_then_it_asks(home, read):
    assert _press(None)["reason"] == "no_sessions"
    _log(home, "s1", 1, NURSE[0]["content"])
    assert _press(None)["added"] == 1
    _delete_all()
    assert _press([])["status"] == "ask" and _items() == []
    assert _press(None, again=True)["added"] == 1


def test_a_deleted_fact_comes_back_as_it_was_and_in_its_place(home):
    store = plug._chat_store(None)
    long = "The garden. " * 200
    for n, (text, source) in enumerate((("I like tea", "user"), (long, "synth"), ("I live in Leeds", "user"))):
        store.add(MemoryRecord(text=text, source=source, importance=0.4, uses=3, created=100.0 + n, updated=200.0 + n), any_length=True)
    before = _items()
    asyncio.run(plug.memory_delete(before[1]["id"], None))
    assert len(_items()) == 2
    assert asyncio.run(plug.memory_back(plug.MemoryBack(**before[1]), None))["status"] == "back"
    assert _items() == before
    assert asyncio.run(plug.memory_back(plug.MemoryBack(**before[1]), None))["status"] == "exists" and _items() == before


def test_a_full_memory_refuses_what_should_come_back(home, monkeypatch):
    monkeypatch.setattr("localm.memory.store.N_MAX", 1)
    plug._chat_store(None).add(MemoryRecord(text="I like tea", source="user"))
    with pytest.raises(HTTPException) as refused:
        asyncio.run(plug.memory_back(plug.MemoryBack(id="0" * 16, text="I live in Leeds"), None))
    assert refused.value.status_code == 413 and len(_items()) == 1


@pytest.mark.parametrize("wrong", [{"id": "../x"}, {"text": ""}, {"text": "x" * 20_001}, {"source": "admin"},
                                   {"created": float("inf")}, {"importance": 7}])
def test_what_comes_back_has_to_be_a_fact(wrong):
    with pytest.raises(ValidationError):
        plug.MemoryBack(**{"id": "0" * 16, "text": "I like tea", **wrong})


@pytest.mark.parametrize("recall", [True, False])
def test_privacy_mode_lets_a_fact_be_deleted_and_nothing_else(home, monkeypatch, recall):
    tea = plug._chat_store(None).add(MemoryRecord(text="I like tea", source="user"))
    monkeypatch.setenv("LOCALM_MODE", "privacy")
    monkeypatch.setattr("localm.config.load_config", lambda *_a, **_kw: {"memory_recall_in_privacy": recall})
    seen = asyncio.run(plug.memory_get(None))
    assert (seen["writable"], seen["recall"], len(seen["items"])) == (False, recall, 1)
    item = seen["items"][0]
    for change in (plug.memory_back(plug.MemoryBack(**item), None), plug.memory_append(plug.MemoryAppend(text="x"), None),
                   plug.memory_patch(tea.id, plug.MemoryPatch(text="x"), None), plug.memory_consolidate(None, None),
                   plug.memory_put(plug.MemoryUpdate(text="", base="- I like tea"), None)):
        with pytest.raises(HTTPException) as refused:
            asyncio.run(change)
        assert refused.value.status_code == 403
    assert asyncio.run(plug.memory_delete(tea.id, None))["status"] == "deleted"
    assert not [p for p in home.rglob("*") if p.is_file() and b"I like tea" in p.read_bytes()]
