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


def _log(home, name, at, text, kind="user"):
    path = home / "sessions" / f"{name}.jsonl"
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps({"t": NOW + at, "type": kind, "data": {"content": text[:2000]}}) + "\n")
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


def _marks(*rows):
    return [position.mark(r["content"]) for r in rows]


def test_a_chat_that_was_read_by_itself_is_read_again_only_when_asked(home, read):
    _log(home, "s1", 1, NURSE[0]["content"])
    _automatic_pass()
    _delete_all()
    assert _press(NURSE) == {"status": "ask", "reason": "already_read", "added": 0}
    assert len(read) == 1 and _items() == []
    answer = _press(NURSE, again=True)
    assert (answer["added"], answer["read"], answer["more"]) == (1, _marks(NURSE[0]), False)
    assert [i["text"] for i in _items()] == [FACTS["nurse"]]


def test_of_a_chat_that_was_read_in_part_only_the_new_is_read(home, read):
    _log(home, "s1", 1, NURSE[0]["content"])
    _automatic_pass()
    _delete_all()
    answer = _press(NURSE + TENNIS)
    assert answer["status"] == "ok" and answer["read"] == _marks(TENNIS[0])
    assert read[1:] == ["Assistant: Nice.\nUser: I play tennis on Friday."]
    assert [i["text"] for i in _items()] == [FACTS["tennis"]]
    _delete_all()
    assert _press(NURSE + TENNIS, read=answer["read"])["status"] == "ask" and len(read) == 2


def test_an_edited_message_is_new_and_the_others_stay_read(home, read):
    chat = [{"role": "user", "content": "How do I bake bread for a big family?"}, {"role": "assistant", "content": "So."}] + TENNIS
    known = _press(chat)["read"]
    assert len(known) == 2
    position._file(plug._chat_store(None).path).unlink()
    assert _press([NURSE[0], chat[1], *TENNIS], read=known)["read"] == _marks(NURSE[0])
    assert "tennis" not in read[-1]


def test_a_long_chat_is_read_in_portions_and_nothing_is_left_out(home, read):
    chat = [m for n in range(20) for m in ({"role": "user", "content": f"Message {n}. " + "I walk by the sea. " * 60},
                                          {"role": "assistant", "content": "Fine."})]
    known, more = [], True
    while more:
        answer = _press(chat, read=known)
        known += answer["read"]
        more = answer["more"]
        assert len(read) < 10
    assert len(read) > 1 and all(len(text) <= 8000 for text in read)
    assert [sum(f"Message {n}. " in text for text in read) for n in range(20)] == [1] * 20
    assert _press(chat, read=known)["status"] == "ask"
    again = _press(chat, again=True)
    assert again["more"] is True and _press(chat, again=True, read=again["read"])["read"][0] not in again["read"]


def test_two_messages_without_a_reply_are_known_from_the_log(home, read):
    _log(home, "s1", 1, "I'm a nurse in Leeds.\n\nWhat do I cook today?")
    _automatic_pass()
    _delete_all()
    assert _press([NURSE[0], {"role": "user", "content": "What do I cook today?"}])["status"] == "ask"


@pytest.mark.parametrize("before", ["Are you a vegetarian?", "<think>Hm.</think>Are you a vegetarian? " + "Tell me. " * 900])
def test_a_short_answer_is_left_out_after_the_same_question_only(home, read, before):
    _log(home, "s1", 1, "Shall we begin with the garden, then?")
    _log(home, "s1", 2, before, "llm")
    _log(home, "s1", 3, "Yes.")
    _automatic_pass()
    asked = [{"role": "assistant", "content": before}, {"role": "user", "content": "Yes."}]
    other = [{"role": "assistant", "content": "Do you live in Leeds?"}, {"role": "user", "content": "Yes."}]
    assert _press(asked)["status"] == "ask"
    known = _press(other)
    assert known["status"] == "ok" and read[-1] == "Assistant: Do you live in Leeds?\nUser: Yes."
    _log(home, "s2", 4, "Do you like tennis?", "llm")
    _log(home, "s2", 5, "Yes.")
    _automatic_pass()
    assert read[-1] == "Assistant: Do you like tennis?\nUser: Yes."


def test_a_long_message_is_known_from_the_log_that_holds_its_beginning(home, read):
    long = "  I'm a nurse in Leeds.\n\n" + "The garden   is wide.\n" * 300
    _log(home, "s1", 1, long)
    _automatic_pass()
    _delete_all()
    chat = [{"role": "user", "content": long}]
    assert _press(chat)["status"] == "ask" and _items() == []
    after = [*chat, {"role": "user", "content": TENNIS[0]["content"]}]
    assert _press(after)["read"][0] == _marks(TENNIS[0])[0] and "nurse" not in read[-1]


def test_a_pass_does_not_read_what_the_button_has_read(home, read):
    chat = [NURSE[0], {"role": "user", "content": "What do I cook today?"}]
    _press(chat)
    _delete_all()
    _log(home, "s1", 1, "I'm a nurse in Leeds.\n\nWhat do I cook today?")
    _automatic_pass()
    assert len(read) == 1 and _items() == []


def test_a_fact_asked_for_and_deleted_does_not_come_back_without_a_question(home, read):
    ctx = types.SimpleNamespace(state={}, principal=None, scopes=())
    chat = [{"role": "user", "content": "Remember that I like tea."}]
    plug._remember_explicit(chat, ctx)
    _log(home, "s1", 1, chat[0]["content"])
    assert "I like tea" in [i["text"] for i in _items()]
    _delete_all()
    _automatic_pass()
    assert read == [] and _press(chat)["status"] == "ask" and _items() == []


def test_a_message_that_asks_for_more_than_was_saved_is_still_read(home, read):
    ctx = types.SimpleNamespace(state={}, principal=None, scopes=())
    text = "Remember that I like tea. By the way, I'm a nurse in Leeds and need a recipe."
    plug._remember_explicit([{"role": "user", "content": text}], ctx)
    if not ctx.state["memory_saved"].get("rest"):
        pytest.skip("the whole message was saved")
    _log(home, "s1", 1, text)
    _automatic_pass()
    assert len(read) == 1


def test_what_was_passed_over_was_not_read(home, read, monkeypatch):
    path = plug._chat_store(None).path
    position.read_up_to(path, "logs", NOW)
    monkeypatch.setattr(position, "_now", lambda: NOW + 100)
    position.follow(path, "logs", NOW, False)
    _log(home, "s1", 50, NURSE[0]["content"])
    monkeypatch.setattr(position, "_now", lambda: NOW + 200)
    position.follow(path, "logs", NOW, True)
    _automatic_pass()
    assert read == [] and _press(NURSE)["status"] == "ok"


def test_a_chat_without_words_of_the_user_asks_the_model_nothing(home, read):
    picture = {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "x"}}]}
    assert _press([picture, {"role": "assistant", "content": "A nurse."}])["status"] == "skipped" and read == []


def test_a_pass_that_was_skipped_has_read_nothing(home, monkeypatch, read):
    monkeypatch.setattr(plug, "synthesize_memory", lambda *_a, **_kw: {"status": "skipped", "reason": "privacy", "added": 0})
    assert "read" not in _press(NURSE)
    assert not position.marks(plug._chat_store(None).path, "logs")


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
    for text, source, kind, created in (("I like tea", "user", "semantic", 300.0), (long.strip(), "synth", "semantic", 100.0),
                                        ("Talked about bread", "synth", "episodic", 200.0), ("I live in Leeds", "user", "semantic", 50.0)):
        store.add(MemoryRecord(text=text, source=source, kind=kind, importance=0.4, uses=3, created=created, updated=400.0,
                               last_used=500.0, meta={"session": "s1", "judged": True}), any_length=True)
    before = [r.to_dict() for r in plug._chat_store(None).all()]
    for fact in before:
        gone = asyncio.run(plug.memory_delete(fact["id"], None))
        assert gone["item"] == fact and len(plug._chat_store(None).all()) == 3
        assert asyncio.run(plug.memory_back(plug.MemoryBack(**gone["item"], next=gone["next"]), None))["status"] == "back"
        assert [r.to_dict() for r in plug._chat_store(None).all()] == before
    assert asyncio.run(plug.memory_back(plug.MemoryBack(**before[1]), None))["status"] == "exists"
    assert asyncio.run(plug.memory_delete("0" * 16, None)) == {"status": "absent", "id": "0" * 16}


def test_a_full_memory_refuses_what_should_come_back(home, monkeypatch):
    monkeypatch.setattr("localm.memory.store.N_MAX", 1)
    plug._chat_store(None).add(MemoryRecord(text="I like tea", source="user"))
    with pytest.raises(HTTPException) as refused:
        asyncio.run(plug.memory_back(plug.MemoryBack(id="0" * 16, text="I live in Leeds"), None))
    assert refused.value.status_code == 413 and len(_items()) == 1


@pytest.mark.parametrize("wrong", [{"id": "../x"}, {"text": ""}, {"text": " \n"}, {"text": "x" * 200_001}, {"meta": {"a": ["b"]}}, {"source": "admin"},
                                   {"created": float("inf")}, {"importance": 7}])
def test_what_comes_back_has_to_be_a_fact(wrong):
    with pytest.raises(ValidationError):
        plug.MemoryBack(**{"id": "0" * 16, "text": "I like tea", **wrong})


def test_a_memory_that_is_switched_off_is_not_said_to_be_used(home, monkeypatch):
    assert asyncio.run(plug.memory_get(None))["recall"] is True
    monkeypatch.setattr("localm.config.load_config", lambda *_a, **_kw: {"memory_enabled": False})
    assert asyncio.run(plug.memory_get(None))["recall"] is False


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
