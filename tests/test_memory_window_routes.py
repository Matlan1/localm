# SPDX-License-Identifier: AGPL-3.0-or-later
"""What the memory window asks of the server: a fact comes back as it was, privacy mode lets a
fact be deleted and nothing else, and what was read is read again only when asked for."""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import threading
import time
import types

import pytest
from fastapi import HTTPException
from pydantic import ValidationError

from localm.audit import AuditLog
from localm.inference.http_server import _audit_exchange, _protocol_messages_to_dicts
from localm.inference.protocol import Message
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


def _log(home, name, at, *said, reply="", then=None):
    """What the server writes when the chat *said* (user texts, or whole rows) gets *reply*;
    *then* happens while the model answers."""
    path = home / "sessions" / f"{name}.jsonl"

    def write(kind, data):
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps({"t": NOW + at + (kind == "llm") / 2, "type": kind, "data": data}) + "\n")
    log = types.SimpleNamespace(_write=write)
    log.user, log.llm = types.MethodType(AuditLog.user, log), types.MethodType(AuditLog.llm, log)
    rows = _protocol_messages_to_dicts([Message(**(_said(r) if isinstance(r, str) else r)) for r in said])
    (then or (lambda: None))()
    _audit_exchange(log, None, rows, reply)
    os.utime(path, ((NOW + at + 0.5) / 1000,) * 2)


def _said(text):
    return {"role": "user", "content": text}


def _replied(text):
    return {"role": "assistant", "content": text}


def _press(rows, **more):
    return asyncio.run(plug.memory_consolidate(plug.MemoryConsolidate(messages=rows, **more), None))


def _items():
    return [i for i in asyncio.run(plug.memory_get(None))["items"] if i["kind"] == "semantic"]


def _delete_all():
    for item in _items():
        asyncio.run(plug.memory_delete(item["id"], None))


def _automatic_pass():
    from localm.inference import background_generation
    plug.synthesize_memory(lambda p: background_generation.background_complete(None, p), by_itself=True)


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
    _log(home, "s1", 1, NURSE[0]["content"] + "\n\nWhat do I cook today?")
    _automatic_pass()
    _delete_all()
    chat = [NURSE[0], _said("What do I cook today?")]
    assert _press(chat)["status"] == "ask"
    assert _press([*chat, TENNIS[0]])["status"] == "ok" and read[-1] == "User: I play tennis on Friday."


THOUGHTS = "<think>" + "Hm. " * 900 + "</think>"


@pytest.mark.parametrize("before", ["Are you a vegetarian?", THOUGHTS + "Are you a vegetarian?", "Are you one? " + "Tell me. " * 900])
def test_a_short_answer_is_known_by_the_question_before_it(home, read, before):
    _log(home, "s1", 1, "Shall we begin with the garden, then?", reply=before)
    _log(home, "s1", 2, "Shall we begin with the garden, then?", _replied(before), "Yes.")
    _automatic_pass()
    shown = _replied(before.replace(THOUGHTS, ""))
    assert _press([shown, _said("Yes.")])["status"] == "ask"
    assert _press([_replied("Do you live in Leeds?"), _said("Yes.")])["status"] == "ok"
    assert read[-1] == "Assistant: Do you live in Leeds?\nUser: Yes."
    _log(home, "s1", 4, _replied("Do you like tennis?"), "Yes.")
    _automatic_pass()
    assert read[-1].endswith("User: Yes.")


@pytest.mark.parametrize("first", ["button", "pass"])
def test_a_short_fact_in_the_second_chat_of_a_log_does_not_come_back(home, read, first):
    chat = [_said("I'm a nurse."), _replied("Nice.")]
    _log(home, "s1", 1, "How do I bake bread for a big family?", reply="With flour.")
    if first == "button":
        _press(chat)
    _log(home, "s1", 2, chat[0], reply="Nice.")
    if first == "pass":
        _automatic_pass()
    assert [i["text"] for i in _items()] == [FACTS["nurse"]]
    _delete_all()
    _automatic_pass()
    assert _press(chat)["status"] == "ask" and _items() == []


def test_a_reply_made_anew_does_not_teach_a_deleted_fact_again(home, read):
    _log(home, "s1", 1, NURSE[0], reply="Nice.")
    _automatic_pass()
    _delete_all()
    _log(home, "s2", 2, {**NURSE[0], "again": True}, reply="Great.")
    _automatic_pass()
    assert len(read) == 1 and _items() == []


@pytest.mark.parametrize("where", ["this chat", "another chat"])
def test_the_same_words_said_again_are_learned_again(home, read, where):
    _log(home, "s1", 1, NURSE[0], reply="Nice.")
    _automatic_pass()
    _delete_all()
    _log(home, "s1", 2, *(NURSE if where == "this chat" else []), NURSE[0], reply="Nice.")
    _automatic_pass()
    assert len(read) == 2 and [i["text"] for i in _items()] == [FACTS["nurse"]]


def test_a_message_sent_again_that_was_never_read_is_read(home, read):
    _log(home, "s1", 1, {**NURSE[0], "again": True}, reply="Nice.")
    _automatic_pass()
    assert [i["text"] for i in _items()] == [FACTS["nurse"]]


def test_a_log_line_from_before_the_marks_is_known_by_its_words(home, read):
    def before(at):
        _log(home, "s1", at, NURSE[0], reply="Nice.")
        path = home / "sessions" / "s1.jsonl"
        lines = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        for line in lines:
            line["data"].pop("mark", None)
        path.write_text("".join(json.dumps(line) + "\n" for line in lines), encoding="utf-8")
        os.utime(path, ((NOW + at + 0.5) / 1000,) * 2)
    before(1)
    _automatic_pass()
    _delete_all()
    assert _press(NURSE)["status"] == "ask"
    before(2)
    _automatic_pass()
    assert [i["text"] for i in _items()] == [FACTS["nurse"]]


def test_a_long_message_is_known_from_the_log_that_holds_its_beginning(home, read):
    long = " " * 150 + "I'm a nurse in Leeds.\n\n" + "The garden   is wide.\n" * 300
    _log(home, "s1", 1, long)
    _automatic_pass()
    _delete_all()
    assert _press([_said(long)])["status"] == "ask" and _items() == []
    assert _press([_said(long), TENNIS[0]])["status"] == "ok" and read[-1] == "User: I play tennis on Friday."


def test_a_fact_asked_for_and_deleted_does_not_come_back_without_a_question(home, read):
    ctx = types.SimpleNamespace(state={}, principal=None, scopes=())
    chat = [{"role": "user", "content": "Remember that I like tea."}]
    plug._remember_explicit(chat, ctx)
    _log(home, "s1", 1, chat[0]["content"])
    assert "I like tea" in [i["text"] for i in _items()]
    _delete_all()
    _automatic_pass()
    assert read == [] and _press(chat)["status"] == "ask" and _items() == []


@pytest.mark.parametrize("between", [" By the way, ", "\n\n", "\n \n"])
def test_a_message_that_says_more_than_was_saved_is_still_read(home, read, between):
    ctx = types.SimpleNamespace(state={}, principal=None, scopes=())
    text = f"Remember that I like tea.{between}I'm a nurse in Leeds and I have two kids."
    plug._remember_explicit([_said(text)], ctx)
    _log(home, "s1", 1, text)
    _automatic_pass()
    assert len(read) == 1 and "nurse" in read[0]


def test_a_new_memory_that_begins_with_a_request_does_not_read_older_logs(home, read):
    _log(home, "old", -90_000, NURSE[0]["content"])
    plug._remember_explicit([_said("Remember that I like tea.")], types.SimpleNamespace(state={}, principal=None, scopes=()))
    _automatic_pass()
    assert read == [] and [i["text"] for i in _items()] == ["I like tea"]


@pytest.mark.parametrize("first", ["pass", "button"])
def test_the_button_and_the_automatic_pass_learn_a_fact_once(home, monkeypatch, first):
    _log(home, "s1", 1, NURSE[0], reply="Nice.")
    asked, answers, begun, go_on = [], [], threading.Event(), threading.Event()

    def model(_engine, prompt, **_kw):
        if '"facts"' not in prompt:
            return "{}"
        asked.append(threading.current_thread().name)
        begun.set()
        assert go_on.wait(20)
        return json.dumps({"facts": [{"fact": f"{FACTS['nurse'][:-1]}, number {len(asked)}.", "confidence": 0.9}]})
    monkeypatch.setattr("localm.inference.background_generation.background_complete", model)
    runs = {"pass": _automatic_pass, "button": lambda: answers.append(_press(NURSE))}
    threads = [threading.Thread(target=runs[name], daemon=True) for name in sorted(runs, key=lambda n: n != first)]
    threads[0].start()
    assert begun.wait(20)
    threads[1].start()
    threads[1].join(0.5)
    waited = threads[1].is_alive() and len(asked) == 1
    go_on.set()
    for thread in threads:
        thread.join(20)
    assert not any(thread.is_alive() for thread in threads)
    assert waited and len(asked) == 1 and len(_items()) == 1
    assert answers[0]["status"] == ("ask" if first == "pass" else "ok")
    assert _press(NURSE)["status"] == "ask"


def test_a_part_the_model_cannot_answer_does_not_block_the_rest(home, monkeypatch):
    seen = []

    def model(_engine, prompt, **_kw):
        if '"facts"' not in prompt:
            return "{}"
        seen.append("tennis" in prompt)
        return json.dumps({"facts": [{"fact": FACTS["tennis"], "confidence": 0.9}]}) if seen[-1] else "I cannot."
    monkeypatch.setattr("localm.inference.background_generation.background_complete", model)
    chat = [m for n in range(6) for m in (_said(f"Message {n}. " + "I walk by the sea. " * 80), _replied("Fine."))] + TENNIS
    for _ in range(position.MAX_TRIES):
        with pytest.raises(HTTPException) as failed:
            _press(chat)
        assert failed.value.status_code == 500
    assert not any(seen)
    assert _press(chat)["facts"] == [FACTS["tennis"]] and seen[-1]


@pytest.fixture
def switch(monkeypatch):
    """The two switches of the memory, as every program that writes a log reads them."""
    on = {"memory_enabled": True, "memory_auto_consolidate": True}
    monkeypatch.setattr("localm.config.load_config", lambda *_a, **_kw: dict(on))
    monkeypatch.setattr("localm.config.load_config_checked", lambda: (dict(on), on.get("readable", True)))
    monkeypatch.setattr("localm.plugins.lookup.is_available", lambda _name: True)
    return on


OFF = [{"memory_auto_consolidate": False}, {"memory_enabled": False}]


@pytest.mark.parametrize("off", OFF)
def test_what_is_said_while_learning_is_off_is_not_learned_by_itself(home, read, switch, off):
    switch.update(off)
    _log(home, "s1", 1, NURSE[0], reply="A nurse, nice.")
    switch.update(dict.fromkeys(off, True))
    _log(home, "s1", 2, TENNIS[0], reply="Good.")
    _automatic_pass()
    assert read == ["User: I play tennis on Friday."] and [i["text"] for i in _items()] == [FACTS["tennis"]]
    assert _press([_said("Hello there, how are you today?"), _replied("Fine."), *NURSE])["added"] == 1


@pytest.mark.parametrize("off", OFF)
def test_what_was_said_before_the_switch_went_off_is_still_learned(home, read, switch, off):
    _log(home, "s1", 1, NURSE[0], reply="Nice.")
    for at in (2, 4):
        switch.update(off)
        _log(home, "s1", at, f"I have {at} cats at home, by the way.", reply="Sweet.")
        switch.update(dict.fromkeys(off, True))
        _log(home, "s1", at + 1, f"What do I cook on day {at}, please?", reply="Rice.")
    _log(home, "s1", 6, TENNIS[0])
    _automatic_pass()
    assert len(read) == 1 and "cats" not in read[0] and "Sweet" not in read[0]
    assert "nurse" in read[0] and "tennis" in read[0] and read[0].count("What do I cook") == 2


def test_the_summary_of_a_session_leaves_out_what_was_said_while_learning_was_off(home, switch):
    _log(home, "s1", 1, "We repair the bicycle of my sister.", reply="Take the wheel off.")
    switch["memory_auto_consolidate"] = False
    _log(home, "s1", 2, "I have diabetes.", reply="Diabetes needs care.")
    switch["memory_auto_consolidate"] = True
    _log(home, "s1", 3, "Now the brake.", reply="Loosen the cable.")
    path = home / "sessions" / "s1.jsonl"
    text = plug._session_text(path, by_itself=True)
    assert "iabetes" not in text and "bicycle" in text and text.endswith("Loosen the cable.")
    assert "I have diabetes." in plug._session_text(path)
    prompts = []
    os.utime(path, (1_000_000, 1_000_000))
    plug.synthesize_memory(lambda p: prompts.append(p) or "{}", by_itself=True)
    assert any("bicycle" in p for p in prompts) and not any("iabetes" in p for p in prompts)


@pytest.mark.parametrize("off", OFF)
def test_the_switch_counts_as_it_was_when_the_message_came(home, read, switch, off):
    switch.update(off)
    _log(home, "s1", 1, NURSE[0], reply="Nice.", then=lambda: switch.update(dict.fromkeys(off, True)))
    _log(home, "s1", 2, TENNIS[0], reply="Good.", then=lambda: switch.update(off))
    switch.update(dict.fromkeys(off, True))
    _automatic_pass()
    assert read == ["User: I play tennis on Friday."]


def test_a_message_said_while_learning_was_off_stays_out_when_its_reply_is_made_anew(home, read, switch):
    switch["memory_auto_consolidate"] = False
    _log(home, "s1", 1, NURSE[0], reply="Nice.")
    switch["memory_auto_consolidate"] = True
    _log(home, "s1", 2, {**NURSE[0], "again": True}, reply="Great.")
    _automatic_pass()
    assert read == [] and _items() == []


def test_the_pass_after_a_reply_leaves_out_what_was_said_while_learning_was_off(home, read, switch, monkeypatch):
    monkeypatch.setattr(plug, "_stop", threading.Event())
    switch["memory_auto_consolidate"] = False
    _log(home, "s1", 1, NURSE[0], reply="Nice.")
    switch["memory_auto_consolidate"] = True
    _log(home, "s1", 2, TENNIS[0], reply="Good.")
    plug._auto_consolidate_bg()
    assert read == ["User: I play tennis on Friday."]


def _job():
    from localm.plugins.builtin.jobs import runner
    from localm.plugins.builtin.jobs.store import Job
    return runner._run_memory(Job(name="t", task_kind="memory", prompt="", schedule_kind="interval", schedule=60),
                              engine=types.SimpleNamespace(loaded=True))


def test_a_job_leaves_out_what_was_said_while_learning_was_off_once_it_is_on(home, read, switch):
    switch["memory_auto_consolidate"] = False
    _log(home, "s1", 1, NURSE[0], reply="Nice.")
    switch["memory_auto_consolidate"] = True
    _log(home, "s1", 2, TENNIS[0], reply="Good.")
    _job()
    assert read == ["User: I play tennis on Friday."]
    assert _press(NURSE)["added"] == 1


def test_a_job_reads_what_is_said_while_learning_is_off(home, read, switch):
    switch["memory_auto_consolidate"] = False
    _log(home, "s1", 1, NURSE[0], reply="Nice.")
    _job()
    assert [i["text"] for i in _items()] == [FACTS["nurse"]]
    _delete_all()
    assert _press(NURSE)["status"] == "ask" and _items() == []


@pytest.mark.parametrize("off", [{}, *OFF, {"readable": False}])
def test_every_log_says_what_was_said_while_learning_was_off(home, switch, monkeypatch, off):
    monkeypatch.setattr("localm.audit._sessions_dir", lambda: home / "sessions")
    switch.update(off)
    log = AuditLog(label="coder")
    log.user("I'm a nurse in Leeds.")
    log._fh.close()
    said = [json.loads(line)["data"] for line in log.path.read_text(encoding="utf-8").splitlines() if '"user"' in line]
    assert said == [{"content": "I'm a nurse in Leeds.", **({"learn": False} if off else {})}]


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


@pytest.mark.parametrize("order", [(0, 1), (1, 0)])
def test_two_deleted_facts_come_back_in_their_places_in_any_order(home, order):
    for n, text in enumerate(("I like tea", "I live in Leeds", "I play tennis", "I have a dog")):
        plug._chat_store(None).add(MemoryRecord(text=text, source="user", created=100.0 + n))
    before = [r.to_dict() for r in plug._chat_store(None).all()]
    gone = [asyncio.run(plug.memory_delete(before[n]["id"], None)) for n in (1, 2)]
    for n in order:
        asyncio.run(plug.memory_back(plug.MemoryBack(**gone[n]["item"], next=gone[n]["next"]), None))
    assert [r.to_dict() for r in plug._chat_store(None).all()] == before


def test_a_full_memory_refuses_what_should_come_back(home, monkeypatch):
    monkeypatch.setattr("localm.memory.store.N_MAX", 1)
    plug._chat_store(None).add(MemoryRecord(text="I like tea", source="user"))
    with pytest.raises(HTTPException) as refused:
        asyncio.run(plug.memory_back(plug.MemoryBack(id="0" * 16, text="I live in Leeds"), None))
    assert refused.value.status_code == 413 and len(_items()) == 1


@pytest.mark.parametrize("wrong", [{"id": "../x"}, {"text": ""}, {"text": " \n"}, {"text": "x" * 200_001}, {"meta": {"a": ["b"]}}, {"source": "admin"},
                                   {"created": float("inf")}, {"last_used": 1.7e12}, {"importance": 7}])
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


def test_the_list_says_how_long_a_fact_can_be(home):
    from localm.memory import MAX_TEXT_LEN
    assert asyncio.run(plug.memory_get(None))["limit"] == MAX_TEXT_LEN


def test_a_learned_fact_that_somebody_changes_is_theirs(home):
    store = plug._chat_store()
    learned = store.add(MemoryRecord(text="User is a nurse.", source="synth", importance=0.4))

    def patch(**fields):
        return asyncio.run(plug.memory_patch(learned.id, plug.MemoryPatch(**fields), None))["item"]
    assert patch(text="User is a nurse.")["source"] == "synth"
    assert patch(importance=0.5)["source"] == "synth"
    changed = patch(text="I am a nurse in Leeds.")
    assert (changed["source"], changed["importance"]) == ("user", 0.8)
    assert patch(text="I am a nurse in York.", importance=0.3)["importance"] == 0.3


def test_a_change_from_an_old_text_leaves_the_newer_one(home):
    store = plug._chat_store()
    fact = store.add(MemoryRecord(text="I like tea.", source="user"))

    def patch(**fields):
        return asyncio.run(plug.memory_patch(fact.id, plug.MemoryPatch(**fields), None))
    assert patch(text="I like coffee.", base="I like tea.")["item"]["text"] == "I like coffee."
    refused = patch(text="I like water.", base="I like tea.")
    assert refused.status_code == 409
    assert json.loads(refused.body)["changed"]["text"] == "I like coffee."
    assert [r.text for r in plug._chat_store().all()] == ["I like coffee."]
    assert patch(text="I like water.")["item"]["text"] == "I like water."


def test_every_known_search_model_has_its_size():
    from localm.inference import embedder
    assert set(embedder.EMBEDDING_FILE_BYTES) == set(embedder.KNOWN_EMBEDDING_MODELS)
