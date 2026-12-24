# SPDX-License-Identifier: AGPL-3.0-or-later
"""A fact is kept as the person said it, or refused with its length: no way in cuts it."""

from __future__ import annotations

import json
import logging
import types

import pytest
from click.testing import CliRunner
from fastapi import FastAPI
from fastapi.testclient import TestClient

from localm.inference.app_assembly.errors import register_exception_handlers
from localm.inference.http_server import _memory_used_header
from localm.memory import (MAX_TEXT_LEN, FactTooLong, MemoryRecord, PendingCorrection, explicit_request,
                           run_consolidation)
from localm.memory.explicit import _MAX_SCAN_CHARS
from localm.plugins.builtin.memory import plug

LONG = "I take " + "x" * MAX_TEXT_LEN + " and the end is 4711"


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setattr("localm.plugins.lookup.is_available", lambda name: True)
    monkeypatch.setenv("LOCALM_MODE", "log")
    monkeypatch.setattr(plug, "_home", lambda: tmp_path)
    monkeypatch.setattr(plug, "_memory_root", lambda: tmp_path / "memory")
    monkeypatch.setattr(plug, "_embed_fn", lambda: None)
    monkeypatch.setattr(plug, "_fill_vectors_later", lambda store: None)
    return plug._request_store(None)


@pytest.fixture
def client(store):
    app = FastAPI()
    app.include_router(plug._router)
    register_exception_handlers(app)
    return TestClient(app)


def _facts():
    return [r.text for r in plug._request_store(None).all()]


def _refused(answer):
    assert answer.status_code == 413
    said = answer.json()
    assert said["too_long"] == {"chars": len(LONG), "limit": MAX_TEXT_LEN, "begins": LONG[:40]}
    assert str(len(LONG)) in said["detail"] and str(MAX_TEXT_LEN) in said["detail"]


def test_every_route_refuses_a_long_fact_and_changes_nothing(client, store):
    kept = store.add(MemoryRecord(text="I like tea", source="user"))
    store.propose_corrections([PendingCorrection(target_id=kept.id, action="update", proposed_text=LONG,
                                                 target_text=kept.text, confidence=0.9)])
    before = store.path.read_bytes()
    base = client.get("/api/memory").json()["text"]
    _refused(client.post("/api/memory/append", json={"text": LONG}))
    _refused(client.patch(f"/api/memory/{kept.id}", json={"text": LONG}))
    _refused(client.put("/api/memory", json={"text": f"{base}\n- I like cake\n- {LONG}", "base": base}))
    _refused(client.post(f"/api/memory/corrections/{store.corrections()[0].id}/accept"))
    assert store.path.read_bytes() == before
    assert len(store.corrections()) == 1 and store.forgotten() == []


@pytest.mark.parametrize("text, begins", [
    ("How we write reports: first the summary and " + "x" * 600, "How we write reports: first the summary"),
    ("Two\nlines and " + "y" * 600, "Two lines and " + "y" * 26), ("z" * 600, "z" * 40)])
def test_the_refusal_names_whole_first_words(text, begins):
    assert FactTooLong(text).begins == begins


def test_a_fact_at_the_limit_is_kept_whole_and_two_that_differ_at_the_end_are_two(client, store):
    one, two = "y" * (MAX_TEXT_LEN - 1) + "A", "y" * (MAX_TEXT_LEN - 1) + "B"
    for text in (one, two):
        assert client.post("/api/memory/append", json={"text": text}).json()["status"] == "appended"
    assert client.post("/api/memory/append", json={"text": two}).json()["status"] == "exists"
    assert _facts() == [one, two]


def test_a_full_memory_of_full_facts_can_be_saved(client, store):
    store.replace([MemoryRecord(text=f"{n:03} " + "w" * (MAX_TEXT_LEN - 4), source="user") for n in range(256)])
    base = client.get("/api/memory").json()["text"]
    assert len(base) > 64_000
    assert client.put("/api/memory", json={"text": base, "base": base}).status_code == 200
    assert client.put("/api/memory", json={"text": base.replace("- 007 ", "- new "), "base": base}).status_code == 200
    assert sum(t.startswith("new ") for t in _facts()) == 1 and len(_facts()) == 256


def test_an_imported_long_fact_stays_whole(client, store, tmp_path):
    (tmp_path / "chat-memory.md").write_text(f"- {LONG}\n- short one\n", encoding="utf-8")
    base = client.get("/api/memory").json()["text"]
    client.post("/api/memory/append", json={"text": "I like tea"})
    assert _facts() == [LONG, "short one", "I like tea"]
    base = client.get("/api/memory").json()["text"]
    client.put("/api/memory", json={"text": base.replace("short one", "shorter"), "base": base})
    assert LONG in _facts() and "shorter" in _facts()


def test_a_long_fact_from_before_can_get_shorter_but_not_longer(client, store):
    old, other = "old " + "z" * 900, "other " + "q" * 900
    for text in (old, other):
        store.add(MemoryRecord(text=text, source="import"), any_length=True)
    ids = {r.text: r.id for r in store.all()}

    def put(before, after):
        base = client.get("/api/memory").json()["text"]
        return client.put("/api/memory", json={"text": base.replace(before, after), "base": base}).status_code

    assert put(old, old + "!") == 413
    assert _facts() == [old, other]
    shorter = "old " + "z" * 700
    assert put(old, shorter) == 200
    assert _facts() == [shorter, other]
    assert {r.text: r.id for r in plug._request_store(None).all()} == {shorter: ids[old], other: ids[other]}
    assert client.patch(f"/api/memory/{ids[other]}", json={"text": other + "!"}).status_code == 413
    assert client.patch(f"/api/memory/{ids[other]}", json={"text": other[:-1]}).status_code == 200
    assert put(shorter, "I like tea") == 200
    assert put("I like tea", LONG) == 413
    assert _facts() == ["I like tea", other[:-1]]


def test_the_store_refuses_before_it_changes_anything(store):
    kept = store.add(MemoryRecord(text="I like tea", source="user"))
    before = store.path.read_bytes()
    with pytest.raises(FactTooLong):
        store.add(MemoryRecord(text=LONG))
    with pytest.raises(FactTooLong):
        store.update(kept.id, text=LONG)
    with pytest.raises(FactTooLong):
        store.replace([MemoryRecord(text="new"), MemoryRecord(text=LONG)])
    assert store.path.read_bytes() == before and [r.text for r in store.all()] == ["I like tea"]


def test_a_learned_fact_that_is_too_long_is_left_out_with_a_line_without_its_text(store, caplog, monkeypatch):
    from localm.debuglog import logger
    monkeypatch.setattr(logger, "propagate", True)
    facts = json.dumps({"facts": [{"fact": LONG, "confidence": 0.9},
                                  {"fact": "User has a dog called Rex", "confidence": 0.9}]})
    with caplog.at_level(logging.INFO, logger=logger.name):
        run_consolidation(store, f"User: I have a dog called Rex and {LONG}", lambda prompt: facts)
    assert _facts() == ["User has a dog called Rex"]
    lines = [r.getMessage() for r in caplog.records if "left out" in r.getMessage()]
    assert len(lines) == 1 and str(len(LONG)) in lines[0] and "4711" not in lines[0]


def _saved(message):
    ctx = types.SimpleNamespace(state={})
    plug._remember_explicit([{"role": "user", "content": message}], ctx)
    return json.loads(_memory_used_header(ctx)["X-Localm-Memory"])["saved"]


def test_the_reply_says_that_a_long_fact_was_not_saved_and_why(store):
    saved = _saved("Remember that " + LONG)
    assert (saved["status"], saved["chars"], saved["limit"]) == ("too_long", len(LONG), MAX_TEXT_LEN)
    assert _facts() == []
    several = _saved(f"Remember that I ride a bike. Remember that {LONG}. Remember that I sing.")
    assert [f["status"] for f in several["facts"]] == ["saved", "too_long", "saved"]
    assert _facts() == ["I ride a bike", "I sing"]


def test_the_reply_names_the_part_that_was_not_saved(store):
    saved = _saved("Remember that I take the blue pill at 8. The white one only with food. Never both together.")
    assert saved == {"text": "I take the blue pill at 8", "status": "saved",
                     "rest": {"text": "The white one only with food. Never both together."}}


@pytest.mark.parametrize("after, rest", [
    ("", ""), (" Thanks!", ""), (" What is the capital of France?", ""), (" Now write me a poem.", ""),
    (" Can you check my mail?", ""), ("\n\nAnother paragraph. More.", ""),
    (" The green one. Fix the bug. It is urgent.", "The green one."),
    (" Thanks! The green one.", "The green one."), (" Remember to buy milk.", "Remember to buy milk."),
])
def test_thanks_questions_and_tasks_are_not_called_unsaved(after, rest):
    assert explicit_request("Remember that I like tea." + after) == (["I like tea"], rest)


def test_german_goes_the_same_way():
    assert explicit_request("Merk dir, dass ich Tee mag. Den gr\u00fcnen. Schreib mir ein Gedicht.") == (
        ["ich Tee mag"], "Den gr\u00fcnen.")


@pytest.mark.parametrize("cut", range(_MAX_SCAN_CHARS - 40, _MAX_SCAN_CHARS + 12))
def test_a_fact_across_the_end_of_the_read_part_is_whole(cut):
    head = " ".join(f"Remember that I like thing {i} " + "y" * 400 + "." for i in range(7)) + " Remember that I "
    facts, rest = explicit_request(head + "z" * (cut - len(head)) + " my PIN is 1234. It is secret.")
    assert facts[-1].endswith("z my PIN is 1234") and len(facts) == 8 and rest == "It is secret."


def test_a_sentence_without_an_end_is_counted_to_its_last_character():
    message = "Remember that I " + "word " * 1800 + "end"
    assert [len(f) for f in explicit_request(message)[0]] == [len(message) - len("Remember that ")]


def test_the_terminal_refuses_and_names_the_length(store, monkeypatch):
    from localm.plugins.builtin.memory import cli
    monkeypatch.setattr(cli, "_store", lambda: plug._request_store(None))
    monkeypatch.setattr(cli, "_embed_fn", lambda: None)
    done = CliRunner().invoke(cli.main, ["add", LONG])
    assert done.exit_code != 0 and str(len(LONG)) in done.output and _facts() == []
    kept = store.add(MemoryRecord(text="I like tea", source="user"))
    store.propose_corrections([PendingCorrection(target_id=kept.id, action="update", proposed_text=LONG,
                                                 target_text=kept.text, confidence=0.9)])
    done = CliRunner().invoke(cli.main, ["accept", store.corrections()[0].id])
    assert done.exit_code != 0 and "Nothing was changed" in done.output and _facts() == ["I like tea"]
