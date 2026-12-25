# SPDX-License-Identifier: AGPL-3.0-or-later
"""A fact is kept as the person said it, or refused with its length: no way in cuts it."""

from __future__ import annotations

import json
import logging
import time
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


OLD = " ".join(f"rule {n} of the flat says word{n}" for n in range(620))
OTHER = " ".join(f"train {n} leaves from track{n} daily" for n in range(640))


def test_a_long_fact_from_before_can_get_shorter_but_not_longer(client, store):
    assert min(len(OLD), len(OTHER)) > MAX_TEXT_LEN + 200
    for text in (OLD, OTHER):
        store.add(MemoryRecord(text=text, source="import"), any_length=True)
    ids = {r.text: r.id for r in store.all()}

    def put(before, after):
        base = client.get("/api/memory").json()["text"]
        return client.put("/api/memory", json={"text": base.replace(before, after), "base": base}).status_code

    assert put(OLD, OLD + "!") == 413
    assert _facts() == [OLD, OTHER]
    shorter = OLD[:MAX_TEXT_LEN + 100]
    assert put(OLD, shorter) == 200
    assert {r.text: r.id for r in plug._request_store(None).all()} == {shorter: ids[OLD], OTHER: ids[OTHER]}
    assert client.patch(f"/api/memory/{ids[OTHER]}", json={"text": OTHER + "!"}).status_code == 413
    assert client.patch(f"/api/memory/{ids[OTHER]}", json={"text": OTHER[:-1]}).status_code == 200
    assert client.patch("/api/memory/nobody", json={"text": OTHER}).status_code == 404


def test_a_long_fact_in_a_script_without_spaces_can_get_shorter(client, store):
    text = "".join(chr(0x4E00 + n) for n in range(MAX_TEXT_LEN + 200))
    store.add(MemoryRecord(text=text, source="import"), any_length=True)
    base = client.get("/api/memory").json()["text"]
    assert client.put("/api/memory", json={"text": f"- {text[:-30]}", "base": base}).status_code == 200
    assert _facts() == [text[:-30]]


def test_a_new_long_fact_does_not_slip_in_for_a_deleted_one(client, store):
    store.add(MemoryRecord(text=OLD, source="import"), any_length=True)
    base = client.get("/api/memory").json()["text"]
    refused = client.put("/api/memory", json={"text": "- " + OTHER[:len(OLD)], "base": base})
    assert refused.status_code == 413 and _facts() == [OLD]


def test_learning_and_restoring_work_beside_a_long_fact_from_before(client, store):
    store.add(MemoryRecord(text=OLD, source="import"), any_length=True)
    facts = json.dumps({"facts": [{"fact": "User has a dog called Rex", "confidence": 0.9}]})
    assert run_consolidation(store, "User: I have a dog called Rex", lambda prompt: facts)["added"] == 1
    assert _facts() == [OLD, "User has a dog called Rex"]
    record = store.all()[0]
    assert store._archive_forgotten([record]) and store.delete(record.id)
    assert client.post(f"/api/memory/forgotten/{record.id}/restore").status_code == 200
    assert OLD in _facts()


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
    (" Explain the theory of relativity. It is hard.", ""), (" Such a cup is rare.", "Such a cup is rare."),
    (" Run days are Tuesday.", "Run days are Tuesday."), (" Give the dog his pill at 8.", "Give the dog his pill at 8."),
    (" Make sure to never call me before noon.", "Make sure to never call me before noon."),
    (" Tell me a joke.", ""), (" Give us a call before noon.", "Give us a call before noon."),
    (" Is that clear? The green one only with milk.", "The green one only with milk."),
    (" The green one. Fix the bug. It is urgent.", "The green one."),
    (" Thanks in advance.", ""), (" Best regards, Anna", ""), (" Don't forget it.", ""), (" Have a nice day!", ""),
    (" :)", ""), (" \U0001f600", ""), (" \u200b \ufeff", ""), (" Merk dir das.", ""), (" Viele Gr\u00fc\u00dfe Anna", ""),
    (" Suggest a recipe.", ""), (" Explain how tea is made.", ""), (" Answer in German.", ""), (" Then send it to Bob.", ""),
    (" Empfiehl mir ein Buch.", ""), (" Erkl\u00e4re, wie Tee gemacht wird.", ""), (" Antworte auf Deutsch.", ""),
    (" Thanks to Anna I drink it green.", "Thanks to Anna I drink it green."), (" I need a kettle.", "I need a kettle."),
    (" Don't forget it. The green one.", "The green one."),
    (" Thanks! The green one.", "The green one."), (" Remember to buy milk.", "Remember to buy milk."),
])
def test_thanks_questions_and_tasks_are_not_called_unsaved(after, rest):
    assert explicit_request("Remember that I like tea." + after) == (["I like tea"], rest)


@pytest.mark.parametrize("line", ["- but only decaf", '"never after six"', "Note: only decaf after six."])
def test_a_list_a_quotation_or_a_note_after_several_requests_is_named(line):
    assert explicit_request(f"Remember that I like tea. Remember that I like coffee.\n{line}") == (
        ["I like tea", "I like coffee"], line)


@pytest.mark.parametrize("sentence", ["Pr\u00fcfung ist am 5. Mai.", "Schreibtisch steht am Fenster."])
def test_german_words_that_only_begin_like_a_task_are_named(sentence):
    assert explicit_request("Merk dir, dass ich Physik studiere. " + sentence)[1] == sentence


@pytest.mark.parametrize("message, facts, rest", [
    ("Merk dir, dass ich am 24. Dezember Geburtstag habe.", ["ich am 24. Dezember Geburtstag habe"], ""),
    ("Merk dir, dass meine Tochter am 3. Mai 2015 geboren ist.", ["meine Tochter am 3. Mai 2015 geboren ist"], ""),
    ("Merk dir, dass ich in der Hauptstr. 5 wohne.", ["ich in der Hauptstr. 5 wohne"], ""),
    ("Remember that my bus leaves at 7. May is off.", ["my bus leaves at 7"], "May is off."),
    ("Merk dir, dass der Kurs am 24. endet. Mai ist frei.", ["der Kurs am 24. endet"], "Mai ist frei."),
])
def test_a_german_date_and_street_end_no_sentence(message, facts, rest):
    assert explicit_request(message) == (facts, rest)


def test_german_goes_the_same_way():
    assert explicit_request("Merk dir, dass ich Tee mag. Den gr\u00fcnen. Schreib mir ein Gedicht.") == (
        ["ich Tee mag"], "Den gr\u00fcnen.")


def _requests(length):
    """Seven requests to remember, *length* characters together."""
    each = (length - 6) // 7
    text = " ".join(f"Remember that I like thing {n} ".ljust(each - 1, "y") + "." for n in range(7))
    return text + "." * (length - len(text))


@pytest.mark.parametrize("shift", range(-45, 43))
@pytest.mark.parametrize("ending", ["my PIN is 1234", "my dog is 'Rex' at home"])
def test_a_fact_at_the_end_of_the_read_part_is_whole(shift, ending):
    message = _requests(_MAX_SCAN_CHARS - 40 + shift) + f" Remember that I say {ending}. It is secret."
    facts, rest = explicit_request(message)
    assert len(facts) == 8 and facts[-1] == f"I say {ending}" and rest == "It is secret."


@pytest.mark.parametrize("shift", range(43, 60))
def test_a_request_behind_the_read_part_is_named_whole(shift):
    last = "Remember that I say my PIN is 1234. It is secret."
    facts, rest = explicit_request(_requests(_MAX_SCAN_CHARS - 40 + shift) + " " + last)
    assert len(facts) == 7 and rest == last


@pytest.mark.parametrize("shift", range(-4, 5))
@pytest.mark.parametrize("gap", ["\n\n", "\n \n", "\n\u200b\n", "\r\n\r\n"])
def test_the_next_paragraph_is_never_part_of_a_fact(shift, gap):
    head = _requests(_MAX_SCAN_CHARS - 200) + " Remember that I live in "
    place = "z" * (_MAX_SCAN_CHARS - len(head) - 2 + shift)
    facts, rest = explicit_request(head + place + gap + "Mum says the alarm code is 4711")
    assert facts[-1] == f"I live in {place}" and rest == ""


def test_somebody_elses_words_at_the_end_of_the_read_part_stay_theirs():
    message = "Remember that I agree.\n\nBob wrote:\n> "
    message += "f" * (_MAX_SCAN_CHARS - len(message) - 8) + " I agree to sell you the car for 100 euros"
    assert explicit_request(message) == (["I agree"], "")


@pytest.mark.parametrize("shift", range(-6, 7))
@pytest.mark.parametrize("words", ["I like fruit, e.g. Apples and", "it costs 3.5 euros and"])
def test_a_point_at_the_end_of_the_read_part_ends_no_sentence(shift, words):
    first = "Remember that I "
    first += "x" * (_MAX_SCAN_CHARS - len(first) - 45 + shift) + " now. "
    fact = f"{words} " + "y" * 5000
    assert explicit_request(f"{first}Remember that {fact}")[0][1:] == [fact]


def test_a_task_behind_the_read_part_is_seen():
    message = "Remember that I own " + "y" * (_MAX_SCAN_CHARS - 40) + " items. Remember that the build is broken. Fix it."
    facts, rest = explicit_request(message)
    assert len(facts) == 1 and rest == "Remember that the build is broken."


def test_a_padded_table_is_one_fact():
    rows = "".join(f"\nrow{n}{' ' * 200}x" for n in range(25))
    facts, rest = explicit_request("Remember that my timetable is" + rows)
    assert facts == ["my timetable is " + " ".join(f"row{n} x" for n in range(25))] and rest == ""


@pytest.mark.parametrize("paste", [" It is hot." * 20_000, " e.g. " * 40_000, "." * 300_000 + "x", "\n" * 300_000 + "x"])
def test_a_big_paste_is_read_in_bounded_time(paste):
    started = time.monotonic()
    explicit_request("Remember that I like tea." + paste)
    explicit_request("Remember that I like tea" + paste)
    assert time.monotonic() - started < 3


@pytest.mark.parametrize("words", [100, 780, 790, 800, 1600, 5000])
def test_a_long_sentence_is_counted_to_its_last_character(words):
    fact = "I " + "word " * words + "e.g. at the end"
    assert explicit_request(f"Remember that {fact}. The next one.") == ([fact], "The next one.")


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
