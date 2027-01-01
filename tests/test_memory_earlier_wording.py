# SPDX-License-Identifier: AGPL-3.0-or-later
"""A learned fact that changes keeps what it said before: in the store, for the model, in the
window, in the terminal, across versions, and against whatever happens at the same time."""

from __future__ import annotations

import asyncio
import json
import time

import pytest
from fastapi import HTTPException

from localm.memory import Match, MemoryRecord, MemoryStore, PendingCorrection, fit_facts, run_consolidation
from localm.memory.store import N_MAX
from localm.memory.wordings import EARLIER, MAX_CHARS, SPLIT, Wording, earlier, put_on_top
from localm.memory.store import _CORRECTIONS_MAX
from localm.plugins.builtin.memory import plug

DAY = 86_400.0
MILA = "User has a daughter named Mila who is 7 and allergic to hazelnuts"
SHORTER = "User has a daughter named Mila who is 8"


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCALM_HOME", str(tmp_path))
    monkeypatch.setenv("LOCALM_MODE", "log")
    for name, value in (("_home", lambda: tmp_path), ("_embed_fn", lambda: None), ("_fill_vectors_later", lambda _s: None)):
        monkeypatch.setattr(plug, name, value)
    return tmp_path


def _open(home) -> MemoryStore:
    return MemoryStore("owner", "chat", root=home / "memory")


def _add(home, text, *past, source="synth", **more) -> MemoryRecord:
    fact = MemoryRecord(text=text, source=source, importance=0.8, **more)
    if past:
        fact.meta[EARLIER] = json.dumps([{"text": p, "at": 1000.0} for p in past])
    return _open(home).add(fact)


def _learn(home, new, decision="UPDATE", sure=0.9, during=None, **more):
    def complete(prompt):
        if "CANDIDATE:" not in prompt:
            return json.dumps({"facts": [{"fact": new, "confidence": 0.9}]})
        if during:
            during()
        return json.dumps({"decision": decision, "confidence": sure})
    return run_consolidation(_open(home), "The conversation.", complete, **more)


def _held(home) -> dict:
    return {r.text: [w.text for w in earlier(r)] for r in _open(home).all()}


def _route(call):
    return asyncio.run(call)


# ---- learning ---------------------------------------------------------------- #

@pytest.mark.parametrize("decision", ["UPDATE", "DELETE"])
def test_the_new_sentence_stands_on_top_and_the_old_one_below_it(home, decision):
    fact = _add(home, "User lives in Berlin", created=1000.0)
    before = time.time()
    assert _learn(home, "User lives in Munich", decision)["updated"] == 1
    now = _open(home).get(fact.id)
    assert (now.text, earlier(now)) == ("User lives in Munich", [Wording("User lives in Berlin", 1000.0)])
    assert now.created >= before and now.last_used >= before


@pytest.mark.parametrize("old, new", [
    ("User lives in Berlin", "User lives in LA"), ("User works for the EU", "User works for the UN"), ("User was a nurse", "User is a nurse"),
    ("Der Nutzer war B\u00e4cker", "Der Nutzer ist B\u00e4cker"), ("User weighs 82.5 kg", "User weighs 82 kg"),
    ("User pays 1,500 euros rent", "User pays 500 euros rent"), ("User has a cat", "User has a son"), ("User is in group B", "User is in group A"),
    ("User's cat is called Max", "User is called Max"), ("User wants to be a pilot", "User is a pilot"), ("User has 2 cats and 3 dogs", "User has 2 dogs"),
    ("User's son Mila is 7 and Tim is 8", "User's son Mila is 8"), ("User has a car", "User has an old car"),
    ("L'utilisateur \u00e9tait boulanger", "L'utilisateur est boulanger"), ("El usuario era panadero", "El usuario es panadero"),
    ("\u092e\u0947\u0930\u0940 \u092c\u0947\u091f\u0940 \u092e\u0940\u0930\u093e \u0939\u0948", "\u092e\u0947\u0930\u0940 \u092c\u0947\u091f\u0940 \u092e\u094b\u0930\u093e \u0939\u0948")])
def test_when_the_model_says_changed_the_new_sentence_is_what_the_fact_says(home, old, new):
    _add(home, old)
    _learn(home, new, "UPDATE")
    assert _held(home) in ({new: [old]}, {old: [], new: []})


@pytest.mark.parametrize("decision, more", [("NO_OP", {}), ("UPDATE", {"again": True})])
def test_a_poorer_sentence_does_not_take_the_place_of_a_richer_one(home, decision, more):
    _add(home, MILA)
    _learn(home, "User has a daughter named Mila who is 7 years old.", decision, **more)
    assert _held(home) == {MILA: ["User has a daughter named Mila who is 7 years old."]}


@pytest.mark.parametrize("stored", ["User scarcely eats meat", "User eats meat, allegedly"])
def test_a_word_no_list_knows_costs_a_wording_too_many_and_never_the_sentence(home, stored):
    _add(home, stored)
    _learn(home, "User eats meat", "NO_OP")
    assert _held(home) == {stored: ["User eats meat"]}


def test_nothing_new_counts_only_when_no_word_is_lost(home):
    _add(home, "User lives in Linz")
    _learn(home, "User lives in Linz in Austria", "NO_OP")
    assert _held(home) == {"User lives in Linz in Austria": ["User lives in Linz"]}


def test_an_unsure_answer_makes_a_fact_of_its_own(home):
    _add(home, "User eats meat")
    assert _learn(home, "User no longer eats meat", "DELETE", 0.5)["added"] == 1
    assert _held(home) == {"User eats meat": [], "User no longer eats meat": []}


def test_a_fact_is_not_compared_with_the_summary_of_a_conversation(home):
    _add(home, "User moved to a flat in Linz with Tarek", kind="episodic")
    assert _learn(home, "User moved to a flat in Linz with Anna")["added"] == 1
    assert set(_held(home)) == {"User moved to a flat in Linz with Tarek", "User moved to a flat in Linz with Anna"}


@pytest.mark.parametrize("said, decision", [("User lives in Munich", "UPDATE"), ("User lives in Berlin", "NO_OP")])
def test_a_fact_nobody_used_for_long_stays_when_it_is_said_again(home, said, decision):
    old = time.time() - 130 * DAY
    _add(home, "User lives in Berlin", created=old, last_used=old)
    _learn(home, said, decision)
    assert list(_held(home)) == [said]


def test_no_room_for_one_more_wording_makes_a_fact_of_its_own(home):
    past = [f"User lived in town number {n} " + "x" * 300 for n in range(5)]
    _add(home, "User lives in Berlin " + "y" * 300, *past)
    new = "User lives in Munich " + "y" * 300
    assert _learn(home, new)["added"] == 1
    held = _held(home)
    assert held[new] == [] and held["User lives in Berlin " + "y" * 300] == past


def test_what_is_kept_fits_the_way_back(home):
    fact = MemoryRecord(text="a" * 400)
    kept = [put_on_top(fact, "\u00e4" * 300 + str(n), 5.0) for n in range(12)]
    assert kept == sorted(kept, reverse=True) and not kept[-1]
    assert 1000 < len(fact.meta[EARLIER]) <= MAX_CHARS
    plug.MemoryBack(**{**fact.to_dict(), "next": None})


def test_said_anew_an_earlier_wording_goes_on_top_and_read_again_it_does_not(home):
    fact = _add(home, "User lives in Munich", "User lives in Berlin", created=5000.0)
    _learn(home, "User lives in Berlin", said=None)
    _learn(home, "User lives in Berlin", said=(4000.0, 7000.0))
    _learn(home, "User lives in Berlin", said=(6000.0, 6000.0), again=True)
    assert _held(home) == {"User lives in Munich": ["User lives in Berlin"]}
    _learn(home, "User lives in Berlin", said=(6000.0, 6000.0))
    assert _held(home) == {"User lives in Berlin": ["User lives in Munich"]} and _open(home).get(fact.id).created == 6000.0


def test_a_fact_has_the_date_it_was_said(home):
    _learn(home, "User lives in Berlin", said=(1000.0, 2000.0))
    _learn(home, "User lives in Munich", said=(3000.0, 4000.0))
    fact = _open(home).all()[0]
    assert (fact.created, earlier(fact)) == (4000.0, [Wording("User lives in Berlin", 2000.0)])


def test_a_backlog_read_in_parts_ends_with_what_was_said_last(home):
    for at, town in enumerate(("Berlin", "Munich", "Berlin"), 1):
        _learn(home, f"User lives in {town}", said=(at * 1000.0, at * 1000.0 + 5))
    assert _held(home) == {"User lives in Berlin": ["User lives in Munich"]}


def test_read_again_another_sentence_goes_below_and_leaves_the_top(home):
    _add(home, "User lives in Munich", "User lives in Berlin")
    _learn(home, "User lives in Graz", again=True)
    assert _held(home) == {"User lives in Munich": ["User lives in Berlin", "User lives in Graz"]}


@pytest.mark.parametrize("typed, new", [("I scarcely eat meat at home", "User eats meat at home"), ("I eat meat at home", "User scarcely eats meat at home"),
                                        ("I like to work in a shop", "User likes to work in a bakery")])
def test_nothing_new_about_a_typed_fact_keeps_the_sentence_and_the_typed_text(home, monkeypatch, typed, new):
    monkeypatch.setattr("localm.memory.consolidate.MATCH_THRESHOLD", 0.5)
    _add(home, typed, source="user")
    assert _learn(home, new, "NO_OP")["proposed"] == 0
    assert _held(home) == {typed: [], new: []}


@pytest.mark.parametrize("typed, new", [("Mario is my best friend", "Maria is the user's best friend"), ("I have 2 cats at home", "User has 3 cats at home"),
                                        ("I wear shoes in size S", "User wears shoes in size L")])
def test_another_name_or_number_than_in_a_typed_fact_is_a_suggestion(home, monkeypatch, typed, new):
    monkeypatch.setattr("localm.memory.consolidate.MATCH_THRESHOLD", 0.5)
    _add(home, typed, source="user")
    assert _learn(home, new, "NO_OP")["proposed"] == 1 and _held(home) == {typed: []}


def test_a_part_of_a_typed_fact_stands_below_it(home, monkeypatch):
    monkeypatch.setattr("localm.memory.consolidate.MATCH_THRESHOLD", 0.5)
    _add(home, "I live in Linz with my cat", source="user")
    _learn(home, "User lives in Linz", "NO_OP")
    assert _held(home) == {"I live in Linz with my cat": ["User lives in Linz"]}


# ---- at the same time -------------------------------------------------------- #

def test_the_person_deletes_the_fact_while_the_model_decides(home):
    fact = _add(home, "User lives in Berlin")
    _learn(home, "User lives in Munich", during=lambda: _open(home).delete(fact.id))
    assert _held(home) == {"User lives in Munich": []}


def test_a_fact_deleted_meanwhile_does_not_come_back_in_the_same_words(home):
    fact = _add(home, "User lives in Linz")
    _learn(home, "User currently lives in Linz.", during=lambda: _open(home).delete(fact.id))
    assert _held(home) == {}


def test_the_person_edits_the_fact_while_the_model_decides(home):
    fact = _add(home, "User lives in Berlin")
    out = _learn(home, "User lives in Munich", during=lambda: _open(home).update(
        fact.id, text="I live in Vienna since May", source="user"))
    assert _held(home) == {"I live in Vienna since May": []} and out["proposed"] == 1
    card = _open(home).corrections()[0]
    assert (card.target_text, card.proposed_text) == ("I live in Vienna since May", "User lives in Munich")


def test_the_person_makes_the_fact_long_while_the_model_decides(home):
    fact, long = _add(home, "User lives in Berlin"), "I live in Vienna. " + "It has two rooms. " * 40
    _learn(home, "User lives in Munich", during=lambda: _open(home).update(fact.id, text=long, source="user"))
    assert _held(home) == {long.strip(): [], "User lives in Munich": []}


def test_both_are_true_pressed_while_the_model_decides(home):
    fact = _add(home, "User lives in Munich", "User lives in Berlin")
    _learn(home, "User lives in Graz", during=lambda: _open(home).split(fact.id, "User lives in Berlin"))
    assert _held(home) == {"User lives in Munich": [], "User lives in Berlin": [], "User lives in Graz": []}


# ---- both are true ----------------------------------------------------------- #

def test_both_are_true_makes_two_facts_that_stay_two(home):
    fact = _add(home, "User lives in Munich", "User lives in Berlin", "User lives in Graz")
    out = _route(plug.memory_both(fact.id, plug.MemoryBoth(text="User lives in Berlin"), None))
    assert (out["status"], out["item"]["text"], out["item"]["created"]) == ("split", "User lives in Berlin", 1000.0)
    assert [r.text for r in _open(home).all()] == ["User lives in Munich", "User lives in Berlin"]
    _learn(home, "User lives in Ghent")
    held = _held(home)
    assert held == {"User lives in Munich": ["User lives in Graz"], "User lives in Berlin": [], "User lives in Ghent": []}
    assert len({r.meta[SPLIT] for r in _open(home).all()}) == 1
    _learn(home, "User does not like tea", "ADD")
    assert len(_held(home)) == 4                                   # none was dropped for its age


def test_both_are_true_of_what_another_fact_says_already_makes_no_double(home):
    fact, other = _add(home, "User lives in Munich", "User lives in Berlin"), _add(home, "User lives in Berlin.")
    out = _route(plug.memory_both(fact.id, plug.MemoryBoth(text="User lives in Berlin"), None))
    assert out["item"]["id"] == other.id and _held(home) == {"User lives in Munich": [], "User lives in Berlin.": []}
    assert len({r.meta[SPLIT] for r in _open(home).all()}) == 1


def test_a_second_split_takes_no_mark_from_a_pair(home):
    rome, third = _add(home, "User lived in Rome", "User lived in Berlin"), _add(home, "User lived in Munich", "User lived in Berlin")
    _open(home).split(rome.id, "User lived in Berlin")
    _open(home).split(third.id, "User lived in Berlin")
    assert len(_held(home)) == 3 and len({r.meta[SPLIT] for r in _open(home).all()}) == 1


def test_when_only_one_of_the_two_is_left_it_changes_again(home):
    fact = _add(home, "User lives in Munich", "User lives in Berlin")
    new = _open(home).split(fact.id, "User lives in Berlin")[1]
    _open(home).delete(new.id)
    _learn(home, "User lives in Ghent")
    assert _held(home) == {"User lives in Ghent": ["User lives in Munich"]}


def test_both_are_true_refuses_what_is_not_there_and_a_full_memory(home, monkeypatch):
    fact = _add(home, "User lives in Munich", "User lives in Berlin")
    for mem_id, text, status in ((fact.id, "User lives in Rome", 404), ("0" * 16, "User lives in Berlin", 404)):
        with pytest.raises(HTTPException) as refused:
            _route(plug.memory_both(mem_id, plug.MemoryBoth(text=text), None))
        assert refused.value.status_code == status
    store = _open(home)
    for n in range(N_MAX - 1):
        store.add(MemoryRecord(text=f"fact {n}"), save=False)
    store._save()
    with pytest.raises(HTTPException) as refused:
        _route(plug.memory_both(fact.id, plug.MemoryBoth(text="User lives in Berlin"), None))
    assert refused.value.status_code == 413 and _held(home)["User lives in Munich"] == ["User lives in Berlin"]
    monkeypatch.setattr(plug, "_persist_enabled", lambda: False)
    with pytest.raises(HTTPException) as refused:
        _route(plug.memory_both(fact.id, plug.MemoryBoth(text="User lives in Berlin"), None))
    assert refused.value.status_code == 403


# ---- the person's own acts --------------------------------------------------- #

def test_delete_takes_the_wordings_and_undo_brings_them_back(home):
    fact = _add(home, "User lives in Munich", "User lives in Berlin")
    gone = _route(plug.memory_delete(fact.id))
    assert _held(home) == {} and "Berlin" not in _open(home).path.read_text(encoding="utf-8")
    _route(plug.memory_back(plug.MemoryBack(**gone["item"], next=gone["next"]), None))
    assert _held(home) == {"User lives in Munich": ["User lives in Berlin"]}


def test_undo_when_the_same_was_learned_again_meanwhile(home):
    gone = _route(plug.memory_delete(_add(home, "User lives in Munich", "User lives in Berlin").id))
    _add(home, "User lives in Munich", "User lives in Graz")
    assert _route(plug.memory_back(plug.MemoryBack(**gone["item"], next=None), None))["status"] == "exists"
    assert _held(home) == {"User lives in Munich": ["User lives in Graz", "User lives in Berlin"]}


def test_undo_when_the_same_fact_is_there_again_with_another_text(home):
    fact = _add(home, "User lives in Munich")
    gone = _route(plug.memory_delete(fact.id))
    _open(home).add(MemoryRecord(id=fact.id, text="User lives in Berlin"))
    _route(plug.memory_back(plug.MemoryBack(**gone["item"], next=None), None))
    assert _held(home) == {"User lives in Berlin": ["User lives in Munich"]}


def test_an_edit_keeps_the_wordings_except_the_one_it_says(home):
    fact = _add(home, "User lives in Munich", "User lives in Berlin", "User lives in Graz")
    _route(plug.memory_patch(fact.id, plug.MemoryPatch(text="User lives in Graz.")))
    assert _held(home) == {"User lives in Graz.": ["User lives in Berlin"]}


def test_a_line_changed_in_the_edited_list_keeps_the_wordings(home):
    _add(home, "User lives in Munich", "User lives in Berlin")
    _add(home, "User likes tea")
    base = _route(plug.memory_get())["text"]
    _route(plug.memory_put(plug.MemoryUpdate(text=base.replace("Munich", "Munich, Schwabing"), base=base)))
    assert _held(home) == {"User lives in Munich, Schwabing": ["User lives in Berlin"], "User likes tea": []}


def test_an_unrelated_new_line_in_the_edited_list_gets_no_history(home):
    _add(home, "User lives in Munich", "User lives in Berlin")
    base = _route(plug.memory_get())["text"]
    _route(plug.memory_put(plug.MemoryUpdate(text="- I play the cello", base=base)))
    assert _held(home) == {"I play the cello": []}


def test_a_restored_fact_keeps_the_text_it_replaces(home):
    fact = _add(home, "I live in Berlin", source="user")
    store = _open(home)
    store.propose_corrections([PendingCorrection(target_id=fact.id, action="update", proposed_text="User lives in Munich",
                                                 target_text=fact.text)])
    store.resolve_correction(store.corrections()[0].id, True)
    store.restore_forgotten(fact.id)
    assert _held(home) == {"I live in Berlin": ["User lives in Munich"]}


# ---- suggestions ------------------------------------------------------------- #

def _card(home, text="I live in Berlin"):
    fact = _add(home, text, source="user")
    _open(home).propose_corrections([PendingCorrection(target_id=fact.id, action="update",
                                                       proposed_text="User lives in Munich", target_text=text)])
    return fact, _open(home)._load_corrections()[0]


def test_a_suggestion_does_not_overwrite_what_was_edited_since(home):
    fact, card = _card(home)
    _open(home).update(fact.id, text="I live in Vienna since May")
    with pytest.raises(HTTPException) as refused:
        _route(plug.memory_correction_accept(card.id))
    assert refused.value.status_code == 409 and _held(home) == {"I live in Vienna since May": []}
    shown = _route(plug.memory_get())["corrections"][0]
    assert (shown["target_text"], shown["proposed_text"]) == ("I live in Vienna since May", "User lives in Munich")
    with pytest.raises(HTTPException) as refused:
        _route(plug.memory_correction_accept(card.id, None, plug.MemoryAccept(base="I live in Berlin")))
    assert refused.value.status_code == 409
    _route(plug.memory_correction_accept(card.id, None, plug.MemoryAccept(base=shown["target_text"])))
    assert _held(home) == {"User lives in Munich": []} and _open(home).corrections() == []


def test_a_suggestion_the_person_wrote_themselves_is_gone(home):
    fact, _ = _card(home)
    _open(home).update(fact.id, text="user lives in Munich.")
    assert _open(home).corrections() == []


@pytest.mark.parametrize("listed", [True, False])
def test_the_suggestion_for_a_fact_that_became_long_is_a_fact_of_its_own(home, listed):
    fact, card = _card(home)
    long = "I live in Vienna. " + "It has two rooms. " * 40
    _open(home).update(fact.id, text=long)
    if listed:
        assert _open(home).corrections() == []
    else:
        assert _route(plug.memory_correction_accept(card.id))["status"] == "added"
    assert _held(home) == {long.strip(): [], "User lives in Munich": []}


def test_the_suggestion_for_a_fact_in_the_archive_is_a_fact_of_its_own(home):
    fact, card = _card(home)
    _open(home).forget(fact.id)
    store = _open(home)
    store._save_corrections([card])
    assert _route(plug.memory_correction_accept(card.id))["status"] == "added"
    assert _held(home) == {"User lives in Munich": []}


def test_a_suggestion_turned_down_for_a_long_fact_is_turned_down(home):
    fact, card = _card(home)
    _open(home).update(fact.id, text="I live in Vienna. " + "It has two rooms. " * 40)
    assert _route(plug.memory_correction_reject(card.id))["status"] == "rejected"
    assert len(_held(home)) == 1 and _open(home)._load_corrections() == []


def test_a_suggestion_over_the_cap_is_a_fact_of_its_own(home, monkeypatch):
    monkeypatch.setattr("localm.memory.store._CORRECTIONS_MAX", 2)
    assert _CORRECTIONS_MAX > 2
    _add(home, "I live in Berlin", source="user")
    for town in ("Munich", "Ghent", "Graz"):
        _learn(home, f"I live in {town}")
    assert _held(home) == {"I live in Berlin": [], "I live in Munich": []}
    assert [c.proposed_text for c in _open(home).corrections()] == ["I live in Ghent", "I live in Graz"]


# ---- for the model ----------------------------------------------------------- #

def test_earlier_wordings_push_no_present_fact_out_of_the_prompt():
    past = [f"User baked bread with {n} grams of flour " + "x" * 180 for n in range(7)]
    first = MemoryRecord(text="User bakes bread", meta={EARLIER: json.dumps([{"text": p} for p in past])})
    facts = [first, *(MemoryRecord(text=f"User has fact {n} about bread " + "b" * 60) for n in range(4))]
    for room in (1200, 2048, 6400):
        assert len(fit_facts(facts, ["How much flour for the bread?"], room=room).sent) == 5, room


def test_an_earlier_wording_does_not_make_present_facts_harder_to_find(home):
    for n in range(6):
        _add(home, f"User has hobby number {n}")
    for n in range(4):
        _add(home, f"User lives in town {n}", f"User lived in Berlin, street {n}")
    _add(home, "User works in Berlin on Fridays")
    assert "User works in Berlin on Fridays" in [r.text for r in _open(home).recall("What do I do in Berlin at weekends?")]

def test_a_question_finds_the_fact_by_its_earlier_wording_and_the_model_gets_both(home):
    _add(home, SHORTER, MILA)
    _add(home, "User likes tea")
    diag: dict = {}
    found = _open(home).recall("Which cake is without hazelnuts?", diagnostics=diag)
    assert [r.text for r in found] == [SHORTER]
    fit = fit_facts(found, ["Which cake is without hazelnuts?"], diag["matches"], common=diag["common"])
    assert f"- {SHORTER} (earlier: {MILA})" in fit.block
    assert fit.sent[0]["earlier"] == [{"text": MILA}]


def test_a_long_fact_is_found_by_its_earlier_wording(home):
    long = "Everything about Mila and the kindergarten. " * 20
    _add(home, long, MILA, source="user")
    found = _open(home).recall("Which cake is without hazelnuts?")
    assert [r.text for r in found] == [long.strip()]
    assert MILA in fit_facts(found, ["Which cake is without hazelnuts?"], room=6400).block


def test_the_wording_that_was_meant_goes_before_other_facts_and_the_rest_takes_what_is_left():
    meant = MemoryRecord(text=SHORTER, meta={EARLIER: json.dumps([{"text": MILA}])})
    other = MemoryRecord(text="User likes tea " + "a" * 180, meta={EARLIER: json.dumps([{"text": "User likes coffee"}])})
    facts = [meant, *(MemoryRecord(text=f"User has fact {n} " + "b" * 170) for n in range(3)), other]
    fit = fit_facts(facts, ["Which cake is without hazelnuts?"], {meant.id: Match("word")})
    assert MILA in fit.block and "coffee" not in fit.block and len(fit.block) <= 1200
    assert "User likes coffee" in fit_facts([other], ["tea"]).block


# ---- versions, damage, other ways in ----------------------------------------- #

def _saved_by_038(path, change=lambda record: None) -> None:
    """The file as 0.3.8 writes it after *change*: it carries ``meta`` along unread."""
    fields = {"id", "kind", "text", "importance", "created", "updated", "last_used", "uses", "source", "meta"}
    records = [{k: v for k, v in json.loads(line).items() if k in fields} for line in path.read_text(encoding="utf-8").splitlines()]
    for record in records:
        change(record)
    path.write_text("".join(json.dumps({"v": 1, **r}, ensure_ascii=False) + "\n" for r in records), encoding="utf-8")


def test_a_store_of_038_is_read_and_written_on_and_the_other_way_round(home):
    fact = _add(home, "User lives in Berlin")
    path = _open(home).path
    _saved_by_038(path)
    _learn(home, "User lives in Munich")
    _saved_by_038(path, lambda record: record.update(uses=7))
    assert _held(home) == {"User lives in Munich": ["User lives in Berlin"]} and _open(home).get(fact.id).uses == 7
    _saved_by_038(path, lambda record: record.update(text="User lives in Ghent"))
    assert _held(home) == {"User lives in Ghent": ["User lives in Berlin"]}
    assert all(json.loads(line)["v"] == 1 for line in path.read_text(encoding="utf-8").splitlines())


@pytest.mark.parametrize("damaged", ["no list", '[{"text": 5}]', '["User lives in Berlin"]', "[" * 1500, 7, ["x"], '{"text": "x"}'])
def test_wordings_that_cannot_be_read_are_shown_and_kept(home, damaged):
    fact = _add(home, "User lives in Munich", meta={EARLIER: damaged})
    raw = damaged if isinstance(damaged, str) else json.dumps(damaged)
    assert _route(plug.memory_get())["items"][0]["earlier"] == [{"text": raw, "at": 0.0}]
    _learn(home, "User lives in Ghent")
    assert [w.text for w in earlier(_open(home).get(fact.id))] == ["User lives in Munich", raw]


def test_a_date_that_is_no_number_does_not_stop_the_window(home):
    _add(home, "User lives in Munich", meta={EARLIER: '[{"text":"User lives in Berlin","at":1e999}]'})
    assert json.loads(json.dumps(_route(plug.memory_get())["items"], allow_nan=False))[0]["earlier"] == [{"text": "User lives in Berlin", "at": 0.0}]


def test_another_key_neither_sees_nor_splits_the_fact(home, monkeypatch):
    fact = _add(home, "User lives in Munich", "User lives in Berlin")
    monkeypatch.setattr(plug, "_request_principal", lambda _request: "f" * 64)
    assert _route(plug.memory_get())["items"] == []
    with pytest.raises(HTTPException) as refused:
        _route(plug.memory_both(fact.id, plug.MemoryBoth(text="User lives in Berlin"), None))
    assert refused.value.status_code == 404


def test_privacy_mode_switched_on_in_the_middle_writes_nothing(home, monkeypatch):
    _add(home, "User lives in Berlin")
    out = _learn(home, "User lives in Munich", during=lambda: monkeypatch.setenv("LOCALM_MODE", "privacy"))
    assert out["status"] == "skipped"
    monkeypatch.setenv("LOCALM_MODE", "log")
    assert _held(home) == {"User lives in Berlin": []}


def test_the_terminal_shows_the_earlier_wording(home, monkeypatch):
    from click.testing import CliRunner

    from localm.plugins.builtin.memory import cli
    fact = _add(home, "User lives in Munich", "User lives in Berlin")
    monkeypatch.setattr(cli, "_store", lambda: _open(home))
    for args in (["list"], ["show", fact.id]):
        assert "earlier: User lives in Berlin" in CliRunner().invoke(cli.main, args).output
    assert json.loads(CliRunner().invoke(cli.main, ["list", "--json"]).output)[0]["earlier"][0]["text"] == "User lives in Berlin"


def test_the_terminal_does_not_say_accepted_when_nothing_was_changed(home, monkeypatch):
    from click.testing import CliRunner

    from localm.plugins.builtin.memory import cli
    fact, card = _card(home)
    monkeypatch.setattr(cli, "_store", lambda: _open(home))
    monkeypatch.setattr(cli, "_embed_fn", lambda: None)
    _open(home).update(fact.id, text="I live in Vienna")
    out = CliRunner().invoke(cli.main, ["accept", card.id])
    assert out.exit_code == 1 and "Nothing was changed" in out.output and "Accepted" not in out.output
