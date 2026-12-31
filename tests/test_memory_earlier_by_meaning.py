# SPDX-License-Identifier: AGPL-3.0-or-later
"""A fact is found by the meaning of what it said before, each wording has a vector of its own,
and that vector goes with the wording."""

from __future__ import annotations

import json

import pytest

from localm.memory import MemoryRecord, MemoryStore, fit_facts, run_consolidation
from localm.memory.store import VEC_COVERAGE, _text_fp
from localm.memory.wordings import EARLIER, earlier

TOPICS = [("hazelnut", "snack"), ("berlin", "munich", "lives", "home"), ("nurse", "hospital", "patients"), ("pilot", "airline"), ("mila", "daughter")]
MILA, NUTS = "User has a daughter named Mila who is 8", "User has a daughter named Mila, hazelnuts make her ill"


class Model:
    """A stand-in for the search model: one number per topic. Counts the texts it was given."""

    def __init__(self, size: int = 0) -> None:
        self.asked: list[str] = []
        self.size = size

    def embed(self, texts):
        self.asked += texts
        return [[1.0 if any(w in t.lower() for w in words) else 0.0 for words in TOPICS] + [0.1] * (1 + self.size) for t in texts]


@pytest.fixture
def open_store(tmp_path, monkeypatch):
    monkeypatch.setattr("localm.memory.consolidate.writes_allowed", lambda surface: True)
    return lambda: MemoryStore("owner", "chat", root=tmp_path)


def _fact(text, *past, **more) -> MemoryRecord:
    return MemoryRecord(text=text, meta={EARLIER: json.dumps([{"text": p} for p in past])} if past else {}, importance=0.8, **more)


def _fill(store, model) -> None:
    assert 0 in (store.backfill_vectors(model.embed) for _ in range(9)), "the fill does not end"


def _file(store) -> dict:
    path = store._vec_file()
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def _learn(store, new, model, decision="UPDATE"):
    return run_consolidation(store, "The conversation.", lambda p: json.dumps({"decision": decision, "confidence": 0.9} if "CANDIDATE:" in p
                                                                              else {"facts": [{"fact": new, "confidence": 0.9}]}), embed_fn=model.embed)


def test_a_fact_is_found_by_what_it_said_before_and_the_model_gets_that_wording(open_store):
    model = Model()
    open_store().add(_fact("User works as a pilot", "User is a nurse"))
    open_store().add(_fact(MILA))
    _fill(open_store(), model)
    asked, diag = "Who took care of patients?", {}
    found = open_store().recall(asked, embed_fn=model.embed, diagnostics=diag)
    assert [r.text for r in found] == ["User works as a pilot"]
    assert diag["matches"][found[0].id].how == "meaning" and diag["matches"][found[0].id].past == ("User is a nurse",)
    others = [_fact(f"User has fact number {n} " + "b" * 190) for n in range(6)]
    fit = fit_facts([*others[:3], found[0], *others[3:]], [asked], diag["matches"], room=1200)
    assert "- User works as a pilot (earlier: User is a nurse)" in fit.block


def test_the_nearest_wording_counts_and_an_unrelated_one_does_not_pull_the_fact_away(open_store):
    model = Model()
    open_store().add(_fact(MILA, NUTS, "User lives in Berlin"))
    _fill(open_store(), model)
    for asked in ("Which snack is safe?", "What about my daughter?"):
        assert [r.text for r in open_store().recall(asked, embed_fn=model.embed)] == [MILA], asked
    assert open_store().recall("Which airline is cheap?", embed_fn=model.embed) == []


def test_a_wording_takes_its_vector_along_and_gives_it_back(open_store):
    model = Model()
    fact = open_store().add(_fact("User lives in Berlin"), embed_fn=model.embed)
    vector = _file(open_store())["vectors"][fact.id]
    _learn(open_store(), "User lives in Munich", model)
    assert model.asked.count("User lives in Berlin") == 1 and model.asked.count("User lives in Munich") >= 1
    assert _file(open_store())["past"] == {_text_fp("User lives in Berlin"): vector}
    assert not open_store().lacks_vector()
    new = open_store().split(fact.id, "User lives in Berlin")[1]
    file = _file(open_store())
    assert file["vectors"][new.id] == vector and "past" not in file and model.asked.count("User lives in Berlin") == 1


@pytest.mark.parametrize("act", ["delete", "edit", "clear", "replace"])
def test_the_vector_of_a_wording_goes_with_it(open_store, act):
    model = Model()
    fact = open_store().add(_fact("User lives in Munich", "User is a nurse"))
    open_store().add(_fact(MILA))
    _fill(open_store(), model)
    assert _text_fp("User is a nurse") in _file(open_store())["past"]
    store = open_store()
    if act == "delete":
        store.delete(fact.id)
    elif act == "edit":
        store.update(fact.id, text="User is a nurse")
    elif act == "clear":
        store.clear()
    else:
        store.replace([r for r in store.all() if r.id != fact.id])
    file = store._vec_file().read_text(encoding="utf-8") if store._vec_file().is_file() else ""
    assert "past" not in file and (act == "edit" or _text_fp("User is a nurse") not in file)


def test_two_facts_with_the_same_earlier_wording_keep_its_vector_until_both_are_gone(open_store):
    model = Model()
    one, two = open_store().add(_fact("User lives in Munich", "User is a nurse")), open_store().add(_fact("User works as a pilot", "User is a nurse"))
    _fill(open_store(), model)
    assert model.asked.count("User is a nurse") == 1
    open_store().delete(one.id)
    assert list(_file(open_store())["past"]) == [_text_fp("User is a nurse")]
    open_store().delete(two.id)
    assert _file(open_store()) == {}


def test_a_store_that_038_wrote_gets_its_vectors_again(open_store):
    model = Model()
    open_store().add(_fact("User lives in Munich", "User is a nurse"))
    _fill(open_store(), model)
    store, file = open_store(), _file(open_store())
    del file["past"]
    store._vec_file().write_text(json.dumps(file), encoding="utf-8")
    assert open_store().lacks_vector() and open_store().vectorless_count() == 1
    _fill(open_store(), model)
    assert not open_store().lacks_vector() and len(_file(open_store())["past"]) == 1


def test_earlier_wordings_do_not_count_for_the_share_of_facts_with_a_vector(open_store):
    model = Model()
    for n in range(6):
        open_store().add(_fact(f"User has hobby {n}"))
    for n in range(4):
        open_store().add(_fact(f"User has pet {n}", f"User had pet {n}", f"User wanted pet {n}"), embed_fn=model.embed)
    store = open_store()
    store._past = {_text_fp(w.text): [1.0] * 6 for r in store.all() for w in earlier(r)}
    assert len(store._vectors) == 4 and 4 / 10 < VEC_COVERAGE
    assert store._vector_status(model.embed) == (False, "low_coverage")


def test_a_wordings_vector_of_another_size_is_made_again(open_store):
    model = Model()
    open_store().add(_fact("User lives in Munich", "User is a nurse"))
    _fill(open_store(), model)
    store, file = open_store(), _file(open_store())
    file["past"] = {k: [1.0, 2.0] for k in file["past"]}
    store._vec_file().write_text(json.dumps(file), encoding="utf-8")
    diag: dict = {}
    open_store().recall("Where is my home?", embed_fn=model.embed, diagnostics=diag)
    assert diag["degrade_reason"] is None and open_store().lacks_vector()
    _fill(open_store(), model)
    assert {len(v) for v in _file(open_store())["past"].values()} == {len(TOPICS) + 1}


def test_vectors_of_earlier_wordings_do_not_keep_another_model_out(open_store):
    first, second = Model(), Model(size=3)
    fact = open_store().add(_fact("User lives in Munich", "User is a nurse"))
    _fill(open_store(), first)
    open_store().update(fact.id, text="User lives in Berlin")
    assert _file(open_store())["vectors"] == {} and len(_file(open_store())["past"]) == 1
    open_store().add(_fact(MILA))
    _fill(open_store(), second)
    file = _file(open_store())
    assert not open_store().lacks_vector() and len(file["vectors"]) == 2
    assert {len(v) for v in (*file["vectors"].values(), *file["past"].values())} == {len(TOPICS) + 4}


def test_a_long_fact_alone_is_found_by_what_it_said_before(open_store):
    model = Model()
    open_store().add(_fact("User keeps a garden and writes about it. " * 16, "User is a nurse"), any_length=True)
    _fill(open_store(), model)
    diag: dict = {}
    assert len(open_store().recall("Who took care of patients?", embed_fn=model.embed, diagnostics=diag)) == 1
    assert next(iter(diag["matches"].values())).past == ("User is a nurse",)


def test_a_long_fact_alone_gets_the_vectors_of_another_model(open_store):
    first, second = Model(), Model(size=3)
    first.model_path, second.model_path = "one.gguf", "two.gguf"
    open_store().add(_fact("User keeps a garden and writes about it. " * 16, "User is a nurse"), any_length=True)
    _fill(open_store(), first)
    assert first.asked.count("User is a nurse") == 1
    _fill(open_store(), second)
    assert {len(v) for v in _file(open_store())["past"].values()} == {len(TOPICS) + 4}
    assert len(open_store().recall("Who took care of patients?", embed_fn=second.embed)) == 1


def test_a_text_that_has_a_vector_is_not_embedded_again(open_store):
    model = Model()
    for record in (_fact("User lives in Munich", "User is a nurse"), _fact("User works as a pilot", "User is a nurse"), _fact("User is a nurse")):
        open_store().add(record)
    _fill(open_store(), model)
    assert sorted(model.asked) == ["User is a nurse", "User lives in Munich", "User works as a pilot"]
    store = open_store()
    changed = [r for r in store.all() if r.text == "User lives in Munich"]
    changed[0].text = "User is a nurse"
    assert store.texts_to_embed(changed) == []


def test_undoing_a_correction_keeps_the_vector_of_what_it_undoes(open_store):
    model = Model()
    fact = open_store().add(_fact("User lives in Berlin", source="user"), embed_fn=model.embed)
    assert open_store()._archive_forgotten([open_store().get(fact.id)])
    open_store().update(fact.id, text="User lives in Munich", embed_fn=model.embed)
    vector = _file(open_store())["vectors"][fact.id]
    assert open_store().restore_forgotten(fact.id).text == "User lives in Berlin"
    assert _file(open_store())["past"] == {_text_fp("User lives in Munich"): vector}
    assert fact.id not in _file(open_store())["vectors"]


@pytest.mark.parametrize("mark", [["a"], {"a": 1}, 7])
def test_a_damaged_fingerprint_costs_only_its_vector(open_store, mark):
    model = Model()
    fact = open_store().add(_fact("User lives in Munich", "User is a nurse"))
    _fill(open_store(), model)
    store, file = open_store(), _file(open_store())
    file["fp"][fact.id] = mark
    store._vec_file().write_text(json.dumps(file), encoding="utf-8")
    assert open_store()._vectors == {} and len(open_store()._past) == 1
    _fill(open_store(), model)
    assert not open_store().lacks_vector()


@pytest.mark.parametrize("past", ["x", [1], {"a": "b"}, {"a": []}, None, "words"])
def test_a_damaged_part_of_the_file_costs_only_the_vectors_in_it(open_store, past):
    model = Model()
    fact = open_store().add(_fact("User lives in Munich", "User is a nurse"))
    _fill(open_store(), model)
    store, file = open_store(), _file(open_store())
    file["past"] = {k: ["x"] * 6 for k in file["past"]} if past == "words" else past
    store._vec_file().write_text(json.dumps(file), encoding="utf-8")
    assert fact.id in open_store()._vectors and open_store().lacks_vector()
    _fill(open_store(), model)
    assert not open_store().lacks_vector()


def test_learning_meets_a_fact_by_the_meaning_of_what_it_said_before(open_store):
    model = Model()
    open_store().add(_fact("User works as a pilot", "User is a nurse"))
    _fill(open_store(), model)
    assert _learn(open_store(), "Someone takes care of patients in a hospital", model)["updated"] == 1
    assert [w.text for w in earlier(open_store().all()[0])] == ["User works as a pilot", "User is a nurse"]


def test_nothing_is_written_once_that_is_not_allowed(open_store):
    model = Model()
    open_store().add(_fact("User lives in Munich", "User is a nurse"), embed_fn=model.embed)
    before = _file(open_store())
    allowed = iter([True, False])
    assert open_store().backfill_vectors(model.embed, allowed=lambda: next(allowed)) == 0
    assert _file(open_store()) == before
