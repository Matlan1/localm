# SPDX-License-Identifier: AGPL-3.0-or-later
"""A fact of any length: whole here, its beginning in a version that knows only short ones."""

from __future__ import annotations

import json
import os
import re
import threading
import time
import types

import pytest

from localm.memory import (MAX_TEXT_LEN, FactTooLong, Match, MemoryRecord, MemoryStore, PendingCorrection, fit_facts,
                           longrecall, run_consolidation)
from localm.memory.backfill import backfill_all
from localm.memory.longtext import SHORT_TEXT_LEN, beginning, join_line, line_key, split_line
from localm.memory.relevance import lexical_match
from localm.memory.store import MemoryFileInUse
from localm.plugins.builtin.memory import plug
from localm.rag.bm25 import BM25, ENGLISH_STOP_WORDS
from localm.textlang import as_one, one_each


@pytest.fixture
def open_store(tmp_path):
    return lambda: MemoryStore("owner", "chat", root=tmp_path)


def _long(start: str, words: int = 400) -> str:
    return start + " " + " ".join(f"word{n}." for n in range(words)) + " The end."


def _lines(store) -> list[dict]:
    return [json.loads(line) for line in store.path.read_text(encoding="utf-8").splitlines()]


def _texts(store) -> list[str]:
    return [r.text for r in store.all()]


RENT = _long("The rent is 780 euros.")
SAME = _long("The rent is 780 euros.") + " And one more."
LINES = "Recipe for bread:\n- 500 g flour\n- water\n" + _long("Knead it.")
BULLET = "- * " + _long("Care plan for Oma.")
SPACES = "The rent  is 780\teuros. " + RENT.split("euros. ", 1)[1] + " Third."
ALL = [RENT, SAME, LINES, BULLET, SPACES, "I like tea."]


# ---- the store of version 0.3.6 ---------------------------------------------- #

def _old_key(text: str) -> str:
    return " ".join(text.casefold().split())


def _old_bullet(line: str) -> str:
    return re.sub(r"^[\s\-*]+", "", line).strip()


def _old_page_save(store, change=lambda text: text) -> None:
    """What 0.3.6 did when its list was opened, *change*d and saved, on the file of *store*."""
    records = _lines(store)
    shown = "\n".join(f"- {r['text']}" for r in records)
    facts = [_old_bullet(ln)[:500] for ln in change(shown).splitlines() if _old_bullet(ln)]
    base = {_old_key(_old_bullet(ln)) for ln in shown.splitlines() if _old_bullet(ln)}
    existing: dict = {}
    for r in records:
        existing.setdefault(_old_key(r["text"]), r)
    seen, out = set(), []
    for f in facts:
        key = _old_key(f)
        if key in seen:
            continue
        seen.add(key)
        keep = existing.get(key) or MemoryRecord(text=f, source="user").to_dict()
        keep["text"] = f
        out.append(keep)
    out += [r for r in records if _old_key(r["text"]) not in seen and _old_key(r["text"]) not in base]
    store.path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out), encoding="utf-8")


def test_a_long_fact_comes_back_whole(open_store):
    store = open_store()
    for text in ALL:
        store.add(MemoryRecord(text=text, source="user", meta={"mine": 1}))
    again = open_store()
    assert _texts(again) == ALL
    assert all(r.meta == {"mine": 1} for r in again.all())


def test_an_older_version_sees_one_short_line_each_and_no_two_alike(open_store):
    store = open_store()
    for text in [*ALL, beginning(RENT)]:
        store.add(MemoryRecord(text=text, source="user"))
    seen = [line["text"] for line in _lines(store)]
    assert all(len(text) <= SHORT_TEXT_LEN and "\n" not in text for text in seen)
    assert len({line_key(text) for text in seen}) == len(seen)
    assert all(text == _old_bullet(text) for text in seen)
    assert [text.endswith("...]") or bool(re.search(r"\[\.\.\. \d\]$", text)) for text in seen] == [True] * 5 + [False, True]
    assert _texts(open_store()) == [*ALL, beginning(RENT)]


def test_a_save_of_the_list_in_0_3_6_leaves_every_long_fact_whole(open_store):
    store = open_store()
    for text in ALL:
        store.add(MemoryRecord(text=text, source="user"))
    _old_page_save(store)
    assert _texts(open_store()) == ALL
    _old_page_save(store, lambda shown: shown.replace("I like tea.", "I like coffee."))
    assert sorted(_texts(open_store())) == sorted([*ALL[:-1], "I like coffee."])
    _old_page_save(store)
    assert len(open_store()) == len(ALL)


def test_a_beginning_changed_elsewhere_counts_and_the_old_whole_can_be_brought_back(open_store):
    store = open_store()
    fact = store.add(MemoryRecord(text=RENT, source="user"))
    line = _lines(store)[0]
    line["text"] = "The rent is 800 euros."
    store.path.write_text(json.dumps(line) + "\n", encoding="utf-8")

    changed = open_store()
    assert _texts(changed) == ["The rent is 800 euros."]
    changed.add(MemoryRecord(text="I like tea."))
    assert "full_text" not in store.path.read_text(encoding="utf-8")
    assert [e["text"] for e in open_store().forgotten()] == [RENT]
    changed.add(MemoryRecord(text="I like coffee."))
    assert len(open_store().forgotten()) == 1
    assert open_store().restore_forgotten(fact.id).text == RENT
    assert _texts(open_store())[0] == RENT


def test_the_old_whole_stays_in_its_line_while_it_cannot_be_archived(open_store, monkeypatch):
    store = open_store()
    store.add(MemoryRecord(text=RENT, source="user"))
    line = _lines(store)[0]
    store.path.write_text(json.dumps({**line, "text": "The rent is 800 euros."}) + "\n", encoding="utf-8")
    changed = open_store()
    with monkeypatch.context() as broken:
        broken.setattr(MemoryStore, "_archive_forgotten", lambda self, records: not records)
        changed.add(MemoryRecord(text="I like tea."))
    assert _texts(open_store())[0] == "The rent is 800 euros."
    open_store().add(MemoryRecord(text="I like coffee."))
    assert [e["text"] for e in open_store().forgotten()] == [RENT]


def test_deleting_and_clearing_leave_nothing_of_a_changed_long_fact(open_store):
    for drop in (lambda s: s.delete(s.all()[0].id), lambda s: s.clear(include_forgotten=True)):
        store = open_store()
        store.add(MemoryRecord(text=RENT, source="user"))
        line = _lines(store)[0]
        store.path.write_text(json.dumps({**line, "text": "The rent is 800 euros."}) + "\n", encoding="utf-8")
        drop(open_store())
        held = "".join(p.read_text(encoding="utf-8") for p in store.path.parent.iterdir() if p.is_file())
        assert "word399" not in held


def _changed_elsewhere(open_store, text=RENT, to="The rent is 800 euros."):
    store = open_store()
    fact = store.add(MemoryRecord(text=text, source="synth"))
    lines = _lines(store)
    lines[-1]["text"] = to
    store.path.write_text("".join(json.dumps(line) + "\n" for line in lines), encoding="utf-8")
    return fact


def test_the_old_whole_is_archived_when_the_record_is_forgotten_or_the_list_is_opened(open_store):
    fact = _changed_elsewhere(open_store)
    assert open_store().forget(fact.id)
    assert [e["text"] for e in open_store().forgotten()] == ["The rent is 800 euros.", RENT]
    _changed_elsewhere(open_store, SAME)
    open_store().settle_replaced()
    assert open_store().forgotten()[0]["text"] == SAME
    before = open_store().path.stat().st_mtime_ns
    open_store().settle_replaced()
    assert open_store().path.stat().st_mtime_ns == before


def test_a_fact_taken_out_of_the_list_is_not_archived(open_store):
    _changed_elsewhere(open_store)
    open_store().replace([])
    assert open_store().forgotten() == [] and len(open_store()) == 0


def test_a_long_text_does_not_push_out_an_old_whole_that_cannot_be_archived(open_store, monkeypatch):
    fact = _changed_elsewhere(open_store)
    with monkeypatch.context() as broken:
        broken.setattr(MemoryStore, "_archive_forgotten", lambda self, records: not records)
        with pytest.raises(MemoryFileInUse):
            open_store().update(fact.id, text=LINES)
    open_store().update(fact.id, text=LINES)
    assert _texts(open_store()) == [LINES] and [e["text"] for e in open_store().forgotten()] == [RENT]


def test_an_archived_beginning_is_like_no_other_line(open_store):
    store = open_store()
    first, second = (store.add(MemoryRecord(text=t, source="user")) for t in (RENT, SAME))
    assert store.forget(second.id)
    store.add(MemoryRecord(text=SAME + " A third one.", source="user"))
    archived = [json.loads(line)["text"] for line in store._forgotten_file().read_text(encoding="utf-8").splitlines()]
    seen = [line["text"] for line in _lines(store)] + archived
    assert len(seen) == 3 and len({line_key(text) for text in seen}) == 3
    assert store.restore_forgotten(second.id).text == SAME and first.id != second.id


def test_clearing_takes_vectors_written_after_the_store_was_opened(open_store):
    open_store().add(MemoryRecord(text=RENT))
    opened = open_store()
    _fill(open_store(), Model())
    file = opened.path.with_suffix(".vec.json")
    assert file.is_file()
    opened.clear(include_forgotten=True)
    assert not file.is_file()


def test_a_forgotten_long_fact_comes_back_whole(open_store):
    store = open_store()
    fact = store.add(MemoryRecord(text=LINES, source="user"))
    assert store.forget(fact.id)
    [entry] = open_store().forgotten()
    assert (entry["text"], entry["meta"]) == (LINES, {})
    assert open_store().restore_forgotten(fact.id).text == LINES
    assert open_store().forgotten() == []


@pytest.mark.parametrize("line, text, old", [
    ({"text": "Short.", "meta": {"full_text": 7}}, "Short.", ""),
    ({"text": "", "meta": {"full_text": RENT}}, RENT, ""),
    ({"text": beginning(RENT, 12), "meta": {"full_text": RENT}}, RENT, ""),
    ({"text": beginning(RENT)[:-1], "meta": {"full_text": RENT}}, beginning(RENT)[:-1], RENT),
    ({"text": "Short.", "meta": None}, "Short.", ""),
])
def test_what_a_line_says(line, text, old):
    data, left = join_line(line)
    assert (data["text"], left) == (text, old)
    assert "full_text" not in (data["meta"] or {})


@pytest.mark.parametrize("text", ["-" * 600, "\n" * 5 + "x" * 600, "* " * 400 + "end", "\u2028".join(["ein Satz"] * 100)])
def test_every_long_text_has_a_beginning(text):
    line = split_line({"text": text, "meta": {}})
    assert 0 < len(line["text"]) <= SHORT_TEXT_LEN and len(line["text"].splitlines()) == 1
    assert join_line(line)[0] == {"text": text, "meta": {}}


def test_the_limit(open_store):
    store = open_store()
    store.add(MemoryRecord(text="x" * MAX_TEXT_LEN))
    with pytest.raises(FactTooLong):
        store.add(MemoryRecord(text="x" * (MAX_TEXT_LEN + 1)))
    assert MAX_TEXT_LEN == 20_000 and len(open_store()) == 1


def test_the_vector_file_is_written_only_when_a_vector_changed(open_store, monkeypatch):
    store = open_store()
    def embed(texts):
        return [[1.0, float(len(t))] for t in texts]
    one = store.add(MemoryRecord(text="I like tea."), embed_fn=embed)
    two = store.add(MemoryRecord(text="I like coffee."), embed_fn=embed)
    file = store.path.with_suffix(".vec.json")
    written = []
    real = MemoryStore._save_vectors
    monkeypatch.setattr(MemoryStore, "_save_vectors", lambda self: (written.append(1), real(self))[1])

    store.recall("tea", embed_fn=embed, reinforce=True)
    open_store().update(one.id, importance=0.9)
    assert not written and open_store().get(one.id).importance == 0.9
    open_store().update(one.id, text="I like green tea.", embed_fn=embed)
    assert len(written) == 1 and json.loads(file.read_text())["vectors"][one.id] == [1.0, 17.0]
    open_store().delete(two.id)
    assert len(written) == 2 and list(json.loads(file.read_text())["vectors"]) == [one.id]
    file.write_text("{", encoding="utf-8")
    open_store().update(one.id, importance=0.5)
    assert len(written) == 3 and not file.is_file()


# ---- recall ------------------------------------------------------------------- #

LEASE = ("Lease of the flat in Lindenstrasse. " + "The tenant keeps the stairs clean every second week. " * 12
         + "The deposit is three monthly rents and is paid back within six months. "
         + "Pets need the written consent of the landlord. " + "The heating is serviced every autumn. " * 12)
RECIPE = ("Sourdough bread of my grandmother. " + "Stir the starter with lukewarm water. " * 14
          + "Bake it for fifty minutes at 230 degrees. " + "Let the loaf rest on a rack. " * 14)
SHORT = ["I am allergic to nuts.", "My sister Mia plays football.", "I work as a nurse in Hamburg.",
         "I like green tea.", "My car is a red Skoda.", "The dentist is Dr. Weber.", "I drink no coffee after noon.",
         "My flat is on the third floor.", "I am learning the violin.", "My cat is called Momo."]


class Model:
    """A stand-in for the search model: one number per topic; counts and can hold its calls."""

    TOPICS = (("deposit", "bail", "security"), ("bake", "oven", "degrees"), ("pets", "cat", "dog"), ("tea", "drink"))

    def __init__(self, path="models/one.gguf", error=None):
        self.model_path, self.error, self.calls = path, error, []

    def embed(self, texts):
        self.calls.append(list(texts))
        if self.error:
            raise self.error
        return [[0.01, *(float(sum(w in t.lower() for w in words)) for words in self.TOPICS)] for t in texts]


def _fill(store, model):
    while store.backfill_vectors(model.embed):
        pass


@pytest.fixture
def store(open_store):
    made = open_store()
    for text in [LEASE, *SHORT, RECIPE]:
        made.add(MemoryRecord(text=text, source="user"))
    return made


QUESTIONS = ["How much is the deposit for the flat?", "What does my sister play?", "Which tea do I like?",
             "How long does the bread bake?", "What is my name?", "What is the capital of Peru?", "Who is my dentist?"]


@pytest.mark.parametrize("model", [None, Model()])
def test_the_short_facts_are_found_as_without_long_ones(open_store, tmp_path, model):
    alone, beside = MemoryStore("owner", "chat", root=tmp_path / "alone"), open_store()
    for text in SHORT:
        alone.add(MemoryRecord(text=text, source="user", created=1000.0, last_used=1000.0))
    for text in [LEASE, *SHORT, RECIPE]:
        beside.add(MemoryRecord(text=text, source="user", created=1000.0, last_used=1000.0))
    embed = model.embed if model else None
    if model:
        _fill(alone, model)
        _fill(beside, model)
    for question in QUESTIONS:
        assert beside._relevance(question, embed) == alone._relevance(question, embed), question
        assert beside._eligible(question, embed) == alone._eligible(question, embed), question
        one, two = {}, {}
        found = [r.text for r in beside.recall(question, embed_fn=embed, k=32, now=2000.0, diagnostics=one)]
        assert ([t for t in found if len(t) <= SHORT_TEXT_LEN]
                == [r.text for r in alone.recall(question, embed_fn=embed, k=32, now=2000.0, diagnostics=two)]), question
        assert one["common"] == two["common"] and one["degrade_reason"] == two["degrade_reason"]


def test_a_long_fact_is_found_by_its_words_with_the_place(store):
    found = {}
    first = store.recall("How much is the deposit in the lease?", diagnostics=found)[0]
    assert first.text == LEASE.strip()
    match = found["matches"][first.id]
    assert match.how == "word" and any("deposit" in first.text[a:b] for a, b in match.places)
    block, sent = fit_facts([first], ["How much is the deposit in the lease?"], found["matches"])
    assert "three monthly rents" in block and "of" in sent[0]


@pytest.mark.parametrize("message", ["What is the capital of Peru?", "Write a poem about the sea and every wave.",
                                     "Explain how a transistor works.", "Thanks, that is all!"])
def test_a_message_about_something_else_brings_no_long_fact(store, message):
    assert not [r for r in store.recall(message) if len(r.text) > SHORT_TEXT_LEN]


def test_a_long_fact_is_found_by_the_meaning_of_one_part(store):
    model = Model()
    _fill(store, model)
    found = {}
    first = store.recall("When do I see my security again?", embed_fn=model.embed, diagnostics=found)[0]
    match = found["matches"][first.id]
    assert (first.text, match.how) == (LEASE.strip(), "meaning")
    assert all("deposit" in first.text[a:b] for a, b in match.places)
    assert found["n_vectors"] == len(store) and found["degrade_reason"] is None


def test_only_long_facts_say_why_meaning_was_not_used(open_store):
    store = open_store()
    store.add(MemoryRecord(text=LEASE, source="user"))
    for model, reason in ((None, "no_embedder"), (Model(), "no_vectors")):
        found = {}
        store.recall("deposit", embed_fn=model and model.embed, diagnostics=found)
        assert found["degrade_reason"] == reason
    _fill(store, Model())
    for model, reason in ((Model(error=RuntimeError("x")), "query_embed_failed"), (Model(), None)):
        found = {}
        assert store.recall("deposit", embed_fn=model.embed, diagnostics=found)
        assert found["degrade_reason"] == reason


# ---- the vectors of a long fact -------------------------------------------------- #

def test_the_parts_are_embedded_one_by_one_newest_fact_first_and_saved_per_fact(store, open_store):
    model = Model()
    assert store.backfill_vectors(model.embed) == len(SHORT)
    model.calls.clear()
    assert store.backfill_vectors(model.embed) == 1
    assert all(len(call) == 1 for call in model.calls) and "".join(c[0] for c in model.calls) == RECIPE.strip()
    assert open_store().vectorless_count() == 1
    assert store.backfill_vectors(model.embed) == 1 and store.backfill_vectors(model.embed) == 0
    kept = json.loads(store.path.with_suffix(".vec.json").read_text())
    assert len(kept["vectors"]) == len(SHORT) and len(kept["parts"]) == 2 and kept["parts_model"] == "one.gguf"


def test_another_model_or_text_makes_them_again(store, open_store):
    _fill(store, Model())
    assert not open_store().lacks_parts("one.gguf") and open_store().lacks_parts("two.gguf")
    other = Model("models/two.gguf")
    assert open_store().recall("security", embed_fn=other.embed) == []
    _fill(open_store(), other)
    assert not open_store().lacks_parts("two.gguf")
    lease = next(r for r in open_store().all() if r.text == LEASE.strip())
    open_store().update(lease.id, text=LEASE + "And the garden.")
    assert open_store().lacks_parts("two.gguf") and open_store().vectorless_count() == 1


def test_short_facts_get_vectors_of_another_model_beside_a_long_one(open_store):
    class Longer(Model):
        def embed(self, texts):
            return [[*v, 0.5] for v in super().embed(texts)]
    store = open_store()
    store.add(MemoryRecord(text=LEASE, source="user"))
    short = store.add(MemoryRecord(text="I drink tea.", source="user"))
    _fill(store, Model())
    store.update(short.id, text="I drink green tea.")
    _fill(open_store(), Longer("models/two.gguf"))
    assert open_store().vectorless_count() == 0
    assert open_store()._vector_status(Longer().embed, "tea") == (True, None)


def test_an_archive_that_cannot_be_read_stops_neither_saving_nor_recall(store, open_store, monkeypatch, caplog):
    def held(self):
        raise PermissionError("held by another program")
    monkeypatch.setattr(MemoryStore, "_forgotten_lines", held)
    store.add(MemoryRecord(text="I bought a bike.", source="user"))
    assert "I bought a bike." in _texts(open_store()) and "archive cannot be read" in caplog.text
    assert store.recall("Which bike did I buy?", reinforce=True)


def test_a_use_that_cannot_be_saved_still_gives_the_facts(store, monkeypatch):
    def full(self):
        raise OSError("no space")
    monkeypatch.setattr(MemoryStore, "_save", full)
    found = {}
    assert store.recall("Which tea do I like?", reinforce=True, diagnostics=found) and found["reinforce_skipped"]


def test_restoring_an_older_text_keeps_the_long_one(open_store, monkeypatch):
    store = open_store()
    fact = store.add(MemoryRecord(text="I rent a flat in Bern.", source="user"))
    assert store._archive_forgotten([fact])
    store.update(fact.id, text=LEASE)
    with monkeypatch.context() as broken:
        broken.setattr(MemoryStore, "_archive_forgotten", lambda self, records: not records)
        with pytest.raises(MemoryFileInUse):
            open_store().restore_forgotten(fact.id)
    assert _texts(open_store()) == [LEASE.strip()]
    assert open_store().restore_forgotten(fact.id).text == "I rent a flat in Bern."
    assert LEASE.strip() in [e["text"] for e in open_store().forgotten()]
    assert open_store().restore_forgotten(fact.id).text == LEASE.strip()


def test_saving_a_long_fact_embeds_nothing(open_store):
    model, store = Model(), open_store()
    fact = store.add(MemoryRecord(text=LEASE), embed_fn=model.embed)
    store.update(fact.id, text=RECIPE, embed_fn=model.embed)
    store.replace([*store.all(), MemoryRecord(text=LEASE)], embed_fn=model.embed)
    assert model.calls == [] and store.lacks_vector()


def test_a_part_that_cannot_be_embedded_ends_only_that_fact(store):
    class Weak(Model):
        def embed(self, texts):
            if any("230 degrees" in t for t in texts):
                raise RuntimeError("too much")
            return super().embed(texts)
    for rec in store.all():
        store.update(rec.id, created=2.0 if rec.text == RECIPE.strip() else 1.0)
    failed, model = set(), Weak()
    while store.backfill_vectors(model.embed, failed=failed):
        pass
    assert [text for _id, text in failed] == [RECIPE.strip()] and store.vectorless_count() == 1


def test_vectors_that_are_damaged_or_of_another_file_are_made_again(store, open_store, tmp_path):
    paths = [tmp_path / name / "model.gguf" for name in ("a", "b")]
    for n, path in enumerate(paths):
        path.parent.mkdir()
        path.write_bytes(b"x" * (n + 1))
    _fill(store, Model(paths[0]))
    assert open_store().lacks_parts(longrecall.model_of(Model(paths[1]).embed))
    assert not open_store().lacks_parts(longrecall.model_of(Model(paths[0]).embed))
    file = store.path.with_suffix(".vec.json")
    data = json.loads(file.read_text())
    next(iter(data["parts"].values()))["q"] = "AAAA"
    file.write_text(json.dumps(data), encoding="utf-8")
    assert open_store().vectorless_count() == 1


def test_the_sweep_hands_long_facts_to_the_background_fill(store, tmp_path):
    later, model = [], Model()
    root = store.path.parents[1]
    done = backfill_all(root, model.embed, later=lambda s: later.append(s.path))
    assert (done["embedded"], done["remaining"], later) == (len(SHORT), 0, [store.path])
    assert backfill_all(root, model.embed)["embedded"] == 2
    assert backfill_all(root, model.embed, later=later.append) and len(later) == 1


def test_whoever_waits_for_the_model_goes_before_the_next_part(store, monkeypatch):
    model, order, asked = Model(), [], iter([False] * 3 + [True, True] + [False] * 999)
    store.backfill_vectors(model.embed)
    real = model.embed
    monkeypatch.setattr(model, "embed", lambda texts: (order.append("part"), real(texts))[1])
    monkeypatch.setattr("localm.memory.store.time.sleep", lambda s: order.append("wait"))
    store.backfill_vectors(model.embed, waiting=lambda: next(asked))
    assert order[:6] == ["part", "part", "part", "wait", "wait", "part"]


def test_a_vector_fill_that_is_not_allowed_any_more_writes_nothing(store):
    store.backfill_vectors(Model().embed)
    answers = iter([True, True, False])
    assert store.backfill_vectors(Model().embed, allowed=lambda: next(answers)) == 0
    assert store.vectorless_count() == 2


def test_a_recall_asks_the_model_once_even_when_it_fails(store):
    _fill(store, Model())
    broken = Model(error=RuntimeError("x"))
    store.recall("When is the deposit paid back?", also="And pets?", embed_fn=broken.embed)
    assert len(broken.calls) == 1


def test_a_question_waits_for_the_model_only_a_moment(store):
    class Busy(Model):
        def embed_within(self, texts, seconds):
            self.calls.append(seconds)
            raise TimeoutError
    _fill(store, Model())
    busy, found = Busy(), {}
    assert store.recall("How much is the deposit in the lease?", embed_fn=busy.embed, diagnostics=found)
    assert busy.calls == [3.0] and found["degrade_reason"] == "query_embed_failed"


def test_packed_vectors_keep_their_nearness():
    vectors = [[0.3, -0.2, 0.9], [0.0, 0.0, 0.0], [1e-9, 2e-9, 0.0]]
    near = longrecall.nearness(longrecall.pack(vectors), 3, [0.3, -0.2, 0.9])
    assert near[0] == pytest.approx(1.0, abs=1e-3) and near[1] == 0.0
    assert longrecall.nearness(longrecall.pack(vectors), 3, [1.0, 2.0]) is None
    assert longrecall.nearness("no base64!", 3, [1.0]) is None


# ---- learning ------------------------------------------------------------------- #

def _learn(store, facts, decision="UPDATE", embed_fn=None):
    asked = []

    def complete(prompt):
        asked.append(prompt)
        if "CANDIDATE:" in prompt:
            return json.dumps({"decision": decision, "confidence": 0.99})
        return json.dumps({"facts": [{"fact": f, "confidence": 0.9} for f in facts]})
    said = " ".join(f.replace("The user's ", "My ").replace("The user ", "I ") for f in facts)
    out = run_consolidation(store, "User: " + said, complete, embed_fn=embed_fn)
    return out, asked


@pytest.fixture
def learns(monkeypatch):
    monkeypatch.setattr("localm.memory.consolidate.writes_allowed", lambda surface: True)


@pytest.mark.parametrize("decision", ["UPDATE", "DELETE", "ADD"])
def test_what_is_learned_never_replaces_or_deletes_a_long_fact(open_store, learns, decision):
    store, model = open_store(), Model()
    store.add(MemoryRecord(text=LEASE, source="import"))
    _fill(store, model)
    out, asked = _learn(store, ["The user pays a security of 900 euros."], decision, model.embed)
    assert sorted(_texts(open_store())) == sorted([LEASE.strip(), "The user pays a security of 900 euros."])
    assert out["proposed"] == 0 and len(asked) == 2
    assert "three monthly rents" in asked[1] and len(asked[1]) < 3000


def test_what_stands_in_a_long_fact_is_not_learned_again(open_store, learns):
    store = open_store()
    store.add(MemoryRecord(text=LEASE + " The user keeps a rabbit with written consent.", source="user"))
    out, asked = _learn(store, ["The user keeps a rabbit with written consent"], "NO_OP")
    assert (out["added"], out["noop"], len(open_store())) == (0, 1, 1)
    assert "keeps a rabbit with written consent" in asked[1]
    # Not word for word one of its sentences: it is learned, whatever the model says.
    out, asked = _learn(store, ["The user's deposit is three monthly rents."], "NO_OP")
    assert out["added"] == 1 and "three monthly rents and is paid back" in asked[1]
    out, asked = _learn(store, ["The user's deposit was a bicycle."], "NO_OP")
    assert out["added"] == 1 and len(asked) == 1


def test_the_model_decides_whether_the_same_words_say_the_same(open_store, learns):
    store = open_store()
    store.add(MemoryRecord(text=LEASE + " She should eat meat twice a week.", source="user"))
    out, asked = _learn(store, ["The user does not eat meat."], "ADD")
    assert out["added"] == 1 and "eat meat twice" in asked[1]


@pytest.mark.parametrize("reply", ["I think these two are different.", "", "<think>The first one says", '{"decision": "MAYBE"}'])
def test_an_answer_that_cannot_be_read_does_not_cost_the_new_fact(open_store, learns, reply):
    store = open_store()
    store.add(MemoryRecord(text=LEASE, source="user"))
    fact = "The user's deposit is three monthly rents."
    out = run_consolidation(store, "User: My deposit is three monthly rents.", lambda prompt: reply if "CANDIDATE:" in prompt
                            else json.dumps({"facts": [{"fact": fact, "confidence": 0.9}]}))
    assert out["added"] == 1 and fact in _texts(open_store())


def test_a_long_fact_does_not_hide_the_short_one_that_is_replaced(open_store, learns):
    class Towns(Model):
        TOPICS = (("berlin", "munich", "lives", "moved"), ("deposit",))
    store, model = open_store(), Towns()
    store.add(MemoryRecord(text="User lives in Berlin.", source="synth"), embed_fn=model.embed)
    store.add(MemoryRecord(text=LEASE + " She moved and lives in Munich since May.", source="user"))
    _fill(store, model)
    out, _ = _learn(store, ["The user moved to Munich last month."], "UPDATE", model.embed)
    assert out["updated"] == 1 and len(open_store()) == 2
    assert "The user moved to Munich last month." in _texts(open_store())


def test_a_fact_that_became_long_meanwhile_is_left_alone(open_store, learns):
    store = open_store()
    fact = store.add(MemoryRecord(text="The user lives in Berlin.", source="synth"))

    def complete(prompt):
        if "CANDIDATE:" in prompt:
            open_store().update(fact.id, text=LEASE)
            return json.dumps({"decision": "UPDATE", "confidence": 0.99})
        return json.dumps({"facts": [{"fact": "The user now lives in Munich.", "confidence": 0.9}]})
    run_consolidation(store, "User: I now live in Munich.", complete)
    assert _texts(open_store())[0] == LEASE.strip()


def test_a_fact_that_differs_in_a_name_is_not_taken_for_the_same(open_store, learns):
    store = open_store()
    store.add(MemoryRecord(text="The user lives in Berlin.", source="synth"))
    out, asked = _learn(store, ["The user lives in Bern."], "UPDATE")
    assert (out["updated"], len(asked), _texts(open_store())) == (1, 2, ["The user lives in Bern."])
    out, asked = _learn(store, ["The user lives in Bern"], "UPDATE")
    assert (out["noop"], len(asked)) == (1, 1)


def test_two_learned_facts_that_differ_in_a_name_are_both_kept(open_store, learns):
    store = open_store()
    out, _ = _learn(store, ["The user worked in Berlin.", "The user worked in Bern."], "ADD")
    assert out["added"] == 2


def test_a_suggestion_about_a_long_fact_is_neither_kept_nor_applied(open_store):
    store = open_store()
    fact = store.add(MemoryRecord(text="I live in Berlin.", source="user"))
    def suggestion():
        return PendingCorrection(target_id=fact.id, action="delete", target_text="x", proposed_text="")
    old = suggestion()
    assert store.propose_corrections([old]) == 1
    store.update(fact.id, text=LEASE)
    assert open_store().resolve_correction(old.id, True)["status"] == "target_gone"
    assert open_store().propose_corrections([suggestion()]) == 0
    assert _texts(open_store()) == [LEASE.strip()] and open_store().corrections() == []


def test_a_long_fact_of_a_program_ages_and_pushes_out_nothing_typed(open_store):
    store = open_store()
    store.add(MemoryRecord(text=LEASE, source="synth", importance=0.5, created=1.0))
    assert store.prune() == 1 and [e["text"] for e in open_store().forgotten()] == [LEASE.strip()]
    store.add(MemoryRecord(text=RECIPE, source="synth", importance=0.5))
    for n in range(3):
        store.add(MemoryRecord(text=f"Fact {n}.", source="user", importance=1.0))
    assert store.prune(n_max=3) == 1 and sorted(_texts(open_store())) == ["Fact 0.", "Fact 1.", "Fact 2."]


def test_a_long_fact_is_never_forgotten_by_age_or_for_room(open_store):
    store = open_store()
    store.add(MemoryRecord(text=LEASE, source="import", importance=0.0, created=1.0))
    for n in range(4):
        store.add(MemoryRecord(text=f"Fact {n}.", source="user", importance=1.0))
    assert store.prune(n_max=3) == 2
    assert LEASE.strip() in _texts(open_store())


def test_no_unrelated_profile_facts_come_beside_a_long_one(open_store):
    store = open_store()
    for text in ("I am allergic to nuts.", "My shoe size is 44.", LEASE):
        store.add(MemoryRecord(text=text, source="user"))
    found = {}
    assert [r.text for r in store.recall("How high is my deposit in the lease?", diagnostics=found)] == [LEASE.strip()]
    assert found["trust_fallback"] == 0


# ---- the plugin ------------------------------------------------------------------ #

@pytest.fixture
def plugin(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCALM_HOME", str(tmp_path))
    monkeypatch.setenv("LOCALM_MODE", "log")
    monkeypatch.setattr(plug, "_home", lambda: tmp_path)
    monkeypatch.setattr(plug, "_memory_root", lambda: tmp_path / "memory")
    monkeypatch.setattr(plug, "_fill_failed", {})
    return plug


def test_a_message_starts_the_filling_of_a_long_fact(plugin, monkeypatch):
    model, started = Model(), []
    monkeypatch.setattr(plugin, "_embed_fn", lambda: model.embed)
    monkeypatch.setattr(plugin, "_fill_vectors_later", lambda store: started.append(store.path))
    store = plugin._chat_store()
    store.add(MemoryRecord(text=LEASE, source="user"))
    ctx = types.SimpleNamespace(state={}, principal=None, scopes=(), on_status=None)
    plugin._memory_inlet([{"role": "user", "content": "How high is the deposit?"}], ctx)
    assert started == [store.path] == [plugin._chat_path()]
    assert "three monthly rents" in str(ctx.state["memory_used"]) or ctx.state["memory_used"]
    assert plugin._fill_one(store.path, set()) is False and not plugin._chat_store().lacks_vector()
    plugin._memory_inlet([{"role": "user", "content": "How high is the deposit?"}], ctx)
    assert len(started) == 1


def test_a_long_fact_that_cannot_be_embedded_is_tried_once(plugin, monkeypatch):
    model = Model(error=RuntimeError("x"))
    monkeypatch.setattr(plugin, "_embed_fn", lambda: model.embed)
    store = plugin._chat_store()
    store.add(MemoryRecord(text=LEASE, source="user"))
    for _ in range(3):
        plugin._fill_one(store.path, set())
    assert len(model.calls) == 1
    assert not store.lacks_parts("one.gguf", plugin._fill_failed[(str(store.path), "one.gguf")])


def test_a_long_text_in_a_summary_is_never_judged_or_written_over(plugin, tmp_path, monkeypatch):
    store = plugin._chat_store()
    fact = store.add(MemoryRecord(text=LEASE, kind="episodic", source="synth", meta={"session": "s", "session_mtime": 1.0}))
    assert plugin._prune_trivial_episodes(store, lambda prompt: "DROP") == 0
    folder = tmp_path / "sessions"
    folder.mkdir()
    (folder / "s.jsonl").write_text(json.dumps({"type": "user", "data": {"content": "the budget and the hiring plan"}}) + "\n"
                                    + json.dumps({"type": "llm", "data": {"content": "fine"}}), encoding="utf-8")
    os.utime(folder / "s.jsonl", (1_700_000_000, 1_700_000_000))
    plugin._store_episodes(plugin._chat_store(), lambda prompt: "Planned the budget cuts and the hiring freeze", embed_fn=None)
    assert plugin._chat_store().get(fact.id).text == LEASE.strip()


def test_somebody_who_waits_for_the_real_lock_is_counted_and_gives_up_in_time(monkeypatch):
    from localm.inference import embedder
    emb = object.__new__(embedder.IsolatedEmbedder)
    emb.model_path, emb.effective_pooling, emb.active_requests = "x.gguf", 0, 0
    emb._rpc_lock, emb._stopped = threading.RLock(), False
    emb._runner = types.SimpleNamespace(is_alive=lambda: True, embed=lambda texts: [[1.0]] * len(texts))
    monkeypatch.setattr(emb, "_call_locked", lambda call: call(emb._runner), raising=False)
    monkeypatch.setattr(embedder, "_EMBEDDER", emb)
    assert emb.embed_within(["a", "b"], 5) == [[1.0], [1.0]] and not plug._embedder_waited_for()
    held, go = threading.Event(), threading.Event()

    def hold():
        with emb._rpc_lock:
            held.set()
            go.wait(30)
    holder = threading.Thread(target=hold)
    holder.start()
    held.wait(30)
    waited = []

    def ask():
        with pytest.raises(TimeoutError):
            emb.embed_within(["a"], 0.5)
        waited.append(1)
    asker = threading.Thread(target=ask)
    asker.start()
    until = time.monotonic() + 30
    while not plug._embedder_waited_for() and time.monotonic() < until and not waited:
        time.sleep(0.005)
    seen = plug._embedder_waited_for() or bool(waited)
    asker.join(30)
    go.set()
    holder.join(30)
    assert seen and waited == [1] and emb.active_requests == 0
    assert emb.embed(["a"]) == [[1.0]]


# ---- a word with a hyphen or an apostrophe ------------------------------------------ #

def test_a_joined_word_is_one_word():
    assert as_one({"aujourd", "hui", "gris"}, "Quel temps gris aujourd\u2019hui, non ?") == [{"aujourd", "hui"}, {"gris"}]
    assert as_one({"mail", "schreiben"}, "Eine E-Mail schreiben") == [{"mail"}, {"schreiben"}]
    assert one_each({"apr\u00e8s", "midi"}, "un apr\u00e8s-midi") == {"apr\u00e8s"}


def test_a_joined_word_counts_once_wherever_topic_words_are_counted():
    index = BM25(["Il fait beau aujourd'hui.", "Le chat dort.", "Aujourd et rien."], stop_words=ENGLISH_STOP_WORDS, languages=True)
    query = "Quel temps gris aujourd'hui"
    assert index.matched_terms(query, [0, 1]) == [1, 0]
    assert index.held_terms(query) == 1 and index.counted_terms(query) == index.counted_terms("Quel temps gris demain")
    assert not lexical_match({"aujourd", "hui", "gris"}, {"aujourd", "hui"}, query=query)
    assert lexical_match({"aujourd", "hui", "gris"}, {"aujourd", "hui", "gris"}, query=query)
    assert not lexical_match({"aujourd", "hui"}, {"aujourd"}, query="aujourd'hui")


def test_two_pieces_of_a_joined_word_do_not_make_a_match_clear():
    fact = MemoryRecord(text="Notre voyage. " + "Le train part tard. " * 40 + "Le lac un apr\u00e8s-midi. " + "On dort bien. " * 40)
    long = fit_facts([fact], ["Quel est le pluriel de apr\u00e8s-midi ?"], {fact.id: Match("word")}, room=6400)
    clear = fit_facts([fact], ["Le lac un apr\u00e8s-midi ?"], {fact.id: Match("word")}, room=6400)
    assert len(long.block) < 1200 < len(clear.block)


def test_a_long_fact_with_only_a_piece_of_a_joined_word_is_not_meant():
    text = "Mon contrat. " + "Le loyer est de 700 euros. " * 30 + "Rien apr\u00e8s dix heures. " + "La cave est au fond. " * 10
    assert longrecall.by_words([text], "Une sieste d'apr\u00e8s-midi") == {}
    assert longrecall.by_words([text], "Combien fait le loyer ?")


def test_the_long_fact_that_is_nearest_of_all_is_not_pushed_out_by_short_ones(open_store):
    class Near(Model):
        def embed(self, texts):
            return [[1.0, 0.0] if t.startswith("What does") else [0.95, 0.3122] if "deposit" in t else [0.8, 0.6] for t in texts]
    store = open_store()
    store.add(MemoryRecord(text=LEASE, source="user"))
    for n in range(10):
        store.add(MemoryRecord(text=f"The note number {n} is about trains.", source="user"))
    _fill(store, Near())
    records = open_store().recall("What does the note say about the deposit?", embed_fn=Near().embed)
    assert len(records) == 6 and records[0].text == LEASE.strip()


def test_short_facts_that_mean_the_opposite_do_not_push_out_the_long_one(open_store):
    class Opposite(Model):
        def embed(self, texts):
            return [[1.0, 0.0] if t.startswith("What is") else [0.4, 0.9165] if "three monthly" in t else [-0.2, 0.9798] for t in texts]
    store = open_store()
    store.add(MemoryRecord(text=LEASE, source="user"))
    for n in range(9):
        store.add(MemoryRecord(text=f"The deposit for bottle {n} is small.", source="user"))
    _fill(store, Opposite())
    records = open_store().recall("What is the deposit?", embed_fn=Opposite().embed)
    assert len(records) == 6 and records[0].text == LEASE.strip()


def test_a_single_word_brings_no_more_than_the_small_room(open_store):
    store = open_store()
    pills = " ".join(f"Entry {n}: the pill of box {n} is taken with water." for n in range(300))
    store.add(MemoryRecord(text=pills, source="user"))
    for n in range(5):
        store.add(MemoryRecord(text=f"House {n}. " + "The pill box is in the hall. " + "Nothing else is here to say. " * 40, source="user"))
    found = {}
    records = store.recall("What is a pill?", diagnostics=found)
    block, sent = fit_facts(records, ["What is a pill?"], found["matches"], room=6400)
    given = sum(b - a for item in sent for a, b in item.get("parts", [(0, item.get("of", len(item["text"])))]))
    assert sent and given <= 1200 and len(block) < 2000
