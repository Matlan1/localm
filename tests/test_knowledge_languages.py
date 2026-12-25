# SPDX-License-Identifier: AGPL-3.0-or-later
"""The Knowledge search in English, German, French and Spanish.

``fixtures/knowledge_languages.json`` holds 40 invented passages a language, questions with
one right passage each, questions near a topic that no passage answers, and messages that
have nothing to do with them."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from localm.rag.bm25 import BM25, ENGLISH_STOP_WORDS, QUERY_FILLER
from localm.rag.store import Collection
from localm.textlang import ASKING_WORDS, SMALL_WORDS, leading_language

SET = json.loads((Path(__file__).parent / "fixtures" / "knowledge_languages.json").read_text(encoding="utf-8"))
LANGS = SET["languages"]
FORM = {"en": "What does the document say about {}?", "de": "Was steht im Dokument über {}?",
        "fr": "Que dit le document sur {} ?", "es": "¿Qué dice el documento de {}?"}


def _collection(tmp_path, passages):
    coll = Collection("kb", base=tmp_path, cache=False)
    coll._chunks = [{"id": n, "text": p["text"], "source": p["id"]} for n, p in enumerate(passages)]
    coll._vectors = None
    return coll


def _found(coll, question, **kw):
    return [h["source"] for h in coll.query(question, k=4, relevant_only=True, **kw)]


@pytest.fixture(scope="module")
def alone(tmp_path_factory):
    return {lang: _collection(tmp_path_factory.mktemp(lang), LANGS[lang]["passages"]) for lang in LANGS}


@pytest.fixture(scope="module")
def together(tmp_path_factory):
    return _collection(tmp_path_factory.mktemp("all"), [p for lang in LANGS for p in LANGS[lang]["passages"]])


# ------------------------------------------------- the whole set, words only

@pytest.mark.parametrize("lang, least", [("en", 35), ("de", 37), ("fr", 39), ("es", 31)])
@pytest.mark.parametrize("where", ["alone", "together"])
def test_a_question_with_the_words_of_a_passage_finds_it(alone, together, where, lang, least):
    coll = together if where == "together" else alone[lang]
    found = {p["id"] for p in LANGS[lang]["passages"] if p["id"] in _found(coll, p["same"])}
    assert len(found) >= least
    lost = set(SET["found_before"]["words"][where][lang]) - found
    assert lost <= ({"de22"} if where == "together" else set())


@pytest.mark.parametrize("lang", LANGS)
@pytest.mark.parametrize("where", ["alone", "together"])
def test_one_word_finds_its_passage_alone_and_in_a_question(alone, together, where, lang):
    coll = together if where == "together" else alone[lang]
    passages = LANGS[lang]["passages"]
    assert all(p["id"] in _found(coll, p["word"]) for p in passages)
    asked = [form.replace("{a}", p["word"]) for form in LANGS[lang]["forms"] for p in passages[10:20]]
    right = [p["id"] for _ in LANGS[lang]["forms"] for p in passages[10:20]]
    assert sum(r in _found(coll, q) for q, r in zip(asked, right, strict=True)) >= 130


@pytest.mark.parametrize("lang, least, near", [("en", 23, 8), ("de", 23, 4), ("fr", 26, 16), ("es", 25, 11)])
def test_questions_nobody_had_seen(alone, lang, least, near):
    assert sum(f["id"] in _found(alone[lang], f["question"]) for f in LANGS[lang]["fresh"]) >= least
    assert sum(bool(_found(alone[lang], q)) for q in LANGS[lang]["near"]) <= near


@pytest.mark.parametrize("lang", LANGS)
def test_a_message_about_something_else_finds_nothing(alone, lang):
    assert sum(bool(_found(alone[lang], q)) for q in LANGS[lang]["unrelated"]) <= 2


# ------------------------------------------------- one word, and one that stands nowhere

@pytest.mark.parametrize("lang, word", [("en", "first"), ("de", "minuten"), ("fr", "heures"), ("es", "personas")])
def test_a_word_in_a_quarter_of_the_passages_is_found_like_a_rare_one(alone, lang, word):
    coll = alone[lang]
    holding = {p["id"] for p in LANGS[lang]["passages"] if word in p["text"].lower()}
    assert len(holding) >= 9
    for question in (word, FORM[lang].format(word)):
        hits = _found(coll, question)
        assert len(hits) == 4 and any(h in holding for h in hits)


@pytest.mark.parametrize("lang", LANGS)
def test_two_words_of_which_one_stands_nowhere_are_no_hit(alone, lang):
    singles = [p["word"] for p in LANGS[lang]["passages"] if p["word"].isalpha()]
    assert len(singles) > 30
    assert not any(_found(alone[lang], f"{w} Mondlandungsfeier") for w in singles)


# ------------------------------------------------- the index

GERMAN = "Die Kündigung ist mit einer Frist von drei Monaten möglich, und sie muss schriftlich sein."
ENGLISH = "The tenancy can be ended with three months of notice, and the notice has to be in writing."


def test_small_words_go_by_the_language_of_each_text():
    index = BM25([GERMAN, ENGLISH], stop_words=ENGLISH_STOP_WORDS, languages=True)
    assert [index.language_of(i) for i in (0, 1)] == ["de", None]
    assert index.scores("die mit einer und") == [0.0, 0.0]
    assert index.scores("Kündigung")[0] > 0
    plain = BM25([GERMAN], stop_words=ENGLISH_STOP_WORDS)
    assert plain.scores("die mit einer und")[0] > 0


def test_english_texts_are_indexed_and_scored_as_without_languages():
    texts = [p["text"] for p in LANGS["en"]["passages"]]
    new, old = (BM25(texts, stop_words=ENGLISH_STOP_WORDS, languages=on) for on in (True, False))
    assert new._postings == old._postings
    for p in LANGS["en"]["passages"]:
        assert new.scores(p["same"]) == old.scores(p["same"])


def test_a_small_word_of_the_texts_counts_when_a_text_holds_it():
    index = BM25([GERMAN, "Todo list for the garden"], stop_words=ENGLISH_STOP_WORDS, languages=True)
    assert index.subject("garden einer") == {"garden"}
    assert index.scores("todo")[1] > 0


@pytest.mark.parametrize("question, subject", [
    ("What does the document say about treacle?", {"treacle"}), ("Was steht auf welcher Seite zum Sauerteig?", {"sauerteig"}),
    ("Montre-moi les passages sur la mouture", {"mouture"}), ("¿Qué dice el documento sobre la tesorera?", {"tesorera"}),
    ("Danke schön, super!", {"schön"}), ("Merci beaucoup", set())])
def test_the_subject_of_a_question_is_without_the_asking_words(question, subject):
    texts = [p["text"] for lang in LANGS for p in LANGS[lang]["passages"]]
    assert BM25(texts, stop_words=ENGLISH_STOP_WORDS, languages=True).subject(question) == subject


def test_hidden_texts_do_not_change_what_counts():
    texts = [ENGLISH, "How to add a comment", GERMAN, "Le comment et le pourquoi des choses que nous avons dans la vie"]
    whole = BM25(texts, stop_words=ENGLISH_STOP_WORDS, languages=True)
    seen, fresh = whole.visible([0, 1]), BM25(texts[:2], stop_words=ENGLISH_STOP_WORDS, languages=True)
    for question in ("notice einer", "avec writing", "comment", "the notice period"):
        assert seen.scores(question) == fresh.scores(question)
        assert seen.subject(question) == fresh.subject(question)


def test_the_asking_words_repeat_nothing_that_is_left_out_anyway():
    for lang, words in ASKING_WORDS.items():
        assert words and all(w == w.lower() and w.isalpha() for w in words)
        assert not words & SMALL_WORDS[lang]
    assert not ASKING_WORDS["en"] & QUERY_FILLER


@pytest.mark.parametrize("text, lang", [
    ("Kosten Umzug Klavier", None), ("Kündigung ohne Grund", "de"), ("prix des billets", "fr"), ("precio del billete", "es"),
    ("What is the price?", None), ("", None)])
def test_one_small_word_tells_the_language_of_a_question(text, lang):
    assert leading_language(text) == lang


# ------------------------------------------------- collections that are there already

def test_a_stored_collection_is_searched_anew_without_a_change_on_disk(tmp_path):
    coll = Collection("old", base=tmp_path).create()
    coll.add_uploads([{"filename": f"{p['id']}.txt", "data": p["text"].encode("utf-8")} for p in LANGS["de"]["passages"][:6]])
    files = {f: f.read_bytes() for f in coll.dir.rglob("*") if f.is_file()}
    assert files
    hits = Collection("old", base=tmp_path).query("Was steht im Dokument zum Sauerteig?", k=4, relevant_only=True)
    assert [Path(h["source"]).name for h in hits] == ["de04.txt"]
    assert {f: f.read_bytes() for f in coll.dir.rglob("*") if f.is_file()} == files
