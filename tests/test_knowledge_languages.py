# SPDX-License-Identifier: AGPL-3.0-or-later
"""The Knowledge search in English, German, French and Spanish.

``fixtures/knowledge_languages.json`` holds 40 invented passages a language, questions with
one right passage each, questions near a topic that no passage answers, and messages that
have nothing to do with them."""

from __future__ import annotations

import base64
import gzip
import hashlib
import json
import struct
from pathlib import Path

import pytest

from localm.rag.bm25 import BM25, ENGLISH_STOP_WORDS, QUERY_FILLER, root
from localm.rag.store import Collection
from localm.textlang import ASKING_WORDS, SMALL_WORDS, asking_words, language_of

FIXTURES = Path(__file__).parent / "fixtures"
SET = json.loads((FIXTURES / "knowledge_languages.json").read_text(encoding="utf-8"))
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

@pytest.mark.parametrize("lang, least", [("en", 36), ("de", 40), ("fr", 39), ("es", 35)])
@pytest.mark.parametrize("where", ["alone", "together"])
def test_a_question_with_the_words_of_a_passage_finds_it(alone, together, where, lang, least):
    coll = together if where == "together" else alone[lang]
    found = {p["id"] for p in LANGS[lang]["passages"] if p["id"] in _found(coll, p["same"])}
    assert len(found) >= least
    assert set(SET["found_before"]["words"][where][lang]) <= found


class _Vectors:
    """The recorded vectors of bge-small-en-v1.5 for the set."""

    def __init__(self):
        raw = json.loads(gzip.decompress((FIXTURES / "knowledge_languages_bge.json.gz").read_bytes()))
        self.model, self.vectors = raw["model"], raw["vectors"]

    def __call__(self, texts):
        blobs = [base64.b64decode(self.vectors[hashlib.sha256(t.encode("utf-8")).hexdigest()[:20]]) for t in texts]
        return [list(map(float, struct.unpack(f"<{len(b)}b", b))) for b in blobs]


@pytest.fixture(scope="module")
def vectors():
    return _Vectors()


def _with_vectors(coll, vectors, monkeypatch):
    monkeypatch.setattr(coll, "_vectors", vectors([c["text"] for c in coll._chunks]))
    monkeypatch.setattr(coll, "embedding_model", lambda: vectors.model)
    return coll


@pytest.mark.parametrize("lang, same, fresh, unrelated", [("en", 39, 24, 1), ("de", 40, 24, 8), ("fr", 40, 28, 3), ("es", 37, 25, 4)])
@pytest.mark.parametrize("where", ["alone", "together"])
def test_with_the_small_model_nothing_found_before_is_lost(
        alone, together, vectors, monkeypatch, where, lang, same, fresh, unrelated):
    coll = _with_vectors(together if where == "together" else alone[lang], vectors, monkeypatch)
    d = LANGS[lang]
    found = {p["id"] for p in d["passages"] if p["id"] in _found(coll, p["same"], embed_fn=vectors)}
    assert set(SET["found_before"]["vectors"][where][lang]) <= found and len(found) >= same
    assert all(p["id"] in _found(coll, p["word"], embed_fn=vectors) for p in d["passages"])
    assert sum(f["id"] in _found(coll, f["question"], embed_fn=vectors) for f in d["fresh"]) >= fresh
    assert sum(bool(_found(coll, q, embed_fn=vectors)) for q in d["unrelated"]) <= unrelated


@pytest.mark.parametrize("lang", LANGS)
@pytest.mark.parametrize("where", ["alone", "together"])
def test_one_word_finds_its_passage_alone_and_in_a_question(alone, together, where, lang):
    coll = together if where == "together" else alone[lang]
    passages = LANGS[lang]["passages"]
    assert all(p["id"] in _found(coll, p["word"]) for p in passages)
    asked = [form.replace("{a}", p["word"]) for form in LANGS[lang]["forms"] for p in passages[10:20]]
    right = [p["id"] for _ in LANGS[lang]["forms"] for p in passages[10:20]]
    assert sum(r in _found(coll, q) for q, r in zip(asked, right, strict=True)) >= 130


@pytest.mark.parametrize("lang, least, near", [("en", 24, 12), ("de", 24, 8), ("fr", 27, 21), ("es", 25, 16)])
def test_questions_nobody_had_seen(alone, lang, least, near):
    assert sum(f["id"] in _found(alone[lang], f["question"]) for f in LANGS[lang]["fresh"]) >= least
    assert sum(bool(_found(alone[lang], q)) for q in LANGS[lang]["near"]) <= near


@pytest.mark.parametrize("lang", LANGS)
def test_a_message_about_something_else_finds_nothing(alone, lang):
    assert sum(bool(_found(alone[lang], q)) for q in LANGS[lang]["unrelated"]) <= 3


# ------------------------------------------------- small collections

@pytest.mark.parametrize("lang, least", [("en", 35), ("de", 40), ("fr", 39), ("es", 36)])
def test_a_collection_of_five_passages_answers_as_well(tmp_path, lang, least):
    passages, found = LANGS[lang]["passages"], 0
    for start in range(0, 40, 5):
        few = passages[start:start + 5]
        coll = _collection(tmp_path, few)
        found += sum(p["id"] in _found(coll, p["same"]) for p in few)
    assert found >= least


@pytest.mark.parametrize("lang, least", [("en", 13), ("de", 11), ("fr", 11), ("es", 9)])
def test_the_small_documents_by_words_alone(tmp_path, lang, least):
    document = json.loads((FIXTURES / "knowledge_small_documents.json").read_text(encoding="utf-8"))["languages"][lang]
    coll = _collection(tmp_path, document["pieces"])
    assert sum(q["id"] in _found(coll, q["question"]) for q in document["questions"]) >= least
    assert not any(_found(coll, q) for q in document["unrelated"])


# ------------------------------------------------- one word, and one that stands nowhere

@pytest.mark.parametrize("lang, word", [("en", "first"), ("de", "minuten"), ("fr", "environ"), ("es", "después")])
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
FRENCH = "Le chien que nous avons dans la maison est très gentil avec les enfants."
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
    assert index.counted("garden einer") == {"garden"}
    assert index.scores("todo")[1] > 0


@pytest.mark.parametrize("question, subject", [
    ("What does the document say about treacle?", {"treacle"}), ("Was steht auf welcher Seite zum Sauerteig?", {"sauerteig"}),
    ("Montre-moi les passages sur la mouture", {"mouture"}), ("¿Qué dice el documento sobre la tesorera?", {"tesorera"}),
    ("Wie lange gilt die Kaution?", {"kaution"}), ("How hot should the oven be?", {"oven"}), ("Is there hot water?", {"hot", "water"}),
    ("Danke schön, super, bis später!", {"schön"}), ("Merci beaucoup pour tout", set())])
def test_the_subject_of_a_question_is_without_the_asking_words(question, subject):
    texts = [p["text"] for lang in LANGS for p in LANGS[lang]["passages"]]
    assert BM25(texts, stop_words=ENGLISH_STOP_WORDS, languages=True).subject(question) == subject


@pytest.mark.parametrize("lang, one, other, same", [
    ("de", "katze", "katzen", True), ("de", "kinder", "kind", True), ("de", "rad", "rade", False), ("de", "tee", "teer", False),
    ("es", "cerrada", "cerrado", True), ("es", "plaza", "plazo", False), ("es", "libre", "libro", False), ("fr", "porte", "port", False)])
def test_the_forms_of_a_word_share_a_root(lang, one, other, same):
    assert (root(one, lang) == root(other, lang)) is same


def test_a_question_finds_another_form_of_its_word_in_its_language_only(tmp_path):
    coll = _collection(tmp_path, [{"id": "de", "text": GERMAN + " Katzen sind erlaubt."}, {"id": "en", "text": ENGLISH + " The Katzen family lives next door."}])
    assert _found(coll, "Was ist mit einer Katze?") == ["en", "de"] or _found(coll, "Was ist mit einer Katze?") == ["de", "en"]
    assert _found(coll, "What about the Katze?") == []


@pytest.mark.parametrize("lang, question, asked, topic", [
    ("en", "How hot should the oven be?", "hot", "Is there hot water?"), ("de", "Wie lange gilt die Frist?", "lange", "Gibt es lange Leinen?"),
    ("fr", "Combien de temps dure le trajet ?", "temps", "Le temps est couvert"), ("es", "¿A qué hora abre?", "hora", "La hora extra"),
    ("de", "Guten Morgen!", "morgen", "Kommt morgen jemand?")])
def test_what_follows_a_word_for_how_is_no_topic_there(lang, question, asked, topic):
    assert asked in asking_words(question, lang) and asked not in asking_words(topic, lang)


def test_two_forms_of_a_word_in_a_question_count_once():
    index = BM25([GERMAN + " Eine Katze ist erlaubt.", GERMAN + " Zwei Katzen sind erlaubt."], stop_words=ENGLISH_STOP_WORDS, languages=True)
    assert index.scores("Was ist mit der Katze und den Katzen?") == index.scores("Was ist mit der Katze?")
    assert all(index.scores("Was ist mit der Katze?"))


@pytest.mark.parametrize("size", [3, 12, 60])
def test_two_of_three_words_are_enough_in_a_german_collection_of_any_size(tmp_path, size):
    coll = _collection(tmp_path, [{"id": "boiler", "text": "Wir haben einen Boiler, und die Heizung ist auch dort. Der Monteur muss sie im Herbst warten."}] + [
        {"id": n, "text": f"Das ist etwas ganz anderes und hat die Nummer {n}, wie wir es immer machen."} for n in range(size - 1)])
    assert _found(coll, "Wird der Boiler vom Monteur jährlich geprüft?") == ["boiler"]


def test_a_small_word_of_the_texts_is_not_taken_for_one_that_stands_nowhere(tmp_path):
    texts = [ENGLISH, ENGLISH + " And more.", GERMAN, "Timéo a eu le BCG, et le carnet est dans la boîte avec les autres.", "Nous avons le chien et le chat dans la maison."]
    coll = _collection(tmp_path, [{"id": i, "text": t} for i, t in enumerate(texts)])
    assert BM25(texts, stop_words=ENGLISH_STOP_WORDS, languages=True).language("Timéo a eu le BCG ?") is None
    assert _found(coll, "Timéo a eu le BCG ?") == [3]


def test_an_english_question_about_a_word_no_text_holds_finds_nothing_in_a_small_collection(tmp_path):
    coll = _collection(tmp_path, [{"id": 0, "text": "The hill is 412 meters tall and was first climbed in 1921."},
                                  {"id": 1, "text": "The bakery opens at six."}, {"id": 2, "text": "The reactor is old."}])
    assert _found(coll, "How tall was the first skyscraper in meters?") == []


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
    ("Kosten Umzug Klavier", None), ("Kündigung ohne Grund", None), (GERMAN, "de"), (FRENCH, "fr"), (ENGLISH, None),
    ("¿Precio?", "es"), ("Los Angeles to Las Vegas", None), ("Chez Nous serves lunch from noon.", None),
    ("What is the EU AI Act?", None), ("MIT license", None), ("", None)])
def test_several_small_words_tell_the_language_of_a_text(text, lang):
    assert language_of(text) == lang


@pytest.mark.parametrize("question, german, read_as", [
    ("Kündigung ohne Grund", 4, "de"), ("Kündigung ohne Grund", 1, None), ("Kündigung ohne Grund", 0, None),
    ("Wie kann ich kündigen?", 1, "de"), ("Klavier", 10, "de"), ("Klavier", 4, None), ("the piano", 10, None)])
def test_a_question_needs_the_fewer_small_words_the_more_texts_are_in_its_language(question, german, read_as):
    index = BM25([GERMAN] * german + [ENGLISH] * (10 - german), stop_words=ENGLISH_STOP_WORDS, languages=True)
    assert index._read_as(question) == read_as
    assert index.language("Klavier") is None


# ------------------------------------------------- short and awkward questions

SAFETY = ["The AI model must be audited before release.", "Road safety: wear a helmet and a vest.", "Fire safety rules for the kitchen."]


@pytest.mark.parametrize("question, texts, right", [
    ("AI safety", SAFETY, []), ("AI safety", [*SAFETY, FRENCH], []), ("ai", SAFETY, [0]),
    ("AI", ["AI EU summary table", "Another page"], [0]), ("MIT license", ["The MIT license allows reuse.", "A fishing license costs 10.", GERMAN], [0]),
    ("What is on page 3?", ["Invoice 3 was paid late.", "The garden has 3 apple trees."], []),
    ("What is on page 2.1?", ["Buy 1 get 2 free.", "Nothing."], []), ("What isn't covered?", ["The pump isn't here today.", "Other"], []),
    ("section 5", ["Section 5: Termination of the contract.", "Section 7: Costs."], [0]), ("page 12", ["Page 12 lists the parts.", "Page 9."], [0]),
    ("Was passiert bei Betrug im Verein?", [GERMAN, "Der Verein trifft sich im Haus, und wir sind immer da.", "Bei Betrug wird das Mitglied sofort von der Liste des Vereins gestrichen."], [2]),
    ("Wie geht's?", ["Anna's bike is red.", "Tom's house is old.", GERMAN], []),
    ("tax filing", ["Tax rates for 2024", "Tax filing ends in May"], [1]),
    ("car insurance", ["Car insurance covers theft.", "Home insurance covers fire.", FRENCH], [0]),
    ("Frist der Kündigung", [GERMAN, SAFETY[0]], [0])])
def test_no_abbreviation_number_or_ordinary_word_opens_the_door(tmp_path, question, texts, right):
    coll = _collection(tmp_path, [{"id": n, "text": t} for n, t in enumerate(texts)])
    assert _found(coll, question) == right


def test_a_question_to_a_document_names_its_topic_itself(tmp_path):
    coll = _collection(tmp_path, [{"id": "router", "text": "Router reset: hold the button."}, {"id": "boiler", "text": "Boiler reset: press the red key."}])
    question = "What does it say about reset?"
    assert sorted(_found(coll, question)) == ["boiler", "router"]
    assert _found(coll, question, context="Tell me about the boiler") == ["boiler"]
    assert _found(coll, "What did it say about that?") == []


# ------------------------------------------------- beside a search model

def _embedded(tmp_path, monkeypatch, texts, cosines, model="bge-small-en-v1.5"):
    """A collection whose passages have the given cosines to every question."""
    coll = _collection(tmp_path, [{"id": n, "text": t} for n, t in enumerate(texts)])
    monkeypatch.setattr(coll, "_vectors", [[c, (1 - c * c) ** 0.5] for c in cosines])
    monkeypatch.setattr(coll, "embedding_model", lambda: model)
    return coll, lambda asked: [[1.0, 0.0] for _ in asked]


def test_words_fill_the_places_the_similarity_leaves_free(tmp_path, monkeypatch):
    texts = ["Notice period of the tenancy", "Tenancy notice and period, the form"] + [f"Something near number {n}" for n in range(4)]
    coll, embed = _embedded(tmp_path, monkeypatch, texts, [0.1, 0.2, 0.9, 0.88, 0.86, 0.1])
    found = _found(coll, "notice period tenancy", embed_fn=embed)
    assert len(found) == 4 and {2, 3, 4} < set(found)


@pytest.mark.parametrize("model", ["bge-small-en-v1.5", "nomic-embed-text-v1.5"])
def test_an_english_model_is_asked_second_about_a_german_question(tmp_path, monkeypatch, model):
    texts = [GERMAN, "Der Garten ist im Sommer für alle offen, und wir freuen uns.", ENGLISH]
    question = "Was steht zur Kündigung?"
    coll, embed = _embedded(tmp_path, monkeypatch, texts, [0.1, 0.9, 0.8], model)
    hits = coll.query(question, k=4, relevant_only=True, embed_fn=embed)
    assert [h["source"] for h in hits] == [0] and hits[0]["score"] == 1.0
    assert _found(coll, "Was kostet das Klavier?", embed_fn=embed) == [1, 2]


def test_an_english_question_to_a_mostly_german_collection_keeps_the_similarity(tmp_path, monkeypatch):
    texts = [p["text"] for p in LANGS["de"]["passages"][:10]] + ["Rainy vacation days are lost.", "Staff get thirty days of annual leave."]
    coll, embed = _embedded(tmp_path, monkeypatch, texts, [0.1] * 10 + [0.2, 0.95])
    assert _found(coll, "vacation days", embed_fn=embed) == [11, 10]


def test_the_places_are_shown_by_score_and_a_reranker_reads_the_filled_ones_too(tmp_path, monkeypatch):
    texts = ["Notice period of the tenancy", "Tenancy notice and period, the form"] + [f"Something near number {n}" for n in range(2)]
    coll, embed = _embedded(tmp_path, monkeypatch, texts, [0.1, 0.2, 0.9, 0.88])
    hits = coll.query("notice period tenancy", k=4, relevant_only=True, embed_fn=embed)
    assert len(hits) == 4 and [h["score"] for h in hits] == sorted((h["score"] for h in hits), reverse=True)
    read = []

    def rerank(_question, given):
        read.extend(given)
        return [float(len(given) - n) for n in range(len(given))]
    assert len(_found(coll, "notice period tenancy", embed_fn=embed, rerank_fn=rerank)) == 4
    assert sorted(read) == sorted(texts)

    def broken(_question, _given):
        raise RuntimeError("gone")
    assert len(_found(coll, "notice period tenancy", embed_fn=embed, rerank_fn=broken, rerank_min_score=0.5)) == 4


@pytest.mark.parametrize("keep", [None, range(0, 160, 3)])
def test_the_plain_index_is_the_one_without_languages(keep):
    texts = [p["text"] for lang in LANGS for p in LANGS[lang]["passages"]]
    index = BM25(texts, stop_words=ENGLISH_STOP_WORDS, languages=True)
    if keep is not None:
        index, texts = index.visible(list(keep)), [texts[i] for i in keep]
    plain, old, docs = index.plain(), BM25(texts, stop_words=ENGLISH_STOP_WORDS), list(range(len(texts)))
    for lang in LANGS:
        for p in LANGS[lang]["passages"][::4]:
            assert plain.scores(p["same"]) == pytest.approx(old.scores(p["same"]))
            assert plain.coverage(p["same"], docs) == pytest.approx(old.coverage(p["same"], docs))


def test_a_hidden_document_changes_no_hit_for_others(tmp_path, monkeypatch):
    texts = ["How to add a comment to a font", "The comment is short."]
    shown = _collection(tmp_path, [{"id": n, "text": t} for n, t in enumerate(texts)])
    whole = _collection(tmp_path, [{"id": n, "text": t} for n, t in enumerate([*texts, FRENCH, FRENCH, FRENCH])])
    monkeypatch.setattr(whole, "_closed_sources", lambda _sender: {2, 3, 4})
    for question in ("comment font", "comment", "add font", "avec les enfants"):
        strip = [[(h["text"], h["score"]) for h in c.query(question, k=4, relevant_only=True)] for c in (whole.open_view(), shown)]
        assert strip[0] == strip[1]


# ------------------------------------------------- collections that are there already

def test_a_stored_collection_is_searched_anew_without_a_change_on_disk(tmp_path):
    coll = Collection("old", base=tmp_path).create()
    coll.add_uploads([{"filename": f"{p['id']}.txt", "data": p["text"].encode("utf-8")} for p in LANGS["de"]["passages"][:6]])
    files = {f: f.read_bytes() for f in coll.dir.rglob("*") if f.is_file()}
    assert files
    hits = Collection("old", base=tmp_path).query("Was steht im Dokument zum Sauerteig?", k=4, relevant_only=True)
    assert [Path(h["source"]).name for h in hits] == ["upload:de04.txt"]
    assert {f: f.read_bytes() for f in coll.dir.rglob("*") if f.is_file()} == files
