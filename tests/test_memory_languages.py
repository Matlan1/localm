# SPDX-License-Identifier: AGPL-3.0-or-later
"""Facts in German, French and Spanish: small words make no fact fit, a shared real word
does, and a search model made for English does not decide about them."""

from __future__ import annotations

import pytest

from localm.inference.embedder import is_english_only
from localm.memory import DeferredEmbed, MemoryRecord, MemoryStore
from localm.memory.store import english_only
from localm.plugins.coder.episodes import Episode, EpisodeStore

FACTS = {
    "en": ["I drive my car to work every day", "My son is allergic to nuts", "The war walk with my dad is in May",
           "The plumber who did our boiler is called Pete", "I play the cello on Thursday evenings"],
    "de": ["Ich habe seit 2018 eine Schilddr\u00fcsenunterfunktion", "Mein Zahnarzt ist in der Bahnhofstra\u00dfe",
           "Die Kaltmiete f\u00fcr unsere Wohnung ist 940 Euro", "Ich singe am Montag im Kirchenchor",
           "Meine Schwester Katrin heiratet im Mai und ich bin dabei"],
    "fr": ["Je range ma Ventoline dans mon sac \u00e0 main", "Mon p\u00e8re a \u00e9t\u00e9 op\u00e9r\u00e9 de la hanche",
           "Nous avons une petite maison \u00e0 Clisson", "Je ne mange plus de viande depuis deux ans",
           "Le code du portail est derri\u00e8re la photo"],
    "es": ["Mi perra Canela le tiene miedo a los petardos", "Tengo la tensi\u00f3n alta y tomo enalapril",
           "Mi hija Luc\u00eda estudia en Salamanca", "Los domingos salgo en bici con el club",
           "La llave est\u00e1 con la vecina del catorce"],
}


class _Alike:
    """A search model to which all texts look alike."""

    def __init__(self, english):
        self.english_only = english

    def embed(self, texts):
        return [[1.0, 0.1] for _ in texts]


def _store(tmp_path, lang, embed_fn=None):
    store = MemoryStore("p", "chat", root=tmp_path / lang)
    store.replace([MemoryRecord(text=t, source="user") for t in FACTS[lang]], embed_fn=embed_fn)
    return store


def _found(store, question, embed_fn=None, diagnostics=None):
    return [r.text for r in store.recall(question, embed_fn=embed_fn, diagnostics=diagnostics)]


UNRELATED = [("de", "Schreibe ein Gedicht \u00fcber den Herbst und die Bl\u00e4tter"), ("de", "Erz\u00e4hl mir einen Witz"),
             ("fr", "Explique-moi la photosynth\u00e8se et comment \u00e7a marche dans une plante"),
             ("fr", "Raconte-moi une blague"), ("es", "Escribe un poema sobre el oto\u00f1o y las hojas para la clase"),
             ("es", "Cu\u00e9ntame un chiste para el fin de semana"), ("fr", "Je voudrais un po\u00e8me"), ("de", "Wo kaufen die Leute ihren Kaffee?")]
ASKED = [("de", "Wann ist mein Zahnarzttermin?", 1), ("de", "seit wann hab ich das mit der Schilddr\u00fcse?", 0),
         ("de", "Kaltmiete?", 2), ("de", "Was schenke ich Katrin?", 4), ("fr", "o\u00f9 est ma Ventoline ?", 0),
         ("fr", "Code portail", 4), ("es", "\u00bfqu\u00e9 hago con Canela si hay petardos?", 0), ("es", "\u00bfla llave?", 4),
         ("de", "Wo ist die Bahnhofstra\u00dfe?", 1), ("en", "Where's Anna's car? Don't know", 0), ("en", "Is my car insured?", 0), ("en", "What can I cook for my son?", 1), ("en", "When is the war walk?", 2)]


@pytest.mark.parametrize("model", [None, _Alike(True)])
@pytest.mark.parametrize("lang, message", UNRELATED)
def test_an_unrelated_message_gets_no_fact(tmp_path, lang, message, model):
    embed_fn = model and model.embed
    assert _found(_store(tmp_path, lang, embed_fn), message, embed_fn) == []


@pytest.mark.parametrize("model", [None, _Alike(True)])
@pytest.mark.parametrize("lang, question, fact", ASKED)
def test_a_question_that_shares_a_real_word_finds_its_fact(tmp_path, lang, question, fact, model):
    embed_fn = model and model.embed
    assert FACTS[lang][fact] in _found(_store(tmp_path, lang, embed_fn), question, embed_fn)


def test_the_reply_is_told_why_only_words_were_searched(tmp_path):
    model, told = _Alike(True), {}
    store = _store(tmp_path, "de", model.embed)
    _found(store, "Was koche ich heute f\u00fcr meine Schwester?", model.embed, told)
    assert told["degrade_reason"] == "model_language"
    _found(_store(tmp_path, "en", model.embed), "What should I cook for my son today?", model.embed, told)
    assert told["degrade_reason"] is None


@pytest.mark.parametrize("fact, question", [
    ("Sea swimming Mondays", "sea temperature?"), ("Solo travel planned", "solo trip"), ("DOS game collection", "DOS games"),
    ("Ma lives in Leeds", "ring Ma"), ("Son born 2019", "son birthday o'clock"), ("Die AI Konferenz ist im Mai", "die AI?"),
    ("Mein Server hat eine neue Font", "die Font?"), ("Das Lied hei\u00dft Heute", "heute?"),
    ("Nous partons en \u00e9t\u00e9 \u00e0 Clisson", "Que fais-tu cet \u00e9t\u00e9 ?"), ("Je fais un pas de danse", "le pas de danse"),
    ("Guardo las cartas en un sobre azul", "\u00bfD\u00f3nde est\u00e1 el sobre?")])
def test_a_real_word_that_is_small_elsewhere_still_finds_its_fact(tmp_path, fact, question):
    store = MemoryStore("p", "chat", root=tmp_path)
    store.replace([MemoryRecord(text=fact, source="user")])
    assert _found(store, question) == [fact]


@pytest.mark.parametrize("fact, question", [
    ("Je vois mon m\u00e9decin le mardi", "prendre rendez-vous chez le medecin"), ("Ma fille s'appelle Chlo\u00e9", "quel \u00e2ge a chloe"),
    ("Mi port\u00e1til tiene ocho gigas", "mi portatil va muy lento"), ("Mi impresora es una Brother", "la impresora no imprime")])
def test_a_question_typed_without_accents_finds_its_fact(tmp_path, fact, question):
    store = MemoryStore("p", "chat", root=tmp_path)
    store.replace([MemoryRecord(text=t, source="user") for t in ("Una tarde en la playa", "Un chat dans le jardin", fact)])
    assert _found(store, question) == [fact]


def test_a_foreign_question_reaches_english_facts_by_meaning(tmp_path):
    model = _Alike(True)
    store = MemoryStore("p", "chat", root=tmp_path)
    store.replace([MemoryRecord(text=t, source="synth") for t in (
        "User's birthday is March 14", "Meine Tochter ist acht Jahre alt", "User is a nurse", "User likes tea")], embed_fn=model.embed)
    found = _found(store, "Quand est-ce que je f\u00eate mon anniversaire ?", model.embed)
    assert len(found) == 2 and all(t.startswith("User") for t in found)
    far = MemoryStore("q", "chat", root=tmp_path)
    vectors = {"User is a nurse": [1.0, 0.0]}

    def apart(texts):
        return [vectors.get(t, [0.0, 1.0]) for t in texts]
    apart.english_only = True
    far.replace([MemoryRecord(text="User is a nurse", source="synth")], embed_fn=apart)
    assert _found(far, "Quand est-ce que je f\u00eate mon anniversaire ?", apart) == []


@pytest.mark.parametrize("message, facts", [
    ("mein internet geht nicht", 0), ("ich hab hunger was koche ich", 0), ("wie ist mein name", 2)])
def test_ich_and_mein_bring_facts_only_with_one_word_beside_them(tmp_path, message, facts):
    model = _Alike(True)
    store = MemoryStore("p", "chat", root=tmp_path)
    store.replace([MemoryRecord(text=t, source="user") for t in ("Ich hei\u00dfe Paula", "Ich habe zwei Katzen und einen Hund",
                                                                "Meine Tochter ist acht")], embed_fn=model.embed)
    assert len(_found(store, message, model.embed)) == facts


def test_german_names_leave_the_search_by_meaning_on(tmp_path):
    model, told = _Alike(True), {}
    store = MemoryStore("p", "chat", root=tmp_path)
    facts = ["Penicillin allergy", "Uses Neovim daily", "Van der Berg, plumber", "Das Boot, favourite", "Der Spiegel subscriber"]
    store.replace([MemoryRecord(text=t, source="user") for t in facts], embed_fn=model.embed)
    assert set(facts) == set(_found(store, "antibiotic?", model.embed, told))
    assert told["degrade_reason"] is None


def test_an_english_question_finds_its_facts_among_german_ones(tmp_path):
    model = _Alike(True)
    store = MemoryStore("p", "chat", root=tmp_path)
    store.replace([MemoryRecord(text=t, source="user") for t in [*FACTS["de"], "Penicillin allergy"]], embed_fn=model.embed)
    assert "Penicillin allergy" in _found(store, "Which antibiotic is risky for me?", model.embed)


def test_a_model_for_many_languages_still_decides(tmp_path):
    model, told = _Alike(False), {}
    store = _store(tmp_path, "de", model.embed)
    assert _found(store, "Schreibe ein Gedicht \u00fcber den Herbst und die Bl\u00e4tter", model.embed, told)
    assert told["degrade_reason"] is None


def test_learning_compares_no_german_fact_by_an_english_model(tmp_path):
    for english, near in ((True, -1), (False, 0)):
        model = _Alike(english)
        store = _store(tmp_path / str(english), "de", model.embed)
        deferred = DeferredEmbed(lambda model=model: model.embed)
        found = store.semantic_near("Ich bin nach M\u00fcnchen gezogen und wohne jetzt dort", store.all(), deferred)
        assert (found[0][0] if found else -1) == near


def test_which_models_understand_only_english():
    assert [is_english_only(p) for p in ("/m/bge-small-en-v1.5-q4_k_m.gguf", "/m/nomic-embed-text-v1.5.Q4_K_M.gguf",
                                         "/m/gte-base-en-v1.5.gguf")] == [True] * 3
    assert [is_english_only(p) for p in ("/m/embeddinggemma-300M-Q8_0.gguf", "/m/bge-m3-Q4_K_M.gguf",
                                         "/en/multilingual-e5-small.gguf", "/m/qwen-encoder.gguf", "")] == [False] * 5
    assert english_only(_Alike(True).embed) and not english_only(_Alike(False).embed) and not english_only(None)


def test_lessons_are_found_in_german_and_russian_and_not_by_small_words(tmp_path, monkeypatch):
    monkeypatch.setattr("localm.plugins.coder.episodes._embed_fn", lambda: None)
    store = EpisodeStore(tmp_path, root=tmp_path / "lessons")
    for task, lesson in (("Die Pr\u00fcfung f\u00fcr die Rechnungen ist zu langsam", "Rechnungen im Block pr\u00fcfen, nicht einzeln"),
                         ("\u0418\u0441\u043f\u0440\u0430\u0432\u0438\u0442\u044c \u043e\u0442\u0447\u0435\u0442 \u0437\u0430 \u043c\u0430\u0439", "\u041e\u0442\u0447\u0435\u0442 \u0431\u0435\u0440\u0435\u0442 \u0434\u0430\u0442\u044b \u0438\u0437 \u043a\u0430\u043b\u0435\u043d\u0434\u0430\u0440\u044f"),
                         ("load_config fails on a missing file", "load_config needs a default path")):
        store.add(Episode(task=task, lesson=lesson))
    first = [e.task[:12] for e in store.search("Warum ist die Pr\u00fcfung der Rechnungen so langsam?")]
    assert first == ["Die Pr\u00fcfung "]
    assert len(store.search("\u043e\u0442\u0447\u0435\u0442 \u0437\u0430 \u043c\u0430\u0439")) == 1
    assert store.search("Kannst du mir bitte erkl\u00e4ren, was das hier ist und wie es geht?") == []
    assert len(store.search("load config is broken")) == 1


def test_a_japanese_task_gets_the_lesson_that_shares_a_word(tmp_path, monkeypatch):
    monkeypatch.setattr("localm.plugins.coder.episodes._embed_fn", lambda: None)
    store = EpisodeStore(tmp_path, root=tmp_path / "lessons")
    for task, lesson in (("\u8a2d\u5b9a\u30d5\u30a1\u30a4\u30eb\u306e\u8aad\u307f\u8fbc\u307f\u3092\u4fee\u6b63\u3059\u308b", "\u7a7a\u306e\u30d5\u30a1\u30a4\u30eb\u3082\u78ba\u8a8d\u3059\u308b"),
                         ("\u753b\u50cf\u306e\u30b5\u30a4\u30ba\u3092\u5909\u66f4\u3059\u308b\u6a5f\u80fd\u3092\u4f5c\u308b", "\u7e26\u6a2a\u6bd4\u3092\u4fdd\u3064")):
        store.add(Episode(task=task, lesson=lesson))
    assert [e.task[:2] for e in store.search("\u753b\u50cf\u306e\u30b5\u30a4\u30ba\u304c\u304a\u304b\u3057\u3044")] == ["\u753b\u50cf"]
    assert store.search("\u30c7\u30fc\u30bf\u30d9\u30fc\u30b9\u306e\u63a5\u7d9a\u3092\u76f4\u3059") == []
