# SPDX-License-Identifier: AGPL-3.0-or-later
"""What the person said is in the memory once: a new sentence meets the stored fact it is about,
also in other words and without a search model, and different things stay apart."""

from __future__ import annotations

import json
import re
import time

import pytest

from localm.memory import MemoryRecord, MemoryStore, run_consolidation
from localm.memory.alike import MOST
from localm.memory.compare import another_thing
from localm.memory.wordings import earlier


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setattr("localm.memory.consolidate.writes_allowed", lambda surface: True)
    return tmp_path


def _open(home) -> MemoryStore:
    return MemoryStore("owner", "chat", root=home)


def _add(home, *texts, **more) -> None:
    for text in texts:
        _open(home).add(MemoryRecord(text=text, **{"source": "synth", **more}))


def _learn(home, new, reply=None, **more) -> list[list[str]]:
    """Learn *new* with *reply* for an answer, and return the facts shown in each question."""
    shown: list = []

    def complete(prompt):
        if "NEW:" not in prompt:
            return json.dumps({"facts": [{"fact": new, "confidence": 0.9}]})
        shown.append(re.findall(r"^\d\. (.*)$", prompt.split("about this user:")[1], re.MULTILINE)[3:])
        return reply(shown[-1]) if callable(reply) else reply if isinstance(reply, str) else json.dumps(reply)
    run_consolidation(_open(home), "The conversation.", complete, **more)
    return shown


def _held(home) -> dict:
    return {r.text: [w.text for w in earlier(r)] for r in _open(home).all()}


@pytest.mark.parametrize("stored, new", [
    ("User lives in Berlin", "User moved to Munich"), ("User is a nurse", "User works as a pilot"), ("User's name is Rosa", "El usuario se llama Rosa"),
    ("User's wife is called Anna", "User is divorced"), ("Der Nutzer hei\u00dft Rosa", "Der Name des Nutzers ist Rosi"), ("User is 41 years old", "User turned 42"), ("User eats meat every day", "User is off meat"),
    ("Der Nutzer wohnt in Kiel", "Der Nutzer ist nach L\u00fcbeck gezogen"), ("Der Nutzer hat aufgeh\u00f6rt, Rauch zu konsumieren.", "Der Nutzer raucht nicht mehr."),
    ("Der Nutzer arbeitet als Hebamme", "Der Nutzer ist Pilot"), ("Der Nutzer ist verheiratet", "Der Nutzer ist geschieden"),
    ("L'utilisateur habite \u00e0 Lyon", "L'utilisateur a d\u00e9m\u00e9nag\u00e9 \u00e0 Lille"), ("L'utilisateur vit \u00e0 Metz", "L'utilisateur a emm\u00e9nag\u00e9 \u00e0 Lille"), ("L'utilisateur a arr\u00eat\u00e9 l'alcool", "L'utilisateur ne boit plus d'alcool"),
    ("L'utilisateur a 5 ans", "L'utilisateur a f\u00eat\u00e9 son anniversaire"), ("L'utilisateur est professeur", "L'utilisateur travaille dans une librairie"),
    ("El usuario vive en Sevilla", "El usuario se ha mudado a M\u00e1laga"), ("El usuario estudia alem\u00e1n", "El usuario ya no aprende alem\u00e1n"),
    ("El usuario es enfermera", "El usuario trabaja en una tienda"), ("El usuario tiene 38 a\u00f1os", "El usuario cumpli\u00f3 39 a\u00f1os")])
def test_a_sentence_in_other_words_meets_the_fact_it_is_about(home, stored, new):
    _add(home, "User has a red bicycle", stored, "User has an old piano")
    assert _learn(home, new, lambda facts: json.dumps({"number": facts.index(stored) + 1, "answer": "changed"}))
    held = _held(home)
    assert held[new] == [stored] and len(held) == 3


def test_the_same_in_other_words_is_one_fact(home):
    _add(home, "Der Nutzer raucht nicht mehr")
    _learn(home, "Der Nutzer hat aufgeh\u00f6rt, Rauch zu konsumieren", {"number": 1, "answer": "same"})
    assert _held(home) == {"Der Nutzer hat aufgeh\u00f6rt, Rauch zu konsumieren": ["Der Nutzer raucht nicht mehr"]}


@pytest.mark.parametrize("stored, new", [
    ("User has a daughter named Mila who is 7 and allergic to hazelnuts", "User has a daughter Mila, 7 years old, and she is allergic to hazelnnuts"),
    ("Der Nutzer trinkt keinen Kaffee, nur Tee", "Der Nutzer trinkt nur Tee, sonst nichts")])
def test_the_same_with_nothing_more_does_not_take_the_place_on_top(home, stored, new):
    _add(home, stored)
    _learn(home, new, {"number": 1, "answer": "same"})
    assert _held(home) == {stored: [new]}


def test_read_once_more_what_says_more_goes_below(home):
    _add(home, "User lives in Linz")
    _learn(home, "User lives in Linz in Austria", {"number": 1, "answer": "same"}, again=True)
    assert _held(home) == {"User lives in Linz": ["User lives in Linz in Austria"]}


def test_a_paraphrase_is_no_history(home):
    fact, new = "Der Nutzer mag gern Fleisch vom Grill", "Der Nutzer hat seit Januar kein Fleisch mehr gegessen"
    _add(home, fact)
    _learn(home, "Der Nutzer isst gern Fleisch", {"number": 1, "answer": "same"}, again=True)
    _learn(home, new, {"number": 1, "answer": "changed"}, again=True)
    assert _held(home) == {fact: ["Der Nutzer isst gern Fleisch"], new: []}


def test_read_once_more_the_same_in_other_words_leaves_the_top(home):
    _add(home, "User quit smoking")
    _learn(home, "User does not smoke any more", {"number": 1, "answer": "same"}, again=True)
    assert _held(home) == {"User quit smoking": ["User does not smoke any more"]}


@pytest.mark.parametrize("source", ["synth", "user"])
def test_two_facts_that_are_only_of_one_kind_are_not_the_same(home, source):
    stored, new = "El usuario es un al\u00e9rgico a los cacahuetes", "El usuario es un jugador de ajedrez"
    _add(home, stored, source=source)
    assert _learn(home, new, {"number": 1, "answer": "same"}) == [[stored]]
    assert _held(home) == {stored: [], new: []}


def test_read_once_more_a_change_without_a_history_stands_beside_the_fact(home):
    _add(home, "L'utilisateur a d\u00e9m\u00e9nag\u00e9 \u00e0 Lille")
    _learn(home, "L'utilisateur habite \u00e0 Lyon", {"number": 1, "answer": "changed"}, again=True)
    assert _held(home) == {"L'utilisateur a d\u00e9m\u00e9nag\u00e9 \u00e0 Lille": [], "L'utilisateur habite \u00e0 Lyon": []}


@pytest.mark.parametrize("stored, new", [
    ("User has a cat named Tom", "User has a dog named Bella"), ("User's wife is a nurse", "User is a nurse"),
    ("User has 2 cats at home", "User has 3 dogs at home"), ("User is learning Rust", "User is learning Go"),
    ("Der Nutzer ist allergisch gegen Pollen", "Der Nutzer ist allergisch gegen Penizillin"),
    ("L'utilisateur a un chat nomm\u00e9 Moka", "L'utilisateur a un chien nomm\u00e9 Filou")])
def test_another_name_number_or_person_is_never_the_same(home, stored, new):
    _add(home, stored)
    assert _learn(home, new, {"number": 1, "answer": "same"}) == [[stored]]
    assert _held(home) == {stored: [], new: []}


@pytest.mark.parametrize("stored, new", [
    ("Der Nutzer hat einen Sohn namens Finn, der 4 Jahre alt ist", "Der Nutzer hat einen 4-j\u00e4hrigen Sohn namens Finn"),
    ("El usuario tiene dos hijas", "El usuario tiene 2 hijas"), ("L'utilisateur a arr\u00eat\u00e9 de boire de l'alcool", "L'utilisateur ne boit plus d'alcool"),
    ("Der Nutzer trinkt keinen Kaffee, nur Tee", "Der Nutzer trinkt nur Tee und keinen Kaffee"), ("User climbs with his friend Tarek", "User goes climbing with Tarek")])
def test_the_same_names_and_numbers_in_other_words_are_the_same(home, stored, new):
    _add(home, stored)
    _learn(home, new, {"number": 1, "answer": "same"})
    assert len(_held(home)) == 1


@pytest.mark.parametrize("stored, new", [
    ("User lives in Linz", "User lives in Linz in Austria"), ("User has a dog", "User has a dog named Bella"),
    ("Der Nutzer hat einen Hund", "Der Nutzer hat einen Dackel als Hund"), ("Der Nutzer spielt Cello", "Der Nutzer spielt seit 12 Jahren Cello in Bern")])
def test_a_sentence_that_says_more_of_the_same_thing_is_the_same(home, stored, new):
    _add(home, stored)
    _learn(home, new, {"number": 1, "answer": "same"})
    assert _held(home) == {new: [stored]}


@pytest.mark.parametrize("stored, new", [
    (("User lives in Bern", "User plays chess"), "User plays chess and lives in Bern."),
    (("L'utilisateur travaille dans une librairie", "L'utilisateur d\u00e9teste les champignons."), "L'utilisateur travaille dans une librairie et d\u00e9teste les champignons"),
    (("Der Nutzer wohnt in Kiel", "Der Nutzer trinkt nur Tee"), "Der Nutzer wohnt in Kiel und trinkt nur Tee"),
    (("El usuario vive en Lima", "El usuario juega al ajedrez"), "El usuario vive en Lima y juega al ajedrez")])
def test_a_sentence_that_joins_stored_ones_adds_nothing(home, stored, new):
    _add(home, *stored)
    assert _learn(home, new) == [] and _held(home) == {text: [] for text in stored}


def test_facts_said_again_in_one_sentence_count_as_used(home):
    old = time.time() - 130 * 86_400
    _add(home, "User lives in Bern", "User plays chess", importance=0.7, created=old, last_used=old)
    _learn(home, "User lives in Bern and plays chess")
    assert set(_held(home)) == {"User lives in Bern", "User plays chess"}


@pytest.mark.parametrize("stored, new", [
    ("User has a friend called Martin", "User has a friend called Martha"), ("User has a friend called Maria", "User has a friend called Marianne"),
    ("User was born in 7 minutes", "User was born in September"), ("User once lived in Rome", "User lived 11 years in Rome"),
    ("User uses Python 3.11", "User uses Python 11.3"), ("Martin plays chess with the user", "Martha plays chess with the user")])
def test_names_and_numbers_that_only_begin_alike_are_others(stored, new):
    assert another_thing(stored, new)


@pytest.mark.parametrize("stored, new", [
    ("Der Nutzer hat eine Laktoseintoleranz", "Der Nutzer vertr\u00e4gt keine Laktose"), ("Annas Hund bellt den Nutzer an", "Der Hund von Anna bellt den Nutzer an"),
    ("Der Nutzer raucht nicht mehr", "Der Nutzer hat aufgeh\u00f6rt, Rauch zu konsumieren"), ("User has three cats", "User has 3 cats"),
    ("Der Nutzer hat f\u00fcnf Katzen", "Der Nutzer hat 5 Katzen")])
def test_another_form_of_a_name_or_number_is_the_same(stored, new):
    assert not another_thing(stored, new)


def test_a_sentence_about_the_person_does_not_stand_below_a_typed_one_about_somebody_else(home):
    _add(home, "User's wife is a nurse", source="user")
    _learn(home, "User is a nurse", {"number": 1, "answer": "same"})
    assert _held(home) == {"User's wife is a nurse": [], "User is a nurse": []}


@pytest.mark.parametrize("stored, new", [
    (("User likes tea",), "User likes tea and coffee"), (("User lives in Bern", "User's wife plays chess"), "User lives in Bern and plays chess"),
    (("User eats meat", "User drinks wine"), "User no longer eats meat and drinks wine")])
def test_a_sentence_with_a_part_that_stands_nowhere_is_kept(home, stored, new):
    _add(home, *stored)
    _learn(home, new, {"number": 0, "answer": "new"})
    assert set(_held(home)) == {*stored, new}


@pytest.mark.parametrize("answer", ["same", "changed"])
@pytest.mark.parametrize("typed, new", [
    ("Ich arbeite als Hebamme in Kiel.", "Der Nutzer arbeitet als Hebamme in Kiel und trinkt keinen Kaffee, nur Tee."),
    ("Wir haben einen Hund namens Rex.", "Der Nutzer hat eine Frau namens Anna und einen Hund namens Rex."),
    ("I study Spanish in the evenings.", "User is a nurse who works in Bristol and studies Spanish in the evenings")])
def test_what_a_sentence_says_besides_a_typed_fact_is_known_at_once(home, answer, typed, new):
    _add(home, typed, source="user")
    _learn(home, new, {"number": 1, "answer": answer})
    assert _held(home) == {typed: [], new: []} and _open(home).corrections() == []


def test_said_besides_a_typed_fact_twice_is_one_learned_fact(home):
    typed, learned = "Ich arbeite als Hebamme in Kiel.", "Der Nutzer ist Hebamme in Kiel und trinkt nur Tee"
    _add(home, typed, source="user")
    _add(home, learned)
    new = "Der Nutzer arbeitet als Hebamme in Kiel und trinkt keinen Kaffee, nur Tee."
    _learn(home, new, lambda facts: json.dumps({"number": facts.index(typed if typed in facts else learned) + 1, "answer": "same"}))
    assert _held(home) == {typed: [], new: [learned]}


@pytest.mark.parametrize("typed, new", [("I live in Linz.", "User no longer lives in Linz, since May"), ("I like cats and dogs", "User likes cats, but not dogs"),
                                        ("Mila is 7 and allergic to nuts", "Mila is 8, and she is allergic to nuts")])
def test_a_contradiction_of_a_typed_fact_is_still_a_suggestion(home, typed, new):
    _add(home, typed, source="user")
    _learn(home, new, {"number": 1, "answer": "changed"})
    assert _held(home) == {typed: []} and [c.proposed_text for c in _open(home).corrections()] == [new]


def test_what_is_said_about_somebody_else_changes_nothing_about_the_person(home):
    _add(home, "User works as a teacher in Leeds")
    _learn(home, "User's brother works as a teacher in York", {"number": 1, "answer": "changed"})
    assert set(_held(home)) == {"User works as a teacher in Leeds", "User's brother works as a teacher in York"}


def test_nothing_alike_is_new_without_a_question(home):
    _add(home, "User lives in Berlin", "User likes jazz")
    assert _learn(home, "User likes tea") == [] and "User likes tea" in _held(home)


def test_a_word_many_facts_have_brings_no_question(home):
    _add(home, *(f"User collects {thing}" for thing in ("stamps", "coins", "records", "posters", "shells", "maps", "clocks", "toys", "spoons")))
    assert _learn(home, "User collects bells") == []


def test_the_fact_with_the_rarest_words_comes_first_and_at_most_eight(home):
    _add(home, *(f"User keeps {n} boxes of tea in the {place}" for n, place in enumerate(("hall", "attic", "shed", "car", "loft", "yard", "barn", "tent", "boat"), 2)),
         *(f"User once visited the town of {town}" for town in ("Oslo", "Bergen", "Turku", "Malmo", "Vaasa", "Riga", "Narva", "Pori", "Kemi", "Lahti", "Umea", "Bodo",
                                                                "Skien", "Moss", "Hamar", "Molde", "Alta", "Voss", "Lom", "Rana", "Halden", "Drammen", "Horten")))
    shown = _learn(home, "User moved the tea boxes to the attic", {"number": 1, "answer": "same"})[0]
    assert len(shown) == MOST and shown[0] == "User keeps 3 boxes of tea in the attic"


@pytest.mark.parametrize("reply", ["Hm.", {"answer": "same"}, {"number": 3, "answer": "changed"}, {"number": -1, "answer": "same"}, {"number": "x", "answer": "same"},
                                   {"number": 0, "answer": "changed"}, {"number": [1], "answer": "same"}, '{"number": 1e999, "answer": "same"}', {"number": 1, "answer": None}])
def test_an_answer_that_names_no_fact_makes_a_new_one(home, reply):
    _add(home, "User lives in Berlin", "User lives with a cat")
    _learn(home, "User lives in Munich", reply)
    assert _held(home) == {"User lives in Berlin": [], "User lives with a cat": [], "User lives in Munich": []}


@pytest.mark.parametrize("reply", [{"answer": "same"}, {"number": 0, "answer": "same"}, {"number": None, "answer": "changed"}])
def test_of_one_fact_shown_the_answer_needs_no_number(home, reply):
    _add(home, "User quit smoking")
    _learn(home, "User does not smoke any more", reply)
    assert _held(home) in ({"User does not smoke any more": ["User quit smoking"]}, {"User quit smoking": ["User does not smoke any more"]})


def test_the_nearest_in_meaning_are_shown_too(home):
    def embed(texts):
        return [[1.0, 0.1] if re.search("guitar|Gitarre", t) else [0.1, 1.0] for t in texts]
    for text in ("Der Nutzer spielt Gitarre", "Der Nutzer isst gern Suppe"):
        _open(home).add(MemoryRecord(text=text, source="synth"), embed_fn=embed)
    assert _learn(home, "User plays the guitar", {"number": 1, "answer": "same"}, embed_fn=embed) == [["Der Nutzer spielt Gitarre"]]
    assert _held(home)["Der Nutzer spielt Gitarre"] == ["User plays the guitar"]
