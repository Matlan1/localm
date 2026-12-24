# SPDX-License-Identifier: AGPL-3.0-or-later
"""The language of a text is told by its small words, and only when it is clear."""

from __future__ import annotations

import pytest

from localm.textlang import SMALL_WORDS, guess_language, not_english, one_in_other, own_small_words


@pytest.mark.parametrize("text, lang", [
    ("Did the man in the hat die in the war?", "en"), ("My son drives my car to work", "en"),
    ("Was koche ich heute f\u00fcr meine Tochter?", "de"), ("Die Heizung ist seit gestern kaputt", "de"),
    ("Qu'est-ce que je peux cuisiner pour ma fille ?", "fr"), ("Mon fr\u00e8re a une voiture grise", "fr"),
    ("Where's Anna's car? Don't know", "en"), ("That's Sam\u2019s dog, isn\u2019t it? Don\u2019t pet it.", "en"),
    ("J'habite \u00e0 l'\u00e9tage", "fr"), ("\u00bfQu\u00e9 puedo cocinar para mi hija?", "es"), ("Mi hermano vive en Chile desde 2016", "es"),
])
def test_a_sentence_is_told(text, lang):
    assert guess_language(text) == (lang, True)


@pytest.mark.parametrize("text", [
    "", "PIN", "car insurance", "load_config npm run dev", "Blutgruppe A negativ", "Uses Neovim daily",
    "\u041c\u043e\u044f \u0433\u0440\u0443\u043f\u043f\u0430 \u043a\u0440\u043e\u0432\u0438 \u043f\u0435\u0440\u0432\u0430\u044f",
    "\u7dd1\u8336\u304c\u597d\u304d\u3067\u3059", "Mi piace il t\u00e8 verde"])
def test_a_text_without_a_sign_is_not_told(text):
    assert guess_language(text) == (None, False) and own_small_words(text) == frozenset()


def test_an_english_text_keeps_the_words_that_are_small_elsewhere():
    assert own_small_words("My son drives my car to work") == frozenset()
    assert {"ich", "die", "das"} <= own_small_words("Ich wei\u00df, dass die Heizung kaputt ist")
    assert not {"son", "car"} & own_small_words("Ich wei\u00df, dass die Heizung kaputt ist")


@pytest.mark.parametrize("text, lang", [("Wo wohne ich?", "de"), ("Allergic to penicillin", "en"), ("El Paso hotel", "es")])
def test_a_short_text_is_a_guess(text, lang):
    assert guess_language(text) == (lang, False)


def test_an_unclear_text_counts_as_the_texts_beside_it():
    german = ["Ich wohne in K\u00f6ln", "Meine Tochter ist in der Schule", "Die Heizung ist im Keller"]
    unclear, english = "Uses Neovim daily", "Allergic to penicillin"
    assert not_english([unclear, english], german) == [True, False]
    assert not_english([unclear, "El Paso hotel"], [unclear, english, "My favourite film is Das Leben der Anderen"]) == [False] * 2
    assert not_english(["Was koche ich heute f\u00fcr meine Tochter?"], []) == [True]


def test_the_lists_are_lower_case_words():
    for words in SMALL_WORDS.values():
        assert words and all(w == w.lower() and w.isalpha() for w in words)


@pytest.mark.parametrize("one, other, fits", [
    ("zahnarzt", "zahnarzttermin", True), ("schilddr\u00fcsenunterfunktion", "schilddr\u00fcse", True),
    ("autoversicherung", "versicherung", True), ("haus", "hausarzt", False), ("apfelsorten", "apfelb\u00e4ume", False)])
def test_a_compound_holds_its_word(one, other, fits):
    assert one_in_other(one, other) is one_in_other(other, one) is fits
