# SPDX-License-Identifier: AGPL-3.0-or-later
"""The language of a text is told by its small words, and only when it is clear."""

from __future__ import annotations

import pytest

from localm.textlang import (SMALL_WORDS, foreign_language, has_foreign_word, one_in_other, small_words, telling_words,
                             without_accents)


def _language(*texts):
    return foreign_language(frozenset().union(*map(telling_words, texts)))


@pytest.mark.parametrize("text, lang", [
    ("Did the man in the hat die in the war?", None), ("My son drives my car to work", None),
    ("Where's Anna's car? Don't know", None), ("That's Sam\u2019s dog, isn\u2019t it? Don\u2019t pet it.", None),
    ("My favourite film is Das Boot", None), ("Juan de la Torre y del Valle", None), ("Lives in Las Vegas", None),
    ("Is vitamin C or D a medicine risk?", None), ("sea temperature?", None), ("Uses Neovim daily", None), ("", None),
    ("\u7dd1\u8336\u304c\u597d\u304d\u3067\u3059", None),
    ("Was koche ich heute f\u00fcr meine Tochter?", "de"), ("Wo wohne ich?", "de"),
    ("Qu'est-ce que je peux cuisiner pour ma fille ?", "fr"), ("J'habite \u00e0 l'\u00e9tage", "fr"),
    ("\u00bfQu\u00e9 puedo cocinar para mi hija?", "es"),
])
def test_two_different_words_tell_a_language(text, lang):
    assert _language(text) == lang


@pytest.mark.parametrize("word, texts, small", [
    ("ich", ("Wo wohne ich?", "Ich arbeite als Lehrerin"), True), ("sea", ("sea temperature?", "Sea swimming Mondays"), False),
    ("die", ("die AI?", "Die AI Konferenz ist im Mai"), True), ("ai", ("die AI?", "Die AI Konferenz ist im Mai"), False),
    ("la", ("la impresora no imprime", "Mi hija juega en la calle"), True), ("son", ("son birthday o'clock", "Son born 2019"), False),
    ("son", ("What can I cook for my son?", "My son is allergic to nuts"), False),
    ("un", ("Je voudrais un po\u00e8me", "J'ai un chien"), True)])
def test_a_word_is_small_when_the_other_words_tell_its_language(word, texts, small):
    assert (word in small_words(frozenset().union(*map(telling_words, texts)))) is small


def test_accents_go_and_the_marks_of_other_scripts_stay():
    assert [without_accents(w) for w in ("m\u00e9decin", "f\u00fcr", "chlo\u00e9", "tea")] == ["medecin", "fur", "chloe", "tea"]
    assert without_accents("\u304c") != without_accents("\u304b")


def test_an_english_text_shows_no_foreign_word():
    assert not any(map(has_foreign_word, ("User's birthday is March 14", "I am a nurse", "My son drives my car")))
    assert all(map(has_foreign_word, ("Meine Tochter ist acht", "Le code du portail est derri\u00e8re la photo")))


def test_the_lists_are_lower_case_words():
    for words in SMALL_WORDS.values():
        assert words and all(w == w.lower() and w.isalpha() for w in words)


@pytest.mark.parametrize("one, other, fits", [
    ("zahnarzt", "zahnarzttermin", True), ("schilddr\u00fcsenunterfunktion", "schilddr\u00fcse", True),
    ("autoversicherung", "versicherung", True), ("haus", "hausarzt", False), ("kaufen", "verkaufen", False),
    ("kinder", "kinderlos", False), ("arbeit", "arbeitslosenquote", False), ("arbeitslos", "arbeitslosengeld", True), ("apfelsorten", "apfelb\u00e4ume", False)])
def test_a_compound_holds_its_word(one, other, fits):
    assert one_in_other(one, other) is one_in_other(other, one) is fits
