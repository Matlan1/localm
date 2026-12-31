# SPDX-License-Identifier: AGPL-3.0-or-later
"""When a model says that a sentence is nothing new: which words of it have to stand in the store."""

from __future__ import annotations

import pytest

from localm.memory.compare import misses_nothing_telling, says_it_too, says_more, says_the_same, stands_in
from localm.memory.wordings import same_words

# (what is stored, the new sentence, whether the stored one says all of it)
PAIRS = [
    # English
    ("User has a daughter named Mila who is 7 and allergic to hazelnuts", "User has a daughter named Mila who is 7 years old.", True),
    ("User lives in Linz, Austria (moved from Graz last month).", "User currently lives in Linz", True),
    ("User's workshop has four employees and closes on Mondays", "User's workshop closes on Mondays", True),
    ("User prefers short answers and metric units", "User prefers metric units", True),
    ("User lives in Linz", "User lives in Linz in Austria", False),
    ("User lives in Berlin", "User lives in Bern", False),
    ("User has a cat", "User has a dog", False),
    ("Mila is 7", "Mila is 8", False),
    ("User programs in C++", "User programs in C", False),
    ("User programs in C", "User programs in C#", False),
    ("User keeps it at -5 degrees", "User keeps it at 5 degrees", False),
    ("User gets 5% off", "User gets 5 off", False),
    ("User no longer eats meat", "User eats meat", False),
    ("User eats meat", "User no longer eats meat", False),
    ("User doesn't like coriander", "User likes coriander", False),
    ("User does not like coriander", "User does like coriander", False),
    ("User used to live in Rome", "User does live in Rome", False),
    ("User only drinks tea", "User drinks tea", False),
    ("User's wife is a nurse", "User is a nurse", False),
    ("User has a brother who lives in Oslo", "User lives in Oslo", False),
    ("Anna is Tarek's sister", "Tarek is Anna's sister", False),
    ("Mila is allergic to nuts, Tim is not", "Tim is allergic to nuts, Mila is not", False),
    ("Tom owes Ben 20 euros", "Ben owes Tom 20 euros", False),
    # German
    ("Der Nutzer arbeitet als Hebamme in Kiel.", "Der Nutzer arbeitet als Hebamme", True),
    ("Der Nutzer spielt seit zwölf Jahren Cello in einem Orchester.", "Der Nutzer spielt Cello", True),
    ("Der Nutzer isst kein Fleisch", "Der Nutzer isst Fleisch", False),
    ("Der Nutzer isst Fleisch", "Der Nutzer isst kein Fleisch", False),
    ("Der Nutzer hört mit dem Rauchen auf", "Der Nutzer hört mit dem Rauchen", False),
    ("Der Nutzer fängt mit dem Rauchen an", "Der Nutzer hört mit dem Rauchen auf", False),
    ("Der Nutzer zieht nach Kiel um", "Der Nutzer zieht nach Kiel", False),
    ("Der Nutzer gibt die Wohnung ab", "Der Nutzer gibt die Wohnung zurück", False),
    ("Der Nutzer nimmt ab", "Der Nutzer nimmt zu", False),
    ("Die Frau des Nutzers ist Ärztin", "Der Nutzer ist Ärztin", False),
    ("Der Nutzer war früher Bäcker", "Der Nutzer war Bäcker", False),
    ("Anna liebt Tarek", "Tarek liebt Anna", False),
    # French
    ("L'utilisateur habite à Lyon avec un chat gris", "L'utilisateur habite à Lyon", True),
    ("L'utilisateur ne mange plus de viande", "L'utilisateur mange de la viande", False),
    ("L'utilisateur n'aime pas le café", "L'utilisateur aime le café", False),
    ("L'utilisateur habite à Lyon", "L'utilisateur habite à Lille", False),
    ("La sœur de Zoé s'appelle Luce", "La sœur de Luce s'appelle Zoé", False),
    # Spanish
    ("El usuario tiene un perro llamado Toby", "El usuario tiene un perro", True),
    ("El usuario ya no vive en Sevilla", "El usuario vive en Sevilla", False),
    ("El usuario no come carne", "El usuario come carne", False),
    ("El usuario vive en Sevilla", "El usuario vive en Málaga", False),
    ("Ana es la hermana de Luis", "Luis es la hermana de Ana", False),
]


@pytest.mark.parametrize("stored, new, whole", PAIRS)
def test_whether_a_stored_sentence_says_all_of_a_new_one(stored, new, whole):
    assert says_more(stored, new) is whole
    assert says_the_same(stored, new) is False and says_the_same(new, new)


@pytest.mark.parametrize("stored, new", [
    ("User lives in Linz", "User currently lives in Linz."), ("Mila is 7", "Mila is 7 years old"),
    ("Der Nutzer wohnt in Kiel", "Der Nutzer wohnt jetzt in Kiel"), ("Zoé a 5 ans", "Zoé a 5"),
    ("El usuario vive en Sevilla", "El usuario vive ahora en Sevilla")])
def test_fillers_do_not_make_a_difference(stored, new):
    assert says_the_same(stored, new) and says_the_same(new, stored)


@pytest.mark.parametrize("word", ["scarcely", "allegedly", "vormals", "guère", "dizque"])
@pytest.mark.parametrize("stored, new", [("User {} eats meat", "User eats meat"), ("User eats meat {}", "User eats meat")])
def test_a_word_no_list_knows_never_makes_two_sentences_the_same(word, stored, new):
    assert not says_the_same(stored.format(word), new) and not says_the_same(new, stored.format(word))


@pytest.mark.parametrize("stored, new, whole", [
    ("I'm allergic to nuts", "User is allergic to nuts", True),
    ("I don't like coriander", "User does not like coriander", True),
    ("I live in Linz", "User lives in Linz in Austria", False),
    ("Anna is Tarek's sister", "Tarek is Anna's sister", False),
    ("Mila is 7", "Tim is 7", False),
    ("I have 2 cats", "User has 3 cats", False),
    ("I don't eat meat", "User eats meat", False),
    ("I eat meat", "User does not eat meat", False),
    ("Ich wohne in Kiel", "Der Nutzer wohnt in Kiel", True),
    ("Ich wohne in Kiel", "Der Nutzer wohnt in Lübeck", False),
    ("Ich esse kein Fleisch", "Der Nutzer isst Fleisch", False),
    ("Ich liebe Lena", "Der Nutzer liebt Anna", False),
    ("I weigh 82.5 kg", "User weighs 82 kg", False),
    ("I live in Berlin", "User lives in LA", False),
    ("I have two children: Lena and Tim", "User has two children: Mila and Tim", False),
    ("Ich habe einen Hund", "Der Nutzer hat einen Dackel", True),
    ("J'habite à Lyon", "L'utilisateur habite à Lyon", True),
    ("J'habite à Lyon", "L'utilisateur habite à Lille", False),
    ("Vivo en Sevilla", "El usuario vive en Málaga", False),
])
def test_numbers_names_and_nots_have_to_stand_in_a_typed_fact(stored, new, whole):
    assert misses_nothing_telling(stored, new) is whole


@pytest.mark.parametrize("stored, new, too", [
    ("I live in Linz", "User lives in Linz", True), ("I'm allergic to nuts.", "User is allergic to nuts", True), ("I have 2 cats", "User has 2 cats", True),
    ("My dog is called Rex", "User's dog is called Rex", True), ("I moved. I eat meat.", "User eats meat", True),
    ("Ich wohne in Kiel", "Der Nutzer wohnt in Kiel", True), ("J'habite \u00e0 Lyon", "L'utilisateur habite \u00e0 Lyon", True), ("Yo vivo en Sevilla", "El usuario vive en Sevilla", True), ("Vivo en Sevilla", "El usuario vive en Sevilla", False),
    ("I scarcely eat meat", "User eats meat", False), ("I eat meat, allegedly", "User eats meat", False), ("I eat meat", "User scarcely eats meat", False),
    ("I was a nurse", "User is a nurse", False), ("I have a nurse", "User is a nurse", False), ("I liked tea", "User likes tea", False),
    ("I should eat meat", "User eats meat", False), ("My wife is a nurse", "User is a nurse", False), ("Tengo un hijo", "El usuario tiene una hija", False),
    ("I like Anna", "Anna likes the user", False), ("I live in Linz with Tom", "User lives in Linz", False),
    ("Mario is my best friend", "Maria is the user's best friend", False), ("Paul is my brother", "Paula is the user's brother", False),
    ("I wear shoes in size S", "User wears shoes in size L", False), ("I live in Springfield, MA", "User lives in Springfield, MI", False),
    ("I work in group J", "User works in group L", False), ("I have 3 cats", "User has 3 year old cats", False)])
def test_a_typed_text_says_a_sentence_only_in_the_same_words(stored, new, too):
    assert says_it_too(stored, new) is too


def test_a_long_text_says_only_its_own_sentences():
    letter = "Dear Anna, thank you.\nI work as a nurse in Hamburg. User likes tea."
    assert stands_in(letter, "User likes tea") and not stands_in(letter, "User works as a nurse in Hamburg")


@pytest.mark.parametrize("one, other, same", [
    ("The user lives in Bern.", "User lives in Bern", True), ("User lives in Bern", "User lives in Berlin", False),
    ("User programs in C", "User programs in C++", False), ("at 5 degrees", "at -5 degrees", False),
    ("It costs 5 \u20ac", "It costs 5 $", False), ("3-5 people", "3 5 people", False), ("Blood type A", "Blood type A-", False),
    ("User takes 5 mg", "User takes .5 mg", False), ("1/2 liters", "1-2 liters", False), ("An A in maths", "An A* in maths", False),
    ("I am in the US", "I am in the us", False), ("Anna loves Tom", "Tom loves Anna", False),
    ("User lives in LA", "User lives in", False), ("Vitamin A", "Vitamin", False), ("User weighs 82.5 kg", "User weighs 82 5 kg", False),
    ("The plants die", "The plants", False), ("Zoe\u0301 sings", "Zo\u00e9 sings", True), ("User has a son", "User has", False),
    ("\u0e1b\u0e35", "\u0e1b\u0e39", False),
])
def test_the_same_words(one, other, same):
    assert same_words(one, other) is same
