# SPDX-License-Identifier: AGPL-3.0-or-later
"""How much of a new sentence a stored text says already. English, German, French and Spanish.

Rules of words, to hold a model's "nothing new" to what stands in the store: a sentence is
only dropped when no word of it would be lost. A word that is missing in one of the lists
below makes a sentence count as different, never as the same."""

from __future__ import annotations

import re
from os.path import commonprefix
from typing import Optional

from localm.textlang import SMALL_WORDS, one_in_other, without_accents

from .alike import telling
from .clauses import _PERSONS, STEM_CHARS, names_a_person
from .wordings import language, words_of

#: Words that may be missing or added without a change, by language.
_FILLERS = {"en": frozenset("currently now also".split()), "de": frozenset("derzeit aktuell jetzt auch".split()),
            "fr": frozenset("actuellement maintenant aussi".split()), "es": frozenset("actualmente ahora tambi\u00e9n".split())}
#: "7 years old" at the end of a clause says no more than "7".
_YEARS_OLD = re.compile(r"(?<=\d) (?:years? old|jahre? alt|ans|a\u00f1os?)(?=\s*(?:[.,;]|$))", re.IGNORECASE)
#: Words that turn or bound what a sentence says.
_TURNING = frozenset(
    "not no never none nothing nobody without neither nor longer cannot hardly barely rarely seldom stopped quit former "
    "formerly ex used only except unless "
    "nicht kein keine keinen keinem keiner keines nie niemals nichts niemand ohne weder kaum selten fr\u00fcher ehemals "
    "ehemalige ehemaliger nur au\u00dfer "
    "ne n pas plus jamais rien aucun aucune sans ni ancien ancienne rarement seulement sauf "
    "nunca jam\u00e1s nada nadie sin tampoco ya antes solo s\u00f3lo excepto apenas "
    "non n\u00e3o nem niet geen nooit".split())
#: The second half of a German verb, which stands at the end ("h\u00f6rt ... auf").
_VERB_ENDS = frozenset(
    "ab an auf aus bei durch ein fest fort her hin los mit nach nieder um vor weg weiter wieder zu zur\u00fcck zusammen".split())
#: Before a German noun with a capital letter that is no name.
_BEFORE_A_NOUN = frozenset(
    "der die das den dem des ein eine einen einem einer eines kein keine keinen keinem keiner "
    "mein meine meinen meinem meiner sein seine seinen seinem seiner ihr ihre ihren ihrem ihrer zum zur im am beim vom".split())
#: Numbers as words. Spanish "once" is left out: it is an English word, too.
_COUNTED = {word: str(n) for n, words in enumerate(
    ("two zwei deux dos", "three drei trois tres", "four vier quatre cuatro", "five f\u00fcnf cinq cinco", "six sechs seis",
     "seven sieben sept siete", "eight acht huit ocho", "nine neun neuf nueve", "ten zehn dix diez",
     "eleven elf onze", "twelve zw\u00f6lf douze doce"), 2) for word in without_accents(words).split()}
#: What a name can end with beside its own form.
_NAME_ENDINGS = frozenset(["", "s", "n", "e", "en", "es"])
_NEGATED = re.compile(r"n['\u2019]t\b", re.IGNORECASE)
_SENTENCE_ENDS = re.compile(r"(?<=[.!?;])\s+|\n")
#: The person at the beginning of a fact ("The user", "User's") and of their own words ("I'm", "my").
_THIRD = re.compile(r"(?:the |der |die |l['\u2019]|el |la )?(?:user|(?:be)?nutzer(?:in)?|utilisat(?:eur|rice)|usuari[oa])"
                    r"(?P<s>['\u2019]s)? ", re.IGNORECASE)
_FIRST = re.compile(r"(?:(?P<s>my)|i|ich|je|yo)(?: |(?=['\u2019](?:m|ve) ))|j['\u2019]", re.IGNORECASE)
_AS_THIRD = {"am": "is", "'m": "is", "\u2019m": "is", "have": "has", "'ve": "has", "\u2019ve": "has", "bin": "ist",
             "habe": "hat", "suis": "est", "ai": "a", "soy": "es", "tengo": "tiene"}
#: What joins two sentences about one person.
_AND = frozenset("and und et y e".split())
_JOINED = re.compile(r",|\s(?:and|und|et|y|e)\s", re.IGNORECASE)
#: What the first and the third person of a verb end with.
_VERB_ENDINGS = frozenset(["", "s", "es", "e", "t", "o", "a"])


def _words(text: str, lang: str = "") -> list[str]:
    lang = lang or language(text)
    return [w for w in words_of(_YEARS_OLD.sub("", _NEGATED.sub(" not", text)), lang) if w not in _FILLERS[lang]]


def _told(text: str) -> tuple[Optional[str], list[str]]:
    """``(whose, words)``: "self" or "their" when *text* begins with the person or with something
    of theirs, the words then without that, else None."""
    text = text.strip()
    third = _THIRD.match(text)
    if not (m := third or _FIRST.match(text)):
        return None, _words(text)
    words = _words(text[m.end():], language(text))
    if not third:
        words = [_AS_THIRD.get(w, w) for w in words[:1]] + words[1:]
    return "their" if m["s"] else "self", words


def _side_by_side(stored: str, new: str) -> tuple[list[str], list[str]]:
    """The words of both, without the person when both begin with them, and then with the same
    first word when it is one verb ("live", "lives")."""
    (whose, held), (of, asked) = _told(stored), _told(new)
    if whose is None or whose != of:
        return _words(stored), _words(new)
    if whose == "self" and held and asked:
        same = len(commonprefix([held[0], asked[0]]))
        if same >= 3 and {held[0][same:], asked[0][same:]} <= _VERB_ENDINGS:
            held = [asked[0], *held[1:]]
    return held, asked


def says_the_same(stored: str, new: str) -> bool:
    """True when both have the same words in the same order, fillers left out."""
    return _words(stored) == _words(new)


def stands_in(text: str, new: str) -> bool:
    """True when *new* is one of the sentences of *text*."""
    return any(says_the_same(sentence, new) for sentence in _SENTENCE_ENDS.split(text))


def joined_of(stored: list[str], new: str) -> list[int]:
    """The places of the sentences of *stored* that *new* joins with "and", each about the person
    and in the same words: "User lives in Bern and plays chess" beside "User lives in Bern" and
    "User plays chess". [] when a part of it stands nowhere."""
    whose, words = _told(new)
    parts: list[list[str]] = [[]]
    for word in words:
        if word in _AND:
            parts.append([])
        else:
            parts[-1].append(word)
    if whose != "self" or len(parts) < 2:
        return []
    held = [said if who == "self" else None for who, said in map(_told, stored)]
    return [held.index(part) for part in parts] if all(part in held for part in parts) else []


def says_it_too(stored: str, new: str) -> bool:
    """True when a sentence of *stored*, the person's own words, says *new* in the same words except
    for the person: "I live in Linz." and "User lives in Linz"."""
    return any(held == asked for held, asked in (_side_by_side(s, new) for s in _SENTENCE_ENDS.split(stored)))


def says_more(stored: str, new: str) -> bool:
    """True when every word of *new* stands in *stored* in the same order, fillers left out, and
    *stored* has no known "not", other person or verb ending that *new* lacks: "Mila is 7" in
    "Mila is 7 and allergic to nuts", but not "User is a nurse" in "User's wife is a nurse"."""
    held, asked = _side_by_side(stored, new)
    end = re.findall(r"\w+", stored.lower())[-1:]
    if _VERB_ENDS.intersection(end) and end[0] not in new.lower().split():
        return False
    if not {w for w in held if w in _TURNING or without_accents(w.lower()) in _PERSONS} <= set(asked):
        return False
    rest = iter(held)
    return all(word in rest for word in asked)


def misses_nothing_telling(stored: str, new: str) -> bool:
    """True when every number and name of *new* stands in *stored* in the same order, and both
    have the same known words for "not". A name is a word with a capital letter, in German not
    after an article or a possessive, and at the beginning one that is no small word."""
    held, asked = _side_by_side(stored, new)
    if {w for w in asked if w in _TURNING} != {w for w in held if w in _TURNING}:
        return False
    rest = iter(held)
    return all(word in rest for word in _names(new, asked))


def _names(text: str, words: list[str]) -> list[str]:
    """The numbers and names among *words*, those of *text*."""
    person, spelled = _told(text)[0], [w.strip(".,;:!?()\"") for w in text.split()]
    nouns = {noun for before, noun in zip(spelled, spelled[1:], strict=False)
             if before.lower() in _BEFORE_A_NOUN} if language(text) == "de" else set()
    return [word for n, word in enumerate(words) if not word.isalpha() or (
        word[0].isupper() and word not in nouns if n
        else person is None and not any(word in small for small in SMALL_WORDS.values()))]


def _pieces(words: list[str]) -> list[str]:
    """The numbers in *words*, those written out as digits, and the words, cut at other signs."""
    return [_COUNTED.get(without_accents(m.group().lower())) or m.group() for word in words
            for m in re.finditer(r"\d+(?:[.,]\d+)*|[^\W\d_]+", word)]


def _begins(words: list[str]) -> set:
    return {piece if piece[0].isdigit() else without_accents(piece.lower())[:STEM_CHARS] for piece in _pieces(words)}


def _has_names(text: str, other: str) -> bool:
    """Whether every number and name of *other* is in *text*, too: a name as it is, with an ending
    or as a part of a longer one, or as a common word that begins with the same letters."""
    held, asked = _told(text)[1], _told(other)[1]
    known = [(without_accents(w.lower()), w in _names(text, held)) for w in held]
    known = [(piece, name) for w, name in known for piece in _pieces([w])]
    for name in _pieces(_names(other, asked)):
        plain = without_accents(name.lower())
        if name.islower() and name not in asked or any(
                plain == word or not name[0].isdigit() and (
                    one_in_other(plain, word) or plain[:STEM_CHARS] == word[:STEM_CHARS] and (
                        not named or word.removeprefix(plain) in _NAME_ENDINGS or plain.removeprefix(word) in _NAME_ENDINGS))
                for word, named in known):
            continue
        return False
    return True


def adds_to(stored: str, new: str) -> bool:
    """True when *new* has all the telling words of *stored*, by their first letters, and more."""
    return telling(stored) < telling(new)


def another_thing(stored: str, new: str) -> bool:
    """True when *new* has a number or a name that *stored* has nowhere and does not say all that
    *stored* says, or when only one of them is about a person of the user's (``another_person``)."""
    if _has_names(stored, new):
        return another_person(stored, new)
    return not (_begins(_told(stored)[1]) <= _begins(_told(new)[1]) and _has_names(new, stored))


def _somebody(text: str) -> bool:
    """Whether *text* names a person of the user's; "son" is one in English only."""
    return names_a_person(text if language(text) == "en" else re.sub(r"\bson\b", "", text))


def another_person(stored: str, new: str) -> bool:
    """True when only one of *stored* and *new* names a person of the user's ("wife"), and *new*
    no name or number."""
    return _somebody(new) != _somebody(stored) and not _names(new, _told(new)[1])


def about_somebody_else(stored: str, new: str) -> bool:
    """True when *new* names a person of the user's and *stored* does not."""
    return _somebody(new) and not _somebody(stored)


def says_something_else_too(stored: str, new: str) -> bool:
    """True when *new* joins several sentences with "and" or a comma and one of them says all
    the telling words of *stored*, with the same known words for "not"."""
    whole, held = telling(stored), {w for w in _told(stored)[1] if w in _TURNING}
    parts = [_words(part, language(new)) for part in _JOINED.split(new)]
    return len(parts) > 1 and bool(whole) and any(
        whole <= _begins(part) and held == {w for w in part if w in _TURNING} for part in parts)
