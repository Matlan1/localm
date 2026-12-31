# SPDX-License-Identifier: AGPL-3.0-or-later
"""How much of a new sentence a stored text says already. English, German, French and Spanish.

Rules of words, to hold a model's "nothing new" to what stands in the store: a sentence is
only dropped when no word of it would be lost. A word that is missing in one of the lists
below makes a sentence count as different, never as the same."""

from __future__ import annotations

import re
from os.path import commonprefix

from localm.textlang import SMALL_WORDS, without_accents

from .clauses import _PERSONS
from .wordings import language, words_of

#: Words that may be missing or added without a change, by language.
_FILLERS = {"en": frozenset("currently now also".split()), "de": frozenset("derzeit aktuell jetzt auch".split()),
            "fr": frozenset("actuellement maintenant aussi".split()), "es": frozenset("actualmente ahora tambi\u00e9n".split())}
_YEARS_OLD = re.compile(r"(?<=\d) (?:years? old|jahre? alt|ans|a\u00f1os?)\b", re.IGNORECASE)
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
_NEGATED = re.compile(r"n['\u2019]t\b", re.IGNORECASE)
_CAPITAL = re.compile(r"(?<![\w'\u2019-])(?!\w['\u2019])[^\W\d_a-z\u00df-\u00ff][\w-]*")
_SENTENCE_BEGINS = re.compile(r"(?:^|[.!?:]\s)\W*$")
#: The person themselves, in a fact and in their own words.
_THE_USER = frozenset("i user users nutzer nutzers nutzerin benutzer benutzers benutzerin utilisateur utilisatrice usuario usuaria ich je j l yo".split())
_THEIRS = frozenset("my s mein meine meinen meinem meiner mon ma mes mi mis".split())
_AS_THIRD = {"am": "is", "m": "is", "have": "has", "ve": "has", "bin": "ist", "habe": "hat", "suis": "est", "ai": "a",
             "soy": "es", "tengo": "tiene"}
#: What the first and the third person of a verb end with.
_VERB_ENDINGS = frozenset(["", "s", "es", "e", "t", "o", "a"])
_SENTENCE_ENDS = re.compile(r"(?<=[.!?;])\s+|\n")


def _words(text: str) -> list[str]:
    fillers = _FILLERS[language(text)]
    return [w for w in words_of(_YEARS_OLD.sub("", _NEGATED.sub(" not", text))) if w not in fillers]


def _turning(words: list[str]) -> set[str]:
    """Those of *words* that turn what they say, with the persons they are about."""
    return {w for w in words if w in _TURNING or without_accents(w) in _PERSONS}


def _loose_end(stored: str, new: str) -> bool:
    """Whether *stored* ends with the second half of a verb that *new* does not have."""
    end = re.findall(r"\w+", stored.lower())[-1:]
    return bool(_VERB_ENDS.intersection(end)) and end[0] not in re.findall(r"\w+", new.lower())


def says_the_same(stored: str, new: str) -> bool:
    """True when both have the same words in the same order, fillers left out."""
    return _words(stored) == _words(new)


def says_more(stored: str, new: str) -> bool:
    """True when every word of *new* stands in *stored* in the same order, fillers left out, and
    *stored* has no known "not", other person or verb ending that *new* lacks: "Mila is 7" in
    "Mila is 7 and allergic to nuts", but not "User is a nurse" in "User's wife is a nurse"."""
    held, asked = _words(stored), _words(new)
    if _loose_end(stored, new) or not _turning(held) <= set(asked):
        return False
    rest = iter(held)
    return all(word in rest for word in asked)


def _names(text: str) -> set[str]:
    """The names in *text*, in lower case: its words with a capital letter, at the beginning of a
    sentence only one that is no small word, in German not one after an article or a possessive."""
    german = language(text) == "de"
    out: set[str] = set()
    for m in _CAPITAL.finditer(text):
        word, left = m.group().lower(), text[:m.start()]
        before = re.findall(r"\w+", left.lower())[-1:]
        if word in _THE_USER:
            continue
        if _SENTENCE_BEGINS.search(left):
            if any(word in small for small in SMALL_WORDS.values()):
                continue
        elif german and before and before[0] in _BEFORE_A_NOUN:
            continue
        out.add(word)
    return out


def misses_nothing_telling(stored: str, new: str) -> bool:
    """True when every number and name of *new* stands in *stored* in the same order, and both
    have the same known words for "not"."""
    held, asked, names = _words(stored), _words(new), _names(new)
    if {w for w in asked if w in _TURNING} != {w for w in held if w in _TURNING}:
        return False
    rest = iter(held)
    return all(w in rest for w in asked if w in names or not w.isalpha())


def _told(text: str) -> list[str]:
    """The words of *text* without the person it is about, their verbs in the third person."""
    return [_AS_THIRD.get(w, w) for w in _words(text) if w not in _THE_USER and w not in _THEIRS]


def says_it_too(stored: str, new: str) -> bool:
    """True when one sentence of *stored* says *new* in the same words, except for the person and
    the ending of the first word: "I live in Linz." and "User lives in Linz"."""
    asked = _told(new)
    for held in map(_told, _SENTENCE_ENDS.split(stored)):
        if asked and held[1:] == asked[1:] and len(held) == len(asked):
            same = len(commonprefix([held[0], asked[0]]))
            if held[0] == asked[0] or (same >= 3 and {held[0][same:], asked[0][same:]} <= _VERB_ENDINGS):
                return True
    return False
