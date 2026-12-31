# SPDX-License-Identifier: AGPL-3.0-or-later
"""Whether a stored text says all that a new sentence says. English, German, French and Spanish.

Rules of words: they hold a model's "nothing new" to what stands in the store. They never
say that two sentences mean the same, only that no word of the new one would be lost."""

from __future__ import annotations

import re

from localm.textlang import SMALL_WORDS, foreign_language, telling_words, without_accents

from .clauses import _PERSONS
from .wordings import words_of

#: Words that may be missing without a loss.
_FILLERS = frozenset(
    "is are am currently now also really that who which "
    "years year old jahre jahr alt ans an años año "
    "ist sind bin derzeit aktuell jetzt auch "
    "est sont actuellement maintenant aussi qui "
    "es son actualmente ahora también que".split())
#: Words that turn or bound what a sentence says.
_TURNING = frozenset(
    "not no never none nothing nobody without neither nor longer cannot hardly stopped quit former formerly ex used only except unless "
    "nicht kein keine keinen keinem keiner keines nie niemals nichts niemand ohne weder früher ehemals ehemalige ehemaliger nur außer "
    "ne n pas plus jamais rien aucun aucune sans ni ancien ancienne seulement sauf "
    "nunca jamás nada nadie sin tampoco ya antes solo sólo excepto".split())
#: The second half of a German verb, which stands at the end ("hört ... auf").
_VERB_ENDS = frozenset(
    "ab an auf aus bei durch ein fest fort her hin los mit nach nieder um vor weg weiter wieder zu zurück zusammen".split())
#: Before a name in German, where every noun has a capital letter.
_BEFORE_A_NAME = frozenset("in nach aus bei von namens heißt und mit für gegen".split())
_NEGATED = re.compile(r"n['\u2019]t\b", re.IGNORECASE)
_CAPITAL = re.compile(r"(?<![\w'\u2019-])(?!\w['\u2019])[^\W\d_a-z\u00df-\u00ff][\w-]*")
_SENTENCE_BEGINS = re.compile(r"(?:^|[.!?:]\s)\W*$")
#: The person themselves, in a fact, and "I".
_THE_USER = frozenset("i user users nutzer nutzers nutzerin benutzer benutzers benutzerin utilisateur utilisatrice usuario usuaria".split())


def _words(text: str) -> list[str]:
    return [w for w in words_of(_NEGATED.sub(" not", text)) if w not in _FILLERS]


def _turning(words: list[str]) -> set[str]:
    """Those of *words* that turn what they say, with the persons they are about."""
    return {w for w in words if w in _TURNING or without_accents(w) in _PERSONS}


def _loose_end(stored: str, new: str) -> bool:
    """Whether *stored* ends with the second half of a verb that *new* does not have."""
    end = re.findall(r"\w+", stored.lower())[-1:]
    return bool(_VERB_ENDS.intersection(end)) and end[0] not in re.findall(r"\w+", new.lower())


def says_all(stored: str, new: str) -> bool:
    """True when every word of *new* stands in *stored* in the same order, fillers left out, and
    *stored* has no "not", no other person and no verb ending that *new* lacks: "Mila is 7" in
    "Mila is 7 and allergic to nuts", but not "User is a nurse" in "User's wife is a nurse"."""
    held, asked = _words(stored), _words(new)
    if _loose_end(stored, new) or not _turning(held) <= set(asked):
        return False
    rest = iter(held)
    return all(word in rest for word in asked)


def _names(text: str) -> set[str]:
    """The names in *text*, in lower case: its words with a capital letter, at the beginning of a
    sentence only one that is no small word, and in German only one at the beginning or after a
    word that goes before a name."""
    german = foreign_language(telling_words(text)) == "de" or "nutzer" in text.lower()
    out: set[str] = set()
    for m in _CAPITAL.finditer(text):
        word, left = m.group().lower(), text[:m.start()]
        before = re.findall(r"\w+", left.lower())[-1:]
        if word in _THE_USER:
            continue
        if _SENTENCE_BEGINS.search(left):
            if any(word in small for small in SMALL_WORDS.values()):
                continue
        elif german and not (before and (before[0] in _BEFORE_A_NAME or before[0] in out)):
            continue
        out.add(word)
    return out


def misses_nothing_telling(stored: str, new: str, *, turned: bool = True) -> bool:
    """True when every number, name and "not" of *new* stands in *stored*, and, with *turned*,
    the numbers and names in the same order and no "not" in *stored* that *new* lacks."""
    held, asked, names = _words(stored), _words(new), _names(new)
    nots, own = {w for w in asked if w in _TURNING}, {w for w in held if w in _TURNING}
    if not nots <= own or (turned and nots != own):
        return False
    telling = [w for w in asked if w in names or not w.isalpha()]
    rest = iter(held)
    return all(w in rest for w in telling) if turned else set(telling) <= set(held)
