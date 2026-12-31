# SPDX-License-Identifier: AGPL-3.0-or-later
"""Which stored facts a new sentence is compared with: those with the same rare words, and
those that say something of the same kind (home, name, work, partner, age). English, German,
French and Spanish."""

from __future__ import annotations

import re

from localm.textlang import SMALL_WORDS, without_accents

from .clauses import stems
from .relevance import generic_tokens
from .wordings import language

#: Facts one new sentence is compared with at most.
MOST = 8
#: Words that many facts have and that tell nothing about what one is about.
_COMMON = stems(
    "user users nutzer nutzerin benutzer benutzerin utilisateur utilisatrice usuario usuaria "
    "likes loves enjoys prefers wants uses dislikes hates really very often currently now "
    "mag liebt gern gerne bevorzugt nutzt benutzt hasst oft derzeit jetzt "
    "aime adore pr\u00e9f\u00e8re utilise d\u00e9teste souvent actuellement maintenant "
    "gusta encanta prefiere usa odia menudo actualmente ahora "
    "year years old jahr jahre alt ans a\u00f1os")
_KINDS = tuple(re.compile(rf"\b(?:{words})\b") for words in (
    r"liv(?:es?|ed|ing)|mov(?:es?|ed|ing)|resid\w+|home|hometown|flat|apartment|"
    r"wohn\w*|lebt|zieht|zog|umzieh\w*|umgezogen|gezogen|umzug|"
    r"habite\w*|vit|demenag\w*|emmenag\w*|install\w*|vive|muda\w*|mudo",
    r"names?|called|hei(?:\u00df|ss?)t|appelle|nom|prenom|llama|nombre",
    r"works?|worked|working|jobs?|profession|employ\w*|retired|quit|users? is an?|"
    r"arbeite\w*|beruf\w*|nutzer(?:in)? ist|travaille\w*|metier|emploi|utilisat\w+ est|"
    r"trabaj\w*|empleo|oficio|usuari[oa] es",
    r"wife|husband|partner\w*|spouse|girlfriend|boyfriend|fiancee?|married|single|divorced|"
    r"frau|ehe(?:frau|mann)|verheiratet|verlobt|geschieden|ledig|freundin|"
    r"femme|mari|epou\w+|compagn\w+|mariee?|divorcee?|celibataire|"
    r"mujer|marido|espos[oa]|novi[oa]|pareja|casad[oa]|solter[oa]",
    r"\d+[ -]years?[ -]old|turn(?:s|ed) \d+|aged?|birthday|jahre? alt|\d+-jahrig\w*|geburtstag|"
    r"\d+ ans|age|anniversaire|\d+ anos|edad|cumple\w*"))


def _plain(text: str) -> str:
    return " ".join(without_accents(w) for w in text.lower().split())


def telling(text: str) -> set:
    """The first letters of the words of *text* that tell what it is about."""
    return stems(text, SMALL_WORDS.get(language(text), frozenset())) - _COMMON


def by_words(text: str, texts: list[str]) -> list[int]:
    """The places in *texts* of those that share a telling word, by its first letters, with
    *text*: first the one with the rarest."""
    held = [telling(one) for one in texts]
    asked = telling(text) - generic_tokens(held)
    count = {word: sum(word in one for one in held) for word in asked}
    weight = [sum(1 / count[word] for word in asked & one) for one in held]
    return sorted((i for i, w in enumerate(weight) if w), key=lambda i: -weight[i])


def of_a_kind(text: str, texts: list[str]) -> list[int]:
    """The places in *texts* of those that say something of the same kind as *text*."""
    plain = _plain(text)
    kinds = [kind for kind in _KINDS if kind.search(plain)]
    return [i for i, one in enumerate(texts) if any(kind.search(_plain(one)) for kind in kinds)] if kinds else []
