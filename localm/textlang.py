# SPDX-License-Identifier: AGPL-3.0-or-later
"""The small words of the languages LocaLM's pages come in, and which of these languages
a text is in. A search leaves out the small words of a text ("the", "ich", "que"), so two
texts do not fit only because both hold one. Every other language is told as None and
keeps all its words."""

from __future__ import annotations

import re
from typing import Optional

SMALL_WORDS: dict[str, frozenset[str]] = {
    "en": frozenset("""
        a all an and any are as at be been but by can could did do does done down for from had has
        have he her him his how i if in into is it its me my no not of on only or our out over own
        same she should so some such than that the their them then there these they this to too
        under up us very was we were what when where which who why will with would you your""".split()),
    "de": frozenset("""
        aber alle allem allen aller alles als also am an ander andere anderen anderer anderes auch
        auf aus bei beim bin bis bist bitte da dabei dafür damit danach dann daran darauf daraus
        darf darfst darin darüber das dass davon dazu dein deine deinem deinen deiner deines dem den
        denen denn der deren des dessen dich die dies diese diesem diesen dieser dieses dir doch
        dort du durch ein eine einem einen einer eines einfach einige einmal er es etwa etwas euch
        euer eure für gar gegen gerade gern gerne hab habe haben hast hat hatte hatten hier hin
        hätte ich ihm ihn ihnen ihr ihre ihrem ihren ihrer ihres im immer in ins ist ja jede jedem
        jeden jeder jedes jemand jetzt kann kannst kein keine keinem keinen keiner können könnte
        könnten könntest lass mach machen mal man mehr mein meine meinem meinen meiner meines mich
        mir mit muss musst möchte müssen nach nicht nichts nie noch nun nur ob oder ohne schon sehr
        sein seine seinem seinen seiner seines seit selbst sich sie sind so soll sollen sollte
        sollten sondern sonst um und uns unser unsere unserem unseren unserer unter viel viele vom
        von vor wann war waren warst warum was weil welche welchem welchen welcher welches wem wen
        wenn wer werde werden wie wieder will wir wird wirst wo wollen womit wurde wurden würde
        würden zu zum zur zwar zwischen über""".split()),
    "fr": frozenset("""
        a ai aie as au aucun aucune aussi autre autres aux avais avait avant avec avez avoir avons
        beaucoup bien c car ce ceci cela celle celles celui ces cet cette ceux chaque chez comme
        comment d dans de depuis des dois doit donc dont du elle elles en encore entre es est et eu
        eux faire fais fait faut font ici il ils j jamais je juste l la le les leur leurs lui là m
        ma mais me mes mieux moi moins mon même n ne ni non nos notre nous on ont ou où par parce
        pas pendant peu peut peux plus pour pourquoi pourrais pourrait pouvez près puis qu quand que
        quel quelle quelles quelque quelques quels qui quoi s sa sans se sera serait ses si sinon
        son sont sous suis sur t ta te tes toi ton toujours tous tout toute toutes trop très tu un
        une va vais vas vers veux voici voilà vont vos votre vous vu y à ça étais était été être""".split()),
    "es": frozenset("""
        a al algo alguien alguna algunas alguno algunos algún allí ante antes aquel aquella aquí así
        aunque aún bien cada casi como con cual cuales cuando cuanto cuál cuáles cuándo cuánto cómo
        de debe debo del desde donde dos dónde e el ella ellas ellos en entonces entre era eran eres
        es esa esas ese eso esos esta estar estas este esto estos estoy está están fue fueron ha
        había hace hacer hago han has hasta hay he hemos hoy la las le les lo los me mi mis mucha
        mucho muy más mí nada ni no nos nosotros nuestra nuestro nunca o os otra otras otro otros
        para pero poco por porque puede puedes puedo pues que quien quiero quién qué se sea ser si
        siempre sin sino sobre sois solo somos son soy su sus sí sólo también tampoco tan tanto te
        tenemos tener tengo ti tiene tienen tienes toda todas todavía todo todos tras tu tus tú un
        una uno unos va vamos voy y ya yo él""".split()),
}

#: Words of one list that are an ordinary word in another of the languages ("die", "car").
_ELSEWHERE_A_WORD = frozenset("also am bin car den die est fort hat man or pain plus pour sale war".split())
#: Words that only one of the languages has as a small word.
_TELLING = {
    lang: frozenset(w for w in words if w not in _ELSEWHERE_A_WORD
                    and not any(w in other for name, other in SMALL_WORDS.items() if name != lang))
    for lang, words in SMALL_WORDS.items()}
_WORD_RE = re.compile(r"[^\W\d_]+")
#: Small words a text needs before its language is told.
_MIN_SMALL_WORDS = 3
#: Letters both words need for ``begins_alike``.
MIN_COMPOUND_CHARS = 6


def language_of(text: str) -> Optional[str]:
    """"en", "de", "fr" or "es" for a *text* with at least _MIN_SMALL_WORDS small words of
    that language, one of which none of the others has and more of these than any other
    language, else None."""
    words = _WORD_RE.findall((text or "").lower())
    counts = {lang: (sum(w in _TELLING[lang] for w in words), sum(w in small for w in words))
              for lang, small in SMALL_WORDS.items()}
    first, second = sorted(counts, key=lambda lang: counts[lang], reverse=True)[:2]
    telling, small = counts[first]
    return first if telling > counts[second][0] and small >= _MIN_SMALL_WORDS else None


def own_small_words(text: str) -> frozenset[str]:
    """The small words of the language *text* is in; none for English, which the callers
    leave out in every text, and for a language that is not told."""
    lang = language_of(text)
    return SMALL_WORDS[lang] if lang not in (None, "en") else frozenset()


def begins_alike(one: str, other: str) -> bool:
    """Whether one of two words begins with the other ("Zahnarzt", "Zahnarzttermin"),
    both with at least MIN_COMPOUND_CHARS letters."""
    return (min(len(one), len(other)) >= MIN_COMPOUND_CHARS
            and (one.startswith(other) or other.startswith(one)))
