# SPDX-License-Identifier: AGPL-3.0-or-later
"""The small words of the languages LocaLM's pages come in, and which of these languages
a text is in. A search leaves out the small words of a text ("the", "ich", "que"), so two
texts do not fit only because both hold one."""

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
        euer eure für gar gegen gerade gern gerne gibt hab habe haben hast hat hatte hatten heute
        hier hin hätte ich ihm ihn ihnen ihr ihre ihrem ihren ihrer ihres im immer in ins ist ja
        jede jedem jeden jeder jedes jemand jetzt kann kannst kein keine keinem keinen keiner können
        könnte könnten könntest lass mach machen mal man mehr mein meine meinem meinen meiner meines
        mich mir mit muss musst möchte müssen nach nicht nichts nie noch nun nur ob oder ohne schon
        sehr sei sein seine seinem seinen seiner seines seit selbst sich sie sind so soll sollen
        sollte sollten sondern sonst um und uns unser unsere unserem unseren unserer unter viel
        viele vom von vor wann war waren warst warum was weil welche welchem welchen welcher welches
        wem wen wenn wer werde werden wie wieder wieviel will wir wird wirst wo woher wohin wollen
        womit wurde wurden wäre wären würde würden zu zum zur zwar zwischen über""".split()),
    "fr": frozenset("""
        a ai aie as au aucun aucune aussi autre autres aux avais avait avant avec avez avoir avons
        beaucoup bien c car ce ceci cela celle celles celui ces cet cette ceux chaque chez comme
        comment d dans de depuis des dois doit donc dont du elle elles en encore entre es est et eu
        eux faire fais fait faut font ici il ils j jamais je juste l la le les leur leurs lui là m
        ma mais me mes mieux moi moins mon même n ne ni non nos notre nous on ont ou où par parce
        pas pendant peu peut peux plus pour pourquoi pourrais pourrait pouvez près puis qu quand que
        quel quelle quelles quelque quelques quels qui quoi s sa sais sans se sera serait ses si
        sinon son sont sous suis sur t ta te tes toi ton toujours tous tout toute toutes trop très
        tu un une va vais vas vers veux voici voilà vont vos votre voudrais vous vu y à ça étais
        était être""".split()),
    "es": frozenset("""
        a ahora al algo alguien alguna algunas alguno algunos algún allí ante antes aquel aquella
        aquí así aunque aún bien cada casi como con cual cuales cuando cuanto cuál cuáles cuándo
        cuánto cómo de debe debo del desde donde dos dónde e el ella ellas ellos en entonces entre
        era eran eres es esa esas ese eso esos esta estar estas este esto estos estoy está están
        estás fue fueron ha había hace hacer hago han has hasta hay he hemos hoy la las le les lo
        los me mi mis mucha mucho muy más mí nada ni no nos nosotros nuestra nuestro nunca o os otra
        otras otro otros para pero poco por porque puede puedes puedo pues que quien quiero quién
        qué se sea ser si siempre sin sino sois solo somos son soy su sus sí sólo también tampoco
        tan tanto te tenemos tener tengo ti tiene tienen tienes toda todas todavía todo todos tras
        tu tus tú un una uno unos va vamos voy y ya yo él""".split()),
}

#: Words of one list that are an ordinary word in another of the languages ("die", "car").
_ELSEWHERE_A_WORD = frozenset("also am bin car den die est fort hat man or pain plus pour sale war".split())
#: Small word -> the one language it tells, or None, and the languages that have it.
_LANGS: dict[str, tuple[Optional[str], tuple[str, ...]]] = {}
for _word in frozenset().union(*SMALL_WORDS.values()):
    _has = tuple(lang for lang, small in SMALL_WORDS.items() if _word in small)
    _LANGS[_word] = (_has[0] if len(_has) == 1 and _word not in _ELSEWHERE_A_WORD else None, _has)
_WORD_RE = re.compile(r"[^\W\d_]+(?:['\u2019][^\W\d_]+)*")
#: What follows an apostrophe in English ("don't", "I'll") and goes before one in French ("l'eau").
_ENGLISH_ENDS = frozenset("t re ve ll m".split())
_FRENCH_BEGINS = frozenset("c d j l m n s t qu".split())
#: Small words that tell a language together.
_MIN_SMALL_WORDS = 2
#: Letters both words need for ``one_in_other``.
MIN_COMPOUND_CHARS = 6
#: What is no word of its own in front of another one ("verkaufen", "Ausbildung").
_PREFIXES = frozenset(
    "ab an auf aus be bei da dar durch ein emp ent er fort ge her hin hinter los miss mit nach nieder "
    "über um un unter ver vor weg wider wieder zer zu zurück zusammen con des dis en in par pre re sobre "
    "sou sous sub sur".split())


class Signs:
    """The small words of one text, counted per language: ``[telling, all]``."""

    __slots__ = ("words", "counts")

    def __init__(self, text: str) -> None:
        self.words: dict[str, int] = {}
        self.counts = {lang: [0, 0] for lang in SMALL_WORDS}
        for word in _WORD_RE.findall((text or "").lower()):
            if "'" in word or "\u2019" in word:
                parts = word.replace("\u2019", "'").split("'")
                if parts[-1] in _ENGLISH_ENDS:
                    self._add("en")
                elif parts[0] in _FRENCH_BEGINS:
                    self._add("fr")
                parts = [part for part in parts if len(part) > 1]
            else:
                parts = [word]
            for part in parts:
                if part in _LANGS:
                    self.words[part] = self.words.get(part, 0) + 1
                    tells, has = _LANGS[part]
                    for lang in has:
                        self.counts[lang][1] += 1
                    if tells:
                        self.counts[tells][0] += 1

    def _add(self, lang: str) -> None:
        self.counts[lang][0] += 1
        self.counts[lang][1] += 1


def told(*texts: Signs, without: str = "") -> Optional[str]:
    """The language of *texts* taken together: "en", "de", "fr" or "es" when they have at
    least _MIN_SMALL_WORDS of its small words and more words that only it has as a small word
    than any other language, else None. The word *without* does not count."""
    counts = {lang: [sum(t.counts[lang][n] for t in texts) for n in (0, 1)] for lang in SMALL_WORDS}
    times = sum(t.words.get(without, 0) for t in texts) if without else 0
    if times:
        tells, has = _LANGS[without]
        for lang in has:
            counts[lang][1] -= times
        if tells:
            counts[tells][0] -= times
    first, second = sorted(counts, key=lambda lang: counts[lang], reverse=True)[:2]
    clear = counts[first][0] > counts[second][0] and counts[first][1] >= _MIN_SMALL_WORDS
    return first if clear else None


def is_small(word: str, *texts: Signs) -> bool:
    """Whether *word* is a small word of the language the other words of *texts* tell.
    False for English, whose small words the callers leave out in every text."""
    if word not in _LANGS:
        return False
    lang = told(*texts, without=word)
    return lang not in (None, "en") and word in SMALL_WORDS[lang]


def not_english(*texts: Signs) -> bool:
    """Whether *texts* taken together are told to be in another language than English."""
    return told(*texts) not in (None, "en")


def one_in_other(one: str, other: str) -> bool:
    """Whether one of two words begins or ends with the other ("Zahnarzt" and
    "Zahnarzttermin", "Versicherung" and "Autoversicherung"), both with at least
    MIN_COMPOUND_CHARS letters. A mere prefix before the other word does not count
    ("kaufen" and "verkaufen")."""
    short, long = sorted((one, other), key=len)
    if len(short) < MIN_COMPOUND_CHARS:
        return False
    return long.startswith(short) or (
        long.endswith(short) and len(long) - len(short) > 2 and long[:-len(short)] not in _PREFIXES)
