# SPDX-License-Identifier: AGPL-3.0-or-later
"""The small words of the languages LocaLM's pages come in, and which of these languages
a text is in. A search leaves out the small words of a text ("the", "ich", "que"), so two
texts do not fit only because both hold one."""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from typing import Mapping, Optional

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
        beaucoup bien car ce ceci cela celle celles celui ces cet cette ceux chaque chez comme
        comment dans de depuis des dois doit donc dont du elle elles en encore entre es est et eu
        eux faire fais fait faut font ici il ils jamais je juste la le les leur leurs lui là ma mais
        me mes mieux moi moins mon même ne ni non nos notre nous on ont ou où par parce pas pendant
        peu peut peux plus pour pourquoi pourrais pourrait pouvez près puis quand que quel quelle
        quelles quelque quelques quels qui quoi sa sais sans se sera serait ses si sinon son sont
        suis sur ta te tes toi ton toujours tous tout toute toutes trop très tu un une va vais vas
        vers veux voici voilà vont vos votre voudrais vous vu y à ça étais était être""".split()),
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

#: Words that say how something is asked, or greet, thank and answer, and not what a question
#: is about. Small words are not repeated here.
ASKING_WORDS: dict[str, frozenset[str]] = {
    "en": frozenset("""
        actually ain also am anybody anyone anywhere appear appears aren ask asked asking bit bye cheers
        come comes compare compared comparing concerning couldn cover covered covers d deal deals described
        describes detail details didn document documents doesn don everything exactly explained explains
        file files find get give gives good great hadn happen happens hasn haven hear help here idea ideas
        info information involve involves involving isn kindly let like ll look looking looks m maybe means
        mention mentioned mentions might more must mustn name need nice note noted notes now page pages
        paragraph part parts passage question re really regarding related remember remind s said say saying
        says search section sections see shall shouldn show showing shown shows somebody someone somewhere
        sorry stated summarise summarising summarize summarizing summary sure t talk talks telling tells
        text today told topic trying ve versus wants wasn weren whether whom whose wonder wondering wouldn
        written yeah yes""".split()),
    "de": frozenset("""
        absatz abschnitt angabe angaben auftaucht auskunft aussage aussagen bald beachten bedeuten bedeutet
        beschreib beschreibe beschreiben beschrieben betreff betrifft bisschen brauch brauche brauchen
        bräuchte ciao cool dank danke dankeschön datei dateien denke details dokument dokumente dokumenten
        dokuments drin eben echt eigentlich einzelheiten entschuldigung erinnere erklär erkläre erklären
        erklärung erwähnt erzähl erzähle erzählen fass fasse find finde finden findest frage fragen ganz
        gebe geben geh gehen geht gemeint genannt genau genauer gesagt geschrieben gesucht gib guck gut gute
        guten hallo heißen heißt hilf info information informationen infos irgendwas irgendwie irgendwo
        kapitel kenne kennst kennt klar kommt kurz lies meinst melde moin möchtest nein nenn nenne nennen
        nennt nett nochmal notiert notizen oft passiert perfekt prima raus rausfinden sag sage sagen sagst
        sagt schau schreib schreibe schreiben seite seiten servus sorry später stehen steht stelle stellen
        stichwort stimmt suche suchen super taucht text texte texten thema themen toll tschüss unterlage
        unterlagen vergleich vergleiche vergleichen vielen vielleicht vorkommt wegen weiß weißt weshalb
        wieso wieviele willst wirklich wissen wofür womöglich woran worauf worum worüber wovon wozu wärst
        wüsste zeig zeige zeigen zeigt zusammen zusammenfassen zusammenfassung zusammengefasst überhaupt
        übrigens""".split()),
    "fr": frozenset("""
        abord aide aider aidez aimerais alors apparaît apprends aurais auriez besoin bientôt bon bonjour
        bonsoir bravo chapitre cherche chercher cherches chose choses cite combien comparer comprendre
        concernant concerne connais connaissez connaître contient cool coucou dedans demande dire dis disent
        dit dites document documents donne donner donnez déjà désolé détail détails exactement existe
        explication explications explique expliquer expliques expliquez fichier fichiers génial indique
        indiquer indiquez info information informations infos laquelle lequel lesquelles lesquels lire lis
        mention mentionne mentionnent mentionner mentionné mentionnée merci montre montrer montrez note
        noter notes noté ouais oui page pages paragraphe pardon parfait parle parlent parler parles parlez
        partie passage peuvent plait plaît pourriez propos précise préciser précisez précision précisions
        précisément quelqu question questions raconte rappelle rappelles recherche regarde relatif retrouve
        retrouver revoir récapitule résume résumer résumé sait salut saurais savez savoir section signifie
        souhaite souhaiterais stp sujet super svp texte textes traite trouve trouver trouves veut voir vois
        voudrait voulais vrai vraiment écris écrit écrite énumère""".split()),
    "es": frozenset("""
        acerca adiós adónde aparece aparecen apartado apuntado apuntes archivo archivos artículo averiguar
        ayúdame buenas bueno buenos busca buscar búscame capítulo claro comentan comparar concierne conoces
        contar contarme cosa cosas cuentas cuestión cuánta cuántas cuántos cuéntame cuéntanos dame dato
        datos decir decirme dice dicen dices dicho dime dinos disculpa disculpe documento documentos durante
        dígame encontrar encuentra encuentras encuentro enseñar enséñame entender entendido enumera escribe
        escribir escrita escrito estupendo exactamente explica explicar explicarme explicas explícame favor
        fichero ficheros genial gracias gustaría habla hablan hablar haz hazme hola háblame indica indicar
        indicarme info información lee leer menciona mencionado mencionan mencionar mostrar muchas
        muchísimas muestra muéstrame necesitaría necesito nombra nombran oiga oye parte partes pasa pasaje
        perdona perdón perfecto podemos podría podríais podrías pone porfa pregunta preguntaba preguntar
        pueden página páginas párrafo querría quería quiere quieres quisiera quiénes recuérdame referente
        relacionada relacionado relación relativo relativos respecto resume resumen resumir resumirme
        resúmeme sabe saber sabes sabrías saludos sección según significa sitio sobre tema temas texto
        textos trata tratan ver""".split()),
}

#: Words of one list that are an ordinary word in another of the languages ("die", "car").
_ELSEWHERE_A_WORD = frozenset("also am bin car den die est fort hat man or pain plus pour sale war".split())
#: Small word -> the one language it tells, for the words that tell one.
_TELLS: dict[str, str] = {}
for _lang, _small in SMALL_WORDS.items():
    for _word in _small - _ELSEWHERE_A_WORD:
        if len(_word) > 1 and not any(_word in SMALL_WORDS[other] for other in SMALL_WORDS if other != _lang):
            _TELLS[_word] = _lang
_WORD_RE = re.compile(r"\w+(?:['\u2019]\w+)*")
#: What follows an apostrophe in English ("don't", "I'll") and goes before one in French ("l'eau").
_ENGLISH_ENDS = frozenset("t re ve ll m".split())
_FRENCH_BEGINS = frozenset("c d j l m n s t qu".split())
_TELLS.update({f"'{_end}": "en" for _end in _ENGLISH_ENDS} | {f"{_begin}'": "fr" for _begin in _FRENCH_BEGINS})
#: Small words that are also a word, a name or an abbreviation in an English text ("AI", "EU", "MIT",
#: "font", "soy"): they tell a language half as well as others to a search.
ORDINARY_IN_ENGLISH = _ELSEWHERE_A_WORD | frozenset("""
    ai al als alles au avec bis bist bitte comment como con das del dem des dies dir dos ein el ella ellas er era
    eras eso esta este eu eux font fue gar gern han hasta hast hay hier ici im ins ist je la las lass le les lo
    los lui ma mach mal me mes mi mis mit moi mon mucho nada ne non notre nun nur ob os ou par para pas pero pues puis
    sa sais sans sea sei ser sera ses sin solo son sont soy su sur sus tan tanto tes ti todo toi ton tout tus um
    una une uno va vas vers von vor vous voy vu wen wo ya yo zu""".split())
_FRENCH_LEFT_OUT = SMALL_WORDS["fr"] | _FRENCH_BEGINS
_FOREIGN_SMALL = SMALL_WORDS["de"] | SMALL_WORDS["fr"] | SMALL_WORDS["es"]
_FOREIGN_SMALL -= SMALL_WORDS["en"] | _ELSEWHERE_A_WORD | frozenset("son sea sin solo era".split())
#: Different words that tell a language together.
_MIN_TELLING = 2
#: Letters both words need for ``one_in_other``.
MIN_COMPOUND_CHARS = 6
#: What is no word of its own in front of another one ("verkaufen", "Ausbildung").
_PREFIXES = frozenset(
    "ab an auf aus be bei da dar durch ein emp ent er fort ge her hin hinter los miss mit nach nieder "
    "über um un unter ver vor weg wider wieder zer zu zurück zusammen con des dis en in par pre re sobre "
    "sou sous sub sur".split())


def telling_words(text: str) -> frozenset[str]:
    """The words of *text* that only one of the languages has as a small word; a short form
    is one with its apostrophe ("'ll", "qu'")."""
    found = set()
    for word in _WORD_RE.findall((text or "").lower()):
        parts = word.replace("\u2019", "'").split("'")
        if len(parts) > 1:
            found.update((f"'{parts[-1]}", f"{parts[0]}'"))
        found.update(parts)
    return frozenset(found & _TELLS.keys())


def _leading(telling: frozenset[str]) -> tuple[Optional[str], int, int]:
    """The language that most words of *telling* tell, their number and the next one's."""
    counts = Counter(_TELLS[word] for word in telling).most_common(2)
    if not counts:
        return None, 0, 0
    return counts[0][0], counts[0][1], counts[1][1] if len(counts) > 1 else 0


def foreign_language(telling: frozenset[str]) -> Optional[str]:
    """"de", "fr" or "es" when the words of *telling* (``telling_words`` of one or more texts)
    hold at least _MIN_TELLING of it and more than of any other language, English
    included, else None."""
    lang, most, second = _leading(telling)
    return lang if lang != "en" and most >= _MIN_TELLING and most > second else None


def small_words(telling: frozenset[str]) -> frozenset[str]:
    """The small words of the foreign language that *telling* tells, one word being enough; a
    word that tells it only by itself is not among them. English small words are left out by
    the callers in every text."""
    lang, most, second = _leading(telling)
    if lang in (None, "en") or most <= second:
        return frozenset()
    if most - 1 > second:
        return SMALL_WORDS[lang]
    return SMALL_WORDS[lang] - {word for word in telling if _TELLS[word] == lang}


#: Asking word of German, French or Spanish -> its language, for the words no other list has.
_ASKING_TELLS: dict[str, str] = {
    word: lang for lang in ("de", "fr", "es") for word in ASKING_WORDS[lang]
    if not any(word in ASKING_WORDS[other] | SMALL_WORDS[other] for other in SMALL_WORDS if other != lang)}


def language_of(text: str, needs: Optional[Mapping[str, int]] = None) -> Optional[str]:
    """"de", "fr" or "es" when the small words of *text* tell more of it than of any other
    language, else None. A word gives two points; one of ORDINARY_IN_ENGLISH or
    ASKING_WORDS one, "ai" and "eu" none. *needs* are the points a language needs, 6 where
    it names none. An opening Spanish question or exclamation mark is enough."""
    if "\u00bf" in text or "\u00a1" in text:
        return "es"
    points: Counter[str] = Counter()
    for word in telling_words(text) - {"ai", "eu"}:
        points[_TELLS[word]] += 1 if word in ORDINARY_IN_ENGLISH else 2
    for word in set(re.findall(r"\w+", text.lower())) & _ASKING_TELLS.keys():
        points[_ASKING_TELLS[word]] += 1
    leading = points.most_common(2)
    if not leading or leading[0][0] == "en" or len(leading) > 1 and leading[0][1] == leading[1][1]:
        return None
    lang, most = leading[0]
    return lang if most >= (needs or {}).get(lang, 6) else None


def tells_no_language(text: str) -> bool:
    """Whether *text* holds no word that tells one of the languages."""
    return not telling_words(text) - {"ai", "eu"}


def left_out(lang: Optional[str]) -> frozenset[str]:
    """What a search leaves out of a text in *lang* beside the English small words: its small
    words, and in French the letters that go before an apostrophe. Empty for None and "en"."""
    if lang in (None, "en"):
        return frozenset()
    return _FRENCH_LEFT_OUT if lang == "fr" else SMALL_WORDS[lang]


def has_foreign_word(text: str) -> bool:
    """Whether *text* has a small word of German, French or Spanish that is no English word."""
    return any(word in _FOREIGN_SMALL for word in re.findall(r"\w+", (text or "").lower()))


def without_accents(word: str) -> str:
    """*word* without accents and umlauts; the marks of other scripts stay."""
    if word.isascii():
        return word
    word = word.replace("\u0153", "oe")
    return "".join(c for c in unicodedata.normalize("NFD", word) if not "\u0300" <= c <= "\u036f")


def one_in_other(one: str, other: str) -> bool:
    """Whether one of two words begins or ends with the other ("Zahnarzt" and
    "Zahnarzttermin", "Versicherung" and "Autoversicherung"), both with at least
    MIN_COMPOUND_CHARS letters. A mere prefix before the other word does not count
    ("kaufen" and "verkaufen"), nor does "without" after it ("kinder" and "kinderlos")."""
    short, long = sorted((one, other), key=len)
    if len(short) < MIN_COMPOUND_CHARS:
        return False
    if long.startswith(short):
        return not long[len(short):].startswith(("los", "slos"))
    return (
        long.endswith(short) and len(long) - len(short) > 2 and long[:-len(short)] not in _PREFIXES)
