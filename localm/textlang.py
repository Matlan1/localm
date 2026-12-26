# SPDX-License-Identifier: AGPL-3.0-or-later
"""The small words of the languages LocaLM's pages come in, and which of these languages
a text is in. A search leaves out the small words of a text ("the", "ich", "que"), so two
texts do not fit only because both hold one."""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from typing import Iterable, Mapping, Optional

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
        able actually allowed also am anybody anyone anywhere appear appeared appears ask asked asking asks
        bit bye came cheers come comes coming compare compared comparing concerning cost costs cover covered
        covers d deal deals described describes detail details document documents everything exactly
        explained explaining explains file files find finding finds found gave get gets getting give given
        gives giving go goes going gone good got gotten great happen happened happening happens hear help
        helped helping helps here idea ideas info information involve involves involving kept kindly knew
        knowing known knows lasts let lets letting like ll look looked looking looks m made make makes
        making maybe means mention mentioned mentioning mentions might more must name necessary need needed
        needing needs nice noted notes now page pages paragraph part parts passage possible question re
        really regarding related remember remind s said saw say saying says search section sections see
        seeing seen sees shall show showed showing shown shows somebody someone somewhere sorry stated
        summarise summarising summarize summarizing summary supposed sure t take taken takes taking talk
        talks telling tells text today told took topic tried tries try trying use used uses using ve versus
        wanted wanting wants went whether whom whose wonder wondered wondering wonders written yeah yes""".split()),
    "de": frozenset("""
        ab absatz abschnitt angabe angaben auftaucht auskunft aussage aussagen bald beachte beachten
        beachtet bedeuten bedeutet bekam bekomm bekomme bekommen bekommst bekommt benutz benutze benutzen
        benutzt beschreib beschreibe beschreiben beschreibt beschrieben betragen betreff betrifft beträgt
        bisschen bleib bleibe bleiben bleibst bleibt blieb brauch brauche brauchen brauchst braucht brauchte
        bräuchte ciao cool dank danke dankeschön datei dateien dauern dauert dauerte davor denke details
        dokument dokumente dokumenten dokuments dran drauf drin drunter dürfen dürft dürfte eben echt
        eigentlich einzelheiten entschuldigung erinnere erklär erkläre erklären erklärst erklärt erklärung
        erlaubt erwähnt erzähl erzähle erzählen erzählst erzählt fand fanden fass fasse find finde finden
        findest findet frag frage fragen fragst funktionieren funktioniert gab gaben galt ganz gebe geben
        gebraucht gebt gefunden gegangen gegeben geh gehe gehen gehst geht gehören gekommen gelassen gelegt
        gelten gemacht gemeint genannt genau genauer genommen gesagt geschrieben gesehen gestanden gestellt
        gesucht getan gezeigt gezogen gib gibst gilt ging gingen guck gucke gucken guckt gut gute guten
        hallo halte halten heiße heißen heißt helfen heraus herein hieß hilf hilft hinaus hinein hält hältst
        info information informationen infos irgendwas irgendwie irgendwo kam kamen kapitel kenn kenne
        kennen kennst kennt klar komm komme kommen kommst kommt kostet kosteten kriege kriegen kriegst
        kriegt kurz könnt lag lasse lassen laufe laufen lauten lautet lautete leg lege legen legst liegen
        liegt lies los lässt läuft mache machst macht machte machten meinst meint meld melde melden meldest
        moin musste möchtest möglich müsst müsste nahm nehm nehme nehmen nehmt nein nenn nenne nennen nennst
        nennt nett nimm nimmst nimmt nochmal notiert notizen notwendig nötig oft passieren passiert
        passierte perfekt prima rauf raus rausfinden rein runter rüber sag sage sagen sagst sagt sagte schau
        schaue schauen schaut schreib schreibe schreibst schreibt seh sehe sehen seht seite seiten servus
        siehst sieht sollst sorry später standen steh stehe stehen stehst steht stell stelle stellen stellst
        stellt stichwort stimmt suche suchen suchst sucht super taucht text texte texten thema themen toll
        tschüss tu tue tun tust tut unterlage unterlagen vergleich vergleiche vergleichen verwende verwenden
        verwendet vielen vielleicht vorkommt wegen weiter weiß weißt weshalb wieso wieviele willst wirklich
        wissen wisst wofür womöglich woran worauf worum worüber wovon wozu wusste wärst wüsste zeig zeige
        zeigen zeigst zeigt zieh ziehe ziehen ziehst zieht zurück zusammen zusammenfassen zusammenfassung
        zusammengefasst überhaupt übrigens""".split()),
    "fr": frozenset("""
        abord aider aidez aimerais aller allez allons alors apparaît apprends arrive arrivent arriver aurais
        auriez autorisé autorisée besoin bientôt bon bonjour bonsoir bravo chapitre cherche chercher
        cherches cherchez chose choses cite combien comparer comprendre concernant concerne connais
        connaissez connaître contient cool coucou coûte coûtent coûter dedans demander demandez devez devoir
        devons devra devrais devrait dire dis disait disent dit dites document documents doivent donne
        donner donnes donnez donné dure durent durer déjà désolé détail détails exactement existe existent
        explication explications explique expliquer expliques expliquez expliqué faisait faisons faites
        fallait faudra faudrait fera ferai feront fichier fichiers génial indique indiquer indiques indiquez
        indiqué info information informations infos ira laisse laisser laissez laquelle lequel lesquelles
        lesquels lire lis mention mentionne mentionnent mentionner mentionné mentionnée merci mets mettent
        mettez mettre mis montre montrer montres montrez noter noté nécessaire obligatoire obligé ouais oui
        page pages paragraphe pardon parfait parle parlent parler parles parlez passage passent passer
        peuvent plait plaît possible pourra pourrai pourriez pouvoir pouvons prend prendre prends prenez
        prennent pris propos précise préciser précisez précision précisions précisément puisse quelqu
        question questions raconte rappelle rappelles recherche regarde relatif rester retrouve retrouver
        revoir récapitule résume résumer résumé sait salut saurais savent savez savoir section signifie
        signifient souhaite souhaiterais stp sujet super svp texte textes traite trouve trouver trouves
        trouvez trouvé utilise utilisent utiliser utilises utilisez utilisé venez venir veulent veut
        viennent viens vient voient voir vois voit voudrait voulais voulez vouloir voyez vrai vraiment
        écrire écris écrit écrite écrivez énumère""".split()),
    "es": frozenset("""
        acerca adiós adónde aparece aparecen apartado apuntado apuntes archivo archivos artículo averiguar
        ayudar ayudas ayudo ayúdame buenas bueno buenos busca buscan buscar buscas busco búscame capítulo
        claro comentan comparar concierne conoces contar contarme cosa cosas costar cuentas cuesta cuestan
        cuestión cuánta cuántas cuántos cuéntame cuéntanos da dame dan dar das dato datos debemos deben
        deber debería deberíamos deberían debes decir decirme deja dejan dejar dejas dejo dice dicen dices
        dicho digo dime dinos disculpa disculpe documento documentos doy dura durante durar dígame
        encontrado encontrar encuentra encuentran encuentras encuentro enseñar enséñame entender entendido
        enumera escribe escribir escribo escrita escrito estupendo exactamente explica explican explicar
        explicarme explicas explico explícame favor fichero ficheros funciona funcionan genial gracias
        gustaría habla hablan hablar hablas hablo hacen haces haga hagan haz hazme hecho hola háblame indica
        indican indicar indicarme indico info información ir lee leer menciona mencionado mencionan
        mencionar mostrar muchas muchísimas muestra muestran muestras muéstrame necesario necesita necesitan
        necesitar necesitaría necesitas necesito nombra nombran obligatorio oiga oye parte partes pasa
        pasaje pasan pasar pasas pasó perdona perdón perfecto permitido podemos poder podrá podría podríais
        podrías pone ponen poner pones pongo porfa posible pregunta preguntaba preguntar pueda pueden página
        páginas párrafo queda quedan quedar quedo querer querría quería quiere quieren quieres quisiera
        quiénes recuérdame referente relacionada relacionado relación relativo relativos respecto resume
        resumen resumir resumirme resúmeme sabe saben saber sabes sabrías saludos sección según significa
        significan sirve sirven sitio sobre sé tema temas texto textos toca tocan trata tratan usado usan
        usar usas utiliza utilizar utilizo van vas ve ven vengo venir veo ver ves viene vienen visto""".split()),
}

#: What stands before "'t" ("isn't").
BEFORE_NOT = frozenset("ain aren couldn didn doesn don hadn hasn haven isn mustn "
                       "shouldn wasn weren wouldn".split())
#: The words for how, and what they ask for when it follows them ("how often", "wie lange", "à quelle
#: heure"), and greetings ("good morning"): there these are asking words, elsewhere a topic ("hot water").
_ASKED_HOW: dict[str, tuple[frozenset[str], frozenset[str]]] = {
    "en": (frozenset("how what good".split()), frozenset("""
        afternoon big close cold deep early evening expensive far fast heavy high hot large late long loud
        many morning much night often old quickly soon strong tall thick time times warm wide""".split())),
    "de": (frozenset("wie viel viele welche welchem welchen welcher gute guten".split()), frozenset("""
        abend alt breit dick früh groß heiß hoch häufig kalt lang lange laut morgen nacht oft schnell schwer
        spät stark tag teuer tief uhr uhrzeit warm weit""".split())),
    "fr": (frozenset("combien quel quelle quels quelles".split()), frozenset("""
        date endroit fois fréquence heure heures jour jours moment temps""".split())),
    "es": (frozenset("cuánto cuánta cuántos cuántas qué cuál cada buenos buenas".split()), frozenset("""
        día días fecha frecuencia hora horas momento noches tardes tiempo veces""".split())),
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


#: A word with a hyphen or an apostrophe in it ("après-midi", "aujourd'hui").
_JOINED_RE = re.compile(r"(?<!\w)\w++(?:['\u2019\u2010\u2011-]\w++)+")


def as_one(words: Iterable[str], text: str) -> list[frozenset[str]]:
    """*words*, pieces of *text* as a search splits it, with those that *text* has as one
    word, written with a hyphen or an apostrophe, together."""
    left, out = set(words), []
    for joined in _JOINED_RE.findall((text or "").lower()):
        pieces = left & set(re.findall(r"\w+", joined))
        if len(pieces) > 1:
            out.append(frozenset(pieces))
            left -= pieces
    return out + [frozenset((word,)) for word in sorted(left)]


def one_each(words: Iterable[str], text: str) -> set[str]:
    """*words* of *text* with the longest piece alone for each word of ``as_one``: for a count."""
    return {max(sorted(word), key=len) for word in as_one(words, text)}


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


def asking_words(text: str, lang: str) -> frozenset[str]:
    """ASKING_WORDS of *lang* and what *text* asks for behind a word for how; "de" may
    stand between ("combien de temps")."""
    how, asked = _ASKED_HOW[lang]
    words = [w for w in re.findall(r"\w+", text.lower()) if w != "de"]
    return ASKING_WORDS[lang] | {b for a, b in zip(words, words[1:], strict=False) if a in how and b in asked}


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
