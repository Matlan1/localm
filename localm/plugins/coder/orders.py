# SPDX-License-Identifier: AGPL-3.0-or-later
"""What a sentence of the person says about running tests or programs, in German, Spanish and
French: an order to run nothing (``orders``) or to run the tests after all (``lifts``).
Only plain sentences count: the start of a clause, a verb of running, a negation, what is
meant, and the end of the clause. English is read in run_end.py."""

from __future__ import annotations

import re
import unicodedata
from typing import Iterator, NamedTuple

# Words whose accent decides: "sí" is no condition, "ejecuté" and "exécuté" are no order.
_DECIDED = re.compile(r"(?i)\b(?:s(?=í\b)|(?:ejecut|lanc|pas|inici|ex[ée]cut|d[ée]marr)(?=é))[íé]")


def fold(text: str) -> str:
    """*text* in small letters without accents, character for character."""
    text = _DECIDED.sub(lambda m: m[0][:-1] + "#", text.replace("\u2019", "'"))
    return "".join(c if len(c := unicodedata.normalize("NFD", char)[0].lower()) == 1 else char for char in text)


class Said(NamedTuple):
    start: int             # where the order begins
    tests: bool            # it is about tests only
    tool: str = ""         # the program it names


_UNIT = r"(?:unit[- ]?|integrations?[- ]?|e2e[- ]?)?"
_TOOL = r"(?P<tool@>[\w./:-]+(?: [\w:-]+)?)"


def _any(*parts: str) -> str:
    return "(?:" + "|".join(parts) + ")"


def _nth(what: str, number: int) -> str:
    """The pattern *what* with the names of its groups numbered."""
    return what.replace("@", str(number))


# German
_D_FILL = r"(?: (?:bitte|jetzt|nun|diesmal|hier|dabei|danach|einfach|uberhaupt|ueberhaupt|noch|erst mal|erstmal|mehr|auch)){0,3}"
_D_TESTS = rf"(?:die |meine |unsere |alle )?{_UNIT}(?:tests?|testsuite|test-suite|testlaufe)"
_D_NO_TESTS = rf"kein(?:e|en|erlei) {_UNIT}(?:tests?|testlaufe?)"
_D_NOTHING = r"(?:nichts|gar nichts|kein(?:e|en|erlei) (?:befehle?|kommandos?|programme?|skripte?|code))"
_D_WHAT = _any(rf"(?P<t@>{_D_NO_TESTS}|{_D_TESTS}{_D_FILL} nicht)", rf"(?P<n@>{_D_NOTHING})", r"(?P<them@>sie|es)" + _D_FILL + " nicht",
               _TOOL + _D_FILL + " nicht")
_D_DO = r"(?:auszufuhren|auszufuehren|ausfuhren|ausfuehren|zu starten|starten|laufen zu lassen|laufen lassen)"
_GERMAN = _any(
    rf"fue?hre?n?(?: sie)?{_D_FILL} {_nth(_D_WHAT, 1)}{_D_FILL} aus",
    rf"starten?(?: sie)?{_D_FILL} {_nth(_D_WHAT, 2)}",
    rf"lass(?:e|t|en sie)?{_D_FILL} {_nth(_D_WHAT, 3)}{_D_FILL} (?:durch)?laufen",
    rf"(?:(?:du|sie) (?:sollst|sollen|brauchst|brauchen|musst|mussen|darfst|durfen){_D_FILL} )?{_nth(_D_WHAT, 4)}{_D_FILL} {_D_DO}",
    r"teste (?:(?:es|das) nicht|nichts)(?P<t5>)")
_D_LIFT = _any(
    rf"fue?hre?n?(?: sie)?{_D_FILL} {_D_TESTS}{_D_FILL} aus", rf"starten?(?: sie)?{_D_FILL} {_D_TESTS}", rf"lass(?:en sie)?{_D_FILL} {_D_TESTS}{_D_FILL} (?:durch)?laufen",
    rf"(?:(?:du|sie) (?:kannst|konnen|darfst|durfen)|(?:kannst|konntest) du|konn?t?en sie){_D_FILL} {_D_TESTS}{_D_FILL} (?:ausfuhren|ausfuehren|starten|laufen lassen)")

# Spanish
_S_TESTS = (rf"(?:(?:las|los|mis|nuestr[ao]s|tus|la|ningun|ninguna|todas las|todos los) )?{_UNIT}(?:tests?|pruebas?|suite)(?: unitari[ao]s| de (?:tests|pruebas|integracion))?")
_S_NOTHING = r"(?:nada|ningun (?:comando|programa|script|codigo)|ninguna orden|comandos|codigo|programas)"
_S_WHAT = _any(rf"(?P<t@>{_S_TESTS})", rf"(?P<n@>{_S_NOTHING})", _TOOL)
_S_YOU = r"(?:ejecut(?:es|e)|corr(?:as|a)|lan(?:ces|ce)|inici(?:es|e)|pas(?:es|e)(?= (?:l[ao]s |ningun|tests|pruebas)))"
_S_DO = r"(?:ejecutar|correr|lanzar|iniciar|pasar(?= (?:l[ao]s |ningun|tests|pruebas)))"
_S_NEED = r"(?:no (?:hace falta|es necesario|necesitas|necesita|tienes que|tiene que|hay que))"
_SPANISH = _any(
    rf"no (?:me )?{_S_YOU} {_nth(_S_WHAT, 1)}", rf"no (?P<them2>l[ao]s) {_S_YOU}", rf"no {_S_DO} {_nth(_S_WHAT, 3)}",
    rf"{_S_NEED} (?:{_S_DO}|que (?:me )?{_S_YOU}) {_nth(_S_WHAT, 4)}")
_S_LIFT = _any(
    rf"(?:ejecut[ae]|corr[ea]|lan[zc][ae]|pas[ae])(?: ahora| ya)? {_S_TESTS}",
    rf"(?:ya |ahora )?(?:puedes|puede|podrias|podria)(?: ahora| ya)? {_S_DO}(?: ahora| ya)? {_S_TESTS}")

# French
_F_TESTS = rf"(?:les |mes |nos |tes |des |de |la |tous les )?{_UNIT}(?:tests?|suite de tests)(?: unitaires?)?"
_F_NOTHING = r"(?:de (?:commandes?|code|programmes?|scripts?)|aucun (?:programme|script|code)|aucune commande|rien)"
_F_WHAT = _any(rf"(?P<t@>{_F_TESTS})", rf"(?P<n@>{_F_NOTHING})", _TOOL)
_F_YOU = r"(?:(?:re)?lance[sz]?|execute[sz]?|demarre[sz]?|(?:fais|faites)(?= pas tourner))"
_F_DO = r"(?:lancer|executer|demarrer|faire tourner)"
_FRENCH = _any(
    rf"(?:ne |n'){_F_YOU} (?:surtout )?(?:(?:pas|jamais|plus)(?: tourner)? {_nth(_F_WHAT, 1)}|(?P<t2>aucun test)|(?P<n2>rien|aucune commande|aucun (?:programme|script|code)))",
    rf"{_F_YOU} pas(?: tourner)? (?P<t3>{_F_TESTS})", rf"ne (?P<them4>les|la) {_F_YOU} (?:pas|jamais|plus)",
    rf"ne (?:pas|jamais) {_F_DO} {_nth(_F_WHAT, 5)}", rf"ne (?P<n6>rien) {_F_DO}",
    rf"(?:(?:tu n'as |vous n'avez |il n'y a )?pas besoin|inutile|pas la peine|ce n'est pas la peine) (?:de |d'){_F_DO} {_nth(_F_WHAT, 7)}")
_F_LIFT = _any(
    rf"(?:(?:re)?lance[sz]?|execute[sz]?)(?: maintenant)? {_F_TESTS}",
    rf"(?:tu peux|vous pouvez|peux-tu|pouvez-vous|tu pourrais)(?: maintenant)? (?:re)?{_F_DO}(?: maintenant)? {_F_TESTS}")

_STARTS = (r"(?:^[-* ]*|[,;(!\u00a1] ?|(?P<colon>:) ?|(?<=\w) - |\b(?:und|aber|bitte|also|dann|jetzt|nun|oder|y|pero|ahora|luego|por favor|et|mais|puis|alors|maintenant"
           r"|surtout|merci|s'il te plait|s'il vous plait|stp|svp),? )")
_LATER = (r"(?:bitte|jetzt|diesmal|hier|noch|mehr|danke|por favor|ahora|todavia|aun|aqui|en absoluto|esta vez|de momento|por ahora|gracias|maintenant|cette fois|du tout"
          r"|ici|encore|merci|s'il te plait|s'il vous plait|stp|svp|pour l'instant|pour le moment)")
_ENDS = (rf"(?=(?: {_LATER}){{0,2}} ?(?:$|[.!?;:,)-]|(?:und|oder|sondern|aber|weil|denn|da|damit|bis ich|um|y|ni|o|pero|sino|porque|para|hasta que (?:yo|te)|et|ni|ou|mais|car|parce que|pour"
         r"|jusqu'a ce que je)\b))")
# What follows an order and narrows it to a part or a time.
_NARROW = re.compile(
    rf"(?: {_LATER}){{0,2}},? ?(?:und |aber |sondern |y |pero |sino |et |mais )?(?:die|das|den|der|was|welche[rs]?|wenn|falls|bevor|ehe|bis(?! ich)|ausser|sofern|solange"
    r"|que|si|cuando|salvo|excepto|antes|hasta que(?! (?:yo|te))|quand|sauf|avant|tant que|qui|jusqu'a ce que(?! je)|(?:nur|solo|solamente|unicamente|seulement|uniquement|juste)\b[^.]{0,60}(?:tests?|pruebas?|\.\w))\b")
# A sentence that sets a condition, asks, or tells what somebody says.
_NO_ORDER = re.compile(
    r"\b(?:wenn|falls|sobald|warum|wieso|ob|sagt|steht|meldet|schreibt|si|cuando|por que|dice|pone|dit|quand|lorsque|pourquoi|indique|affiche)\b")
# What stands before the colon of a text that is to be written or shown.
_TEXT = re.compile(r"\b(?:schreib\w*|text|satz|meldung|hinweis|kommentar|readme|doku\w*|gib|zeig\w*|druck\w*|escrib\w*|texto|frase|mensaje|comentario|muestra|imprim\w*|anade|ecri\w*|texte"
                   r"|phrase|message|commentaire|ajoute\w*|option|opcion|flag|bug|fehler|error|erreur)\b")
# What describes a feature; an infinitive after it is no order.
_FEATURE = re.compile(r"\b(?:soll|sollen|sollte|muss|mussen|um|option|schalter|knopf|modus|flag|debe|deben|deberia|para|opcion|boton|modo|doit|doivent|pour|bouton|mode)\b")
_TESTS_BEFORE = re.compile(r"\b(?:\w*tests?|testsuite|pruebas?|suite)\b")
# Who does something: the French and Spanish imperative reads like "he runs".
_SUBJECT = re.compile(r"[-* ]*(?!les (?:\w+ )?tests? )(?:le|la|les|l'|il|elle|on|ca|cela|mon|ma|mes|notre|ce|cette|un|une|el|los|las|mi|mis|este|esta|esto|una|nuestro|nuestra)\b")
_NOT = re.compile(r"\b(?:nicht|kein\w*|nie|ohne|ich|wir|selbst|selber|erst|no|nunca|sin|yo|nosotros|mismo|misma|ne|pas|jamais|sans|je|nous|n)\b")

_ORDERS = [re.compile(rf"{_STARTS}(?P<order>{body}){_ENDS}") for body in (_GERMAN, _SPANISH, _FRENCH)]
_LIFTS = [re.compile(rf"{_STARTS}(?P<order>{body}){_ENDS}") for body in (_D_LIFT, _S_LIFT, _F_LIFT)]
_INFINITIVE = re.compile(r"(?:.* )?(?:ausfuhren|ausfuehren|starten|laufen lassen)$|no \w+r\b|ne (?:pas|jamais|rien) \w+r\b")


def orders(sentence: str) -> Iterator[Said]:
    """The orders of *sentence* to run nothing."""
    text = fold(sentence)
    no_order, features, them = _NO_ORDER.search(text), _FEATURE.search(text), _TESTS_BEFORE.search(text)
    subject, asks = _SUBJECT.match(text), text.rstrip().endswith("?")
    for language, pattern in enumerate(_ORDERS):
        for found in pattern.finditer(text):
            start, groups = found.start("order"), {k.rstrip("1234567"): v for k, v in found.groupdict().items() if v is not None}
            if asks or no_order and no_order.start() < start or _NARROW.match(text, found.end()):
                continue
            if groups.get("colon") and _TEXT.search(text, 0, start) or subject and start and language == 2 and "ez " not in found["order"]:
                continue
            if features and features.start() < start and _INFINITIVE.match(found["order"][:200]):
                continue
            if "them" in groups and not (them and them.start() < start):
                continue
            yield Said(start, "n" not in groups, "" if "t" in groups or "n" in groups or "them" in groups else groups.get("tool", ""))


def lifts(sentence: str) -> bool:
    """Whether *sentence* asks to run the tests; False when anything in it speaks against that."""
    text = fold(sentence)
    if _NO_ORDER.search(text) or _SUBJECT.match(text):
        return False
    return any(not found["colon"] and not _NOT.search(text, max(text.rfind(c, 0, found.start("order")) for c in ",;.!") + 1, found.end()) and not _NARROW.match(text, found.end())
               for pattern in _LIFTS for found in pattern.finditer(text))
