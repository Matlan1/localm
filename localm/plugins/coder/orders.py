# SPDX-License-Identifier: AGPL-3.0-or-later
"""What a sentence of the person says about running tests or programs: an order to run nothing
in German, Spanish and French (``orders``; English is read in run_end.py), and in these and
English that the tests are to run after all (``lifts``). Only plain sentences count. In doubt
an order that was given stays."""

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


_UNIT = r"(?:unit[- ]?)?"
_TOOL = r"(?P<tool@>[\w./:-]{1,40}(?: [\w:-]{1,40})?)"


def _any(*parts: str) -> str:
    return "(?:" + "|".join(parts) + ")"


def _nth(what: str, number: int) -> str:
    """The pattern *what* with the names of its groups numbered."""
    return what.replace("@", str(number))


# German
_D_FILL = r"(?: (?:bitte|jetzt|nun|diesmal|hier|dabei|danach|einfach|uberhaupt|ueberhaupt|noch|erst mal|erstmal|mehr|auch|doch)){0,3}"
_D_TESTS = rf"(?:die |meine |unsere |alle )?{_UNIT}(?:tests?|testsuite|test-suite|testlaufe)"
_D_NO_TESTS = rf"kein(?:e|en|erlei) {_UNIT}(?:tests?|testlaufe?)"
_D_NOTHING = r"(?:(?:gar |absolut )?(?:nichts|nix)|kein(?:e|en|erlei)? (?:befehle?|kommandos?|programme?|skripte?|code))"
_D_WHAT = _any(rf"(?P<t@>{_D_NO_TESTS}|{_D_TESTS}{_D_FILL} nicht)", rf"(?P<n@>{_D_NOTHING})", r"(?P<them@>sie|es|(?P<one@>ihn))" + _D_FILL + " nicht", _TOOL + _D_FILL + " nicht")
_D_DO = r"(?:auszufuhren|auszufuehren|ausfuhren|ausfuehren|zu starten|starten|laufen zu lassen|laufen lassen)"
_GERMAN = _any(
    rf"fue?hr(?:en sie|e)?{_D_FILL} {_nth(_D_WHAT, 1)}{_D_FILL} aus",
    rf"start(?:en sie|e)?{_D_FILL} {_nth(_D_WHAT, 2)}",
    rf"lass(?:en sie|e|t)?{_D_FILL} {_nth(_D_WHAT, 3)}{_D_FILL} (?:durch)?laufen",
    rf"(?:du (?:sollst|brauchst|musst|darfst){_D_FILL} )?{_nth(_D_WHAT, 4)}{_D_FILL} {_D_DO}", rf"nicht (?P<t6>{_D_TESTS}){_D_FILL} {_D_DO}",
    rf"ich (?:will|mochte) nicht, dass du{_D_FILL} (?:(?P<t7>{_D_TESTS})|(?P<n7>(?:irgend)?(?:etwas|was|welche befehle)|befehle)){_D_FILL} (?:ausfuhrst|ausfuehrst|startest|laufen lasst)",
    r"teste (?:(?:es|das) nicht|nichts)(?P<t5>)")
_NAMED = r"(?:pytest|unittest|jest|vitest|mocha|rspec|phpunit|ctest|(?:npm|cargo|go|dotnet|yarn|pnpm) test)"
_D_THESE = _any(_D_TESTS, _NAMED)
_D_LIFT = _any(
    rf"fue?hr(?:en sie|e)?{_D_FILL} {_D_THESE}{_D_FILL} aus", rf"start(?:en sie|e)?{_D_FILL} {_D_THESE}", rf"lass(?:en sie)?{_D_FILL} {_D_THESE}{_D_FILL} (?:durch)?laufen",
    rf"{_D_THESE}{_D_FILL} (?:ausfuhren|ausfuehren|laufen lassen)", rf"(?<=bitte ){_D_THESE}{_D_FILL} starten",
    rf"(?:(?:du|sie) (?:kannst|konnen|darfst|durfen)|(?:kannst|konntest) du|konn?t?en sie){_D_FILL} {_D_THESE}{_D_FILL} (?:ausfuhren|ausfuehren|starten|laufen lassen)")

# Spanish
_S_TESTS = (rf"(?:(?:las|los|mis|nuestr[ao]s|tus|la|ningun|ninguna|todas las|todos los) )?{_UNIT}(?:tests?|pruebas?|(?:suite|bateria) de (?:tests|pruebas))(?: unitari[ao]s)?")
_S_NOTHING = r"(?:(?:absolutamente )?nada(?: de nada)?|ningun (?:comando|programa|script|codigo)|ninguna orden|comandos|codigo|programas)"
_S_WHAT = _any(rf"(?P<t@>{_S_TESTS})", rf"(?P<n@>{_S_NOTHING})", _TOOL)
_S_YOU = r"(?:ejecut(?:es|e)|corr(?:as|a)|lan(?:ces|ce)|inici(?:es|e)|arranques|pas(?:es|e)(?= (?:l[ao]s |ningun|tests|pruebas)))"
_S_DO = r"(?:ejecutar|correr|lanzar|iniciar|arrancar|pasar(?= (?:l[ao]s |ningun|tests|pruebas)))"
_S_NEED = r"(?:no (?:hace falta|es necesario|necesitas|necesita|tienes que|tiene que|hay que|debes))"
_SPANISH = _any(
    rf"no (?:me )?{_S_YOU} {_nth(_S_WHAT, 1)}", rf"no (?P<them2>l[ao]s|(?P<one2>lo)) {_S_YOU}", rf"no {_S_DO} {_nth(_S_WHAT, 3)}",
    rf"no quiero que (?:me )?{_S_YOU} {_nth(_S_WHAT, 5)}", rf"{_S_NEED} (?:{_S_DO}|que (?:me )?{_S_YOU}) {_nth(_S_WHAT, 4)}")
_S_LIFT = _any(
    rf"(?:ejecut[ae]|corr[ea]|lan[zc][ae])(?: ahora| ya)? {_any(_S_TESTS, _NAMED)}",
    rf"(?:ya |ahora )?(?:puedes|puede|podrias|podria)(?: ahora| ya)? {_S_DO}(?: ahora| ya)? {_any(_S_TESTS, _NAMED)}")

# French
_F_TESTS = rf"(?:les |mes |nos |tes |des |de |la |tous les )?{_UNIT}(?:tests?|(?:suite|batterie) de tests)(?: unitaires?)?"
_F_NOTHING = r"(?:de (?:commandes?|code|programmes?|scripts?)|aucun (?:programme|script|code)|aucune commande|(?:absolument )?rien)"
_F_WHAT = _any(rf"(?P<t@>{_F_TESTS})", rf"(?P<n@>{_F_NOTHING})", _TOOL)
_F_YOU = r"(?:(?:re)?lance[sz]?|execute[sz]?|demarre[sz]?|(?:fais|faites)(?= pas tourner))"
_F_DO = r"(?:lancer|executer|demarrer|faire tourner)"
_F_NONE = r"(?:(?:absolument )?rien|aucune commande|aucun (?:programme|script|code))"
_FRENCH = _any(
    rf"(?:ne |n'){_F_YOU} (?:surtout )?(?:(?:pas|jamais|plus)(?: tourner)? {_nth(_F_WHAT, 1)}|(?P<t2>aucun test)|(?P<n2>{_F_NONE}))", rf"{_F_YOU} (?:(?P<t8>aucun test)|(?P<n8>aucune commande))",
    rf"{_F_YOU} pas(?: tourner)? (?P<t3>{_F_TESTS})", rf"ne (?P<them4>les |la |(?P<one4>le |l')){_F_YOU} (?:pas|jamais|plus)",
    rf"ne (?:pas|jamais) {_F_DO} {_nth(_F_WHAT, 5)}", rf"ne (?P<n6>rien) {_F_DO}", rf"ne {_F_DO} (?:(?P<t9>aucun test)|(?P<n9>{_F_NONE}))",
    rf"(?:tu ne dois|vous ne devez) (?:(?:pas|jamais) {_F_DO} {_nth(_F_WHAT, 10)}|(?P<n12>rien) {_F_DO})",
    rf"je ne veux pas que (?:tu|vous) (?:execut|lanc|demarr)(?:es|iez) {_nth(_F_WHAT, 11)}",
    rf"(?:(?:tu n'as |vous n'avez |il n'y a )?pas besoin|inutile|pas la peine|ce n'est pas la peine) (?:de |d'){_F_DO} {_nth(_F_WHAT, 7)}")
_F_LIFT = _any(
    rf"(?:(?:re)?lance[sz]?|execute[sz]?)(?: maintenant)? {_any(_F_TESTS, _NAMED)}", rf"(?:veuillez {_F_DO}|(?:fais|faites) tourner) {_F_TESTS}",
    rf"(?:tu peux|vous pouvez|peux-tu|pouvez-vous|tu pourrais)(?: maintenant)? (?:re)?{_F_DO}(?: maintenant)? {_any(_F_TESTS, _NAMED)}")

# English
_E_MAY = r"(?:(?:you can|you may|can you|could you|would you|go ahead and|do)(?: now| please)? )?"
_E_LIFT = (rf"{_E_MAY}(?:(?:re-?)?run|execute|start|launch|kick off) (?:(?:(?:all|of|the|my|your|our|these|unit|full|whole) ){{0,4}}(?:tests?|(?:test )?suite)|{_NAMED})")
_E_IT = rf"{_E_MAY}(?:re-?)?run (?:it|them|em|everything|all of (?:it|them))"

_STARTS = (r"(?:^[-* ]*|[,;(!\u00a1] ?|(?P<colon>:) ?|(?<=\w) - |\b(?:und|aber|bitte|also|dann|jetzt|nun|oder|y|pero|ahora|luego|por favor|et|mais|puis|alors|maintenant"
           r"|surtout|merci|merci de|veuillez|priere de|s'il te plait|s'il vous plait|stp|svp),? )")
_LATER = (r"(?:bitte|jetzt|diesmal|hier|noch|mehr|danke|por favor|ahora|todavia|aun|aqui|en absoluto|esta vez|de momento|por ahora|gracias|porfa|pls|maintenant|cette fois|du tout"
          r"|ici|encore|merci|s'il te plait|s'il vous plait|stp|svp|pour l'instant|pour le moment)")
_ENDS = (rf"(?=(?: {_LATER}){{0,2}} ?(?:$|[.!?;:,)-]|(?:und|oder|sondern|aber|weil|denn|da|damit|bis ich|um|y|ni|o|pero|sino|porque|para|hasta que (?:yo|te)|et|ni|ou|mais|car|parce que|pour"
         r"|jusqu'a ce que je)\b))")
# What follows an order and narrows it to a part or a time, or goes on with what is meant.
_NARROW = re.compile(
    rf"(?: {_LATER}){{0,2}},? ?(?:(?:y|et) (?:el|la|los|las|le|les|l')|(?:und |aber |sondern |y |pero |sino |et |mais )?(?:die|das|den|der|was|welche[rs]?|wenn|falls|bevor|ehe"
    r"|bis(?! ich)|ausser|ohne|sin|sans|sofern|solange|que|si|cuando|salvo|excepto|antes|hasta que(?! (?:yo|te))|quand|sauf|avant|tant que|qui|jusqu'a ce que(?! je)"
    r"|(?:nur|solo|solamente|unicamente|seulement|uniquement|juste)\b[^.]{0,60}(?:tests?|pruebas?|\.\w)))\b")
_INSTEAD = re.compile(r" ?,? ?(?:sondern|sino|mais)\b")
# A sentence that sets a condition, asks, or tells what somebody says.
_NO_ORDER = re.compile(
    r"\b(?:wenn|falls|sobald|solange|bevor|nachdem|warum|wieso|ob|sagt|steht|meldet|schreibt|si|cuando|mientras|antes de|por que|dice|pone|dit|quand|lorsque|tant que|avant"
    r"|pourquoi|indique|affiche|en caso|im fall|en cas)\b")
# What stands before the colon of a text that is to be written or shown.
_TEXT = re.compile(r"\b(?:schreib\w*|text|satz|meldung|hinweis|kommentar|readme|doku\w*|gib|zeig\w*|druck\w*|ubersetz\w*|escrib\w*|texto|frase|mensaje|comentario|muestra|imprim\w*"
                   r"|anade|traduc\w*|ecri\w*|texte|phrase|message|commentaire|ajoute\w*|tradui\w*|commit\w*|tit(?:el|le|re|ulo)|regel|regla|regle|zeile|linea|ligne|modus|modo|mode|soll|debe|doit|option|opcion|flag|bug|fehler|error|erreur)\b")
# One or two words before a colon, and the order itself after it.
_LABEL = re.compile(r"[-* ]*[\w']+(?: [\w']+)? ?: ?")
_TESTS_BEFORE = re.compile(r"\b(?:\w*tests?|testsuite|pruebas?|suite)\b")
_INFINITIVE = re.compile(rf"(?!du ).*{_D_DO}$|no \w+r\b|ne (?:(?:pas|jamais|rien) )?\w+r\b")
_POLITE = re.compile(r"[-* ]*(?:(?:und|et|y|merci de|priere de|veuillez|bitte|also|ok|okay|por favor|vale|surtout|merci|important|wichtig|importante),?:? )*")
# Right before an infinitive that is an order inside a sentence, and what makes it a feature all the same.
_ASKING = re.compile(r"\b(?:und bitte|y por favor,?|et merci de) $")
_MODAL = re.compile(r"\b(?:soll\w*|muss|mussen|darf|durfen|kann|konnen|debe|deben|puede|pueden|doit|doivent|peut|peuvent)\b|^(?:im|in|bei|beim|wahrend|fur|auf|zum|zur|nach|en|al|con|durante|para|tras|dans|au|a|pendant|avec|pour|sous|apres)\b")
# What the person may only say of the agent when the sentence begins with it.
_TO_YOU = re.compile(r"no (?:debes|quiero)|tu ne dois|vous ne devez|je ne veux|ich (?:will|mochte)")
_WRITES = re.compile(r"(?:schreib|erstell|erganz|fug|escrib|cre|anad|agreg|ecri|ajout|redig)")
# "It" is rather something else than a test with these verbs.
_SERVICE = re.compile(r"start|no lo (?:inic|arran)|ne le demarr")
_OTHER = re.compile(r"\b(?:den|einen|el|un|le|l')(?!\w)")
# The verb form of the order is also the one of "he runs" or "I run".
_ALSO_HE = re.compile(r"no (?:me |l[ao]s )?(?:ejecute|corra|lance|inicie|pase)\b|(?:ne |n')?(?:les |la )?(?:re)?(?:lance|execute|demarre)\b")
# A Spanish form that only "you" has.
_ONLY_YOU = re.compile(r"no (?:me |l[ao]s? )?(?:ejecutes|corras|lances|inicies|arranques|pases)\b")
_THAT = re.compile(r"\bque,? (?:por favor,? )?$")
_WHO = re.compile(r"\b(?:ich|wir|que|qu|qui|yo|je|ou|donde|cuy[ao])\b|^(?:ist|sind|war|hat|haben|gibt|kommt|fehlt)\b")
_BREAK = re.compile(r"(?:[,;:] ?|\b(?:et|mais|y|pero|puis|luego|alors|surtout|por favor),? )+")
_NO_NEED = re.compile(r"(?:no (?:hace|es|nec|tien|hay)|(?:tu n'as |vous n'avez |il n'y a |ce n'est )?pas (?:besoin|la peine)|inutile|du (?:brauchst|musst))")
_PURPOSE = re.compile(r",? ?(?:um|para|pour)\b(?! l'instant| le moment)")
# A French or Spanish sentence that asks for work begins so.
_ASKS_WORK = re.compile(
    r"[-* ]*(?:corrig\w*|ajoute\w*|supprim\w*|modifi\w*|chang\w*|renomm\w*|mets|mettez|fais|faites|refactoris\w*|ecri[st]\w*|ecrivez|cree[sz]?|remplac\w*|deplac\w*|nettoi\w*|optimis\w*"
    r"|enlev\w*|retir\w*|repar\w*|adapt\w*|met|tu peux|peux-tu|pouvez-vous|arregl\w*|corrij\w*|anad\w*|agreg\w*|cambi\w*|borr\w*|elimin\w*|renombr\w*|escrib\w*|cre[ae]|haz|haga|pon\w*|transform\w*|convert\w*|conviert\w*|trie[sz]?|orden[ae]\w*|ajust[ae]\w*|passe[sz]?|veuillez|merci de)\b")

_ORDERS = [re.compile(rf"{_STARTS}(?P<order>{body}){_ENDS}") for body in (_GERMAN, _SPANISH, _FRENCH)]
# A message that only asks to run the tests, and to repair or tell what comes of it.
_LEAD = (r"[ \u00a1]*(?:(?:ok|okay|gut|ja|(?:nein|no|non)(?=[,.!])|bitte|jetzt|nun|so|also|super|prima|alles klar|passt|danke|vale|bien|s#|si(?=,)|ahora|ya|por favor|perfecto|listo|gracias|bon|oui"
         r"|maintenant|d'accord|parfait|merci|c'est bon|s'il te plait|s'il vous plait|yes|now|please|and|alright|fine|good|great|thanks|looks good|actually|go ahead|i changed my mind|ich hab(?:'?s| es) mir anders uberlegt|sieht gut aus|he cambiado de idea|tiene buena pinta|j'ai change d'avis|ca m'a l'air bien)[,.!:]? ){0,4}")
_AFTER = r"(?:,? (?:jetzt|bitte|nun|doch|noch einmal|nochmal|danke|ahora|ya|por favor|otra vez|de nuevo|gracias|maintenant|a present|encore une fois|a nouveau|merci|s'il te plait|s'il vous plait|now|please|again|once more|after all|thanks)){0,3}"
_THEN = (r"(?:,? (?:(?:and|und|y|et) )(?:(?:fix|repair) (?:what fails|whatever fails|what is broken|it|them|the failures|the errors)|(?:tell|show) me (?:the results?|what fails|which ones (?:do not pass|fail))"
         r"|(?:korrigiere?|behebe?|repariere?|fixe?)(?: die fehler| sie|,? was (?:fehlschlagt|nicht geht))|(?:sag|zeig)e? mir(?: das ergebnis| die ergebnisse|,? was fehlschlagt|,? welche (?:nicht bestehen|fehlschlagen))"
         r"|(?:arregla|corrige) (?:lo que fall[ae]|los fallos|los errores)|(?:dime|muestrame) (?:el resultado|los resultados|lo que falla|cuales (?:no pasan|fallan))"
         r"|(?:corrige|repare) (?:ce qui echoue|les erreurs)|(?:dis|montre)-moi (?:le resultat|les resultats|ce qui echoue|lesquels (?:ne passent pas|echouent))))?")
# A short order to repair "it", before the one to run the tests.
_REPAIR = (r"(?:(?:(?:fix|correct|repair|change) (?:it|that|this|them),? and|(?:korrigiere?|behebe?|repariere?|andere?|fixe?) (?:es|sie|das|dies) und"
           r"|(?:arregla|corrige|cambia)(?:lo| eso| esto) y|(?:corrige|repare|change)(?:-l[ae]s?| ca| cela) et)(?: then| dann| luego| puis| ensuite)? )?")
_LIFT = re.compile(rf"{_LEAD}(?:{_REPAIR}{_any(_E_LIFT, _S_LIFT, _F_LIFT, _D_LIFT)}|{_E_IT}){_AFTER}{_THEN} ?(?:[.!]*|(?P<asks>\?))$")
_MAY = re.compile(r"\b(?:(?:can|could|would) you|(?:kannst|konntest) du|konn?t?en sie|puedes|podrias|peux-tu|pouvez-vous)\b")


def orders(sentence: str) -> Iterator[Said]:
    """The orders of *sentence* to run nothing."""
    text = fold(sentence)
    no_order, them, who, shown = (words.search(text) for words in (_NO_ORDER, _TESTS_BEFORE, _WHO, _TEXT))
    asks = text.rstrip().endswith("?")
    begins, modal = _POLITE.match(text).end(), _MODAL.search(text)        # pyright: ignore[reportOptionalMemberAccess]
    label, first = _LABEL.match(text), _BREAK.search(text, begins)
    work = _ASKS_WORK.match(text, begins)
    for pattern in _ORDERS:
        for found in pattern.finditer(text):
            start, order = found.start("order"), found["order"]
            groups = {k.rstrip("0123456789"): v for k, v in found.groupdict().items() if v is not None}
            if asks or no_order and no_order.start() < start or _NARROW.match(text, found.end()):
                continue
            next_part = bool(work and first and first.end() == start)
            asked = _ASKING.search(text, max(0, start - 15), start)
            if start > begins and (_TO_YOU.match(order) or _INFINITIVE.match(order) and (not asked or modal and modal.start() < start)
                                   or who and who.start() < start and not (_ONLY_YOU.match(order) and not _THAT.search(text, max(0, start - 20), start)) or _ALSO_HE.match(order) and not next_part):
                continue
            if _NO_NEED.match(order) and _PURPOSE.match(text, found.end()) or text[:1] in "-*" and _INFINITIVE.match(order):
                continue
            if groups.get("colon") and (shown and shown.start() < start or not label or label.end() < start) or groups.get("tool") and _INSTEAD.match(text, found.end()):
                continue
            if "them" in groups and not (them and them.start() < start) or "one" in groups and (
                    start - them.end() > 200 or not _WRITES.match(text, begins) or _SERVICE.match(order) or _INSTEAD.match(text, found.end()) or _OTHER.search(text, them.end(), start)):         # pyright: ignore[reportOptionalMemberAccess]
                continue
            yield Said(start, "n" not in groups, "" if "t" in groups or "n" in groups or "them" in groups else groups.get("tool", ""))


def lifts(message: str) -> bool:
    """Whether *message* asks to run the tests and says nothing else."""
    found = _LIFT.match(fold(" ".join(message.replace("`", "").split()))) if len(message) <= 200 else None
    return bool(found) and (not found["asks"] or bool(_MAY.search(found[0])))
