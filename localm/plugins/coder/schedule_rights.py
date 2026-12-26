# SPDX-License-Identifier: AGPL-3.0-or-later
"""What the words of a scheduled job's task and of the user's request say about starting programs."""

from __future__ import annotations

import re

from .languages import LINTERS, TEST_TOOLS
from .mcp_launch import _BATCH, _SCRIPTS
from .shell_guard import _INTERPRETERS

_LONGEST = 4000
# Every word a task may have that is work on files alone, in the page's four languages.
_FILE_WORDS = frozenset((
    "a again all alphabetical alphabetically an and any append are as at be below both but by content contents "
    "count current currently directory each every exist exists file filename filenames files find first folder "
    "for found from gather give has have heading headings here if in inside into is it its last line lines "
    "list listed look missing name named names new no not note number of old on once one ones only or order "
    "per please project read results same save search section shall should size sizes sort sorted still subfolder "
    "subfolders sum summarise summarize summary table text texts than that the their them then there these they this those "
    "to todo todos any day mentioned update comment comments collect compare check whether which with word words write "
    # German
    "aktuelle aktuellen erwähnte erwähnten tag aktueller alle allen aller alles alphabetisch als am an auf auflisten aufgelistet aus bitte "
    "datei dateien dateiname dateinamen das dass dem den der des die diese diesem diesen dieser ein eine einem einen einer "
    "ergänze ergänzen erste ersten es fehlende fehlenden fehlt finde finden gefundene genannte genannten gesammelt geschrieben größe größen "
    "hinzu hinzufügen ihre ihren im in ist jede jeden jeder jedes kommentar kommentare liste listen mit nach name namen "
    "neu neue neuen noch notiere notieren nur ob oder ordner ordners projekt projektordner prüfe prüfen sammeln sammle "
    "schreibe schreiben sind sollen soll sortiere sortieren steht stehen suche suchen tabelle text todo-kommentare überschriften und "
    "unterordner vergleiche vergleichen verzeichnis vom von vorhanden welche werden wird wort wörter zähle "
    "zählen zeile zeilen zu zum zusammen zusammenfassen "
    # French
    "actuel actuelle jour mentionné mentionnés ajoute ajouter alphabétique au aux avec ce ces cet cette chaque cherche chercher commentaire "
    "commentaires compare comparer compte compter contenu courant d dans de des dossier du écrire écris encore est et "
    "existe existent fichier fichiers l la le les leur leurs ligne lignes lis lire liste lister manquant manquants "
    "mot mots n nom nommé nommés noms nouveau nouveaux nouvelle ordre ou par pas pour projet qu que rassemble rassembler "
    "résume résumé résumer s se si sont sous-dossiers sur taille tailles texte tous tout toute toutes trie trier trouve trouvés un une "
    "vérifie vérifier "
    # Spanish
    "actual al día mencionado mencionados alfabéticamente alfabético añade añadir anota anotar archivo archivos busca buscar cada carpeta "
    "comentario comentarios como compara comparar comprueba comprobar con contenido cuenta contar del directorio el en encontrados "
    "escribe escribir esta este estos existe existen faltan faltantes fichero ficheros la las lee leer línea líneas lista "
    "los nombrado nombrados nombre nombres nueva nuevo nuevos o orden ordena ordenar palabra palabras para proyecto recopila reúne "
    "resume resumen si siguen sin sobre subcarpetas su sus tabla tamaño tamaños texto toda todas todo todos una uno y ya").split())
# The words around such work in a request: when it is done, and that it is to be set up.
_WHEN_WORDS = frozenset((
    "set up please day days daily hour hours hourly minute minutes week weeks weekly month months monthly weekday weekdays morning "
    "mornings noon afternoon evening evenings night nights midnight am pm clock monday tuesday wednesday thursday friday saturday sunday "
    "mondays tuesdays wednesdays thursdays fridays saturdays sundays from until job schedule "
    "uhr um täglich stunde stunden stündlich minute minuten woche wöchentlich monat monats monatlich werktags morgens mittags abends nachts "
    "morgen abend nacht montag dienstag mittwoch donnerstag freitag samstag sonntag montags dienstags mittwochs donnerstags freitags "
    "samstags sonntags richte richten bitte plane "
    "jours à heure heures h minutes semaine semaines mois matin matins midi soir soirs nuit minuit lundi mardi mercredi jeudi vendredi samedi "
    "dimanche lundis vendredis configure ça cela tâche planifie s'il plaît te vous "
    "días hora horas minutos semana semanas mes meses mañana mañanas mediodía tarde tardes noche noches medianoche lunes martes miércoles "
    "jueves viernes sábado sábados domingo domingos configura configúralo eso tarea favor").split())
_FILE_NAME = re.compile(r"(?<!\S)[\"'(`]?[\w./\\-]{0,200}\w\.\w{1,5}[\"')`]?(?=[\s.,;:!?]|$)")
_WORD = re.compile(r"[^\W\d_]+(?:-[^\W\d_]+)*")
_COMMAND_SIGNS = re.compile(r"[>|&$<=*{}]|(?<!\S)-{1,2}\w")
# Parts of words that may mean a program, the computer itself or the network.
_MAY_START = re.compile(
    r"(?i)test|lauf|lint|\b(?:free|ram|drive|call|frei|aufruf|libre|run|ran|execut|start|launch|build|compil|instal|s[ck]ript|program|command|shell|batch|git|commit|push|pull"
    r"|merg|deploy|publish|releas|format|check that|ping|curl|download|fetch|web|url|http|sites?\b|pages?\b|server|servi[cz]|back ?up"
    r"|zip|archive\b|archiv(?:e[rz]|ier)|docker|npm|pip|disk|memory|cpu|gpu|computer|process|port|database|sql|convert|imag|pictur"
    r"|video|audio|pdf|print|e?-?mail|send|notif|remind|monitor|measur|benchmark|depend|upgrad|sync|upload|version|(?:re)?boot|shut"
    r"|ausführ|ausgeführt|führ|bau|befehl|her?unter|lade|seite|netz|internet|sicher|schick|drucke|erinner|mess|platte|speicherplatz"
    r"|rechner|bild|konvertier|exécut|lanc|démarr|commande|télécharg|sauvegard|envo[iy]|imprim|rappel|mesur|disque|réseau|ordinateur"
    r"|ejecut|corre\b|correr|inici|lanz|arranc|prueb|guion|comando|descarg|sitio|página|respald|seguridad|env[ií]|recuerd|recordat"
    r"|mid[ea]|disco|ordenador)")
_OTHER_LETTERS = re.compile(r"[^\W\d_a-zA-ZÀ-ɏ]")
_SCRIPT_ENDING = "|".join(re.escape(ending) for ending in sorted({*_BATCH, *_SCRIPTS, ".exe"}))
# Words between the verb and its object with which the sentence orders something else: "run through the scripts".
_NO_OBJECT = (r"(?:of|with|about|for|on|in|over|through|into|like|by|to|and|or|that|which|whether|list|table|section|page|chapter|note|report|file"
              r"|von|mit|über|für|zu|wie|ob|und|oder|am|an|im|zum|zur|liste|tabelle|abschnitt|bericht|datei"
              r"|de|des|du|sur|avec|pour|dans|et|ou|que|tableau|section|rapport|fichier"
              r"|del|sobre|con|para|en|y|o|lista|tabla|sección|informe|archivo)")
# The programs of the languages by name, those of one word that is no short everyday one.
_TOOLS = "|".join(sorted({re.escape(name) for name in (
    "pytest", "docker", *_INTERPRETERS, *(linter.name for linter in LINTERS), *(program for tool in TEST_TOOLS for program in tool.programs))
    if len(name) > 3 and " " not in name} | {"npm"}))
_PROGRAM = (r"(?:[\"'(`]?(?:tests?|suite|scripts?|build|programs?|linter|skripte?|programme?s?|commandes?|pruebas?|comandos?"
            rf"|programas?|{_TOOLS}"
            rf"|[^\s,;:`\"']*(?:{_SCRIPT_ENDING}))(?![\w-])(?! (?:lists?|tables?|sections?|pages?|folders?|files?|names?)\b))")
# "a" stands before a program itself and before no other word: "run a check of the scripts" orders none.
_WORDS_BETWEEN = rf"(?:all of )?(?:an? |eine? |une? |una |(?:(?!{_NO_OBJECT} |an? |eine? |une? |una )[^\s.;:,`]+ ){{0,4}})"
_ARTICLE = (r"(?:(?:the|all|my|our|your|das|die|den|der|alle|mein|meine|unser|unsere|le|la|les|mon|mes|el|los|las|mi|mis)"
            r" (?:(?!\w+ing )[^\W\d_]+ )?)?")
# What follows a program that is started and not only named: "start the program description" orders none.
_WHOLE = (r"(?=[\"'`)]?(?:\s*(?:$|[.,;:!?(\n])| (?:and|und|et|y|then|in|with|mit|avec|con|again|every|at|once|now)\b| \S+\.\w))")
# When the work is to be done, before the verb.
_WHEN = (r"(?:(?:(?:every|each|jede[nrs]?|chaque|cada) (?:\d+ )?[^\W\d_]+|daily|nightly|weekly|täglich|wöchentlich"
         r"|tous les (?:jours|matins|soirs)|todos los días)(?: (?:at|um|à|a las?) \d[\d:]*(?: ?(?:[ap]m|uhr|h))?)?[,:]? )?")
# A sentence, or a part after "and", that orders to start something. "Start" counts only right before a program,
# "führe" only with its "aus".
_STARTS = re.compile(
    r"(?i)(?:^(?:[-*] )?|[.;!?\n](?![.;!?])[ \t]*(?:[-*] )?|\b(?:and|then|und|dann|et|puis|y|luego) )"
    rf"{_WHEN}(?:(?:please|then|bitte|por favor),? |(?:can|could|would) you (?:please )?)?(?:"
    rf"(?:run|execute|launch|exécuter?|ejecuta\w*|corre) (?:{_WORDS_BETWEEN}{_PROGRAM}|(?:the (?:command|script|program) )?`(?!git (?:log|status|diff)\b)[^`\n]+`)"
    rf"|(?:start|starte|lancer?|démarrer?|lanza|inicia) {_ARTICLE}{_PROGRAM}{_WHOLE}"
    rf"|führe? (?:bitte )?(?:jede[nrs]? [^\W\d_]+ )?{_ARTICLE}{_PROGRAM}[^.;:\n]{{0,60}}\baus\b"
    rf"|(?:(?!{_NO_OBJECT} )[^\W\d_]+ ){{0,3}}{_PROGRAM} (?:ausführen|starten|laufen lassen)\b)")
# Before the order in the same sentence: it is only spoken about, or it depends on something.
_SPOKEN_OF = re.compile(
    r"(?i)\b(?:how|why|whether|if|when|whenever|unless|that|which|never|not|don't|wie|warum|ob|wenn|nicht|nie|comment|pourquoi"
    r"|quand|jamais|pas|cómo|cuando|nunca|no)\b")


def only_files(task: str, others: frozenset = frozenset()) -> bool:
    """Whether every word of *task* is one of work on files alone or of *others*. File names count for nothing."""
    task = task[:_LONGEST]
    words = _WORD.findall(_FILE_NAME.sub(" ", task).casefold())
    return bool(words) and (_FILE_WORDS | others).issuperset(words) and not _COMMAND_SIGNS.search(task)


def only_regular(request: str) -> bool:
    """Whether the user's *request* asks for work on files at some times and for nothing else."""
    return len(request) <= _LONGEST and only_files(request, _WHEN_WORDS)


def plain(request: str) -> bool:
    """Whether the user's *request* has words, and none that may mean a program."""
    if not request.strip() or len(request) > _LONGEST:
        return False
    request = _FILE_NAME.sub(" ", request)
    return not (_MAY_START.search(request) or _OTHER_LETTERS.search(request)
                or _COMMAND_SIGNS.search(request))


def starts(task: str) -> bool:
    """Whether *task* orders to start tests, a script or another program."""
    task = task[:_LONGEST]
    return any(not _SPOKEN_OF.search(re.split(r"[.;!?]\s|\n", task[:found.start()])[-1]) for found in _STARTS.finditer(task))
