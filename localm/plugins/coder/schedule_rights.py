# SPDX-License-Identifier: AGPL-3.0-or-later
"""Whether the task of a scheduled job has to start programs, told from its words."""

from __future__ import annotations

import re
from typing import Optional

# Words, in the page's four languages, that ask for a program to be started.
_WHAT = (r"(?:unit )?(?:tests?|test suite|suite|scripts?|build|programs?|commands?|linter|skripte?|programme?|befehle?"
         r"|commandes?|pruebas?|comandos?|programas?)\b|\S+\.(?:sh|bat|cmd|ps1|py|js|exe)\b")
_STARTS = re.compile(
    rf"(?i)\b(?:run|execute|start|launch|starte|führe?|lancer?|exécuter?|démarrer?|ejecuta\w*|corre|lanza|inicia)\b[^.;:\n]{{0,40}}?(?<![\w.])(?:{_WHAT})"
    rf"|(?<![\w.])(?:{_WHAT})[^.;:\n]{{0,40}}?\b(?:ausführen|ausgeführt|laufen lassen|starten)\b")
_NEVER = re.compile(r"(?i)\b(?:no|not|never|without|kein\w*|nicht|nie|ohne|pas|jamais|sans|nunca|sin)\b|n['’]t\b")
# Words of work that may need a program or the network: with one of them the task alone does not tell.
_MAY_START = re.compile(
    r"(?i)[>|&$`]|(?<!\w)-{1,2}\w|\b(?:run|ran|execut|start|launch|test|build|compil|instal|s[ck]ript|program|command|shell|batch|git|commit|push|pull"
    r"|merg|deploy|publish|releas|format|lint|ping|curl|download|fetch|web|url|http|sites?\b|pages?\b|server|servi[cz]|back ?up"
    r"|zip|archive\b|archiv(?:e[rz]|ier)|docker|npm|pip|disk|memory|cpu|process|port|database|sql|convert|imag|pictur|video|audio"
    r"|pdf|print|e?-?mail|send|notif|remind|monitor|measur|benchmark|depend|upgrad|sync|upload|(?:re)?boot|shut|clean|tidy|delet|remov"
    r"|ausführ|ausgeführt|führ|lauf|bau|befehl|her?unter|lade|seite|netz|internet|sicher|schick|drucke|erinner|mess|platte|speicherplatz"
    r"|bild|konvertier|lösch|(?:auf)?räum|aktualisier\w* (?:die )?(?:abhängig|paket)"
    r"|exécut|lanc|démarr|commande|télécharg|sauvegard|envo[iy]|imprim|rappel|mesur|disque|supprim|nettoy|réseau"
    r"|ejecut|corre\b|correr|inici|lanz|arranc|prueb|guion|comando|descarg|sitio|página|respald|seguridad|env[ií]|recuerd|recordat|mid[ea]"
    r"|disco|borr|elimin|limpi|\brama)")
_FILE_WORK = re.compile(
    r"(?i)\b(?:list|writ|read|collect|gather|count|summar|not(?:e|ing)\b|compar|sort|check|look|search|find|append|add\b"
    r"|schreib|geschrieben|sammel|gesammelt|zähl|lies|lese|zusammen|notier|vergleich|prüf|such|ergänz|auflist|aufgelistet"
    r"|écri|lis|rassembl|compt|résum|vérifi|cherch|ajout|escrib|lee\b|leer|recop|reún|cuent|resum|anot|comprueb|busc|añad)")
_FILE_NAME = re.compile(r"\S*\w\.\w{1,5}\b")
_OTHER_LETTERS = re.compile(r"[^\W\d_a-zA-ZÀ-ɏ]")


def needs_programs(task: str, request: str = "") -> Optional[bool]:
    """True when *task* says that it starts tests, a script or another program; False when it and the
    user's *request* speak of work on files only; None when the words do not tell."""
    if any(not _NEVER.search(task[max(0, m.start() - 20):m.end()]) for m in _STARTS.finditer(task)):
        return True
    both = f"{task}\n{request}"
    if _MAY_START.search(both) or _OTHER_LETTERS.search(both) or not _FILE_WORK.search(_FILE_NAME.sub(" ", task)):
        return None
    return False
