# SPDX-License-Identifier: AGPL-3.0-or-later
"""Scheduled jobs the coder sets up for the user.

The model asks with the ``schedule_job`` tool, and :class:`Schedules` turns the wish
into a job of the Jobs plugin. It is off until the user turns it on, on the card of a
page session or at the question of a terminal session, or on at once where the user
chose that (:mod:`.schedule_choices`). In a private session the job is kept in memory
only and saved when the user turns it on.
"""

from __future__ import annotations

import itertools
import re
import threading
from datetime import datetime
from pathlib import Path
from typing import Callable, Optional

from localm.audit import mode_writes

from localm import textfile
from . import schedule_choices, schedule_rights
from .mcp_launch import _BATCH, _SCRIPTS
from .shell_guard import _INTERPRETERS

MIN_MINUTES = 15
PER_SESSION = 5
IN_ALL = 20
MAX_NAME = 80
MAX_TASK = 4000
_MAX_MINUTES = 366 * 24 * 60

_DAYS = ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")
# A task that is a command line and not words for a coder: a program with a file or an
# option, a script by its name, or a shell command that is chained or redirected.
_COMMAND = re.compile(
    rf"(?:py|{'|'.join(map(re.escape, sorted(_INTERPRETERS)))})(?:\.exe)? (?:[-/]\w|\S+\.\w{{1,4}}\b)"
    r"|(?:npm|npx|cargo) (?:run|test|install|ci|start|build)\b|git (?:add|commit|pull|push|fetch)\b"
    r"|make(?: [\w-]+)?$|pytest(?: |$)"
    r"|\S+\.(?:bat|cmd|sh|ps1|py|exe)(?: -|$)"
    r"|(?:cd|dir|tree|echo|cat|ls|type|grep|find|findstr|python\d?|run_\w+) .*(?:&&|\|| >>? ?\S)", re.S)
# A command that sets something up with the system's own scheduler, at the start of
# the line or of one of its parts.
_SYSTEMS_SCHEDULER = re.compile(
    r"(?i)(?:^|[;&|]\s*|\bcmd(?:\.exe)? /c\s+)\W?(?:sudo )?(?:"
    r"schtasks(?:\.exe)?\b.*\s/create\b|crontab\b(?!.*\s-l\b)|Register-ScheduledTask\s+-"
    r"|(?:powershell|pwsh)\b(?!.*Get-Help).*\bRegister-ScheduledTask\s+-)")

# A command about that scheduler that sets nothing up.
_LOOKS_AT_SCHEDULER = re.compile(
    r"(?im)(?:^|[;&|(]\s*)(?:sudo )?(?:crontab|schtasks|(?:which|where|whereis|command -v) (?:cron|at)\b"
    r"|systemctl\b.*\b(?:timers?|crond?)\b|\w+-ScheduledTask)")


# The same in the text of a file, a cron line or a systemd timer included.
_SCHEDULING_FILE = re.compile(
    r"(?im)Register-ScheduledTask\b|\bschtasks(?:\.exe)?\b.*/create\b|\bcrontab\b|^OnCalendar\s*="
    r"|StartCalendarInterval|^(?=[^\n]*\*)[\d*/,-]+(?:[ \t]+[\d*/,-]+){4}[ \t]+\S")
# The system's schedulers by name, in the page's four languages.
_SCHEDULER_NAMES = re.compile(
    r"(?i)schtasks|\bcron(?:tab|jobs?|s)?\b|ScheduledTask|task scheduler|task-?planer|aufgabenplanung"
    r"|planificateur de t|programador de tareas|windows[ -](?:scheduled )?(?:tasks?|aufgaben?)\b"
    r"|regist(?:(?!regist)\w)+ (?:an? )?(?:new )?scheduled task|systemd[ -]timer|\.timer\b|OnCalendar|launchd")
# Words that say something is to happen again and again, in the same languages.
_AGAIN = re.compile(
    r"(?i)\b(?:(?:every|each) (?:\w+ )?(?:minute|hour|day|night|morning|afternoon|evening|week|month"
    r"|(?:mon|tues|wednes|thurs|fri|satur|sun|week)day)s?|on weekdays|weekdays(?= at)"
    r"|(?:daily|hourly|nightly|weekly|monthly)(?=[\"')]*(?:$|\n|[,.;:!?](?:\s|$))| (?:at|on|in|by|from|between|before|after"
    r"|the|an?|all|my|our|into|to|for|with)\b)"
    r"|jede[nrsm]? (?:\w+ )?(?:minute|stunde|tag|nacht|morgen|nachmittag|abend|woche|monat|\w+tag|mittwoch)"
    r"|alle (?:\w+ )?(?:minuten|stunden|tage|wochen|monate)|täglich|stündlich|wöchentlich|monatlich|werktags"
    r"|(?:montag|dienstag|mittwoch|donnerstag|freitag|samstag|sonnabend|sonntag)s(?= )"
    r"|(?:once|twice) (?:a|an|every|per) (?:hour|day|night|week|month)|on (?:mon|tues|wednes|thurs|fri|satur|sun)days"
    r"|(?:ein|zwei)mal (?:pro|am|in der|im|die) (?:stunde|tag|nacht|woche|monat)|une fois par (?:heure|jour|nuit|semaine|mois)"
    r"|le (?:lundi|mardi|mercredi|jeudi|vendredi|samedi|dimanche)(?: matin| soir)?(?=\s*(?:$|[.,;!?]|à |et ))|una vez (?:por|al|a la|cada) (?:hora|día|noche|semana|mes)"
    r"|los (?:lunes|martes|miércoles|jueves|viernes|sábados|domingos)(?=\s*(?:$|[.,;!?]|a |y ))"
    r"|chaque (?:minute|heure|jour|nuit|matin|soir|semaine|mois|\w+di|dimanche)"
    r"|tou(?:s|tes) les (?:\w+ )?(?:minutes|heures|jours|nuits|matins|soirs|semaines|mois|\w+dis|dimanches)"
    r"|quotidiennement|mensuellement|cada (?:\w+ )?(?:minutos?|horas?|días?|noche|mañana|tarde|semanas?|mes|meses"
    r"|lunes|martes|miércoles|jueves|viernes|sábado|domingo)"
    r"|tod[oa]s l[oa]s (?:horas|días|noches|mañanas|tardes|semanas|meses|lunes|martes|miércoles|jueves"
    r"|viernes|sábados|domingos)|diariamente|mensualmente)\b")
_SENTENCE = re.compile(r"(?<=[.!?;])(?<![ap]\.m\.)(?=\s+[^\Wa-z\d_])|:\s|\n")
# What a question about a thing starts with, apart from the ways to ask for work with the same words.
_ASKS = re.compile(
    r"(?i)\W*(?:how(?! about)|what(?! about)|which|who|where|when|do|does|did|was|were|has|have|had|should"
    r"|(?:are|will)(?! you)|is(?! it possible| there (?:a|any) (?:way|chance))"
    r"|wie(?! wäre?)|was|welche\w*|wer|wo|wann|läuft|laufen|lief|ist(?! es möglich)|sind|hat|haben|wird|werden"
    r"|passiert|muss|müssen|soll|sollen|gibt es(?! (?:eine|einen) (?:möglichkeit|weg))"
    r"|comment|quand|qui|quel\w*|qu'est-ce|y a-t-il(?! un moyen)|est-il(?! possible)"
    r"|est-ce qu(?:e |')(?!tu |vous |on |c'est possible|il est possible)"
    r"|cómo|qué|cuál\w*|quién\w*|cuándo|dónde|es(?! posible)|está|están|son|hay(?! (?:una )?(?:forma|manera))"
    r"|se(?! puede))\b")
# The same without a question mark.
_ASKS_ANYWAY = re.compile(r"(?i)\W*(?:how(?! about)|what|wie|was|comment|quel\w*|cómo|qué|cuál\w*)\b")
_WHY = (r"(?:why(?! (?:don't|not|do not)\b)|how come|warum|wieso|weshalb|pourquoi|por qué)")
_ASKS_WHY = re.compile(rf"(?i)\b{_WHY}\b|\b(?:explain|erklär\w*|expli\w+)\b.*\b(?:what|how|which|was|wie|welche\w*|ce qu\w*"
                       r"|comment|quel\w*|qué|cómo|cuál\w*)\b|\b(?:tell|show|sag\w*|zeig\w*|dis|dire|montr\w+|dime|decir\w*)\b"
                       r".*\b(?:how|wie|comment|cómo)\b")
_ENDS_WHY = re.compile(rf"(?i)\b{_WHY}\W*$")
# How much of a sentence is looked at, and how many of its times.
_LONGEST, _MOST_TIMES = 2000, 20
# A sentence that starts with one of these tells about a thing, unless it says what should be.
_TELLS = re.compile(
    r"(?i)(?:the|an?|my|our|your|this|these|those|there|it|its|i|we|they|he|she|meine?|unsere?"
    r"|diese[rs]?|es|ich|wir|er|sie|le|la|les|l|une?|mon|ma|mes|notre|nos|ce|cette|ces|il|elle|je|nous|el|los"
    r"|las|una|mis?|nuestr[oa]s?|est[ae]s?|hay|(der|die|das|eine?))\b")
_SHOULD_BE = re.compile(
    r"(?i)\b(?:should|must|ha(?:s|ve) to|needs? to|want|need|like|please|can you|could you|sollt?en?|soll|muss"
    r"|müssen|möchten?|ich (?:will|brauche|hätte)|bitte|doit|doivent|devrai\w+|veux|voudrais|aimerais|besoin|faut|plaît|deben?|quiero"
    r"|quisiera|necesito|puedes|por favor)\b")
_THING_THAT = re.compile(
    r"(?i)(?:\b(?<!sure )(?<!want )(?<!need )(?<!so )that|\bwhich|\bqui|, (?:der|die|das|welche\w*)(?!(?-i: [A-ZÄÖÜ])))\b[^,]*$")
# Somebody who has such a thing made wants what it does: "set up a job that ...", "ich brauche einen Job, der ...".
_MAKES = re.compile(
    r"(?i)(?<!n't )(?<!n’t )(?<!not )(?<!never )\b(?:set(?: up)?|create|schedule|add|make|build|give me|need|want|like"
    r"|richte\w*|erstell\w*|leg\w*|plan\w*|mach\w*|ich (?:will|brauche|möchte|hätte)"
    r"|cré\w+|ajoute\w*|planifi\w+|veux|voudrais|aimerais|besoin|il me faut"
    r"|cre[ae]\w*|añad\w+|program[ae]\w*|configur\w+|quiero|quisiera|necesito)"
    r"(?:[ '’]+(?!(?:the|this|that|these|those|my|our|your|den|dem|die|das|dies\w*|mein\w*|unser\w*|kein\w*|pas|le|la|les|l"
    r"|cet\w*|mon|ma|el|los|las|est[ae]|mi)\b)\w+){0,4}?"
    r"[ '’]+(?:job|task|reminder|check|something|aufgabe|erinnerung|prüfung|etwas|tâche|rappel|vérification"
    r"|quelque chose|tarea|trabajo|recordatorio|comprobación|algo)\b")
_CLOCK = re.compile(r"(?i)[\s,]*(?:(?:at|um|à|a las?) )?[\d:.]*\s*(?:uhr|h|[ap]\.?m\b\.?)?[\s,]*")
# A time of day in a request, in the same languages.
_HOUR = r"(?:[01]?\d|2[0-3])"
_TIME_OF_DAY = re.compile(
    rf"(?i)\b{_HOUR}(?:[:h][0-5]\d|(?:\.[0-5]\d)? ?(?:uhr|[ap]\.?m)\b"
    r"| (?:in the|de la) (?:morning|afternoon|evening|mañana|tarde|noche))"
    rf"|\bat {_HOUR}(?:\.[0-5]\d\b|\b(?![%.,:]?\d| \w+s\b))"      # not "at 3 places"
    rf"|\b(?:um|à|a las?) {_HOUR}(?:h|\.[0-5]\d\b|\b(?![%.,:]?\d))"
    r"|\b(?:at (?:noon|midnight)|mittags|um mitternacht|à (?:midi|minuit)|a (?:mediodía|medianoche))\b")
# An answer that has the user set something up, and one that says it is not needed.
_SET_UP = re.compile(
    r"(?i)\b(?:open|create|add|sets? up|configure|register|schedule|import|use|enter|öffnen?|erstellen?|legen?"
    r"|fügen?|richten?|tragen?|ouvr\w+|cré\w+|ajout\w+|configur\w+|planifi\w+|abr[ae]\w*|cre[ae]\w*|añad\w+"
    r"|agreg\w+|program[ae]\w*)\b")
_NOT = re.compile(r"(?i)\b(?:no|not|never|already|kein\w*|nicht|bereits|pas|déjà|ya)\b|n't\b")
_HINT = ("LocaLM does regular work itself. Call schedule_job with when, and with the whole task in "
         "words: a coder does it each time, so it needs no script. The user sees it here in the conversation. ")
# Words of a request or a job's task that may mean a script without naming it.
_SOME_SCRIPT = re.compile(r"(?i)s[ck]ript|guion|program|batch|脚本")
_READ_AT_MOST = 1_000_000


def _names(text: str, path: str) -> bool:
    """Whether *text* names the file *path*, with its ending."""
    return bool(re.search(rf"(?i)(?<![\w.-]){re.escape(Path(path).name)}(?![\w-]|\.\w)", text))


def _only_asks(sentence: str, before: str) -> bool:
    """Whether *sentence* is a question about a thing; *before* is its part before the time."""
    if _ASKS_WHY.search(before) or _ENDS_WHY.search(sentence):
        return True
    if sentence.rstrip("\"') \n").endswith("?"):
        return bool(_ASKS.match(sentence))
    return bool(_ASKS_ANYWAY.match(sentence)) and not _SHOULD_BE.search(sentence)


def _asks_again(request: str, at_a_time: bool = False) -> bool:
    """Whether *request* wants something done again and again, and does not only ask or tell
    about a thing that happens so ("the daily report", "the job that runs every night"). With
    *at_a_time* only where the same sentence or the part after it names a time of day."""
    parts = [part[:_LONGEST] for part in _SENTENCE.split(request)]
    for sentence, after in zip(parts, [*parts[1:], ""], strict=True):
        if at_a_time and not _TIME_OF_DAY.search(f"{sentence} {after}"):
            continue
        for again in itertools.islice(_AGAIN.finditer(sentence), _MOST_TIMES):
            before = sentence[:again.start()].strip()
            begins = before or _CLOCK.sub("", sentence[again.end():], count=1)
            tells = _TELLS.match(begins)
            # "Jeden Freitag die Liste schreiben": a German article after the time is an order.
            if not _only_asks(sentence, before) and (
                    _MAKES.search(before) or not _THING_THAT.search(before)) and (
                    not tells or _SHOULD_BE.search(sentence) or (not before and tells[1])):
                return True
    return False


def _may_mean(text: str, path: str) -> bool:
    """Whether *text* has the name of the file *path*, with or without its ending."""
    return bool(re.search(rf"(?i)(?<![\w-]){re.escape(Path(path).stem)}(?![\w-])", text))


class Refused(ValueError):
    """Why nothing was set up, in words for the model."""


def _jobs(module: str):
    """*module* of the Jobs plugin. Raises LookupError while the plugin is off."""
    from localm.plugins.lookup import plugin_api
    return plugin_api("jobs", module)


def jobs_active() -> bool:
    """Whether the Jobs plugin is installed and switched on."""
    try:
        _jobs("store")
    except LookupError:
        return False
    return True


_FORMS = ("Give 'when' like: every day at 09:00; monday, friday at 18:30; weekdays at 08:00; "
          "day 1 of every month at 07:00; every 30 minutes; every 2 hours.")
_FILLER = {"every", "each", "on", "at", "and", "the", "in"}
_DATE = re.compile(r"(?<!every )(?<!each )(?:the )?(?:day (\d{1,2})|(\d{1,2})(?:st|nd|rd|th)(?: day)?)"
                   r" (?:of|in) (?:the |every |each |a )?month\b"
                   r"|(?:monthly|(?:every|each) month) on (?:the |day |the day )(\d{1,2})(?:st|nd|rd|th)?\b")
# The hours a part of the day can mean.
_PARTS = {"morning": range(0, 12), "afternoon": range(12, 19), "evening": range(16, 24)}


def time_line(text) -> tuple:
    """``(schedule_kind, schedule)`` of a job for the words *text*, or for a cron line
    that says one of the same. Every word has to be understood; anything else raises
    :class:`Refused`."""
    low = " ".join(text.casefold().split()).strip(" .") if isinstance(text, str) else ""
    if re.fullmatch(r"[\d*/,-]+( [\d*/,-]+){3} [\d*/,a-z-]+", low):
        return _cron_line(low)
    span = re.fullmatch(r"(?:every |each )?(\d{1,6} ?)?(minute|min|hour|hr|h)s?|hourly", low)
    if span:
        return _repeat(int(span[1] or 1) * (1 if (span[2] or "").startswith("min") else 60))
    dates = [m[1] or m[2] or m[3] for m in _DATE.finditer(low)]
    low = " ".join(_DATE.sub(" ", low).split())
    clock = re.search(r"\b(\d{1,2})(?::(\d{2}))? ?(am|pm)\b|\b(\d{1,2}):(\d{2})\b|\bat (\d{1,2})$", low)
    if clock is None:
        raise Refused(_FORMS)
    hour, minute = int(clock[1] or clock[4] or clock[6]), int(clock[2] or clock[5] or 0)
    if clock[3]:
        if not 1 <= hour <= 12:
            raise Refused(_FORMS)
        hour = hour % 12 + (12 if clock[3] == "pm" else 0)
    words = set(re.split(r"[\s,&]+", low[:clock.start()] + " " + low[clock.end():])) - {""}
    part = [p for p in _PARTS if p in words]
    if part and part[0] != "morning" and not clock[3] and 1 <= hour < 12:
        hour += 12
    if hour > 23 or minute > 59 or any(hour not in _PARTS[p] for p in part):
        raise Refused(_FORMS)
    days = set()
    for word in words - _FILLER - set(_PARTS):
        weekday = [i for i, name in enumerate(_DAYS) if word in (name, name + "s", name[:3])]
        if weekday:
            days.update(weekday)
        elif word in ("weekdays", "weekday"):
            days.update(range(5))
        elif word not in ("day", "daily"):
            raise Refused(_FORMS)
    if len(dates) > 1 or (days and (dates or words & {"day", "daily"})) or (dates and (
            not 1 <= int(dates[0]) <= 31 or words & {"day", "daily"})):
        raise Refused(_FORMS)
    return _clock_line(minute, hour, int(dates[0]) if dates else None, days)


def _repeat(minutes: int) -> tuple:
    if minutes < MIN_MINUTES:
        raise Refused(f"Every {MIN_MINUTES} minutes is the most often a job can run.")
    if minutes > _MAX_MINUTES:
        raise Refused("A job runs at least once a year.")
    return "interval", minutes * 60


def _clock_line(minute: int, hour: int, date: Optional[int], days) -> tuple:
    """A cron line for one time of day; *days* are weekdays with Monday 0."""
    dow = ",".join(str((d + 1) % 7) for d in sorted(days)) if 0 < len(days) < 7 else "*"
    return "cron", f"{minute} {hour} {date or '*'} * {dow}"


def _cron_line(line: str) -> tuple:
    """The same as :func:`time_line` for a cron *line*. A step that is even over the
    hour or the day stays a cron line, so its runs keep to the clock."""
    minute, hour, dom, month, dow = line.split()
    names = {name[:3]: str((i + 1) % 7) for i, name in enumerate(_DAYS)}
    dow = re.sub(r"[a-z]{3}", lambda m: names.get(m[0], "x"), dow)
    try:
        sets = _jobs("scheduler").parse_cron(f"{minute} {hour} {dom} {month} {dow}")
    except ValueError as e:
        raise Refused(_FORMS) from e
    step = re.fullmatch(r"\*/(\d+) \*|0 \*(?:/(\d+))?", f"{minute} {hour}")
    if step and (dom, month, dow) == ("*", "*", "*") and len(sets[1]) > 1:
        each, whole = (int(step[1]), 60) if step[1] else (int(step[2] or 1), 24)
        if step[1]:
            _repeat(each)
        if whole % each:
            raise Refused(_FORMS)
        return "cron", f"{minute} {hour} * * *"
    if (len(sets[0]), len(sets[1]), month) != (1, 1, "*") or dom != "*" and (
            len(sets[2]) != 1 or dow != "*"):
        raise Refused(_FORMS)
    return _clock_line(min(sets[0]), min(sets[1]), None if dom == "*" else min(sets[2]),
                       {(d + 6) % 7 for d in sets[4]})


def _line(times) -> Optional[tuple]:
    """:func:`time_line`, None for a time no job can have."""
    try:
        return time_line(times)
    except Refused:
        return None


def first_run(job) -> str:
    """When *job*, which is on, runs next: "today, Friday, at 09:00"."""
    at = _jobs("scheduler").next_run(job)
    if at is None:
        return "at the next of these times"
    day = datetime.fromtimestamp(at)
    near = {0: "today", 1: "tomorrow"}.get((day.date() - datetime.now().date()).days, f"{day:%Y-%m-%d}")
    return f"{near}, {_DAYS[day.weekday()].capitalize()}, at {day:%H:%M}"


def when(job) -> dict:
    """The times of *job* for a card (the Jobs plugin's ``time_of``)."""
    return _jobs("scheduler").time_of(job)


def when_text(when: dict) -> str:
    """:func:`when`'s answer as a sentence."""
    return _jobs("scheduler").time_text(when)


def _paid_by(job) -> Optional[str]:
    """The company whose model reviews *job*'s changes for money, or None."""
    from localm.config import load_config

    from .providers import PROVIDERS
    runner = _jobs("runner")
    if (runner.reviewer_key_source(job) is None
            or not mode_writes(runner.coder_mode(job, Path(job.cwd)))):
        return None
    return PROVIDERS[str(load_config().get("coder_reviewer")).strip().lower()].label


def needs_programs(job) -> bool:
    """Whether the task of *job* orders to start a program and the job may run none."""
    return not job.allow_shell and schedule_rights.starts(job.prompt)


def rights(job) -> dict:
    """What *job*, a job of the coder, may do when it runs: ``programs``, whether it may start
    programs (it was given the right, and the key it belongs to still has it), and ``asks``, the
    tools for programs before which its project asks and which it therefore cannot use, all
    of them when the project's settings cannot be read. Changes nothing."""
    from .data_guard import project_path
    from .demands import code_tools, project_demands
    if not job.allow_shell or not _jobs("runner").shell_authorized(job)[0]:
        return {"programs": False, "asks": []}
    tools = code_tools()
    try:
        if not _jobs("store").cwd_unc_error(job.cwd):
            tools &= project_demands(project_path(Path(job.cwd or ".").expanduser())).always_confirm
    except (OSError, RuntimeError, ValueError) as e:
        from localm.debuglog import logger
        logger.debug("jobs: the project settings of job %s could not be read: %r", job.id, e)
    return {"programs": True, "asks": sorted(tools)}


def rights_text(may: dict) -> str:
    """:func:`rights`'s answer as a sentence for the terminal."""
    if not may["programs"]:
        return "Only reads and changes files in its folder."
    if not may["asks"]:
        return "Can run programs."
    return (f"Can run programs, but not {', '.join(may['asks'])}: this project asks first, "
            "and in a job nobody answers.")


def facts(job, stored: bool) -> dict:
    """What the card and the terminal say about *job*. *stored* False: it is only in
    the memory of its session."""
    import time

    store = _jobs("store")
    running = store.claim_is_live(job.claim)
    return {
        "id": job.id, "name": job.name, "task": job.prompt, "folder": job.cwd,
        "scope": job.scope, **rights(job), "when": when(job),
        "needs_programs": needs_programs(job),
        "utc_offset": _jobs("scheduler").utc_offset(),
        "paid": _paid_by(job), "private": not mode_writes(job.session_mode),
        "stored": stored, "on": job.enabled, "ran_at": store.ran_at(job),
        "next_run": _jobs("scheduler").next_run(job) if job.enabled else None,
        "running": max(0, int(time.time() - ((job.claim or {}).get("at") or time.time())))
        if running else None,
    }


def _store():
    return _jobs("store").JobStore()


def _same(a, b, rights: bool = True) -> bool:
    """Whether two jobs do the same at the same times, with *rights* also with the
    same rights."""
    return _jobs("store").same_work(a, b) and (
        not rights or (a.allow_shell, a.allow_web, a.scope)
                       == (b.allow_shell, b.allow_web, b.scope))


class Schedules:
    """The jobs one coder session set up. *owner* is the hash of the key the session
    belongs to, None for the owner. *show* is called with each job that needs the
    user's answer; without it they collect in ``to_ask``. Threads may share one
    object."""

    def __init__(self, owner: Optional[str] = None,
                 show: Optional[Callable] = None) -> None:
        self.owner = owner
        self.to_ask: list = []
        self.show = show or self.to_ask.append
        self._made: list[str] = []
        self.set_up: list[str] = []
        self._may_start = False         # a job set up here may run programs
        self.new_task("")
        self._unsaved: dict = {}
        self._decided: dict = {}       # what was decided for each job, for its card
        self._lock = threading.RLock()

    def propose(self, agent, name, task, times, programs=False) -> tuple:
        """Set up a job for *agent*'s folder at *times* (:func:`time_line`), off or as the user chose
        (:meth:`_decide`). Returns ``(job, new)``; *new*
        is False when the same job was there already. Raises :class:`Refused`."""
        if agent.dry_run or agent.patch_mode:
            raise Refused("This session changes nothing itself, so nothing is scheduled.")
        if not jobs_active():
            raise Refused("The Jobs plugin is switched off, so nothing can be scheduled.")
        jobs = _jobs("store")
        name, task = " ".join(_text(name).split()), _text(task)
        if not 0 < len(name) <= MAX_NAME:
            raise Refused(f"Give the job a short name, at most {MAX_NAME} characters.")
        if not 0 < len(task) <= MAX_TASK:
            raise Refused(f"Say what the job should do each time, in at most {MAX_TASK} "
                          "characters.")
        if not isinstance(programs, bool):
            raise Refused("'programs' is true or false.")
        if programs and "run_shell" in agent.disabled_tools:
            raise Refused("This session may not run programs, so its jobs may not either.")
        if not programs and _COMMAND.match(task):
            raise Refused("This task runs a program, so set 'programs' to true, or say in "
                          "words what to do.")
        kind, schedule = time_line(times)
        if jobs.cwd_unc_error(str(agent.cwd)):
            raise Refused("A job cannot work in a folder with a network address.")
        job = jobs.Job(name=name, prompt=task, schedule_kind=kind, schedule=schedule,
                  task_kind="coder", cwd=str(Path(agent.cwd).resolve()), scope=agent.scope,
                  allow_shell=programs, enabled=False, owner=self.owner,
                  by_coder=True, waiting="new", session_mode=agent.mode.value)
        with self._lock:
            try:
                decided = self._decide(agent, job)
                job.enabled = decided["started"]
                if not mode_writes(agent.mode):
                    saved = self._check(job, _store().list()) or job
                    if saved is job:
                        self._unsaved[job.id] = job
                else:
                    saved = _store().add(job, lambda jobs: self._check(job, jobs))
            except (OSError, TimeoutError, RuntimeError) as e:
                raise Refused(f"The job was not saved: {e}") from e
            if saved.by_coder and saved.id not in self._made:
                self._made.append(saved.id)
            if saved is job:
                self._decided[job.id] = decided
                self._remove_replaced(job)
            self.set_up.append(task)
            self._may_start |= programs
        if saved.id in self._made:
            self.show(saved)
        return saved, saved is job

    def _decide(self, agent, job) -> dict:
        """Whether *job* is turned on without asking (``started``), and ``why`` it waits
        although the user chose otherwise. One that needs programs and may run none waits."""
        decided = schedule_choices.Decision(False)
        if (self.owner is None and mode_writes(agent.mode) and not needs_programs(job)
                and not self._on_with_other_rights(job)):
            decided = schedule_choices.decide(
                job.cwd, risky=job.allow_shell or _paid_by(job) is not None,
                outside=getattr(agent, "_read_outside", True))
        return {"started": decided.starts, "why": decided.why}

    def _on_with_other_rights(self, job) -> list:
        return [j for j in _store().list() if j.enabled and j.id != job.id and _same(job, j, rights=False)]

    def fill(self, call: dict) -> tuple:
        """*call* with what it leaves out *taken* from the call before it for the same job that set nothing
        up, and both times when they differ, which is asked about once: ``(call, taken, times)``."""
        before = self.asked or {}
        given = [key for key in ("name", "task") if call[key] is not None]
        if given and not any(call[key] == before.get(key) for key in given):
            before = {}
        taken = [key for key, value in call.items() if value is None and before.get(key) is not None]
        call = {**call, **{key: before[key] for key in taken}}
        first, times = before.get("when") if _line(before.get("when")) else None, None
        if first and call["programs"] is not None and _line(call["when"]) not in (None, _line(first)):
            times, first = (first, call["when"]), None
            call = {**call, "when": None}
        self.asked = {**call, "when": first or call["when"]}
        return call, taken, times

    def rights(self, task, programs) -> tuple:
        """``(programs, note)`` for a job with *task*. What the model says counts, with one question back at the
        most in a task (:mod:`.schedule_rights`): *note* "words" where the request asks for no program and the
        task is not plain work on files, "starts" for a task that orders one without the right to, both with
        None. A task of work on files alone gets no right to programs the first time it is given (*note*
        "files")."""
        task = _text(task)
        key = " ".join(task.casefold().split())
        if not task or programs not in (None, True, False) or key in self._judged:
            return programs, ""
        ask = ""
        if schedule_rights.plain(self._request) and programs is not False:
            if schedule_rights.only_files(task):
                self._judged.add(key)
                self.asked = {**(self.asked or {}), "programs": False}
                return False, "files"
            ask = "words"
        elif programs is False and schedule_rights.starts(task):
            ask = "starts"
        if not ask or "asked" in self._judged:
            return programs, ""
        self._judged.add("asked")
        self.asked = {**(self.asked or {}), "programs": None}
        return None, ask

    def _check(self, job, jobs: list):
        """The job that is *job* already, or None. One of another session or of the user that needs programs and may
        run none is not: the card of *job* offers the right, and *job* takes its place when it is turned on. Raises :class:`Refused` at a limit."""
        everything = [*jobs, *self._unsaved.values()]
        for other in everything:
            if _same(job, other) and (other.id in self._made or not needs_programs(other)):
                return other
        gone = {j.id for j in self._replaced(job, jobs)}
        if sum(1 for j in everything if j.id in self._made and j.id not in gone) >= PER_SESSION:
            raise Refused(f"This session has set up {PER_SESSION} jobs already. "
                          "Ask the user before you plan more.")
        if sum(1 for j in jobs if j.by_coder and (j.enabled or j.waiting)
               and j.id not in gone) >= IN_ALL:
            raise Refused(f"{IN_ALL} jobs set up by the coder are on or waiting. "
                          "The user removes some on the Jobs page first.")
        return None

    def _replaced(self, job, jobs: list) -> list:
        """The jobs of this session that *job* takes the place of: the same with other
        rights, never turned on."""
        return [j for j in [*jobs, *self._unsaved.values()]
                if j.id in self._made and j.id != job.id and j.waiting
                and _same(job, j, rights=False)]

    def _remove_replaced(self, job) -> None:
        try:
            for old in self._replaced(job, _store().list()):
                self.remove(old.id)
        except (OSError, RuntimeError) as e:
            from localm.debuglog import logger
            logger.warning("coder: a scheduled job that was replaced could not be "
                           "removed: %s", e)

    def new_task(self, request: str, created=()) -> None:
        """A task with the user's words *request* begins; *created* are the files the
        session created before it. *asked* is the last call that set nothing up (:meth:`fill`)."""
        self._told, self.asked, self._judged, self.said_more = set(), None, set(), False
        self._stopped, self._passed = "", ""
        self._request, self._before = request or "", frozenset(created)
        self._set_up_before = len(self.set_up)

    def _hint(self, sign: str, found) -> Optional[str]:
        """The hint to use schedule_job, once in a task for each *sign* and never when the user
        named the system's scheduler."""
        if sign in self._told or not found or _SCHEDULER_NAMES.search(self._request):
            return None
        self._told.add(sign)
        return _HINT

    def _wished(self) -> bool:
        """Whether this task asks for something regular and has no job yet."""
        return _asks_again(self._request) and len(self.set_up) == self._set_up_before

    def instead_of(self, command) -> Optional[str]:
        """What the model reads before *command* sets something up with the system's own
        scheduler, or None. The same command given again runs the ordinary way."""
        if not isinstance(command, str):
            return None
        hint = self._hint("command", _SYSTEMS_SCHEDULER.search(command))
        if hint:
            self._stopped += command + "\n"
        else:
            self._passed += command + "\n"
        return hint and ("Not run yet: " + hint + "Only if the user asked for the system's own "
                         "scheduler, run this command again.")

    def ran(self, command) -> None:
        """*command* ran: after one that uses the system's scheduler this task wants no job any more."""
        if _SYSTEMS_SCHEDULER.search(str(command)) and not re.search(r"/\?|\s--?h(?:elp)?\b", str(command)):
            self._set_up_before = -1

    def beside_file(self, text: str) -> Optional[str]:
        """What the model reads after it wrote *text*, which sets something up with the
        system's own scheduler, into a file, or None."""
        hint = self._hint("file", self._wished() and _SCHEDULING_FILE.search(text))
        return hint and ("[hint] The file is written. " + hint + "Only if the user asked for the "
                         "system's own scheduler, go on as you were.")

    def after_answer(self, text: str, asks: bool = False) -> Optional[str]:
        """What the model reads after an answer while the regular work asked for has no job, or None. It
        needs a sign that the model turned to the system's scheduler, or a time of day in the request
        and an answer that *asks* the user nothing. Only without such a sign it names a way to decline."""
        if self._wished() and any(_SCHEDULER_NAMES.search(part) and _SET_UP.search(part) and not _NOT.search(part)
                                  for part in _SENTENCE.split(text)):
            self._told.add("sent away")
        hint = self._hint("answer", self._wished() and (self._told or (not asks and _asks_again(self._request, True))))
        if self._told - {"answer"} or _LOOKS_AT_SCHEDULER.search(self._passed):
            return hint and ("[not scheduled] The user's request stands and nothing is set up yet. " + hint + "Do it now. "
                             "If a command was refused, that only means that it is not done that way.")
        return hint and ("[not scheduled] Nothing is set up yet. " + hint + "Only if the user wants no such job, "
                         "begin your reply with [no tool needed] and give your answer again.")

    def missing(self) -> str:
        """What the regular work asked for lacks after the hint at the answer: "other" is no job because the
        model turned to the system's scheduler, "none" is no job at all, and "" is nothing."""
        return "" if "answer" not in self._told or not self._wished() else "other" if len(self._told) > 1 else "none"

    def leftovers(self, agent) -> list[str]:
        """The scripts this task created that the job it set up does not need. None when the user asked for
        anything else too or said more during the task, no job was set up, or a command used the system's scheduler."""
        if self.said_more or not 0 <= self._set_up_before < len(self.set_up) or not schedule_rights.only_regular(self._request):
            return []
        return self.not_needed(agent, every=True)

    def not_needed(self, agent, every: bool = False) -> list[str]:
        """The scripts this task created only for the system's own scheduler, now that a
        job does the work: those that set something up with it and those they or a stopped
        command start. A script that the request, a job or another file of the session names
        is not among them, and there are none at all when that cannot be told: one of them is
        too large or unreadable, a command that uses the scheduler ran, or a script is asked
        for without its name. With *every* it is any script the task created."""
        jobs = "\n".join(self.set_up)
        if _SCHEDULER_NAMES.search(self._request) or _SOME_SCRIPT.search(
                f"{self._request}\n{jobs}"):
            return []
        texts = {}
        for file in agent.changed_files():
            if file["exists"] and not file.get("captured"):
                path = Path(agent.cwd) / file["path"]
                try:
                    if path.stat().st_size > _READ_AT_MOST:
                        return []
                    texts[file["path"]] = textfile.read_text(path)
                except OSError:
                    return []
        mine = {p for p in agent._created_files()
                if p in texts and p not in self._before and p.lower().endswith((*_BATCH, *_SCRIPTS))}
        found = {p for p in mine if _SCHEDULING_FILE.search(texts[p])}
        if _SYSTEMS_SCHEDULER.search(self._passed) or found and any(
                _may_mean(self._passed, p) for p in (mine if every else found)):
            return []
        if every:
            found = set(mine)
        found |= {p for p in mine if _names(self._stopped, p)}
        while more := {p for p in mine - found if any(_names(texts[f], p) for f in found)}:
            found |= more
        # A name that is an ordinary word counts there only when a job could start the script.
        said = f"{self._request}\n{jobs}"
        found = {p for p in found if not _names(said, p) and not (
            _may_mean(said, p) and (self._may_start or not Path(p).stem.isalpha()))}
        while needed := {p for p in found if any(
                _may_mean(text, p) for f, text in texts.items() if f not in found)}:
            found -= needed
        return sorted(found)

    def get(self, job_id: str) -> Optional[dict]:
        """:func:`facts` of a job of this session, or None when it is gone."""
        with self._lock:
            unsaved = self._unsaved.get(job_id)
            job = unsaved or (_store().get(job_id) if job_id in self._made else None)
        if job is None:
            return None
        said = self._decided.get(job_id) or {"started": False, "why": None}
        may_choose = self.owner is None and mode_writes(job.session_mode)
        same = [] if job.enabled else self._on_with_other_rights(job)
        return {**facts(job, stored=unsaved is None), **said, "replaces": same[0].name if same else None,
                "answer": schedule_choices.answer(job.cwd) if may_choose else None}

    def allow_programs(self, job_id: str) -> Optional[dict]:
        """Give a job of this session the right to run programs, as the user chose. It stays on or off as it is.
        Returns :meth:`get`'s answer and raises what the store raises. The caller checks that the user may."""
        with self._lock:
            job = self._unsaved.get(job_id)
            if job is not None:
                job.allow_shell = True
            elif job_id not in self._made:
                return None
            else:
                try:
                    _store().update(job_id, allow_shell=True)
                except KeyError:
                    return None
            self._may_start = True
        return self.get(job_id)

    def turn(self, job_id: str, on: bool) -> Optional[dict]:
        """Turn a job of this session on or off, saving it first when it is only in
        memory. Returns :meth:`get`'s answer. Raises :class:`Refused` when the same job
        was saved meanwhile, and what the store raises when it cannot be written."""
        with self._lock:
            job = self._unsaved.get(job_id)
            if job is None:
                if job_id not in self._made:
                    return None
                try:
                    _store().update(job_id, enabled=on)
                except KeyError:
                    return None
            elif on:
                from dataclasses import replace

                def check(jobs):
                    if any(_same(job, j) for j in jobs):
                        raise Refused("The same job is on the Jobs page already.")

                _store().add(replace(job, enabled=True), check)
                del self._unsaved[job_id]
            self._decided.pop(job_id, None)
        return self.get(job_id)

    def remove(self, job_id: str) -> None:
        """Remove a job of this session; one that is gone already is no error."""
        with self._lock:
            if self._unsaved.pop(job_id, None) is None and job_id in self._made:
                _store().remove(job_id)

    def unsaved(self) -> bool:
        """Whether a job of this session waits for an answer and is in memory only."""
        with self._lock:
            return bool(self._unsaved)

    def forget(self) -> None:
        """The session ended: drop what is only in memory."""
        with self._lock:
            self._unsaved.clear()


def _text(value) -> str:
    """*value* without control characters and outer blanks, "" when it is no text."""
    from localm.console import strip_controls
    return strip_controls(value).strip() if isinstance(value, str) else ""
