# SPDX-License-Identifier: AGPL-3.0-or-later
"""The background shell jobs of one run: what the model is told about them, the
question to the user, and what happens to them when the run ends.

A run's jobs are found through its job host (:func:`.jobctl.host_of`: this
process, or the localm server that holds a CLI run's jobs) plus, for a CLI run,
the jobs it had to keep in its own process.

- :func:`port_notes`: one note per job whose ports or lifetime changed since the
  last note, for the next turn boundary.
- :func:`record_entries`: the running jobs for the session record.
- :func:`questions`: the jobs to ask the user about now (a counted port, the
  choice for the folder is ``ask``, not kept, not asked before).
- :func:`answer`: apply the user's answer, for this job, this session or this
  project.
- :func:`finish`: end the run: ask what is left to ask (when someone can
  answer), apply the choice to every other job, release the run, and return
  one line per job saying what became of it.
"""

from __future__ import annotations

from typing import Callable, Optional

from .job_choices import choice_for, set_project_choice

ANSWERS = ("keep", "with_run", "stop")


def _hosts(agent):
    """The hosts that may hold jobs of *agent*'s run: its own host (a server
    only once the run started a job there) and this process."""
    from .jobctl import host_of, local_jobs
    host = host_of(agent)
    if host is local_jobs:
        return [local_jobs]
    holds = getattr(host, "holds", None)
    if callable(holds) and not holds(getattr(agent, "job_owner", None)):
        return [local_jobs]
    return [host, local_jobs]


def run_jobs(agent) -> tuple[list[dict], Optional[str]]:
    """``(jobs, problem)``: the shell jobs of *agent*'s run (records of
    :func:`.jobctl.describe`), oldest first, each with ``_host``; *problem*
    says why the server's jobs could not be listed, else None."""
    owner = getattr(agent, "job_owner", None)
    found: list[dict] = []
    problem = None
    seen = set()
    for host in _hosts(agent):
        try:
            jobs = host.list(owner)
        except Exception as e:                              # noqa: BLE001
            problem = str(getattr(e, "reason", e))
            continue
        for rec in jobs:
            if rec.get("id") in seen:
                continue
            seen.add(rec.get("id"))
            found.append({**rec, "_host": host})
    found.sort(key=lambda r: r.get("started_at") or 0.0)
    return found, problem


def _urls(rec: dict) -> list[str]:
    return [str(p.get("url")) for p in rec.get("ports") or [] if isinstance(p, dict)]


def _label(rec: dict, width: int = 60) -> str:
    return str(rec.get("label") or "")[:width]


def lifetime_text(rec: dict, agent=None) -> str:
    """What becomes of the running job *rec* of *agent*'s run, in words for the
    model: kept; stops with the run (the job cannot outlive the run, or the
    run is unattended, ``agent.job_questions`` False, and keep is not chosen);
    or stops unless the user keeps it."""
    from .tools.shell import KEPT_STOP_HINT
    if rec.get("disposition") == "keep":
        return f"kept running by the user's choice; {KEPT_STOP_HINT}"
    if agent is not None and "_host" in rec and not _host_keeps(agent, rec["_host"]):
        return "stops when this run ends; it cannot be kept"
    if agent is not None and getattr(agent, "job_questions", None) is False:
        return "stops when this run ends (nobody can be asked to keep it)"
    return "stops when this run ends unless the user keeps it"


def port_notes(agent) -> list[str]:
    """Notes for the model about this run's running jobs whose ports or
    lifetime changed since the last call, and one note when the server that
    holds the jobs stops answering. Never raises."""
    try:
        jobs, problem = run_jobs(agent)
    except Exception as e:                                  # noqa: BLE001
        from localm.debuglog import logger
        logger.warning("coder: the background jobs of this run could not be "
                       "read for the model's notes: %r", e)
        return []
    seen: dict = agent.__dict__.setdefault("_job_notes_seen", {})
    notes: list[str] = []
    if problem and not agent.__dict__.get("_job_notes_problem"):
        notes.append(f"The background jobs of this run could not be read: {problem}. "
                     "If the localm server stopped, its jobs stopped with it; "
                     "check_shell_job says what is left.")
    agent.__dict__["_job_notes_problem"] = bool(problem)
    answered = agent.__dict__.pop("_job_answer_notes", [])
    notes.extend(f"The user answered about a background job: {a}" for a in answered)
    for rec in jobs:
        if rec.get("state") != "running":
            continue
        urls = _urls(rec)
        key = (tuple(urls), rec.get("disposition"))
        before = seen.get(rec.get("id"))
        seen[rec.get("id")] = key
        if not urls or before == key:
            continue
        notes.append(f"{rec.get('id')} ({_label(rec)}) is listening on "
                     f"{', '.join(urls)}; it {lifetime_text(rec, agent)}. Use this "
                     "address and do not start a second copy of it.")
    return notes


def record_entries(agent) -> list[str]:
    """``id (command, url, lifetime)`` of each running job of this run, for the
    session record. Empty when none runs or none can be read."""
    try:
        jobs, _problem = run_jobs(agent)
    except Exception as e:                                  # noqa: BLE001
        from localm.debuglog import logger
        logger.debug("running background jobs not listed: %r", e)   # The record then omits the jobs line; nothing else depends on it.
        return []
    out = []
    for rec in jobs:
        if rec.get("state") != "running":
            continue
        where = ", ".join(_urls(rec))
        parts = [_label(rec), *([where] if where else []), lifetime_text(rec, agent)]
        out.append(f"{rec.get('id')} ({', '.join(parts)})")
    return out


def questions(agent) -> list[dict]:
    """The running jobs of this run to ask the user about now: a counted port,
    not kept, not asked before, and ``ask`` for the folder. Never raises."""
    try:
        jobs, _problem = run_jobs(agent)
    except Exception:                                       # noqa: BLE001
        return []
    asked: set = agent.__dict__.setdefault("_jobs_asked", set())
    out = []
    for rec in jobs:
        if (rec.get("state") != "running" or not _urls(rec)
                or rec.get("disposition") == "keep" or rec.get("id") in asked):
            continue
        if not _host_keeps(agent, rec.get("_host")):
            continue
        choice, _level = choice_for(rec.get("cwd") or agent.cwd,
                                    getattr(agent, "job_choice", None))
        if choice == "ask":
            out.append(rec)
    return out


def _host_keeps(agent, host) -> bool:
    """Whether a job held by *host* can outlive the run: one the localm server
    holds can (a remote host, or this process when it is the server); one a CLI
    run keeps in its own process cannot."""
    from .jobctl import host_of
    if getattr(host, "remote", False):
        return bool(getattr(host, "keeps", True))
    return host is not None and host_of(agent) is host and getattr(host, "keeps", True)


def answer(agent, rec: dict, choice: str, scope: str = "job") -> str:
    """Apply the user's *choice* for the job *rec*: ``keep`` (until the localm
    server stops), ``with_run`` (stop when the run ends) or ``stop`` (now).
    *scope* ``session`` also sets the run's own choice and ``project`` the
    project's (``keep`` or ``stop``). Returns what was done, in words. Raises
    ValueError for a choice or scope that is not one, and passes on what the
    host raises."""
    if choice not in ANSWERS:
        raise ValueError(f"choice must be one of {', '.join(ANSWERS)}")
    if scope not in ("job", "session", "project"):
        raise ValueError("scope must be job, session or project")
    agent.__dict__.setdefault("_jobs_asked", set()).add(rec.get("id"))
    host = rec["_host"]
    setting = "keep" if choice == "keep" else "stop"
    done = ""
    if scope == "session":
        agent.job_choice = setting
        done = f" From now on this session {_setting_words(setting)}."
    elif scope == "project":
        try:
            set_project_choice(rec.get("cwd") or agent.cwd, setting)
            done = f" From now on this project {_setting_words(setting)}."
        except (OSError, ValueError) as e:
            done = f" The choice for this project could not be saved: {e}."
    if choice == "stop":
        job = host.get(rec["id"])
        outcome = host.stop(job) if job is not None else "already gone"
        from .jobctl import log_stopped
        log_stopped([(rec["id"], outcome)], "the user stopped it")
        return f"{rec['id']} stopped: {outcome}.{done}"
    host.set_disposition(rec["id"], choice)
    if choice == "keep":
        from .tools.shell import KEPT_STOP_HINT
        return f"{rec['id']} kept running; {KEPT_STOP_HINT}.{done}"
    return f"{rec['id']} stops when this run ends.{done}"


def _setting_words(setting: str) -> str:
    return ("keeps its background jobs running until the localm server stops"
            if setting == "keep" else "stops its background jobs with the run")


AskFn = Callable[[dict], Optional[tuple[str, str]]]


def ask_now(agent, ask: AskFn) -> list[str]:
    """Ask the user about every job :func:`questions` names, with *ask*
    (``ask(job record)`` returns ``(choice, scope)``, or None for the default:
    stop when the run ends). Returns what was done for each. A failure to apply
    an answer is returned as that job's line."""
    lines = []
    for rec in questions(agent):
        picked = ask(rec) or ("with_run", "job")
        try:
            lines.append(answer(agent, rec, *picked))
        except Exception as e:                              # noqa: BLE001
            lines.append(f"{rec.get('id')}: the answer could not be applied: {e}")
    agent.__dict__.setdefault("_job_answer_notes", []).extend(lines)
    return lines


def finish(agent, *, ask: Optional[AskFn] = None) -> list[str]:
    """End *agent*'s run for its background shell jobs. With *ask* (someone
    can answer) the open questions are asked first; without it a job whose
    folder's choice is ``ask`` stops with the run, and the line says nobody
    could be asked. A ``keep`` choice keeps a job that is not kept yet. Then the
    run is released: every job that is not kept stops. Returns one line per job
    that was running, saying what became of it, plus one line when the server
    could not be reached. Never raises."""
    from .jobctl import log_stopped
    from .tools.shell import KEPT_STOP_HINT
    lines: list[str] = []
    try:
        if ask is not None:
            ask_now(agent, ask)
        jobs, problem = run_jobs(agent)
    except Exception as e:                                  # noqa: BLE001
        jobs, problem = [], str(e)
    unasked: set = set()
    bound: dict = {}
    asked = agent.__dict__.get("_jobs_asked", ())
    for rec in jobs:
        if rec.get("state") != "running" or rec.get("disposition") == "keep":
            continue
        if not _host_keeps(agent, rec.get("_host")):
            bound[rec.get("id")] = getattr(rec.get("_host"), "why", None)
            continue
        if rec.get("id") in asked:
            continue
        choice, _level = choice_for(rec.get("cwd") or agent.cwd,
                                    getattr(agent, "job_choice", None))
        if choice == "keep":
            try:
                rec["_host"].set_disposition(rec["id"], "keep")
                rec["disposition"] = "keep"
            except Exception as e:                          # noqa: BLE001
                lines.append(f"{rec['id']} could not be kept: {e}")
        elif choice == "ask" and _urls(rec):
            unasked.add(rec.get("id"))
    owner = getattr(agent, "job_owner", None)
    outcomes: dict = {}
    for host in _hosts(agent):
        try:
            stopped = host.release(owner)
        except Exception as e:                              # noqa: BLE001
            problem = str(getattr(e, "reason", e))
            continue
        log_stopped(stopped, "its run ended")
        outcomes.update(dict(stopped))
    for rec in jobs:
        if rec.get("state") != "running":
            continue
        label = _label(rec)
        urls = ", ".join(_urls(rec))
        what = f"{rec['id']} ({label}{', ' + urls if urls else ''})"
        if rec.get("disposition") == "keep":
            lines.append(f"{what} kept running by your choice; {KEPT_STOP_HINT}")
        elif rec.get("id") in outcomes:
            outcome = outcomes[rec["id"]]
            why = ""
            if rec.get("id") in unasked:
                why = " (nobody could be asked whether to keep it)"
            elif rec.get("id") in bound:
                why = (f" ({bound[rec['id']]}, so it could not be kept)"
                       if bound[rec["id"]] else " (it could not outlive this run)")
            if outcome.startswith("kill FAILED"):
                lines.append(f"{what} could not be stopped: {outcome}")
            else:
                lines.append(f"{what} stopped with this run{why}")
    if problem:
        lines.append(f"The background jobs on the localm server could not be "
                     f"ended from here: {problem}. The server stops them "
                     "itself shortly after this run ends, unless they were kept.")
    return lines
