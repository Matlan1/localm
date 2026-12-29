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
- :func:`folder_jobs_note`: the session-start note naming the jobs other runs
  left running in the folder.
- :func:`interrupted`: the user interrupted the run: its jobs that are not kept
  stop.
- :func:`kept_kill_target`: the kept job (or another run's) a
  ``kill_shell_job`` call would stop, for the question about it.
- :func:`user_action`: the user's own stop, keep or unkeep of a job (``/bg``).
"""

from __future__ import annotations

from typing import Callable, NamedTuple, Optional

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


def runs(rec: dict) -> bool:
    """The command of the job *rec* runs, or something it started still does."""
    return rec.get("state") == "running" or bool(rec.get("left"))


def running_commands(agent) -> int:
    """How many background commands of *agent*'s run are running."""
    return sum(runs(rec) for rec in run_jobs(agent)[0])


def _urls(rec: dict) -> list[str]:
    return [str(p.get("url")) for p in rec.get("ports") or [] if isinstance(p, dict)]


def _label(rec: dict, width: int = 60) -> str:
    return str(rec.get("label") or "")[:width]


def lifetime_text(rec: dict, agent=None) -> str:
    """What becomes of the running job *rec* of *agent*'s run, in words for the
    model: kept; stops with the run (the job cannot outlive the run, or the
    run is unattended, ``agent.job_questions`` False, and keep is not chosen);
    or stops unless the user keeps it."""
    from .tools.shell import kept_stop_hint
    if rec.get("disposition") == "keep":
        return f"kept running by the user's choice; {kept_stop_hint(rec.get('id'))}"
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
        if not runs(rec):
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
        if not runs(rec):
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
        if (not runs(rec) or not _urls(rec)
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


def remember(agent, cwd, setting: str, scope: str) -> tuple[bool, str]:
    """Remember the answer *setting* (``keep`` or ``stop``) beyond one job:
    for *scope* ``session`` as the run's own choice, for ``project`` in the
    project's store. Returns ``(remembered, words)``; *words* is empty for
    scope ``job`` and says why when the project's choice could not be saved."""
    if scope == "session":
        agent.job_choice = setting
        return True, f" From now on this session {_setting_words(setting)}."
    if scope == "project":
        try:
            set_project_choice(cwd, setting)
        except (OSError, ValueError):
            from localm.debuglog import logger
            logger.warning("coder: the background-job choice for project %s could not "
                           "be saved", cwd, exc_info=True)
            return False, (" The choice for this project could not be saved; "
                           "the server's log has the cause.")
        return True, f" From now on this project {_setting_words(setting)}."
    return False, ""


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
    done = remember(agent, rec.get("cwd") or agent.cwd, setting, scope)[1]
    if choice == "stop":
        job = host.get(rec["id"])
        outcome = host.stop(job) if job is not None else "already gone"
        from .jobctl import log_stopped
        log_stopped([(rec["id"], outcome)], "the user stopped it")
        return f"{rec['id']} stopped: {outcome}.{done}"
    host.set_disposition(rec["id"], choice)
    if choice == "keep":
        from .tools.shell import kept_stop_hint
        return f"{rec['id']} kept running; {kept_stop_hint(rec['id'])}.{done}"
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
    from .leftovers import settle
    from .tools.shell import kept_stop_hint
    settle(getattr(agent, "job_owner", None))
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
        if not runs(rec) or rec.get("disposition") == "keep":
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
        if not runs(rec):
            continue
        label = _label(rec)
        urls = ", ".join(_urls(rec))
        what = f"{rec['id']} ({label}{', ' + urls if urls else ''})"
        if rec.get("disposition") == "keep":
            lines.append(f"{what} kept running by your choice; "
                         f"{kept_stop_hint(rec['id'])}")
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


def _same_folder(a, b) -> bool:
    import os
    try:
        return (os.path.normcase(os.path.realpath(str(a)))
                == os.path.normcase(os.path.realpath(str(b))))
    except (OSError, ValueError):
        return False


def _owners_of(principal) -> set:
    """The job owners of the live coder sessions *principal* opened."""
    from .sessions import _live_managers, _live_managers_lock
    with _live_managers_lock:
        managers = list(_live_managers)
    return {getattr(s.agent, "job_owner", None) for m in managers
            for s in m.snapshot() if s.principal == principal} - {None}


def folder_jobs(agent) -> list[dict]:
    """The running shell jobs in *agent*'s folder that another run started and
    that *agent*'s caller may see: on the localm server that holds the run's
    jobs, or in this process. In a process that serves a localm server, a run
    whose caller is not known (``agent.job_viewer`` None) is shown none. Raises
    what the host raises."""
    from .jobctl import ANY, host_of, list_jobs, server_running
    owner = getattr(agent, "job_owner", None)
    host = host_of(agent)
    if getattr(host, "remote", False):
        if getattr(host, "unusable", None):
            return []
        jobs = host.list(None)
    else:
        viewer = getattr(agent, "job_viewer", None)
        if viewer is None:
            if server_running():
                return []
            viewer = ANY
        jobs = (list_jobs() if viewer is ANY
                else list_jobs(principal=viewer, owners=_owners_of(viewer)))
    return [j for j in jobs
            if runs(j) and j.get("owner") != owner
            and _same_folder(j.get("cwd") or "", agent.cwd)]


_FOLDER_JOBS_SHOWN = 8


def folder_jobs_note(agent) -> Optional[str]:
    """The session-start note for the model naming the background jobs already
    running in its folder (:func:`folder_jobs`), or None when there are none
    or they cannot be listed (logged at WARNING). Never raises."""
    try:
        jobs = folder_jobs(agent)
    except Exception as e:                                  # noqa: BLE001
        from localm.debuglog import logger
        logger.warning("coder: the background jobs already running in %s could "
                       "not be listed for the session start: %s", agent.cwd,
                       getattr(e, "reason", e))
        return None
    if not jobs:
        return None
    parts = []
    for rec in jobs[:_FOLDER_JOBS_SHOWN]:
        urls = ", ".join(_urls(rec))
        who = ("kept running by the user" if rec.get("disposition") == "keep"
               else "started by another run")
        parts.append(f"{rec.get('id')} `{_label(rec)}`"
                     f"{' at ' + urls if urls else ''} ({who})")
    more = (f" and {len(jobs) - _FOLDER_JOBS_SHOWN} more"
            if len(jobs) > _FOLDER_JOBS_SHOWN else "")
    return ("Background jobs already running in this folder, started outside "
            f"this run: {'; '.join(parts)}{more}. Use their addresses instead of "
            "starting a second copy on the same port. This run cannot stop them; "
            "the user can, with: localm coder jobs stop <id>.")


def interrupted(agent) -> list[str]:
    """The user interrupted *agent*'s run (Ctrl+C): stop its running jobs that
    are not kept, on every host that holds them. Returns one line per job
    stopped, one per kept job that runs on (with how to stop it), and one when
    the server could not be reached. Never raises."""
    from .jobctl import log_stopped
    from .leftovers import settle
    from .tools.shell import kept_stop_hint
    owner = getattr(agent, "job_owner", None)
    settle(owner)
    try:
        jobs, problem = run_jobs(agent)
    except Exception as e:                                  # noqa: BLE001
        jobs, problem = [], str(e)
    by_id = {r.get("id"): r for r in jobs}
    lines: list[str] = []
    for host in _hosts(agent):
        try:
            # The run goes on after Ctrl+C, so it keeps its lease on the server.
            stopped = (host.release(owner, keep_lease=True)
                       if getattr(host, "remote", False) else host.release(owner))
        except Exception as e:                              # noqa: BLE001
            problem = str(getattr(e, "reason", e))
            continue
        log_stopped(stopped, "the user interrupted its run")
        for job_id, outcome in stopped:
            rec = by_id.get(job_id) or {}
            what = f"{job_id} ({_label(rec)})" if rec.get("label") else str(job_id)
            if outcome.startswith("kill FAILED"):
                lines.append(f"{what} could not be stopped: {outcome}")
            elif outcome.startswith("killed; "):
                lines.append(f"{what} stopped, but {outcome[len('killed; '):]}")
            else:
                lines.append(f"{what} stopped")
    for rec in jobs:
        if runs(rec) and rec.get("disposition") == "keep":
            urls = ", ".join(_urls(rec))
            lines.append(f"{rec['id']} ({_label(rec)}{', ' + urls if urls else ''}) "
                         f"kept running by your choice; {kept_stop_hint(rec['id'])}")
    if problem:
        lines.append(f"The background jobs on the localm server could not be "
                     f"stopped from here: {problem}. The server stops the ones "
                     "that are not kept shortly after this run ends.")
    return lines


class KillTarget(NamedTuple):
    """A job :func:`kept_kill_target` names: in words (*text*), why (*code*, a reason of
    asks.py) and what it runs (*job*, its id when that cannot be read)."""
    text: str
    code: str
    job: str


def kept_kill_target(agent, job_id) -> Optional[KillTarget]:
    """The running job ``kill_shell_job(job_id)`` of *agent*'s run would stop,
    when the user kept it running or another run started it
    (a kept job a start of the same command handed to this run); else None.
    A job whose state cannot be read is named as such."""
    from .tools.shell import _find_job
    owner = getattr(agent, "job_owner", None)
    try:
        job, _error = _find_job(str(job_id), owner, getattr(agent, "job_host", None))
        if job is None or getattr(job, "kind", "shell") != "shell":
            return None
        st = job.status()
    except Exception as e:                                  # noqa: BLE001
        return KillTarget(f"background job {job_id}, whose state could not be read "
                          f"({type(e).__name__}), so it may be one the user kept running",
                          "job_unknown", str(job_id))
    if not runs(st):
        return None
    kept = st.get("disposition") == "keep"
    if not kept and getattr(job, "owner", owner) == owner:
        return None
    urls = ", ".join(_urls(st))
    why = "which the user kept running" if kept else "which another run started"
    return KillTarget(f"background job {st.get('id')} ({_label(st)}{', ' + urls if urls else ''}), {why}",
                      "job_kept" if kept else "job_other",
                      str(st.get("label") or "").strip() or str(st.get("id")))


ACTIONS = ("stop", "keep", "unkeep")


def user_action(agent, job_id: str, action: str) -> str:
    """Apply the user's own *action* (``stop``, ``keep`` or ``unkeep``) to the
    job *job_id*, on the localm server that holds *agent*'s run's jobs or in
    this process: any job there the run's caller may see. Returns what was
    done, in words. Raises KeyError when no host has the job, ValueError for
    an action that is not one, and passes on what the host raises."""
    from .jobctl import host_of, local_jobs, log_stopped
    from .tools.shell import kept_stop_hint
    if action not in ACTIONS:
        raise ValueError(f"action must be one of {', '.join(ACTIONS)}")
    hosts = [host_of(agent)]
    if hosts[0] is not local_jobs:
        hosts.append(local_jobs)
    for host in hosts:
        if getattr(host, "remote", False) and getattr(host, "unusable", None):
            continue
        job = host.get(job_id)
        if job is None or getattr(job, "kind", "shell") != "shell":
            continue
        if action == "stop":
            outcome = host.stop(job)
            log_stopped([(job_id, outcome)], "the user stopped it")
            return f"{job_id}: {outcome}"
        if action == "keep" and not getattr(host, "keeps", True):
            why = getattr(host, "why", None) or "No localm server holds this job"
            return (f"{job_id} cannot be kept: {why}, so it stops when this run "
                    "ends.")
        host.set_disposition(job_id, "keep" if action == "keep" else "with_run")
        return (f"{job_id} kept running; {kept_stop_hint(job_id)}" if action == "keep"
                else f"{job_id} stops when the run that started it ends")
    raise KeyError(job_id)
