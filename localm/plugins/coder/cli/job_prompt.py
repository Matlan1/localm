# SPDX-License-Identifier: AGPL-3.0-or-later
"""The coder CLI's question about a background job that opened a port, and its
end-of-run report on the run's background jobs (``jobs_run``)."""

from __future__ import annotations

from typing import Optional

from rich.markup import escape
from rich.padding import Padding

from ..display import console, print_info, print_warning, safe_markup, visible

_CHOICES = {"k": "keep", "s": "with_run", "": "with_run", "n": "stop"}
_SCOPES = {"": "job", "j": "job", "s": "session", "p": "project"}


def terminal_answers() -> bool:
    """Whether someone can read a question and type the answer: stdin is a terminal
    a person types at (``bugreport.stdin_is_interactive``, which the Windows NUL
    device is not) and stdout is a terminal. Never raises."""
    import sys

    from localm.bugreport import stdin_is_interactive
    try:
        return stdin_is_interactive() and sys.stdout.isatty()
    except (AttributeError, ValueError):
        return False


def _read(prompt: str) -> Optional[str]:
    try:
        return console.input(escape(prompt)).strip().lower()
    except (EOFError, KeyboardInterrupt):
        return None


def ask_on_terminal(rec: dict) -> Optional[tuple[str, str]]:
    """Ask about the job *rec* on the terminal. Returns ``(choice, scope)``
    (see ``jobs_run.answer``), or None for the default: stop it when this run
    ends. An answer that is not one of the offered ones is asked again."""
    urls = ", ".join(str(p.get("url")) for p in rec.get("ports") or []
                     if isinstance(p, dict))
    console.print(
        f"\n[bold]{safe_markup(str(rec.get('id')))}[/bold] "
        f"[cyan]{safe_markup(visible(str(rec.get('label') or '')))}[/cyan] is listening "
        f"on {safe_markup(urls)}.\nKeep it running until localm stops, or stop it "
        "when this run ends?")
    while True:
        raw = _read("  [k] keep until localm stops   [s] stop when this run ends "
                    "(default)   [n] stop now: ")
        if raw is None:
            return None
        choice = _CHOICES.get(raw)
        if choice is not None:
            break
        print_info("  Answer k, s or n.")
    if choice == "stop":
        return choice, "job"
    while True:
        raw = _read("  For [Enter] this job   [s] the rest of this session   "
                    "[p] always in this project: ")
        if raw is None:
            return choice, "job"
        scope = _SCOPES.get(raw)
        if scope is not None:
            return choice, scope
        print_info("  Answer Enter, s or p.")


def can_ask(*, ci: bool, output_format: Optional[str]) -> bool:
    """Whether someone at a terminal can answer a question in this run."""
    if ci or output_format in ("json", "jsonl"):
        return False
    return terminal_answers()


def ask_pending(agent) -> None:
    """Ask about the run's jobs that opened a port since the last question, and
    say what was done."""
    from ..jobs_run import ask_now
    for line in ask_now(agent, ask_on_terminal):
        print_info(f"  {line}")


def _localm_open() -> bool:
    """Whether a localm server of this data folder runs, which starts its jobs."""
    from localm import config, instances
    return any(instances.default_probe(e) for e in instances.list_entries(config.HOME_DIR))


def ask_schedules(agent) -> None:
    """Show each scheduled job the coder set up since the last question and ask
    whether to turn it on. No answer leaves it off; in a private session it is not
    saved then."""
    schedules = getattr(agent, "schedules", None)
    while schedules is not None and schedules.to_ask:
        job_id = schedules.to_ask.pop(0).id
        try:
            job = schedules.get(job_id)
            if job is None:
                continue
            if not job["on"]:
                job = _ask_schedule(schedules, job)
            elif job["started"]:
                _print_schedule(job)
                print_info(f"  Started without asking. First run: {_first_run(job)}. Turn it off with: "
                           f"localm job disable {job['id']}")
                _say_if_closed()
            if job and job["on"] and job["answer"] and not job["answer"]["chosen"]:
                _ask_next_time(job["folder"])
        except (OSError, RuntimeError, ValueError, LookupError) as e:
            print_warning(f"Could not change the job: {e}")


_WHY = {
    "outside": "The coder may have read a web page or other outside content in this conversation, so it asks.",
    "broad": "The job would work in your home folder, on a whole drive or in the folder with LocaLM's data, "
             "so the coder asks.",
    "replaced": "This folder was replaced since you chose, so the coder asks.",
    "unreadable": "Your saved choice could not be read, so the coder asks.",
}


def _first_run(job: dict) -> str:
    from datetime import datetime
    first = job["next_run"]
    return f"{datetime.fromtimestamp(first):%a %Y-%m-%d %H:%M}" if first else "-"


def _say_if_closed() -> None:
    if not _localm_open():
        print_info("  LocaLM is not open now: this window alone does not start it.")


def _ask_next_time(folder: str) -> None:
    """Whether the coder asks before its next jobs, for *folder* or for all folders."""
    from localm.config_write import set_global_config_key

    from .. import schedule_choices
    answers = {"y": "ask", "r": "risky", "s": "start"}
    print_info("  Risky jobs can run programs or cost money. With s, a project you downloaded could get "
               "the coder to set up a job.")
    raw = _read("  Next time, should the coder ask you first?  [y] yes   [r] only for risky ones   "
                "[s] start without asking   [Enter] decide later: ")
    if raw not in answers:
        return
    where = _read("  For  [f] this folder   [a] all folders: ")
    if where == "f":
        schedule_choices.choose(folder, answers[raw])
    elif where == "a":
        set_global_config_key(schedule_choices.SETTING, answers[raw], is_owner=True)
    else:
        return
    print_info("  Saved. It counts from the next job on. See and change it with: localm job answers")


def _print_schedule(job: dict) -> None:
    from ..schedules import when_text
    folder = " ".join((job["folder"] + (f" ({job['scope']})" if job["scope"] else "")).splitlines())
    console.print(f"\n[bold]New scheduled job: {safe_markup(visible(job['name']))}[/bold]\n"
                  f"  {safe_markup(when_text(job['when']))}\n  Task:")
    # Each line of the task, also one the window breaks, stands further in than LocaLM's own.
    task = "\n".join(line for line in job["task"].splitlines() if line.strip())
    console.print(Padding(safe_markup(visible(task)), (0, 0, 0, 6)))
    lines = [f"Folder: {safe_markup(visible(folder))}"]
    if not job["stored"]:
        lines.append("This is a private session: the job is saved only if you turn it on.")
    lines.append(("Can run programs." if job["programs"]
                  else "Only reads and changes files in its folder.")
                 + (f" Can cost money: {job['paid']} checks its changes." if job["paid"] else ""))
    if job["needs_programs"]:
        lines.append("This task needs to run a program, but the job may not run any. It would not finish.")
    if job["why"]:
        lines.append(_WHY[job["why"]])
    if job["replaces"]:
        lines.append(f'Takes the place of the job "{safe_markup(visible(job["replaces"]))}", which is on with other rights.')
    console.print("  " + "\n  ".join(lines))


def _ask_schedule(schedules, job: dict) -> Optional[dict]:
    """Show *job* and ask whether to turn it on. Returns it as it is then, or None when it is gone."""
    _print_schedule(job)
    leave = "leave it off" if job["stored"] else "do not save it"
    programs, keys = ("   [p] yes, and let it run programs", "y, p, r") if job["needs_programs"] else ("", "y, r")
    while True:
        raw = _read(f"  Turn it on?  [y] yes{programs}   [Enter] {leave}   [r] remove it: ")
        if raw in (None, "", "n", "r", "y") or raw == "p" and programs:
            break
        print_info(f"  Answer {keys} or Enter.")
    if raw == "p":
        schedules.allow_programs(job["id"])
        raw = "y"
    if schedules.get(job["id"]) is None:
        print_info("  This job was removed.")
    elif raw == "r" or (raw != "y" and not job["stored"]):
        try:
            schedules.remove(job["id"])
        except OSError as e:
            print_info(f"  {e}")
        else:
            print_info("  Removed." if job["stored"] else "  Not saved.")
    elif raw != "y":
        print_info(f"  Off. Turn it on with: localm job enable {job['id']}")
    else:
        job = schedules.turn(job["id"], True)
        if job is None:
            print_info("  This job was removed.")
            return None
        print_info(f"  On. First run: {_first_run(job)}, while LocaLM is open (localm gui or localm serve).")
        _say_if_closed()
        return job
    return None


def stop_on_interrupt(agent) -> None:
    """The user pressed Ctrl+C during a run: stop its background jobs that
    are not kept (``jobs_run.interrupted``) and say what was stopped and
    which kept jobs run on. Never raises."""
    from ..jobs_run import interrupted
    try:
        lines = interrupted(agent)
    except Exception as e:                                  # noqa: BLE001
        print_warning(f"The background jobs of this run could not be stopped: {e}")
        return
    for line in lines:
        print_info(f"  background job {line}" if line.startswith("job_") else f"  {line}")


BG_USAGE = "Usage: /bg [stop|keep|unkeep <job id>]"


def bg_action(agent, verb: str, job_id: str) -> None:
    """``/bg stop|keep|unkeep <job id>``: the user's own action on a job of
    this run's server or process (``jobs_run.user_action``)."""
    from ..jobs_run import ACTIONS, user_action
    if verb not in ACTIONS or not job_id or " " in job_id:
        print_info(BG_USAGE)
        return
    try:
        done = user_action(agent, job_id, verb)
    except KeyError:
        print_warning(f"No background job {job_id} here. /bg lists them.")
        return
    except Exception as e:                                  # noqa: BLE001
        print_warning(f"Could not {verb} {job_id}: {getattr(e, 'reason', e)}")
        return
    outcome = done.split(": ", 1)[-1]
    if verb == "stop" and outcome.startswith(("kill FAILED", "killed; ")):
        print_warning(done)
    else:
        print_info(done)


def finish_run(agent, *, ask: bool) -> None:
    """End the run's background jobs (``jobs_run.finish``) and report each.
    Never raises."""
    from ..jobs_run import finish
    try:
        lines = finish(agent, ask=ask_on_terminal if ask else None)
    except Exception as e:                                  # noqa: BLE001
        print_warning(f"The background jobs of this run could not be ended: {e}")
        return
    for line in lines:
        print_info(f"background job {line}" if line.startswith("job_") else line)
