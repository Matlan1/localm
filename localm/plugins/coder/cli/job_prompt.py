# SPDX-License-Identifier: AGPL-3.0-or-later
"""The coder CLI's question about a background job that opened a port, and its
end-of-run report on the run's background jobs (``jobs_run``)."""

from __future__ import annotations

from typing import Optional

from rich.markup import escape

from ..display import console, print_info, print_warning, safe_markup

_CHOICES = {"k": "keep", "s": "with_run", "": "with_run", "n": "stop"}
_SCOPES = {"": "job", "j": "job", "s": "session", "p": "project"}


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
        f"[cyan]{safe_markup(str(rec.get('label') or '')[:80])}[/cyan] is listening "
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
    import sys
    if ci or output_format in ("json", "jsonl"):
        return False
    try:
        return sys.stdin.isatty() and sys.stdout.isatty()
    except (AttributeError, ValueError):
        return False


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


def _when_text(when: dict) -> str:
    """The time line of a scheduled job (``schedules.when``) as a sentence."""
    if when["kind"] == "minutes":
        hours, rest = divmod(when["minutes"], 60)
        if rest:
            return f"Every {when['minutes']} minutes."
        return "Every hour." if hours == 1 else f"Every {hours} hours."
    if when["kind"] == "other":
        return f"cron: {when['schedule']}"
    if when["kind"] == "monthly":
        return f"On day {when['day']} of every month at {when['time']}."
    days = "Every day" if when["kind"] == "daily" else ", ".join(
        "Mon Tue Wed Thu Fri Sat Sun".split()[d] for d in when["days"])
    return f"{days} at {when['time']}."


def ask_schedules(agent) -> None:
    """Show each scheduled job the coder set up since the last question and ask
    whether to turn it on. No answer leaves it off; in a private session it is not
    saved then."""
    schedules = getattr(agent, "schedules", None)
    while schedules is not None and schedules.to_ask:
        job_id = schedules.to_ask.pop(0).id
        try:
            job = schedules.get(job_id)
            if job is not None and not job["on"]:
                _ask_schedule(schedules, job)
        except (OSError, RuntimeError, ValueError, LookupError) as e:
            print_warning(f"Could not change the job: {e}")


def _ask_schedule(schedules, job: dict) -> None:
    from datetime import datetime

    folder = job["folder"] + (f" ({job['scope']})" if job["scope"] else "")
    lines = [f"[bold]New scheduled job: {safe_markup(job['name'])}[/bold]",
             safe_markup(_when_text(job["when"])) + (
                 " Can run programs." if job["programs"]
                 else " Only reads and changes files in its folder.")
             + (f" Can cost money: {job['paid']} checks its changes." if job["paid"] else ""),
             f"Task: {safe_markup(job['task'])}", f"Folder: {safe_markup(folder)}"]
    if not job["stored"]:
        lines.append("This is a private session: the job is saved only if you turn it on.")
    console.print("\n" + "\n  ".join(lines))
    leave = "leave it off" if job["stored"] else "do not save it"
    while True:
        raw = _read(f"  Turn it on?  [y] yes   [Enter] {leave}   [r] remove it: ")
        if raw in (None, "", "n", "r", "y"):
            break
        print_info("  Answer y, r or Enter.")
    if schedules.get(job["id"]) is None:
        print_info("  This job was removed.")
    elif raw == "r" or (raw != "y" and not job["stored"]):
        schedules.remove(job["id"])
        print_info("  Removed." if job["stored"] else "  Not saved.")
    elif raw != "y":
        print_info(f"  Off. Turn it on with: localm job enable {job['id']}")
    else:
        job = schedules.turn(job["id"], True)
        if job is None:
            print_info("  This job was removed.")
            return
        first = job["next_run"]
        at = f"{datetime.fromtimestamp(first):%a %Y-%m-%d %H:%M}" if first else "-"
        print_info(f"  On. First run: {at}, while LocaLM is open (localm gui or localm serve).")
        if not _localm_open():
            print_info("  LocaLM is not open now: this window alone does not start it.")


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
