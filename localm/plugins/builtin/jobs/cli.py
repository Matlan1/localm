# SPDX-License-Identifier: AGPL-3.0-or-later
"""``localm job`` CLI: manage scheduled recurring jobs from the terminal.

Subcommands:
  localm job add NAME --prompt "..." [--cron "..." | --every SECONDS]
                                     [--coder --cwd DIR --scope GLOB --allow-shell]
                                     [--rag --collection NAME]
                                     [--model M] [--disabled]
  localm job list
  localm job show JOB_ID             full definition: schedule, prompt, cwd/
                                     scope, allow_shell (everything `list`
                                     leaves out)
  localm job run JOB_ID              run a job once now (records a result)
  localm job results JOB_ID          past run results, newest first
  localm job remove JOB_ID
  localm job enable JOB_ID
  localm job disable JOB_ID

The CLI mutates the same on-disk store the GUI/server use, so a running server
picks changes up on its next scheduler tick.
"""

from __future__ import annotations

import sys
import threading
import time
from datetime import datetime
from typing import NoReturn, Optional

import click


#: Said beside the result of a chat job whose key may not use the web.
NO_WEB_RIGHT = "answered without the web: the key of this job may not use it"
#: Said beside the result of a chat job whose reply only repeated itself.
REPEATED = {
    "quiet": "the first answer only repeated itself and was stopped; this one was made without thinking",
    "again": "the first answer only repeated itself and was stopped; this is the second",
    "ended": "stopped - the same text came again and again",
}


def _safe_echo(message: object = "", **kwargs) -> None:
    """``click.echo`` of text localm did not author, without terminal control characters."""
    from localm.console import strip_controls
    click.echo(strip_controls(str(message)), **kwargs)


@click.group(name="job")
def main() -> None:
    """Manage scheduled recurring jobs (run a chat/coder prompt on a schedule)."""


def _stop_the_coder(by_its_tool: bool = False) -> None:
    """Refuse a change of the jobs that the coder started without the user being
    asked (``coder_started.stop_unasked_change``). *by_its_tool* True: the refusal
    names the coder's own tool instead of the plain command."""
    from localm.coder_started import stop_unasked_change
    ends = {"instead": "Use schedule_job if you have it, otherwise tell the user what to "
                       "schedule."} if by_its_tool else {}
    stop_unasked_change("LocaLM's scheduled jobs", **ends)


def _store():
    from localm.plugins.builtin.jobs.store import JobStore
    return JobStore()


def _fmt_schedule(job) -> str:
    """When *job* runs, in words; the cron line where there are none for it."""
    from localm.plugins.builtin.jobs.scheduler import time_of, time_text
    when = time_of(job)
    return f"cron '{job.schedule}'" if when["kind"] == "other" else time_text(when)[:-1]


def _fmt_ts(ts) -> str:
    """Readable local timestamp for a detail view, or '-' when unset (never
    run / a result missing its own timing). Seconds-precision, unlike
    cli.keys._fmt_ts's minute-precision: a results listing can hold several
    runs a minute apart and needs to tell them apart."""
    if ts is None:
        return "-"
    try:
        return datetime.fromtimestamp(float(ts)).strftime("%Y-%m-%d %H:%M:%S")
    except (TypeError, ValueError, OSError):
        return "-"


@main.command("add")
@click.argument("name")
@click.option("--prompt", default=None, help="The prompt to run on schedule "
              "(required for chat/coder jobs; omit for --memory).")
@click.option("--cron", "cron", default=None,
              help='5-field cron schedule, e.g. "0 9 * * 1-5".')
@click.option("--every", "every", type=int, default=None,
              help="Interval schedule in seconds (mutually exclusive with --cron).")
@click.option("--coder", "coder", is_flag=True, default=False,
              help="Run a coder agent instead of a chat prompt.")
@click.option("--memory", "memory", is_flag=True, default=False,
              help="Synthesise durable facts from recent sessions into the "
                   "assistant memory (no prompt needed).")
@click.option("--rag", "rag", is_flag=True, default=False,
              help="Re-sync a knowledge collection against the folders it was "
                   "indexed from, picking up files added or changed since "
                   "(needs --collection, no prompt).")
@click.option("--collection", default=None,
              help="The knowledge collection a --rag job re-syncs.")
@click.option("--cwd", default=None, help="Working directory for a coder job.")
@click.option("--scope", default=None, help="File-access glob for a coder job.")
@click.option("--allow-shell", "allow_shell", is_flag=True, default=False,
              help="Coder jobs only: allow full shell execution. Off by default, a "
                   "scheduled coder job runs restricted (read + confined edit, no "
                   "shell/network) so an unattended run cannot be steered into "
                   "run_shell by hostile content.")
@click.option("--allow-web", "allow_web", is_flag=True, default=False,
              help="Coder jobs with --allow-shell only: the job uses the web without "
                   "asking and goes on working after it has read a page. A page can hold "
                   "orders for the model, and nobody is there to stop the job when it "
                   "follows them.")
@click.option("--model", default=None,
              help="Registered model to run the job with (a name from "
                   "'localm list', not a path).")
@click.option("--disabled", is_flag=True, default=False,
              help="Create the job disabled (it will not run until enabled).")
def job_add(name, prompt, cron, every, coder, memory, rag, collection, cwd,
            scope, allow_shell, allow_web, model, disabled):
    """Add a new scheduled job."""
    _stop_the_coder(by_its_tool=True)
    from localm.plugins.builtin.jobs.store import Job, cwd_unc_error

    # The THIRD write path into `model`, after POST and PUT /api/jobs. Checking
    # at the write keeps _check_model_name's promise ("a poisoned row never
    # reaches disk") true for every writer, and turns an unregistered name from a
    # silent repeating failure on every scheduled tick into one immediate error.
    from localm.model_manager import unregistered_model_error
    _bad = unregistered_model_error(model, from_cli=True)
    if _bad:
        click.echo(f"Invalid job: {_bad}", err=True)
        sys.exit(1)

    # THIRD write path into `cwd`, after POST and PUT /api/jobs (plug.py's
    # _check_cwd): a poisoned row must never reach disk regardless of which
    # writer created it. Shares cwd_unc_error's wording with plug.py and the
    # runner's run-time re-check, so all three never drift apart.
    _bad_cwd = cwd_unc_error(cwd)
    if _bad_cwd:
        click.echo(f"Invalid job: {_bad_cwd}", err=True)
        sys.exit(1)

    picked = [f for f, on in (("--coder", coder), ("--memory", memory),
                              ("--rag", rag)) if on]
    if len(picked) > 1:
        click.echo(f"Use only one of {', '.join(picked)}.", err=True)
        sys.exit(1)
    if allow_web and not (coder and allow_shell):
        click.echo("--allow-web needs --coder and --allow-shell.", err=True)
        sys.exit(1)
    if cron and every is not None:
        click.echo("Use either --cron or --every, not both.", err=True)
        sys.exit(1)
    if not cron and every is None:
        every = 3600        # default: hourly
    if cron:
        schedule_kind, schedule = "cron", cron
    else:
        schedule_kind, schedule = "interval", int(every)
    try:
        kind = "chat"
        for flag, kind_name in ((memory, "memory"), (coder, "coder"),
                                (rag, "rag")):
            if flag:
                kind = kind_name
                break
        job = Job(
            name=name,
            task_kind=kind,
            prompt=prompt or "",
            schedule_kind=schedule_kind,
            schedule=schedule,
            model=model,
            cwd=cwd,
            scope=scope,
            collection=collection,
            allow_shell=allow_shell,
            allow_web=allow_web,
            enabled=not disabled,
        )
        _store().add(job)
    except ValueError as e:
        click.echo(f"Invalid job: {e}", err=True)
        sys.exit(1)
    click.echo(f"Added job {job.id} ({job.name}).")


@main.command("list")
def job_list():
    """List all scheduled jobs."""
    from localm.plugins.builtin.jobs.store import claim_is_live

    jobs = _store().list()
    if not jobs:
        click.echo("No jobs.")
        return
    for j in jobs:
        sched = _fmt_schedule(j)
        state = "enabled" if j.enabled else "waits for you" if j.waiting else "disabled"
        last = j.last_status or "never run"
        running = "  running" if claim_is_live(j.claim) else ""
        click.echo(f"  {j.id}  {j.name}  [{j.task_kind}, {sched}, {state}]  "
                   f"last: {last}{running}")


@main.command("show")
@click.argument("job_id")
def job_show(job_id):
    """Show a job's full definition: schedule, prompt, cwd/scope, allow_shell -
    everything `list`'s one-line summary leaves out."""
    job = _store().get(job_id)
    if job is None:
        click.echo(f"No such job: {job_id}", err=True)
        sys.exit(1)

    # Reuse the API's own redaction: `_job_dict` strips
    # `owner`/`owner_is_owner_key` (internal principal bindings never meant to
    # reach a client), so this shows exactly what `GET /api/jobs/{id}` would.
    from localm.plugins.builtin.jobs.plug import _job_dict
    from localm.plugins.builtin.jobs.store import claim_is_live
    d = _job_dict(job)

    click.echo(f"Job {d['id']}  ({d['name']})")
    click.echo(f"  kind:        {d['task_kind']}")
    state = "enabled" if d["enabled"] else "waits for you" if d["waiting"] else "disabled"
    click.echo(f"  state:       {state}")
    if d["by_coder"]:
        click.echo("  set up by:   the coder")
    stored = f"  (cron '{job.schedule}')" if job.schedule_kind == "cron" else f"  ({job.schedule} s)"
    words = _fmt_schedule(job)
    click.echo(f"  schedule:    {words}{'' if words.startswith('cron') else stored}")
    click.echo(f"  model:       {d['model'] or '(default)'}")
    # Printed unconditionally rather than only for task_kind == 'coder'/'rag':
    # this command exists so an operator can AUDIT a job, and a stale or
    # oddly-edited job carrying a value that no longer matches its kind is the
    # case worth seeing.
    click.echo(f"  cwd:         {d['cwd'] or '-'}")
    click.echo(f"  scope:       {d['scope'] or '-'}")
    click.echo(f"  collection:  {d['collection'] or '-'}")
    click.echo(f"  allow_shell: {'yes' if d['allow_shell'] else 'no'}")
    click.echo(f"  allow_web:   {'yes' if d['allow_web'] else 'no'}")
    if d.get("may"):
        from localm.plugins.builtin.jobs.rights import rights_text
        click.echo(f"  may do:      {rights_text(d['may'])}")
    click.echo(f"  prompt:      {d['prompt'] or '-'}")
    click.echo(f"  created:     {_fmt_ts(d['created'])}")
    last_run = _fmt_ts(d['last_run'])
    if d['last_status']:
        last_run += f"  ({d['last_status']})"
    click.echo(f"  last_run:    {last_run}")
    if claim_is_live(job.claim):
        click.echo("  running:     yes")
    click.echo(f"  last_result: {d['last_result_id'] or '-'}")


def _running_server():
    """``(base_url, registry_entry)`` of the live localm server serving this
    data folder and directory, or None when none answers."""
    from localm import config, instances
    from localm.bindhost import self_connect_host, url_host

    entry = instances.find_attachable(config.HOME_DIR, instances.resolve_root_dir())
    if entry is None:
        return None
    scheme = entry.get("scheme", "http")
    host = url_host(self_connect_host(entry.get("host")))
    return f"{scheme}://{host}:{entry.get('port')}", entry


def _call_interruptibly(fn):
    """``fn()``, run on a worker thread while this thread waits in short slices,
    so Ctrl+C is raised during the wait (Windows does not deliver it inside a
    socket read). Returns or raises what *fn* does."""
    box: dict = {}
    done = threading.Event()

    def run() -> None:
        try:
            box["value"] = fn()
        except BaseException as exc:  # noqa: BLE001 - re-raised by the caller
            box["error"] = exc
        finally:
            done.set()

    threading.Thread(target=run, name="job-run-request", daemon=True).start()
    while not done.wait(0.2):
        pass
    if "error" in box:
        raise box["error"]
    return box["value"]


def _run_on_server(job_id: str, url: str, entry: dict):
    """Run *job_id* through ``POST /api/jobs/{id}/run`` on the server at *url*.

    Returns the run result dict (already recorded by the server), or None when
    the server has no jobs route (the caller then runs the job in this process).
    Exits 1 with a message on a refusal or an unreachable server.
    Ctrl+C raises KeyboardInterrupt while the reply is still awaited.
    """
    from urllib.parse import quote

    import requests

    from localm import tls
    from localm.auth import resolve_bearer_headers
    from localm.loopback_http import local_request

    headers = resolve_bearer_headers(entry.get("token"))
    try:
        resp = _call_interruptibly(lambda: local_request(
            "POST", f"{url}/api/jobs/{quote(job_id, safe='')}/run",
            headers=headers, timeout=(10, None),
            verify=tls.requests_verify(url)))
    except requests.ConnectionError as e:
        _safe_echo(f"Could not reach the running localm server at {url}: {e}", err=True)
        sys.exit(1)
    except requests.RequestException as e:
        _safe_echo(f"No reply from the running localm server at {url} ({e}); the run "
                   "may still finish there. See 'localm job results "
                   f"{job_id}'.", err=True)
        sys.exit(1)

    detail = ""
    try:
        body = resp.json()
    except (ValueError, RecursionError):
        body = None
    if isinstance(body, dict):
        detail = str(body.get("detail") or "")
    if resp.status_code == 404 and detail == "Not Found":
        return None
    if resp.status_code == 409:
        click.echo(f"Another job is running in the localm server at {url}; "
                   "try again once it finishes.", err=True)
        sys.exit(1)
    if resp.status_code == 401:
        click.echo("The running localm server refused the request (401). Set "
                   "LOCALM_API_KEY to the server's key.", err=True)
        sys.exit(1)
    if not resp.ok:
        _safe_echo(f"The running localm server refused the run "
                   f"({resp.status_code}): {detail or resp.text}", err=True)
        sys.exit(1)
    if not isinstance(body, dict):
        click.echo("The running localm server answered, but its reply was not "
                   f"valid JSON. See 'localm job results {job_id}'.", err=True)
        sys.exit(1)
    return body


#: Seconds a stop waits for the run to end before it says it is still ending.
_STOP_WAIT_S = 10.0


def _say_stopped(name: str) -> NoReturn:
    """Say that the run was stopped and exit 130."""
    _safe_echo(f"Stopped this run of {name}. Its schedule is unchanged.", err=True)
    sys.exit(130)


def _say_tests_fail(name: str) -> NoReturn:
    """Say that the run ended with failing tests and exit 3."""
    _safe_echo(f"Tests fail in this run of {name}.", err=True)
    sys.exit(3)


def _say_stopping(name: str) -> None:
    """Say that the stop was taken but the run has not ended yet."""
    _safe_echo(f"Stopping {name}. It ends once its current step is finished.")


def _run_ended(job_id: str, servers: list) -> bool:
    """True once none of *servers* (``(base_url, registry_entry)``) runs
    *job_id*, asked for up to ``_STOP_WAIT_S`` seconds. False when one still
    does, or cannot be asked."""
    deadline = time.monotonic() + _STOP_WAIT_S
    while True:
        states = [_running_there(job_id, url, entry) for url, entry in servers]
        if all(state is False for state in states):
            return True
        if None in states or time.monotonic() >= deadline:
            return False
        time.sleep(0.5)


def _running_there(job_id: str, url: str, entry: dict) -> Optional[bool]:
    """Whether the server at *url* runs *job_id*, or None when it does not say."""
    from urllib.parse import quote

    import requests

    from localm import tls
    from localm.auth import resolve_bearer_headers
    from localm.loopback_http import local_request

    try:
        resp = local_request(
            "GET", f"{url}/api/jobs/{quote(job_id, safe='')}",
            headers=resolve_bearer_headers(entry.get("token")), timeout=(10, 10),
            verify=tls.requests_verify(url))
        if resp.status_code == 404:
            return False
        body = resp.json() if resp.ok else None
    except (requests.RequestException, ValueError, RecursionError) as e:
        _safe_echo(f"Could not ask the localm server at {url} whether the run "
                   f"ended ({e}).", err=True)
        return None
    if not isinstance(body, dict):
        return None
    return body.get("running") is not None


def _stop_on_server(job_id: str, url: str, entry: dict) -> str:
    """Ask the server at *url* to stop the run of *job_id*: ``stopping``,
    ``not running`` (it does not run it) or ``failed`` (refused or no answer,
    said on stderr)."""
    from urllib.parse import quote

    import requests

    from localm import tls
    from localm.auth import resolve_bearer_headers
    from localm.loopback_http import local_request

    try:
        resp = local_request(
            "POST", f"{url}/api/jobs/{quote(job_id, safe='')}/stop",
            headers=resolve_bearer_headers(entry.get("token")), timeout=(10, 30),
            verify=tls.requests_verify(url))
    except requests.RequestException as e:
        _safe_echo(f"No reply from the localm server at {url} ({e}).", err=True)
        return "failed"
    if resp.ok:
        return "stopping"
    if resp.status_code in (404, 409):
        return "not running"
    _safe_echo(f"The localm server at {url} refused the stop ({resp.status_code}).",
               err=True)
    return "failed"


def _all_servers():
    """``(base_url, registry_entry)`` of every live localm server of this data
    folder, whichever directory it was started in."""
    from localm import config, instances
    from localm.bindhost import self_connect_host, url_host

    for entry in instances.list_entries(config.HOME_DIR):
        if instances.default_probe(entry):
            scheme = entry.get("scheme", "http")
            host = url_host(self_connect_host(entry.get("host")))
            yield f"{scheme}://{host}:{entry.get('port')}", entry


@main.command("stop")
@click.argument("job_id")
def job_stop(job_id):
    """Stop the running run of a job. The job and its schedule stay.

    A run started with 'localm job run' while no server was running is ended
    with Ctrl+C in that terminal.
    """
    job = _store().get(job_id)
    if job is None:
        click.echo(f"No such job: {job_id}", err=True)
        sys.exit(1)
    stopping, outcomes = [], []
    for url, entry in _all_servers():
        outcome = _stop_on_server(job_id, url, entry)
        outcomes.append(outcome)
        if outcome == "stopping":
            stopping.append((url, entry))
    if stopping:
        if _run_ended(job_id, stopping):
            _safe_echo(f"Stopped this run of {job.name}. Its schedule is unchanged.")
        else:
            _say_stopping(job.name)
        return
    if "failed" not in outcomes:
        click.echo("No localm server is running this job. A 'localm job run' in a "
                   "terminal ends with Ctrl+C there.", err=True)
    sys.exit(1)


@main.command("run")
@click.argument("job_id")
def job_run(job_id):
    """Run a job once now and record its result.

    When a localm server is running for this data folder and directory, the
    job runs inside that server (``POST /api/jobs/{id}/run``), on the model it
    already holds; otherwise it runs in this process.
    """
    from localm.plugins.builtin.jobs.runner import run_job

    _stop_the_coder(by_its_tool=True)
    store = _store()
    job = store.get(job_id)
    if job is None:
        click.echo(f"No such job: {job_id}", err=True)
        sys.exit(1)
    server = _running_server()
    if server is not None:
        try:
            result = _run_on_server(job_id, *server)
        except KeyboardInterrupt:
            if _stop_on_server(job_id, *server) != "stopping":
                _safe_echo("The run could not be stopped; it may still finish in "
                           "the server.", err=True)
                sys.exit(1)
            if _run_ended(job_id, [server]):
                _say_stopped(job.name)
            _say_stopping(job.name)
            return
        if result is not None:
            if result.get("status") == "stopped":
                _safe_echo(result.get("output", ""))
                _say_stopped(job.name)
            if result.get("status") in ("ok", "skipped", "tests fail"):
                _safe_echo(result.get("output", ""))
                _echo_routing(result)
                if result["status"] == "tests fail":
                    _say_tests_fail(job.name)
                return
            _safe_echo(f"Job failed: {result.get('error')}", err=True)
            sys.exit(1)
        click.echo("The running localm server has no jobs plugin; running the "
                   "job in this process.", err=True)
    claimed = store.claim(job_id)
    if claimed is None:
        click.echo(f"Job {job_id} is already running; not starting a second run.",
                   err=True)
        sys.exit(1)
    try:
        result = run_job(claimed, engine=None)
    except BaseException:
        store.release_claim(job_id, claimed.claim)
        raise
    store.record_result(job_id, result)
    if result.get("status") == "stopped":
        _safe_echo(result.get("output", ""))
        _say_stopped(job.name)
    if result.get("status") in ("ok", "skipped", "tests fail"):
        _safe_echo(result.get("output", ""))
        _echo_routing(result)
        if result["status"] == "tests fail":
            _say_tests_fail(job.name)
    else:
        _safe_echo(f"Job failed: {result.get('error')}", err=True)
        sys.exit(1)


def _echo_routing(result: dict) -> None:
    """Print a run's model-routing note, who answered its web searches and what came of a
    reply that only repeated itself to stderr, when it has them."""
    if result.get("routing"):
        _safe_echo(f"(model routing: {result['routing']})", err=True)
    if result.get("web_search"):
        _safe_echo(f"(web search: {result['web_search']})", err=True)
    if result.get("no_web"):
        _safe_echo(f"({NO_WEB_RIGHT})", err=True)
    if result.get("repeated") in REPEATED:
        _safe_echo(f"({REPEATED[result['repeated']]})", err=True)


@main.command("results")
@click.argument("job_id")
@click.option("--limit", type=click.IntRange(min=1), default=None,
              help="Show at most N results (newest first). Default: all.")
@click.option("--offset", type=int, default=0, show_default=True,
              help="Skip the newest N results before applying --limit.")
def job_results(job_id, limit, offset):
    """Show a job's past run results, newest first."""
    store = _store()
    if store.get(job_id) is None:
        # Checked explicitly rather than trusting an empty result list: without
        # this, "no such job" and "this job has never run" print identically, and
        # only one of those means an unknown id.
        click.echo(f"No such job: {job_id}", err=True)
        sys.exit(1)
    results = store.list_results(job_id, limit=limit, offset=offset)
    if not results:
        click.echo("No results.")
        return
    for r in results:
        when = _fmt_ts(r.get("finished") or r.get("started"))
        status = r.get("status") or "?"
        click.echo(f"[{when}] {status}  (result {r.get('result_id', '-')})")
        is_error = status == "error"
        text = (r.get("error") or "(error, no detail)") if is_error \
            else (r.get("output") or "(no output)")
        for line in text.splitlines() or [""]:
            _safe_echo(f"    {line}")
        if r.get("answered_by"):
            _safe_echo(f"    (answered by: {r['answered_by']})")
        if r.get("routing"):
            _safe_echo(f"    (model routing: {r['routing']})")
        if r.get("web_search"):
            _safe_echo(f"    (web search: {r['web_search']})")
        if r.get("no_web"):
            _safe_echo(f"    ({NO_WEB_RIGHT})")
        if r.get("repeated") in REPEATED:
            _safe_echo(f"    ({REPEATED[r['repeated']]})")
        click.echo()


@main.command("remove")
@click.argument("job_id")
def job_remove(job_id):
    """Remove a job (and its stored results). A job whose results cannot be
    deleted stays, and the exit code is 1."""
    _stop_the_coder()
    from localm.plugins.builtin.jobs.store import ResultsKept
    try:
        removed = _store().remove(job_id)
    except ResultsKept as e:
        _safe_echo(str(e), err=True)
        sys.exit(1)
    if removed:
        click.echo(f"Removed job {job_id}.")
    else:
        click.echo(f"No such job: {job_id}", err=True)
        sys.exit(1)


@main.command("enable")
@click.argument("job_id")
def job_enable(job_id):
    """Enable a job."""
    _set_enabled(job_id, True)


@main.command("disable")
@click.argument("job_id")
def job_disable(job_id):
    """Disable a job."""
    _set_enabled(job_id, False)


def _set_enabled(job_id: str, on: bool) -> None:
    _stop_the_coder(by_its_tool=on)
    before = {j.id for j in _store().list() if j.enabled}
    try:
        _store().update(job_id, enabled=on)
    except KeyError:
        click.echo(f"No such job: {job_id}", err=True)
        sys.exit(1)
    click.echo(f"{'Enabled' if on else 'Disabled'} job {job_id}.")
    for other in _store().list():
        if other.id in before and not other.enabled and other.id != job_id:
            _safe_echo(f"Disabled job {other.id} ({other.name}): it does the same at the same times.")


@main.command("answers")
@click.option("--forget", metavar="FOLDER", help="Drop the answer of this folder; it follows the general one then.")
def job_answers(forget):
    """Show whether jobs the coder sets up wait for you, for all folders and for each
    folder with its own answer."""
    from localm.plugins.coder import schedule_choices
    folders = schedule_choices.folders()
    if forget and folders is not None:
        _stop_the_coder()
        schedule_choices.choose(forget, None)
        folders = schedule_choices.folders()
    click.echo(f"all folders: {schedule_choices.general() or 'cannot be read, every job waits'}"
               f"   (change it with: localm config {schedule_choices.SETTING} ask|risky|start)")
    if folders is None:
        click.echo("The answers of the folders cannot be read, so every job waits. Delete this file and all "
                   f"folders follow the general answer: {schedule_choices.answers_file()}")
    for one in folders or []:
        _safe_echo(f"{one['folder']}: {one['choice']}{'' if one['state'] == 'ok' else ', ' + one['state']}")


if __name__ == "__main__":
    main()
