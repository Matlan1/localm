# SPDX-License-Identifier: AGPL-3.0-or-later
"""``localm coder jobs``: the coder's background shell jobs on the localm
servers of this home.

Every localm server running for this home on this machine is asked through
its ``/api/coder/jobs`` routes (:class:`~..jobs_remote.RemoteJobs`), with the
owner key, or the server's attach token when no key is set. A coder run that is
not attached to a server keeps its jobs in its own process, where they stop
when it ends, so with no server running no coder job is running.

- ``list`` (the default): the jobs, kept ones first, with address, run, state.
- ``stop <id>``, ``stop --all-kept``, ``stop --all``: stop jobs and their
  process trees.
- ``keep <id>`` and ``unkeep <id>``: keep a job until the server stops, or let
  it stop with its run.
- ``log <id>`` (also ``logs``): the last lines of a job's output.
- ``clear``: take the jobs that have ended out of the list.

A server that cannot be asked is named with the reason, and the others are
still listed.
"""

from __future__ import annotations

import json
import re
import sys
import time
from typing import Optional

import click

from ..display import console, print_info, print_warning, safe_markup

_JOB_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")
_LOG_CHARS = 64_000


class _Server:
    """One localm server of this home: *host* asks it, or *problem* says why
    it cannot be asked."""

    def __init__(self, port, where: str, host=None, problem: Optional[str] = None):
        self.port = port
        self.where = where
        self.host = host
        self.problem = problem


def _servers() -> list[_Server]:
    """The localm servers registered for this home on this machine. An entry
    whose process has ended is left out."""
    from localm import instances, tls
    from localm.auth import resolve_bearer_token
    from localm.bindhost import is_own_address, self_connect_host, url_host
    from localm.config import home_dir
    from localm.peer_routing import peer_listener_is_ours

    from ..jobs_remote import RemoteJobs
    rows = instances.snapshot(home_dir(), reap=False, include_token=True)
    out = []
    for entry in rows:
        dial = self_connect_host(entry.get("host"))
        if not is_own_address(dial):
            continue
        port = entry.get("port")
        where = f"{entry.get('scheme') or 'http'}://{url_host(dial)}:{port}"
        if not entry.get("alive"):
            if instances.entry_process_state(entry)[0] in ("gone", "stale"):
                continue
            out.append(_Server(port, where, problem="it is registered but did not "
                                                    "answer an identity check"))
            continue
        if not peer_listener_is_ours(entry.get("host"), port):
            out.append(_Server(port, where, problem="the program listening on its "
                                                    "port is not run by this user"))
            continue
        token = resolve_bearer_token(entry.get("token"))
        out.append(_Server(port, where, RemoteJobs(where, token,
                                                   verify=tls.requests_verify(where))))
    return out


def _reason(e: BaseException) -> str:
    return str(getattr(e, "reason", None) or e)


def _no_server() -> None:
    print_info("No localm server is running for this home, so no coder background "
               "job is running. (A coder run without a server keeps its jobs in its "
               "own process, where they stop when the run ends.)")


def _pick(servers: list[_Server], port: Optional[int]) -> list[_Server]:
    if port is None:
        return servers
    chosen = [s for s in servers if s.port == port]
    if not chosen:
        raise click.UsageError(f"No localm server of this home runs on port {port}.")
    return chosen


def _check_id(job_id: str) -> str:
    if not _JOB_ID.match(job_id or ""):
        raise click.UsageError(f"{job_id!r} is not a job id (like job_3).")
    return job_id


def _find(job_id: str, port: Optional[int]):
    """``(server, job)`` of *job_id*. Exits 1 when no server has it, 2 when
    several do and no *port* says which."""
    servers = _pick(_servers(), port)
    if not servers:
        _no_server()
        sys.exit(1)
    found = []
    problems = []
    for server in servers:
        if server.host is None:
            problems.append(f"{server.where}: {server.problem}")
            continue
        try:
            job = server.host.get(job_id, output_chars=_LOG_CHARS)
        except Exception as e:                              # noqa: BLE001
            problems.append(f"{server.where}: {_reason(e)}")
            continue
        if job is not None:
            found.append((server, job))
    for problem in problems:
        print_warning(f"Could not ask the localm server at {problem}")
    if not found:
        print_warning(f"No background job {job_id} on "
                      f"{'the localm servers that answered' if problems else 'any localm server of this home'}.")
        sys.exit(1)
    if len(found) > 1:
        ports = ", ".join(str(s.port) for s, _job in found)
        print_warning(f"{job_id} is a job on several localm servers (ports {ports}); "
                      "say which with --port.")
        sys.exit(2)
    return found[0]


def _state(rec: dict) -> str:
    state = str(rec.get("state") or "")
    if state == "running":
        return "kept" if rec.get("disposition") == "keep" else "running"
    code = (rec.get("result") or {}).get("exit_code") if isinstance(rec.get("result"), dict) else None
    if state == "done" and code is not None:
        return f"exited {code}"
    return state or "?"


def _age(rec: dict) -> str:
    started = rec.get("started_at")
    if not isinstance(started, (int, float)) or not started:
        return "?"
    end = (time.time() if rec.get("state") == "running"
           else rec.get("finished_at") or time.time())
    seconds = max(0.0, end - started)
    if seconds < 120:
        return f"{seconds:.0f}s"
    if seconds < 7200:
        return f"{seconds / 60:.0f}m"
    return f"{seconds / 3600:.1f}h"


def _order(rec: dict) -> tuple:
    running = rec.get("state") == "running"
    kept = running and rec.get("disposition") == "keep"
    return (0 if kept else 1 if running else 2, rec.get("started_at") or 0.0)


def _records(server: _Server) -> tuple[list[dict], int]:
    """``(job records, number of entries that are no job record)``."""
    if server.host is None:
        raise OSError(server.problem or "it cannot be asked")
    jobs = server.host.list(None)
    good = [j for j in jobs if isinstance(j.get("id"), str) and j.get("id")]
    return good, len(jobs) - len(good)


@click.group("jobs", invoke_without_command=True,
             context_settings={"help_option_names": ["-h", "--help"]})
@click.option("--json", "as_json", is_flag=True, help="Print the list as JSON.")
@click.pass_context
def jobs(ctx, as_json):
    """The coder's background shell jobs (dev servers, watchers) on the localm
    servers of this home.

    \b
      localm coder jobs                 list them, kept ones first
      localm coder jobs stop job_3      stop one and its process tree
      localm coder jobs stop --all-kept stop every kept job
      localm coder jobs keep job_3      keep it until localm stops
      localm coder jobs unkeep job_3    let it stop with its run
      localm coder jobs log job_3       the last lines of its output
      localm coder jobs clear           take ended jobs out of the list
    """
    if ctx.invoked_subcommand is None:
        ctx.invoke(list_cmd, as_json=as_json, port=None)


@jobs.command("list")
@click.option("--json", "as_json", is_flag=True, help="Print the list as JSON.")
@click.option("--port", type=int, default=None, help="Only the server on this port.")
def list_cmd(as_json, port):
    """List the jobs, kept ones first. Exits 1 when a server could not be
    asked (the others are still listed)."""
    servers = _pick(_servers(), port)
    failed = False
    out = []
    for server in servers:
        if server.host is None:
            failed = True
            out.append({"url": server.where, "port": server.port, "jobs": [],
                        "error": server.problem})
            continue
        try:
            records, bad = _records(server)
        except Exception as e:                              # noqa: BLE001
            failed = True
            out.append({"url": server.where, "port": server.port, "jobs": [],
                        "error": _reason(e)})
            continue
        out.append({"url": server.where, "port": server.port,
                    "jobs": sorted(records, key=_order), "unreadable_entries": bad})
    if as_json:
        click.echo(json.dumps({"servers": out}, indent=2, default=str))
        sys.exit(1 if failed else 0)
    if not servers:
        _no_server()
        return
    from rich.table import Table
    any_jobs = False
    for entry in out:
        if entry.get("error") is not None:
            print_warning(f"Could not ask the localm server at {entry['url']}: "
                          f"{entry['error']}")
            continue
        rows = entry["jobs"]
        if entry.get("unreadable_entries"):
            print_warning(f"The localm server at {entry['url']} sent "
                          f"{entry['unreadable_entries']} entry(ies) that are no job "
                          "record; they are not shown.")
        if not rows:
            print_info(f"No coder background job on the localm server at {entry['url']}.")
            continue
        any_jobs = True
        table = Table(title=safe_markup(f"localm server at {entry['url']}"),
                      title_justify="left",
                      show_edge=False, pad_edge=False)
        for column in ("id", "state", "address", "run", "age", "command"):
            table.add_column(column, overflow="fold")
        for rec in rows:
            urls = ", ".join(str(p.get("url")) for p in rec.get("ports") or []
                             if isinstance(p, dict)) if rec.get("state") == "running" else ""
            run = str(rec.get("run_label") or rec.get("owner") or "")[:32]
            state = _state(rec)
            if rec.get("error") and rec.get("state") in ("unreadable", "failed"):
                state += f" ({rec['error']})"
            table.add_row(safe_markup(str(rec["id"])), safe_markup(state),
                          safe_markup(urls or "-"), safe_markup(run or "-"),
                          _age(rec), safe_markup(str(rec.get("label") or "")[:120]))
        console.print(table)
    if any_jobs:
        print_info("Stop one with: localm coder jobs stop <id>    "
                   "Its output: localm coder jobs log <id>")
    if failed:
        sys.exit(1)


def _stopped_ok(outcome: str) -> bool:
    return not outcome.startswith(("kill FAILED", "killed; "))


@jobs.command("stop")
@click.argument("job_id", required=False)
@click.option("--all-kept", "all_kept", is_flag=True, help="Stop every kept job.")
@click.option("--all", "all_jobs", is_flag=True, help="Stop every running job.")
@click.option("--port", type=int, default=None, help="The server on this port.")
def stop_cmd(job_id, all_kept, all_jobs, port):
    """Stop a job and its process tree. Exits 1 when a stop failed."""
    from ..jobctl import log_stopped
    from ..jobs_remote import RemoteJob
    if sum(bool(x) for x in (job_id, all_kept, all_jobs)) != 1:
        raise click.UsageError("Name one job id, or give --all-kept or --all.")
    if job_id:
        server, job = _find(_check_id(job_id), port)
        try:
            outcome = server.host.stop(job)
        except Exception as e:                              # noqa: BLE001
            print_warning(f"{job_id} was not stopped: {_reason(e)}")
            sys.exit(1)
        log_stopped([(job_id, outcome)], "localm coder jobs stop")
        (print_info if _stopped_ok(outcome) else print_warning)(f"{job_id}: {outcome}")
        sys.exit(0 if _stopped_ok(outcome) else 1)
    servers = _pick(_servers(), port)
    if not servers:
        _no_server()
        return
    failed = False
    count = 0
    for server in servers:
        if server.host is None:
            print_warning(f"Could not ask the localm server at {server.where}: "
                          f"{server.problem}")
            failed = True
            continue
        try:
            records, _bad = _records(server)
        except Exception as e:                              # noqa: BLE001
            print_warning(f"Could not ask the localm server at {server.where}: "
                          f"{_reason(e)}")
            failed = True
            continue
        for rec in records:
            if rec.get("state") != "running" or (
                    all_kept and rec.get("disposition") != "keep"):
                continue
            count += 1
            try:
                outcome = server.host.stop(RemoteJob(rec, server.host))
            except Exception as e:                          # noqa: BLE001
                outcome = f"kill FAILED - {_reason(e)}"
            log_stopped([(rec["id"], outcome)], "localm coder jobs stop")
            ok = _stopped_ok(outcome)
            failed = failed or not ok
            (print_info if ok else print_warning)(
                f"{rec['id']} ({str(rec.get('label') or '')[:60]}): {outcome}")
    if not count:
        print_info("No kept job is running." if all_kept else "No job is running.")
    sys.exit(1 if failed else 0)


def _set(job_id: str, port: Optional[int], disposition: str) -> None:
    server, job = _find(_check_id(job_id), port)
    if job.state != "running":
        print_warning(f"{job_id} is not running ({job.state}).")
        sys.exit(1)
    try:
        server.host.set_disposition(job_id, disposition)
    except Exception as e:                                  # noqa: BLE001
        print_warning(f"{job_id} was not changed: {_reason(e)}")
        sys.exit(1)
    if disposition == "keep":
        from ..tools.shell import kept_stop_hint
        print_info(f"{job_id} kept running; {kept_stop_hint(job_id)}")
    else:
        print_info(f"{job_id} is no longer kept: it stops when the run that started "
                   "it ends. If that run has ended already, it runs until the localm "
                   f"server stops; stop it now with: localm coder jobs stop {job_id}")


@jobs.command("keep")
@click.argument("job_id")
@click.option("--port", type=int, default=None, help="The server on this port.")
def keep_cmd(job_id, port):
    """Keep a running job until the localm server stops."""
    _set(job_id, port, "keep")


@jobs.command("unkeep")
@click.argument("job_id")
@click.option("--port", type=int, default=None, help="The server on this port.")
def unkeep_cmd(job_id, port):
    """Let a kept job stop with the run that started it."""
    _set(job_id, port, "with_run")


def _tail(text: str, lines: int) -> str:
    parts = text.splitlines()
    return "\n".join(parts[-lines:]) if lines > 0 else ""


@jobs.command("log")
@click.argument("job_id")
@click.option("-n", "--lines", type=click.IntRange(1, 100_000), default=50,
              show_default=True, help="How many of the last lines to show.")
@click.option("--port", type=int, default=None, help="The server on this port.")
def log_cmd(job_id, lines, port):
    """The last lines of a job's output (standard output, then standard
    error). The server keeps the newest part of a job's output only."""
    server, job = _find(_check_id(job_id), port)
    out, err, dropped = job.output()
    print_info(f"{job_id} ({_state(job.status())}) on {server.where}: "
               f"{str(job.label)[:120]}")
    if dropped:
        print_info(f"({dropped} older characters of its output were not kept)")
    if out.strip():
        click.echo(_tail(out, lines))
    if err.strip():
        print_info("standard error:")
        click.echo(_tail(err, lines))
    if not out.strip() and not err.strip():
        print_info("(no output)")


jobs.add_command(log_cmd, "logs")


@jobs.command("clear")
@click.option("--port", type=int, default=None, help="Only the server on this port.")
def clear_cmd(port):
    """Take the jobs that have ended out of the list. Running jobs stay."""
    servers = _pick(_servers(), port)
    if not servers:
        _no_server()
        return
    failed = False
    for server in servers:
        if server.host is None:
            print_warning(f"Could not ask the localm server at {server.where}: "
                          f"{server.problem}")
            failed = True
            continue
        try:
            cleared = server.host.clear()
        except Exception as e:                              # noqa: BLE001
            print_warning(f"Could not ask the localm server at {server.where}: "
                          f"{_reason(e)}")
            failed = True
            continue
        print_info(f"{len(cleared)} ended job(s) taken out of the list of the "
                   f"localm server at {server.where}.")
    sys.exit(1 if failed else 0)
