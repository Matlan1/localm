#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Answer whether a night's workflow run has anything to do.

    python3 scripts/schedule_gate.py --workflow ci.yml [--ignore GLOB]... [--weekly CRON]

Asked by a run started by a cron and by a nightly dispatch (``NIGHTLY`` set to
``daily`` or ``weekly``). Writes ``run=true`` or ``run=false`` to the step
outputs and the reason to the step summary. ``run=false`` when

- an earlier such run of the workflow on this branch, of the same UTC date, has
  done the night's work (for a weekly run: an earlier weekly run), or
- the run is not a weekly one, the latest completed such run succeeded, and this
  commit differs from that run's commit in no file except those matching an
  ``--ignore`` glob (``*`` crosses ``/``).

A weekly run is one with ``NIGHTLY=weekly`` or whose cron (``SCHEDULE``) equals
``--weekly``. Every other case is ``run=true``: another event, a re-run, no
earlier run, an earlier run that did not succeed, a changed file, or an answer
from the API that cannot be read.

Needs ``GH_TOKEN`` with ``actions: read`` and ``contents: read``, and the
``GITHUB_*`` variables the Actions runner sets. The workflow names every cron
and nightly run ``nightly daily`` or ``nightly weekly``. Standard library only.
"""

from __future__ import annotations

import argparse
import datetime
import fnmatch
import http.client
import json
import os
import sys
import urllib.parse
import urllib.request
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))
import ci_runner_files  # noqa: E402

_API = "https://api.github.com"
_TIMEOUT_S = 30
# The most files one compare answer lists; a list this long may be incomplete.
_FILE_LIMIT = 300
# The run names of nightly runs, and the conclusions of a run that did no work.
_NIGHTLY, _WEEKLY = "nightly ", "nightly weekly"
_DID_NOTHING = ("cancelled", "skipped")


def _fetch(path: str):
    """The parsed JSON answer of a GET on the GitHub REST API."""
    headers = {"Accept": "application/vnd.github+json", "User-Agent": "schedule-gate"}
    token = os.environ.get("GH_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    request = urllib.request.Request(_API + path, headers=headers)
    with urllib.request.urlopen(request, timeout=_TIMEOUT_S) as response:
        return json.load(response)


def _night_runs(api, env, workflow: str) -> list[dict]:
    """The cron and nightly runs of *workflow* on this branch older than this one,
    newest first."""
    repo, own = env["GITHUB_REPOSITORY"], int(env["GITHUB_RUN_ID"])
    runs = []
    for event in ("schedule", "workflow_dispatch"):
        query = urllib.parse.urlencode({"event": event, "branch": env["GITHUB_REF_NAME"],
                                        "per_page": 30})
        for run in api(f"/repos/{repo}/actions/workflows/{workflow}/runs?{query}")["workflow_runs"]:
            nightly = str(run.get("display_title", "")).startswith(_NIGHTLY)
            if int(run["id"]) < own and (event == "schedule" or nightly):
                runs.append(run)
    return sorted(runs, key=lambda run: int(run["id"]), reverse=True)


def _done_by(runs: list[dict], date: str, weekly: bool):
    """The first of *runs* (newest first) on *date* that did the work of that
    night, only weekly ones counting for *weekly*, or None."""
    for run in reversed(runs):
        if (str(run["created_at"]).startswith(date) and run["conclusion"] not in _DID_NOTHING
                and (not weekly or run.get("display_title") == _WEEKLY)):
            return run
    return None


def finished(runs: list[dict]) -> list[dict]:
    """The completed ones of *runs* (newest first), without a successful one that
    found its night taken and tested nothing."""
    return [run for index, run in enumerate(runs)
            if run["status"] == "completed"
            and (run["conclusion"] != "success"
                 or _done_by(runs[index + 1:], str(run["created_at"])[:10],
                             run.get("display_title") == _WEEKLY) is None)]


def _compare(api, env, runs: list[dict], ignore: list[str]) -> tuple[bool, str]:
    repo, sha = env["GITHUB_REPOSITORY"], env["GITHUB_SHA"]
    earlier = finished(runs)
    if not earlier:
        return True, "there is no earlier scheduled run"
    last = earlier[0]
    link, base = last["html_url"], last["head_sha"]
    if last["conclusion"] != "success":
        return True, f"the last scheduled run ended as {last['conclusion']}: {link}"
    same = f"nothing to test since the green scheduled run {link}"
    if base == sha:
        return False, f"{same}: same commit {sha[:9]}"
    changes = api(f"/repos/{repo}/compare/{base}...{sha}?per_page=1")
    if changes["status"] not in ("ahead", "identical"):
        return True, f"{sha[:9]} is not ahead of {base[:9]}, tested by {link}"
    files = changes["files"]
    if len(files) >= _FILE_LIMIT:
        return True, f"too many changed files to list since {link}"
    for entry in files:
        for name in (entry["filename"], entry.get("previous_filename")):
            if name and not any(fnmatch.fnmatchcase(name, pattern) for pattern in ignore):
                return True, f"{name} changed since the green scheduled run {link}"
    return False, f"{same}: {len(files)} changed file(s), none of them tested here"


def decide(api, env, workflow: str, ignore: list[str], weekly_cron: str | None = None, *,
           now: datetime.datetime | None = None) -> tuple[bool, str]:
    """``(run, reason)``. *api* takes a REST path and returns the parsed answer;
    *env* holds the runner's ``GITHUB_*`` variables, ``NIGHTLY`` and ``SCHEDULE``;
    *now* is the time in UTC, the clock's when None. Never raises for an API
    error: that is ``run`` True with a warning printed."""
    nightly = env.get("NIGHTLY", "")
    if env.get("GITHUB_EVENT_NAME") != "schedule" and not nightly:
        return True, "not a scheduled run"
    if env.get("GITHUB_RUN_ATTEMPT", "1") != "1":
        return True, "a re-run of a scheduled run"
    weekly = nightly == "weekly" or bool(weekly_cron) and env.get("SCHEDULE") == weekly_cron
    now = now or datetime.datetime.now(datetime.UTC)
    try:
        runs = _night_runs(api, env, workflow)
        done = _done_by(runs, now.strftime("%Y-%m-%d"), weekly)
        if done:
            return False, f"tonight's run is there already: {done['html_url']}"
        if weekly:
            return True, "the weekly run"
        return _compare(api, env, runs, ignore)
    except (OSError, http.client.HTTPException, ValueError, KeyError, TypeError) as error:
        reason = f"could not tell what changed ({type(error).__name__}: {error})"
        print(f"::warning::schedule gate {reason}")
        return True, reason


def main(argv: list[str] | None = None, *, api=_fetch) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--workflow", required=True, help="the workflow's file name")
    parser.add_argument("--ignore", action="append", default=[],
                        help="a changed file matching this glob does not call for a run")
    parser.add_argument("--weekly", help="the cron whose runs test whether or not anything changed")
    args = parser.parse_args(argv)
    run, reason = decide(api, os.environ, args.workflow, args.ignore, args.weekly)
    answer = f"run={'true' if run else 'false'}"
    print(f"{answer}: {reason}")
    ci_runner_files.append(ci_runner_files.OUTPUT, answer + "\n")
    verdict = "Running" if run else "Skipped"
    ci_runner_files.append(ci_runner_files.STEP_SUMMARY, f"{verdict}: {reason}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
