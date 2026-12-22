#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Answer whether a scheduled workflow run has anything new to test.

    python3 scripts/schedule_gate.py --workflow ci.yml [--ignore GLOB]...

Writes ``run=true`` or ``run=false`` to the step outputs and the reason to the
step summary. ``run=false`` only when the latest completed scheduled run of the
workflow on this branch succeeded, and this commit differs from that run's commit
in no file except those matching an ``--ignore`` glob (``*`` crosses ``/``).
Every other case is ``run=true``: another event, a re-run, no earlier run, an
earlier run that did not succeed, a changed file, or an answer from the API that
cannot be read.

Needs ``GH_TOKEN`` with ``actions: read`` and ``contents: read``, and the
``GITHUB_*`` variables the Actions runner sets. Standard library only.
"""

from __future__ import annotations

import argparse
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


def _fetch(path: str):
    """The parsed JSON answer of a GET on the GitHub REST API."""
    headers = {"Accept": "application/vnd.github+json", "User-Agent": "schedule-gate"}
    token = os.environ.get("GH_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    request = urllib.request.Request(_API + path, headers=headers)
    with urllib.request.urlopen(request, timeout=_TIMEOUT_S) as response:
        return json.load(response)


def _compare(api, env, workflow: str, ignore: list[str]) -> tuple[bool, str]:
    repo, sha = env["GITHUB_REPOSITORY"], env["GITHUB_SHA"]
    query = urllib.parse.urlencode({"event": "schedule", "branch": env["GITHUB_REF_NAME"],
                                    "status": "completed", "per_page": 5})
    runs = api(f"/repos/{repo}/actions/workflows/{workflow}/runs?{query}")["workflow_runs"]
    earlier = [run for run in runs if str(run["id"]) != env["GITHUB_RUN_ID"]]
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


def decide(api, env, workflow: str, ignore: list[str]) -> tuple[bool, str]:
    """``(run, reason)``. *api* takes a REST path and returns the parsed answer;
    *env* holds the runner's ``GITHUB_*`` variables. Never raises for an API
    error: that is ``run`` True with a warning printed."""
    if env.get("GITHUB_EVENT_NAME") != "schedule":
        return True, "not a scheduled run"
    if env.get("GITHUB_RUN_ATTEMPT", "1") != "1":
        return True, "a re-run of a scheduled run"
    try:
        return _compare(api, env, workflow, ignore)
    except (OSError, http.client.HTTPException, ValueError, KeyError, TypeError) as error:
        reason = f"could not tell what changed ({type(error).__name__}: {error})"
        print(f"::warning::schedule gate {reason}")
        return True, reason


def main(argv: list[str] | None = None, *, api=_fetch) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--workflow", required=True, help="the workflow's file name")
    parser.add_argument("--ignore", action="append", default=[],
                        help="a changed file matching this glob does not call for a run")
    args = parser.parse_args(argv)
    run, reason = decide(api, os.environ, args.workflow, args.ignore)
    answer = f"run={'true' if run else 'false'}"
    print(f"{answer}: {reason}")
    ci_runner_files.append(ci_runner_files.OUTPUT, answer + "\n")
    verdict = "Running" if run else "Skipped"
    ci_runner_files.append(ci_runner_files.STEP_SUMMARY, f"{verdict}: {reason}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
