#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Which commit a pull request's Python tests are selected from.

Normally that is ``origin/master``. A pull request whose body holds the line

    Tests already run at: <full commit id>

is tested from that commit on: the tests of what changed since, plus every
test file that failed there. The line counts only when that commit is an
ancestor of HEAD and the CI workflow has a finished test matrix for it: every
shard on ubuntu-latest and on windows-latest ended in success or failure. A
commit whose run was itself selected from such a commit counts the same way,
so each test runs again only when something changed under it or it failed.
Anything else named in the line fails this script, so a wrong line never
selects less.

    python scripts/tests_since.py --out FILE

writes FILE, ``{"base": "<ref>", "also": ["tests/...", ...]}``, and prints the
same in words. In GitHub Actions the pull request is read from
GITHUB_EVENT_PATH and the API is asked with GITHUB_TOKEN (``actions: read``).

Stdlib only.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
MASTER = "origin/master"
WORKFLOW = "ci.yml"
OSES = ("ubuntu-latest", "windows-latest")
_LINE = re.compile(r"^\s*Tests already run at:\s*(\S+)\s*$", re.M | re.I)
_SHA = re.compile(r"[0-9a-f]{40}")
_SHARD = re.compile(r"(?P<gate>Python PR gate, )?tests \((?P<os>[a-z]+-latest), shard (?P<i>\d+)/(?P<n>\d+)\)")
_PLAN = "Python PR gate, plan"
#: What :func:`main` prints; the run of a later commit is followed back by it.
_SELECTED_FROM = re.compile(r"tests are selected from ([0-9a-f]{40})\b")
#: How many runs back a commit is followed to the one with the whole matrix.
_CHAIN = 5
_STAMP = re.compile(r"^\S+Z ")
_ANSI = re.compile(r"\x1b\[[0-9;]*m")
#: A traceback line of pytest that names a place in a test file.
_PLACE = re.compile(r"^(tests[\\/][\w\\/.\-]*test_[\w.\-]+\.py):\d+: ")


class Refused(Exception):
    """The named commit does not count; the message says why."""


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def _api(path: str, *, text: bool = False):
    """GET *path* of the GitHub API as JSON, or as *text*. A redirect (a job's
    log) is followed without the token."""
    base = os.environ.get("GITHUB_API_URL") or "https://api.github.com"
    request = urllib.request.Request(f"{base}{path}", headers={
        "Accept": "application/vnd.github+json",
        "Authorization": f"Bearer {os.environ.get('GITHUB_TOKEN', '')}"})
    try:
        with urllib.request.build_opener(_NoRedirect).open(request, timeout=60) as reply:
            body = reply.read()
    except urllib.error.HTTPError as e:
        target = e.headers.get("Location") if e.code in (301, 302, 307, 308) else None
        if not target or not target.startswith("https://"):
            raise
        with urllib.request.urlopen(target, timeout=120) as reply:
            body = reply.read()
    decoded = body.decode("utf-8", errors="replace")
    return decoded if text else json.loads(decoded)


def named_commit(body: str | None) -> str | None:
    """The commit the pull request text names, or None when it names none."""
    found = _LINE.findall(body or "")
    if not found:
        return None
    if len(found) > 1:
        raise Refused("the pull request names more than one commit")
    if not _SHA.fullmatch(found[0]):
        raise Refused(f"{found[0]!r} is not a full commit id")
    return found[0]


def _is_ancestor(sha: str) -> bool:
    return subprocess.run(["git", "-C", str(REPO), "merge-base", "--is-ancestor", sha, "HEAD"],
                          capture_output=True).returncode == 0


def failed_files(log: str) -> set[str]:
    """The test files a job log's tracebacks name."""
    found = set()
    for line in log.splitlines():
        match = _PLACE.match(_ANSI.sub("", _STAMP.sub("", line)))
        if match:
            found.add(match.group(1).replace("\\", "/"))
    return found


def _matrix(jobs: list[dict], gate: bool = False) -> list[dict] | None:
    """The shard jobs when the matrix of both systems finished, else None;
    with *gate* the shards of the per-PR gate instead of the whole suite's."""
    shards: dict[str, dict[int, dict]] = {name: {} for name in OSES}
    counts: dict[str, int] = {}
    for job in jobs:
        match = _SHARD.fullmatch(str(job.get("name", "")))
        if not match or bool(match["gate"]) != gate or match["os"] not in shards:
            continue
        if job.get("conclusion") not in ("success", "failure"):
            return None
        shards[match["os"]][int(match["i"])] = job
        counts[match["os"]] = int(match["n"])
    if any(sorted(shards[name]) != list(range(1, counts.get(name, 0) + 1)) or not shards[name]
           for name in OSES):
        return None
    return [job for name in OSES for job in shards[name].values()]


def _continues(jobs: list[dict], repo: str, api) -> str | None:
    """The commit the run of *jobs* selected its tests from, None when its plan
    job did not succeed or names none."""
    plan = next((j for j in jobs if str(j.get("name", "")).startswith(_PLAN)), None)
    if plan is None or plan.get("conclusion") != "success":
        return None
    found = set(_SELECTED_FROM.findall(api(f"/repos/{repo}/actions/jobs/{plan['id']}/logs", text=True)))
    return found.pop() if len(found) == 1 else None


def failed_at(sha: str, repo: str, api=_api, chain: int = _CHAIN) -> list[str]:
    """The test files that failed in the finished matrix run of *sha*, or in
    the run of *sha* that selected its tests from a commit for which this
    holds, at most *chain* runs back. Raises :class:`Refused` when there is no
    such run or a failed shard names none."""
    runs = api(f"/repos/{repo}/actions/workflows/{WORKFLOW}/runs?head_sha={sha}&per_page=50")
    for run in runs.get("workflow_runs", []):
        if run.get("head_sha") != sha:
            continue
        jobs, page = [], 1
        while True:
            part = api(f"/repos/{repo}/actions/runs/{run['id']}/jobs?per_page=100&page={page}")
            jobs += part.get("jobs", [])
            if len(part.get("jobs", [])) < 100:
                break
            page += 1
        shards = _matrix(jobs)
        if shards is None:
            shards = _matrix(jobs, gate=True) if chain else None
            before = _continues(jobs, repo, api) if shards is not None else None
            if before is None or before == sha:
                continue
            failed_at(before, repo, api, chain - 1)
        files: set[str] = set()
        for job in shards:
            if job["conclusion"] == "success":
                continue
            named = failed_files(api(f"/repos/{repo}/actions/jobs/{job['id']}/logs", text=True))
            if not named:
                raise Refused(f"{job['name']} failed at {sha[:12]} and its log names no test file")
            files |= named
        return sorted(files)
    raise Refused(f"no finished test matrix on {' and '.join(OSES)} for {sha[:12]}")


def resolve(event: dict, repo: str, api=_api, is_ancestor=_is_ancestor) -> dict:
    """``{"base", "also"}`` for the pull request *event*."""
    sha = named_commit((event.get("pull_request") or {}).get("body"))
    if sha is None:
        return {"base": MASTER, "also": []}
    if not is_ancestor(sha):
        raise Refused(f"{sha[:12]} is not part of this pull request")
    return {"base": sha, "also": [f for f in failed_at(sha, repo, api) if (REPO / f).is_file()]}


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    ap.add_argument("--out", type=Path, required=True, metavar="FILE")
    args = ap.parse_args(argv)
    try:
        event = json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_text(encoding="utf-8"))
        result = resolve(event, os.environ["GITHUB_REPOSITORY"])
    except (Refused, KeyError, OSError, ValueError) as e:
        print(f"::error::tests since: {e if isinstance(e, Refused) else f'{type(e).__name__}: {e}'}")
        return 1
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result), encoding="utf-8")
    print(f"tests are selected from {result['base']}"
          + (f", plus the files that failed there: {', '.join(result['also'])}" if result["also"] else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
