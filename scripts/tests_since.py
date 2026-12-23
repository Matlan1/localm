#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Which commit a pull request's Python tests are selected from.

Normally that is ``origin/master``. A pull request whose body holds the line

    Tests already run at: <full commit id>

names a commit that is an ancestor of HEAD and was tested on ubuntu-latest and
on windows-latest. With a finished run of the whole matrix (or one selected from
such a commit) it is tested from that commit on. With a finished per pull request
run that selected from origin/master, or was narrowed to a commit that counts, it
is narrowed: to the files that differ between the head and the named commit with
the master the head has merged merged into it too, each compared with that state;
when that merge cannot be made cleanly, the normal selection runs. Every test
file that failed there runs again. A release (VERSION changed) is not narrowed. Anything else named in the line fails this
script, so a wrong line never selects less.

    python scripts/tests_since.py --out FILE

writes FILE, ``{"base": "<ref or commit>", "also": ["tests/...", ...]}``, with
``"only": [paths]`` and ``"since"`` when narrowed or ``"why"`` when it could not
be, and prints the same in words. In GitHub Actions the pull request is read from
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
_VERDICTS = ("Python PR gate (lock, hygiene, ruff, affected tests)", "Python PR gate, Windows (affected tests)")
#: What :func:`main` prints; the run of a later commit is followed back by it.
_SELECTED_FROM = re.compile(r"tests are selected from ([0-9a-f]{40}|origin/master)\b")
_NARROWED_TO = re.compile(r"tests are narrowed to the changes since ([0-9a-f]{40})\b")
#: How many runs back a commit is followed to the one with the whole matrix.
_CHAIN = 5
#: The same for narrowing, where every later push adds a run.
_NARROW_CHAIN = 25
_STAMP = re.compile(r"^\S+Z ")
_ANSI = re.compile(r"\x1b\[[0-9;]*m")
#: A traceback line of pytest that names a place in a test file.
_PLACE = re.compile(r"^(tests[\\/][\w\\/.\-]*test_[\w.\-]+\.py):\d+: ")
#: A line of pytest's summary, or of a worker that died, naming a file under tests/.
_SUMMARY = re.compile(r"(?:^(?:FAILED|ERROR) |crashed while running ')(tests[\\/][^\s:']+\.py)")


class Refused(Exception):
    """The named commit does not count; the message says why."""


class Unclear(Exception):
    """A later push cannot be narrowed; the message says why."""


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


def _git(*args: str) -> str:
    # commit-tree needs an author and a committer; a CI checkout has none configured.
    who = {f"GIT_{role}_{key}": "tests-since@invalid" for role in ("AUTHOR", "COMMITTER") for key in ("NAME", "EMAIL")}
    return subprocess.run(["git", "-C", str(REPO), *args], check=True, capture_output=True,
                          text=True, encoding="utf-8", errors="replace", env={**os.environ, **who}).stdout


def narrowed(named: str, head: str, master: str = MASTER) -> tuple[str, list[str]]:
    """``(commit, paths)``: *commit* holds *named* with the *master* of the
    checkout merged in; *paths* are what the pull request changed since. Raises
    :class:`Unclear` on several merge bases, a base that moved back, a conflict
    or a failed git command."""
    try:
        bases = [_git("merge-base", "--all", master, commit).split() for commit in (named, head)]
        if any(len(found) != 1 for found in bases):
            raise Unclear("there is more than one merge base with master")
        before, after = bases[0][0], bases[1][0]
        _git("merge-base", "--is-ancestor", before, after)
        tree = _git("merge-tree", "--write-tree", "--no-messages", f"--merge-base={before}", named, after)
        commit = _git("commit-tree", tree.split()[0], "-p", after, "-m", "narrowing base").strip()
        paths = _git("diff", "--no-renames", "--name-only", "-z", commit, head).split("\0")
        # The checkout is the merge of the head into master, which may have moved on.
        seen = _git("merge-base", master, "HEAD").strip()
        if seen != after:
            tree = _git("merge-tree", "--write-tree", "--no-messages", f"--merge-base={after}", commit, seen)
            commit = _git("commit-tree", tree.split()[0], "-p", seen, "-m", "narrowing base").strip()
            paths += _git("diff", "--no-renames", "--name-only", "-z", commit, "HEAD").split("\0")
    except subprocess.CalledProcessError as e:
        if "merge-tree" in e.cmd and e.returncode == 1:
            raise Unclear("master does not merge cleanly into the named commit") from e
        raise Unclear(f"git {e.cmd[3]} ended with {e.returncode}") from e
    return commit, sorted(set(filter(None, paths)))


def _is_release(head: str) -> bool:
    """Whether the pull request at *head* changes VERSION."""
    return bool(_git("diff", "--name-only", f"{MASTER}...{head}", "--", "VERSION").strip())


def failed_files(log: str) -> set[str]:
    """The test files a job log names as failed (traceback, summary line or dead
    worker). Raises :class:`Refused` when one names another file under tests/."""
    found = set()
    for line in log.splitlines():
        line = _ANSI.sub("", _STAMP.sub("", line))
        match = _PLACE.match(line) or _SUMMARY.search(line)
        if match:
            path = match.group(1).replace("\\", "/")
            if not path.rsplit("/", 1)[-1].startswith("test_"):
                raise Refused(f"a failure names {path}, which is no test file")
            found.add(path)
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


def _nothing_ran(jobs: list[dict]) -> bool:
    """Whether the per pull request run of *jobs* passed with no test selected."""
    ended = {j.get("name"): j.get("conclusion") for j in jobs}
    return (all(ended.get(name) == "success" for name in _VERDICTS)
            and all(j.get("conclusion") == "skipped" for j in jobs
                    if str(j.get("name", "")).startswith("Python PR gate, tests (")))


def _continues(jobs: list[dict], repo: str, api) -> tuple[bool, str] | None:
    """Whether the run of *jobs* narrowed its selection, and the commit or
    ``origin/master`` it selected from; None when its plan job did not succeed
    or says neither."""
    plan = next((j for j in jobs if str(j.get("name", "")).startswith(_PLAN)), None)
    if plan is None or plan.get("conclusion") != "success":
        return None
    log = api(f"/repos/{repo}/actions/jobs/{plan['id']}/logs", text=True)
    found = ({(False, start) for start in _SELECTED_FROM.findall(log)}
             | {(True, start) for start in _NARROWED_TO.findall(log)})
    return found.pop() if len(found) == 1 else None


def _counts(jobs: list[dict], sha: str, repo: str, api, chain: int, per_pr: bool, walked: set[str]) -> bool:
    """Whether the per pull request run *jobs* of *sha* counts; *walked* takes
    the commits already followed. Without *per_pr* a matrix must be behind it."""
    before = _continues(jobs, repo, api)
    if before is None or before[1] == sha:
        return False
    was_narrowed, start = before
    if not per_pr and (was_narrowed or start == MASTER):
        return False
    if start == MASTER:
        return True
    if not chain or start in walked:
        return False
    walked.add(start)
    try:
        failed_at(start, repo, api, chain - 1, per_pr)
    except Refused:
        if not per_pr:
            raise
        return False
    return True


def failed_at(sha: str, repo: str, api=_api, chain: int = _CHAIN, per_pr: bool = False) -> list[str]:
    """The test files that failed in the finished matrix run of *sha*, or in
    the run of *sha* that selected its tests from a commit for which this
    holds, at most *chain* runs back. Raises :class:`Refused` when there is no
    such run or a failed shard names none. Without *per_pr*, what this accepts,
    with the runs it leads back to, is the whole suite. With it, a per pull
    request run from origin/master or a narrowed one counts too, a cancelled run
    does not, and the files are those that failed in any finished run of *sha*."""
    runs = api(f"/repos/{repo}/actions/workflows/{WORKFLOW}/runs?head_sha={sha}&per_page=50")
    files: set[str] = set()
    counted, walked = False, set()
    for run in runs.get("workflow_runs", []):
        if run.get("head_sha") != sha or (per_pr and run.get("conclusion") == "cancelled"):
            continue
        jobs, page = [], 1
        while True:
            part = api(f"/repos/{repo}/actions/runs/{run['id']}/jobs?per_page=100&page={page}")
            jobs += part.get("jobs", [])
            if len(part.get("jobs", [])) < 100:
                break
            page += 1
        shards, counts = _matrix(jobs), True
        if shards is None:
            shards = _matrix(jobs, gate=True) if chain or per_pr else None
            if shards is None and per_pr and _nothing_ran(jobs):
                shards = []
            if shards is None:
                continue
            counts = counted or _counts(jobs, sha, repo, api, chain, per_pr, walked)
            if not counts and not per_pr:
                continue
        for job in shards:
            if job["conclusion"] == "success":
                continue
            named = failed_files(api(f"/repos/{repo}/actions/jobs/{job['id']}/logs", text=True))
            if not named:
                raise Refused(f"{job['name']} failed at {sha[:12]} and its log names no test file")
            files |= named
        if not per_pr:
            return sorted(files)
        counted = counted or counts
    if counted:
        return sorted(files)
    raise Refused(f"no finished test matrix on {' and '.join(OSES)} for {sha[:12]}")


def resolve(event: dict, repo: str, api=_api, is_ancestor=_is_ancestor, narrow=narrowed,
            released=_is_release) -> dict:
    """``{"base", "also"}`` for the pull request *event*; ``"only"``, ``"since"`` or ``"why"``."""
    sha = named_commit((event.get("pull_request") or {}).get("body"))
    if sha is None:
        return {"base": MASTER, "also": []}
    if not is_ancestor(sha):
        raise Refused(f"{sha[:12]} is not part of this pull request")
    head = (event.get("pull_request") or {}).get("head", {}).get("sha", "")
    try:
        whole = failed_at(sha, repo, api)
    except Refused:
        whole = None
    failed = failed_at(sha, repo, api, _NARROW_CHAIN, per_pr=True) if whole is None else whole
    also = [f for f in failed if (REPO / f).is_file()]
    if whole is not None:
        return {"base": sha, "also": also}
    if released(head):
        return {"base": MASTER, "also": also, "why": "a release is never narrowed"}
    try:
        commit, paths = narrow(sha, head)
    except Unclear as why:
        return {"base": MASTER, "also": also, "why": str(why)}
    return {"base": commit, "also": also, "only": paths, "since": sha}


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    ap.add_argument("--out", type=Path, required=True, metavar="FILE")
    args = ap.parse_args(argv)
    try:
        event = json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_text(encoding="utf-8"))
        result = resolve(event, os.environ["GITHUB_REPOSITORY"])
    except (Refused, KeyError, OSError, ValueError, subprocess.CalledProcessError) as e:
        print(f"::error::tests since: {e if isinstance(e, Refused) else f'{type(e).__name__}: {e}'}")
        return 1
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result), encoding="utf-8")
    if "since" in result:
        said = f"tests are narrowed to the changes since {result['since']}"
    else:
        said = f"tests are selected from {result['base']}" + (f": {result['why']}" if "why" in result else "")
    print(said + (f", plus the files that failed there: {', '.join(result['also'])}" if result["also"] else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
