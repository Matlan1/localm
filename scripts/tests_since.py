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

A line may also name a commit with a finished per pull request shard, and
without a line the newest such commit is taken (cancelled runs included): the
push runs what differs between that commit and the head selects, what failed
there, and every test of its plan not passed yet, each named by node id. Not for a release
(VERSION changed).

    python scripts/tests_since.py --out FILE

writes FILE, ``{"base": "<ref>", "also": ["tests/...", ...]}``, and when narrowed
``"only"``, ``"since"``, ``"done"`` and ``"failed"`` (those of also), and prints the
same in words. In GitHub Actions the pull request is read from
GITHUB_EVENT_PATH and the API is asked with GITHUB_TOKEN (``actions: read``).

Stdlib only.
"""

from __future__ import annotations

import argparse
import http.client
import io
import json
import os
import re
import subprocess
import sys
import urllib.error
import urllib.request
import zipfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from save_whole import save_text  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
MASTER = "origin/master"
WORKFLOW = "ci.yml"
OSES = ("ubuntu-latest", "windows-latest")
#: The name of each runner in a plan's `parts`.
_PLATFORM = {"ubuntu-latest": "linux", "windows-latest": "win32"}
_LINE = re.compile(r"^\s*Tests already run at:\s*(\S+)\s*$", re.M | re.I)
_SHA = re.compile(r"[0-9a-f]{40}")
_SHARD = re.compile(r"(?P<gate>Python PR gate, )?tests \((?P<os>[a-z]+-latest), shard (?P<i>\d+)/(?P<n>\d+)\)")
_PLAN = "Python PR gate, plan"
#: What :func:`main` prints; the run of a later commit is followed back by it.
_SELECTED_FROM = re.compile(r"tests are selected from ([0-9a-f]{40})\b")
#: How many runs back a commit is followed to the one with the whole matrix.
_CHAIN = 5
#: How many commits of a pull request are searched for a finished shard.
_COMMITS = 40
_STAMP = re.compile(r"^\S+Z ")
_ANSI = re.compile(r"\x1b\[[0-9;]*m")
#: A traceback line of pytest that names a place in a test file.
_PLACE = re.compile(r"^(tests[\\/][\w\\/.\-]*test_[\w.\-]+\.py):\d+: ")
#: A line of pytest's summary, or of a worker that died, naming a file under tests/.
_SUMMARY = re.compile(r"(?:^(?:FAILED|ERROR) |crashed while running ')(tests[\\/][^\s:']+\.py)")
#: pytest's closing line and its counts.
_TOTALS = re.compile(r"\bin [\d.]+s\b")
_COUNT = re.compile(r"(\d+) (?:passed|failed|skipped|xfailed|xpassed)\b")


class Refused(Exception):
    """The named commit does not count; the message says why."""


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def _api(path: str, *, text: bool = False, raw: bool = False):
    """GET *path* of the GitHub API as JSON, as *text* or as *raw* bytes. A
    redirect (a job's log, an artifact) is followed without the token."""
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
    if raw:
        return body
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
    return subprocess.run(["git", "-C", str(REPO), *args], check=True, capture_output=True,
                          text=True, encoding="utf-8", errors="replace").stdout


def narrowed(named: str, head: str, master: str = MASTER) -> list[str]:
    """The files that differ between *named* and *head*, renames by master followed."""
    paths = _git("diff", "--no-renames", "--name-only", "-z", named, head).split("\0")
    base = _git("merge-base", master, head).strip()
    moved = _git("diff", "-M", "--diff-filter=R", "--name-status", "-z", base, "HEAD").split("\0")
    paths += [new for old, new in zip(moved[1::3], moved[2::3], strict=False) if old in paths]
    return sorted(set(filter(None, paths)))


def _is_release(head: str) -> bool:
    """Whether the pull request at *head* changes VERSION."""
    return bool(_git("diff", "--name-only", f"{MASTER}...{head}", "--", "VERSION").strip())


def failed_files(log: str) -> set[str]:
    """The test files a log names as failed; :class:`Refused` for another file under tests/."""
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


def outcomes(text: str) -> tuple[set[str], set[str]]:
    """``(passed, failed)`` node ids of a shard's results file (tests/_shard.py).
    Both are empty when pytest ended with an internal or usage error, or with
    status 1 and no failed test: something outside the tests failed. A torn or
    unknown line is no result."""
    passed, failed, status = set(), set(), None
    for line in text.splitlines():
        try:
            entry = json.loads(line)
        except ValueError:
            continue
        if isinstance(entry, dict):
            status = entry.get("exit")
        elif isinstance(entry, list) and len(entry) == 2 and entry[1] in ("passed", "failed"):
            (passed if entry[1] == "passed" else failed).add(str(entry[0]))
    if status in (3, 4) or (status == 1 and not failed):
        return set(), set()
    return passed - failed, failed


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


def _jobs(run: dict, repo: str, api) -> list[dict]:
    jobs, page = [], 1
    while True:
        part = api(f"/repos/{repo}/actions/runs/{run['id']}/jobs?per_page=100&page={page}").get("jobs", [])
        jobs += part
        if len(part) < 100:
            return jobs
        page += 1


def _ran_all(log: str, count: int) -> bool:
    """Whether the closing line of pytest in *log* accounts for *count* tests."""
    for line in reversed(log.splitlines()):
        line = _ANSI.sub("", _STAMP.sub("", line))
        if _TOTALS.search(line) and _COUNT.search(line):
            return "Interrupted:" not in log and sum(map(int, _COUNT.findall(line))) >= count
    return False


def _artifact(artifact_id: int | None, repo: str, api) -> dict[str, str]:
    """The files of an artifact's zip as text; empty when it cannot be had."""
    if artifact_id is None:
        return {}
    try:
        body = api(f"/repos/{repo}/actions/artifacts/{artifact_id}/zip", raw=True)
        with zipfile.ZipFile(io.BytesIO(body)) as archive:
            return {name: archive.read(name).decode("utf-8", errors="replace") for name in archive.namelist()}
    except (OSError, ValueError, KeyError, zipfile.BadZipFile, http.client.HTTPException):
        return {}


def _json(text: str | None):
    try:
        return json.loads(text or "")
    except ValueError:
        return None


def passed_at(sha: str, runs: list[dict], repo: str, api=_api) -> dict | None:
    """``{"carried": files, "failed": files, "red": node ids, "done": {os: node
    ids}}`` from *runs* of *sha*; None without a finished shard or a result."""
    plan_paths: set[str] = set()
    owed: dict[str, set[str]] = {name: set() for name in OSES}
    done: dict[str, set[str]] = {name: set() for name in OSES}
    seen: dict[str, set[str]] = {name: set() for name in OSES}
    failed: set[str] = set()
    owed_failures: set[str] = set()
    red: set[str] = set()
    red_on: dict[str, set[str]] = {name: set() for name in OSES}
    inherited: set[str] = set()
    cured: set[str] = set()
    whole: set[str] = set()
    scanned: set[str] = set()
    known: set[str] = set()
    finished = False
    unfinished: set[str] = set()
    for run in runs:
        artifacts = {a["name"]: a["id"] for a in
                     api(f"/repos/{repo}/actions/runs/{run['id']}/artifacts?per_page=100").get("artifacts", [])
                     if not a.get("expired")}
        plan = _json(_artifact(artifacts.get("pr-gate-plan"), repo, api).get("plan.json"))
        if not plan or plan.get("mode") not in ("selected", "nothing"):
            continue
        plan_paths |= set(plan["paths"])
        parts = plan.get("parts", {})
        here = {name: {p for part in parts[_PLATFORM[name]] for p in part} if parts else set(plan["paths"])
                for name in OSES}
        owed_failures |= set(plan.get("failed", []))
        inherited |= set(plan.get("red", []))
        scanned |= set(plan.get("scans", {}))
        for name in OSES:
            owed[name] |= here[name]
            done[name] |= set(plan.get("done", {}).get(name, []))
        finished = finished or plan["mode"] == "nothing"
        listed: dict[str, set[str]] = {name: set() for name in OSES}
        loaded: dict[str, set[str]] = {name: set() for name in OSES}
        for job in _jobs(run, repo, api):
            match = _SHARD.fullmatch(str(job.get("name", "")))
            if not match or not match["gate"] or match["os"] not in OSES:
                continue
            os_name, index = match["os"], int(match["i"])
            files = _artifact(artifacts.get(f"pr-gate-shard-{os_name}-{index}"), repo, api)
            ids = _json(files.get(f"ids-{index}.json"))
            selected = set(ids["selected"]) if ids else set()
            listed[os_name] |= selected
            seen[os_name] |= selected
            # A shard of whole files lists its own tests only, one of a split the total of all shards.
            loaded[os_name] |= set((ids or {}).get("files", []))
            if ids and (loaded[os_name] >= here[os_name] if "files" in ids
                        else len(listed[os_name]) == ids.get("all_total")):
                known.add(os_name)
            conclusion = job.get("conclusion")
            if conclusion == "failure":
                log = api(f"/repos/{repo}/actions/jobs/{job['id']}/logs", text=True)
                try:
                    named = failed_files(log)
                except Refused:
                    named = set()
                failed |= named
            results = files.get(f"results-{index}.jsonl")
            # Whether every test of the shard ran; without results only that counts.
            complete = conclusion == "success" or (results is None and conclusion == "failure"
                                                   and bool(named) and _ran_all(log, len(selected)))
            if not complete:
                unfinished.add(os_name)
            if results is not None:
                # Every test that has a result counts, however the job ended.
                passed, broken = outcomes(results)
                done[os_name] |= passed
                cured |= passed
                red |= broken
                red_on[os_name] |= broken
                finished = finished or bool(passed or broken)
                continue
            if not complete:
                continue
            if conclusion == "failure":
                whole |= named
            if ids:
                finished = True
                done[os_name] |= selected
    if not finished:
        return None
    if known >= set(OSES):
        # A test that is no longer collected cannot pass: it is forgotten.
        collected = set().union(*seen.values())
        judged = {i.split("::")[0] for i in collected} - scanned
        inherited = {i for i in inherited if i in collected or i.split("::")[0] not in judged}
    red |= {i for i in inherited - cured if i.split("::")[0] in plan_paths}
    failed |= {i.split("::")[0] for i in red}
    for name in OSES:
        done[name] = {i for i in done[name] if i not in red_on[name] and i.split("::")[0] not in whole}
    left = {i.split("::")[0] for name in OSES for i in seen[name] - done[name]}
    carried = plan_paths & left
    for name in set(OSES) - known:
        carried |= owed[name]
    for name in unfinished:
        carried |= owed[name] - {i.split("::")[0] for i in seen[name] | done[name]}
    # A failure a plan inherited stays one until its file has passed.
    return {"carried": carried, "failed": failed | (owed_failures & carried), "red": red,
            "done": {name: sorted(i for i in done[name] if i.split("::")[0] in carried) for name in OSES}}


def _commits(head: str) -> list[str]:
    """The commits of the pull request at *head* since master, the newest first."""
    base = _git("merge-base", MASTER, head).strip()
    return _git("rev-list", "--topo-order", f"--max-count={_COMMITS}", f"{base}..{head}").split()


def _runs_by_commit(event: dict, repo: str, api, sha: str | None) -> dict[str, list[dict]]:
    """``{commit: CI runs}`` of this repository's pull request branch, of *sha*
    alone when given; this run is left out."""
    ref = event["pull_request"]["head"]["ref"]
    query = f"head_sha={sha}" if sha else f"branch={ref}&event=pull_request"
    listed = api(f"/repos/{repo}/actions/workflows/{WORKFLOW}/runs?{query}&per_page=100")
    found: dict[str, list[dict]] = {}
    for run in listed.get("workflow_runs", []):
        ours = (run.get("head_repository") or {}).get("full_name") == repo and run.get("head_branch") == ref
        if ours and run.get("event") == "pull_request" and str(run["id"]) != os.environ.get("GITHUB_RUN_ID"):
            found.setdefault(run["head_sha"], []).append(run)
    return found


def resolve(event: dict, repo: str, api=_api, is_ancestor=_is_ancestor, narrow=narrowed,
            released=_is_release, commits=_commits) -> dict:
    """What :func:`main` writes for the pull request *event*."""
    pull = event.get("pull_request") or {}
    named = named_commit(pull.get("body"))
    normal = {"base": MASTER, "also": []}
    if named is not None:
        if not is_ancestor(named):
            raise Refused(f"{named[:12]} is not part of this pull request")
        try:
            return {"base": named, "also": [f for f in failed_at(named, repo, api) if (REPO / f).is_file()]}
        except Refused as e:
            no_matrix = e
    elif not pull.get("head", {}).get("ref"):
        return normal
    try:
        head = pull["head"]["sha"]
        if released(head):
            return {**normal, "why": "a release is never narrowed"}
        runs = _runs_by_commit(event, repo, api, named)
        for sha in [named] if named else commits(head):
            left = passed_at(sha, runs.get(sha, []), repo, api) if sha in runs else None
            if left is None:
                continue
            paths = narrow(sha, head)
            owed = left["carried"] | left["failed"]
            also = sorted(f for f in owed if (REPO / f).is_file())
            if owed - set(also) - set(paths):
                return {**normal, "why": f"{min(owed - set(also) - set(paths))} is gone"}
            done = {} if "tests/_shard.py" in paths else left["done"]
            return {"base": sha, "also": also, "failed": [f for f in also if f in left["failed"]],
                    "only": paths, "since": sha, "done": done, "red": sorted(left["red"])}
    except (OSError, ValueError, KeyError, http.client.HTTPException, subprocess.CalledProcessError) as why:
        if named is not None:
            raise
        return {**normal, "why": str(why)}
    if named is not None:
        raise Refused(f"no finished test shard for {named[:12]}, and {no_matrix}")
    return normal


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    ap.add_argument("--out", type=Path, required=True, metavar="FILE")
    args = ap.parse_args(argv)
    try:
        event = json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_text(encoding="utf-8"))
        result = resolve(event, os.environ["GITHUB_REPOSITORY"])
    except (Refused, KeyError, OSError, ValueError, http.client.HTTPException, subprocess.CalledProcessError) as e:
        print(f"::error::tests since: {e if isinstance(e, Refused) else f'{type(e).__name__}: {e}'}")
        return 1
    args.out.parent.mkdir(parents=True, exist_ok=True)
    save_text(args.out, json.dumps(result), encoding="utf-8")
    if "since" in result:
        said = (f"tests are narrowed to the changes since {result['since']}, plus {len(result['also'])} test "
                "file(s) that failed there or did not finish")
    else:
        said = f"tests are selected from {result['base']}" + (f": {result['why']}" if "why" in result else "")
        said += f", plus the files that failed there: {', '.join(result['also'])}" if result["also"] else ""
    print(said)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
