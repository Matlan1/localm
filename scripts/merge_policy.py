#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Decide whether a pull request may merge, as the `merge-policy` job in
.github/workflows/ci.yml: the one check that sums up the others.

The job runs on every pull_request once the jobs of JOBS have finished,
whatever their results, and passes only when:

  - mutation-scope succeeded, and no needed job failed or was cancelled;
  - each job of SCOPED succeeded, or was skipped after mutation-scope decided that
    the pull request does not need it or that its earlier green still holds
    (``--scope``, the decisions of scripts/ci_scope.py);
  - mutation-test succeeded when mutation-scope selected any mutation shard
    (``--mutation-modules``, a JSON list of module stems): a change that
    touches a mutation-tested module never merges without that module's
    result. With no shard selected a skipped mutation-test is neutral;
  - without the `full-ci` label: python-pr-gate-plan succeeded, or was skipped after
    mutation-scope decided that nothing reads the changed files; the results of its
    shards in ``--shards`` are, on each system, what the ``--plan`` file asks for
    (run_affected_tests.collect), python-pr-gate-shard succeeded, or was skipped
    under a plan that has no test, and the change is not a final release (VERSION is unchanged, or
    names a beta such as 1.2.3b1), or the pull request is tested from a
    commit whose two-platform matrix finished (``--since``, the file
    scripts/tests_since.py wrote);
  - with the `full-ci` label: the test matrix and gui-tests succeeded, and the two
    python-pr-gate jobs were skipped; their files are not looked at.

The two-platform matrix runs at a final release, not on an ordinary pull
request: a final release PR (one that changes VERSION to a version without a
beta suffix) without the label fails with the label named, every other PR merges
without it. A failed or missing result, and a skip nobody decided, never read as
a pass.

The summary also lists the matrix categories the change touches (CATEGORIES
below: the trust boundary, the plugin engine, inference/workers/the native
binding, packaging and installers, the CI workflows and gates) for the
release run to know what it covers; none of them blocks a merge. When a shard is
red the first line names its system, its number and its failed tests, and links
to its job.

    python scripts/merge_policy.py --full-ci false \
        --result python-pr-gate-plan=success --result python-pr-gate-shard=success \
        --plan plan.json --shards shard-out --result lint=success \
        --result window-tests=skipped \
        --result gui-tests=skipped --result test=skipped --result proxy-tests=skipped \
        --result voice-stack=skipped --result optional-stacks=skipped \
        --result real-update=skipped \
        --scope '{"lint": {"ubuntu-latest": "run"}, ...}' \
        --result mutation-scope=success --result mutation-test=skipped         [--mutation-modules '["auth"]'] [--files ...]

The verdict, the results and the matched categories are printed, and appended
to the file named by GITHUB_STEP_SUMMARY when that variable is set. Exit
status 0 is a pass, 1 a fail.

Stdlib only, apart from tests/_shard.py, which needs pytest; imports
scripts/affected_tests.py, scripts/ci_scope.py, scripts/run_affected_tests.py and
scripts/tests_since.py.
"""

from __future__ import annotations

import argparse
import http.client
import json
import os
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent
REPO = SCRIPTS.parent
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import affected_tests  # noqa: E402
import ci_scope  # noqa: E402
import run_affected_tests  # noqa: E402
import tests_since  # noqa: E402

LABEL = "full-ci"
#: The jobs that run only when mutation-scope decided so.
SCOPED = ("lint", "window-tests", "gui-tests", "proxy-tests", "voice-stack", "optional-stacks", "real-update")
PLAN, SHARD = GATE = (ci_scope.PLAN, "python-pr-gate-shard")
JOBS = (*GATE, *SCOPED, "test", "mutation-scope", "mutation-test")
ALWAYS_REQUIRED = ("mutation-scope",)
LABELLED_REQUIRED = ("test", "gui-tests")
UNLABELLED_REQUIRED = (PLAN,)
RELEASE = "release"
BETA = re.compile(r"\d+(?:\.\d+)*b\d+")

# Category -> patterns. `**` matches across directories, `*` and `?` within
# one path segment, a leading `!` excludes what it matches from the category.
# Only RELEASE blocks a merge; the others are reported.
CATEGORIES: dict[str, tuple[str, ...]] = {
    RELEASE: ("VERSION",),
    "trust boundary (auth, scopes, TLS, bind handling, network policy, path safety, config)": (
        "localm/auth.py",
        "localm/scopes.py",
        "localm/tls.py",
        "localm/bindhost.py",
        "localm/netlisten.py",
        "localm/portmux.py",
        "localm/netpolicy.py",
        "localm/netpin.py",
        "localm/pathsafe.py",
        "localm/config.py",
    ),
    "plugin engine and contract": ("localm/plugins/*.py",),
    "inference, workers and the native binding": (
        "localm/inference/**",
        "!localm/inference/routes/**",
        "localm/_mp_spawn.py",
        "localm/_torch_gpu_probe.py",
        "localm/setup_llama/**",
        "runtime/**",
    ),
    "packaging and installers": (
        "pyproject.toml",
        "uv.lock",
        "install.sh",
        "setup.sh",
        "setup.bat",
        "setup-gui.sh",
        "setup-gui.bat",
        "installer/**",
        "launcher.pyw",
        "localm-launcher.bat",
        "localm-launcher.sh",
        "localm.bat",
        "localm.sh",
        "localm.py",
        "rollback.bat",
        "rollback.sh",
        "localm/__main__.py",
        "localm/_venvguard.py",
        "localm/install_manifest.py",
        "localm/updater.py",
        "localm/_apply_update.py",
    ),
    "CI workflows and gates": (
        ".github/workflows/**",
        "scripts/affected_tests.py",
        "scripts/run_affected_tests.py",
        "scripts/tests_since.py",
        "scripts/merge_policy.py",
        "scripts/ci_scope.py",
        "scripts/check_coverage_floors.py",
    ),
}


def _pattern_regex(pattern: str) -> re.Pattern[str]:
    out = []
    i = 0
    while i < len(pattern):
        ch = pattern[i]
        if pattern.startswith("**", i):
            out.append(".*")
            i += 2
        elif ch == "*":
            out.append("[^/]*")
            i += 1
        elif ch == "?":
            out.append("[^/]")
            i += 1
        else:
            out.append(re.escape(ch))
            i += 1
    return re.compile("".join(out) + r"\Z")


def matches(path: str, patterns: tuple[str, ...]) -> bool:
    """Whether *path* is in the category *patterns* describe: it matches an
    inclusion pattern and no exclusion (`!`) pattern."""
    path = path.replace("\\", "/")
    included = excluded = False
    for pattern in patterns:
        if pattern.startswith("!"):
            excluded = excluded or bool(_pattern_regex(pattern[1:]).match(path))
        else:
            included = included or bool(_pattern_regex(pattern).match(path))
    return included and not excluded


def classify(changed: list[str]) -> dict[str, list[str]]:
    """Category -> the changed paths in it, for the categories with a match,
    in CATEGORIES order."""
    found: dict[str, list[str]] = {}
    for name, patterns in CATEGORIES.items():
        hits = sorted({p.replace("\\", "/") for p in changed if matches(p, patterns)})
        if hits:
            found[name] = hits
    return found


@dataclass
class Gate:
    """What the plan and the results of its shards say."""

    problems: list[str]                         # why it fails, a red shard first
    notes: list[str] = field(default_factory=list)
    tests: bool = True                          # the plan has a test to run


def _shard_jobs() -> dict[tuple[str, int], dict]:
    """``{(runner, shard): job}`` of this run as GitHub lists them, each as it ended
    last; empty, with a warning, when GitHub does not answer."""
    try:
        jobs = tests_since._jobs({"id": os.environ["GITHUB_RUN_ID"]}, os.environ["GITHUB_REPOSITORY"], tests_since._api)
        found = [(tests_since._SHARD.fullmatch(str(job.get("name", ""))), job) for job in jobs]
        return {(m["os"], int(m["i"])): job for m, job in found if m and m["gate"]}
    except (OSError, ValueError, KeyError, AttributeError, http.client.HTTPException) as e:
        print(f"::warning::the shard jobs could not be read, the links go to the run: {e!r}")
        return {}


def _text(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace") if path.is_file() else ""


def red_shards(plan: dict, shards: Path) -> dict[tuple[str, int], str]:
    """A line for each shard of *plan* that did not end in success: its system, its
    number, its failed tests and a link. How GitHub says the job ended goes before
    the shard's files, which can be those of an earlier attempt."""
    env, jobs, lines = os.environ, _shard_jobs(), {}
    run = f"{env.get('GITHUB_SERVER_URL', '')}/{env.get('GITHUB_REPOSITORY', '')}/actions/runs/{env.get('GITHUB_RUN_ID', '')}"
    for system in (runner for runner, _ in run_affected_tests.PLATFORMS.values()):
        for i in range(1, plan["count"] + 1) if run_affected_tests.has_tests(plan, system) else ():
            job = jobs.get((system, i), {})
            ended = job.get("conclusion") or _text(shards / system / f"status-{i}.txt").strip() or "without a result"
            if ended == "success":
                continue
            failed = sorted(tests_since.outcomes(_text(shards / system / f"results-{i}.jsonl"))[1]) if ended == "failure" else []
            what = (failed[0] + (f" and {len(failed) - 1} more" if failed[1:] else "") if failed
                    else f"ended {ended}, no failed test recorded")
            name = system.removesuffix("-latest").replace("ubuntu", "Linux").capitalize()
            lines[system, i] = f"{name}, shard {i} of {plan['count']}: {what} ([job]({job.get('html_url') or run}))"
    return lines


def read_gate(plan_path: Path, shards: Path, shard_result: str) -> Gate:
    """The plan at *plan_path* and the results of its shards, one folder of *shards*
    for each runner. *shard_result* is how the shard jobs ended together."""
    plan, problem = run_affected_tests.load_plan(plan_path)
    if plan is None:
        return Gate([problem])
    gate = Gate([], tests=False)
    for system in (runner for runner, _ in run_affected_tests.PLATFORMS.values()):
        problems, notes = run_affected_tests.collect(shards / system, plan_path, system)
        gate.problems += [f"{system}: {p}" for p in problems]
        gate.notes += [f"{system}: {n}" for n in notes]
        gate.tests = gate.tests or run_affected_tests.has_tests(plan, system)
    if plan["mode"] == "selected" and (gate.problems or shard_result != "success"):
        red = red_shards(plan, shards)
        # What the status file of a shard named above says is left out.
        gate.problems = [*red.values(), *(p for p in gate.problems if not any(
            p.startswith(f"{system}: shard {i} ended ") for system, i in red))]
    return gate


@dataclass
class Verdict:
    """The decision and everything it was made from."""

    ok: bool
    reasons: list[str]                          # why it fails; empty on a pass
    full_ci: bool
    results: dict[str, str]                     # job -> result as reported
    categories: dict[str, list[str]] = field(default_factory=dict)
    mutation_modules: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    @property
    def is_release(self) -> bool:
        return RELEASE in self.categories


def decide(full_ci: bool, results: dict[str, str],
           categories: dict[str, list[str]],
           mutation_modules: list[str] | None = None, matrix_at: str = "",
           beta: bool = False, scope: dict[str, dict[str, str]] | None = None,
           gate: Gate | None = None) -> Verdict:
    """Apply the policy to the label state, the needed jobs' results, the
    matched categories and the mutation shards mutation-scope selected. *scope*
    is its decision on each job of SCOPED, ``{job: {system: answer}}``.
    *matrix_at* is the commit whose finished matrix the pull request's tests
    start from, "" when there is none. *beta* says that the version the change
    leaves in VERSION is a beta. *gate* is read_gate()'s answer; the label alone
    says that there is none."""
    state = {job: results.get(job, "missing") for job in JOBS}
    reasons: list[str] = []
    if full_ci:
        reasons += [f"{job}: {state[job]} (the label replaces it)" for job in GATE if state[job] == "success"]
    elif state[PLAN] == "success":
        gate = gate or Gate(["the plan and the results of the shards were not read"])
        reasons += gate.problems
        if gate.tests and state[SHARD] == "skipped":
            reasons.append(f"{SHARD}: skipped (the plan has tests to run)")
    for job in JOBS:
        if state[job] not in ("success", "skipped"):
            reasons.append(f"{job}: {state[job]}")
    nothing_reads = (scope or {}).get(PLAN) == {ci_scope.LINUX: ci_scope.NOT_NEEDED}
    for job in (*ALWAYS_REQUIRED, *(LABELLED_REQUIRED if full_ci else UNLABELLED_REQUIRED)):
        if state[job] == "skipped" and not (job == PLAN and nothing_reads):
            reasons.append(f"{job}: skipped (must be success on "
                           f"{'a labelled' if full_ci else 'an unlabelled'} PR)")
    for job in SCOPED if state["mutation-scope"] == "success" else ():
        answers = (scope or {}).get(job)
        if not isinstance(answers, dict) or not answers:
            reasons.append(f"{job}: mutation-scope decided nothing about it")
        elif state[job] == "skipped" and not all(
                answer == ci_scope.NOT_NEEDED or str(answer).startswith(ci_scope.GREEN_AT)
                for answer in answers.values()):
            reasons.append(f"{job}: skipped (this pull request needs it)")
    if mutation_modules and state["mutation-test"] != "success":
        reasons.append(
            f"mutation-test: {state['mutation-test']} (must be success: this change "
            f"needs the mutation shards of {', '.join(mutation_modules)})")
    if not full_ci and not matrix_at and not beta and RELEASE in categories:
        reasons.append(
            f"this is a release ({', '.join(categories[RELEASE])} changed) and a release "
            f"runs the two-platform test matrix, which runs only on a pull request "
            f"labelled `{LABEL}`: add the label, and merge-policy passes on the run the "
            "label starts once the matrix is green")
    return Verdict(ok=not reasons, reasons=reasons, full_ci=full_ci, results=dict(results),
                   categories=categories, mutation_modules=list(mutation_modules or []),
                   notes=[] if gate is None or full_ci else gate.notes)


def is_beta(version: str) -> bool:
    """True for a version with a beta suffix, such as ``1.2.3b1``."""
    return BETA.fullmatch(version.strip()) is not None


def evaluate(full_ci: bool, results: dict[str, str], base: str,
             files: list[str] | None, mutation_modules: list[str] | None = None,
             matrix_at: str = "", version: str | None = None,
             scope: dict[str, dict[str, str]] | None = None, gate: Gate | None = None) -> Verdict:
    """The verdict for the change git reports since the merge base with *base*
    (or *files*). *version* is what VERSION holds after the change; None reads
    the file."""
    changed = files if files is not None else affected_tests.changed_files(base)[0]
    if version is None:
        version = (REPO / "VERSION").read_text(encoding="utf-8")
    return decide(full_ci, results, classify(changed), mutation_modules, matrix_at,
                  beta=is_beta(version), scope=scope, gate=gate)


def render_summary(verdict: Verdict) -> str:
    """Markdown for the step summary."""
    lines = [] if verdict.ok else [f"**FAIL**: {verdict.reasons[0]}", ""]
    lines += ["### Merge policy", ""]
    lines.append("**PASS**: this pull request may merge." if verdict.ok
                 else "This pull request may not merge yet:")
    for reason in verdict.reasons:
        lines.append(f"- {reason}")
    if verdict.notes:
        lines += ["", "Affected tests:", *(f"- {note}" for note in verdict.notes)]
    lines += ["", f"`{LABEL}` label: {'yes' if verdict.full_ci else 'no'}", "",
              "| job | result |", "| --- | --- |"]
    for job in JOBS:
        lines.append(f"| {job} | {verdict.results.get(job, 'missing')} |")
    lines.append("")
    lines.append("Mutation shards this change needs: "
                 + (", ".join(f"`{m}`" for m in verdict.mutation_modules) or "none"))
    lines.append("")
    if verdict.categories:
        lines.append("Matrix categories this change touches (the two-platform matrix runs at "
                     "release; only a release blocks here):")
        for name, files in verdict.categories.items():
            lines.append(f"- {name}: " + ", ".join(f"`{f}`" for f in files))
    else:
        lines.append("No changed file is in a matrix category.")
    return "\n".join(lines) + "\n"


def _parse_result(value: str) -> tuple[str, str]:
    job, sep, result = value.partition("=")
    if not sep or job not in JOBS:
        raise argparse.ArgumentTypeError(f"expected one of {', '.join(JOBS)} followed by "
                                         f"=<result>, got {value!r}")
    return job, result.strip().lower()


def _parse_modules(value: str) -> list[str]:
    try:
        data = json.loads(value)
    except ValueError as e:
        raise argparse.ArgumentTypeError(f"not JSON: {value!r} ({e})") from None
    if not isinstance(data, list) or not all(isinstance(m, str) and m for m in data):
        raise argparse.ArgumentTypeError(f"expected a JSON list of module stems, got {value!r}")
    return data


def _parse_scope(value: str) -> dict:
    """The decisions, or an empty object when mutation-scope wrote none."""
    try:
        data = json.loads(value or "{}")
    except ValueError as e:
        raise argparse.ArgumentTypeError(f"not JSON: {value!r} ({e})") from None
    if not isinstance(data, dict):
        raise argparse.ArgumentTypeError(f"expected a JSON object, got {value!r}")
    return data


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    ap.add_argument("--full-ci", choices=("true", "false"), required=True,
                    help=f"whether the pull request carries the `{LABEL}` label")
    ap.add_argument("--result", action="append", default=[], type=_parse_result,
                    metavar="JOB=RESULT", help="a needed job's result, e.g. lint=success")
    ap.add_argument("--base", default="origin/master",
                    help="ref the committed changes are diffed from (via merge-base)")
    ap.add_argument("--files", nargs="*", help="use these changed paths instead of git")
    ap.add_argument("--mutation-modules", type=_parse_modules, default=None, metavar="JSON",
                    help="the mutation shards mutation-scope selected, a JSON list of stems")
    ap.add_argument("--scope", type=_parse_scope, required=True, metavar="JSON",
                    help="what mutation-scope decided about each job (its `decisions` output)")
    ap.add_argument("--since", type=Path, metavar="FILE",
                    help="the file scripts/tests_since.py wrote")
    ap.add_argument("--plan", type=Path, metavar="FILE", help="the plan of python-pr-gate-plan")
    ap.add_argument("--shards", type=Path, metavar="DIR",
                    help="the results of its shards, one folder for each runner")
    ap.add_argument("--version", help="use this version instead of the VERSION file")
    args = ap.parse_args(argv)
    if args.mutation_modules is None:
        ap.error("--mutation-modules is required (mutation-scope's `modules` output)")
    matrix_at = ""
    if args.since is not None:
        since = json.loads(args.since.read_text(encoding="utf-8"))
        # A narrowed selection has no matrix behind it.
        base = since["base"]
        matrix_at = "" if base == tests_since.MASTER or "only" in since else base
    full_ci, results = args.full_ci == "true", dict(args.result)
    gate = None
    if not full_ci and args.plan is not None and args.shards is not None and results.get(PLAN) == "success":
        gate = read_gate(args.plan, args.shards, results.get(SHARD, "missing"))
    verdict = evaluate(full_ci, results, args.base, args.files,
                       args.mutation_modules, matrix_at, args.version, args.scope, gate)
    for reason in verdict.reasons:
        print(f"::error::{reason}")
    run_affected_tests._publish(render_summary(verdict))
    return 0 if verdict.ok else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
