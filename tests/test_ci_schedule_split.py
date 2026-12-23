# SPDX-License-Identifier: AGPL-3.0-or-later
"""The nightly and weekly crons of .github/workflows/ci.yml.

The nightly cron runs exactly test, gui-tests, optional-stacks, lint,
voice-stack, proxy-tests and native-decode, behind the changes job that may skip
them; it fires on every day but Monday, when the weekly cron runs them. A pull request
without a label runs no pin-currency check. Each job's `if:` is evaluated here, from
the real workflow text, under each trigger, by a small evaluator for the
GitHub Actions expression subset the file uses.
"""

from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path

import pytest
import yaml

from tests._bash import bash_env, find_bash

REPO_ROOT = Path(__file__).resolve().parents[1]
_CI = REPO_ROOT / ".github" / "workflows" / "ci.yml"

NIGHTLY = "7 0 * * 0,2-6"
WEEKLY = "7 0 * * 1"

NIGHTLY_JOBS = {"test-shard", "test", "gui-tests", "optional-stacks", "lint", "voice-stack",
                "proxy-tests", "native-decode"}
GATE = "changes"
WEEKLY_JOBS = NIGHTLY_JOBS | {
    "abi-check", "comfyui-pin-check", "llama-rocm-pin-check",
    "mutation-scope", "mutation-run", "mutation-test", "web-search-canary", "voice-stack",
}

_TOKEN = re.compile(
    r"\s*(?:(?P<str>'[^']*')|(?P<op>&&|\|\||==|!=|[()!,])|(?P<name>[A-Za-z_][\w.*-]*))"
)


def _load() -> dict:
    wf = yaml.safe_load(_CI.read_text(encoding="utf-8"))
    wf["on"] = wf.pop(True, wf.get("on"))
    return wf


def _tokens(expr: str) -> list[tuple[str, str]]:
    out, pos = [], 0
    expr = expr.strip()
    while pos < len(expr):
        m = _TOKEN.match(expr, pos)
        assert m, f"cannot tokenise {expr[pos:]!r}"
        kind = m.lastgroup
        out.append((kind, m.group(kind)))
        pos = m.end()
    return out


class _Eval:
    """Recursive-descent evaluator: ||, &&, ==/!=, !, calls, strings, context
    paths. An unknown context path is null; null compares equal to ''."""

    def __init__(self, expr: str, ctx: dict):
        m = re.fullmatch(r"\s*\$\{\{(.*)\}\}\s*", expr, re.S)
        self.toks = _tokens(m.group(1) if m else expr)
        self.i = 0
        self.ctx = ctx

    def _peek(self):
        return self.toks[self.i] if self.i < len(self.toks) else (None, None)

    def _take(self):
        tok = self.toks[self.i]
        self.i += 1
        return tok

    def run(self) -> bool:
        value = self._or()
        assert self.i == len(self.toks), f"trailing tokens {self.toks[self.i:]}"
        return bool(value)

    def _or(self):
        left = self._and()
        while self._peek() == ("op", "||"):
            self._take()
            right = self._and()
            left = left or right
        return left

    def _and(self):
        left = self._cmp()
        while self._peek() == ("op", "&&"):
            self._take()
            right = self._cmp()
            left = left and right
        return left

    def _cmp(self):
        left = self._unary()
        while self._peek() in (("op", "=="), ("op", "!=")):
            op = self._take()[1]
            right = self._unary()
            same = (left or "") == (right or "")
            left = same if op == "==" else not same
        return left

    def _unary(self):
        if self._peek() == ("op", "!"):
            self._take()
            return not self._unary()
        return self._atom()

    def _atom(self):
        kind, text = self._take()
        if kind == "str":
            return text[1:-1]
        if (kind, text) == ("op", "("):
            value = self._or()
            assert self._take() == ("op", ")")
            return value
        assert kind == "name", (kind, text)
        if self._peek() == ("op", "("):
            self._take()
            args = []
            while self._peek() != ("op", ")"):
                args.append(self._or())
                if self._peek() == ("op", ","):
                    self._take()
            self._take()
            return self._call(text, args)
        return self.ctx.get(text)

    def _call(self, name: str, args: list):
        if name == "contains":
            haystack, needle = args
            return needle in (haystack or [])
        if name == "cancelled":
            return False
        raise AssertionError(f"unsupported function {name}")


def _scenario(event: str, schedule: str = "", labels: tuple = (), run_abi: bool = False,
              nightly: str = "") -> dict:
    return {
        "github.event_name": event,
        "github.event.schedule": schedule,
        "github.event.pull_request.labels.*.name": list(labels),
        "inputs.run_abi": run_abi or None,
        "inputs.nightly": nightly or None,
    }


def _needs(job: dict) -> list[str]:
    needs = job.get("needs", [])
    return [needs] if isinstance(needs, str) else needs


def _ancestors(jobs: dict, name: str) -> set[str]:
    found: set[str] = set()
    for need in _needs(jobs[name]):
        found |= {need} | _ancestors(jobs, need)
    return found


def _jobs_that_run(scenario: dict) -> set[str]:
    """The jobs that start. An `if` without a status function carries an implicit
    success(): every job before it in the needs chain must have run."""
    jobs = _load()["jobs"]
    ran: set[str] = set()
    for _ in range(len(jobs)):
        for name, job in jobs.items():
            if name in ran:
                continue
            ctx = dict(scenario)
            for need in _needs(job):
                ctx[f"needs.{need}.result"] = "success" if need in ran else "skipped"
            cond = job.get("if")
            checks_status = re.search(r"(cancelled|always)\(\)", str(cond))
            if not checks_status and not _ancestors(jobs, name) <= ran:
                continue
            if cond is None or _Eval(str(cond), ctx).run():
                ran.add(name)
    return ran


def test_the_workflow_has_exactly_a_nightly_and_a_weekly_cron():
    crons = [entry["cron"] for entry in _load()["on"]["schedule"]]
    assert sorted(crons) == sorted([NIGHTLY, WEEKLY])
    for cron in crons:
        minute = cron.split()[0]
        assert minute not in ("0", "30"), "keep scheduled runs off the top of the hour"


def test_no_other_workflow_shares_a_cron_slot():
    ours = {NIGHTLY, WEEKLY}
    checked = 0
    for path in sorted((REPO_ROOT / ".github" / "workflows").glob("*.yml")):
        if path == _CI:
            continue
        wf = yaml.safe_load(path.read_text(encoding="utf-8"))
        wf["on"] = wf.pop(True, wf.get("on"))
        if not isinstance(wf["on"], dict):
            continue
        for entry in wf["on"].get("schedule", []):
            checked += 1
            assert entry["cron"] not in ours, path.name
    assert checked >= 1


_DAILY_STARTS = {"cron": _scenario("schedule", NIGHTLY),
                 "dispatch": _scenario("workflow_dispatch", nightly="daily")}
_WEEKLY_STARTS = {"cron": _scenario("schedule", WEEKLY),
                  "dispatch": _scenario("workflow_dispatch", nightly="weekly")}


@pytest.mark.parametrize("start", sorted(_DAILY_STARTS))
def test_the_nightly_run_runs_exactly_the_matrix_jobs_and_lint(start):
    assert _jobs_that_run(_DAILY_STARTS[start]) == NIGHTLY_JOBS | {GATE}


@pytest.mark.parametrize("scenario", [*_DAILY_STARTS.values(), *_WEEKLY_STARTS.values()],
                         ids=["daily cron", "daily dispatch", "weekly cron", "weekly dispatch"])
def test_a_run_the_gate_says_no_to_runs_only_the_gate(scenario):
    assert _jobs_that_run({**scenario, "needs.changes.outputs.run": "false"}) == {GATE}


@pytest.mark.parametrize("answer", ["true", "", None])
def test_a_nightly_run_without_a_no_from_the_gate_runs_everything(answer):
    scenario = {**_scenario("schedule", NIGHTLY), "needs.changes.outputs.run": answer}
    assert _jobs_that_run(scenario) == NIGHTLY_JOBS | {GATE}


@pytest.mark.parametrize("event,schedule", [
    ("workflow_dispatch", ""), ("pull_request", ""), ("push", ""),
])
def test_the_gate_runs_on_no_other_trigger(event, schedule):
    assert GATE not in _jobs_that_run(_scenario(event, schedule))


def test_the_evaluator_skips_a_job_behind_a_skipped_one_without_a_status_function():
    """Control: the implicit success() that would drop a gated job on a pull request."""
    jobs = {"a": {"if": "github.event_name == 'schedule'"}, "b": {"needs": "a"},
            "c": {"needs": "b", "if": "!cancelled()"}}
    assert _ancestors(jobs, "c") == {"a", "b"}


@pytest.mark.parametrize("start", sorted(_WEEKLY_STARTS))
def test_the_weekly_run_runs_everything_it_ran_before_the_split(start):
    assert _jobs_that_run(_WEEKLY_STARTS[start]) == WEEKLY_JOBS | {GATE}


def test_every_weekly_only_job_is_absent_from_the_nightly_run():
    nightly = _jobs_that_run(_scenario("schedule", NIGHTLY))
    for job in WEEKLY_JOBS - NIGHTLY_JOBS:
        assert job not in nightly, job


def test_a_dispatch_still_runs_the_weekly_only_jobs_except_the_opt_in_abi_check():
    ran = _jobs_that_run(_scenario("workflow_dispatch"))
    assert ran >= WEEKLY_JOBS - {"abi-check"}
    assert "abi-check" not in ran
    assert "abi-check" in _jobs_that_run(_scenario("workflow_dispatch", run_abi=True))


def test_the_push_trigger_runs_the_same_jobs_as_before_the_split():
    assert _jobs_that_run(_scenario("push")) == {
        "abi-check", "comfyui-pin-check", "llama-rocm-pin-check"}


@pytest.mark.parametrize("labels,expected_present,expected_absent", [
    ((), {"lint", "python-pr-gate-plan", "python-pr-gate", "python-pr-gate-windows", "voice-stack",
          "proxy-tests", "gui-tests", "optional-stacks", "merge-policy", "native-decode"},
     {"test", "comfyui-pin-check", "llama-rocm-pin-check"}),
    (("full-ci",), {"lint", "test", "gui-tests", "optional-stacks", "merge-policy"},
     {"python-pr-gate-plan", "python-pr-gate", "python-pr-gate-windows"}),
])
def test_pull_request_behaviour_is_unchanged_by_the_schedule_split(labels, expected_present, expected_absent):
    ran = _jobs_that_run(_scenario("pull_request", labels=labels))
    assert expected_present <= ran
    assert not (expected_absent & ran)


def test_the_concurrency_group_separates_the_two_crons():
    group = _load()["concurrency"]["group"]
    assert "github.event.schedule" in group


def test_the_evaluator_fires_a_job_that_runs_on_every_schedule():
    """Control: an `if` without the weekly term is reported as running nightly."""
    ctx = _scenario("schedule", NIGHTLY)
    assert _Eval("github.event_name == 'schedule'", ctx).run()
    assert not _Eval(
        "github.event_name == 'schedule' && github.event.schedule == '7 0 * * 1'", ctx).run()


def test_the_voice_stack_runs_its_steps_on_a_pull_request_only_for_voice_changes():
    steps = _load()["jobs"]["voice-stack"]["steps"]
    scope = next(s for s in steps if s.get("id") == "scope")
    assert steps[0]["with"]["fetch-depth"] == 2
    assert "git diff --name-only HEAD^1 HEAD" in scope["run"]
    for path in (r"localm/voice\.py", "localm/plugins/builtin/voice/", r"pyproject\.toml", r"uv\.lock"):
        assert path in scope["run"], path
    after = steps[steps.index(scope) + 1:]
    gated = [s for s in after if s.get("if") == "steps.scope.outputs.run == 'true'"]
    assert len(gated) == len(after) - 1, "every step after the scope check is gated, except the whisper smoke"


def test_the_optional_stacks_run_their_steps_on_a_pull_request_for_dependency_changes():
    steps = _load()["jobs"]["optional-stacks"]["steps"]
    scope = next(s for s in steps if s.get("id") == "scope")
    assert steps[0]["with"]["fetch-depth"] == 2
    assert "git diff --name-only HEAD^1 HEAD" in scope["run"]
    assert scope["env"]["FULL_CI"] == "${{ contains(github.event.pull_request.labels.*.name, 'full-ci') }}"
    assert '[ "$FULL_CI" = "true" ]' in scope["run"]
    for path in (r"pyproject\.toml", r"uv\.lock", ".github/requirements/", r"\.github/workflows/ci\.yml"):
        assert path in scope["run"], path
    after = steps[steps.index(scope) + 1:]
    assert after and all(s.get("if") == "steps.scope.outputs.run == 'true'" for s in after)


def test_the_proxy_tests_run_on_a_pull_request_only_for_proxy_changes():
    steps = _load()["jobs"]["proxy-tests"]["steps"]
    scope = next(s for s in steps if s.get("id") == "scope")
    assert steps[0]["with"]["fetch-depth"] == 2
    assert "tools/bugreport-proxy/" in scope["run"]
    for path in (r"localm/bugreport/assembly\.py", r"scripts/report_issue\.(py|ps1)", r"report-issue\.sh",
                 "tests/fixtures/bugreport_contract/"):
        assert path in scope["run"], path
    run = next(s for s in steps if s.get("name") == "Proxy tests")
    assert run["if"] == "steps.scope.outputs.run == 'true'"
    assert "tools/bugreport-proxy/worker.test.mjs" in run["run"]
    assert "tests-js/bugreport-proxy-worker.test.mjs" in run["run"]


def _gui_scope(tmp_path, host, changed, *, event="pull_request", full_ci="false", git_exit=0):
    """(exit code, `run` output) of the gui-tests scope step, run by bash as the
    runner does, on *host* with a `git` that prints *changed* and exits *git_exit*."""
    bash = find_bash()
    if bash is None:
        pytest.skip("needs bash (on Windows, Git for Windows' bash)")
    scope = next(s for s in _load()["jobs"]["gui-tests"]["steps"] if s.get("id") == "scope")
    shims = tmp_path / "bin"
    shims.mkdir()
    (tmp_path / "changed").write_text("".join(f"{p}\n" for p in changed), encoding="utf-8", newline="\n")
    git = shims / "git"
    git.write_text("#!/bin/sh\n"
                   '[ "$*" = "diff --name-only HEAD^1 HEAD" ] || exit 97\n'
                   f'cat "{(tmp_path / "changed").as_posix()}"\nexit {git_exit}\n', encoding="utf-8", newline="\n")
    git.chmod(0o755)
    out = tmp_path / "out"
    env = bash_env(dict(os.environ, EVENT=event, FULL_CI=full_ci, HOST_OS=host, GITHUB_OUTPUT=out.as_posix(),
                        PATH=shims.as_posix() + os.pathsep + os.environ["PATH"]))
    proc = subprocess.run([bash, "--noprofile", "--norc", "-eo", "pipefail", "-c", scope["run"]],
                          capture_output=True, text=True, env=env, timeout=60)
    return proc.returncode, out.read_text(encoding="utf-8").strip() if out.exists() else None


_GUI_FILE = "localm/plugins/gui/static/app/chat.js"
_MANY = [_GUI_FILE] + [f"docs/page-{i}.md" for i in range(20000)]


@pytest.mark.parametrize("changed,windows,linux", [
    ([_GUI_FILE], "true", "true"),
    (["tests-js/chat.test.mjs"], "true", "true"),
    (["package.json"], "true", "true"),
    (["CHANGELOG.md", _GUI_FILE], "true", "true"),
    (["CHANGELOG.md"], "false", "true"),
    (["CHANGELOG.md", "localm/config.py"], "false", "true"),
    (["localm/config.py"], "false", "false"),
    ([], "false", "false"),
    (_MANY, "true", "true"),
], ids=["gui", "gui-test", "package", "changelog-and-gui", "changelog", "changelog-and-python", "python", "nothing",
        "many-files"])
def test_the_gui_tests_run_on_both_hosts_for_a_gui_change(tmp_path, changed, windows, linux):
    for host, expected in (("Windows", windows), ("Linux", linux)):
        folder = tmp_path / host
        folder.mkdir()
        assert _gui_scope(folder, host, changed) == (0, f"run={expected}"), host


@pytest.mark.parametrize("event,full_ci", [("pull_request", "true"), ("schedule", "false"),
                                           ("workflow_dispatch", "false")])
@pytest.mark.parametrize("host", ["Windows", "Linux"])
def test_the_gui_tests_run_whatever_changed_with_the_label_and_on_every_other_trigger(tmp_path, host, event, full_ci):
    assert _gui_scope(tmp_path, host, ["localm/config.py"], event=event, full_ci=full_ci) == (0, "run=true")


@pytest.mark.parametrize("host", ["Windows", "Linux"])
def test_a_failed_diff_fails_the_gui_tests_job(tmp_path, host):
    code, run = _gui_scope(tmp_path, host, [], git_exit=128)
    assert code != 0
    assert run is None


def test_every_gui_tests_step_after_the_scope_check_is_gated_by_it():
    steps = _load()["jobs"]["gui-tests"]["steps"]
    scope = next(s for s in steps if s.get("id") == "scope")
    assert steps[0]["with"]["fetch-depth"] == 2
    after = steps[steps.index(scope) + 1:]
    assert after and all("steps.scope.outputs.run == 'true'" in s.get("if", "") for s in after)


def test_the_native_decode_runs_its_steps_on_a_pull_request_only_for_gguf_backend_changes():
    job = _load()["jobs"]["native-decode"]
    assert job["strategy"]["matrix"]["os"] == ["windows-latest", "ubuntu-latest"]
    steps = job["steps"]
    scope = next(s for s in steps if s.get("id") == "scope")
    assert steps[0]["with"]["fetch-depth"] == 2
    assert "git diff --name-only HEAD^1 HEAD" in scope["run"]
    for path in ("localm/inference/backends/llamacpp/", r"tests/test_abort_callback_real_gguf\.py",
                 r"\.github/workflows/ci\.yml"):
        assert path in scope["run"], path
    after = steps[steps.index(scope) + 1:]
    assert after and all(s.get("if") == "steps.scope.outputs.run == 'true'" for s in after)
    run = next(s for s in after if s.get("name") == "A real prompt decode survives the abort callback")
    assert "tests/test_abort_callback_real_gguf.py -m integration" in run["run"]
    assert "sys.exit(1 if tests == 0 or skipped else 0)" in run["run"]
