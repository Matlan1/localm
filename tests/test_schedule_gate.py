# SPDX-License-Identifier: AGPL-3.0-or-later
"""scripts/schedule_gate.py, and the workflows that ask it before a scheduled run.

The script answers run=false when a run of the same workflow has done tonight's
work, or when the latest completed cron or nightly run succeeded and the commit
differs from it in nothing but ignored files. The GitHub API is a recorded
dictionary here.
"""

from __future__ import annotations

from datetime import datetime, UTC

import importlib.util
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
_WORKFLOWS = REPO_ROOT / ".github" / "workflows"
_SPEC = importlib.util.spec_from_file_location("schedule_gate", REPO_ROOT / "scripts" / "schedule_gate.py")
gate = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(gate)

_NEW = "b" * 40
_OLD = "a" * 40

_ENV = {
    "GITHUB_EVENT_NAME": "schedule",
    "GITHUB_REPOSITORY": "owner/repo",
    "GITHUB_REF_NAME": "master",
    "GITHUB_SHA": _NEW,
    "GITHUB_RUN_ID": "900",
    "GITHUB_RUN_ATTEMPT": "1",
}


_NOW = datetime(2026, 1, 10, 0, 20, tzinfo=UTC)
_YESTERDAY, _TODAY = "2026-01-09T00:10:00Z", "2026-01-10T00:05:00Z"


def _run(sha=_OLD, conclusion="success", run_id=800, created=_YESTERDAY, title="nightly daily"):
    return {"id": run_id, "head_sha": sha, "conclusion": conclusion, "created_at": created,
            "status": "completed" if conclusion else "in_progress", "display_title": title,
            "html_url": f"https://example.invalid/runs/{run_id}"}


def _files(*names):
    return [{"filename": name} for name in names]


class _Api:
    def __init__(self, runs=(), status="ahead", files=(), dispatched=()):
        self.runs, self.status, self.files = list(runs), status, list(files)
        self.dispatched = list(dispatched)
        self.paths: list[str] = []

    def __call__(self, path: str):
        self.paths.append(path)
        if "/actions/workflows/" in path:
            by_hand = "event=workflow_dispatch" in path
            return {"workflow_runs": self.dispatched if by_hand else self.runs}
        assert "/compare/" in path, path
        return {"status": self.status, "files": self.files}


def _decide(api, ignore=(), weekly=None, **env):
    return gate.decide(api, {**_ENV, **env}, "ci.yml", list(ignore), weekly, now=_NOW)


def test_an_unchanged_commit_after_a_green_run_is_skipped_without_comparing():
    api = _Api([_run(sha=_NEW)])
    run, reason = _decide(api)
    assert run is False
    assert "https://example.invalid/runs/800" in reason
    assert not any("/compare/" in path for path in api.paths)


def test_the_runs_asked_for_are_the_scheduled_and_dispatched_ones_of_this_workflow_and_branch():
    api = _Api([_run(sha=_NEW)])
    _decide(api)
    for path, event in zip(api.paths, ("schedule", "workflow_dispatch"), strict=True):
        assert path.startswith("/repos/owner/repo/actions/workflows/ci.yml/runs?")
        for part in (f"event={event}", "branch=master"):
            assert part in path, part


@pytest.mark.parametrize("event", ["workflow_dispatch", "pull_request", "push", ""])
def test_anything_but_a_schedule_runs_without_asking(event):
    api = _Api([_run(sha=_NEW)])
    assert _decide(api, GITHUB_EVENT_NAME=event)[0] is True
    assert api.paths == []


def test_a_rerun_asked_for_by_hand_runs():
    api = _Api([_run(sha=_NEW)])
    assert _decide(api, GITHUB_RUN_ATTEMPT="2")[0] is True
    assert api.paths == []


def test_no_earlier_scheduled_run_runs():
    assert _decide(_Api([]))[0] is True


@pytest.mark.parametrize("conclusion", ["failure", "cancelled", "timed_out", "skipped"])
def test_an_earlier_run_that_was_not_green_runs_even_on_the_same_commit(conclusion):
    api = _Api([_run(sha=_NEW, conclusion=conclusion), _run(sha=_NEW, run_id=700)])
    assert _decide(api)[0] is True


def test_a_run_still_going_is_not_compared_with():
    api = _Api([_run(sha=_NEW, conclusion=None), _run(run_id=700)], files=_files("localm/x.py"))
    assert _decide(api)[0] is True


def test_the_current_run_is_not_its_own_predecessor():
    api = _Api([_run(sha=_NEW, run_id=900), _run(sha=_NEW, conclusion="failure", run_id=800)])
    assert _decide(api)[0] is True


def test_a_changed_tested_file_runs():
    run, reason = _decide(_Api([_run()], files=_files("notes.md", "localm/auth.py")), ignore=["*.md"])
    assert run is True
    assert "localm/auth.py" in reason


def test_a_change_of_ignored_files_only_is_skipped():
    api = _Api([_run()], files=_files("README.md", "docs/a/b.png"))
    assert _decide(api, ignore=["*.md", "docs/*"])[0] is False
    assert api.paths[-1].startswith(f"/repos/owner/repo/compare/{_OLD}...{_NEW}")


def test_without_ignore_patterns_every_changed_file_counts():
    assert _decide(_Api([_run()], files=_files("README.md")))[0] is True


def test_a_new_commit_with_the_same_content_is_skipped():
    assert _decide(_Api([_run()], files=[]))[0] is False


def test_a_rename_out_of_a_tested_path_runs():
    files = [{"filename": "docs/x.md", "previous_filename": "localm/x.py"}]
    assert _decide(_Api([_run()], files=files), ignore=["docs/*"])[0] is True


@pytest.mark.parametrize("status", ["behind", "diverged", "something new"])
def test_a_history_that_did_not_only_move_forward_runs(status):
    assert _decide(_Api([_run()], status=status, files=[]))[0] is True


def test_a_file_list_that_may_be_cut_off_runs():
    api = _Api([_run()], files=_files(*[f"docs/{i}.md" for i in range(300)]))
    assert _decide(api, ignore=["docs/*"])[0] is True


def _raises(error):
    def api(path):
        raise error
    return api


@pytest.mark.parametrize("api", [
    _raises(OSError("HTTP Error 403: rate limit exceeded")),
    _raises(ValueError("not JSON")),
    lambda path: {"message": "Not Found"},
    lambda path: [],
    lambda path: {"workflow_runs": [{}]},
])
def test_an_answer_that_cannot_be_read_runs_and_says_so(api, capsys):
    run, reason = _decide(api)
    assert run is True
    assert "could not" in reason
    assert "::warning" in capsys.readouterr().out


@pytest.mark.parametrize("sha,expected", [(_NEW, "run=false\n"), (_OLD, "run=true\n")])
def test_main_writes_the_answer_and_the_reason_to_the_runner_files(tmp_path, monkeypatch, sha, expected):
    out, summary = tmp_path / "out", tmp_path / "summary"
    for name, value in _ENV.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setenv("GITHUB_OUTPUT", str(out))
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    api = _Api([_run(sha=sha)], files=_files("localm/auth.py"))
    assert gate.main(["--workflow", "ci.yml"], api=api) == 0
    assert out.read_text(encoding="utf-8") == expected
    assert "example.invalid/runs/800" in summary.read_text(encoding="utf-8")


def test_main_passes_every_ignore_pattern_on(monkeypatch, capsys):
    for name, value in _ENV.items():
        monkeypatch.setenv(name, value)
    monkeypatch.delenv("GITHUB_OUTPUT", raising=False)
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)
    api = _Api([_run()], files=_files("README.md", "docs/x.png"))
    assert gate.main(["--workflow", "fuzz.yml", "--ignore", "*.md", "--ignore", "docs/*"], api=api) == 0
    assert "run=false" in capsys.readouterr().out


_NIGHTLY = {"GITHUB_EVENT_NAME": "workflow_dispatch", "NIGHTLY": "daily"}


def test_a_nightly_dispatch_is_asked_about_like_a_scheduled_run():
    run, reason = _decide(_Api([_run()]), **{**_NIGHTLY, "GITHUB_SHA": _OLD})
    assert not run, reason


def test_the_last_nightly_dispatch_is_what_a_run_compares_with():
    nightly = _run(sha=_NEW, run_id=850)
    api = _Api([_run(created="2026-01-08T00:10:00Z")], dispatched=[nightly], files=_files("localm/x.py"))
    run, reason = _decide(api)
    assert not run and "same commit" in reason, reason


def test_a_dispatch_that_was_not_a_nightly_one_is_not_compared_with():
    by_hand = _run(sha=_NEW, run_id=850, title="CI")
    api = _Api([_run(created="2026-01-08T00:10:00Z")], dispatched=[by_hand], files=_files("localm/x.py"))
    run, reason = _decide(api)
    assert run, reason


@pytest.mark.parametrize("env", [{}, _NIGHTLY], ids=["cron", "nightly dispatch"])
@pytest.mark.parametrize("conclusion", ["success", "failure", None])
def test_one_run_a_night(env, conclusion):
    tonight = _run(run_id=850, conclusion=conclusion, created=_TODAY)
    api = _Api([tonight], files=_files("localm/x.py"))
    run, reason = _decide(api, **env)
    assert not run and "tonight" in reason, reason
    assert not any("/compare/" in path for path in api.paths)


@pytest.mark.parametrize("conclusion", ["cancelled", "skipped"])
def test_a_run_that_never_ran_does_not_take_the_night(conclusion):
    api = _Api([_run(run_id=850, conclusion=conclusion, created=_TODAY), _run()],
               files=_files("localm/x.py"))
    run, reason = _decide(api)
    assert run, reason


def test_a_run_started_after_this_one_does_not_take_the_night():
    later = _run(run_id=950, conclusion=None, created=_TODAY)
    api = _Api([later, _run()], files=_files("localm/x.py"))
    run, reason = _decide(api)
    assert run, reason


def test_a_run_that_found_the_night_taken_is_not_compared_with():
    tested = _run(run_id=700)
    found_taken = _run(sha=_NEW, run_id=750)
    api = _Api([found_taken, tested], files=_files("localm/x.py"))
    run, reason = _decide(api)
    assert run, reason


@pytest.mark.parametrize("env", [{"SCHEDULE": "9 9 * * 1"},
                                 {"GITHUB_EVENT_NAME": "workflow_dispatch", "NIGHTLY": "weekly"}],
                         ids=["weekly cron", "weekly dispatch"])
def test_the_weekly_run_runs_on_an_unchanged_commit_after_a_daily_one(env):
    api = _Api([_run(run_id=850, sha=_NEW, created=_TODAY)])
    run, reason = _decide(api, weekly="9 9 * * 1", **env)
    assert run, reason


def test_the_weekly_run_is_done_once_a_night():
    api = _Api(dispatched=[_run(run_id=850, created=_TODAY, title="nightly weekly")])
    run, reason = _decide(api, weekly="9 9 * * 1", SCHEDULE="9 9 * * 1")
    assert not run and "tonight" in reason, reason


# The workflows that ask. Each value is (the cron of the weekly run, or None
# when there is none; the ignore patterns).
_GATED = {
    "ci.yml": ("7 0 * * 1", []),
    "codeql.yml": ("13 0 * * 0", ["*.md"]),
    "fuzz.yml": ("17 0 * * 0,3", ["*.md", "docs/*"]),
    "macos-smoke.yml": (None, []),
    "wheel-smoke.yml": (None, []),
}
_CRONS = {
    "ci.yml": ["7 0 * * 1", "7 0 * * 0,2-6"],
    "codeql.yml": ["13 0 * * 1-6", "13 0 * * 0"],
    "fuzz.yml": ["17 0 * * 1,2,4,5,6", "17 0 * * 0,3"],
    "macos-smoke.yml": ["23 0 * * *"],
    "wheel-smoke.yml": ["27 0 * * 2"],
}
_UNGATED_SCHEDULED = {"nightly.yml", "pin-currency.yml", "requirements-currency.yml",
                      "scorecard.yml"}


def _workflow(name: str) -> dict:
    wf = yaml.safe_load((_WORKFLOWS / name).read_text(encoding="utf-8"))
    wf["on"] = wf.pop(True, wf.get("on"))
    return wf


def _norm(text: str) -> str:
    return " ".join(str(text).split())


def test_every_scheduled_workflow_is_gated_or_named_as_looking_outward():
    scheduled = set()
    for path in _WORKFLOWS.glob("*.yml"):
        on = _workflow(path.name)["on"]
        if isinstance(on, dict) and "schedule" in on:
            scheduled.add(path.name)
    assert scheduled == set(_GATED) | _UNGATED_SCHEDULED


@pytest.mark.parametrize("name", sorted(_GATED))
def test_only_a_night_run_is_given_a_name_of_its_own(name):
    run_name = _norm(_workflow(name)["run-name"])
    assert "&& 'nightly daily' ||" in run_name
    assert run_name.endswith("|| '' }}"), run_name
    weekly = _GATED[name][0]
    assert (f"github.event.schedule == '{weekly}') && 'nightly weekly'" in run_name) == bool(weekly)


@pytest.mark.parametrize("name", sorted(_CRONS))
def test_the_crons_of_a_gated_workflow(name):
    assert [entry["cron"] for entry in _workflow(name)["on"]["schedule"]] == _CRONS[name]


@pytest.mark.parametrize("name", sorted(_GATED))
def test_the_gate_job_asks_about_its_own_workflow_and_may_only_read(name):
    cron, ignore = _GATED[name]
    job = _workflow(name)["jobs"]["changes"]
    assert _norm(job["if"]) == "github.event_name == 'schedule' || inputs.nightly"
    assert job["permissions"] == {"actions": "read", "contents": "read"}
    assert job["outputs"] == {"run": "${{ steps.gate.outputs.run }}"}
    checkout, step = job["steps"]
    assert checkout["with"] == {"persist-credentials": False, "sparse-checkout": "scripts"}
    assert step["id"] == "gate"
    assert step["env"] == {"GH_TOKEN": "${{ github.token }}", "NIGHTLY": "${{ inputs.nightly }}",
                           "SCHEDULE": "${{ github.event.schedule }}"}
    command = f"python3 scripts/schedule_gate.py --workflow {name}"
    command += "".join(f" --ignore '{pattern}'" for pattern in ignore)
    if cron:
        command += f" --weekly '{cron}'"
    assert _norm(step["run"]) == command


@pytest.mark.parametrize("name", sorted(set(_GATED) - {"ci.yml"}))
def test_every_other_job_waits_for_the_gate_and_runs_unless_it_said_no(name):
    jobs = _workflow(name)["jobs"]
    others = {job_name: job for job_name, job in jobs.items() if job_name != "changes"}
    assert others
    for job_name, job in others.items():
        assert job["needs"] == "changes", job_name
        cond = _norm(job["if"]).removeprefix("${{").removesuffix("}}").strip()
        assert cond.startswith("!cancelled() && needs.changes.outputs.run != 'false'"), job_name
