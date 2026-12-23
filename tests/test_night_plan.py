# SPDX-License-Identifier: AGPL-3.0-or-later
"""scripts/night_plan.py and .github/workflows/nightly.yml: the night's runs start
just after 00:01 UTC, and each only once. ``gh`` and the waiting are stand-ins."""

from __future__ import annotations

import importlib.util
from datetime import datetime, timedelta, UTC
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
_WORKFLOWS = REPO_ROOT / ".github" / "workflows"
_SPEC = importlib.util.spec_from_file_location("night_plan", REPO_ROOT / "scripts" / "night_plan.py")
plan = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(plan)

_DAY = datetime(2026, 1, 5, tzinfo=UTC)     # a Monday


def _at(hour, minute, second=0, days=0):
    return _DAY + timedelta(days=days, hours=hour, minutes=minute, seconds=second)


def _nightly() -> dict:
    wf = yaml.safe_load((_WORKFLOWS / "nightly.yml").read_text(encoding="utf-8"))
    wf["on"] = wf.pop(True, wf.get("on"))
    return wf


def test_from_every_minute_of_the_day_the_waits_end_just_after_00_01():
    for minute in range(24 * 60):
        now = _at(0, 0, 30) + timedelta(minutes=minute)
        arrived = now + timedelta(minutes=sum(plan.waits(now)))
        late = (arrived - arrived.replace(hour=0, minute=1, second=0)).total_seconds() / 60
        assert 0 <= late <= 46, (now, plan.waits(now), arrived)


@pytest.mark.parametrize("now,chosen", [
    (_at(0, 1), ()), (_at(0, 46), ()), (_at(0, 0, 30), (45,)),
    (_at(0, 47), (720, 360, 180, 90, 45)), (_at(12, 1), (720,)), (_at(23, 16), (45,)),
])
def test_the_waits_at_a_given_time(now, chosen):
    assert plan.waits(now) == chosen


@pytest.mark.parametrize("days,weekly,wheel", [
    (0, {"ci.yml"}, False), (1, set(), True), (2, {"fuzz.yml"}, False), (3, set(), False),
    (6, {"codeql.yml", "fuzz.yml"}, False),
], ids=["monday", "tuesday", "wednesday", "thursday", "sunday"])
def test_the_runs_of_a_night(days, weekly, wheel):
    runs = plan.night_runs(_at(0, 20, days=days))
    assert runs[0][0] == "ci.yml"
    assert {name for name, kind in runs if kind == "weekly"} == weekly
    assert ("wheel-smoke.yml" in {name for name, _ in runs}) is wheel


def test_every_run_it_starts_takes_the_nightly_input():
    for days in range(7):
        for name, _ in plan.night_runs(_at(0, 20, days=days)):
            wf = yaml.safe_load((_WORKFLOWS / name).read_text(encoding="utf-8"))
            assert "nightly" in wf[True]["workflow_dispatch"]["inputs"], name


def _start(now, codes=()):
    calls, sleeps, codes = [], [], list(codes)

    def run(command):
        calls.append(command)
        return SimpleNamespace(returncode=codes.pop(0) if codes else 0)

    return plan.start(now, run=run, sleep=sleeps.append), calls, sleeps


def test_start_dispatches_each_run_once_and_spread():
    code, calls, sleeps = _start(_at(0, 10))
    assert code == 0
    assert calls[0] == ["gh", "workflow", "run", "ci.yml", "--ref", "master", "-f", "nightly=weekly"]
    assert [c[3] for c in calls] == [name for name, _ in plan.night_runs(_at(0, 10))]
    assert sleeps == [300] * (len(calls) - 1)


@pytest.mark.parametrize("now", [_at(1, 32), _at(12, 0), _at(0, 0)])
def test_start_far_from_00_01_starts_nothing(now, capsys):
    code, calls, _ = _start(now)
    assert code == 1 and not calls
    assert "Nothing was started" in capsys.readouterr().out


def test_a_dispatch_that_fails_does_not_keep_the_others_from_starting(capsys):
    code, calls, _ = _start(_at(0, 10), codes=[1])
    assert code == 1
    assert len(calls) == len(plan.night_runs(_at(0, 10)))
    assert "ci.yml was not started" in capsys.readouterr().out


def test_plan_writes_an_output_for_every_wait(tmp_path, monkeypatch):
    out = tmp_path / "out"
    monkeypatch.setenv("GITHUB_OUTPUT", str(out))
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(tmp_path / "summary"))
    assert plan.main(["plan"]) == 0
    lines = dict(line.split("=") for line in out.read_text().split())
    assert set(lines) == {f"w{wait}" for wait in plan.WAITS}
    assert set(lines.values()) <= {"true", "false"}


def test_every_wait_has_its_job_behind_the_one_before_in_its_own_environment():
    jobs = _nightly()["jobs"]
    before = []
    for wait in plan.WAITS:
        job = jobs[f"wait-{wait}"]
        assert job["environment"] == {"name": f"wait-{wait}-min", "deployment": False}
        assert job["needs"] == ["plan", *before]
        assert job["if"] == "${{ !cancelled() && needs.plan.outputs.w%d == 'true' }}" % wait
        assert jobs["plan"]["outputs"][f"w{wait}"] == "${{ steps.plan.outputs.w%d }}" % wait
        before = [f"wait-{wait}"]
    assert jobs["dispatch"]["needs"] == ["plan", *(f"wait-{wait}" for wait in plan.WAITS)]


def test_only_the_dispatch_job_may_write():
    wf = _nightly()
    assert wf["permissions"] == {"contents": "read"}
    writers = {name for name, job in wf["jobs"].items() if "write" in str(job.get("permissions", ""))}
    assert writers == {"dispatch"}
    assert wf["jobs"]["dispatch"]["permissions"] == {"actions": "write", "contents": "read"}
    assert wf["jobs"]["dispatch"]["timeout-minutes"] * 60 > 4 * plan._SPREAD_S
    assert [entry["cron"] for entry in wf["on"]["schedule"]] == ["9 1 * * *"]
