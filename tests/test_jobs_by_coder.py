# SPDX-License-Identifier: AGPL-3.0-or-later
"""Jobs the coder set up: when they first run, what is shown as their last and next
run, how much a run records, and which `localm job` commands the coder may start."""

from __future__ import annotations

import time

import pytest
from click.testing import CliRunner

import localm.config as cfg
from localm.audit import SessionMode
from localm.plugins.builtin.jobs import runner, store as store_mod
from localm.plugins.builtin.jobs.scheduler import JobScheduler, next_run, time_of
from localm.plugins.builtin.jobs.store import Job, JobStore, ran_at


def _at(text):
    return time.mktime(time.strptime(text, "%Y-%m-%d %H:%M:%S"))


@pytest.fixture
def clock(monkeypatch):
    now = {"t": _at("2026-12-24 09:00:20")}
    monkeypatch.setattr(store_mod.time, "time", lambda: now["t"])
    return now


def _job(**kwargs):
    kwargs = {"schedule_kind": "cron", "schedule": "0 9 * * *", "enabled": False,
              "waiting": "new", "by_coder": True, **kwargs}
    return Job(name="n", prompt="p", task_kind="coder", cwd=".", **kwargs)


@pytest.mark.parametrize("listed, asks", [
    (None, []), ('["edit_file"]', []), ('["run_tests", "edit_file"]', ["run_tests"]),
    ('["run_shell"]', ["run_shell", "run_tests"]), ('["run_shell_background"]', ["run_shell_background"]),
    ('["@executes_project_code"]', ["run_shell", "run_shell_background", "run_tests"]),
    ("[", ["run_shell", "run_shell_background", "run_tests"])])
def test_a_job_says_which_programs_its_project_keeps_from_it(tmp_path, listed, asks):
    from localm.plugins.builtin.jobs.plug import _job_dict
    from localm.plugins.builtin.jobs.rights import rights_text
    if listed:
        (tmp_path / ".localcoder").mkdir()
        (tmp_path / ".localcoder" / "config.toml").write_text(f"always_confirm = {listed}\n")
    job = Job(name="n", prompt="p", task_kind="coder", cwd=str(tmp_path), allow_shell=True)
    may = {"programs": True, "asks": asks}
    assert _job_dict(job)["may"] == may
    said = rights_text(may)
    assert said == ("Can run programs." if not asks else f"Can run programs, but not {', '.join(asks)}: "
                    "this project asks first, and in a job nobody answers.")
    JobStore().add(job)
    from localm.plugins.builtin.jobs.cli import main
    assert f"may do:      {said}" in CliRunner().invoke(main, ["show", job.id]).output


@pytest.mark.parametrize("listed", [["run_shell"], ["run_tests"], ["run_shell_background"], ["edit_file"], []])
def test_what_a_job_says_is_what_its_run_does(tmp_path, listed):
    import json

    from localm.plugins.builtin.jobs.rights import rights
    from localm.plugins.coder.agent import Agent
    from localm.plugins.coder.agent.constants import confirm_forced
    from localm.plugins.coder.tools import TOOL_REGISTRY
    (tmp_path / ".localcoder").mkdir()
    (tmp_path / ".localcoder" / "config.toml").write_text(f"always_confirm = {json.dumps(listed)}\n")
    agent = Agent(object(), tmp_path, auto_approve=True, mode=SessionMode.PRIVACY, server_side=True)
    asked = {name for name in ("run_shell", "run_shell_background", "run_tests")
             if confirm_forced(agent.always_confirm, name, TOOL_REGISTRY[name])
             or name == "run_tests" and agent._hook_run_gate() == "confirm"}
    job = Job(name="n", prompt="p", task_kind="coder", cwd=str(tmp_path), allow_shell=True)
    assert set(rights(job)["asks"]) == asked


def test_a_job_that_may_run_no_programs_says_so(tmp_path, monkeypatch):
    from localm.plugins.builtin.jobs.plug import _job_dict
    no = {"programs": False, "asks": []}
    job = Job(name="n", prompt="p", task_kind="coder", cwd=str(tmp_path / "gone"))
    assert _job_dict(job)["may"] == no
    job.allow_shell, job.owner = True, "deadbeef" * 8
    assert _job_dict(job)["may"] == no, "its key is gone"
    assert "may" not in _job_dict(Job(name="n", prompt="p", task_kind="chat"))


def test_looking_at_a_job_of_the_owner_key_writes_nothing(monkeypatch):
    from localm.auth import _hash_key
    from localm.plugins.builtin.jobs.plug import _job_dict
    monkeypatch.setenv("LOCALM_API_KEY", "ownersecret")
    job = JobStore().add(Job(name="n", prompt="p", task_kind="coder", cwd=".", allow_shell=True,
                             owner=_hash_key("ownersecret")))
    assert _job_dict(job)["may"]["programs"] is True
    assert JobStore().get(job.id).owner_is_owner_key is False
    assert runner._shell_still_authorized(job) and JobStore().get(job.id).owner_is_owner_key is True


def _due(job, text):
    return JobScheduler(JobStore()).due(job, _at(text))


@pytest.mark.parametrize("stored_on", [False, True])
def test_it_never_runs_at_the_moment_it_is_turned_on(clock, stored_on):
    store = JobStore()
    daily, hourly = _job(enabled=stored_on), _job(enabled=stored_on, schedule_kind="interval", schedule=3600)
    for job in (daily, hourly):
        store.add(job)
        if not stored_on:
            job = store.update(job.id, enabled=True)
        assert store.get(job.id).waiting == ""
        assert not _due(store.get(job.id), "2026-12-24 09:00:40")
    assert _due(store.get(daily.id), "2026-12-25 09:00:10")
    assert not _due(store.get(hourly.id), "2026-12-24 10:00:10") and _due(store.get(hourly.id), "2026-12-24 10:00:30")


def test_nor_when_it_is_turned_on_again_after_days(clock):
    store = JobStore()
    job = store.add(_job(schedule_kind="interval", schedule=3600, enabled=True))
    store.update(job.id, enabled=False)
    clock["t"] = _at("2026-12-27 12:00:00")
    store.update(job.id, name="renamed")
    assert store.get(job.id).last_run == _at("2026-12-24 09:00:20")
    store.update(job.id, enabled=True)
    assert not _due(store.get(job.id), "2026-12-27 12:01:00")
    store.update(job.id, enabled=True)
    assert store.get(job.id).last_run == _at("2026-12-27 12:00:00")


def test_a_run_missed_while_localm_was_closed_is_made_up_for_once(clock):
    job = JobStore().add(_job(enabled=True))
    assert _due(job, "2026-12-25 11:30:00")
    JobStore().record_result(job.id, {"status": "ok", "finished": _at("2026-12-25 11:31:00")})
    assert not _due(JobStore().get(job.id), "2026-12-25 11:32:00")


def test_the_last_run_shown_is_a_real_one(clock):
    from localm.plugins.builtin.jobs.plug import _job_dict
    store = JobStore()
    job = store.add(_job(enabled=True))
    assert job.last_run and _job_dict(job)["last_run"] is None
    store.record_result(job.id, {"status": "ok", "finished": _at("2026-12-24 08:00:00")})
    store.update(job.id, enabled=False)
    store.update(job.id, enabled=True)
    shown = _job_dict(store.get(job.id))
    assert shown["last_run"] == _at("2026-12-24 08:00:00") == ran_at(store.get(job.id))
    assert shown["next_run"] == next_run(store.get(job.id)) and shown["by_coder"]


def test_an_ordinary_job_starts_and_shows_as_before(clock):
    from localm.plugins.builtin.jobs.plug import _job_dict
    store = JobStore()
    job = store.add(_job(by_coder=False, waiting="", schedule_kind="interval", schedule=3600))
    store.update(job.id, enabled=True)
    job = store.get(job.id)
    assert job.last_run is None and _due(job, "2026-12-24 09:00:21")
    assert _job_dict(job)["next_run"] is None
    store.update(job.id, last_run=5.0)
    assert _job_dict(store.get(job.id))["last_run"] == 5.0


@pytest.mark.parametrize("schedule, now, then", [
    ("0 9 * * *", "2026-12-24 08:59:59", "2026-12-24 09:00:00"),
    ("0 9 * * *", "2026-12-24 09:00:00", "2026-12-25 09:00:00"),
    ("30 18 * * 1,3", "2026-12-24 12:00:00", "2026-12-28 18:30:00"),
    ("0 9 31 * *", "2027-01-31 10:00:00", "2027-03-31 09:00:00"),
    ("0 9 29 * *", "2027-01-29 10:00:00", "2027-03-29 09:00:00"),
    ("15 0 1 * *", "2026-12-31 23:59:00", "2027-01-01 00:15:00"),
])
def test_the_next_run_is_the_one_the_scheduler_starts(schedule, now, then):
    job = _job(enabled=True, schedule=schedule, last_run=_at(now))
    assert next_run(job, _at(now)) == _at(then)
    assert _due(job, then)


def test_the_next_run_of_an_interval_and_of_no_date():
    job = _job(enabled=True, schedule_kind="interval", schedule=3600, last_run=1000.0)
    assert (next_run(job, 2000.0), next_run(job, 9000.0)) == (4600.0, 9000.0)
    job.last_run = None
    assert next_run(job, 2000.0) == 2000.0
    assert next_run(_job(schedule="0 9 30 2 *"), _at("2026-12-24 09:00:00")) is None


@pytest.mark.parametrize("today, session, run", [
    ("full", "privacy", SessionMode.PRIVACY), ("privacy", "full", SessionMode.PRIVACY),
    ("full", "log", SessionMode.LOG), ("full", None, SessionMode.FULL),
    ("full", "nonsense", SessionMode.PRIVACY),
])
def test_a_run_records_no_more_than_the_session_did(tmp_path, today, session, run):
    cfg.update_config(lambda c: c.update(mode=today, coder_mode=today))
    assert runner.coder_mode(_job(session_mode=session), tmp_path) == run


def test_a_private_job_runs_privately(tmp_path, monkeypatch):
    from tests.test_jobs_project_privacy_pin import _capture_agent
    cfg.update_config(lambda c: c.update(mode="full", coder_mode="full"))
    run, captured = _capture_agent(monkeypatch)
    job = _job(session_mode="privacy")
    job.cwd = str(tmp_path)
    assert run.run_job(job, engine=None)["status"] == "ok"
    assert captured["mode"] == SessionMode.PRIVACY


def test_add_checks_under_the_lock_and_saves_nothing_on_a_refusal():
    store = JobStore()
    first = store.add(_job())
    assert store.add(_job(), lambda jobs: jobs[0]).id == first.id
    with pytest.raises(ValueError, match="no room"):
        store.add(_job(), lambda jobs: (_ for _ in ()).throw(ValueError("no room")))
    assert [j.id for j in store.list()] == [first.id]


@pytest.fixture
def started_by_the_coder(monkeypatch):
    monkeypatch.setenv(cfg.CODER_COMMAND_ENV, cfg.coder_command_mark()[cfg.CODER_COMMAND_ENV])


def _job_command(*words, **kwargs):
    from localm.plugins.builtin.jobs.cli import main
    return CliRunner().invoke(main, list(words), **kwargs)


@pytest.mark.parametrize("verb, said", [
    ("add", "Use schedule_job"), ("enable", "Use schedule_job"), ("run", "Use schedule_job"),
    ("disable", "Run it as a plain localm command"), ("remove", "Run it as a plain localm command"),
])
def test_the_coder_changes_no_job_unasked(started_by_the_coder, monkeypatch, verb, said):
    monkeypatch.setattr(runner, "run_job", lambda *_a, **_kw: pytest.fail("the job ran"))
    job = JobStore().add(_job(enabled=verb == "disable"))
    before = JobStore().get(job.id).to_dict()
    words = ("add", "x", "--prompt", "p") if verb == "add" else (verb, job.id)
    result = _job_command(*words)
    assert result.exit_code == 1 and said in result.output, result.output
    assert "LocaLM's scheduled jobs" in result.output
    assert [j.to_dict() for j in JobStore().list()] == [before]


@pytest.mark.parametrize("kind, schedule, words, stored", [
    ("cron", "0 9 * * *", "Every day at 09:00", "  (cron '0 9 * * *')"),
    ("cron", "30 18 * * 1,3,5", "Mondays, Wednesdays, and Fridays at 18:30", "  (cron '30 18 * * 1,3,5')"),
    ("cron", "45 7 * * 1-5", "Monday to Friday at 07:45", "  (cron '45 7 * * 1-5')"),
    ("cron", "0 9 1-7 * 1", "cron '0 9 1-7 * 1'", ""), ("interval", 172800, "Every 2 days", "  (172800 s)"),
    ("interval", 90, "Every 90 seconds", "  (90 s)"), ("cron", "*/1 * * * *", "Every minute", "  (cron '*/1 * * * *')"),
    ("cron", "0 9 31 * *", "On day 31 at 09:00, only in months that have it", "  (cron '0 9 31 * *')"),
])
def test_the_terminal_says_the_time_in_words(kind, schedule, words, stored):
    from localm.plugins.builtin.jobs.plug import _job_dict
    job = JobStore().add(_job(schedule_kind=kind, schedule=schedule))
    assert f"[coder, {words}, " in _job_command("list").output
    assert _job_dict(job)["when"] == time_of(job), "what the Jobs page reads"

    assert f"  schedule:    {words}{stored}\n" in _job_command("show", job.id).output


@pytest.mark.parametrize("ahead", [0, 330, -480])
def test_the_page_and_the_card_learn_how_far_the_machines_clock_is_from_utc(monkeypatch, ahead):
    from types import SimpleNamespace

    from localm.plugins.builtin.jobs import scheduler
    from localm.plugins.builtin.jobs.plug import _job_dict
    from localm.plugins.coder.schedules import facts
    monkeypatch.setattr("localm.plugins.lookup.is_available", lambda name: True)
    monkeypatch.setattr(scheduler, "time", SimpleNamespace(
        time=time.time, localtime=lambda *_a: SimpleNamespace(tm_gmtoff=ahead * 60)))
    job = _job()
    assert _job_dict(job)["utc_offset"] == ahead == facts(job, stored=True)["utc_offset"]


def test_it_may_look_and_a_person_in_its_window_is_asked(started_by_the_coder, monkeypatch):
    from localm import coder_started
    job = JobStore().add(_job())
    assert "waits for you" in _job_command("list").output
    assert "the coder" in _job_command("show", job.id).output
    for verb in ("add", "remove"):
        assert _job_command(verb, "--help").exit_code == 0
    monkeypatch.setattr(coder_started, "_person_at_terminal", lambda: True)
    assert "Change LocaLM's scheduled jobs?" in _job_command("remove", job.id, input="n\n").output
    assert JobStore().get(job.id)
    _job_command("remove", job.id, input="y\n")
    assert JobStore().get(job.id) is None


@pytest.mark.parametrize("command, asked", [
    ("localm job disable abc", True), ("localm job remove abc", True),
    ("python -m localm job remove abc", True), ("localm job list", False),
    ("localm job add x --prompt p", False), ("echo job remove", False),
])
def test_the_plain_command_brings_the_question(tmp_path, command, asked):
    from localm.plugins.coder.agent import Agent
    from localm.plugins.coder.tools import TOOL_REGISTRY, ToolResult
    from tests.plugins.coder.test_data_guard import _call, _StubBackend
    questions, ran = [], []
    monkey = pytest.MonkeyPatch()
    monkey.setattr(TOOL_REGISTRY["run_shell"], "fn", lambda cwd, command, **_kw: (
        ran.append(bool(cfg.coder_command_mark())), ToolResult.success("ran"))[1])
    try:
        agent = Agent(_StubBackend(), cwd=tmp_path, auto_approve=True, always_confirm=set(),
                      confirm_handler=lambda call, **_kw: questions.append(call) or True)
        agent._execute_tool(_call("run_shell", command=command), interactive=False)
    finally:
        monkey.undo()
    assert bool(questions) is asked and ran == [not asked]
