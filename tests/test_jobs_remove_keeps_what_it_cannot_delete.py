# SPDX-License-Identifier: AGPL-3.0-or-later
"""Removing a job whose saved results cannot be deleted says so and keeps the job,
in the store, on the command line and over HTTP."""

from __future__ import annotations

import shutil

import pytest
from click.testing import CliRunner
from fastapi.testclient import TestClient

from localm.plugins.builtin.jobs.store import Job, JobStore, ResultsKept
from tests.test_jobs_owner_binding import jobs_app  # noqa: F401


def _job_with_a_result(store):
    job = store.add(Job(name="j", task_kind="chat", prompt="hi", schedule_kind="interval", schedule=60))
    assert store.record_result(job.id, {"status": "ok", "output": "reply", "started": 1.0, "finished": 2.0})
    return job


def _held(monkeypatch):
    def refuse(path, *args, **kwargs):
        raise PermissionError(13, "The file is in use", str(path))
    monkeypatch.setattr(shutil, "rmtree", refuse)


def test_the_job_stays_while_its_results_cannot_be_deleted(tmp_path, monkeypatch):
    store = JobStore(root=tmp_path / "jobs")
    job = _job_with_a_result(store)
    with monkeypatch.context() as held:
        _held(held)
        with pytest.raises(ResultsKept) as said:
            store.remove(job.id)
        assert "was not removed" in str(said.value)
        assert store.get(job.id) is not None
        assert store.list_results(job.id)

    assert store.remove(job.id)
    assert store.get(job.id) is None
    assert not (tmp_path / "jobs" / "results" / job.id).exists()


def test_job_remove_fails_and_names_what_stays(tmp_path, monkeypatch):
    from localm.plugins.builtin.jobs import cli

    store = JobStore(root=tmp_path / "jobs")
    job = _job_with_a_result(store)
    monkeypatch.setattr(cli, "_store", lambda: store)
    _held(monkeypatch)

    ran = CliRunner().invoke(cli.main, ["remove", job.id])

    assert ran.exit_code == 1, ran.output
    assert "was not removed" in ran.output
    assert "Removed job" not in ran.output
    assert store.get(job.id) is not None


def test_delete_over_http_answers_409_and_keeps_the_job(jobs_app, monkeypatch):  # noqa: F811
    with TestClient(jobs_app) as client:
        made = client.post("/api/jobs", json={"name": "j", "prompt": "hi"})
        assert made.status_code == 200, made.text
        jid = made.json()["id"]
        from localm.plugins.builtin.jobs.plug import _store
        _store().record_result(jid, {"status": "ok", "output": "reply", "started": 1.0, "finished": 2.0})
        with monkeypatch.context() as held:
            _held(held)
            gone = client.delete(f"/api/jobs/{jid}")
        assert gone.status_code == 409, gone.text
        assert "was not removed" in gone.json()["detail"]
        assert client.get(f"/api/jobs/{jid}").status_code == 200
