# SPDX-License-Identifier: AGPL-3.0-or-later
"""A session transcript that cannot be written is said, not dropped: on the delete route, in the
result another program gets, in the log, and in the terminal."""
from __future__ import annotations

import logging
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from localm.plugins.coder import runner
from localm.plugins.coder.sessions import CoderSession
from tests.plugins.coder.test_audit_log_session_identity import _StubBackend, _coder_app
from tests.plugins.coder.test_cli_oneshot_messages import _flat, _invoke, home, proj  # noqa: F401

pytestmark = pytest.mark.usefixtures("close_coder_sessions")

OWNER = {"Authorization": "Bearer ownersecret"}


def _no_room_for_transcripts(cwd):
    """A file stands where the folder of the transcripts belongs."""
    (cwd / ".localcoder").mkdir(exist_ok=True)
    (cwd / ".localcoder" / "sessions").write_text("in the way", encoding="utf-8")


@pytest.mark.parametrize("blocked", [True, False])
def test_closing_a_session_on_the_page_says_a_lost_transcript(tmp_path, monkeypatch, caplog, blocked):
    project = tmp_path / "p"
    project.mkdir()
    app = _coder_app(tmp_path, monkeypatch)

    with TestClient(app) as client:
        created = client.post("/api/coder/sessions", headers=OWNER,
                              json={"cwd": str(project), "mode": "full"})
        assert created.status_code == 200, created.text
        if blocked:
            _no_room_for_transcripts(project)
        with caplog.at_level(logging.WARNING):
            closed = client.delete(f"/api/coder/sessions/{created.json()['id']}", headers=OWNER)

    assert closed.status_code == 200, closed.text
    said = [r.getMessage() for r in caplog.records if "transcript could not be written" in r.getMessage()]
    if blocked:
        assert "sessions" in closed.json()["transcript_error"], closed.json()
        assert len(said) == 1, caplog.records
    else:
        assert closed.json() == {"status": "closed"} and not said
        assert list((project / ".localcoder" / "sessions").glob("*.md"))


def test_a_run_for_another_program_keeps_its_answer_and_says_the_lost_transcript(tmp_path, monkeypatch):
    agent = CoderSession(tmp_path, _StubBackend(), mode="full", auto_verify=False).agent
    _no_room_for_transcripts(tmp_path)
    monkeypatch.setattr(runner, "run_single_task", lambda agent, task, **kw: runner.TaskResult(
        success=True, response="the answer", turns=1, total_tokens=1))

    result = runner.run_task_with_timeout(agent, "do it", 60)

    assert result.success and result.response.startswith("the answer")
    assert "[transcript] not written: " in result.response


def test_the_terminal_says_a_lost_transcript(proj, monkeypatch):  # noqa: F811
    proj.agent.transcript_error = "no room here"
    with patch("localm.plugins.coder.cli._main.run_single_task",
               return_value=runner.TaskResult(success=True, response="ok", turns=1, total_tokens=1)):
        r = _invoke(proj, "--yes", "do x")
    assert "The session transcript could not be written: no room here" in _flat(r.output), r.output


def test_a_run_that_fails_still_says_the_lost_transcript(tmp_path, monkeypatch):
    agent = CoderSession(tmp_path, _StubBackend(), mode="full", auto_verify=False).agent
    _no_room_for_transcripts(tmp_path)

    def fail(agent, task, **kw):
        raise ValueError("the model went away")

    monkeypatch.setattr(runner, "run_single_task", fail)

    with pytest.raises(RuntimeError, match=r"the model went away\s+\[transcript\] not written: "):
        runner.run_task_with_timeout(agent, "do it", 60)


def test_a_scheduled_job_says_a_lost_transcript_in_its_output(tmp_path, monkeypatch):
    from localm.plugins.builtin.jobs import runner as jobs
    from localm.plugins.builtin.jobs.store import Job
    from localm.plugins.coder.agent import Agent
    monkeypatch.setenv("LOCALM_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("LOCALM_MODE", "full")
    project = tmp_path / "p"
    project.mkdir()
    _no_room_for_transcripts(project)
    monkeypatch.setattr(jobs, "_coder_backend", lambda job: _StubBackend())
    monkeypatch.setattr(jobs, "_cwd_trusted", lambda job: True)
    monkeypatch.setattr(jobs, "_shell_still_authorized", lambda job: True)
    monkeypatch.setattr(Agent, "run_task", lambda self, prompt, **kw: "the answer")

    out = jobs._run_coder(Job(name="j", task_kind="coder", prompt="look around", cwd=str(project),
                              allow_shell=True))

    assert out.startswith("the answer") and "[transcript] not written: " in out, out
