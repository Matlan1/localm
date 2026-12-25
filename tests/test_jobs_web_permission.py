# SPDX-License-Identifier: AGPL-3.0-or-later
"""``allow_web`` lets one scheduled coder job use the web without asking and go on working
after it has read a page; every other job stays as it was."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from click.testing import CliRunner
from fastapi.testclient import TestClient

from localm.plugins.builtin.jobs.store import Job, JobStore
from localm.plugins.coder.tools.base import ToolResult
from tests.test_jobs_owner_binding import _h, _mk_keys, jobs_app  # noqa: F401 - a fixture

SHELL = True


def _job(cwd=".", **kw):
    return Job(**{"name": "w", "task_kind": "coder", "prompt": "x", "cwd": str(cwd),
                  "allow_shell": SHELL, **kw})


@pytest.fixture
def steps(tmp_path, monkeypatch):
    """Runs a job whose agent reads a page, writes a file, reads a second page and starts a
    sub-agent; answers which of them ran and what the sub-agent may do."""
    from localm.plugins.builtin.jobs import runner
    from localm.plugins.coder.agent import Agent
    from localm.plugins.coder.backends.http import HTTPBackend
    from localm.plugins.coder.parser import ToolCall
    from localm.plugins.coder.tools import registry
    from localm.plugins.coder.tools.agents import inherit_session_state
    project = tmp_path / "project"
    project.mkdir()
    monkeypatch.setattr(runner, "_coder_backend", lambda job: HTTPBackend(
        "http://127.0.0.1:1/v1", "m", api_key="x", gate_mode="privacy"))
    monkeypatch.setattr(registry.TOOL_REGISTRY["fetch_url"], "fn",
                        lambda *a, **k: ToolResult.success("page text"))
    ran = {}

    def run_task(self, _prompt):
        def step(name, tool, **args):
            ran[name] = self._execute_tool(
                ToolCall(name=tool, args=args, raw="", start=0, end=0), False).ok
        step("read", "fetch_url", url="https://example.com/")
        self._untrusted_in_context = True
        step("write", "write_file", path="a.txt", content="x")
        step("read again", "fetch_url", url="https://example.com/b")
        child = SimpleNamespace()
        inherit_session_state(self, child)
        ran["sub-agent"] = (child.taint_rearms_confirm, child.unattended_network)
        return "done"
    monkeypatch.setattr(Agent, "run_task", run_task)

    def run(**kw):
        ran.clear()
        result = runner.run_job(_job(project, **kw), engine=None)
        assert result["output"] or result["error"], result
        return dict(ran)
    return run


def test_a_job_with_the_permission_goes_on_after_a_page(steps):
    assert steps(allow_web=True) == {
        "read": True, "write": True, "read again": True, "sub-agent": (False, True)}


def test_a_job_without_it_stays_as_it_was(steps):
    assert steps() == {
        "read": False, "write": False, "read again": False, "sub-agent": (True, False)}


def test_network_access_off_still_refuses(steps, monkeypatch):
    monkeypatch.setenv("LOCALM_NET_MODE", "off")
    ran = steps(allow_web=True)
    assert not ran["read"] and not ran["read again"] and ran["write"]


def test_a_job_whose_key_lost_the_right_gets_neither(steps, monkeypatch):
    from localm.plugins.builtin.jobs import runner
    monkeypatch.setattr(runner, "_shell_still_authorized", lambda _job: False)
    ran = steps(allow_web=True)
    assert not ran["read"] and ran["sub-agent"] == (True, False)


def test_older_jobs_are_off_and_shell_is_needed():
    stored = _job().to_dict()
    del stored["allow_web"]
    assert Job.from_dict(stored).allow_web is False
    for wrong in ({"allow_shell": False}, {"task_kind": "chat"}):
        with pytest.raises(ValueError, match="with allow_shell"):
            _job(allow_web=True, **wrong)


def test_only_the_owner_or_a_full_coder_key_gives_it(jobs_app, monkeypatch):  # noqa: F811
    monkeypatch.setenv("LOCALM_API_KEY", "ownersecret")
    (plain,) = _mk_keys(["jobs", "coder"])
    body = {"name": "w", "task_kind": "coder", "prompt": "x", "cwd": ".", "schedule": 600}
    with TestClient(jobs_app) as client:
        refused = client.post("/api/jobs", headers=_h(plain), json={**body, "allow_web": True})
        assert refused.status_code == 403 and "allow_web" in refused.json()["detail"]
        mine = client.post("/api/jobs", headers=_h(plain), json=body).json()
        assert mine["allow_web"] is False
        assert client.put(f"/api/jobs/{mine['id']}", headers=_h(plain),
                          json={"allow_web": True}).status_code == 403

        owner = _h("ownersecret")
        assert client.post("/api/jobs", headers=owner,
                           json={**body, "allow_web": True}).status_code == 400
        job = client.post("/api/jobs", headers=owner,
                          json={**body, "allow_shell": SHELL, "allow_web": True}).json()
        assert job["allow_web"] is True
        assert client.put(f"/api/jobs/{job['id']}", headers=owner,
                          json={"allow_shell": False, "allow_web": True}).status_code == 400
        less = client.put(f"/api/jobs/{job['id']}", headers=owner, json={"allow_shell": False})
        assert less.status_code == 200 and less.json()["allow_web"] is False


def test_the_command_sets_and_shows_it(jobs_app, tmp_path):  # noqa: F811
    from localm.plugins.builtin.jobs.cli import main
    add = ["add", "w", "--coder", "--cwd", str(tmp_path), "--prompt", "x", "--allow-web"]
    refused = CliRunner().invoke(main, add)
    assert refused.exit_code == 1 and "--allow-shell" in refused.output and not JobStore().list()
    assert CliRunner().invoke(main, [*add, "--allow-shell"]).exit_code == 0
    shown = CliRunner().invoke(main, ["show", JobStore().list()[0].id])
    assert "allow_web:   yes" in shown.output


def test_a_job_with_other_rights_is_not_the_same_job(monkeypatch):
    from localm.plugins.builtin.jobs import store
    from localm.plugins.coder import schedules
    from localm.plugins.coder.schedules import _same
    monkeypatch.setattr(schedules, "_jobs", lambda _module: store)
    assert _same(_job(), _job()) and not _same(_job(), _job(allow_web=True))
