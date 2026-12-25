# SPDX-License-Identifier: AGPL-3.0-or-later
"""A coder CLI run attached to a localm server starts its background jobs on
the server (jobs_remote.RemoteJobs over real HTTP), and falls back to its own
process, with a note, when the server has no jobs routes, refuses the key, or
does not answer. The lease ends the jobs of a run whose CLI went away; kept
ones stay. A server that stopped mid-run is reported by check_shell_job and the
run goes on."""

from __future__ import annotations

import socket
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import FastAPI, Request

from localm.plugins.coder import background as bg
from localm.plugins.coder import jobctl, jobs_run
from localm.plugins.coder.jobs_remote import RemoteJobs, for_backend
from localm.plugins.coder.tools.shell import (
    tool_check_shell_job,
    tool_kill_shell_job,
    tool_run_shell_background,
)

OWNER_KEY = "ownersecret-d5b"


@pytest.fixture(autouse=True)
def _clean_registry():
    bg.reset_registry()
    yield
    bg.reset_registry()


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class _Served:
    def __init__(self, app) -> None:
        import uvicorn
        self.port = _free_port()
        config = uvicorn.Config(app, host="127.0.0.1", port=self.port,
                                log_level="warning", lifespan="on")
        self.server = uvicorn.Server(config)
        self.thread = threading.Thread(target=self.server.run, daemon=True)
        self.thread.start()
        deadline = time.monotonic() + 20
        while not self.server.started:
            if time.monotonic() > deadline:
                raise AssertionError("test server did not start")
            time.sleep(0.05)

    @property
    def root(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def stop(self) -> None:
        self.server.should_exit = True
        self.thread.join(10)


@pytest.fixture
def coder_app(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCALM_API_KEY", OWNER_KEY)
    from localm.plugins.engine import PluginManager
    from localm.plugins.gui.web import attach_gui
    application = FastAPI()
    manager = PluginManager(application, external_root=tmp_path / "noplugins")
    manager.install("coder")

    async def switch_model(name):
        pass

    attach_gui(application, self_url="http://127.0.0.1:9/v1",
               switch_model=switch_model, active_model=lambda: "m")
    application.state.root_dir = str(tmp_path)
    served = _Served(application)
    yield served
    served.stop()
    try:
        manager.uninstall("coder")
    except Exception:
        pass


class _CliSide(jobctl.LocalJobs):
    """This process seen from a CLI run: the server's jobs are not in it."""

    def get(self, job_id, *, sample_ports=False):
        return None

    def list(self, owner):
        return []

    def ids(self):
        return []

    def release(self, owner, *, keep_lease=False):
        return []


@pytest.fixture
def cli_side(monkeypatch):
    """The test server runs in this process; a real CLI does not see its
    registry, so the CLI side reaches the jobs only over HTTP."""
    monkeypatch.setattr(jobctl, "local_jobs", _CliSide())


def _sleeper(seconds: int = 60) -> str:
    return f'"{sys.executable}" -c "import time; time.sleep({seconds})"'


def _job_id(res) -> str:
    return res.output.split("<job>")[1].split("</job>")[0]


def _project(tmp_path) -> Path:
    folder = tmp_path / "proj"
    folder.mkdir(exist_ok=True)
    return folder


def test_a_cli_job_is_started_by_the_server_and_leased(coder_app, cli_side, tmp_path):
    host = RemoteJobs(coder_app.root, OWNER_KEY)
    try:
        res = tool_run_shell_background(_project(tmp_path), _sleeper(), _owner="cli-1",
                                        _jobs=host)
        assert res.ok, res.output
        assert "cannot be kept" not in res.output
        job_id = _job_id(res)
        job = bg.get_registry().get(job_id)
        assert job.owner == "cli-1" and job.label == _sleeper()
        assert host.holds("cli-1")
        deadline = time.monotonic() + 10
        while not jobctl.leases._open.get("cli-1"):
            assert time.monotonic() < deadline, "the lease never opened"
            time.sleep(0.05)
        checked = tool_check_shell_job(_project(tmp_path), job_id, _owner="cli-1",
                                       _jobs=host)
        assert checked.ok and "<state>running</state>" in checked.output
        assert "<lifetime>stops when this run ends" in checked.output
        killed = tool_kill_shell_job(_project(tmp_path), job_id, _owner="cli-1",
                                     _jobs=host)
        assert killed.ok and "killed" in killed.output
        assert job.state == "killed"
    finally:
        host.close()


def test_the_environment_of_the_cli_reaches_the_server_job(coder_app, tmp_path,
                                                          monkeypatch):
    monkeypatch.setenv("D5B_CLI_ONLY", "from-the-cli")
    host = RemoteJobs(coder_app.root, OWNER_KEY)
    try:
        code = "import os,time; print(os.environ.get('D5B_CLI_ONLY'), flush=True); time.sleep(30)"
        res = tool_run_shell_background(_project(tmp_path),
                                        f'"{sys.executable}" -c "{code}"',
                                        _owner="cli-env", _jobs=host)
        job = bg.get_registry().get(_job_id(res))
        deadline = time.monotonic() + 10
        while "from-the-cli" not in job.output()[0]:
            assert time.monotonic() < deadline, job.output()
            time.sleep(0.1)
    finally:
        host.close()


@pytest.mark.parametrize("approved", [True, False])
def test_the_users_approval_reaches_the_server_job(coder_app, tmp_path, approved):
    """Only a command the user approved starts on the server without the mark that
    makes localm refuse to change its keys and settings."""
    from localm.config import CODER_COMMAND_ENV, approved_coder_command
    host = RemoteJobs(coder_app.root, OWNER_KEY)
    try:
        code = f"import os; print('marked', '{CODER_COMMAND_ENV}' in os.environ, flush=True)"
        with approved_coder_command(approved):
            res = tool_run_shell_background(_project(tmp_path),
                                            f'"{sys.executable}" -c "{code}"',
                                            _owner="cli-ok", _jobs=host)
        assert "cannot be kept" not in res.output, res.output
        job = bg.get_registry().get(_job_id(res))
        deadline = time.monotonic() + 20
        while "marked" not in job.output()[0]:
            assert time.monotonic() < deadline, job.output()
            time.sleep(0.1)
        assert f"marked {not approved}" in job.output()[0]
    finally:
        host.close()


def test_the_end_of_a_cli_run_releases_its_jobs_on_the_server(coder_app, cli_side,
                                                            tmp_path):
    host = RemoteJobs(coder_app.root, OWNER_KEY)
    agent = SimpleNamespace(cwd=_project(tmp_path), job_owner="cli-2", job_host=host,
                            job_choice=None)
    try:
        stop = tool_run_shell_background(agent.cwd, _sleeper(), _owner="cli-2", _jobs=host)
        keep = tool_run_shell_background(agent.cwd, _sleeper(61), _owner="cli-2",
                                         _jobs=host)
        host.set_disposition(_job_id(keep), "keep")
        lines = jobs_run.finish(agent)
        assert bg.get_registry().get(_job_id(stop)).state == "killed"
        assert bg.get_registry().get(_job_id(keep)).state == "running"
        assert any(_job_id(keep) in ln and "kept running by your choice" in ln
                   for ln in lines), lines
        assert any(_job_id(stop) in ln and "stopped with this run" in ln
                   for ln in lines), lines
        assert not host.holds("cli-2")
    finally:
        host.close()


def test_a_cli_that_went_away_has_its_jobs_ended_after_the_grace(coder_app, tmp_path,
                                                                 monkeypatch):
    monkeypatch.setattr(jobctl.leases, "grace", 0.5)
    host = RemoteJobs(coder_app.root, OWNER_KEY)
    stop = tool_run_shell_background(_project(tmp_path), _sleeper(), _owner="cli-3",
                                     _jobs=host)
    keep = tool_run_shell_background(_project(tmp_path), _sleeper(61), _owner="cli-3",
                                     _jobs=host)
    host.set_disposition(_job_id(keep), "keep")
    deadline = time.monotonic() + 10
    while not jobctl.leases._open.get("cli-3"):
        assert time.monotonic() < deadline
        time.sleep(0.05)
    host.close()
    gone = bg.get_registry().get(_job_id(stop))
    deadline = time.monotonic() + 15
    while gone.state == "running":
        assert time.monotonic() < deadline, "the lapsed lease did not end the job"
        time.sleep(0.1)
    assert bg.get_registry().get(_job_id(keep)).state == "running"


def test_a_server_without_jobs_routes_falls_back_with_a_note(tmp_path):
    served = _Served(FastAPI())
    host = RemoteJobs(served.root, None)
    try:
        res = tool_run_shell_background(_project(tmp_path), _sleeper(), _owner="cli-4",
                                        _jobs=host)
        assert res.ok, res.output
        assert "no background jobs routes" in res.output
        assert "cannot be kept" in res.output
        assert host.unusable and not host.holds("cli-4")
        job = bg.get_registry().get(_job_id(res))
        assert job.disposition == "with_run"
        assert tool_check_shell_job(_project(tmp_path), job.id, _owner="cli-4",
                                    _jobs=host).ok
    finally:
        served.stop()


def test_a_key_without_coder_full_falls_back_with_a_note(coder_app, tmp_path):
    from localm import auth
    made = auth.create_key("plain", ["coder"])
    host = RemoteJobs(coder_app.root, made["key"])
    res = tool_run_shell_background(_project(tmp_path), _sleeper(), _owner="cli-5",
                                    _jobs=host)
    assert res.ok, res.output
    assert "refused this run's key" in res.output and "cannot be kept" in res.output
    assert host.unusable


def test_no_server_answering_falls_back_and_is_tried_again(tmp_path):
    host = RemoteJobs(f"http://127.0.0.1:{_free_port()}", None)
    res = tool_run_shell_background(_project(tmp_path), _sleeper(), _owner="cli-6",
                                    _jobs=host)
    assert res.ok and "is not answering" in res.output
    assert host.unusable is None


def test_a_server_that_stopped_mid_run_is_reported_and_the_run_goes_on(coder_app, cli_side,
                                                                        tmp_path):
    host = RemoteJobs(coder_app.root, OWNER_KEY)
    res = tool_run_shell_background(_project(tmp_path), _sleeper(), _owner="cli-7",
                                    _jobs=host)
    job_id = _job_id(res)
    host.close()
    host.root = f"http://127.0.0.1:{_free_port()}"
    checked = tool_check_shell_job(_project(tmp_path), job_id, _owner="cli-7",
                                   _jobs=host)
    assert not checked.ok
    assert "If the localm server stopped, its jobs stopped with it" in checked.output
    agent = SimpleNamespace(cwd=_project(tmp_path), job_owner="cli-7", job_host=host,
                            job_choice=None)
    host.hold("cli-7")
    try:
        notes = jobs_run.port_notes(agent)
        assert any("could not be read" in n for n in notes), notes
    finally:
        host.close()


def test_only_a_loopback_localm_backend_routes_jobs_to_the_server():
    def _backend(url, local=True, anthropic=False):
        return SimpleNamespace(_local_server=local, anthropic=anthropic,
                               _base_url=url, _api_key="k", _verify=True)
    host = for_backend(_backend("http://127.0.0.1:8642/v1"))
    assert host is not None and host.root == "http://127.0.0.1:8642"
    assert for_backend(_backend("http://localhost:9/v1")) is not None
    assert for_backend(_backend("http://192.0.2.5:8642/v1")) is None
    assert for_backend(_backend("http://127.0.0.1:8642/v1", local=False)) is None
    assert for_backend(_backend("http://127.0.0.1:8642/v1", anthropic=True)) is None


def test_cancelling_a_cli_run_ends_its_server_jobs(coder_app, cli_side, tmp_path):
    from localm.plugins.coder.agent.core import Agent
    host = RemoteJobs(coder_app.root, OWNER_KEY)
    agent = Agent.__new__(Agent)
    agent.parent = None
    agent.backend = SimpleNamespace()
    agent.job_owner = "cli-8"
    agent.job_host = host
    agent._cancel_event = threading.Event()
    res = tool_run_shell_background(_project(tmp_path), _sleeper(), _owner="cli-8",
                                    _jobs=host)
    Agent.cancel(agent, "stopped by the user")
    assert bg.get_registry().get(_job_id(res)).state == "killed"
    host.close()


def _stub_server(answer):
    """A server whose start route answers with *answer(request)*."""
    app = FastAPI()

    @app.post("/api/coder/jobs")
    async def _start(request: Request):
        return await answer(request)

    @app.get("/api/coder/jobs/lease")
    async def _lease(owner: str):
        import asyncio

        from fastapi.responses import StreamingResponse

        async def _stream():
            yield "data: {}\n\n"
            while True:
                await asyncio.sleep(0.2)
                yield ": keepalive\n\n"
        return StreamingResponse(_stream(), media_type="text/event-stream")
    return _Served(app)


def test_a_start_whose_answer_is_lost_starts_nothing_here_and_keeps_the_lease(
        tmp_path, monkeypatch):
    import asyncio

    from localm.plugins.coder import jobs_remote

    async def _slow(request):
        await asyncio.sleep(3)
        return {}

    served = _stub_server(_slow)
    monkeypatch.setattr(jobs_remote, "_TIMEOUT_S", 0.5)
    host = RemoteJobs(served.root, None)
    try:
        res = tool_run_shell_background(_project(tmp_path), _sleeper(), _owner="cli-9",
                                        _jobs=host)
        assert not res.ok and "Could not tell whether" in res.output
        assert bg.get_registry().ids() == []
        assert host.holds("cli-9") and host.unusable is None
    finally:
        host.close()
        served.stop()


def test_an_answer_that_is_no_job_record_is_not_taken_for_a_job(tmp_path):
    async def _empty(request):
        return {}

    served = _stub_server(_empty)
    host = RemoteJobs(served.root, None)
    try:
        res = tool_run_shell_background(_project(tmp_path), _sleeper(), _owner="cli-12",
                                        _jobs=host)
        assert not res.ok and "Could not tell whether" in res.output
        assert "not a job record" in res.output
        assert bg.get_registry().ids() == []
    finally:
        host.close()
        served.stop()


def test_a_folder_the_server_refuses_falls_back_to_this_process(tmp_path):
    from fastapi.responses import JSONResponse

    async def _refuse(request):
        return JSONResponse({"detail": "cwd must be an absolute local folder"}, 400)

    served = _stub_server(_refuse)
    host = RemoteJobs(served.root, None)
    try:
        res = tool_run_shell_background(_project(tmp_path), _sleeper(), _owner="cli-10",
                                        _jobs=host)
        assert res.ok, res.output
        assert "cannot run a job in this folder" in res.output
        assert "cannot be kept" in res.output
        assert host.unusable is None and not host.holds("cli-10")
        assert bg.get_registry().get(_job_id(res)).state == "running"
    finally:
        host.close()
        served.stop()


def test_a_run_with_its_own_server_never_keeps(coder_app, cli_side, tmp_path):
    from localm.plugins.coder import job_choices
    from localm.plugins.coder.cli._main import _job_host
    backend = SimpleNamespace(_local_server=True, anthropic=False,
                              _base_url=coder_app.root + "/v1", _api_key=OWNER_KEY,
                              _verify=True)
    host = _job_host(backend, None, own_server=True)
    job_choices.set_project_choice(_project(tmp_path), "keep")
    try:
        res = tool_run_shell_background(_project(tmp_path), _sleeper(), _owner="cli-11",
                                        _jobs=host)
        assert res.ok and "--new" in res.output and "cannot be kept" in res.output
        assert bg.get_registry().get(_job_id(res)).disposition == "with_run"
        agent = SimpleNamespace(cwd=_project(tmp_path), job_owner="cli-11",
                                job_host=host, job_choice=None)
        jobs_run.finish(agent)
        assert bg.get_registry().get(_job_id(res)).state == "killed"
    finally:
        host.close()


def test_a_keep_choice_reaches_the_job_the_server_starts(coder_app, cli_side, tmp_path):
    from localm.plugins.coder import job_choices
    host = RemoteJobs(coder_app.root, OWNER_KEY)
    job_choices.set_project_choice(_project(tmp_path), "keep")
    try:
        res = tool_run_shell_background(_project(tmp_path), _sleeper(), _owner="cli-12",
                                        _jobs=host)
        assert res.ok, res.output
        job = bg.get_registry().get(_job_id(res))
        assert job.disposition == "keep"
        jobctl.set_disposition(job.id, "with_run")
        killed = tool_kill_shell_job(_project(tmp_path), job.id, _owner="cli-12",
                                     _jobs=host)
        assert killed.ok and job.state == "killed"
    finally:
        host.close()
