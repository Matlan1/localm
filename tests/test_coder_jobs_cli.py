# SPDX-License-Identifier: AGPL-3.0-or-later
"""``localm coder jobs`` against a real localm server over HTTP: the list
(kept first, address, run, state), stop, stop --all-kept, keep, unkeep, log and
clear, the reserved first word, a server that cannot be asked, a stop that
fails, and the routes it adds (DELETE /api/coder/jobs, an unreadable record in
the list)."""

from __future__ import annotations

import socket
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from click.testing import CliRunner
from fastapi import FastAPI
from fastapi.testclient import TestClient

from localm.plugins.coder import background as bg
from localm.plugins.coder import jobctl
from localm.plugins.coder.cli import jobs_cli
from localm.plugins.coder.jobs_remote import RemoteJobs

OWNER_KEY = "ownersecret-d5c"
OWNER = {"Authorization": f"Bearer {OWNER_KEY}"}


@pytest.fixture(autouse=True)
def _clean_registry():
    bg.reset_registry()
    yield
    bg.reset_registry()


@pytest.fixture(autouse=True)
def _wide_console():
    """The coder's consoles are 250 columns wide here, so a table cell or a
    line is never folded at the width of the terminal the tests run in."""
    from localm.plugins.coder import display
    consoles = {id(c): c for c in (display.console, jobs_cli.console)}.values()
    saved = [(c, c._width) for c in consoles]
    for c, _width in saved:
        c.width = 250
    yield
    for c, width in saved:
        c._width = width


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


def _app(tmp_path):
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
    return application, manager


@pytest.fixture
def served(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCALM_API_KEY", OWNER_KEY)
    application, manager = _app(tmp_path)
    server = _Served(application)
    yield server
    server.stop()
    try:
        manager.uninstall("coder")
    except Exception:
        pass


@pytest.fixture
def one_server(served, monkeypatch):
    """`localm coder jobs` sees the test server as this home's only server."""
    monkeypatch.setattr(jobs_cli, "_servers", lambda: [
        jobs_cli._Server(served.port, served.root, RemoteJobs(served.root, OWNER_KEY))])
    return served


@pytest.fixture
def stop_spy(monkeypatch):
    seen: list[str] = []
    real = jobctl.stop

    def _spy(job):
        seen.append(job.id)
        return real(job)

    monkeypatch.setattr(jobctl, "stop", _spy)
    return seen


def _cli(*args):
    from localm.plugins.coder.cli import main
    return CliRunner().invoke(main, ["jobs", *args], catch_exceptions=False)


def _sleeper(tag: str) -> list:
    return [sys.executable, "-c", f"import time; time.sleep(120)  # {tag}"]


def _http_server(port: int) -> list:
    return [sys.executable, "-m", "http.server", str(port), "--bind", "127.0.0.1"]


def _answers(port: int) -> bool:
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=0.5):
            return True
    except OSError:
        return False


def _wait(predicate, timeout: float = 30.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.1)
    return predicate()


def _wait_ports(job, timeout: float = 30.0) -> list:
    assert _wait(lambda: bool(job.ports), timeout), f"{job.id} opened no counted port"
    return job.ports


# --------------------------------------------------------------------------- #
#  The reserved first word                                                     #
# --------------------------------------------------------------------------- #

def test_jobs_as_the_first_word_runs_the_jobs_command_not_a_task(monkeypatch):
    """No coder plugin is installed in this home, so a task would be refused
    with exit 1; the jobs command runs and says no server runs."""
    monkeypatch.setattr(jobs_cli, "_servers", lambda: [])
    result = _cli()
    assert result.exit_code == 0, result.output
    assert "No localm server is running for this home" in result.output
    assert "coder plugin is not active" not in result.output


# --------------------------------------------------------------------------- #
#  list / stop / keep / unkeep / log / clear                                   #
# --------------------------------------------------------------------------- #

def test_the_list_shows_kept_jobs_first_with_address_run_and_state(one_server, tmp_path):
    plain = jobctl.start(_sleeper("plain"), tmp_path, owner="run-a",
                         run_label="coder CLI run", label="tsc --watch")
    time.sleep(0.05)
    port = _free_port()
    kept = jobctl.start(_http_server(port), tmp_path, owner="run-b",
                        disposition="keep", label=f"python -m http.server {port}")
    time.sleep(0.05)
    newer = jobctl.start(_sleeper("newer"), tmp_path, owner="run-c", label="vite build --watch")
    try:
        _wait_ports(kept)
        result = _cli("list")
        assert result.exit_code == 0, result.output
        out = result.output
        assert kept.id in out and plain.id in out and newer.id in out
        assert out.index(kept.id) < min(out.index(plain.id), out.index(newer.id)), \
            "a kept job is not listed first"
        assert str(kept.ports[0]["url"]) in out
        assert "kept" in out and "running" in out
        assert "coder CLI run" in out
        assert "localm coder jobs stop <id>" in out
    finally:
        plain.kill()
        kept.kill()
        newer.kill()


def test_jobs_stop_frees_the_port_through_jobctl_stop(one_server, tmp_path, stop_spy):
    port = _free_port()
    kept = jobctl.start(_http_server(port), tmp_path, owner="run-b", disposition="keep")
    try:
        _wait_ports(kept)
        assert _answers(port)
        result = _cli("stop", kept.id)
        assert result.exit_code == 0, result.output
        assert stop_spy == [kept.id]
        assert _wait(lambda: not _answers(port), 15), "the port still answers"
    finally:
        kept.kill()


def test_stop_all_kept_stops_only_the_kept_jobs(one_server, tmp_path):
    plain = jobctl.start(_sleeper("plain"), tmp_path, owner="run-a")
    kept = jobctl.start(_sleeper("kept"), tmp_path, owner="run-b", disposition="keep")
    try:
        result = _cli("stop", "--all-kept")
        assert result.exit_code == 0, result.output
        assert _wait(lambda: kept.state != "running")
        assert plain.state == "running"
    finally:
        plain.kill()
        kept.kill()


def test_a_stop_that_fails_is_reported_and_exits_1(one_server, tmp_path, monkeypatch):
    job = jobctl.start(_sleeper("stuck"), tmp_path, owner="run-a")
    monkeypatch.setattr(jobctl, "stop", lambda j: "kill FAILED - access denied")
    try:
        result = _cli("stop", job.id)
        assert result.exit_code == 1, result.output
        assert "kill FAILED - access denied" in result.output
    finally:
        monkeypatch.undo()
        job.kill()


def test_keep_and_unkeep(one_server, tmp_path):
    job = jobctl.start(_sleeper("k"), tmp_path, owner="run-a")
    try:
        result = _cli("keep", job.id)
        assert result.exit_code == 0, result.output
        assert job.disposition == "keep"
        assert f"localm coder jobs stop {job.id}" in result.output
        result = _cli("unkeep", job.id)
        assert result.exit_code == 0, result.output
        assert job.disposition == "with_run"
    finally:
        job.kill()


def test_log_prints_the_last_lines(one_server, tmp_path):
    code = "for i in range(500): print('line', i)"
    job = jobctl.start([sys.executable, "-c", code], tmp_path, owner="run-a")
    assert _wait(lambda: job.state != "running")
    result = _cli("log", job.id, "-n", "3")
    assert result.exit_code == 0, result.output
    assert "line 499" in result.output and "line 497" in result.output
    assert "line 496" not in result.output
    assert _cli("logs", job.id).exit_code == 0


def test_clear_takes_out_ended_jobs(one_server, tmp_path):
    ended = jobctl.start([sys.executable, "-c", "pass"], tmp_path, owner="run-a")
    running = jobctl.start(_sleeper("r"), tmp_path, owner="run-a")
    try:
        assert _wait(lambda: ended.state != "running")
        result = _cli("clear")
        assert result.exit_code == 0, result.output
        assert "1 ended job(s)" in result.output
        assert jobctl.get(ended.id) is None and jobctl.get(running.id) is running
    finally:
        running.kill()


def test_an_unknown_id_and_one_on_two_servers(one_server, tmp_path, monkeypatch):
    job = jobctl.start(_sleeper("x"), tmp_path, owner="run-a")
    try:
        result = _cli("stop", "job_nothere")
        assert result.exit_code == 1 and "No background job job_nothere" in result.output
        twice = [jobs_cli._Server(one_server.port, one_server.root,
                                  RemoteJobs(one_server.root, OWNER_KEY)),
                 jobs_cli._Server(one_server.port + 0, one_server.root + "/",
                                  RemoteJobs(one_server.root, OWNER_KEY))]
        monkeypatch.setattr(jobs_cli, "_servers", lambda: twice)
        result = _cli("stop", job.id)
        assert result.exit_code == 2 and "--port" in result.output
        assert job.state == "running"
    finally:
        job.kill()


def test_a_server_that_cannot_be_asked_is_named_and_the_others_listed(
        served, tmp_path, monkeypatch):
    job = jobctl.start(_sleeper("x"), tmp_path, owner="run-a", label="still listed")
    dead = f"http://127.0.0.1:{_free_port()}"
    monkeypatch.setattr(jobs_cli, "_servers", lambda: [
        jobs_cli._Server(1, dead, RemoteJobs(dead, OWNER_KEY)),
        jobs_cli._Server(2, dead, problem="it is registered but did not answer"),
        jobs_cli._Server(served.port, served.root, RemoteJobs(served.root, OWNER_KEY))])
    try:
        result = _cli()
        assert result.exit_code == 1, result.output
        assert "still listed" in result.output
        assert result.output.count(f"Could not ask the localm server at {dead}") == 2
    finally:
        job.kill()


def test_the_servers_of_this_home_are_found_from_its_registry(served, monkeypatch):
    from localm import instances
    rows = [{"host": "127.0.0.1", "port": served.port, "scheme": "http",
             "alive": True, "token": None, "pid": 0}]
    monkeypatch.setattr(instances, "snapshot", lambda *a, **k: rows)
    found = jobs_cli._servers()
    assert len(found) == 1 and found[0].problem is None, found[0].problem
    host = found[0].host
    assert host is not None and host.list(None) == []
    assert host.token == OWNER_KEY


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


def test_ctrl_c_stops_the_runs_server_jobs_and_keeps_its_lease(served, tmp_path,
                                                                monkeypatch):
    """A REPL attached to a server: Ctrl+C stops the run's jobs that are not
    kept, and the run keeps its lease, so its later end still releases a job
    the user lets go after the Ctrl+C."""
    from localm.plugins.coder import jobs_run
    monkeypatch.setattr(jobctl, "local_jobs", _CliSide())
    host = RemoteJobs(served.root, OWNER_KEY)
    agent: Any = SimpleNamespace(cwd=tmp_path, job_owner="repl-run", job_host=host,
                                 job_choice=None, job_questions=True)
    plain, _ = host.start(_sleeper("plain"), tmp_path, label="tsc --watch", env=None,
                          owner="repl-run")
    kept, _ = host.start(_sleeper("kept"), tmp_path, label="npm run dev", env=None,
                         owner="repl-run", disposition="keep")
    try:
        lines = jobs_run.interrupted(agent)
        server_plain, server_kept = jobctl.get(plain.id), jobctl.get(kept.id)
        assert server_plain is not None and server_kept is not None
        assert _wait(lambda: server_plain.state != "running")
        assert server_kept.state == "running"
        assert any(f"localm coder jobs stop {kept.id}" in ln for ln in lines), lines
        assert host.holds("repl-run"), "Ctrl+C dropped the run's lease"
        assert jobs_run.user_action(agent, kept.id, "unkeep").startswith(kept.id)
        jobs_run.finish(agent)
        assert _wait(lambda: server_kept.state != "running"), \
            "a job let go after Ctrl+C outlived the run"
    finally:
        host.close()
        for job_id in (plain.id, kept.id):
            job = jobctl.get(job_id)
            if job is not None:
                job.kill()


# --------------------------------------------------------------------------- #
#  The routes                                                                  #
# --------------------------------------------------------------------------- #

@pytest.fixture
def app(tmp_path, monkeypatch):
    home = tmp_path / ".localm"
    monkeypatch.setenv("LOCALM_HOME", str(home))
    monkeypatch.setenv("LOCALM_API_KEY", OWNER_KEY)
    monkeypatch.delenv("LOCALM_REQUIRE_AUTH", raising=False)
    monkeypatch.setattr(Path, "home", staticmethod(lambda: tmp_path))
    import localm.config as _cfg
    monkeypatch.setattr(_cfg, "HOME_DIR", home)
    monkeypatch.setattr(_cfg, "MODELS_DIR", home / "models")
    monkeypatch.setattr(_cfg, "CONFIG_FILE", home / "config.json")
    monkeypatch.setattr(_cfg, "REGISTRY_FILE", home / "registry.json")
    application, manager = _app(tmp_path)
    yield application
    try:
        manager.uninstall("coder")
    except Exception:
        pass


def _key(scopes, privileged=False):
    from localm import auth
    made = auth.create_key("k", scopes, allow_privileged=privileged)
    return {"Authorization": f"Bearer {made['key']}"}


def test_the_clear_route_needs_coder_full_and_clears_only_the_callers_jobs(app, tmp_path):
    with TestClient(app) as client:
        full = _key(["coder:full"], privileged=True)
        mine = client.post("/api/coder/jobs", headers=full, json={
            "argv": [sys.executable, "-c", "pass"], "cwd": str(tmp_path),
            "owner": "r1"}).json()
        theirs = jobctl.start([sys.executable, "-c", "pass"], tmp_path, owner="r2")
        started = jobctl.get(mine["id"])
        assert started is not None
        assert _wait(lambda: started.state != "running" and theirs.state != "running")
        assert client.delete("/api/coder/jobs", headers=_key(["coder"])).status_code == 403
        r = client.delete("/api/coder/jobs", headers=full)
        assert r.status_code == 200 and r.json() == {"cleared": [mine["id"]]}
        assert jobctl.get(theirs.id) is theirs
        r = client.delete("/api/coder/jobs", headers=OWNER)
        assert r.json() == {"cleared": [theirs.id]}


def test_the_list_route_answers_with_an_unreadable_record(app, tmp_path, monkeypatch):
    good = jobctl.start(_sleeper("g"), tmp_path, owner="r")
    bad = jobctl.start(_sleeper("b"), tmp_path, owner="r")

    def _boom():
        raise RuntimeError("state lost")

    monkeypatch.setattr(bad, "status", _boom)
    try:
        with TestClient(app) as client:
            r = client.get("/api/coder/jobs", headers=OWNER)
        assert r.status_code == 200, r.text
        states = {j["id"]: j["state"] for j in r.json()["jobs"]}
        assert states == {good.id: "running", bad.id: "unreadable"}
    finally:
        monkeypatch.undo()
        good.kill()
        bad.kill()


def test_a_gui_confirm_for_a_kept_job_carries_its_reason(monkeypatch):
    """The session's approval event says why it asks and what "always" covers; an
    ordinary approval carries neither."""
    from localm.plugins.coder import sessions
    from localm.plugins.coder.asks import JOB, Question, Reason, asking, box_for
    from localm.plugins.coder.display import requiring_exact_approval
    pushed: list = []
    fake: Any = SimpleNamespace(allowed_tools=set(), _lock=threading.Lock(), _pending={},
                                _push=pushed.append, _diff_preview=lambda call: None,
                                closed=False, agent=SimpleNamespace(stop_pending=False))
    fake._register_pending = lambda p: sessions.CoderSession._register_pending(fake, p)
    fake._await_answer = lambda p, own: sessions.CoderSession._await_answer(fake, p, own=own)
    call = SimpleNamespace(name="kill_shell_job", args={"job_id": "job_x"})
    monkeypatch.setattr(sessions, "_confirm_timeout", lambda: 0.01)
    why = [Reason("job_kept", JOB, {"job": "npm run dev"}, (("job", "npm run dev"),))]
    with asking(Question(why, box_for("kill_shell_job", why, (), False))), requiring_exact_approval(True):
        sessions.CoderSession._confirm(fake, call)
    sessions.CoderSession._confirm(fake, call)
    requests_ = [e for e in pushed if e.get("type") == "confirm_request"]
    assert requests_[0]["exact"] is True
    assert requests_[0]["reasons"] == [{"code": "job_kept", "args": {"job": "npm run dev"}}]
    assert requests_[0]["box"] == {"code": "job", "args": {"job": "npm run dev"}, "also": []}
    assert requests_[1]["exact"] is False and requests_[1]["reasons"] is None and requests_[1]["box"] is None
