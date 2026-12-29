# SPDX-License-Identifier: AGPL-3.0-or-later
"""The /api/coder/jobs routes: who may use them, and that the environment a
start carries reaches the job and never a log.

Permission (maintainer decision): the same as running shell commands in the
coder, the owner key or a coder:full key; no loopback or Origin rule on top. A
non-owner key sees and acts on only its own jobs and its own sessions' jobs.
"""

from __future__ import annotations

import itertools
import logging
import os
import sys
import time
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from localm.plugins.coder import background as bg
from localm.plugins.coder import jobctl
from localm.plugins.gui.web import attach_gui

OWNER = {"Authorization": "Bearer ownersecret"}
_SECRET = "envsecret-5d1c"


@pytest.fixture(autouse=True)
def _clean_registry():
    bg.reset_registry()
    jobctl.local_jobs.noted = False   # the once-per-process "cannot be kept" note
    yield
    bg.reset_registry()
    jobctl.local_jobs.noted = False


@pytest.fixture
def app(tmp_path, monkeypatch):
    home = tmp_path / ".localm"
    monkeypatch.setenv("LOCALM_HOME", str(home))
    monkeypatch.setenv("LOCALM_API_KEY", "ownersecret")
    monkeypatch.delenv("LOCALM_REQUIRE_AUTH", raising=False)
    monkeypatch.setattr(Path, "home", staticmethod(lambda: tmp_path))
    import localm.config as _cfg
    monkeypatch.setattr(_cfg, "HOME_DIR", home)
    monkeypatch.setattr(_cfg, "MODELS_DIR", home / "models")
    monkeypatch.setattr(_cfg, "CONFIG_FILE", home / "config.json")
    monkeypatch.setattr(_cfg, "REGISTRY_FILE", home / "registry.json")
    from localm.plugins.engine import PluginManager
    application = FastAPI()
    manager = PluginManager(application, external_root=tmp_path / "noplugins")
    manager.install("coder")

    async def switch_model(name):
        pass

    attach_gui(application, self_url="http://127.0.0.1:9/v1",
               switch_model=switch_model, active_model=lambda: "m")
    application.state.root_dir = str(tmp_path)
    yield application
    try:
        manager.uninstall("coder")
    except Exception:
        pass


def _key(scopes, privileged=False):
    from localm import auth
    made = auth.create_key("k", scopes, allow_privileged=privileged)
    return {"Authorization": f"Bearer {made['key']}"}


_starts = itertools.count()


def _start_body(tmp_path, owner="run-1", code=None, env=None):
    if code is None:
        code = f"import time; time.sleep(60)  # start {next(_starts)}"
    return {"argv": [sys.executable, "-c", code], "cwd": str(tmp_path),
            "owner": owner, "env": env}


def _routes(job_id="job_x"):
    return [("post", "/api/coder/jobs", {"argv": ["x"], "cwd": "/", "owner": "o"}),
            ("get", "/api/coder/jobs", None),
            ("get", "/api/coder/jobs/lease?owner=o", None),
            ("post", "/api/coder/jobs/release", {"owner": "o"}),
            ("get", f"/api/coder/jobs/{job_id}", None),
            ("post", f"/api/coder/jobs/{job_id}/disposition", {"disposition": "keep"}),
            ("post", f"/api/coder/jobs/{job_id}/stop", None)]


def test_a_key_that_cannot_run_shell_commands_is_refused_every_job_route(app, tmp_path):
    with TestClient(app) as client:
        started = client.post("/api/coder/jobs", headers=OWNER, json=_start_body(tmp_path))
        assert started.status_code == 200, started.text
        job_id = started.json()["id"]
        plain = _key(["coder"])
        for method, url, body in _routes(job_id):
            r = getattr(client, method)(url, headers=plain,
                                        **({"json": body} if body is not None else {}))
            assert r.status_code == 403, (method, url, r.status_code, r.text)
        assert bg.get_registry().get(job_id).state == "running"


def test_no_key_is_refused(app, tmp_path):
    with TestClient(app) as client:
        r = client.post("/api/coder/jobs", json=_start_body(tmp_path))
        assert r.status_code in (401, 403)
        assert bg.get_registry().ids() == []


def test_the_owner_starts_lists_keeps_and_stops_a_job(app, tmp_path):
    with TestClient(app) as client:
        r = client.post("/api/coder/jobs", headers=OWNER,
                        json={**_start_body(tmp_path), "run_label": "coder CLI run"})
        assert r.status_code == 200, r.text
        job = r.json()
        assert job["owner"] == "run-1" and job["run_label"] == "coder CLI run"
        assert job["disposition"] == "with_run" and job["state"] == "running"
        listed = client.get("/api/coder/jobs", headers=OWNER).json()["jobs"]
        assert [j["id"] for j in listed] == [job["id"]]
        kept = client.post(f"/api/coder/jobs/{job['id']}/disposition", headers=OWNER,
                           json={"disposition": "keep"}).json()
        assert kept["disposition"] == "keep"
        released = client.post("/api/coder/jobs/release", headers=OWNER,
                               json={"owner": "run-1"}).json()
        assert released == {"stopped": []}
        stopped = client.post(f"/api/coder/jobs/{job['id']}/stop", headers=OWNER).json()
        assert stopped["outcome"] == "killed" and stopped["state"] == "killed"


def test_a_coder_full_key_sees_only_its_own_jobs(app, tmp_path):
    full = _key(["coder:full"], privileged=True)
    with TestClient(app) as client:
        mine = client.post("/api/coder/jobs", headers=full,
                           json=_start_body(tmp_path, owner="run-k")).json()
        owners = client.post("/api/coder/jobs", headers=OWNER,
                             json=_start_body(tmp_path, owner="run-o")).json()
        listed = client.get("/api/coder/jobs", headers=full).json()["jobs"]
        assert [j["id"] for j in listed] == [mine["id"]]
        for method, url, body in _routes(owners["id"])[4:]:
            r = getattr(client, method)(url, headers=full,
                                        **({"json": body} if body is not None else {}))
            assert r.status_code == 404, (method, url, r.status_code)
        r = client.post("/api/coder/jobs/release", headers=full, json={"owner": "run-o"})
        assert r.json() == {"stopped": []}
        assert bg.get_registry().get(owners["id"]).state == "running"
        everyone = client.get("/api/coder/jobs", headers=OWNER).json()["jobs"]
        assert {j["id"] for j in everyone} == {mine["id"], owners["id"]}


def test_only_the_owner_can_say_that_a_command_was_approved(app, tmp_path, monkeypatch):
    from localm.config import coder_command_mark
    marked = []
    launch = jobctl.launch
    monkeypatch.setattr(jobctl, "launch", lambda *a, **kw: (
        marked.append(bool(coder_command_mark())), launch(*a, **kw))[1])
    full = _key(["coder:full"], privileged=True)
    with TestClient(app) as client:
        for headers, approved in ((OWNER, True), (OWNER, False), (full, True)):
            r = client.post("/api/coder/jobs", headers=headers,
                            json={**_start_body(tmp_path), "approved": approved})
            assert r.status_code == 200, r.text
    assert marked == [False, True, True]


def test_the_environment_reaches_the_job_and_no_log(app, tmp_path, caplog):
    env = {**os.environ, "D5A_SECRET": _SECRET}
    code = "import os; print('got', os.environ.get('D5A_SECRET'))"
    caplog.set_level(logging.DEBUG)
    with TestClient(app) as client:
        r = client.post("/api/coder/jobs", headers=OWNER,
                        json=_start_body(tmp_path, code=code, env=env))
        assert r.status_code == 200, r.text
        job_id = r.json()["id"]
        job = bg.get_registry().get(job_id)
        deadline = time.monotonic() + 20
        while job.state == "running" and time.monotonic() < deadline:
            time.sleep(0.05)
        detail = client.get(f"/api/coder/jobs/{job_id}?output_chars=500",
                            headers=OWNER).json()
    assert f"got {_SECRET}" in detail["stdout"], "the environment never reached the job"
    assert _SECRET not in caplog.text
    assert _SECRET not in str({k: v for k, v in detail.items() if k != "stdout"})
    logs = Path(os.environ["LOCALM_HOME"]) / "logs"
    for path in (logs.rglob("*") if logs.exists() else ()):
        if path.is_file():
            assert _SECRET not in path.read_text(encoding="utf-8", errors="replace")


def test_a_start_at_the_run_cap_names_the_running_jobs(app, tmp_path, monkeypatch):
    monkeypatch.setitem(bg.get_registry().owner_caps, "shell", 1)
    with TestClient(app) as client:
        first = client.post("/api/coder/jobs", headers=OWNER, json=_start_body(tmp_path))
        second = client.post("/api/coder/jobs", headers=OWNER, json=_start_body(tmp_path))
    assert second.status_code == 409
    assert first.json()["id"] in second.json()["detail"]


def test_a_bad_start_is_refused(app, tmp_path):
    with TestClient(app) as client:
        r = client.post("/api/coder/jobs", headers=OWNER,
                        json={**_start_body(tmp_path), "cwd": str(tmp_path / "nope")})
        assert r.status_code == 400
        r = client.post("/api/coder/jobs", headers=OWNER,
                        json={**_start_body(tmp_path), "cwd": "relative"})
        assert r.status_code == 400
        r = client.post("/api/coder/jobs", headers=OWNER,
                        json={**_start_body(tmp_path), "argv": []})
        assert r.status_code == 400
    assert bg.get_registry().ids() == []


def test_a_port_sample_that_hangs_answers_with_the_last_ports(app, tmp_path, monkeypatch):
    import sys
    import threading
    plugs = [m for m in list(sys.modules.values())
             if hasattr(m, "coder_job_get") and hasattr(m, "_PORT_SAMPLE_TIMEOUT_S")]
    assert plugs, "the coder plug module was not found"
    for module in plugs:
        monkeypatch.setattr(module, "_PORT_SAMPLE_TIMEOUT_S", 0.3)
    release = threading.Event()
    monkeypatch.setattr(jobctl, "ports", lambda job: release.wait(30) and [])
    last = [{"port": 5173, "host": "127.0.0.1", "url": "http://localhost:5173",
             "proven": True}]
    try:
        with TestClient(app) as client:
            job_id = client.post("/api/coder/jobs", headers=OWNER,
                                 json=_start_body(tmp_path)).json()["id"]
            bg.get_registry().get(job_id).ports = list(last)
            began = time.monotonic()
            r = client.get(f"/api/coder/jobs/{job_id}", headers=OWNER)
            took = time.monotonic() - began
    finally:
        release.set()
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["ports_stale"] is True and body["ports"] == last
    assert took < 5, took


# --------------------------------------------------------------------------- #
#  Every surface reaches jobctl.stop                                            #
# --------------------------------------------------------------------------- #

@pytest.fixture
def stop_spy(monkeypatch):
    seen: list[str] = []
    real = jobctl.stop

    def _spy(job):
        seen.append(job.id)
        return real(job)

    monkeypatch.setattr(jobctl, "stop", _spy)
    return seen


def test_the_stop_and_release_routes_reach_jobctl_stop(app, tmp_path, stop_spy):
    with TestClient(app) as client:
        a = client.post("/api/coder/jobs", headers=OWNER, json=_start_body(tmp_path)).json()
        b = client.post("/api/coder/jobs", headers=OWNER, json=_start_body(tmp_path)).json()
        client.post(f"/api/coder/jobs/{a['id']}/stop", headers=OWNER)
        client.post("/api/coder/jobs/release", headers=OWNER, json={"owner": "run-1"})
    assert stop_spy == [a["id"], b["id"]]


def _wait_state(job, timeout=30.0):
    deadline = time.monotonic() + timeout
    while job.state == "running" and time.monotonic() < deadline:
        time.sleep(0.05)
    return job.state


@pytest.mark.parametrize("ending", [
    "delete route", "idle reap", "key revoked", "plugin unloaded",
    "server closes every session", "a close step raises"])
def test_every_way_a_session_ends_stops_its_jobs_but_not_a_kept_one(
        app, tmp_path, monkeypatch, ending):
    from localm import auth
    from localm.plugins.coder import sessions as sessions_mod
    headers = OWNER
    key_id = None
    if ending == "key revoked":
        made = auth.create_key("dev", ["coder:full"], allow_privileged=True)
        headers, key_id = {"Authorization": f"Bearer {made['key']}"}, made["id"]
    with TestClient(app) as client:
        r = client.post("/api/coder/sessions", headers=headers, json={"cwd": str(tmp_path)})
        assert r.status_code == 200, r.text
        sid = r.json()["id"]
        mgr = app.state.coder_sessions
        session = mgr.get(sid)
        owner = session.agent.job_owner
        plain = client.post("/api/coder/jobs", headers=headers,
                            json=_start_body(tmp_path, owner=owner)).json()
        kept = client.post("/api/coder/jobs", headers=headers,
                           json=_start_body(tmp_path, owner=owner)).json()
        assert client.post(f"/api/coder/jobs/{kept['id']}/disposition", headers=headers,
                           json={"disposition": "keep"}).status_code == 200
        if ending == "delete route":
            assert client.delete(f"/api/coder/sessions/{sid}", headers=headers).status_code == 200
        elif ending == "idle reap":
            assert mgr.reap_idle(max_idle_s=0, now=time.time() + 60) == [sid]
        elif ending == "key revoked":
            assert auth.revoke_key(key_id) is True
        elif ending == "plugin unloaded":
            assert sessions_mod.stop_all_live_sessions() >= 1
        elif ending == "server closes every session":
            assert mgr.close_all() >= 1
        else:
            def _boom(*a, **k):
                raise RuntimeError("checkpoint write failed (test)")
            monkeypatch.setattr(session, "persist_checkpoint", _boom)
            with pytest.raises(RuntimeError):
                mgr.remove(sid)
    reg = bg.get_registry()
    assert _wait_state(reg.get(plain["id"])) == "killed", (
        f"{ending}: the session ended but its job still runs")
    if ending == "key revoked":
        assert _wait_state(reg.get(kept["id"])) == "killed", (
            "a kept job outlived the revoke of the key that started it")
    else:
        assert reg.get(kept["id"]).state == "running", f"{ending}: a kept job was stopped"


def test_a_revoked_key_s_own_jobs_stop_kept_or_not(app, tmp_path):
    """Jobs a key started through the route for a run of its own (a coder CLI
    run, not a GUI session) stop when that key is revoked, kept ones too."""
    from localm import auth
    made = auth.create_key("cli", ["coder:full"], allow_privileged=True)
    key = {"Authorization": f"Bearer {made['key']}"}
    with TestClient(app) as client:
        a = client.post("/api/coder/jobs", headers=key,
                        json=_start_body(tmp_path, owner="cli-run")).json()
        b = client.post("/api/coder/jobs", headers=key,
                        json=_start_body(tmp_path, owner="cli-run")).json()
        client.post(f"/api/coder/jobs/{b['id']}/disposition", headers=key,
                    json={"disposition": "keep"})
        mine = client.post("/api/coder/jobs", headers=OWNER,
                           json=_start_body(tmp_path, owner="owner-run")).json()
        assert auth.revoke_key(made["id"]) is True
    reg = bg.get_registry()
    assert _wait_state(reg.get(a["id"])) == "killed"
    assert _wait_state(reg.get(b["id"])) == "killed"
    assert reg.get(mine["id"]).state == "running", "the owner's job was stopped"


def test_an_admin_keystore_key_s_kept_job_stops_on_its_revoke(app, tmp_path):
    """An ADMIN keystore key sees every job like the owner, but its jobs still
    carry the key, so its revoke stops them."""
    from localm import auth
    made = auth.create_key("admin-laptop", ["admin"], allow_privileged=True)
    key = {"Authorization": f"Bearer {made['key']}"}
    with TestClient(app) as client:
        kept = client.post("/api/coder/jobs", headers=key,
                           json=_start_body(tmp_path, owner="admin-run")).json()
        assert client.post(f"/api/coder/jobs/{kept['id']}/disposition", headers=key,
                           json={"disposition": "keep"}).status_code == 200
        mine = client.post("/api/coder/jobs", headers=OWNER,
                           json=_start_body(tmp_path, owner="owner-run")).json()
        assert auth.revoke_key(made["id"]) is True
    reg = bg.get_registry()
    assert _wait_state(reg.get(kept["id"])) == "killed", (
        "an admin keystore key's job outlived its revoke")
    assert reg.get(mine["id"]).state == "running"


def test_a_revoke_logs_the_jobs_it_stopped_and_the_ones_it_could_not(
        app, tmp_path, monkeypatch, caplog):
    from localm import auth
    made = auth.create_key("cli", ["coder:full"], allow_privileged=True)
    key = {"Authorization": f"Bearer {made['key']}"}
    real = jobctl.stop
    with TestClient(app) as client:
        ok = client.post("/api/coder/jobs", headers=key,
                         json=_start_body(tmp_path, owner="cli-run")).json()
        bad = client.post("/api/coder/jobs", headers=key,
                          json=_start_body(tmp_path, owner="cli-run")).json()
        monkeypatch.setattr(jobctl, "stop", lambda job: (
            "kill FAILED - the process is still running" if job.id == bad["id"]
            else real(job)))
        caplog.set_level(logging.INFO, logger="localm")
        assert auth.revoke_key(made["id"]) is True
    stopped = [r for r in caplog.records
               if r.levelno == logging.INFO and ok["id"] in r.getMessage()
               and "stopped background job" in r.getMessage()]
    failed = [r for r in caplog.records
              if r.levelno == logging.WARNING and bad["id"] in r.getMessage()
              and "could not be stopped" in r.getMessage()]
    assert stopped, "the job the revoke stopped was not logged"
    assert failed, "the job the revoke could not stop was not logged at WARNING"
    real(bg.get_registry().get(bad["id"]))


def test_a_revoked_session_key_logs_its_stopped_jobs(app, tmp_path, monkeypatch, caplog):
    from localm import auth
    made = auth.create_key("dev", ["coder:full"], allow_privileged=True)
    key = {"Authorization": f"Bearer {made['key']}"}
    real = jobctl.stop
    with TestClient(app) as client:
        sid = client.post("/api/coder/sessions", headers=key,
                          json={"cwd": str(tmp_path)}).json()["id"]
        owner = app.state.coder_sessions.get(sid).agent.job_owner
        ok = client.post("/api/coder/jobs", headers=OWNER,
                         json=_start_body(tmp_path, owner=owner)).json()
        bad = client.post("/api/coder/jobs", headers=OWNER,
                          json=_start_body(tmp_path, owner=owner)).json()
        for j in (ok, bad):
            client.post(f"/api/coder/jobs/{j['id']}/disposition", headers=OWNER,
                        json={"disposition": "keep"})
        monkeypatch.setattr(jobctl, "stop", lambda job: (
            "kill FAILED - the process is still running" if job.id == bad["id"]
            else real(job)))
        caplog.set_level(logging.INFO, logger="localm")
        assert auth.revoke_key(made["id"]) is True
    text = [(r.levelno, r.getMessage()) for r in caplog.records]
    assert any(lvl == logging.INFO and ok["id"] in m and "stopped background job" in m
               for lvl, m in text), text
    assert any(lvl == logging.WARNING and bad["id"] in m and "could not be stopped" in m
               for lvl, m in text), text
    real(bg.get_registry().get(bad["id"]))


@pytest.mark.parametrize("how", ["revoked here", "revoked in another process", "expired"])
def test_a_kept_job_the_agent_of_a_keyed_session_started_stops_with_its_key(
        app, tmp_path, monkeypatch, caplog, how):
    """The agent of a session opened with a keystore key starts a job (the
    run_shell_background tool, as a model call runs it); the job is kept, the
    session closes, then the key is revoked (here or by another process) or
    expires: the job stops and the stop is logged."""
    from localm import auth
    from localm.plugins.coder.tools.shell import tool_run_shell_background
    monkeypatch.setattr(jobctl, "key_watch", jobctl.KeyWatch(interval=0.2))
    expires = time.time() + 6 if how == "expired" else None
    made = auth.create_key("dev", ["coder:full"], allow_privileged=True, expires=expires)
    key = {"Authorization": f"Bearer {made['key']}"}
    script = tmp_path / "sleep.py"
    script.write_text("import time; time.sleep(120)\n", encoding="utf-8")
    caplog.set_level(logging.INFO, logger="localm")
    with TestClient(app) as client:
        r = client.post("/api/coder/sessions", headers=key, json={"cwd": str(tmp_path)})
        assert r.status_code == 200, r.text
        sid = r.json()["id"]
        owner = app.state.coder_sessions.get(sid).agent.job_owner
        res = tool_run_shell_background(tmp_path, f"{sys.executable} -u {script.name}",
                                        _owner=owner)
        assert res.ok, res.output
        job_id = res.output.split("<job>")[1].split("</job>")[0]
        assert client.post(f"/api/coder/jobs/{job_id}/disposition", headers=key,
                           json={"disposition": "keep"}).status_code == 200
        assert client.delete(f"/api/coder/sessions/{sid}", headers=key).status_code == 200
    job = bg.get_registry().get(job_id)
    assert job.state == "running", "the kept job stopped with its session"
    if how == "revoked in another process":
        monkeypatch.setattr(auth, "_revoke_listeners", [])
    if how != "expired":
        assert auth.revoke_key(made["id"]) is True
    assert _wait_state(job, timeout=30) == "killed", f"a key {how} left the job running"
    assert any(r.levelno == logging.INFO and job_id in r.getMessage()
               and "stopped background job" in r.getMessage() for r in caplog.records), (
        "the stop was not logged")


def test_a_start_or_session_open_is_refused_when_the_key_cannot_be_resolved(
        app, tmp_path, monkeypatch):
    """The keystore cannot be read: nothing is started or opened under a key
    whose revoke could not reach it."""
    from localm import auth
    made = auth.create_key("cli", ["coder:full"], allow_privileged=True)
    key = {"Authorization": f"Bearer {made['key']}"}
    with TestClient(app) as client:
        monkeypatch.setattr(auth, "key_hash_live_checked", lambda h, cuts=None: None)
        r = client.post("/api/coder/jobs", headers=key, json=_start_body(tmp_path))
        s = client.post("/api/coder/sessions", headers=key, json={"cwd": str(tmp_path)})
    assert r.status_code == 503, r.text
    assert s.status_code == 503, s.text
    assert bg.get_registry().ids() == []


def test_the_owner_key_needs_no_keystore_read_but_an_admin_keystore_key_does(
        app, tmp_path, monkeypatch):
    """With the keystore unreadable, the owner key (not a keystore entry, not
    revocable) still opens a session and starts a job; an ADMIN keystore key,
    which can be revoked, is refused."""
    from localm import auth
    made = auth.create_key("admin-laptop", ["admin"], allow_privileged=True)
    admin = {"Authorization": f"Bearer {made['key']}"}
    reads: list = []

    def _unreadable(h, cuts=None):
        reads.append(h)
        return None

    with TestClient(app) as client:
        monkeypatch.setattr(auth, "key_hash_live_checked", _unreadable)
        s = client.post("/api/coder/sessions", headers=OWNER, json={"cwd": str(tmp_path)})
        r = client.post("/api/coder/jobs", headers=OWNER, json=_start_body(tmp_path))
        assert reads == [], "the owner key's request read the keystore"
        s_admin = client.post("/api/coder/sessions", headers=admin,
                              json={"cwd": str(tmp_path)})
        r_admin = client.post("/api/coder/jobs", headers=admin, json=_start_body(tmp_path))
    assert s.status_code == 200, s.text
    assert r.status_code == 200, r.text
    assert s_admin.status_code == 503, s_admin.text
    assert r_admin.status_code == 503, r_admin.text
    assert bg.get_registry().ids() == [r.json()["id"]]


@pytest.mark.parametrize("how", ["revoked in another process", "expired"])
def test_the_key_watch_stops_the_jobs_of_a_dead_key(app, tmp_path, monkeypatch, how):
    """A key revoked by another process (no listener here runs) or expired
    stops the jobs it started, through the key watch."""
    from localm import auth
    monkeypatch.setattr(jobctl, "key_watch", jobctl.KeyWatch(interval=0.2))
    expires = time.time() + 3 if how == "expired" else None
    made = auth.create_key("cli", ["coder:full"], allow_privileged=True, expires=expires)
    key = {"Authorization": f"Bearer {made['key']}"}
    with TestClient(app) as client:
        job = client.post("/api/coder/jobs", headers=key,
                          json=_start_body(tmp_path, owner="cli-run")).json()
        mine = client.post("/api/coder/jobs", headers=OWNER,
                           json=_start_body(tmp_path, owner="owner-run")).json()
    reg = bg.get_registry()
    time.sleep(0.6)
    assert reg.get(job["id"]).state == "running", "the job stopped while its key lived"
    if how == "revoked in another process":
        monkeypatch.setattr(auth, "_revoke_listeners", [])
        assert auth.revoke_key(made["id"]) is True
    assert _wait_state(reg.get(job["id"]), timeout=30) == "killed", (
        f"a key {how} left its job running")
    assert reg.get(mine["id"]).state == "running"


def test_closing_a_gui_session_reaches_jobctl_stop_and_spares_a_kept_job(
        app, tmp_path, stop_spy):
    with TestClient(app) as client:
        sid = client.post("/api/coder/sessions", headers=OWNER,
                          json={"cwd": str(tmp_path)}).json()["id"]
        owner = app.state.coder_sessions.get(sid).agent.job_owner
        plain = client.post("/api/coder/jobs", headers=OWNER,
                            json=_start_body(tmp_path, owner=owner)).json()
        kept = client.post("/api/coder/jobs", headers=OWNER,
                           json=_start_body(tmp_path, owner=owner)).json()
        client.post(f"/api/coder/jobs/{kept['id']}/disposition", headers=OWNER,
                    json={"disposition": "keep"})
        assert client.delete(f"/api/coder/sessions/{sid}", headers=OWNER).status_code == 200
    assert stop_spy == [plain["id"]]
    assert bg.get_registry().get(plain["id"]).state == "killed"
    assert bg.get_registry().get(kept["id"]).state == "running"


# --- the port card: scopes of the answer, and the session held open for it ---

def _gui_session(client, tmp_path):
    sid = client.post("/api/coder/sessions", headers=OWNER,
                      json={"cwd": str(tmp_path)}).json()["id"]
    return sid, client.app.state.coder_sessions.get(sid)


def _job_in(client, session, tmp_path):
    job = client.post("/api/coder/jobs", headers=OWNER, json=_start_body(
        tmp_path, owner=session.agent.job_owner)).json()
    return job["id"]


def _opens_a_port(job_id, session=None):
    """A job_port event the way the sampler emits it; the events the session
    receives are collected when *session* is given."""
    from localm.plugins.coder import ports
    seen: list = []
    if session is not None:
        session._push = seen.append
    ports._emit(bg.get_registry().get(job_id),
                {"type": "job_port", "job_id": job_id, "open": True, "port": 5173,
                 "host": "127.0.0.1", "url": "http://127.0.0.1:5173", "proven": True})
    return [e for e in seen if e.get("type") == "job_port"]


def _changes(session):
    return [(e["job_id"], e["state"]) for e in session.history if e["type"] == "job_changed"]


def _until(value, expected, timeout=20.0):
    """Wait until ``value()`` is *expected*, and a moment more for what is too many."""
    deadline = time.monotonic() + timeout
    while value() != expected and time.monotonic() < deadline:
        time.sleep(0.05)
    time.sleep(0.2)
    assert value() == expected


def test_the_page_is_told_once_that_a_job_was_kept_let_go_or_ended(app, tmp_path):
    with TestClient(app) as client:
        _sid, session = _gui_session(client, tmp_path)
        (tmp_path / "other").mkdir()
        _other, elsewhere = _gui_session(client, tmp_path / "other")
        assert elsewhere is not session
        job_id = _job_in(client, session, tmp_path)
        for disposition in ("keep", "with_run"):
            client.post(f"/api/coder/jobs/{job_id}/disposition", headers=OWNER,
                        json={"disposition": disposition})
        client.post(f"/api/coder/jobs/{job_id}/stop", headers=OWNER)
        client.post(f"/api/coder/jobs/{job_id}/stop", headers=OWNER)
        _until(lambda: _changes(session),
               [(job_id, "running"), (job_id, "running"), (job_id, "killed")])
        ended = client.post("/api/coder/jobs", headers=OWNER, json=_start_body(
            tmp_path, owner=session.agent.job_owner, code="pass")).json()["id"]
        _until(lambda: _changes(session)[3:], [(ended, "done")])
        jobctl.set_disposition(_job_in(client, session, tmp_path), "keep")   # the terminal's way
        _until(lambda: len(_changes(session)), 5)
        assert _changes(elsewhere) == []


class _Leftover:
    """A program of a job that lives on until its second kill."""
    pid = 4242

    def __init__(self):
        self.kills = 0

    def kill(self):
        self.kills += 1


@pytest.mark.parametrize("ending", ["a second stop", "by itself"])
def test_what_a_stop_left_running_is_told_and_stopped_again(app, tmp_path, monkeypatch, ending):
    monkeypatch.setattr(bg, "_KILL_GRACE", 1.0)
    program = _Leftover()
    alive = lambda self: [program] if program.kills < 2 else []     # noqa: E731
    with TestClient(app) as client:
        _sid, session = _gui_session(client, tmp_path)
        job_id = _job_in(client, session, tmp_path)
        bg.get_registry().set_disposition(job_id, "keep")
        monkeypatch.setattr(bg.ShellJob, "_surviving_descendants", alive)
        url = f"/api/coder/jobs/{job_id}"
        first = client.post(f"{url}/stop", headers=OWNER).json()
        assert (first["state"], first["left"]) == ("killed", 1)
        (listed,) = client.get("/api/coder/jobs", headers=OWNER).json()["jobs"]
        assert (listed["left"], listed["disposition"]) == (1, "keep")
        assert client.delete("/api/coder/jobs", headers=OWNER).json() == {"cleared": []}
        _until(lambda: _changes(session), [(job_id, "running"), (job_id, "killed")])
        if ending == "by itself":
            program.kills = 2
        again = client.post(f"{url}/stop", headers=OWNER)
        assert again.status_code == 200
        assert (again.json()["state"], again.json()["left"]) == ("killed", 0)
        assert again.json()["outcome"] == ("killed" if ending == "a second stop" else "already killed")
        assert program.kills == 2
        _until(lambda: _changes(session)[2:], [(job_id, "killed")])
        (listed,) = client.get("/api/coder/jobs", headers=OWNER).json()["jobs"]
        assert listed["left"] == 0
        assert client.delete("/api/coder/jobs", headers=OWNER).json() == {"cleared": [job_id]}


def test_a_sub_agent_that_ends_tells_the_page_nothing(app, tmp_path):
    class _Agentish(bg.BackgroundJob):
        kind = "agent"

        def _poll(self):
            return 0

    with TestClient(app) as client:
        _sid, session = _gui_session(client, tmp_path)
        job = bg.get_registry().submit(
            lambda: _Agentish("look around", owner=session.agent.job_owner), kind="agent")
        job.start_watcher()
        assert _wait_state(job) == "done"
        after = _job_in(client, session, tmp_path)
        jobctl.set_disposition(after, "keep")
        _until(lambda: _changes(session), [(after, "running")])


def test_a_disabled_plugin_hears_of_no_change(app):
    from localm.plugins.builtin.coder import plug
    names = [fn.__name__ for fn in bg._change_listeners]
    assert names.count(plug._push_job_changed.__name__) == 1
    for fn in list(bg._change_listeners):
        bg.remove_change_listener(fn)
    job = bg.BackgroundJob("x")
    bg._note_change(job)
    assert bg._changed.empty(), "without a listener nothing is kept"


def _reap(app):
    return app.state.coder_sessions.reap_idle(max_idle_s=0, now=time.time() + 60)


@pytest.mark.parametrize("answer", ["keep", "with_run", "stop"])
def test_an_unanswered_port_card_holds_its_session_open_until_answered(
        app, tmp_path, answer):
    with TestClient(app) as client:
        sid, session = _gui_session(client, tmp_path)
        job_id = _job_in(client, session, tmp_path)
        events = _opens_a_port(job_id, session)
        assert [e["decided"] for e in events] == [None]
        assert session.holds_job_card()
        assert _reap(app) == [], "an idle reap closed a session with an open card"
        if answer == "stop":
            assert client.post(f"/api/coder/jobs/{job_id}/stop", headers=OWNER).status_code == 200
        else:
            assert client.post(f"/api/coder/jobs/{job_id}/disposition", headers=OWNER,
                               json={"disposition": answer}).status_code == 200
        assert not session.holds_job_card()
        assert _reap(app) == [sid]
    state = _wait_state(bg.get_registry().get(job_id))
    assert state == ("running" if answer == "keep" else "killed")


def test_a_card_answered_from_the_cli_or_a_job_that_ended_no_longer_holds(app, tmp_path):
    with TestClient(app) as client:
        _sid, session = _gui_session(client, tmp_path)
        kept = _job_in(client, session, tmp_path)
        gone = _job_in(client, session, tmp_path)
        _opens_a_port(kept)
        _opens_a_port(gone)
        assert session.holds_job_card()
        jobctl.set_disposition(kept, "keep")
        assert session.holds_job_card(), "the second job's card was dropped with the first"
        jobctl.stop(bg.get_registry().get(gone))
        assert not session.holds_job_card()


def test_a_server_that_outlived_its_start_command_holds_its_session_and_is_sampled(app, tmp_path, monkeypatch):
    with TestClient(app) as client:
        _sid, session = _gui_session(client, tmp_path)
        job_id = _job_in(client, session, tmp_path)
        _opens_a_port(job_id)
        job = bg.get_registry().get(job_id)
        jobctl.stop(job)
        sampled = []
        monkeypatch.setattr(jobctl, "ports", lambda job: sampled.append(job.id))
        job.state, job.left = "done", 1
        _opens_a_port(job_id)
        assert session.holds_job_card(), "nobody has answered for the server that still runs"
        assert client.get(f"/api/coder/jobs/{job_id}", headers=OWNER).json()["left"] == 1
        assert sampled == [job_id]
        job.left = 0
        assert not session.holds_job_card()
        client.get(f"/api/coder/jobs/{job_id}", headers=OWNER)
        assert sampled == [job_id]


def test_a_card_nobody_answers_stops_holding_when_the_hold_runs_out(
        app, tmp_path, monkeypatch):
    from localm.plugins.coder import sessions as sessions_mod
    monkeypatch.setattr(sessions_mod, "_JOB_CARD_HOLD_S", 0.3)
    with TestClient(app) as client:
        sid, session = _gui_session(client, tmp_path)
        _opens_a_port(_job_in(client, session, tmp_path))
        assert _reap(app) == []
        time.sleep(0.5)
        assert not session.holds_job_card()
        assert _reap(app) == [sid]


def test_closing_the_session_with_a_card_open_ends_the_card_and_the_job(app, tmp_path):
    with TestClient(app) as client:
        sid, session = _gui_session(client, tmp_path)
        job_id = _job_in(client, session, tmp_path)
        _opens_a_port(job_id)
        assert client.delete(f"/api/coder/sessions/{sid}", headers=OWNER).status_code == 200
        assert not session.holds_job_card()
        late = client.post(f"/api/coder/jobs/{job_id}/disposition", headers=OWNER,
                           json={"disposition": "keep", "scope": "session"})
        assert late.status_code == 200
        assert late.json()["answer"]["remembered"] is False
        assert "No live coder session" in late.json()["answer"]["note"]
    assert _wait_state(bg.get_registry().get(job_id)) == "killed"


def test_a_session_answer_is_remembered_for_the_later_jobs_of_that_session_only(
        app, tmp_path):
    from localm.plugins.coder import job_choices
    with TestClient(app) as client:
        _sid, session = _gui_session(client, tmp_path)
        _other_sid, other = _gui_session(client, tmp_path)
        first = _job_in(client, session, tmp_path)
        _opens_a_port(first)
        r = client.post(f"/api/coder/jobs/{first}/disposition", headers=OWNER,
                        json={"disposition": "keep", "scope": "session"})
        assert r.status_code == 200 and r.json()["answer"]["remembered"] is True, r.text
        assert session.agent.job_choice == "keep"
        assert other.agent.job_choice is None
        assert job_choices.project_choice(tmp_path) is None
        later = _job_in(client, session, tmp_path)
        events = _opens_a_port(later, session)
        assert [(e["decided"], e["level"]) for e in events] == [("keep", "session")]
        assert bg.get_registry().get(later).disposition == "keep"
        assert not session.holds_job_card(), "a decided job still asked"
        elsewhere = _job_in(client, other, tmp_path)
        asked = _opens_a_port(elsewhere, other)
        assert [e["decided"] for e in asked] == [None]
        assert bg.get_registry().get(elsewhere).disposition == "with_run"
        assert any("kept running" in n for n in session.agent._job_answer_notes)
        assert any("this session keeps" in n for n in session.agent._job_answer_notes)


def test_fires_control_a_job_scope_answer_is_remembered_for_nothing(app, tmp_path):
    from localm.plugins.coder import job_choices
    with TestClient(app) as client:
        _sid, session = _gui_session(client, tmp_path)
        first = _job_in(client, session, tmp_path)
        r = client.post(f"/api/coder/jobs/{first}/disposition", headers=OWNER,
                        json={"disposition": "keep"})
        assert r.json()["answer"] == {"scope": "job", "remembered": False, "note": ""}
        assert session.agent.job_choice is None
        assert job_choices.project_choice(tmp_path) is None
        events = _opens_a_port(_job_in(client, session, tmp_path), session)
        assert [e["decided"] for e in events] == [None]


@pytest.mark.parametrize("verb,stored", [("keep", "keep"), ("stop", "stop")])
def test_a_project_answer_is_stored_and_decides_later_jobs_in_the_project(
        app, tmp_path, verb, stored):
    from localm.plugins.coder import job_choices
    with TestClient(app) as client:
        _sid, session = _gui_session(client, tmp_path)
        first = _job_in(client, session, tmp_path)
        if verb == "keep":
            r = client.post(f"/api/coder/jobs/{first}/disposition", headers=OWNER,
                            json={"disposition": "keep", "scope": "project"})
        else:
            r = client.post(f"/api/coder/jobs/{first}/stop", headers=OWNER,
                            json={"scope": "project"})
        assert r.status_code == 200 and r.json()["answer"]["remembered"] is True, r.text
        assert job_choices.project_choice(tmp_path) == stored
        assert session.agent.job_choice is None, "a project answer set the session's"
        _sid2, fresh = _gui_session(client, tmp_path)
        events = _opens_a_port(_job_in(client, fresh, tmp_path), fresh)
        assert [(e["decided"], e["level"]) for e in events] == [(stored, "project")]
        assert not fresh.holds_job_card()


def test_a_corrupt_choices_file_is_left_alone_and_the_answer_still_applies(
        app, tmp_path, caplog):
    from localm.plugins.coder import job_choices
    store = job_choices._store()
    store.parent.mkdir(parents=True, exist_ok=True)
    store.write_text("{ this is not json", encoding="utf-8")
    with TestClient(app) as client:
        _sid, session = _gui_session(client, tmp_path)
        first = _job_in(client, session, tmp_path)
        r = client.post(f"/api/coder/jobs/{first}/disposition", headers=OWNER,
                        json={"disposition": "keep", "scope": "project"})
        assert r.status_code == 200, r.text
        answer = r.json()["answer"]
        assert answer["remembered"] is False and "could not be saved" in answer["note"]
        assert bg.get_registry().get(first).disposition == "keep"
        assert store.read_text(encoding="utf-8") == "{ this is not json"
        events = _opens_a_port(_job_in(client, session, tmp_path), session)
        assert [e["decided"] for e in events] == [None], "an unreadable store decided a job"
        assert session.holds_job_card()


@pytest.mark.parametrize("error", [OSError("disk detail Z:\\secret\\store-7f3a"),
                                   ValueError("value detail 7f3a")])
def test_an_unwritable_store_gives_a_fixed_note_with_no_exception_text(
        app, tmp_path, monkeypatch, caplog, error):
    from localm.plugins.coder import jobs_run

    def _boom(cwd, value):
        raise error

    monkeypatch.setattr(jobs_run, "set_project_choice", _boom)
    caplog.set_level(logging.WARNING, logger="localm")
    with TestClient(app) as client:
        _sid, session = _gui_session(client, tmp_path)
        job_id = _job_in(client, session, tmp_path)
        for url, body in ((f"/api/coder/jobs/{job_id}/disposition",
                           {"disposition": "keep", "scope": "project"}),
                          (f"/api/coder/jobs/{job_id}/stop", {"scope": "project"})):
            r = client.post(url, headers=OWNER, json=body)
            assert r.status_code == 200, r.text
            assert "7f3a" not in r.text, "exception text reached the response"
            answer = r.json()["answer"]
            assert answer["remembered"] is False
            assert answer["note"] == ("The choice for this project could not be saved; "
                                      "the server's log has the cause.")
    assert any("7f3a" in (rec.exc_text or "") or "7f3a" in rec.getMessage()
               for rec in caplog.records), "the cause did not reach the log"


def test_a_key_without_coder_full_cannot_give_a_scoped_answer(app, tmp_path):
    from localm.plugins.coder import job_choices
    with TestClient(app) as client:
        _sid, session = _gui_session(client, tmp_path)
        job_id = _job_in(client, session, tmp_path)
        plain = _key(["coder"])
        for url, body in ((f"/api/coder/jobs/{job_id}/disposition",
                           {"disposition": "keep", "scope": "project"}),
                          (f"/api/coder/jobs/{job_id}/stop", {"scope": "session"})):
            assert client.post(url, headers=plain, json=body).status_code == 403
        assert job_choices.project_choice(tmp_path) is None
        assert session.agent.job_choice is None
        assert bg.get_registry().get(job_id).state == "running"


def test_a_scope_that_is_not_one_is_refused(app, tmp_path):
    with TestClient(app) as client:
        _sid, session = _gui_session(client, tmp_path)
        job_id = _job_in(client, session, tmp_path)
        r = client.post(f"/api/coder/jobs/{job_id}/disposition", headers=OWNER,
                        json={"disposition": "keep", "scope": "forever"})
        assert r.status_code == 422
        assert bg.get_registry().get(job_id).disposition == "with_run"
