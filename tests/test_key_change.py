# SPDX-License-Identifier: AGPL-3.0-or-later
"""The name, the rights and the expiry of a key in use are changed: over the API and in
the terminal. It counts from the next request on, also in a signed-in browser, and what
was started with rights the key lost since ends."""
from __future__ import annotations

import asyncio
import json
import threading
import time
from types import SimpleNamespace

import pytest
from fastapi import Depends
from fastapi.testclient import TestClient

from localm import auth, jobmanager, sessions
from localm.cli import main
from localm.inference.http_server import _require_auth, create_app
from localm.plugins.coder import jobctl
from localm.plugins.coder.sessions import SessionManager
from localm.streaming_response import StreamingResponse

OWNER_KEY = "owner-key-change-0123456789"


@pytest.fixture
def home(tmp_path, monkeypatch):
    import localm.config as cfg
    monkeypatch.setenv("LOCALM_HOME", str(tmp_path))
    monkeypatch.setattr(cfg, "HOME_DIR", tmp_path)
    monkeypatch.setattr(cfg, "MODELS_DIR", tmp_path / "models")
    monkeypatch.setattr(cfg, "CONFIG_FILE", tmp_path / "config.json")
    monkeypatch.setattr(cfg, "REGISTRY_FILE", tmp_path / "registry.json")
    monkeypatch.setattr(sessions, "_CACHE", {"mtime": None, "records": None})
    monkeypatch.setenv("LOCALM_API_KEY", OWNER_KEY)
    return tmp_path


@pytest.fixture
def no_owner_key(home, monkeypatch):
    monkeypatch.delenv("LOCALM_API_KEY")


@pytest.fixture
def client(home):
    with TestClient(create_app(None)) as c:
        yield c


def _h(key):
    return {"Authorization": f"Bearer {key}"}


def _change(c, key, key_id, body):
    return c.patch(f"/v1/keys/{key_id}", content=json.dumps(body),
                   headers={**_h(key), "Content-Type": "application/json"})


def _stored(key_id):
    return next(r for r in json.loads(auth.keystore_file().read_text(encoding="utf-8"))
                if r["id"] == key_id)


def _hash(made):
    return auth.key_hash_of(made["id"])


# ---- what is changed ----

def test_each_part_alone_and_all_together(client):
    made = auth.create_key("phone", ["chat"])
    before = _stored(made["id"])
    assert _change(client, OWNER_KEY, made["id"], {"name": " tablet "}).json() == {
        "id": made["id"], "name": "tablet", "scopes": ["chat"], "can_chat": True, "expires": None}
    assert _change(client, OWNER_KEY, made["id"], {"scopes": ["image", "rag"]}).json()["scopes"] == ["image", "rag"]
    soon = _change(client, OWNER_KEY, made["id"], {"expires_in": 3600}).json()["expires"]
    assert abs(soon - time.time() - 3600) < 60
    r = _change(client, OWNER_KEY, made["id"], {"name": "x", "scopes": ["chat"], "expires": None})
    assert r.status_code == 200, r.text
    after = _stored(made["id"])
    assert (after["name"], after["scopes"], after["expires"]) == ("x", ["chat"], None)
    same = [k for k in before if k not in ("name", "scopes", "expires", "last_used")]
    assert {k: after[k] for k in same} == {k: before[k] for k in same}


def test_the_key_and_its_browser_have_the_new_rights_at_once(client):
    made = auth.create_key("phone", ["chat"])
    assert client.post("/api/session", json={"key": made["key"]}).status_code == 200
    assert client.get("/v1/keys", headers=_h(made["key"])).status_code == 403
    assert _change(client, OWNER_KEY, made["id"], {"scopes": ["chat", "keys:admin"]}).status_code == 200
    assert client.get("/v1/keys", headers=_h(made["key"])).status_code == 200
    assert client.get("/api/session").json()["scopes"] == ["chat", "keys:admin"]
    assert _change(client, OWNER_KEY, made["id"], {"scopes": ["chat"]}).status_code == 200
    assert client.get("/v1/keys", headers=_h(made["key"])).status_code == 403
    assert client.get("/v1/keys").status_code == 403


@pytest.mark.parametrize("body", [
    {}, {"nme": "x"}, {"name": 3}, {"name": "  "}, {"scopes": "chat"}, {"scopes": [1]},
    {"name": "\ud800"}, {"scopes": ["\ud800"]}, {"expires_in": 10 ** 400}, {"scopes_before": ["image"]}, {"expires_in": "soon"}, {"expires_in": True}, {"expires_in": -5}, {"expires_in": 0},
    {"expires": 99999999999}, {"expires": None, "expires_in": 60}, {"name": "x", "chat": True},
    {"scopes": ["chat"], "fs_access": "host"}, {"name": "x", "scopes": ["no:such"]}])
def test_anything_else_is_refused_and_changes_nothing(client, body):
    made = auth.create_key("phone", ["image"])
    before = _stored(made["id"])
    assert _change(client, OWNER_KEY, made["id"], body).status_code == 400
    assert _stored(made["id"]) == before


def test_a_right_of_a_plugin_that_is_gone_is_kept(client):
    made = auth.create_key("phone", ["gone:plugin"], plugin_scopes={"gone:plugin"})
    r = _change(client, OWNER_KEY, made["id"], {"scopes": ["gone:plugin", "chat"]})
    assert r.status_code == 200 and r.json()["scopes"] == ["chat", "gone:plugin"]


@pytest.mark.parametrize("held", [["keys:admin"], ["image"]])
def test_only_the_owner_or_an_admin_key_changes_a_key_itself_included(client, held):
    device = auth.create_key("device", held, allow_privileged=True)
    other = auth.create_key("other", ["chat"])
    for target in (device, other):
        before = _stored(target["id"])["scopes"]
        for body in ({"scopes": ["admin"]}, {"name": "x"}, {"expires": None}):
            assert _change(client, device["key"], target["id"], body).status_code == 403
        assert _stored(target["id"])["scopes"] == before
    admin = auth.create_key("laptop", ["admin"], allow_privileged=True)
    assert _change(client, admin["key"], other["id"], {"scopes": ["coder:full"]}).status_code == 200


def test_unknown_key_and_unreadable_file(client):
    made = auth.create_key("phone", [])
    assert _change(client, OWNER_KEY, "nosuch", {"name": "x"}).status_code == 404
    auth.keystore_file().write_text("not json", encoding="utf-8")
    assert _change(client, OWNER_KEY, made["id"], {"name": "x"}).status_code == 409
    assert auth.keystore_file().read_text(encoding="utf-8") == "not json"


def test_a_change_made_for_other_rights_than_the_key_has_is_refused(client):
    made = auth.create_key("phone", ["image"])
    body = {"name": "x", "scopes": ["image", "chat"], "scopes_before": ["chat", "image"]}
    assert _change(client, OWNER_KEY, made["id"], body).status_code == 409
    assert (_stored(made["id"])["name"], _stored(made["id"])["scopes"]) == ("phone", ["image"])
    assert _change(client, OWNER_KEY, made["id"], {**body, "scopes_before": ["image"]}).status_code == 200


@pytest.mark.parametrize("gone", ["demoted", "revoked", "expired"])
def test_an_admin_key_that_is_none_any_more_when_it_is_written_changes_nothing(client, monkeypatch, gone):
    """Its request was admitted, then the owner's change is written first."""
    guest = auth.create_key("guest", ["chat"])
    real, written = auth._edit_key, []

    def late(*args):
        written.append(args)
        monkeypatch.setattr(auth, "_edit_key", real)
        if gone == "demoted":
            auth.change_key(admin["id"], scopes=["chat"])
        elif gone == "revoked":
            auth.revoke_key(admin["id"])
        else:
            auth.change_key(admin["id"], expires=time.time() + 0.05)
            time.sleep(0.1)
        return real(*args)

    for own, body in ((True, {"scopes": ["admin"]}), (False, {"scopes": ["admin"]}), (False, {"chat": False})):
        admin = auth.create_key("laptop", ["admin"], allow_privileged=True)
        monkeypatch.setattr(auth, "_edit_key", late)
        r = _change(client, admin["key"], (admin if own else guest)["id"], body)
        assert r.status_code == 403, r.text
    assert len(written) == 3
    assert _stored(guest["id"])["scopes"] == ["chat"]


# ---- the last admin key ----

@pytest.mark.parametrize("body", [{"scopes": ["chat"]}, {"expires_in": 60}])
def test_the_last_admin_key_without_an_owner_key_stays_one(no_owner_key, body):
    admin = auth.create_key("laptop", ["admin"], allow_privileged=True)
    auth.create_key("guest", ["admin"], allow_privileged=True, expires=time.time() + 600)
    with TestClient(create_app(None)) as c:
        assert _change(c, admin["key"], admin["id"], body).status_code == 409
        assert (_stored(admin["id"])["scopes"], _stored(admin["id"])["expires"]) == (["admin"], None)
        assert _change(c, admin["key"], admin["id"], {"name": "desk"}).status_code == 200
        second = auth.create_key("second", ["admin"], allow_privileged=True)
        assert _change(c, second["key"], admin["id"], body).status_code == 200


def test_the_only_admin_key_that_expires_stays_an_admin_key(no_owner_key):
    admin = auth.create_key("laptop", ["admin"], allow_privileged=True, expires=time.time() + 600)
    with TestClient(create_app(None)) as c:
        assert _change(c, admin["key"], admin["id"], {"scopes": ["chat"]}).status_code == 409
        assert _change(c, admin["key"], admin["id"], {"expires": None}).status_code == 200


# ---- signing in ----

def test_the_owner_and_a_named_key_sign_in_to_the_page_before_and_after_a_change(home):
    from localm.plugins.gui.web import attach_gui, mint_launch_grant

    async def switch(name):
        pass
    app = create_app(None)
    attach_gui(app, self_url="http://127.0.0.1:9/v1", switch_model=switch, active_model=lambda: "")
    made = auth.create_key("phone", ["chat", "image"])

    def rights(*, key=None, link=False):
        with TestClient(app) as browser:
            if link:
                page = browser.get("/", params={"localm_token": mint_launch_grant(app)})
            else:
                assert browser.post("/api/session", json={"key": key}).status_code == 200
                page = browser.get("/")
            assert page.status_code == 200 and "<html" in page.text
            state = browser.get("/api/session").json()
            assert browser.get("/api/capabilities").status_code == 200
            return state["authed"] and state["scopes"]

    for named in (["chat", "image"], ["chat"], ["chat", "rag"]):
        auth.change_key(made["id"], scopes=named)
        assert rights(key=made["key"]) == named
        assert rights(key=OWNER_KEY) == rights(link=True) == ["admin"]


# ---- what runs under the key ----

def test_a_browser_of_a_former_admin_key_has_only_the_reach_of_the_key(client):
    from localm.inference.http_server import _principal_from_token
    made = auth.create_key("laptop", ["admin"], allow_privileged=True, rag_roots=["D:/shared"])
    assert client.post("/api/session", json={"key": made["key"]}).status_code == 200
    sid = next(v for k, v in client.cookies.items() if sessions.lookup(v))
    assert _principal_from_token(sid, "cookie")[2:] == ("host", [])
    auth.change_key(made["id"], scopes=["chat", "rag"])
    assert _principal_from_token(sid, "cookie")[2:] == ("none", ["D:/shared"])
    assert _principal_from_token(made["key"], "header")[2:] == ("none", ["D:/shared"])


class _Session:
    def __init__(self, sid, key_hash):
        self.id, self.key_hash, self.principal = sid, key_hash, key_hash
        self.key_cuts = auth.cuts_at_start(key_hash)
        self.closed = False

    def close(self):
        self.closed = True


class _Shell:
    active = True

    def __init__(self, job_id, key_hash):
        self.id, self.key_hash, self.key_cuts = job_id, key_hash, auth.cuts_at_start(key_hash)


@pytest.fixture
def running(home, monkeypatch):
    """What runs under a key: a job, a coder session, a coder background job, and a run of
    a scheduled job. ``start(name)`` starts the four, ``ended()`` checks the keys once and
    names what ended."""
    from localm.plugins.builtin.jobs import runner
    from localm.plugins.builtin.jobs.store import Job
    made = auth.create_key("phone", ["chat", "coder", "rag", "jobs"])
    owner = _hash(made)
    jobs = jobmanager.JobManager(store=jobmanager._ActivityStore(home / "activity"), reconcile=False)
    coder, shells, runs, all_jobs = SessionManager(), {}, {}, {}

    class _Registry:
        ids = staticmethod(lambda kind=None: list(shells))
        get = staticmethod(shells.get)
    monkeypatch.setattr(jobctl.bg, "get_registry", lambda: _Registry)
    monkeypatch.setattr(jobctl, "stop", lambda job: setattr(job, "active", False) or "killed")
    monkeypatch.setattr("localm.plugins.coder.leftovers.settle", lambda: None)
    monkeypatch.setattr(jobs, "_start_key_watch", lambda: None)
    monkeypatch.setattr(coder, "_start_key_watch", lambda: None)

    class Running:
        key = made

        @staticmethod
        def start(name):
            all_jobs[name] = jobs.start_fn("test", lambda job: job.cancel_event.wait(30), owner=owner)
            coder.create(_Session(name, owner))
            shells[name] = _Shell(name, owner)
            runs[name] = runner._LiveRun(Job(
                name=name, task_kind="rag", collection="kb", schedule_kind="interval", schedule=60, owner=owner))

        @staticmethod
        def ended():
            jobs._check_keys_of_jobs()
            coder.end_sessions_of_dead_keys()
            jobctl.KeyWatch().check()
            naps = iter([None])
            with monkeypatch.context() as m, pytest.raises(StopIteration):
                m.setattr(runner, "_LIVE_RUNS", dict(runs))
                m.setattr(runner, "time", SimpleNamespace(sleep=lambda s: next(naps)))
                runner._watch_live_run_keys()
            return {name: (all_jobs[name].cancel_requested, coder.get(name) is None,
                           not shells[name].active, runs[name].revoked is not None) for name in runs}
    yield Running
    coder.close_all()
    for job in all_jobs.values():
        job.cancel()


def test_what_was_started_before_a_right_was_taken_ends_and_what_starts_after_runs(running):
    running.start("before")
    auth.change_key(running.key["id"], scopes=["chat", "coder", "jobs", "rag", "image"], name="new name",
                    expires=time.time() + 900)
    auth.set_key_chat(running.key["id"], False)
    auth.change_key(running.key["id"], scopes=["coder", "jobs", "rag", "image", "chat"])
    auth.change_key(running.key["id"], scopes=["coder:full", "jobs", "rag"], allow_privileged=True)
    assert running.ended()["before"] == (True,) * 4, "image was taken away"
    running.start("after")
    assert running.ended()["after"] == (False,) * 4


def test_more_rights_a_new_name_or_the_chat_switch_end_nothing(running):
    running.start("it")
    auth.change_key(running.key["id"], scopes=["chat", "coder:full", "jobs", "rag", "image"],
                    allow_privileged=True, name="new name", expires=time.time() + 900)
    auth.change_key(running.key["id"], scopes=["coder:full", "jobs", "rag", "image"], allow_privileged=True)
    auth.set_key_chat(running.key["id"], True)
    assert running.ended()["it"] == (False,) * 4


def test_a_right_taken_and_given_back_between_two_looks_still_ends_what_ran(running):
    running.start("it")
    auth.change_key(running.key["id"], scopes=["chat"])
    auth.change_key(running.key["id"], scopes=["chat", "coder", "rag", "jobs"])
    assert running.ended()["it"] == (True,) * 4


def test_a_job_whose_request_was_admitted_before_the_change_ends(client):
    """The right is taken between the check of the request and the start of its job."""
    made = auth.create_key("phone", ["rag"])
    jobs = client.app.state.jobs
    started = {}

    @client.app.get("/v1/test-start", dependencies=[Depends(_require_auth)])
    def _start():
        auth.change_key(made["id"], scopes=[])
        started["job"] = jobs.start_fn("test", lambda job: job.cancel_event.wait(30), owner=_hash(made))
        return {}

    client.app.router.routes.insert(0, client.app.router.routes.pop())
    assert client.get("/v1/test-start", headers=_h(made["key"])).status_code == 200
    try:
        jobs._check_keys_of_jobs()
        assert started["job"].cancel_requested
    finally:
        started["job"].cancel()


@pytest.mark.parametrize("change, elsewhere, ends", [
    (dict(scopes=["chat"]), False, True), (dict(scopes=["chat"]), True, True),
    (dict(scopes=["rag"]), False, False), (dict(name="tablet"), False, False)])
def test_an_open_answer_ends_when_a_right_is_taken_away(client, monkeypatch, change, elsewhere, ends):
    """*elsewhere*: changed by another process, which this one only notices by looking."""
    if elsewhere:
        monkeypatch.setattr(auth, "_credentials_changed", lambda *a, **kw: None)
        monkeypatch.setattr("localm.inference.app_assembly.transport.CREDENTIAL_RECHECK_S", 0)
    made = auth.create_key("phone", ["chat", "rag"])
    closed = threading.Event()

    async def _answer():
        try:
            for i in range(12):
                yield f"data: {i}\n\n"
                if i == 2:
                    await asyncio.to_thread(auth.change_key, made["id"], **change)
        finally:
            closed.set()

    @client.app.get("/v1/test-answer", dependencies=[Depends(_require_auth)])
    async def _stream():
        return StreamingResponse(_answer(), media_type="text/event-stream")

    client.app.router.routes.insert(0, client.app.router.routes.pop())
    text = client.get("/v1/test-answer", headers=_h(made["key"])).text
    assert "data: 2" in text and closed.wait(5)
    assert ("data: 11" not in text) is ends


def test_a_scheduled_shell_job_needs_the_right_at_each_run(home):
    from localm.plugins.builtin.jobs import runner
    from localm.plugins.builtin.jobs.store import Job
    made = auth.create_key("laptop", ["coder:full", "jobs"], allow_privileged=True)
    job = Job(name="j", task_kind="coder", prompt="p", schedule_kind="interval", schedule=60,
              owner=_hash(made), allow_shell=True, cwd=str(home))
    assert runner._shell_still_authorized(job)
    auth.change_key(made["id"], scopes=["coder", "jobs"])
    assert runner._creator_refusal(job) is None and not runner._shell_still_authorized(job)
    auth.change_key(made["id"], scopes=["coder:full"], allow_privileged=True)
    assert runner._shell_still_authorized(job) and "'jobs'" in runner._creator_refusal(job)


# ---- the terminal ----

class TestTerminal:
    @pytest.fixture
    def run(self, home, cli_runner):
        def _run(*args, **kw):
            r = cli_runner.invoke(main, ["key", "change", *args], **kw)
            return r.exit_code, " ".join(r.output.split())
        return _run

    def test_name_rights_and_expiry(self, run):
        made = auth.create_key("phone", ["image"])
        code, out = run(made["id"], "--name", "tablet", "-s", "chat", "-s", "rag", "--expires-in", "600")
        assert code == 0 and "tablet: chat, rag; expires 2" in out
        assert _stored(made["id"])["scopes"] == ["chat", "rag"]
        code, out = run(made["id"], "--never-expires")
        assert code == 0 and "expires never" in out and _stored(made["id"])["expires"] is None

    def test_refusals(self, run):
        made = auth.create_key("phone", ["image"])
        before = _stored(made["id"])
        assert run(made["id"])[0] == 2
        assert run(made["id"], "--never-expires", "--expires-in", "5")[0] == 2
        assert run("nosuch", "--name", "x")[0] == 1
        assert run(made["id"], "-s", "imge")[0] == 1
        code, out = run(made["id"], "-s", "admin")
        assert code == 1 and "--allow-privileged" in out
        assert _stored(made["id"]) == before
        assert run(made["id"], "-s", "admin", "--allow-privileged")[0] == 0

    def test_the_last_admin_key_asks(self, no_owner_key, run):
        made = auth.create_key("laptop", ["admin"], allow_privileged=True)
        assert "Cancelled" in run(made["id"], "-s", "chat", input="n\n")[1]
        assert _stored(made["id"])["scopes"] == ["admin"]
        assert run(made["id"], "-s", "chat", input="y\n")[0] == 0
        assert _stored(made["id"])["scopes"] == ["chat"]


def test_a_coder_session_opened_while_the_right_is_taken_is_refused(tmp_path, monkeypatch, close_coder_sessions):
    from localm.plugins.builtin.coder import plug
    from tests.test_coder_safe_share import _coder_app
    app = _coder_app(tmp_path, monkeypatch, api_key=OWNER_KEY)
    made = auth.create_key("laptop", ["coder:full"], allow_privileged=True)
    real, taken = plug.CoderSession, []

    def built(*args, **kw):
        if taken:
            auth.change_key(made["id"], scopes=["coder"])
        return real(*args, **kw)

    monkeypatch.setattr(plug, "CoderSession", built)
    with TestClient(app) as c:
        ask = dict(headers=_h(made["key"]), json={"cwd": str(tmp_path)})
        first = c.post("/api/coder/sessions", **ask)
        assert first.status_code == 200, first.text
        app.state.coder_sessions.remove(first.json()["id"])
        taken.append(True)
        assert c.post("/api/coder/sessions", **ask).status_code == 401
        assert app.state.coder_sessions.snapshot() == []
