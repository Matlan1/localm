# SPDX-License-Identifier: AGPL-3.0-or-later
"""The routes behind the card of a scheduled job the coder set up: who may use them,
what they answer, and that a job which is only in memory keeps its session open."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from localm.plugins.builtin.jobs.store import Job, JobStore
from localm.plugins.coder.schedules import Schedules
from localm.plugins.coder.sessions import CoderSession, SessionManager
from localm.plugins.coder.parser import ToolCall
from tests.plugins.coder.test_data_guard import _StubBackend
from tests.test_coder_jobs_routes import OWNER, _key, app  # noqa: F401

pytestmark = pytest.mark.usefixtures("close_coder_sessions")


@pytest.fixture(autouse=True)
def jobs_plugin(monkeypatch):
    state = {"on": True}
    monkeypatch.setattr("localm.plugins.lookup.is_available", lambda name: state["on"])
    return state


def _session(app, tmp_path, mode="log", principal=None):  # noqa: F811
    """A live page session that has set up one job, with the job's card URL."""
    if getattr(app.state, "coder_sessions", None) is None:
        app.state.coder_sessions = SessionManager()
    session = CoderSession(tmp_path, _StubBackend(), mode=mode, auto_verify=False, auto_approve=True,
                           schedules=Schedules(owner=principal))
    session.principal = principal
    app.state.coder_sessions.create(session)
    wish = {"name": "Tests", "task": "Run <b>them</b>", "when": "every day at 09:00",
            "programs": False}
    result = session.agent._execute_tool(
        ToolCall(name="schedule_job", args=wish, raw="", start=0, end=0), interactive=False)
    assert result.ok, result.output
    (event,) = [e for e in session.history if e["type"] == "coder_schedule"]
    assert event["name"] == "Tests"
    return session, f"/api/coder/sessions/{session.id}/schedules/{event['job_id']}"


@pytest.mark.parametrize("mode, stored", [("log", True), ("privacy", False)])
def test_the_card_reads_turns_and_removes_the_job(app, tmp_path, mode, stored):  # noqa: F811
    with TestClient(app) as client:
        session, url = _session(app, tmp_path, mode)
        assert session.holds_job_card() is not stored
        card = client.get(url, headers=OWNER).json()
        assert (card["name"], card["task"], card["stored"], card["on"]) == (
            "Tests", "Run <b>them</b>", stored, False)
        assert card["when"] == {"kind": "daily", "time": "09:00"} and card["programs"] is False
        on = [client.post(url, headers=OWNER, json={"on": True}) for _ in range(2)]
        assert [r.json()["on"] for r in on] == [True, True] and on[1].json()["next_run"]
        assert not session.holds_job_card() and len(JobStore().list()) == 1
        assert client.post(url, headers=OWNER, json={"on": False}).json()["on"] is False
        JobStore().update(card["id"], name="Changed on the Jobs page")
        assert client.get(url, headers=OWNER).json()["name"] == "Changed on the Jobs page"
        assert client.delete(url, headers=OWNER).json() == {"gone": True}
        for r in (client.get(url, headers=OWNER), client.post(url, headers=OWNER, json={"on": True}),
                  client.delete(url, headers=OWNER)):
            assert (r.status_code, r.json()) == (200, {"gone": True})
        assert JobStore().list() == []


def test_only_who_may_run_programs_lets_the_job_run_them(app, tmp_path):  # noqa: F811
    from localm.auth import _hash_key
    limited, full = _key(["coder", "jobs"]), _key(["coder:full", "jobs"], privileged=True)
    with TestClient(app) as client:
        for number, (key, status, programs) in enumerate([(limited, 403, False), (full, 200, True), (OWNER, 200, True)]):
            (tmp_path / str(number)).mkdir()
            owner = None if key is OWNER else _hash_key(key["Authorization"].split()[1])
            _s, url = _session(app, tmp_path / str(number), principal=owner)
            r = client.post(f"{url}/programs", headers=key)
            card = client.get(url, headers=key).json()
            assert (r.status_code, card["programs"], card["on"]) == (status, programs, False)


def test_a_job_only_in_memory_ends_with_its_session(app, tmp_path):  # noqa: F811
    with TestClient(app):
        session, _url = _session(app, tmp_path, "privacy")
        manager = app.state.coder_sessions
        assert manager.reap_idle(max_idle_s=-1) == []
        manager.remove(session.id)
        assert not session.schedules.unsaved() and JobStore().list() == []


def test_who_may_use_the_card(app, tmp_path, jobs_plugin):  # noqa: F811
    from localm.auth import _hash_key
    full = _key(["coder:full", "jobs"], privileged=True)
    no_jobs = _key(["coder:full"], privileged=True)
    mine = _hash_key(full["Authorization"].split()[1])
    with TestClient(app) as client:
        _s, url = _session(app, tmp_path, principal=mine)
        (tmp_path / "other").mkdir()
        other = _session(app, tmp_path / "other", principal=_hash_key(no_jobs["Authorization"].split()[1]))[1]
        assert client.get(url, headers=full).status_code == 200
        assert client.get(url, headers=no_jobs).status_code == 404, "another key's session"
        assert client.get(url).status_code == 401
        assert client.post(other, headers=no_jobs, json={"on": True}).status_code == 403
        assert client.post(url, headers=full, json={}).status_code == 422
        jobs_plugin["on"] = False
        r = client.get(url, headers=full)
        assert r.status_code == 409 and "switched off" in r.json()["detail"]


def test_a_job_that_cannot_be_saved_is_told(app, tmp_path, monkeypatch):  # noqa: F811
    with TestClient(app) as client:
        session, url = _session(app, tmp_path, "privacy")

        def full(*_a, **_kw):
            raise OSError("disk full")
        monkeypatch.setattr(JobStore, "_write_all", full)
        r = client.post(url, headers=OWNER, json={"on": True})
        assert (r.status_code, r.json()["detail"]) == (500, "disk full")
        assert session.holds_job_card() and not client.get(url, headers=OWNER).json()["on"]


@pytest.mark.parametrize("scopes, body, offered", [
    (None, {}, True), (["admin"], {}, True), (["coder:full", "jobs"], {}, True),
    (["coder:full"], {}, False), (["coder", "jobs"], {}, False),
    (None, {"dry_run": True}, False), (None, {"patch_mode": True}, False),
])
def test_which_page_session_gets_the_tool(app, tmp_path, scopes, body, offered):  # noqa: F811
    from localm.auth import _hash_key
    headers = OWNER if scopes is None else _key(scopes, privileged=True)
    with TestClient(app) as client:
        r = client.post("/api/coder/sessions", headers=headers, json={"cwd": str(tmp_path), **body})
        assert r.status_code == 200, r.text
        session = app.state.coder_sessions.get(r.json()["id"])
        assert ("schedule_job" not in session.agent.disabled_tools) is offered
        if offered:
            key = None if scopes is None else _hash_key(headers["Authorization"].split()[1])
            assert session.agent.schedules.owner == key
        client.delete(f"/api/coder/sessions/{session.id}", headers=headers)


CHOICES = "/api/coder/schedule-choices"


def test_the_owner_gives_changes_and_drops_a_folders_answer(app, tmp_path):  # noqa: F811
    from localm.plugins.coder.schedule_choices import answers_file
    folder = tmp_path / "shop"
    folder.mkdir()
    with TestClient(app) as client:
        def put(**body):
            return client.put(CHOICES, headers=OWNER, json=body)
        assert client.get(CHOICES, headers=OWNER).json() == {
            "general": "ask", "folders": [], "on": 0, "jobs": True}
        for choice in ("start", "risky"):
            assert put(folder=str(folder), choice=choice).json()["folders"] == [
                {"folder": str(folder.resolve()), "choice": choice, "state": "ok"}]
        read = client.get(CHOICES, headers=OWNER, params={"folder": str(folder)}).json()
        assert read["answer"] == {"choice": "risky", "of": "folder", "chosen": True}
        assert read["without"] == {"choice": "ask", "of": "all", "chosen": False}
        assert client.get(CHOICES, headers=OWNER, params={"folder": "//server/share"}).status_code == 400
        assert put(folder=str(folder), choice="always").status_code == 400
        assert put(folder=str(tmp_path / "none"), choice="start").status_code == 400
        assert put(folder="//server/share", choice="start").status_code == 400
        file = answers_file()
        good = file.read_text(encoding="utf-8")
        file.write_text("{", encoding="utf-8")
        assert client.get(CHOICES, headers=OWNER).json()["folders"] is None
        assert client.post(CHOICES + "/discard", headers=OWNER).json()["folders"] == []
        file.write_text(good, encoding="utf-8")
        assert len(client.post(CHOICES + "/discard", headers=OWNER).json()["folders"]) == 1, "readable answers stay"
        folder.rmdir()
        assert [f["state"] for f in client.get(CHOICES, headers=OWNER).json()["folders"]] == ["missing"]
        assert put(folder=str(folder)).json()["folders"] == []


def test_the_coders_jobs_are_turned_off_and_nobody_elses(app, jobs_plugin):  # noqa: F811
    store = JobStore()

    def job(name, **kwargs):
        return store.add(Job(name=name, prompt=name, schedule_kind="cron", schedule="0 9 * * *", **kwargs))
    for name in ("one", "two"):
        job(name, by_coder=True)
    job("the person's own")
    job("of a key", by_coder=True, owner="hash")
    with TestClient(app) as client:
        assert client.get(CHOICES, headers=OWNER).json()["on"] == 2
        assert client.post(CHOICES + "/turn-off", headers=OWNER).json()["on"] == 0
        assert {j.name for j in store.list() if j.enabled} == {"the person's own", "of a key"}
        jobs_plugin["on"] = False
        assert client.get(CHOICES, headers=OWNER).json()["on"] == 0


def test_the_answers_are_the_owners(app, tmp_path):  # noqa: F811
    from localm.plugins.coder.schedule_choices import folders
    key = _key(["coder:full", "jobs"], privileged=True)
    with TestClient(app) as client:
        for headers, status in ((key, 403), ({}, 401)):
            assert client.get(CHOICES, headers=headers).status_code == status
            assert client.put(CHOICES, headers=headers, json={
                "folder": str(tmp_path), "choice": "start"}).status_code == status
            for act in ("/turn-off", "/discard"):
                assert client.post(CHOICES + act, headers=headers).status_code == status
    assert folders() == []
