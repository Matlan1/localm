# SPDX-License-Identifier: AGPL-3.0-or-later
"""GET /api/jobs/{id}/events numbers every non-frame event (``seq``) and resumes
after a given number (``?after=``), so a reader that reconnects after the job's
kept history overflowed gets exactly the events it has not seen, and a jump in
``seq`` shows the ones that were not kept."""

from __future__ import annotations

import asyncio
import json
import uuid
from pathlib import Path

import httpx
import pytest
from fastapi import FastAPI

import localm.jobmanager as jm
from localm.jobmanager import Job
from localm.plugins.gui.web import attach_gui

HISTORY = 50


@pytest.fixture
def app(tmp_path, monkeypatch):
    home = tmp_path / ".localm"
    monkeypatch.setenv("LOCALM_HOME", str(home))
    monkeypatch.delenv("LOCALM_API_KEY", raising=False)
    monkeypatch.setattr(Path, "home", staticmethod(lambda: tmp_path))
    import localm.config as _cfg
    monkeypatch.setattr(_cfg, "HOME_DIR", home)
    monkeypatch.setattr(_cfg, "MODELS_DIR", home / "models")
    monkeypatch.setattr(_cfg, "CONFIG_FILE", home / "config.json")
    monkeypatch.setattr(_cfg, "REGISTRY_FILE", home / "registry.json")
    monkeypatch.setattr(jm, "_HISTORY_MAX", HISTORY)
    from localm.plugins.engine import attach_engine
    a = FastAPI()
    attach_engine(a)
    attach_gui(a, self_url="http://127.0.0.1:9/v1",
               switch_model=lambda n: None, active_model=lambda: "model-a")
    return a


def _job(app) -> Job:
    job = Job(id=uuid.uuid4().hex[:12], kind="test", argv=[])
    app.state.jobs._jobs[job.id] = job
    return job


def _push_lines(job: Job, first: int, last: int) -> None:
    for i in range(first, last + 1):
        job.push({"type": "line", "text": f"line {i}"})


async def _read(app, job_id, query=""):
    events = []
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        async with client.stream("GET", f"/api/jobs/{job_id}/events{query}") as r:
            assert r.status_code == 200
            async for line in r.aiter_lines():
                if not line.startswith("data: "):
                    continue
                events.append(json.loads(line[len("data: "):]))
                if events[-1].get("type") == "end":
                    break
    return events


@pytest.mark.anyio
async def test_a_resume_past_the_history_bound_gets_exactly_the_unseen_events(app):
    job = _job(app)
    _push_lines(job, 1, 120)            # the reader saw all of these, then dropped
    _push_lines(job, 121, 140)          # pushed while it was away
    job.push({"type": "end", "status": "done"})
    assert len(job._history) == HISTORY

    events = await asyncio.wait_for(_read(app, job.id, "?after=120"), timeout=10)

    assert [e["seq"] for e in events] == list(range(121, 142))
    assert [e["text"] for e in events if e["type"] == "line"] == [
        f"line {i}" for i in range(121, 141)]
    assert events[-1]["type"] == "end"


@pytest.mark.anyio
async def test_events_no_longer_kept_show_as_a_jump_in_seq(app):
    job = _job(app)
    _push_lines(job, 1, 100)
    job.push({"type": "end", "status": "done"})

    events = await asyncio.wait_for(_read(app, job.id, "?after=10"), timeout=10)

    assert events[0]["seq"] == 101 - HISTORY + 1
    assert events[0]["text"] == f"line {101 - HISTORY + 1}"
    assert [e["seq"] for e in events] == list(range(101 - HISTORY + 1, 102))


@pytest.mark.anyio
async def test_an_after_above_the_last_number_replays_the_whole_history(app):
    job = _job(app)
    job.push({"type": "line", "text": "Recovered after a server restart."})
    job.push({"type": "end", "status": "interrupted"})

    events = await asyncio.wait_for(_read(app, job.id, "?after=5000"), timeout=10)

    assert [(e["seq"], e["type"]) for e in events] == [(1, "line"), (2, "end")]


@pytest.mark.anyio
async def test_a_rebuilt_job_replays_its_whole_history_whatever_after_says(app):
    job = _job(app)
    job.renumbered = True
    job.push({"type": "line", "text": "Recovered after a server restart."})
    job.push({"type": "end", "status": "interrupted"})

    events = await asyncio.wait_for(_read(app, job.id, "?after=2"), timeout=10)

    assert [(e["seq"], e["type"]) for e in events] == [(1, "line"), (2, "end")]


def test_a_frame_carries_no_seq_and_does_not_take_a_number():
    job = Job(id="j", kind="test", argv=[])
    job.push({"type": "line", "text": "a"})
    job.push({"type": jm.FRAME_EVENT, "mime": "image/png", "data": "AA=="})
    job.push({"type": "line", "text": "b"})

    async def preload():
        q = job.subscribe_numbered()
        return [q.get_nowait() for _ in range(q.qsize())]

    items = asyncio.run(preload())
    assert [(seq, e["type"], e.get("text")) for seq, e in items] == [
        (1, "line", "a"), (2, "line", "b"), (None, jm.FRAME_EVENT, None)]


def test_a_negative_after_is_refused(app):
    from fastapi.testclient import TestClient
    job = _job(app)
    with TestClient(app) as client:
        r = client.get(f"/api/jobs/{job.id}/events?after=-1")
    assert r.status_code == 422


@pytest.mark.anyio
async def test_a_live_subscriber_gets_numbered_events_in_push_order(app):
    job = _job(app)
    _push_lines(job, 1, 3)
    loop_events = []

    async def reader():
        loop_events.extend(await _read(app, job.id, "?after=3"))

    task = asyncio.create_task(reader())
    deadline = asyncio.get_event_loop().time() + 5
    while job.subscriber_count < 1:
        assert asyncio.get_event_loop().time() < deadline
        await asyncio.sleep(0.01)
    _push_lines(job, 4, 6)
    job.push({"type": "end", "status": "done"})
    await asyncio.wait_for(task, timeout=10)

    assert [e["seq"] for e in loop_events] == [4, 5, 6, 7]
    assert [e.get("text") for e in loop_events[:3]] == ["line 4", "line 5", "line 6"]


def test_push_hands_each_event_to_subscribers_while_holding_the_lock():
    job = Job(id="j", kind="test", argv=[])
    held = []

    class Loop:
        def call_soon_threadsafe(self, fn, q, item):
            held.append((job._sub_lock.locked(), item))

    job._subscribers.append((object(), Loop(), True))
    job.push({"type": "line", "text": "a"})
    job.push({"type": "line", "text": "b"})
    assert held == [(True, (1, {"type": "line", "text": "a"})),
                    (True, (2, {"type": "line", "text": "b"}))]


@pytest.mark.parametrize("numbered", [True, False])
def test_a_full_history_and_a_frame_fit_a_new_subscriber(monkeypatch, numbered):
    monkeypatch.setattr(jm, "_HISTORY_MAX", 5)
    job = Job(id="j", kind="test", argv=[])
    for i in range(8):
        job.push({"type": "line", "text": f"line {i}"})
    job.push({"type": jm.FRAME_EVENT, "mime": "image/png", "data": "AA=="})
    assert len(job._history) == 5

    async def preload():
        q = job.subscribe_numbered() if numbered else job.subscribe()
        return q.qsize()

    assert asyncio.run(preload()) == 6
    assert job.subscriber_count == 1
