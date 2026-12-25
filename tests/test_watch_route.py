# SPDX-License-Identifier: AGPL-3.0-or-later
"""GET /api/watch: several event streams on one connection, each with the rights
the caller has when asking for it alone."""

from __future__ import annotations

import asyncio
import json
import threading
import time

import httpx
import pytest
from fastapi.testclient import TestClient

from localm import scopes as S
from tests.test_coder_session_controls import _owner, _scoped, _start
from tests.test_live_route import (  # noqa: F401 - fixtures
    _hdr, _own_server_registry, app, gpu, server)


def _parts(text):
    """What a reply says per source: ``{number: [event, ...]}``."""
    out: dict[int, list] = {}
    for frame in text.split("\n\n"):
        if frame.startswith("event: "):
            head, data = frame.split("\n", 1)
            out.setdefault(int(head[7:]), []).append(json.loads(data.removeprefix("data: ")))
    return out


def _ask(client, headers, *sources):
    r = client.get("/api/watch", params=[("s", s) for s in sources] + [("hold", "0")], headers=headers)
    assert r.status_code == 200, r.text
    return _parts(r.text)


@pytest.mark.usefixtures("close_coder_sessions")
def test_each_source_has_the_rights_of_its_own_route(tmp_path, monkeypatch):
    from localm import auth
    coder, proj, owner = _owner(tmp_path, monkeypatch)
    plain = _hdr(auth.create_key("no coder", [S.MCP])["key"])
    with TestClient(coder) as client:
        shared = _scoped(coder)
        sid = _start(client, owner, proj)
        coder.state.coder_sessions.get(sid)._push({"type": "info", "text": "for the owner"})
        for who, status in ((owner, 200), (shared, 404), (plain, 403)):
            alone = client.get(f"/api/coder/sessions/{sid}/files", headers=who).status_code
            told = _ask(client, who, "live", f"coder:{sid}:0")
            texts = [e.get("text") for e in told[1]]
            assert told[0][0] == {"type": "started"}
            if status == 200:
                assert told[1][0] == {"type": "started"} and "for the owner" in texts
            else:
                assert alone == status
                assert told[1] == [{"type": "ended", "status": status}]
        assert client.get("/api/watch", params={"s": "live"}, headers=_hdr("wrong")).status_code == 401


@pytest.mark.usefixtures("close_coder_sessions")
def test_a_source_carries_on_after_its_number(tmp_path, monkeypatch):
    coder, proj, owner = _owner(tmp_path, monkeypatch)
    with TestClient(coder) as client:
        one, two = (_start(client, owner, proj, mode="privacy") for _ in range(2))
        first = coder.state.coder_sessions.get(one)
        for word in "abc":
            first._push({"type": "token", "text": word})
        told = _ask(client, owner, f"coder:{one}:{first._number - 1}", f"coder:{two}:replay")
        assert [(e["text"], e["seq"]) for e in told[0][1:]] == [("c", first._number)]
        assert told[1][-1]["type"] == "replay_done"


@pytest.mark.parametrize("source", [
    "coder:../../v1/config:0", "coder:a?b:0", "job:a:replay", "coder:a", "live:0", "", "coder:a:-1", "file:a:0"])
def test_an_unknown_source_is_refused(app, source):  # noqa: F811
    with TestClient(app) as client:
        r = client.get("/api/watch", params=[("s", "live"), ("s", source), ("hold", "0")])
        assert r.status_code == 400, r.text


def test_the_number_of_sources_is_bounded(app):  # noqa: F811
    with TestClient(app) as client:
        ask = {"s": ["live"] * 257, "hold": "0"}
        assert client.get("/api/watch", params=ask).status_code == 422


class _Reader(threading.Thread):
    def __init__(self, url, sources, headers=None):
        super().__init__(daemon=True)
        self.args = {"params": [("s", s) for s in sources], "headers": headers or {}}
        self.url, self.text, self.leave = url, "", threading.Event()
        self.start()

    def run(self):
        with httpx.Client(timeout=10) as c, c.stream("GET", self.url + "/api/watch", **self.args) as r:
            for piece in r.iter_text():
                self.text += piece
                if self.leave.is_set():
                    return

    def until(self, cond, seconds=8.0):
        end = time.monotonic() + seconds
        while time.monotonic() < end and not cond():
            time.sleep(0.02)
        return cond()


def test_a_held_connection_brings_news_and_ends_its_sources_when_it_closes(app, server):  # noqa: F811
    end = threading.Event()
    job = app.state.jobs.start_fn("test", lambda j: end.wait(30))
    try:
        reader = _Reader(server.url, ["live", f"job:{job.id}:0"])
        assert reader.until(lambda: job.subscriber_count == 1 and '"activity"' in reader.text)
        job.push({"type": "line", "text": "one step"})
        assert reader.until(lambda: "one step" in reader.text and ": keepalive" in reader.text)
        assert "one step" in [e.get("text") for e in _parts(reader.text)[1]]
        reader.leave.set()
        reader.join(10)
        assert reader.until(lambda: app.state.live_feed.subscriber_count == job.subscriber_count == 0)
    finally:
        end.set()


def test_a_revoked_key_ends_the_connection(app, server, monkeypatch):  # noqa: F811
    from localm import auth
    from localm.plugins.gui.routes import live
    monkeypatch.setattr(live, "AUTH_RECHECK_S", 0.2)
    auth.create_key("stays", [S.MCP])
    made = auth.create_key("goes", [S.MCP])
    reader = _Reader(server.url, ["live"], _hdr(made["key"]))
    assert reader.until(lambda: "started" in reader.text)
    assert auth.revoke_key(made["id"]) is True
    assert reader.until(lambda: not reader.is_alive())
    assert _parts(reader.text)[0][-1] == {"type": "ended", "status": 200}


@pytest.mark.usefixtures("close_coder_sessions")
def test_a_look_ends_though_news_keeps_coming_and_brings_a_long_history_whole(tmp_path, monkeypatch):
    coder, proj, owner = _owner(tmp_path, monkeypatch)
    stop = threading.Event()
    with TestClient(coder) as client:
        sid = _start(client, owner, proj, mode="privacy")
        session = coder.state.coder_sessions.get(sid)
        for i in range(3000):
            session._push({"type": "info", "text": f"line {i}"})

        def talk():
            until = time.monotonic() + 12
            while not stop.wait(0.02) and time.monotonic() < until:
                session._push({"type": "token", "text": "more "})

        talker = threading.Thread(target=talk, daemon=True)
        talker.start()
        try:
            begun = time.monotonic()
            told = _ask(client, owner, f"coder:{sid}:replay", "live")
            assert time.monotonic() - begun < 9, "the look did not end"
        finally:
            stop.set()
            talker.join()
        lines = [e["text"] for e in told[0] if e.get("text", "").startswith("line ")]
        assert lines == [f"line {i}" for i in range(3000)]
        assert "replay_done" in [e["type"] for e in told[0]]


@pytest.mark.usefixtures("close_coder_sessions")
def test_a_look_brings_a_history_whole_that_comes_slowly(tmp_path, monkeypatch):
    from localm.plugins.gui.routes import watch
    real = watch._follow

    async def slow(request, number, path, query, out, gone, owing):
        class Out:
            async def put(self, frame):
                await asyncio.sleep(watch.QUIET_S * 2)
                await out.put(frame)

        await real(request, number, path, query, Out(), gone, owing)

    monkeypatch.setattr(watch, "_follow", slow)
    coder, proj, owner = _owner(tmp_path, monkeypatch)
    with TestClient(coder) as client:
        sid = _start(client, owner, proj, mode="privacy")
        for i in range(3):
            coder.state.coder_sessions.get(sid)._push({"type": "info", "text": f"line {i}"})
        told = _ask(client, owner, f"coder:{sid}:replay")[0]
    assert [e["text"] for e in told if e.get("text", "").startswith("line ")] == ["line 0", "line 1", "line 2"]
    assert "replay_done" in [e["type"] for e in told]


def test_a_look_waits_for_a_source_that_answers_late(app, monkeypatch):  # noqa: F811
    from localm.plugins.gui.routes import watch
    real = watch._follow

    async def late(request, number, *rest):
        if number == 1:
            await asyncio.sleep(0.5)
        await real(request, number, *rest)

    monkeypatch.setattr(watch, "_follow", late)
    with TestClient(app) as client:
        assert _ask(client, {}, "live", "live")[1][0] == {"type": "started"}


def test_every_event_stream_is_followed_or_waits_for_a_place():
    """A GET route of the page's server that answers with an event stream is a source of
    /api/watch or a request that lasts, in app/watch.js."""
    import re
    from pathlib import Path

    import localm
    root = Path(localm.__file__).parent
    page = (root / "plugins/gui/static/app/watch.js").read_text(encoding="utf-8")
    streams = set()
    for path in [*(root / "plugins/gui").rglob("*.py"), *(root / "plugins/builtin").rglob("*.py"),
                 root / "plugins/deps_routes.py"]:
        for block in re.split(r"\n(?=\s*@\w+\.(?:get|post|put|delete)\()", path.read_text(encoding="utf-8")):
            route = re.match(r"\s*@\w+\.get\(\s*\"([^\"]+)\"", block)
            if route and "StreamingResponse(" in block and "text/event-stream" in block:
                streams.add(re.sub(r"\{\w+\}", "ID", route[1]))
    known = {"/api/live", "/api/coder/sessions/ID/events", "/api/jobs/ID/events",
             "/api/models/packages/install/events", "/api/plugins/ID/install-deps/events",
             "/api/watch", "/api/coder/jobs/lease"}   # the last is for programs, no page opens it
    assert streams <= known, streams - known
    for part in ("live$", "coder\\/sessions", "jobs\\/", "models\\/packages\\/install", "install-deps"):
        assert part in page, part
