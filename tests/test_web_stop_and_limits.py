# SPDX-License-Identifier: AGPL-3.0-or-later
"""Stop for web requests (``netpolicy.RequestCancelled``) and the limits of a
job's lookups. Requests go to servers on 127.0.0.1; no outside host is used."""

from __future__ import annotations

import socket
import threading
import time

import pytest
import requests

from localm import netpolicy
from localm.inference.backends.base import ContextCapacityExceededError
from localm.plugins.builtin.jobs import webtool
from localm.web_retrieval import batch, providers, retrieve
from localm.web_retrieval.contracts import (
    CHUNK_PAGE,
    SEARCH_OK,
    EvidenceBundle,
    EvidenceChunk,
    SearchResult,
    Source,
)
from tests._web_retrieval_fixtures import set_config


class _Server:
    """A TCP server on 127.0.0.1. Modes: ``trickle`` sends a header and then a
    small body piece every 0.1 s until the client goes, ``silent`` sends
    nothing, ``redirect`` sends every request on to ``/next``. ``requests``
    lists the request lines, ``closed`` is set once a client closed."""

    def __init__(self, mode: str):
        self.mode = mode
        self.requests: list[str] = []
        self.closed = threading.Event()
        self._sock = socket.socket()
        self._sock.bind(("127.0.0.1", 0))
        self._sock.listen(16)
        self.url = f"http://127.0.0.1:{self._sock.getsockname()[1]}"
        threading.Thread(target=self._accept, daemon=True).start()

    def _accept(self):
        while True:
            try:
                conn, _ = self._sock.accept()
            except OSError:
                return
            threading.Thread(target=self._serve, args=(conn,), daemon=True).start()

    def _serve(self, conn):
        try:
            data = conn.recv(4096)
            self.requests.append(data.split(b"\r\n", 1)[0].decode())
            if self.mode == "redirect":
                time.sleep(0.3)
                conn.sendall(b"HTTP/1.1 302 Found\r\nLocation: /next\r\n"
                             b"Content-Length: 0\r\nConnection: close\r\n\r\n")
                return
            if self.mode == "trickle":
                conn.sendall(b"HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\n"
                             b"Content-Length: 100000\r\n\r\n")
                for _ in range(200):
                    conn.sendall(b"x" * 10)
                    time.sleep(0.1)
                return
            while conn.recv(4096):
                pass
            self.closed.set()
        except OSError:
            self.closed.set()

    def stop(self):
        self._sock.close()


@pytest.fixture
def local(monkeypatch):
    """Allow requests to 127.0.0.1 and hand out servers."""
    set_config(monkeypatch, lambda: {"net_mode": "allow", "net_allow_private": True})
    monkeypatch.delenv("LOCALM_NET_MODE", raising=False)
    made = []

    def make(mode: str) -> _Server:
        made.append(_Server(mode))
        return made[-1]

    yield make
    for server in made:
        server.stop()


def _cancel_after(seconds: float) -> threading.Event:
    event = threading.Event()
    threading.Timer(seconds, event.set).start()
    return event


def _raises_cancelled(fn, within: float) -> None:
    started = time.monotonic()
    with pytest.raises(netpolicy.RequestCancelled):
        fn()
    assert time.monotonic() - started < within


# --------------------------------------------------------------------------- #
#  The network layer                                                           #
# --------------------------------------------------------------------------- #

class TestRequests:
    def test_nothing_is_sent_once_cancelled(self, local):
        server = local("silent")
        with pytest.raises(netpolicy.RequestCancelled):
            netpolicy.fetch_text(server.url + "/", cancelled=lambda: True)
        with pytest.raises(netpolicy.RequestCancelled):
            netpolicy.pinned_request("GET", server.url + "/", max_bytes=10,
                                     cancelled=lambda: True)
        time.sleep(0.2)
        assert server.requests == []

    def test_a_body_still_arriving_is_dropped_and_the_connection_closed(self, local):
        server = local("trickle")
        stop = _cancel_after(0.5)
        _raises_cancelled(
            lambda: netpolicy.fetch_text(server.url + "/", cancelled=stop.is_set), 2.0)
        assert server.closed.wait(2)

    def test_the_search_request_path_drops_a_body_too(self, local):
        server = local("trickle")
        stop = _cancel_after(0.5)
        _raises_cancelled(
            lambda: netpolicy.pinned_request(
                "GET", server.url + "/", max_bytes=1_000_000, timeout=10,
                cancelled=stop.is_set), 2.0)
        assert server.closed.wait(2)

    def test_a_redirect_is_not_followed_once_cancelled(self, local):
        server = local("redirect")
        stop = _cancel_after(0.1)
        with pytest.raises(netpolicy.RequestCancelled):
            netpolicy.fetch_text(server.url + "/", cancelled=stop.is_set)
        time.sleep(0.2)
        assert server.requests == ["GET / HTTP/1.1"]

    def test_a_silent_server_is_bounded_by_the_request_time_limit(self, local):
        server = local("silent")
        stop = _cancel_after(0.2)
        started = time.monotonic()
        with pytest.raises((requests.exceptions.RequestException,
                            netpolicy.RequestCancelled)):
            netpolicy.fetch_text(server.url + "/", timeout=1, cancelled=stop.is_set)
        assert time.monotonic() - started < 4
        assert server.requests == ["GET / HTTP/1.1"]


# --------------------------------------------------------------------------- #
#  Search, retrieval and the batch                                             #
# --------------------------------------------------------------------------- #

class _Route:
    label = "Stub"
    endpoint = "https://stub.example/"

    def __init__(self, error=None, on_call=None):
        self.calls = 0
        self.error = error
        self.on_call = on_call

    def search(self, query, max_results, finish_by=None, cancelled=None):
        self.calls += 1
        if self.on_call:
            self.on_call()
        if self.error:
            raise self.error
        return []


class TestSearch:
    def test_no_further_service_is_asked(self):
        stop = threading.Event()
        first = _Route(error=RuntimeError("down"), on_call=stop.set)
        second = _Route()
        with pytest.raises(netpolicy.RequestCancelled):
            providers.DefaultSearchProvider([first, second]).search(
                "q", 5, cancelled=stop.is_set)
        assert (first.calls, second.calls) == (1, 0)

    def test_the_bot_check_wait_ends(self, monkeypatch):
        route = _Route(error=providers.BotCheckError("bot check"))
        monkeypatch.setattr(providers, "_BOT_CHECK_WAIT", 20.0)
        monkeypatch.setattr(providers, "_SEARCH_BUDGET", 60.0)
        stop = _cancel_after(0.4)
        _raises_cancelled(lambda: providers.DefaultSearchProvider([route]).search(
            "q", 5, cancelled=stop.is_set), 2.0)
        assert route.calls == 1

    def test_no_retry_after_a_backoff_was_cancelled(self, monkeypatch):
        monkeypatch.setattr(providers, "_RETRY_BACKOFF", (20.0, 20.0))
        monkeypatch.setattr(providers, "is_transient", lambda exc: True)
        sent = []

        def send():
            sent.append(1)
            raise RuntimeError("reset")

        stop = _cancel_after(0.4)
        _raises_cancelled(
            lambda: providers._with_retries(send, cancelled=stop.is_set), 2.0)
        assert len(sent) == 1

    def test_a_held_address_wait_ends(self, monkeypatch):
        monkeypatch.setattr(providers, "_last_request", {})
        monkeypatch.setattr(providers, "_hold_until", {})
        providers._hold_off("held.example", 20.0)
        stop = _cancel_after(0.4)
        _raises_cancelled(
            lambda: providers._pace("svc", "held.example", stop.is_set), 2.0)
        assert providers._last_request == {}

    def test_a_cancelled_spacing_wait_gives_its_slot_back(self, monkeypatch):
        monkeypatch.setattr(providers, "_MIN_INTERVAL", 20.0)
        monkeypatch.setattr(providers, "_last_request", {})
        providers._pace("svc", "a.example")
        first = providers._last_request["svc"]
        stop = _cancel_after(0.3)
        _raises_cancelled(
            lambda: providers._pace("svc", "a.example", stop.is_set), 2.0)
        assert providers._last_request["svc"] == first

    def test_a_cancelled_search_reads_no_page(self):
        stop = threading.Event()
        read = []

        class Provider:
            name = "stub"

            def search(self, query, max_results, cancelled=None):
                stop.set()
                return [SearchResult(title="t", url="https://a.example/", snippet="s",
                                     rank=1, provider="stub")]

        with pytest.raises(netpolicy.RequestCancelled):
            retrieve("q", provider=Provider(),
                     fetch=lambda url, **kw: read.append(url),
                     cancelled=stop.is_set)
        assert read == []

    def test_page_reads_are_not_waited_for(self):
        release = threading.Event()

        class Provider:
            name = "stub"

            def search(self, query, max_results, cancelled=None):
                return [SearchResult(title="t", url="https://a.example/", snippet="s",
                                     rank=1, provider="stub")]

        def slow(url, **kw):
            release.wait(10)
            return url, "text/plain", "late"

        stop = _cancel_after(0.4)
        _raises_cancelled(lambda: retrieve("q", provider=Provider(), fetch=slow,
                                           cancelled=stop.is_set), 2.0)
        release.set()


class TestBatchStop:
    def test_stop_ends_the_reads_and_frees_their_threads(self, local):
        server = local("trickle")
        cancel = _cancel_after(0.5)
        lookups = [batch.Lookup(batch.FETCH, f"{server.url}/{i}") for i in range(4)]
        outs, _ = batch.run_lookups(lookups, cancel=cancel)
        assert [o.status for o in outs] == ["cancelled"] * 4
        assert server.closed.wait(3)
        probes = [batch._lookup_pool().submit(lambda: None)
                  for _ in range(batch.LOOKUP_WORKERS)]
        for probe in probes:
            probe.result(3)

    def test_a_batch_beside_the_stopped_one_finishes(self, local):
        server = local("trickle")
        cancel = _cancel_after(0.3)
        done = []
        other = threading.Thread(target=lambda: done.extend(batch.run_lookups(
            [batch.Lookup(batch.FETCH, "u")],
            fetch_fn=lambda u: (time.sleep(1.0), (u, "text"))[1])[0]))
        other.start()
        batch.run_lookups([batch.Lookup(batch.FETCH, server.url + "/")], cancel=cancel)
        other.join(5)
        assert [o.status for o in done] == ["done"]

    def test_a_failing_callback_ends_the_reads_still_running(self, local):
        server = local("trickle")

        def on_done(index, outcome):
            raise RuntimeError("callback")

        def search(query):
            time.sleep(0.5)
            return _bundle(query)

        with pytest.raises(RuntimeError, match="callback"):
            batch.run_lookups(
                [batch.Lookup(batch.FETCH, server.url + "/"),
                 batch.Lookup(batch.SEARCH, "quick")],
                retrieve_fn=search, on_done=on_done)
        assert server.closed.wait(3)

    def test_a_revoked_job_ends_the_running_read(self, local):
        server = local("trickle")

        class Revoked(Exception):
            pass

        started = time.monotonic()

        def check():
            if time.monotonic() - started > 0.5:
                raise Revoked()

        with pytest.raises(Revoked):
            batch.run_lookups([batch.Lookup(batch.FETCH, server.url + "/")],
                              check=check)
        assert server.closed.wait(2)


# --------------------------------------------------------------------------- #
#  The retrieve route and the coder's tools                                    #
# --------------------------------------------------------------------------- #

def test_a_client_that_leaves_the_retrieve_route_stops_the_search(tmp_path, monkeypatch):
    import uvicorn
    from unittest.mock import MagicMock

    from localm.inference.http_server import create_app
    from localm.plugins.engine import PluginManager

    monkeypatch.setenv("LOCALM_NET_MODE", "allow")
    started, stopped = threading.Event(), threading.Event()

    def endless(query, cancelled=None, **kw):
        started.set()
        for _ in range(100):
            if cancelled():
                stopped.set()
                raise netpolicy.RequestCancelled()
            time.sleep(0.1)
        return EvidenceBundle(query=query, provider="stub")

    monkeypatch.setattr("localm.web_retrieval.retrieve", endless)
    engine = MagicMock()
    type(engine).loaded = property(lambda self: True)
    app = create_app(engine)
    PluginManager(app, external_root=tmp_path / "noplugins").install("web")
    probe = socket.socket()
    probe.bind(("127.0.0.1", 0))
    port = probe.getsockname()[1]
    probe.close()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port,
                                           log_level="error"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    try:
        deadline = time.monotonic() + 20
        while not server.started and time.monotonic() < deadline:
            time.sleep(0.05)
        with pytest.raises(requests.exceptions.ReadTimeout):
            requests.post(f"http://127.0.0.1:{port}/api/web/retrieve",
                          json={"query": "q"}, timeout=(5, 1),
                          headers={"Authorization": f"Bearer {app.state.shell_token}"})
        assert started.is_set()
        assert stopped.wait(3), "the search went on after the client left"
    finally:
        server.should_exit = True
        thread.join(10)


def test_the_coder_web_tools_send_nothing_once_the_run_is_cancelled(tmp_path, local):
    from localm.plugins.coder.tools.web import tool_fetch_url, tool_web_search

    server = local("silent")
    for result in (tool_fetch_url(tmp_path, server.url + "/", _cancelled=lambda: True),
                   tool_web_search(tmp_path, "q", _cancelled=lambda: True)):
        assert not result.ok
        assert "cancelled" in result.output
    time.sleep(0.2)
    assert server.requests == []


@pytest.mark.parametrize("name, args", [("fetch_url", {"url": "https://x.example/"}),
                                        ("web_search", {"query": "q"})])
def test_the_coder_hands_its_cancel_state_to_the_web_tools(tmp_path, monkeypatch,
                                                           name, args):
    from localm.plugins.coder.agent import Agent
    from localm.plugins.coder.parser import ToolCall
    from localm.plugins.coder.tools.registry import TOOL_REGISTRY
    from localm.plugins.coder.tools.base import ToolResult
    from tests.test_coder_safe_share import _StubBackend

    seen = []

    def spy(cwd, _cancelled=None, **kw):
        seen.append(_cancelled)
        return ToolResult.success("ok")

    monkeypatch.setenv("LOCALM_NET_MODE", "allow")
    monkeypatch.setattr(TOOL_REGISTRY[name], "fn", spy)
    agent = Agent(_StubBackend(), cwd=tmp_path)
    agent._execute_tool(ToolCall(name=name, args=dict(args), raw="", start=0, end=0),
                        interactive=False)
    assert seen and seen[0]() is False
    agent.request_stop()
    assert seen[0]() is True


# --------------------------------------------------------------------------- #
#  The limits                                                                  #
# --------------------------------------------------------------------------- #

def _bundle(query: str, size: int = 20) -> EvidenceBundle:
    b = EvidenceBundle(query=query, provider="stub", search_status=SEARCH_OK)
    url = f"https://{query}.example/"
    b.sources.append(Source(id="S1", url=url, canonical_url=url, title=query,
                            snippet="s", provider_rank=1,
                            retrieval_status="fetched", grounding="page-backed"))
    b.chunks.append(EvidenceChunk(source_id="S1", text=query + " " + "e" * size,
                                  score=1.0, offset=0, kind=CHUNK_PAGE))
    return b


class _Engine:
    """Asks for one new search every turn until told to answer; raises when
    the conversation is longer than *room* characters."""

    supports_grammar = False

    def __init__(self, room: int = 10**9, searches: int = 10**9):
        self.room = room
        self.searches = searches
        self.asked = 0
        self.sent: list = []

    def chat_stream(self, messages, **kw):
        if sum(len(m["content"]) for m in messages) > self.room:
            raise ContextCapacityExceededError("the prompt does not fit")
        self.sent.append([dict(m) for m in messages])
        answer = "Do not search again." in messages[-1]["content"]
        if answer or self.asked >= self.searches:
            yield "the answer"
            return
        self.asked += 1
        yield ('<tool_call>{"name": "web_search", "args": {"query": "q%d"}}'
               "</tool_call>" % self.asked)


@pytest.fixture
def job(tmp_path, monkeypatch):
    """A home for a job run; *ceiling* sets "Web lookups per message"."""
    import localm.config as cfg
    monkeypatch.setenv("LOCALM_HOME", str(tmp_path))
    monkeypatch.setattr(cfg, "HOME_DIR", tmp_path)
    monkeypatch.setattr(cfg, "CONFIG_FILE", tmp_path / "config.json")
    monkeypatch.setenv("LOCALM_NET_MODE", "allow")
    sizes = [20]
    monkeypatch.setattr("localm.web_retrieval.retrieve",
                        lambda q, **kw: _bundle(q, sizes[0]))

    def run(engine, *, ceiling=None, size=20):
        sizes[0] = size
        if ceiling is not None:
            (tmp_path / "config.json").write_text(
                '{"chat_web_max_lookups": %d}' % ceiling, encoding="utf-8")
        return webtool.run_chat_with_web(engine, "my task")

    return run


class TestJobLimits:
    def test_the_rounds_follow_the_lookup_ceiling(self, job):
        engine = _Engine(searches=6)
        assert job(engine, ceiling=20) == "the answer"
        assert engine.asked == 6

    def test_no_ceiling_still_ends_after_a_hundred_rounds(self, job):
        engine = _Engine()
        assert job(engine, ceiling=0) == "the answer"
        assert engine.asked == batch.MAX_LOOKUPS

    def test_a_full_context_ends_the_searches_and_shortens_the_oldest(self, job):
        engine = _Engine(room=20_000)
        assert job(engine, ceiling=0, size=6_000) == "the answer"
        last = engine.sent[-1]
        assert last[1]["content"] == "my task"
        results = [m["content"] for m in last if "[Results of web_search" in m["content"]]
        assert len(results) == engine.asked >= 3, "every round is still there"
        assert all("[S" in text for text in results), "every source is still listed"
        assert "shortened to fit" in results[0]
        assert len(results[0]) < len(results[-1]) or "shortened" in results[-1]
        assert sum(len(m["content"]) for m in last) <= 20_000

    def test_results_that_cannot_fit_fail_naming_the_context(self, job):
        engine = _Engine(room=2_500)
        with pytest.raises(ContextCapacityExceededError, match="do not fit"):
            job(engine, ceiling=0, size=6_000)

    def test_room_for_a_reply_is_kept_on_a_model_that_cuts_replies(self, job):
        # The engine accepts any conversation and only reports its size.
        class Counting(_Engine):
            def context_capacity(self):
                return 12_000

            def count_messages_tokens(self, messages):
                return sum(len(m["content"]) for m in messages) // 4

        engine = Counting()
        assert job(engine, ceiling=0, size=6_000) == "the answer"
        assert engine.asked < 20, "the searches ended before the context filled"
        assert engine.count_messages_tokens(engine.sent[-1]) <= 12_000 - 2048

    def test_a_peer_server_full_context_is_the_same_error(self):
        from localm.inference.http_engine import PeerContextCapacityError
        assert issubclass(PeerContextCapacityError, ContextCapacityExceededError)
        assert issubclass(PeerContextCapacityError, RuntimeError)


def test_only_the_first_hundred_lookups_run():
    ran = []
    lookups = [batch.Lookup(batch.SEARCH, f"q{i}") for i in range(batch.MAX_LOOKUPS + 1)]
    outs, _ = batch.run_lookups(lookups, retrieve_fn=lambda q: ran.append(q) or _bundle(q))
    assert len(ran) == batch.MAX_LOOKUPS
    assert outs[-1].status == "skipped" and outs[-1].extra["reply_cap"]
    assert "only the first 100 lookups" in str(webtool.outcome_text(outs[-1]))
