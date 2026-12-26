# SPDX-License-Identifier: AGPL-3.0-or-later
"""The automated browser's way out: the SOCKS5 server every page connects through, spoken to
here by plain sockets, and the session's lists of what was allowed and refused."""

from __future__ import annotations

import asyncio
import dataclasses
import logging
import os
import socket
import struct
import threading
import time

import pytest

from localm.browser import launch_errors, proxy
from localm.browser import session as bsession

LOCAL = (["127.0.0.1"], None)


class _Rules:
    """Rules a test can change: names answer from *names*, anything else is 127.0.0.1."""

    def __init__(self):
        self.version, self.denied, self.asked = 1, None, []
        self.names = {"no.test": ([], "not allowed"), "nobody.test": ([], None)}
        self.hang = threading.Event()

    def at_once(self, host):
        return LOCAL if host[0].isdigit() else None

    def look_up(self, host):
        self.asked.append(host)
        if host.startswith("hang"):
            self.hang.wait(30)
        found = self.names.get(host, LOCAL)
        return found() if callable(found) else found

    def again(self, host, address):
        return self.denied if host != "stay.test" else None

    def deny(self, reason):
        self.version, self.denied = self.version + 1, reason


def _run(scenario, rules=None):
    """Run ``scenario(proxy, rules)`` against a started proxy. ``(result, events)``."""
    rules, events = rules or _Rules(), []

    def note(kind):
        return lambda *a: events.append((kind, *a))

    async def changed(refused):
        events.append(("changed", refused))

    async def main():
        server = proxy.Proxy(
            proxy.Rules(rules.at_once, rules.look_up, rules.again, lambda: rules.version),
            proxy.Events(note("refused"), note("connected"), note("failed"), note("cut"), changed))
        await server.start()
        try:
            return await asyncio.wait_for(scenario(server, rules), 60)
        finally:
            rules.hang.set()
            await server.close()
    return asyncio.run(main()), events


@pytest.fixture
def serve():
    """``serve(handler)``: the port of a server that runs *handler* for each connection."""
    listeners = []

    def start(handler, address="127.0.0.1"):
        family = socket.AF_INET6 if ":" in address else socket.AF_INET
        listener = socket.create_server((address, 0), family=family, backlog=600)
        listeners.append(listener)

        def one(sock):
            with sock:
                try:
                    handler(sock)
                except OSError:
                    pass

        def accept():
            while True:
                try:
                    sock, _ = listener.accept()
                except OSError:
                    return
                threading.Thread(target=one, args=(sock,), daemon=True).start()
        threading.Thread(target=accept, daemon=True).start()
        return listener.getsockname()[1]
    yield start
    for listener in listeners:
        try:
            listener.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        listener.close()


async def _until(condition):
    while not condition():
        await asyncio.sleep(0.01)


def _echo(sock):
    while data := sock.recv(65536):
        sock.sendall(data)


def _stream(sock):
    while True:
        sock.sendall(b"x" * 1000)
        time.sleep(0.02)


async def _ask(server, host, port):
    """``(reader, writer)`` of a client that asks for *host*. The connection stays open
    until it is closed, also when the caller drops the writer."""
    reader, writer = await asyncio.open_connection("127.0.0.1", server.port)
    vars(server).setdefault("kept_open", []).append(writer)
    name = host.encode()
    writer.write(b"\5\1\0")
    assert await reader.readexactly(2) == b"\5\0"
    writer.write(b"\5\1\0\3" + bytes([len(name)]) + name + port.to_bytes(2, "big"))
    return reader, writer


async def _code(reader):
    """The proxy's answer: 0 connected, 2 refused, 4 not reached."""
    return (await asyncio.wait_for(reader.readexactly(10), 30))[1]


async def _until_end(reader):
    """``(bytes, how)``: how the connection ended, "end" or the error."""
    data = b""
    try:
        while more := await asyncio.wait_for(reader.read(65536), 20):
            data += more
        return data, "end"
    except ConnectionError as exc:
        return data, type(exc).__name__


# ------------------------------ connections -------------------------------- #

def test_what_goes_in_comes_back_unchanged(serve):
    port, blob = serve(_echo), os.urandom(3_000_000)

    async def scenario(server, rules):
        reader, writer = await _ask(server, "a.test", port)
        assert await _code(reader) == 0
        writer.write(blob)
        return await reader.readexactly(len(blob)) == blob
    same, events = _run(scenario)
    assert same and events == [("connected", "a.test", port)]


def test_a_refused_host_is_never_dialled(serve):
    came = []
    port = serve(came.append)

    async def scenario(server, rules):
        return [await _code((await _ask(server, host, port))[0])
                for host in ("no.test", "nobody.test")]
    codes, events = _run(scenario)
    assert codes == [2, 4] and came == []
    assert events == [("refused", "no.test", port, "not allowed"),
                      ("failed", "nobody.test", port, proxy.NOT_FOUND)]


def test_only_an_address_of_the_one_decision_is_dialled(serve):
    """The name would lead elsewhere if it were looked up a second time."""
    came = []
    port = serve(came.append)
    rules = _Rules()
    answers = [LOCAL, (["127.0.0.77"], None)]
    rules.names["turns.test"] = lambda: answers.pop(0)

    async def scenario(server, rules):
        code = await _code((await _ask(server, "turns.test", port))[0])
        await _until(lambda: came)
        return code
    code, _ = _run(scenario, rules)
    assert code == 0 and len(came) == 1 and rules.asked == ["turns.test"]


def test_the_address_that_answered_is_tried_first_the_next_time(serve, monkeypatch):
    port, tried, real = serve(_echo), [], proxy.Proxy._connect

    async def connect(address, port):
        tried.append(address)
        return await real(address, port)
    monkeypatch.setattr(proxy.Proxy, "_connect", staticmethod(connect))
    rules = _Rules()
    rules.names["two.test"] = (["127.0.0.77", "127.0.0.1"], None)

    async def scenario(server, rules):
        first = await _code((await _ask(server, "two.test", port))[0])
        before = len(tried)
        return first, await _code((await _ask(server, "two.test", port))[0]), before
    (first, second, before), _ = _run(scenario, rules)
    assert (first, second) == (0, 0)
    assert tried[:before] == ["127.0.0.77", "127.0.0.1"] and tried[before] == "127.0.0.1"


def _ipv6_loopback() -> bool:
    try:
        with socket.create_server(("::1", 0), family=socket.AF_INET6):
            return True
    except OSError:
        return False


@pytest.mark.skipif(not _ipv6_loopback(), reason="this machine has no IPv6 loopback")
def test_an_ipv6_address_is_reached(serve):
    port = serve(_echo, "::1")
    rules = _Rules()
    rules.names["six.test"] = (["::1"], None)

    async def scenario(server, rules):
        reader, writer = await _ask(server, "six.test", port)
        assert await _code(reader) == 0
        writer.write(b"hello")
        return await reader.readexactly(5)
    assert _run(scenario, rules)[0] == b"hello"


def test_a_server_that_does_not_answer_is_said_to_be_that():
    with socket.socket() as free:
        free.bind(("127.0.0.1", 0))
        port = free.getsockname()[1]

        async def scenario(server, rules):
            return await _code((await _ask(server, "a.test", port))[0])
        assert _run(scenario) == (4, [("failed", "a.test", port, proxy.NO_ANSWER)])


@pytest.mark.parametrize("greeting", [
    b"GET / HTTP/1.1\r\nHost: x\r\n\r\n", b"\4\1\0\0", b"\5\1\0\5\2\0\1\1\1\1\1\0\1",
    b"\5\1\0\5\1\0\7\1\1\1\1\0\1", b"\5\1\0\5\1\0\3\2\xff\xfe\0\1"])
def test_a_program_that_is_no_browser_gets_nowhere(greeting):
    async def scenario(server, rules):
        reader, writer = await asyncio.open_connection("127.0.0.1", server.port)
        writer.write(greeting)
        said, _ = await _until_end(reader)
        return said
    said, events = _run(scenario)
    assert said in (b"", b"\5\0") and events == []


def test_half_a_greeting_ends_after_a_while(monkeypatch):
    monkeypatch.setattr(proxy, "GREETING_S", 0.2)

    async def scenario(server, rules):
        reader, writer = await asyncio.open_connection("127.0.0.1", server.port)
        writer.write(b"\5")
        await _until_end(reader)
        await asyncio.sleep(0)
        return len(server._live)
    assert _run(scenario)[0] == 0


# ---------------------------- how a side ends ------------------------------ #

def test_an_answer_the_server_broke_off_is_not_a_whole_one(serve):
    def broken(sock):
        sock.sendall(b"y" * 5000)
        time.sleep(0.3)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER,
                        struct.pack("hh" if os.name == "nt" else "ii", 1, 0))
    port = serve(broken)

    async def scenario(server, rules):
        reader, _writer = await _ask(server, "a.test", port)
        await _code(reader)
        return await _until_end(reader)
    (data, how), _ = _run(scenario)
    assert len(data) == 5000 and how != "end"


def test_a_server_that_answers_early_still_gets_the_whole_upload(serve):
    got, done = [], threading.Event()

    def early(sock):
        got.append(len(sock.recv(1000)))
        sock.sendall(b"done")
        sock.shutdown(socket.SHUT_WR)
        while data := sock.recv(65536):
            got.append(len(data))
        done.set()
    port = serve(early)

    async def scenario(server, rules):
        reader, writer = await _ask(server, "a.test", port)
        await _code(reader)
        writer.write(b"q" * 4_000_000)
        answer = await reader.read(10)
        await writer.drain()
        writer.close()
        await asyncio.to_thread(done.wait, 20)
        return answer
    assert _run(scenario)[0] == b"done" and sum(got) == 4_000_000


def test_a_connection_the_browser_gives_up_ends_the_servers_too(serve):
    ended = threading.Event()

    def stream(sock):
        try:
            _stream(sock)
        finally:
            ended.set()
    port = serve(stream)

    async def scenario(server, rules):
        reader, writer = await _ask(server, "a.test", port)
        await _code(reader)
        writer.close()
        return await asyncio.to_thread(ended.wait, 10)
    assert _run(scenario)[0]


# ----------------------------- changed rules ------------------------------- #

def test_a_new_rule_ends_the_open_connection_and_leaves_the_allowed_one(serve):
    streaming, echoing = serve(_stream), serve(_echo)

    async def scenario(server, rules):
        cut, _w = await _ask(server, "a.test", streaming)
        kept, writer = await _ask(server, "stay.test", echoing)
        assert (await _code(cut), await _code(kept)) == (0, 0)
        rules.deny("now denied")
        _data, how = await _until_end(cut)
        writer.write(b"still")
        return how, await kept.readexactly(5)
    (how, kept), events = _run(scenario)
    assert how != "end" and kept == b"still"
    assert events[2:] == [("cut", "a.test", streaming, "now denied"),
                          ("changed", [("a.test", streaming)])]


@pytest.mark.parametrize("last_try", ["answered", "gave up", "no answer"])
def test_a_site_that_was_reached_once_is_named_when_a_rule_refuses_it(serve, last_try):
    """No connection to it is open any more, and the last one may have failed."""
    port = serve(_echo)

    async def scenario(server, rules):
        reader, writer = await _ask(server, "a.test", port)
        assert await _code(reader) == 0
        writer.close()
        await _until(lambda: not server._live)
        if last_try == "no answer":
            async def nobody(found, port):
                return None
            server._dial = nobody
            assert await _code((await _ask(server, "a.test", port))[0]) == 4
        elif last_try == "gave up":
            dialling = asyncio.Event()

            async def forever(found, port):
                dialling.set()
                await asyncio.sleep(3600)
            server._dial = forever
            _reader, writer = await _ask(server, "a.test", port)
            await dialling.wait()
            writer.close()
            await _until(lambda: not server._clients)
        rules.deny("now denied")
        await server.look()
    _, events = _run(scenario)
    assert events[-1] == ("changed", [("a.test", port)])


def test_a_silent_connection_to_a_server_is_probed(serve):
    port = serve(_echo)

    async def scenario(server, rules):
        sock, _address = await server._connect("127.0.0.1", port)
        with sock:
            probed = sock.getsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE)
            after = [sock.getsockopt(socket.IPPROTO_TCP, getattr(socket, name))
                     for name in ("TCP_KEEPIDLE", "TCP_KEEPALIVE", "TCP_KEEPINTVL")
                     if hasattr(socket, name)]
        return probed, after
    probed, after = _run(scenario)[0]
    assert probed and after and set(after) == {proxy.KEEPALIVE_S}


def test_nothing_a_page_sends_goes_out_after_a_new_rule(serve, monkeypatch):
    """The look once a second is off: the bytes themselves are the occasion."""
    monkeypatch.setattr(proxy, "RECHECK_S", 3600)
    got = []

    def take(sock):
        while data := sock.recv(65536):
            got.append(data)
    port = serve(take)

    async def scenario(server, rules):
        reader, writer = await _ask(server, "a.test", port)
        await _code(reader)
        writer.write(b"before")
        while not got:
            await asyncio.sleep(0.01)
        rules.deny("now denied")
        writer.write(b"after")
        return (await _until_end(reader))[1]
    how, events = _run(scenario)
    assert how != "end" and b"".join(got) == b"before"
    assert events[1:] == [("cut", "a.test", port, "now denied"),
                          ("changed", [("a.test", port)])]


def test_a_second_new_rule_during_the_first_look_counts_too(serve, monkeypatch):
    monkeypatch.setattr(proxy, "RECHECK_S", 3600)
    got = []

    def take(sock):
        while data := sock.recv(65536):
            got.append(data)
    port = serve(take)

    async def scenario(server, rules):
        async def slow_change(refused):
            if rules.version == 2:
                rules.deny("denied by the second")
        server._events = dataclasses.replace(server._events, settings_changed=slow_change)
        reader, writer = await _ask(server, "a.test", port)
        await _code(reader)
        writer.write(b"before")
        while not got:
            await asyncio.sleep(0.01)
        rules.version = 2
        writer.write(b"after")
        return (await _until_end(reader))[1]
    how, events = _run(scenario)
    assert how != "end" and b"".join(got) == b"before"
    assert events[1:] == [("cut", "a.test", port, "denied by the second")]


def test_a_rule_that_comes_during_the_look_up_counts(serve):
    came = []
    port = serve(came.append)

    async def scenario(server, rules):
        reader, _writer = await _ask(server, "hang.test", port)
        while not rules.asked:
            await asyncio.sleep(0.01)
        rules.deny("denied meanwhile")
        rules.hang.set()
        return await _code(reader)
    code, events = _run(scenario)
    assert code == 2 and ("refused", "hang.test", port, "denied meanwhile") in events
    assert not [e for e in events if e[0] == "connected"]


def test_connections_end_when_they_cannot_be_decided_again(serve, monkeypatch, caplog):
    monkeypatch.setattr(proxy, "RECHECK_S", 0.05)
    port = serve(_stream)

    async def scenario(server, rules):
        reader, _writer = await _ask(server, "a.test", port)
        await _code(reader)

        def broken(host, address):
            raise RuntimeError("secret detail")
        server._rules = proxy.Rules(rules.at_once, rules.look_up, broken, lambda: "new")
        return (await _until_end(reader))[1]
    assert _run(scenario)[0] != "end"
    assert "could not be decided again" in caplog.text and "secret detail" not in caplog.text


# ------------------------------- look-ups ---------------------------------- #

def test_look_ups_that_hang_do_not_hold_up_an_address(serve):
    port = serve(_echo)

    async def scenario(server, rules):
        many = [await _ask(server, f"hang{i}.test", port) for i in range(300)]
        while len(rules.asked) < proxy.LOOKUPS:
            await asyncio.sleep(0.01)
        code = await _code((await _ask(server, "127.0.0.1", port))[0])
        for _reader, writer in many:
            writer.close()
        await _until(lambda: len(server._asking) == proxy.LOOKUPS)
        return code, len(rules.asked)
    assert _run(scenario)[0] == (0, proxy.LOOKUPS), "one given up before it began was looked up"


def test_connections_to_one_host_share_a_look_up(serve):
    port = serve(_echo)

    async def scenario(server, rules):
        both = [await _ask(server, "hang.test", port) for _ in range(2)]
        await _until(lambda: [entry[1] for entry in server._asking.values()] == [2])
        rules.hang.set()
        return [await _code(reader) for reader, _writer in both], rules.asked
    assert _run(scenario)[0] == ([0, 0], ["hang.test"])


def test_a_look_up_that_takes_too_long_is_not_called_not_found(monkeypatch):
    monkeypatch.setattr(proxy, "LOOKUP_S", 0.2)

    async def scenario(server, rules):
        return await _code((await _ask(server, "hang.test", 9))[0])
    assert _run(scenario) == (4, [("failed", "hang.test", 9, proxy.SLOW_LOOKUP)])


def test_closing_ends_everything_at_once(serve):
    port = serve(_stream)

    async def scenario(server, rules):
        for _ in range(20):
            assert await _code((await _ask(server, "a.test", port))[0]) == 0
        await _ask(server, "hang.test", port)
        await server.close()
        with socket.socket() as probe:
            answers = await asyncio.to_thread(probe.connect_ex, ("127.0.0.1", server.port)) == 0
        return answers, server._clients, server._live
    assert _run(scenario)[0] == (False, set(), {})


# ------------------------------ the session -------------------------------- #

@pytest.fixture
def listing(monkeypatch):
    """``run(steps)``: call *steps(listing, session)* on a loop, wait until nothing is
    named late any more, and return ``(allowed, refused)``."""
    monkeypatch.setattr(bsession, "_NAMED_WITHIN", 0.05)

    def run(steps):
        session = bsession.BrowserSession("t-list")

        async def main():
            steps(session._listing, session)
            await asyncio.sleep(0.2)
        asyncio.run(main())
        return session.allowed_requests(), [(b["url"], b["reason"])
                                            for b in session.blocked_requests()]
    return run


class _Request:
    def __init__(self, url, failure="net::ERR_SOCKS_CONNECTION_FAILED"):
        self.url, self.failure = url, failure

    def is_navigation_request(self):
        return False


class _WebSocket:
    def __init__(self, url):
        self.url, self.handlers = url, {}

    def on(self, event, handler):
        self.handlers[event] = handler


def test_a_refused_request_stands_once_with_its_whole_address(listing):
    def steps(lists, session):
        request = _Request("http://no.test/a?b=1")
        session._on_request(request)
        lists.refused("no.test", 80, "denied")
        session._on_request_failed(request)
    assert listing(steps) == ([], [("http://no.test/a?b=1", "denied")])


def test_a_connection_made_again_after_a_refusal_is_listed_as_allowed(listing):
    def steps(lists, session):
        request = _Request("http://w.test:81/")
        session._on_request(request)
        lists.refused("w.test", 81, "denied")
        session._on_request_failed(request)
        lists.connected("w.test", 81)
    assert listing(steps) == (["w.test:81"], [("http://w.test:81/", "denied")])


def test_an_allowed_host_that_was_not_reached_is_listed_as_allowed(listing):
    def steps(lists, session):
        lists.unreached("w.test", 81, proxy.NOT_FOUND)
    assert listing(steps) == (["w.test:81"], [])


def test_a_rule_switched_on_again_and_again_is_listed_once(listing):
    def steps(lists, session):
        for _ in range(3):
            lists.cut("h.test", 80, "now denied")
    assert listing(steps) == ([], [("h.test:80", "now denied")])


def test_a_request_of_a_denied_host_that_was_given_up_is_listed_as_refused(listing, monkeypatch):
    async def judge(url, *, look_up):
        assert look_up is False
        return "denied" if "no.test" in url else None
    monkeypatch.setattr(bsession.netgate, "decide_async", judge)

    def steps(lists, session):
        for url in ("http://no.test/", "http://yes.test/"):
            request = _Request(url, "net::ERR_ABORTED")
            session._on_request(request)
            session._on_request_failed(request)
    assert listing(steps) == (["http://yes.test/"], [("http://no.test/", "denied")])


def test_a_request_named_late_takes_the_place_of_its_host(listing):
    def steps(lists, session):
        lists.refused("no.test", 80, "denied")
        lists.connected("yes.test", 443)
        refused = _Request("http://no.test/a")

        def late():
            assert session.allowed_requests() == ["yes.test:443"]
            session._on_request(_Request("https://yes.test/b"))
            session._on_request(refused)
            session._on_request_failed(refused)
        asyncio.get_running_loop().call_later(0.12, late)
    assert listing(steps) == (["https://yes.test/b"], [("http://no.test/a", "denied")])


def test_a_connection_no_page_event_names_is_listed_by_host_and_port(listing):
    def steps(lists, session):
        lists.connected("::1", 81)
        lists.refused("no.test", 81, "denied")
    assert listing(steps) == (["[::1]:81"], [("no.test:81", "denied")])


def test_a_running_request_stays_allowed_when_another_one_is_refused(listing):
    def steps(lists, session):
        running, refused = _Request("http://a.test/1"), _Request("http://a.test/2")
        session._on_request(running)
        session._on_request(refused)
        lists.refused("a.test", 80, "denied")
        session._on_request_failed(refused)
        running.failure = "net::ERR_ABORTED"
        session._on_request_failed(running)
    assert listing(steps) == (["http://a.test/1"], [("http://a.test/2", "denied")])


def test_a_refusal_stays_listed_when_the_host_is_allowed_the_next_time(listing):
    """Two connections to one name, whose answer changed in between."""
    def steps(lists, session):
        first, second = _Request("http://flip.test/1"), _Request("http://flip.test/2")
        session._on_request(first)
        session._on_request(second)
        lists.refused("flip.test", 80, "denied")
        lists.connected("flip.test", 80)
        session._on_request_failed(first)
        lists.ended(second)
    assert listing(steps) == (["http://flip.test/2"], [("http://flip.test/1", "denied")])


def test_a_host_that_only_does_not_answer_now_is_not_called_refused(listing):
    def steps(lists, session):
        lists.refused("a.test", 80, "denied")
        lists.unreached("a.test", 80, proxy.NO_ANSWER)
        request = _Request("http://a.test/")
        session._on_request(request)
        session._on_request_failed(request)
    assert listing(steps) == (["http://a.test/"], [("a.test:80", "denied")])


@pytest.mark.parametrize("error, refused", [
    ("Error in connection establishment: net::ERR_SOCKS_CONNECTION_FAILED", True),
    ("Invalid frame header", False)])
def test_a_websocket_is_listed_by_how_it_failed(listing, error, refused):
    def steps(lists, session):
        lists.refused("a.test", 80, "denied")
        ws = _WebSocket("ws://a.test/chat")
        session._on_websocket(ws)
        ws.handlers["socketerror"](error)
        ws.handlers["close"](ws)
    allowed, blocked = listing(steps)
    assert (allowed == []) is refused
    assert blocked == [("ws://a.test/chat" if refused else "a.test:80", "denied")]


def test_a_closed_window_does_not_hide_the_refusal_of_the_same_host(listing):
    def steps(lists, session):
        session._refuse("http://w.test/", "opened without a click", kind="window")
        lists.refused("w.test", 80, "denied")
    assert listing(steps)[1] == [("http://w.test/", "opened without a click"),
                                 ("w.test:80", "denied")]


def test_a_port_the_browser_refuses_by_itself_is_judged_by_the_rules(listing, monkeypatch):
    async def judge(url, *, look_up):
        assert look_up is True
        return "denied" if "no.test" in url else None
    monkeypatch.setattr(bsession.netgate, "decide_async", judge)

    def steps(lists, session):
        for url in ("http://no.test:25/", "http://yes.test:25/"):
            request = _Request(url, "net::ERR_UNSAFE_PORT")
            session._on_request(request)
            session._on_request_failed(request)
    assert listing(steps) == (["http://yes.test:25/"], [("http://no.test:25/", "denied")])


def test_a_cut_connection_is_listed_with_what_was_under_way(listing):
    def steps(lists, session):
        lists.connected("a.test", 80)
        session._on_request(_Request("http://a.test/big"))
        session._on_websocket(_WebSocket("ws://a.test/chat"))
        lists.cut("a.test", 80, "now denied")
        lists.cut("b.test", 80, "now denied")
    allowed, refused = listing(steps)
    assert allowed == []
    assert refused == [("http://a.test/big", "now denied"), ("ws://a.test/chat", "now denied"),
                       ("b.test:80", "now denied")]


def test_a_reason_is_found_after_more_addresses_than_the_list_holds(listing):
    """And an address that was allowed before keeps its entry from then."""
    def steps(lists, session):
        session._on_request(_Request("http://no.test/"))
        for i in range(bsession._LOG_CAP + 20):
            session._on_request(_Request(f"http://a.test/{i}"))
        refused = _Request("http://no.test/")
        session._on_request(refused)
        lists.refused("no.test", 80, "denied")
        session._on_request_failed(refused)
    allowed, refused = listing(steps)
    assert len(allowed) == bsession._LOG_CAP and allowed[0] == "http://no.test/"
    assert refused == [("http://no.test/", "denied")]


@pytest.mark.parametrize("url, port_in_list", [("http://NO.test:80/", "no.test:80"),
                                               ("https://[0:0::1]/", "[::1]:443")])
def test_an_address_is_the_same_destination_in_every_spelling(url, port_in_list):
    assert bsession._name(bsession._destination(url)) == port_in_list


@pytest.mark.parametrize("url", ["data:text/plain,x", "about:blank", "http://a.test:99999/",
                                 "blob:http://a.test/1", ""])
def test_an_address_without_a_connection_has_no_destination(url):
    assert bsession._destination(url) is None


class _Page:
    def __init__(self, text):
        self.text, self.at = text, None

    async def goto(self, url, **kw):
        if self.text is None:
            raise RuntimeError("net::ERR_FAILED\nCall log: secret")
        self.at = url

    async def inner_text(self, *a, **kw):
        return self.text


@pytest.mark.parametrize("engine, message", [("bundled", launch_errors.OTHER_WAY_BUNDLED),
                                             ("system", launch_errors.OTHER_WAY_SYSTEM)])
@pytest.mark.parametrize("shown", ["right", "something else", None])
def test_a_session_whose_pages_go_another_way_does_not_start(shown, engine, message, caplog):
    session = bsession.BrowserSession("t-way-out", engine=engine)
    page = _Page(session._proxy.probe_text if shown == "right" else shown)
    if shown == "right":
        asyncio.run(session._check_way_out(page))
        assert page.at == "about:blank"
        return
    with pytest.raises(bsession.BrowserUnavailableError) as caught:
        asyncio.run(session._check_way_out(page))
    assert str(caught.value) == message
    (said,) = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert said.endswith("net::ERR_FAILED" if shown is None else "shows something else")


def test_a_browser_whose_pages_go_another_way_is_closed_again(monkeypatch):
    """The whole start, with a browser that cannot open the page of the start check."""
    closed = []

    class Part:
        """A browser and its context."""

        async def new_context(self, **kw):
            assert kw["proxy"]["server"].startswith("socks5://")
            return self

        async def new_page(self):
            return _Page(None)

        def on(self, *a):
            pass

        async def close(self):
            closed.append(self)

    class Playwright:
        def __init__(self):
            self.chromium = self

        async def start(self):
            return self

        async def launch(self, **kw):
            return Part()

        async def stop(self):
            closed.append(self)
    monkeypatch.setattr(bsession, "_require_playwright", lambda: Playwright)
    session = bsession.BrowserSession("t-start")
    with pytest.raises(bsession.BrowserUnavailableError) as caught:
        session.start(timeout=30)
    session._thread.join(30)
    assert str(caught.value) == launch_errors.OTHER_WAY_BUNDLED
    assert len(closed) == 3 and not session._proxy._clients


def test_a_browser_that_is_only_slow_is_not_said_to_go_another_way():
    session = bsession.BrowserSession("t-slow")
    session._proxy.probed = True
    with pytest.raises(bsession.BrowserUnavailableError) as caught:
        asyncio.run(session._check_way_out(_Page(None)))
    assert str(caught.value) == "The browser did not start in time."


@pytest.mark.parametrize("closed, listed, expected", [
    (False, "http://good.test/x.js", {"error": "Timeout 30000ms exceeded.", "refused": None}),
    (False, "http://good.test/", {"error": "Timeout 30000ms exceeded.", "refused": "denied",
                                  "refused_url": "http://good.test/"}),
    (True, "http://good.test/", {"error": "The browser was closed.", "refused": None})])
def test_a_page_that_failed_says_why_and_not_why_a_file_of_it_was_refused(
        monkeypatch, closed, listed, expected):
    session = bsession.BrowserSession("t-navigate")
    monkeypatch.setattr(bsession.netgate, "decide", lambda url: None)

    def call(*args, **kw):
        session._refuse(listed, "denied")
        session._heading_for, session._closed = "http://good.test/", closed
        raise TimeoutError("Timeout 30000ms exceeded.")
    monkeypatch.setattr(session, "_call", call)
    assert session.navigate("http://good.test/") == {
        "ok": False, "url": "http://good.test/", **expected}


def test_the_page_of_the_start_check_comes_from_the_proxy_only_under_its_name():
    async def scenario(server, rules):
        reader, writer = await _ask(server, server.probe_host, 80)
        assert await _code(reader) == 0
        writer.write(b"GET / HTTP/1.1\r\nHost: x\r\n\r\n")
        answer, how = await _until_end(reader)
        assert server.probed
        return answer.decode(), how, server.probe_text
    (answer, how, text), events = _run(scenario)
    assert answer.endswith("\r\n\r\n" + text) and how == "end" and events == []
