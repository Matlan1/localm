# SPDX-License-Identifier: AGPL-3.0-or-later
"""The look-ups of the automated browser's driver are answered by LocaLM, only with
validated addresses."""

from __future__ import annotations

import asyncio
import os
import socket
from pathlib import Path
from types import SimpleNamespace

import pytest

from localm import netpolicy
from localm.browser import launch_errors, lookup, netgate
from localm.browser import session as bsession

_PUBLIC, _OTHER_PUBLIC = "93.184.215.14", "2606:2800:21f:cb07::1"


@pytest.fixture
def cfg_home(tmp_path, monkeypatch):
    import localm.config as cfg
    home = tmp_path / ".localm"
    monkeypatch.setenv("LOCALM_HOME", str(home))
    monkeypatch.delenv("LOCALM_NET_MODE", raising=False)
    monkeypatch.setattr(Path, "home", staticmethod(lambda: tmp_path))
    monkeypatch.setattr(cfg, "HOME_DIR", home)
    monkeypatch.setattr(cfg, "CONFIG_FILE", home / "config.json")
    cfg.ensure_dirs()
    cfg.save_config({**cfg.load_config(), "net_mode": "allow"})
    return home


@pytest.fixture
def names(monkeypatch):
    """Hosts of the test, as a list of answers per name; the last one stays."""
    table: dict = {}
    real = socket.getaddrinfo

    def answer(host, port, *args, **kw):
        text = host.decode() if isinstance(host, bytes) else host
        if text not in table:
            if text and text.endswith(".test"):
                raise socket.gaierror(socket.EAI_NONAME, "unknown")
            return real(host, port, *args, **kw)
        found = table[text].pop(0) if len(table[text]) > 1 else table[text][0]
        return [(socket.AF_INET6 if ":" in a else socket.AF_INET, socket.SOCK_STREAM, 6, "",
                 (a, 0)) for a in found]
    monkeypatch.setattr(socket, "getaddrinfo", answer)
    return table


# ------------------------------ the decision ------------------------------- #

def test_an_allowed_host_gets_its_validated_addresses(cfg_home, names):
    names["site.test"] = [[_PUBLIC, _OTHER_PUBLIC]]
    url, found, reason = netgate.addresses("site.test")
    assert (url, found, reason) == ("http://site.test/", [_PUBLIC, _OTHER_PUBLIC], None)


@pytest.mark.parametrize("checks", [0, 1])
def test_an_answer_that_turns_private_is_refused_with_its_reason(cfg_home, names, checks):
    """0: it is private already when the host is decided. 1: only when it is looked up for
    the connection."""
    names["turns.test"] = [[_PUBLIC]] * checks + [["127.0.0.1"]]
    _url, found, reason = netgate.addresses("turns.test")
    assert found == [] and "non-public address 127.0.0.1" in reason


def test_a_host_nobody_knows_has_no_address_and_no_reason(cfg_home, names):
    assert netgate.addresses("nowhere.test") == ("http://nowhere.test/", [], None)


@pytest.mark.parametrize("private", [False, True])
@pytest.mark.parametrize("host", ["%31%32%37.0.0.1", "127.0.0.1%2e", "0x7f.0x.0x.1", "0x",
                                  "%31%36%39.254.169.254", "l%6fcalhost", "site.0x", "127.0.0.08"])
def test_an_address_only_the_browser_would_recognise_is_refused(cfg_home, monkeypatch, host,
                                                                private):
    import localm.config as cfg

    def unknown(*args, **kw):
        raise socket.gaierror(socket.EAI_NONAME, "unknown")
    monkeypatch.setattr(socket, "getaddrinfo", unknown)
    cfg.save_config({**cfg.load_config(), "net_allow_private": private})
    assert "unusual way to write an address" in netgate.decide(f"http://{host}:81/")


@pytest.mark.parametrize("number", ["127.0.0.1", "127.1", "0177.0.0.1", "0x7f000001", "2130706433"])
@pytest.mark.parametrize("end", ["\u3002", "\uff0e", "\uff61", ".\u00ad", ".\u200b", "\u3002\u200b"])
def test_a_number_address_with_a_special_last_dot_is_refused(cfg_home, number, end):
    for url in (f"http://{number}{end}/", f"http://{number}{end}:81/"):
        assert "non-public address 127.0.0.1" in netgate.decide(url)


@pytest.mark.parametrize("host", ["93.184.215.14", "1572394766", "[2606:2800:21f:cb07::1]",
                                  "[::ffff:93.184.215.14]", "site1.test", "a.1a.test"])
def test_ordinary_addresses_and_names_stay_allowed(cfg_home, names, host):
    names["site1.test"] = names["a.1a.test"] = [[_PUBLIC]]
    assert netgate.decide(f"http://{host}/") is None


@pytest.mark.parametrize("entry", ["192.168.1.1", "[::ffff:192.168.1.1]", "3232235777"])
@pytest.mark.parametrize("host", ["192.168.1.1", "3232235777", "0xc0a80101", "192.168.257",
                                  "[::ffff:192.168.1.1]", "[::ffff:c0a8:101]"])
def test_a_denied_address_is_denied_in_every_spelling(cfg_home, host, entry):
    import localm.config as cfg
    cfg.save_config({**cfg.load_config(), "net_allow_private": True, "net_deny": [entry]})
    assert "deny list" in netgate.decide(f"http://{host}/")
    assert netgate.decide("http://192.168.1.2/") is None
    cfg.save_config({**cfg.load_config(), "net_deny": []})
    assert netgate.decide(f"http://{host}/") is None
    assert "browser deny list" in netgate.decide(f"http://{host}/", extra_deny=[entry])


def test_the_browsers_own_lists_count(cfg_home, names):
    names["site.test"] = [[_PUBLIC]]
    assert "deny list" in netgate.addresses("site.test", extra_deny=["site.test"])[2]
    assert "allow list" in netgate.addresses("site.test", extra_allow=["other.test"])[2]


# ------------------------------ the server --------------------------------- #

async def _ask(port: int, line: str) -> str:
    reader, writer = await asyncio.open_connection("127.0.0.1", port)
    writer.write(line.encode())
    try:
        return (await reader.read()).decode()
    finally:
        writer.close()


def _served(questions, refused=None):
    async def run():
        server = lookup.Lookups(lambda *a: (refused if refused is not None else []).append(a))
        await server.start()
        try:
            return [await _ask(server._port, q(server)) for q in questions]
        finally:
            await server.close()
    return asyncio.run(run())


def test_the_server_answers_only_with_its_token(cfg_home, names):
    names["site.test"] = [[_PUBLIC, _OTHER_PUBLIC]]
    right, wrong, none = _served([lambda s: f"{s._token} site.test\n",
                                  lambda s: "guess site.test\n", lambda s: "\n"])
    assert right.split("\n") == [_PUBLIC, _OTHER_PUBLIC]
    assert wrong == none == ""


def test_a_refused_host_gets_no_address_and_is_recorded(cfg_home, names):
    names["inner.test"] = [["192.168.1.1"]]
    refused: list = []
    assert _served([lambda s: f"{s._token} inner.test\n"], refused) == [""]
    (url, reason), = refused
    assert url == "http://inner.test/" and "non-public" in reason


def test_the_probe_is_answered_only_under_its_own_name(cfg_home):
    async def run():
        server = lookup.Lookups(lambda *a: None)
        await server.start()
        host = server.probe_url.split("/")[2]
        try:
            return (server.probe_text,
                    await _ask(server._port, f"GET / HTTP/1.1\r\nHost: {host}\r\n\r\n"),
                    await _ask(server._port, "GET / HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n"))
        finally:
            await server.close()
    text, right, wrong = asyncio.run(run())
    assert right.endswith("\r\n\r\n" + text) and wrong == ""


def test_a_question_does_not_wait_behind_the_checks_of_other_requests(cfg_home, names):
    """Every worker thread is busy when the driver asks for the host of a checked request."""
    import concurrent.futures
    import threading
    names["site.test"] = [[_PUBLIC]]
    go_on = threading.Event()

    async def run():
        loop = asyncio.get_running_loop()
        loop.set_default_executor(concurrent.futures.ThreadPoolExecutor(1))
        server = lookup.Lookups(lambda *a: None)
        await server.start()
        try:
            assert await netgate.decide_async("http://site.test/a.png", learn=server.learn) is None
            busy = loop.run_in_executor(None, go_on.wait, 20)
            answer = await asyncio.wait_for(
                _ask(server._port, f"{server._token} site.test\n"), 10)
            assert not busy.done()
            return answer
        finally:
            go_on.set()
            await server.close()
    assert asyncio.run(run()) == _PUBLIC


@pytest.fixture
def counted(cfg_home, names, monkeypatch):
    """``(clock, looked_up)``: a clock the test moves and the hosts netgate was asked for."""
    names["site.test"] = [[_PUBLIC]]
    clock, looked_up, real = SimpleNamespace(now=1000.0), [], netgate.addresses
    monkeypatch.setattr(lookup, "time", SimpleNamespace(monotonic=lambda: clock.now))
    monkeypatch.setattr(netgate, "addresses", lambda host, **kw: (
        looked_up.append(host), real(host, **kw))[1])
    return clock, looked_up


def test_a_new_request_renews_an_address_before_the_driver_is_refused_it(counted):
    clock, looked_up = counted
    server = lookup.Lookups(lambda *a: None)
    assert server.learn("http://site.test:81/x") is None
    clock.now += lookup._RENEW_SECONDS - 1
    assert server.learn("http://site.test/y") is None and looked_up == ["site.test"]
    clock.now += 2
    assert server._remembered("site.test") == [_PUBLIC], "a question just after is answered"
    assert server.learn("http://site.test/z") is None and looked_up == ["site.test"] * 2


def test_an_address_is_forgotten_after_a_short_time(counted, names):
    clock, looked_up = counted
    names["other.test"] = [[_PUBLIC]]
    server = lookup.Lookups(lambda *a: None)
    server.learn("http://site.test/")
    clock.now += lookup._KEEP_SECONDS
    assert server._remembered("site.test") == []
    server.learn("http://other.test/")
    assert list(server._known) == ["other.test"]
    assert asyncio.run(server._addresses("site.test")) == [_PUBLIC]
    assert looked_up == ["site.test", "other.test", "site.test"]


def test_an_address_from_before_a_change_of_the_setting_is_not_used(cfg_home, names):
    import localm.config as cfg
    names["turns.test"] = [["192.168.1.1"]]
    cfg.save_config({**cfg.load_config(), "net_allow_private": True})
    server = lookup.Lookups(lambda *a: None)
    assert server.learn("http://turns.test/") is None
    assert server._remembered("turns.test") == ["192.168.1.1"]
    cfg.save_config({**cfg.load_config(), "net_allow_private": False})
    names["turns.test"] = [[_PUBLIC]]
    assert server.learn("http://turns.test/") is None
    assert server._remembered("turns.test") == [_PUBLIC]


def test_the_settings_are_read_again_only_for_an_address_inside_the_network(
        cfg_home, names, monkeypatch):
    import localm.config as cfg
    names["inner.test"], names["site.test"] = [["192.168.1.1"]], [[_PUBLIC]]
    cfg.save_config({**cfg.load_config(), "net_allow_private": True})
    server = lookup.Lookups(lambda *a: None)
    server.learn("http://inner.test/")
    server.learn("http://site.test/")
    read, real = [], netpolicy._config
    monkeypatch.setattr(netpolicy, "_config", lambda: (read.append(1), real())[1])
    server.learn("http://site.test/a")
    assert read == []
    server.learn("http://inner.test/a")
    assert read == [1]


def test_a_refused_host_is_no_longer_known(cfg_home, names):
    import localm.config as cfg
    names["inner.test"] = [["192.168.1.1"]]
    cfg.save_config({**cfg.load_config(), "net_allow_private": True})
    server = lookup.Lookups(lambda *a: None)
    server.learn("http://inner.test/")
    cfg.save_config({**cfg.load_config(), "net_allow_private": False})
    assert "non-public" in (server.learn("http://inner.test/") or "")
    assert server._known == {}


def test_a_checked_request_is_refused_when_its_address_turned_private(cfg_home, names):
    names["turns.test"] = [[_PUBLIC], ["127.0.0.1"]]
    server = lookup.Lookups(lambda *a: None)
    reason = asyncio.run(netgate.decide_async("http://turns.test/", learn=server.learn))
    assert "non-public address 127.0.0.1" in reason
    assert server._known == {}


@pytest.mark.parametrize("url", ["data:text/plain,x", "ws://site.test/", "http://93.184.215.14/",
                                 "http://[2606:2800:21f:cb07::1]/", "http://nowhere.test/"])
def test_nothing_is_remembered_where_no_name_is_looked_up(cfg_home, names, url):
    server = lookup.Lookups(lambda *a: None)
    assert server.learn(url) is None and server._known == {}


def test_closing_ends_a_question_that_is_still_open(cfg_home, monkeypatch):
    import threading
    asked, go_on = threading.Event(), threading.Event()

    def slow(host, **kw):
        asked.set()
        go_on.wait(10)
        return "http://slow.test/", [_PUBLIC], None
    monkeypatch.setattr(netgate, "addresses", slow)

    async def run():
        server = lookup.Lookups(lambda *a: None)
        await server.start()
        question = asyncio.ensure_future(_ask(server._port, f"{server._token} slow.test\n"))
        assert await asyncio.to_thread(asked.wait, 10)
        try:
            await server.close()
            still_open = [t for t in asyncio.all_tasks() if "_serve" in repr(t.get_coro())]
            return still_open, await question
        finally:
            go_on.set()
    assert asyncio.run(run()) == ([], "")


# ------------------------------ the driver --------------------------------- #

def test_the_driver_connects_only_to_what_localm_answers(cfg_home, names):
    """The real playwright driver, without a browser. A playwright that starts its driver
    or looks names up in another way fails here."""
    async_api = pytest.importorskip("playwright.async_api")
    names["inner.test"] = [["127.0.0.1"]]
    refused: list = []

    async def run():
        server = lookup.Lookups(lambda *a: refused.append(a))
        await server.start()
        with server.driver():
            driver = await async_api.async_playwright().start()
        try:
            request = await driver.request.new_context()
            probe = await (await request.get(server.probe_url)).text()
            errors = []
            for host in ("inner.test", "nowhere.test"):
                with pytest.raises(async_api.Error) as ei:
                    await request.get(f"http://{host}:{server._port}/")
                errors.append(str(ei.value))
            await server.close()
            with pytest.raises(async_api.Error) as ei:
                await request.get("http://localhost:9/")
            return probe == server.probe_text, errors, str(ei.value)
        finally:
            await driver.stop()
    asked, errors, unanswered = asyncio.run(run())
    assert asked
    assert all("ENOTFOUND" in e for e in errors), errors
    assert [url for url, _reason in refused] == ["http://inner.test/"]
    assert "ENOTFOUND" in unanswered, "without LocaLM the driver asks nobody else"


def test_only_the_driver_of_a_session_gets_the_script(cfg_home, monkeypatch):
    transport = pytest.importorskip("playwright._impl.transport")
    monkeypatch.setenv("NODE_OPTIONS", "--no-warnings")
    before = dict(os.environ)

    async def run():
        server = lookup.Lookups(lambda *a: None)
        await server.start()
        try:
            with server.driver():
                return transport.get_driver_env()
        finally:
            await server.close()
    inside, outside = asyncio.run(run()), transport.get_driver_env()
    assert inside["NODE_OPTIONS"].startswith("--no-warnings --require ")
    assert "driver_lookup.cjs" in inside["NODE_OPTIONS"] and inside["LOCALM_LOOKUP"]
    assert "LOCALM_LOOKUP" not in outside and outside["NODE_OPTIONS"] == "--no-warnings"
    assert dict(os.environ) == before


# ------------------------------ the session -------------------------------- #

class _Page:
    def __init__(self, text=None):
        self.text, self.closed = text, False

    async def goto(self, url, **kw):
        if self.text is None:
            raise RuntimeError("net::ERR_FAILED")

    async def inner_text(self, *a, **kw):
        return self.text

    async def close(self):
        self.closed = True


@pytest.mark.parametrize("shown, starts", [("right", True), ("something else", False),
                                           (None, False)])
def test_a_session_whose_driver_does_not_ask_does_not_start(shown, starts, caplog):
    sess = bsession.BrowserSession("t-probe")
    page = _Page(sess._lookups.probe_text if shown == "right" else shown)

    async def new_page():
        return page
    sess._ctx = SimpleNamespace(new_page=new_page)
    if starts:
        asyncio.run(sess._check_lookups())
    else:
        with pytest.raises(bsession.BrowserUnavailableError) as ei:
            asyncio.run(sess._check_lookups())
        assert str(ei.value) == launch_errors.UNCHECKED_ADDRESSES
        (said,) = [r.getMessage() for r in caplog.records if r.levelname == "WARNING"]
        assert said.endswith("net::ERR_FAILED" if shown is None else "shows something else")
    assert page.closed and sess._probe_url is None


@pytest.mark.parametrize("status, same_site, arrives", [
    (307, False, {"origin": "null", "referer": "http://{first}/", "body": "a=b"}),
    (302, False, {"referer": "http://{first}/"}),
    (307, True, {"origin": "http://{first}", "referer": "http://{first}/page?q=1",
                 "authorization": "Bearer t", "body": "a=b"}),
    (302, True, {"referer": "http://{first}/page?q=1", "authorization": "Bearer t"}),
])
def test_what_a_redirected_form_brings_to_the_next_server(cfg_home, status, same_site, arrives):
    """Two real servers and the real playwright driver."""
    import http.server
    import threading
    import localm.config as cfg
    async_api = pytest.importorskip("playwright.async_api")
    cfg.save_config({**cfg.load_config(), "net_allow_private": True})
    got: list = []

    class Site(http.server.BaseHTTPRequestHandler):
        def do_POST(self):                           # noqa: N802
            body = self.rfile.read(int(self.headers.get("Content-Length") or 0)).decode()
            if self.path != "/form":
                got.append({**self.headers, "body": body})
            self.send_response(status if self.path == "/form" else 200)
            self.send_header("Location", f"http://{first if same_site else second}/next")
            self.send_header("Content-Length", "0")
            self.end_headers()
        do_GET = do_POST                             # noqa: N815

        def log_message(self, *a):
            pass
    servers = [http.server.ThreadingHTTPServer(("127.0.0.1", 0), Site) for _ in range(2)]
    for server in servers:
        threading.Thread(target=server.serve_forever, daemon=True).start()
    first, second = (f"127.0.0.1:{s.server_address[1]}" for s in servers)
    request = SimpleNamespace(url=f"http://{first}/form", method="POST", headers={
        "origin": f"http://{first}", "referer": f"http://{first}/page?q=1",
        "authorization": "Bearer t", "content-type": "application/x-www-form-urlencoded"})

    async def run():
        async with async_api.async_playwright() as driver:
            requests = await driver.request.new_context()

            async def fetch(url, max_redirects, headers=request.headers):
                return await requests.fetch(url, method="POST", data=b"a=b", headers=headers,
                                            max_redirects=max_redirects)

            async def fulfill(response):
                assert response.status == 200
            sess = bsession.BrowserSession("t-two-servers")
            sess._ctx = SimpleNamespace(request=requests)
            await sess._route(SimpleNamespace(fetch=fetch, fulfill=fulfill), request)
    try:
        asyncio.run(run())
    finally:
        for server in servers:
            server.shutdown()
            server.server_close()
    (seen,) = [{k.lower(): v for k, v in one.items()} for one in got]
    names = ("origin", "referer", "authorization", "body")
    assert {k: seen[k] for k in names if seen.get(k)} == {
        k: v.format(first=first) for k, v in arrives.items()}
    assert ("content-type" in seen) == (status == 307)


class _Route:
    """Answers each fetch with the next (status, location) and records it."""

    def __init__(self, *answers):
        self.answers, self.fetched, self.done = list(answers), [], None

    async def fetch(self, **kw):
        self.fetched.append(kw)
        status, location = self.answers.pop(0)
        return SimpleNamespace(status=status, headers={"location": location} if location else {})

    async def fulfill(self, response=None):
        self.done = response.status

    async def abort(self):
        self.done = "aborted"


@pytest.mark.parametrize("status, method, follows_with", [
    (302, "POST", "GET"), (301, "POST", "GET"), (303, "POST", "GET"), (303, "PUT", "GET"),
    (307, "POST", None), (308, "POST", None), (302, "GET", None), (302, "PUT", None),
    (303, "HEAD", None), (303, "GET", None),
])
def test_a_redirect_is_followed_as_a_browser_follows_it(monkeypatch, status, method,
                                                        follows_with):
    async def allowed(url, **kw):
        return None
    monkeypatch.setattr(netgate, "decide_async", allowed)
    sess = bsession.BrowserSession("t-redirect")
    route = _Route((status, "/home"), (307, "/end"), (200, None))
    plain: list = []

    async def without_the_form(url, **kw):
        plain.append((url, kw["method"], kw["headers"]))
        return await route.fetch(**kw)
    sess._ctx = SimpleNamespace(request=SimpleNamespace(fetch=without_the_form))
    request = SimpleNamespace(url="http://site.test/login", method=method, headers={
        "accept": "text/html", "content-type": "application/x-www-form-urlencoded"})
    asyncio.run(sess._route(route, request))
    assert route.done == 200
    first, second, third = route.fetched
    assert "method" not in first
    assert second.get("method") == follows_with
    assert plain == ([(f"http://site.test/{page}", "GET", {"accept": "text/html"})
                      for page in ("home", "end")] if follows_with else [])
