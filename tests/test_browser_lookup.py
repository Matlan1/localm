# SPDX-License-Identifier: AGPL-3.0-or-later
"""The look-ups of the automated browser's driver are answered by LocaLM: one
decision and one look-up per connection, and only validated addresses."""

from __future__ import annotations

import asyncio
import os
import socket
from pathlib import Path
from types import SimpleNamespace

import pytest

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
def test_a_session_whose_driver_does_not_ask_does_not_start(shown, starts):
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
    assert page.closed and sess._probe_url is None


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
