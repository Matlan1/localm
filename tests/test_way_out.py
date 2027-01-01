# SPDX-License-Identifier: AGPL-3.0-or-later
"""The way out of this computer: which way an address takes, the connection through a
proxy, and what a server behind it has to show before anything is sent to it."""

import hashlib
import ssl
import sys
import time
import urllib.error

import pytest

from localm import netpolicy
from localm.wayout import certificates, hub, proof, routes, system, tunnel
from localm.wayout.routes import DIRECT, Way, WayUnknown
from tests._proxy_lab import Authority, Net

OWN_DOMAINS = system.own_domains
PROXY_NAMES = ("http_proxy", "https_proxy", "all_proxy", "no_proxy")


@pytest.fixture(autouse=True)
def clean(monkeypatch):
    for name in PROXY_NAMES:
        monkeypatch.delenv(name, raising=False)
        monkeypatch.delenv(name.upper(), raising=False)
    monkeypatch.setattr(system, "settings", lambda: None)
    monkeypatch.setattr(system, "detects", lambda: False)
    monkeypatch.setattr(system, "own_domains", lambda: ("firma.example",))
    routes.forget()
    proof.forget()
    netpolicy._encrypted.clear()
    yield
    routes.forget()
    proof.forget()


# --------------------------------------------------------------------------- #
#  Which way                                                                  #
# --------------------------------------------------------------------------- #

def _labels(url):
    return [way.label or "direct" for way in routes.ways(url)]


def test_without_a_proxy_the_way_is_direct():
    assert routes.ways("https://example.com/") == [DIRECT]


@pytest.mark.parametrize("variables, url, label", [
    ({"HTTPS_PROXY": "http://p:1"}, "https://example.com/", "p:1"),
    ({"https_proxy": "p:1", "HTTPS_PROXY": "q:2"}, "https://example.com/", "p:1"),
    ({"ALL_PROXY": "socks5h://p:1"}, "https://example.com/", "p:1"),
    ({"HTTP_PROXY": "p:1"}, "http://example.com/", "p:1"),
    ({"HTTP_PROXY": "p:1"}, "https://example.com/", "direct"),
    ({"HTTPS_PROXY": "http://p"}, "https://example.com/", "p:80"),
    ({"HTTPS_PROXY": "http://[::1]:3128"}, "https://example.com/", "[::1]:3128"),
    ({"HTTPS_PROXY": "p:1"}, "https://localhost/", "direct"),
    ({"HTTPS_PROXY": "p:1"}, "https://127.0.0.1:8/", "direct"),
])
def test_the_proxy_variables(monkeypatch, variables, url, label):
    for name, value in variables.items():
        monkeypatch.setenv(name, value)
    if sys.platform == "win32" and len({n.lower() for n in variables}) < len(variables):
        pytest.skip("Windows has one variable for both spellings")
    assert _labels(url) == [label]


def test_a_request_cannot_set_the_proxy_of_a_cgi_program(monkeypatch):
    if sys.platform == "win32":
        pytest.skip("Windows has one variable for both spellings")
    monkeypatch.setenv("REQUEST_METHOD", "GET")
    monkeypatch.setenv("HTTP_PROXY", "p:1")
    assert _labels("http://example.com/") == ["direct"]


def test_a_variable_that_cannot_be_read_is_said(monkeypatch):
    monkeypatch.setenv("HTTPS_PROXY", "ftp://p:1")
    with pytest.raises(WayUnknown, match="HTTPS_PROXY"):
        routes.ways("https://example.com/")


@pytest.mark.parametrize("entries, host, port, out", [
    ("*", "example.com", 443, True), ("example.com", "example.com", 443, True),
    ("example.com", "a.example.com", 443, True), (".example.com", "a.example.com", 443, True),
    ("*.example.com", "a.example.com", 443, True), ("example.com", "notexample.com", 443, False),
    ("example.com:8443", "example.com", 443, False), ("example.com:8443", "example.com", 8443, True),
    ("10.0.0.0/8", "10.1.2.3", 80, True), ("10.0.0.0/8", "11.1.2.3", 80, False),
    ("::1", "::1", 80, True), ("[::1]:81", "::1", 80, False), ("fd00::/8", "fd12::1", 80, True),
    ("a, b.example ,c", "b.example", 443, True), ("nonsense/99", "10.0.0.1", 80, False), ("", "x", 1, False),
])
def test_no_proxy(entries, host, port, out):
    assert routes.left_out(host, port, entries) is out


def test_no_proxy_holds_for_the_settings_of_the_system_too(monkeypatch):
    monkeypatch.setattr(system, "settings", lambda: ("x",))
    monkeypatch.setattr(system, "ways", lambda *_a: [Way("http", "p", 1, source="system")])
    monkeypatch.setenv("NO_PROXY", "example.com")
    assert _labels("https://example.com/") == ["direct"]
    assert _labels("https://example.org/") == ["p:1"]


def test_the_variables_go_before_the_settings_of_the_system(monkeypatch):
    monkeypatch.setattr(system, "settings", lambda: ("x",))
    monkeypatch.setattr(system, "ways", lambda *_a: [Way("http", "p", 1, source="system")])
    monkeypatch.setenv("HTTPS_PROXY", "q:2")
    assert _labels("https://example.com/") == ["q:2"]


def test_the_system_is_asked_once_for_the_same_address(monkeypatch):
    asked = []
    monkeypatch.setattr(system, "settings", lambda: ("x",))
    monkeypatch.setattr(system, "ways", lambda *a: asked.append(a) or [DIRECT])
    for _ in range(3):
        routes.ways("https://example.com/a")
    assert len(asked) == 1


def test_a_script_that_names_no_usable_way_is_an_error_each_time(monkeypatch):
    def broken(*_a):
        return system._usable([], "http://pac/")
    monkeypatch.setattr(system, "settings", lambda: ("x",))
    monkeypatch.setattr(system, "ways", broken)
    for _ in range(2):
        with pytest.raises(WayUnknown, match="http://pac/"):
            routes.ways("https://example.com/")


@pytest.fixture
def script(monkeypatch):
    """The script of the Windows settings, stood in for: its answer is ``script.ways``,
    None while it cannot be reached. It fails for the address ``script.throws`` alone.
    ``script.asked`` counts."""
    class Script:
        ways, asked, fixed, left_out, throws = None, 0, "", "", ""

        def settings(self):
            return ("windows", "http://pac.firma.example/p.pac", self.fixed, self.left_out)

        def answer(self, name, url):
            self.asked += 1
            if url == self.throws:
                raise system.script_silent(name, "is broken")
            if self.ways is None:
                fault = system.script_silent(name)
                fault.everywhere = True
                raise fault
            return self.ways
    script = Script()
    monkeypatch.setattr(system, "_out", {})
    monkeypatch.setattr(system, "settings", script.settings)
    monkeypatch.setattr(system, "_windows_script", script.answer)
    return script


def test_at_home_the_script_of_the_company_is_passed_by(script):
    first, second = (routes.ways(url)[0] for url in ("https://a.example/", "https://b.example/"))
    assert first.direct and second.direct
    assert "http://pac.firma.example/p.pac that is set on this computer cannot be reached" in first.note
    assert script.asked == 1


def test_a_script_that_fails_for_one_address_is_kept_for_the_others(script):
    script.ways, script.fixed = [Way("http", "p", 1, source="script")], "q:2"
    script.throws = "https://bad.example/"
    for _ in range(2):
        with pytest.raises(WayUnknown, match="gives no answer for https://bad.example/"):
            routes.ways("https://bad.example/")
        assert _labels("https://a.example/") == ["p:1"]


def test_a_script_that_fails_for_every_address_is_passed_by(script, monkeypatch):
    def broken(name, _url):
        raise system.script_silent(name, "is broken")
    monkeypatch.setattr(system, "_windows_script", broken)
    assert "is broken" in routes.ways("https://a.example/")[0].note


def test_a_secret_in_the_address_of_a_script_is_not_shown():
    said = str(system.script_silent("http://me:pw@pac.example/p.pac?token=abc#x"))
    assert "http://pac.example/p.pac that is set" in said


@pytest.mark.parametrize("change", ["time", "network"])
def test_the_script_is_used_again_once_it_is_there(script, monkeypatch, change):
    assert routes.ways("https://a.example/")[0].direct
    script.ways = [Way("http", "p", 1, source="script")]
    assert routes.ways("https://a.example/")[0].direct
    if change == "time":
        now = system.time.monotonic()
        monkeypatch.setattr(system.time, "monotonic", lambda: now + system.SCRIPT_AGAIN_S + 1)
    else:
        monkeypatch.setattr(system, "own_address", lambda: "10.9.9.9")
        monkeypatch.setattr(routes, "own_address", lambda: "10.9.9.9")
    assert _labels("https://a.example/") == ["p:1"]


def test_the_fixed_proxy_beside_a_script_that_is_out(script):
    script.fixed, script.left_out = "q:2", "*.left.example"
    assert _labels("https://a.example/") == ["q:2"]
    assert _labels("https://x.left.example/") == ["direct"]
    routes.forget()
    system._out.clear()
    script.ways = [DIRECT]
    assert _labels("https://a.example/") == ["direct"]


def test_the_script_is_named_when_the_direct_way_fails_too(script, monkeypatch):
    import socket

    def no_name(*_a, **_k):
        raise socket.gaierror(11001, "getaddrinfo failed")
    monkeypatch.setattr(socket, "getaddrinfo", no_name)
    monkeypatch.setattr(netpolicy, "_config", dict)
    monkeypatch.setenv("LOCALM_NET_MODE", "allow")
    with pytest.raises(netpolicy.NotReached, match="http://pac.firma.example/p.pac") as said:
        netpolicy.safe_fetch("https://a.example/")
    assert netpolicy.told(said.value) == ("LocaLM could not connect to a.example. The proxy script that is "
                                          "set on this computer cannot be reached.")
    with pytest.raises(tunnel.ProxyFault, match="http://pac.firma.example/p.pac"):
        hub.connect("a.example", 443, 5)


def test_a_way_that_did_not_answer_is_tried_last(monkeypatch):
    dead, live = Way("http", "dead", 1, source="script"), Way("http", "live", 2, source="script")
    monkeypatch.setattr(system, "settings", lambda: ("x",))
    monkeypatch.setattr(system, "ways", lambda *_a: [dead, live])
    assert routes.ways("https://example.com/") == [dead, live]
    routes.did_not_answer(dead)
    assert routes.ways("https://example.com/") == [live, dead]


def test_a_password_is_not_in_the_text_of_a_way():
    way = routes.parse_proxy("http://user:s3cret@p:1", "environment")
    assert way.password == "s3cret"
    assert "s3cret" not in repr(way) + way.label + tunnel.named(way)


@pytest.mark.parametrize("text, user, password, label", [
    ("http://bob:2024#Secret@p:1", "bob", "2024#Secret", "p:1"), ("bob:a/b@p:1", "bob", "a/b", "p:1"),
    ("u:a://b@h:1", "u", "a://b", "h:1"),
    ("http://b%40x:a%3Ab@p:1/", "b@x", "a:b", "p:1"), ("http://p:1/?x", None, None, None),
    ("http://p:1#x", None, None, None), ("http://bob:pw@", None, None, None)])
def test_name_and_password_with_special_characters(text, user, password, label):
    way = routes.parse_proxy(text, "environment")
    if label is None:
        assert way is None
    else:
        assert (way.user, way.password, way.label) == (user, password, label)


@pytest.mark.parametrize("entries, host, port, out", [
    ("<local>", "intranet", 80, True), ("<local>", "127.0.0.1", 80, False),
    ("*.corp.example;x", "a.corp.example", 443, True), ("10.*", "10.1.2.3", 80, True),
    ("https://a.example", "a.example", 80, False), ("a.example:81", "a.example", 80, False),
    ("a.example:80", "a.example", 80, True), ("", "a", 80, False)])
def test_the_exceptions_of_the_windows_settings(entries, host, port, out):
    assert system.bypassed(host, port, "http", entries) is out


@pytest.mark.parametrize("text, scheme, label, kind", [
    ("p:8080", "https", "p:8080", "http"), ("http=a:1;https=b:2", "https", "b:2", "http"),
    ("http=a:1;socks=s:3", "https", "s:3", "socks4")])
def test_the_fixed_proxy_of_the_windows_settings(text, scheme, label, kind):
    way = system.fixed_proxy(text, scheme)
    assert (way.label, way.kind) == (label, kind)


# --------------------------------------------------------------------------- #
#  A proxy found on the network                                               #
# --------------------------------------------------------------------------- #

def test_a_proxy_on_the_network_is_looked_for_only_when_nothing_answers(monkeypatch):
    looked = []
    found = [Way("http", "wpad", 8, source="detected")]
    monkeypatch.setattr(system, "detects", lambda: True)
    monkeypatch.setattr(system, "detected_ways", lambda *a: looked.append(a) or found)
    monkeypatch.setattr(routes, "_outside_reached", lambda: True)
    assert routes.detected("https://dead-link.example/") == []
    assert looked == []
    routes.forget()
    monkeypatch.setattr(routes, "_outside_reached", lambda: False)
    assert routes.detected("https://example.com/") == found


def test_this_computer_is_not_asked_for_through_a_proxy_on_the_network(monkeypatch):
    monkeypatch.setattr(system, "detects", lambda: True)
    monkeypatch.setattr(system, "detected_ways", lambda *_a: [Way("http", "wpad", 8, source="detected")])
    monkeypatch.setattr(routes, "_outside_reached", lambda: False)
    for url in ("https://127.0.0.1:9/", "http://localhost:9/", "http://[::1]:9/"):
        assert routes.detected(url) == []


def test_no_script_on_the_network_is_remembered(monkeypatch):
    looked = []

    def none(*a):
        looked.append(a)
        raise system.script_silent("of this network")
    monkeypatch.setattr(system, "detects", lambda: True)
    monkeypatch.setattr(system, "detected_ways", none)
    monkeypatch.setattr(routes, "_outside_reached", lambda: False)
    assert routes.detected("https://example.com/") == routes.detected("https://example.org/") == []
    assert len(looked) == 1


def test_an_exception_or_a_variable_stands_before_a_proxy_on_the_network(monkeypatch):
    monkeypatch.setattr(system, "detects", lambda: True)
    monkeypatch.setattr(system, "detected_ways", lambda *_a: [Way("http", "wpad", 8, source="detected")])
    monkeypatch.setattr(routes, "_outside_reached", lambda: False)
    monkeypatch.setenv("NO_PROXY", "example.com")
    assert routes.detected("https://example.com/") == []
    monkeypatch.setenv("HTTPS_PROXY", "p:1")
    assert routes.detected("https://example.org/") == []


# --------------------------------------------------------------------------- #
#  The connection through a proxy                                             #
# --------------------------------------------------------------------------- #

@pytest.fixture(scope="module")
def authorities(tmp_path_factory):
    folder = tmp_path_factory.mktemp("authorities")
    return {name: Authority(folder, name) for name in ("Public CA", "Firma CA", "Other CA")}


@pytest.fixture
def net(authorities, monkeypatch):
    """A computer that can look nothing up and trusts two authorities: "Public CA", which is
    on the public list, and "Firma CA", which is not."""
    net = Net()

    def trusting(context):
        context.load_verify_locations(cadata=authorities["Public CA"].pem + authorities["Firma CA"].pem)
        return context
    monkeypatch.setattr(certificates, "add_trusted_here", trusting)
    der = ssl.PEM_cert_to_DER_cert(authorities["Public CA"].pem)
    monkeypatch.setattr(proof, "_public_authorities", lambda: frozenset({hashlib.sha256(der).digest()}))
    monkeypatch.setattr(netpolicy, "_config", dict)
    monkeypatch.setenv("LOCALM_NET_MODE", "allow")
    import socket
    real = socket.getaddrinfo
    net.looked_up = {}

    def look(host, *a, **k):
        if host in net.looked_up:
            return real(net.looked_up[host], *a, **k)
        if host in ("localhost", None) or str(host).startswith("127."):
            return real(host, *a, **k)
        raise socket.gaierror(11001, "getaddrinfo failed")
    monkeypatch.setattr(socket, "getaddrinfo", look)
    yield net
    net.close()


def _through(monkeypatch, address, scheme="http"):
    for name in ("HTTPS_PROXY", "HTTP_PROXY"):
        monkeypatch.setenv(name, f"{scheme}://{address}")


def _read(url):
    return netpolicy.safe_fetch(url)[2]


def test_a_page_is_read_through_a_proxy(net, authorities, monkeypatch):
    net.serve("site.example", 443, tls=authorities["Public CA"].server("site.example"))
    _through(monkeypatch, net.proxy())
    assert _read("https://site.example/x") == "hello"
    assert net.asked == ["CONNECT site.example:443 HTTP/1.1"]


def test_name_and_password_of_the_variable(net, authorities, monkeypatch):
    net.serve("site.example", 443, tls=authorities["Public CA"].server("site.example"))
    address = net.proxy(account="us er:p@ss")
    _through(monkeypatch, f"us%20er:p%40ss@{address}")
    assert _read("https://site.example/") == "hello"
    _through(monkeypatch, f"user:wrong@{address}")
    with pytest.raises(netpolicy.NotReached, match="did not accept the name and password") as wrong:
        _read("https://site.example/")
    assert "wrong" not in str(wrong.value).replace("did not", "")
    _through(monkeypatch, address)
    for url in ("https://site.example/", "http://site.example/"):
        with pytest.raises(netpolicy.NotReached, match="wants a sign-in"):
            _read(url)


def test_the_ways_of_a_sign_in_are_kept(net):
    with pytest.raises(tunnel.ProxySignIn) as wanted:
        tunnel.open_tunnel(routes.parse_proxy(net.proxy(account="a:b"), "system"), "site.example", 443, 5)
    assert wanted.value.methods == ("basic", "ntlm")


@pytest.mark.parametrize("account", ["", "user:secret"])
def test_a_socks_proxy_gets_the_name(net, authorities, monkeypatch, account):
    net.serve("site.example", 443, tls=authorities["Public CA"].server("site.example"))
    address = net.socks(account)
    _through(monkeypatch, f"{account}@{address}" if account else address, "socks5h")
    assert _read("https://site.example/") == "hello"
    assert net.asked == ["SOCKS site.example:443"]


def test_a_proxy_that_speaks_tls_itself(net, authorities, monkeypatch):
    net.serve("site.example", 443, body="x" * 300_000, tls=authorities["Public CA"].server("site.example"))
    address = net.proxy(tls=authorities["Firma CA"].server("localhost"))
    _through(monkeypatch, "localhost:" + address.split(":")[1], "https")
    assert len(_read("https://site.example/")) == 300_000


def _tls_proxy(authorities, serve, seen=lambda connection: connection):
    """The near end of ``tunnel._bridged`` to a TLS proxy that does *serve*(connection).
    *seen* may put itself around LocaLM's end of that connection."""
    import socket
    import threading
    listener = socket.create_server(("127.0.0.1", 0))
    context = authorities["Firma CA"].server("localhost")

    def run():
        raw, _ = listener.accept()
        listener.close()
        serve(context.wrap_socket(raw, server_side=True))
    threading.Thread(target=run, daemon=True).start()
    trusting = ssl.create_default_context(cadata=authorities["Firma CA"].pem)
    near = tunnel._bridged(seen(trusting.wrap_socket(
        socket.create_connection(listener.getsockname()), server_hostname="localhost")))
    near.settimeout(20)
    return near


def test_what_a_tls_proxy_sent_before_its_end_arrives(authorities):
    def serve(connection):
        connection.sendall(b"x" * 3_000_000)
        connection.close()
    near, got = _tls_proxy(authorities, serve), 0
    time.sleep(0.5)
    while part := near.recv(65536):
        got += len(part)
    assert got == 3_000_000


def test_a_tls_proxy_that_takes_nothing_any_more_is_given_up(authorities, monkeypatch):
    import threading
    monkeypatch.setattr(tunnel, "STALL_S", 0.5)
    release = threading.Event()
    near = _tls_proxy(authorities, lambda _connection: release.wait(20))
    near.settimeout(5)
    with pytest.raises(OSError) as ended:
        for _ in range(2000):
            near.sendall(b"z" * 65536)
    near.close()
    release.set()
    assert not isinstance(ended.value, TimeoutError)
    for _ in range(50):
        if not any(thread.name == "proxy-tls" for thread in threading.enumerate()):
            break
        time.sleep(0.1)
    assert not any(thread.name == "proxy-tls" for thread in threading.enumerate())


@pytest.mark.parametrize("kind, says", [
    ("https", "opened no encrypted connection, although its address begins with https://"),
    ("http", "broke off before the connection")])
def test_a_proxy_that_never_answers_ends_without_a_limit_of_the_caller(monkeypatch, kind, says):
    import socket
    import threading
    monkeypatch.setattr(tunnel, "HANDSHAKE_LIMIT_S" if kind == "https" else "STEP_LIMIT_S", 0.5)
    with socket.create_server(("127.0.0.1", 0)) as silent:
        way, said = Way(kind, "127.0.0.1", silent.getsockname()[1], source="environment"), []

        def ask():
            try:
                tunnel.open_tunnel(way, "site.example", 443, None)
            except tunnel.ProxyFault as exc:
                said.append(str(exc))
        asking = threading.Thread(target=ask, daemon=True)
        asking.start()
        asking.join(15)
    assert said and says in said[0]


def test_one_thread_alone_uses_the_connection_to_a_tls_proxy(authorities):
    import threading
    used = set()

    class Watched:
        def __init__(self, sock):
            self._sock = sock

        def __getattr__(self, name):
            used.add(threading.get_ident())
            return getattr(self._sock, name)

    def serve(connection):
        while part := connection.recv(65536):
            connection.sendall(part)
    near = _tls_proxy(authorities, serve, Watched)
    near.sendall(b"y" * 200_000)
    got = 0
    while got < 200_000:
        got += len(near.recv(65536))
    near.close()
    assert len(used) == 1 and threading.get_ident() not in used


def test_a_dead_proxy_is_named_and_not_gone_around(net, monkeypatch):
    net.looked_up["site.example"] = "93.184.216.34"
    dialled = []
    import socket

    def dial(at, *_a, **_k):
        dialled.append(at)
        raise ConnectionRefusedError("closed")
    monkeypatch.setattr(socket, "create_connection", dial)
    _through(monkeypatch, "127.0.0.1:9")
    with pytest.raises(netpolicy.NotReached, match="The proxy 127.0.0.1:9 .* does not answer"):
        _read("https://site.example/")
    assert dialled == [("127.0.0.1", 9)]


@pytest.mark.parametrize("answer, kind", [
    ("HTTP/1.1 403 no\r\nContent-Length: 4\r\n\r\nhtml", tunnel.ProxyRefused),
    ("HTTP/1.1 302 go\r\nLocation: https://elsewhere.example/\r\n\r\n", tunnel.ProxyRefused),
    ("HTTP/1.1 502 no\r\n\r\n", tunnel.HostNotReached), ("SSH-2.0-x\r\n\r\n", tunnel.ProxyFault),
    ("HTTP/1.1 200 ok\r\n" + "X: y\r\n" * 20_000, tunnel.ProxyFault), ("HTTP/1.1 200 ok\r\n", tunnel.ProxyFault)])
def test_an_answer_that_opens_nothing(net, answer, kind):
    with pytest.raises(kind) as said:
        tunnel.open_tunnel(routes.parse_proxy(net.proxy(answer=answer), "script"), "site.example", 443, 5)
    if kind is not tunnel.ProxyFault or "SSH" in answer:
        assert said.type is kind


@pytest.mark.parametrize("host", ["a.example HTTP/1.1", "a%0d%0ax", "a\r\nX: y", "", "a..b", "a/b", "ä.example"])
def test_only_a_host_name_goes_to_a_proxy(net, host):
    with pytest.raises(ValueError):
        tunnel.open_tunnel(routes.parse_proxy(net.proxy(), "system"), host, 443, 5)
    assert net.asked == []


# --------------------------------------------------------------------------- #
#  A server behind a proxy                                                    #
# --------------------------------------------------------------------------- #

def _refused(net, url, told=None):
    """The person's sentence for *url*, after nothing of a request reached a server."""
    with pytest.raises(netpolicy.NetworkPolicyError) as no:
        _read(url)
    assert net.requests == []
    if told is not None:
        assert netpolicy.told(no.value) == told
    return str(no.value)


def _plain(host):
    return f"LocaLM could not open {host} through the proxy."


@pytest.mark.parametrize("public_here", [False, True])
def test_a_strangers_name_that_leads_inside_gets_nothing(net, authorities, monkeypatch, public_here):
    net.serve("evil.example", 443, tls=authorities["Firma CA"].server("wiki.inside.example"))
    if public_here:
        net.looked_up["evil.example"] = "93.184.216.34"
    _through(monkeypatch, net.proxy())
    assert "certificate is for another name" in _refused(net, "https://evil.example/", _plain("evil.example"))


@pytest.mark.parametrize("public_here", [False, True])
def test_a_server_signed_by_the_company_is_not_opened(net, authorities, monkeypatch, public_here):
    net.serve("wiki.inside.example", 443, tls=authorities["Firma CA"].server("wiki.inside.example"))
    if public_here:
        net.looked_up["wiki.inside.example"] = "93.184.216.34"
    _through(monkeypatch, net.proxy())
    said = _refused(net, "https://wiki.inside.example/", _plain("wiki.inside.example"))
    assert "cannot tell whether wiki.inside.example is a server in your network" in said
    assert "Firma CA" in said


def test_a_proxy_that_opens_encrypted_connections(net, authorities, monkeypatch):
    for host in (*proof.FIXED_HOSTS, "site.example"):
        net.serve(host, 443, tls=authorities["Public CA"].server(host))
    _through(monkeypatch, net.proxy(opens=authorities["Firma CA"]))
    assert _read("https://site.example/") == "hello"
    assert [host for host, _ in net.requests] == ["site.example"]


def test_fixed_hosts_that_failed_once_are_asked_again_soon(net, authorities, monkeypatch):
    net.serve("site.example", 443, tls=authorities["Public CA"].server("site.example"))
    _through(monkeypatch, net.proxy(opens=authorities["Firma CA"]))
    _refused(net, "https://site.example/")
    for host in proof.FIXED_HOSTS:
        net.serve(host, 443, tls=authorities["Public CA"].server(host))
    now = proof.time.monotonic()
    monkeypatch.setattr(proof.time, "monotonic", lambda: now + proof._FAILED_KEPT_S + 1)
    assert _read("https://site.example/") == "hello"


def test_a_learnt_key_is_forgotten_after_its_time(net, authorities, monkeypatch):
    for host in (*proof.FIXED_HOSTS, "site.example"):
        net.serve(host, 443, tls=authorities["Public CA"].server(host))
    _through(monkeypatch, net.proxy(opens=authorities["Firma CA"]))
    assert _read("https://site.example/") == "hello"
    for host in proof.FIXED_HOSTS:
        del net.names[host, 443]
    now = proof.time.monotonic()
    monkeypatch.setattr(proof.time, "monotonic", lambda: now + proof.KEYS_KEPT_S + 1)
    for _ in range(2):
        with pytest.raises(netpolicy.ServerNotProven):
            _read("https://site.example/")


def test_only_fixed_hosts_teach_the_key_of_a_proxy(net, authorities, monkeypatch):
    net.serve("wiki.inside.example", 443, tls=authorities["Firma CA"].server("wiki.inside.example"))
    net.serve("mail.inside.example", 443, tls=authorities["Firma CA"].server("mail.inside.example"))
    for host in proof.FIXED_HOSTS:
        net.serve(host, 443, tls=authorities["Public CA"].server(host))
    _through(monkeypatch, net.proxy())
    for host in ("wiki.inside.example", "mail.inside.example", "wiki.inside.example"):
        _refused(net, f"https://{host}/", _plain(host))


def test_an_authority_nobody_here_trusts_is_named(net, authorities, monkeypatch):
    net.serve("site.example", 443, tls=authorities["Other CA"].server("site.example"))
    _through(monkeypatch, net.proxy())
    said = _refused(net, "https://site.example/", _plain("site.example"))
    assert "signed by 'Other CA', which this computer does not trust" in said
    net.looked_up["site.example"] = "93.184.216.34"
    for _ in range(2):
        assert _refused(net, "http://site.example/", _plain("site.example")) == said


def test_http_goes_over_https_at_the_same_name_first(net, authorities, monkeypatch):
    net.serve("site.example", 443, tls=authorities["Public CA"].server("site.example"))
    net.serve("site.example", 80, body="plain")
    _through(monkeypatch, net.proxy())
    assert _read("http://site.example/x") == "hello"
    assert ("site.example", "GET /x HTTP/1.1") in net.requests


def test_http_alone_is_not_asked_for_by_name(net, monkeypatch):
    net.serve("old.example", 80)
    _through(monkeypatch, net.proxy())
    assert "no encrypted version" in _refused(net, "http://old.example/", _plain("old.example"))
    monkeypatch.setattr(netpolicy, "_config", lambda: {"net_allow_private": True})
    assert "no encrypted version" in _refused(net, "http://old.example/")


def test_http_goes_to_the_address_looked_up_here(net, monkeypatch):
    net.looked_up["old.example"] = "93.184.216.34"
    net.serve("93.184.216.34", 80, body="old page")
    _through(monkeypatch, net.proxy())
    assert _read("http://old.example/") == "old page"
    assert net.asked[-1] == "CONNECT 93.184.216.34:80 HTTP/1.1"


def test_a_proxy_that_allows_no_plain_http_is_named(net, monkeypatch):
    net.looked_up["old.example"] = "93.184.216.34"
    _through(monkeypatch, net.proxy(answer="HTTP/1.1 403 no\r\nContent-Length: 0\r\n\r\n"))
    assert "does not allow 93.184.216.34 (answer 403)" in _refused(
        net, "http://old.example/", _plain("old.example"))


def test_search_words_that_reached_a_service_are_not_denied(net, authorities, monkeypatch):
    from localm.web_retrieval import services
    net.serve("search.example", 443, tls=authorities["Public CA"].server("search.example"), cut=True)
    _through(monkeypatch, net.proxy())
    with pytest.raises(netpolicy.NotReached) as broken:
        netpolicy.pinned_request("POST", "https://search.example/", json={"q": "words"}, timeout=5)
    assert broken.value.sent and net.requests == [("search.example", "POST / HTTP/1.1")]
    _through(monkeypatch, "127.0.0.1:9")
    with pytest.raises(netpolicy.NotReached) as silent:
        netpolicy.pinned_request("POST", "https://search.example/", json={"q": "words"}, timeout=5)
    assert not silent.value.sent
    exchange = services.Exchange.__new__(services.Exchange)
    for fault, sent in ((broken.value, True), (silent.value, False)):
        exchange.__dict__.update(finish_by=time.monotonic() + 9, cancelled=None, words_sent=False,
                                 _ipv4_only=False, _notify=lambda _url: None)
        def stopped(*_a, fault=fault, **_k):
            raise fault
        monkeypatch.setattr(netpolicy, "pinned_request", stopped)
        with pytest.raises(services.ServiceFailure):
            exchange.send("POST", "https://search.example/", words=True)
        assert exchange.words_sent is sent


@pytest.mark.parametrize("host", ["intranet", "nas.local", "a.svc", "wiki.firma.example", "x.home.arpa"])
def test_a_name_of_the_own_network_is_not_passed_on(net, authorities, monkeypatch, host):
    net.serve(host, 443, tls=authorities["Public CA"].server(host))
    _through(monkeypatch, net.proxy())
    _refused(net, f"https://{host}/", _plain(host))
    assert net.asked == []


@pytest.mark.parametrize("source", ["full name", "network"])
def test_the_names_of_the_network_this_computer_is_in_now(net, monkeypatch, source):
    import socket
    here = {"address": "192.168.1.5", "suffix": "home.example"}
    monkeypatch.setattr(system, "own_domains", OWN_DOMAINS)
    monkeypatch.delenv("USERDNSDOMAIN", raising=False)
    monkeypatch.setattr(system, "_full_name", ["", 0.0, ""])
    monkeypatch.setattr(system, "own_address", lambda: here["address"])
    monkeypatch.setattr(socket, "getfqdn", lambda *_a: "laptop." + here["suffix"] if source == "full name" else "laptop")
    for reader in ("_windows_domains", "_resolver_domains"):
        monkeypatch.setattr(system, reader, lambda: [here["suffix"]] if source == "network" else [])
    _through(monkeypatch, net.proxy())
    for suffix, address in (("home.example", "192.168.1.5"), ("office.example", "10.4.0.7")):
        here.update(suffix=suffix, address=address)
        assert "name of your own network" in _refused(net, f"https://wiki.{suffix}/")
        assert net.asked == []


@pytest.mark.parametrize("url", ["http://metadata.google.internal/", "https://metadata.tencentyun.com/",
                                 "http://169.254.169.254/", "http://0xa9fea9fe/", "http://168.63.129.16/"])
def test_the_secrets_of_a_cloud_stay_refused_with_the_own_network_open(net, monkeypatch, url):
    import localm.config
    monkeypatch.setattr(netpolicy, "_config", lambda: {"net_allow_private": True})
    real = localm.config.load_config_checked
    monkeypatch.setattr(localm.config, "load_config_checked",
                        lambda: ({**real()[0], "net_allow_private": True}, True))
    _through(monkeypatch, net.proxy())
    _refused(net, url)
    assert net.asked == []


def test_an_inner_address_known_here_is_refused_before_the_proxy(net, monkeypatch):
    net.looked_up["inside.example"] = "10.0.0.5"
    _through(monkeypatch, net.proxy())
    assert "10.0.0.5" in _refused(net, "https://inside.example/")
    assert net.asked == []


@pytest.mark.parametrize("case", ["closed", "plain", "tls"])
def test_a_model_reads_the_same_for_every_port_behind_the_proxy(net, authorities, monkeypatch, case):
    if case == "plain":
        net.serve("evil.example", 443)
    if case == "tls":
        net.serve("evil.example", 443, tls=authorities["Firma CA"].server("inside"))
    _through(monkeypatch, net.proxy())
    from localm.web_retrieval.errors import describe_failure
    with pytest.raises(netpolicy.NetworkPolicyError) as no:
        _read("https://evil.example/")
    assert describe_failure(no.value) == _plain("evil.example").rstrip(".")


def test_a_page_at_an_odd_port_is_not_asked_for(net, monkeypatch):
    _through(monkeypatch, net.proxy())
    _refused(net, "https://site.example:8443/", _plain("site.example"))
    assert net.asked == []


def test_each_hop_of_a_redirect_is_judged(net, authorities, monkeypatch):
    net.serve("site.example", 443, status="302 go", headers="Location: https://wiki.inside.example/\r\n",
              body="", tls=authorities["Public CA"].server("site.example"))
    net.serve("wiki.inside.example", 443, tls=authorities["Firma CA"].server("wiki.inside.example"))
    _through(monkeypatch, net.proxy())
    with pytest.raises(netpolicy.ServerNotProven):
        _read("https://site.example/")
    assert [host for host, _ in net.requests] == ["site.example"]


def test_a_vpn_address_needs_a_public_certificate(net, authorities, monkeypatch):
    import localm.netpolicy as policy
    import socket
    for host, ca in (("site.example", "Public CA"), ("wiki.inside.example", "Firma CA")):
        net.serve(host, 443, tls=authorities[ca].server(host))
        net.looked_up[host] = "198.18.0.7"
    real, now = socket.create_connection, {}
    monkeypatch.setattr(policy.socket, "create_connection",
                        lambda at, *a, **k: real(("127.0.0.1", net.names[now["host"], 443]), *a, **k)
                        if at[0] == "198.18.0.7" else real(at, *a, **k))
    now["host"] = "site.example"
    assert _read("https://site.example/") == "hello"
    net.requests.clear()
    now["host"] = "wiki.inside.example"
    _refused(net, "https://wiki.inside.example/")
    with pytest.raises(netpolicy.NetworkPolicyError):
        _read("http://site.example/")


def test_without_a_proxy_the_connection_is_the_pinned_one(monkeypatch):
    seen = []
    monkeypatch.setattr("socket.getaddrinfo", lambda *a, **k: [(2, 1, 6, "", ("93.184.216.34", 0))])
    monkeypatch.setattr("localm.netpin.pinned_session", lambda ips, **_k: seen.append(ips))
    netpolicy._session_for("https://example.com/")
    assert seen == [["93.184.216.34"]]


# --------------------------------------------------------------------------- #
#  LocaLM's own downloads and Hugging Face's library                          #
# --------------------------------------------------------------------------- #

def test_own_downloads_go_through_the_proxy(net, authorities, monkeypatch):
    from localm import http_ssl
    net.serve("site.example", 443, tls=authorities["Public CA"].server("site.example"))
    _through(monkeypatch, net.proxy())
    with http_ssl.verified_urlopen("https://site.example/", timeout=5) as answer:
        assert answer.read() == b"hello"
    _through(monkeypatch, "127.0.0.1:9")
    with pytest.raises(urllib.error.URLError, match="does not answer"):
        http_ssl.verified_urlopen("https://site.example/", timeout=5)


def test_own_downloads_and_hugging_face_name_an_authority_nobody_trusts(net, authorities, monkeypatch):
    from localm import http_ssl
    httpx2 = pytest.importorskip("httpx2")
    net.serve("site.example", 443, tls=authorities["Other CA"].server("site.example"))
    _through(monkeypatch, net.proxy())
    with pytest.raises(urllib.error.URLError, match="signed by 'Other CA'"):
        http_ssl.verified_urlopen("https://site.example/", timeout=5)
    with hub._client() as client, pytest.raises(httpx2.ProxyError, match="signed by 'Other CA'"):
        client.get("https://site.example/")


def test_a_proxy_on_the_network_opens_pages_and_own_downloads(net, authorities, monkeypatch):
    net.serve("site.example", 443, tls=authorities["Public CA"].server("site.example"))
    way = routes.parse_proxy(net.proxy(), "detected")
    monkeypatch.setattr(system, "detects", lambda: True)
    monkeypatch.setattr(system, "detected_ways", lambda *_a: [way])
    monkeypatch.setattr(routes, "_outside_reached", lambda: False)
    assert _read("https://site.example/") == "hello"
    hub.connect("site.example", 443, 5)[0].close()
    assert net.asked == ["CONNECT site.example:443 HTTP/1.1"] * 2


def test_a_proxy_on_the_network_takes_over_when_the_address_does_not_answer(net, authorities, monkeypatch):
    import socket
    net.looked_up["site.example"] = "93.184.216.34"
    net.serve("site.example", 443, tls=authorities["Public CA"].server("site.example"))
    way = routes.parse_proxy(net.proxy(), "detected")
    monkeypatch.setattr(system, "detects", lambda: True)
    monkeypatch.setattr(system, "detected_ways", lambda *_a: [way])
    monkeypatch.setattr(routes, "_outside_reached", lambda: False)
    real = socket.socket.connect

    def connect(self, at):
        if at[0] == "93.184.216.34":
            raise ConnectionRefusedError("closed")
        return real(self, at)
    monkeypatch.setattr(socket.socket, "connect", connect)
    assert _read("https://site.example/") == "hello"
    assert net.asked == ["CONNECT site.example:443 HTTP/1.1"]


def test_hugging_face_is_set_up_once_and_xet_follows_the_way(monkeypatch):
    hf = pytest.importorskip("huggingface_hub")
    made = []
    monkeypatch.setattr(hf, "set_client_factory", made.append)
    monkeypatch.setattr(hub, "_in_use", False)
    monkeypatch.setattr(hf.constants, "HF_HUB_DISABLE_XET", False)
    for source, off in (("script", True), ("environment", False)):
        monkeypatch.setattr(hub, "ways", lambda _url, s=source: [Way("http", "p", 1, source=s)])
        hub.use_ways()
        assert hf.constants.HF_HUB_DISABLE_XET is off
    assert made == [hub._client]
    monkeypatch.setattr(routes, "_detected", [True, time.monotonic() + 9, routes.own_address()])
    hub.use_ways()
    assert hf.constants.HF_HUB_DISABLE_XET is True


def test_hugging_face_goes_through_the_proxy_and_says_its_fault_at_once(net, authorities, monkeypatch):
    httpx2 = pytest.importorskip("httpx2")
    net.serve("site.example", 443, tls=authorities["Public CA"].server("site.example"))
    _through(monkeypatch, net.proxy())
    with hub._client() as client:
        assert client.get("https://site.example/").text == "hello"
        _through(monkeypatch, "127.0.0.1:9")
        with pytest.raises(httpx2.ProxyError, match="does not answer"):
            client.get("https://other.example/")


def test_hugging_face_offline_with_a_script_that_is_out_is_no_proxy_fault(script, monkeypatch):
    """The library uses its stored files after a connection error, not after a proxy error."""
    httpx2 = pytest.importorskip("httpx2")
    monkeypatch.setattr(hub.socket, "create_connection", lambda *_a, **_k: (_ for _ in ()).throw(OSError("offline")))
    with hub._client() as client, pytest.raises(httpx2.ConnectError, match="p.pac"):
        client.get("https://site.example/")


@pytest.mark.parametrize("source, finds", [("environment", True), ("script", False)])
def test_xet_is_used_only_where_it_finds_the_way(monkeypatch, source, finds):
    monkeypatch.setattr(hub, "ways", lambda _url: [Way("http", "p", 1, source=source)])
    assert hub._xet_finds_the_way() is finds


# --------------------------------------------------------------------------- #
#  The proxy script of Windows, evaluated by Windows                          #
# --------------------------------------------------------------------------- #

windows = pytest.mark.skipif(sys.platform != "win32", reason="WinHTTP is part of Windows")


@windows
@pytest.mark.parametrize("answer, expected", [
    ("PROXY p:1; HTTPS q:2; SOCKS s:3; DIRECT",
     [("http", "p:1"), ("https", "q:2"), ("socks4", "s:3"), ("direct", "")]),
    ("PROXY p", [("http", "p:80")]), ("DIRECT", [("direct", "")])])
def test_the_answer_of_a_script(net, answer, expected):
    found = system._windows_ways(("windows", net.script(answer), "", ""), "https", "example.com", 443)
    assert [(way.kind, way.label) for way in found] == expected


@windows
@pytest.mark.parametrize("text, how", [
    ("function FindProxyForURL(url, host) {", "is broken"), ("var a = 1;", "is broken"),
    ("function FindProxyForURL(url, host) { throw 'x'; }", "is broken"),
    ("<html>Sign in</html>", "is broken"), ("<html>Sign in</html> ", "is a web page and no script"),
    ("", "is empty"),
    (None, "cannot be reached")])
def test_a_script_windows_cannot_use_is_passed_by(net, monkeypatch, text, how):
    """Windows takes a web page for a script when its address ends in ``.pac``."""
    monkeypatch.setattr(system, "_out", {})
    address = "http://127.0.0.1:9/p.pac" if text is None else net.script(
        "", text=text, path="proxy" if "web page" in how else "p.pac")
    found = system._windows_ways(("windows", address, "", ""), "https", "example.com", 443)
    assert [way.direct for way in found] == [True] and how in found[0].note
    assert system._windows_ways(("windows", address, "q:2", ""), "https", "example.com", 443)[0].label == "q:2"


@windows
@pytest.mark.parametrize("answer", ["SOCKS5 s:1", "HELLO"])
def test_a_way_that_windows_does_not_hand_on_is_not_gone_around(net, answer):
    with pytest.raises(WayUnknown, match="names a way"):
        system._windows_ways(("windows", net.script(answer), "q:2", ""), "https", "example.com", 443)


@windows
def test_an_answer_that_comes_late_hurts_nobody(monkeypatch):
    """WinHTTP calls back after the wait for a script has ended. In a process of its own,
    which the callback can end."""
    import subprocess
    code = """
from tests._proxy_lab import Net
from localm.wayout import system
net = Net()
system.LIMIT_S = 1.0
for script in ("http://127.0.0.1:9/x.pac", net.script(None), "http://127.0.0.1:9/y.pac"):
    try:
        system._windows_script(script, "https://example.com/")
    except system.WayUnknown:
        pass
good = net.script("PROXY p:1")
for _ in range(40):
    assert system._windows_script(good, "https://example.com/")[0].label == "p:1"
print("through")
"""
    ran = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120,
                         creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    assert (ran.returncode, ran.stdout.strip()) == (0, "through"), ran.stderr[-2000:]
