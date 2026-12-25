# SPDX-License-Identifier: AGPL-3.0-or-later
"""The automated browser driven for real, against a recording origin.

tests/test_browser_netgate.py pins the DECISION. This pins that the decision is
actually applied by a real Chromium: a refused destination is one the origin
server never sees a request for, read off that server's own log rather than
inferred from the gate returning a reason.

The subresource case is the one that matters most. A browser fetches far more
than the caller asked for, so gating only the top-level navigation would leave
every image, script and fetch on a loaded page ungoverned.

Skipped unless the browser extra is installed, so this does not run in CI. Run
it locally with the extra present. What needs an installed Chrome or Edge is
skipped where there is none.
"""

from __future__ import annotations

import http.server
import threading
import time
from pathlib import Path

import pytest

pytest.importorskip("playwright", reason="the browser extra is not installed")

from localm.browser import session as bsession    # noqa: E402

pytestmark = pytest.mark.integration


@pytest.fixture
def cfg_home(tmp_path, monkeypatch):
    home = tmp_path / ".localm"
    monkeypatch.setenv("LOCALM_HOME", str(home))
    monkeypatch.delenv("LOCALM_NET_MODE", raising=False)
    monkeypatch.setattr(Path, "home", staticmethod(lambda: tmp_path))
    import localm.config as _cfg
    monkeypatch.setattr(_cfg, "HOME_DIR", home)
    monkeypatch.setattr(_cfg, "MODELS_DIR", home / "models")
    monkeypatch.setattr(_cfg, "CONFIG_FILE", home / "config.json")
    monkeypatch.setattr(_cfg, "REGISTRY_FILE", home / "registry.json")
    _cfg.ensure_dirs()
    return home


def _set(**values):
    from localm.config import load_config, save_config
    cfg = load_config()
    cfg.update(values)
    save_config(cfg)


#: A link covering the top-left corner, so a click at (50, 50) follows it.
_CORNER_LINK = (b"<a id=go href='%s' target='_blank' style='position:absolute;"
                b"left:0;top:0;width:300px;height:120px;background:#ccc'>go</a>")

#: Pages served by path. PORT is replaced with the origin's own port.
_PAGES = {
    "/opener": b"<html><body>" + _CORNER_LINK % b"/popup-page" + b"</body></html>",
    "/popup-page": (
        b"<html><body><div id=n>0</div><script>"
        b"let i=0;setInterval(()=>{document.getElementById('n').textContent=++i;"
        b"console.log('popup-alive '+i);},100);</script></body></html>"),
    "/scripted": (
        b"<html><body>scripted<script>"
        b"setTimeout(()=>window.open('/popup-page'),300);</script></body></html>"),
    "/closer": b"<html><body>" + _CORNER_LINK % b"/selfclose" + b"</body></html>",
    "/selfclose": (
        b"<html><body>closing<script>setTimeout(()=>window.close(),300);"
        b"</script></body></html>"),
    "/denied-opener": (
        b"<html><body>" + _CORNER_LINK % b"http://127.0.0.1:PORT/TARGET"
        + b"</body></html>"),
    "/typing": (
        b"<html><body><textarea id=t style='position:absolute;left:0;top:0;"
        b"width:300px;height:120px'></textarea><script>"
        b"document.getElementById('t').addEventListener('keydown',()=>{"
        b"const t=performance.now();while(performance.now()-t<25){}});"
        b"</script></body></html>"),
    "/blank-then-go": (
        b"<html><body><button id=b style='position:absolute;left:0;top:0;"
        b"width:300px;height:120px' onclick=\"const w=window.open('');"
        b"setTimeout(()=>{w.location='/popup-page';},500);\">go</button>"
        b"</body></html>"),
    "/login-form": (
        b"<html><body><form method=post action=/login><input name=u value=me>"
        b"<button id=b>in</button></form></body></html>"),
    "/late-link": (
        b"<html><body>waiting<script>setTimeout(()=>{document.body.innerHTML="
        b"\"<a id=late href='/popup-page' target='_blank'>late</a>\";},6000);"
        b"</script></body></html>"),
    "/stalled": (
        b"<html><body><img src='/slow.png'><script>"
        b"setTimeout(()=>window.open('/popup-page'),100);</script></body></html>"),
}

#: Worker test files by path, as (content type, text); set by the worker tests.
_WORKER_FILES: dict = {}

#: Redirect targets by path, set by a test.
_REDIRECTS: dict = {}

#: Seconds the origin takes to answer /slow.png.
_SLOW_SECONDS = 8


class _Recorder(http.server.BaseHTTPRequestHandler):
    seen: list = []

    def do_POST(self):                               # noqa: N802
        self.rfile.read(int(self.headers.get("Content-Length") or 0))
        if self.path == "/login":
            type(self).seen.append("POST /login")
            self.send_response(302)
            self.send_header("Location", "/home-after-login")
            self.send_header("Set-Cookie", "sid=abc; Path=/")
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        type(self).seen.append("POST " + self.path)
        self.send_error(405)

    def do_GET(self):                                # noqa: N802
        type(self).seen.append(self.path)
        if self.headers.get("Content-Type") or self.headers.get("Content-Length"):
            type(self).seen.append("a GET with a body's headers")
        port = self.server.server_address[1]
        # Redirect fixtures. Without a 3xx in the fixture's value space, no test
        # here can express a redirect bypass at all.
        hops = {
            "/redir-denied": "http://127.0.0.1:%d/TARGET" % port,
            "/chain-1":      "http://localhost:%d/chain-2" % port,
            "/chain-2":      "http://127.0.0.1:%d/TARGET" % port,
            "/redir-ok":     "http://localhost:%d/index.html" % port,
            **_REDIRECTS,
        }
        if self.path in hops:
            self.send_response(302)
            self.send_header("Location", hops[self.path])
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        if self.path.split("?")[0] in _WORKER_FILES:
            ctype, text = _WORKER_FILES[self.path.split("?")[0]]
            body = text.encode()
        elif self.path in _PAGES:
            body = _PAGES[self.path].replace(b"PORT", str(port).encode())
            ctype = "text/html"
        elif self.path == "/slow.png":
            time.sleep(_SLOW_SECONDS)
            body = b"\x89PNG\r\n\x1a\n"
            ctype = "image/png"
        elif self.path.endswith(".png"):
            body = b"\x89PNG\r\n\x1a\n"
            ctype = "image/png"
        elif self.path.startswith("/ws-page"):
            body = (b"<html><body>ws<script>try{new WebSocket("
                    b"'ws://127.0.0.1:%d/ws');}catch(e){}</script></body></html>"
                    % self.server.server_address[1])
            ctype = "text/html"
        else:
            body = (b"<html><body><h1>page</h1>"
                    b"<img src='http://127.0.0.1:%d/sub.png'>"
                    b"</body></html>" % self.server.server_address[1])
            ctype = "text/html"
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a):                       # quiet
        pass


@pytest.fixture
def origin():
    """A loopback origin that RECORDS every path it is asked for."""
    _Recorder.seen = []
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Recorder)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        yield srv
    finally:
        srv.shutdown()
        srv.server_close()


@pytest.fixture
def browser(cfg_home, monkeypatch):
    """``browser(...)``: a started session. The engine "window" is the bundled browser with a
    window; the full browser it starts is told to draw none."""
    made = []

    def _make(**kw):
        if kw.get("engine") == "window":
            kw.update(engine="bundled", headless=False)
            real = bsession.BrowserSession._launch_args
            monkeypatch.setattr(bsession.BrowserSession, "_launch_args",
                                lambda self: [*real(self), "--headless=new"])
        s = bsession.BrowserSession("test-live", **kw)
        s.start()
        made.append(s)
        return s
    yield _make
    for s in made:
        s.stop()


def test_an_allowed_origin_is_reached_and_the_server_sees_it(browser, origin):
    port = origin.server_address[1]
    _set(net_mode="allow", net_allow_private=True)
    b = browser()
    res = b.navigate("http://localhost:%d/index.html" % port)
    assert res["ok"] is True, res
    assert res["status"] == 200
    assert any(p.endswith("index.html") for p in _Recorder.seen), _Recorder.seen
    assert "page" in b.read_text()


def test_a_denied_host_is_never_contacted(browser, origin):
    port = origin.server_address[1]
    _set(net_mode="allow", net_allow_private=True, net_deny=["localhost"])
    b = browser()
    res = b.navigate("http://localhost:%d/index.html" % port)
    assert res["ok"] is False
    assert "deny list" in (res.get("refused") or ""), res
    assert _Recorder.seen == [], "the origin server saw a request it should not have"


def test_net_mode_off_stops_the_browser_entirely(browser, origin):
    port = origin.server_address[1]
    _set(net_mode="off")
    b = browser()
    res = b.navigate("http://localhost:%d/index.html" % port)
    assert res["ok"] is False
    assert "net_mode=off" in (res.get("refused") or ""), res
    assert _Recorder.seen == []


def test_a_subresource_on_a_denied_host_is_blocked_while_the_page_loads(
        browser, origin):
    """The page is served from localhost and pulls an image from 127.0.0.1.
    Both are loopback; only the image's host is denied."""
    port = origin.server_address[1]
    _set(net_mode="allow", net_allow_private=True, net_deny=["127.0.0.1"])
    b = browser()
    res = b.navigate("http://localhost:%d/index.html" % port)
    assert res["ok"] is True, res
    assert any(p.endswith("index.html") for p in _Recorder.seen)
    assert not any(p.endswith("sub.png") for p in _Recorder.seen), (
        "a subresource on a denied host reached the origin: %r" % (_Recorder.seen,))
    blocked = b.blocked_requests()
    assert any("sub.png" in x["url"] for x in blocked), blocked


def test_a_file_url_is_refused(browser, tmp_path):
    _set(net_mode="allow", net_allow_private=True)
    target = tmp_path / "secret.txt"
    target.write_text("TOPSECRET", encoding="utf-8")
    b = browser()
    res = b.navigate(target.as_uri())
    assert res["ok"] is False
    assert "not allowed" in (res.get("refused") or ""), res


def test_a_closed_session_leaves_no_profile_on_disk(browser, origin):
    """No-traces: the browser writes its profile to the OS temp dir while it
    runs, not into localm's data dir, and a clean stop() removes it.

    A HARD KILL of the process is a different case and is not covered: nothing
    runs to do the removal, so the temp profile survives until the OS clears it.
    """
    import glob
    import os
    import tempfile
    import time

    port = origin.server_address[1]
    _set(net_mode="allow", net_allow_private=True)
    root = tempfile.gettempdir()

    def snap():
        found = set()
        for pat in ("playwright*", "*chromium*", "scoped_dir*"):
            found |= set(glob.glob(os.path.join(root, pat)))
        return found

    before = snap()
    b = browser()
    assert b.navigate("http://localhost:%d/index.html" % port)["ok"] is True
    secret = "SECRET-NO-TRACES-7Q4M"
    b._call(lambda: b._page.evaluate(
        "(s) => { document.cookie = 'probe=' + s; localStorage.setItem('k', s); }",
        secret))
    written = b._call(lambda: b._page.evaluate(
        "() => document.cookie + '|' + localStorage.getItem('k')"))
    assert secret in written, "nothing was written, so the check below is vacuous"

    created = snap() - before
    assert created, "no profile directory was created, so nothing is being measured"

    b.stop()
    time.sleep(2.0)
    leftover = created & snap()
    assert not leftover, "a closed session left a profile behind: %r" % (sorted(leftover),)


def _ws_seen():
    return [p for p in _Recorder.seen if p.startswith("/ws")
            and not p.startswith("/ws-page")]


def test_a_websocket_to_a_denied_host_never_reaches_it(browser, origin):
    port = origin.server_address[1]
    _set(net_mode="allow", net_allow_private=True, net_deny=["127.0.0.1"])
    b = browser()
    assert b.navigate("http://localhost:%d/ws-page.html" % port)["ok"] is True
    blocked = _wait_until(lambda: [x for x in b.blocked_requests()
                                   if x["url"].startswith("ws")])
    assert _ws_seen() == [], (
        "a websocket reached its host: %r" % (_Recorder.seen,))
    assert blocked, b.blocked_requests()
    assert "deny list" in blocked[0]["reason"], blocked


def test_a_websocket_to_an_allowed_host_reaches_it(browser, origin):
    port = origin.server_address[1]
    _set(net_mode="allow", net_allow_private=True)
    b = browser()
    assert b.navigate("http://localhost:%d/ws-page.html" % port)["ok"] is True
    assert _wait_until(_ws_seen), _Recorder.seen
    url = "ws://127.0.0.1:%d/ws" % port
    assert _wait_until(lambda: url in b.allowed_requests()), b.allowed_requests()
    assert not [x for x in b.blocked_requests() if x["url"].startswith("ws")]


# --------------------------------------------------------------------------- #
#  Workers. No page event names their WebSockets, but they connect through the
#  session's proxy like everything else.
# --------------------------------------------------------------------------- #

class _ConnectCounter:
    """A raw TCP listener on loopback (IPv4 by default, ::1 when *ipv6*) that
    counts every connection accepted."""

    def __init__(self, ipv6: bool = False):
        import socket
        self.accepted = 0
        if ipv6:
            self._sock = socket.socket(socket.AF_INET6)
            self._sock.bind(("::1", 0))
        else:
            self._sock = socket.socket()
            self._sock.bind(("127.0.0.1", 0))
        self._sock.listen(16)
        self._sock.settimeout(0.2)
        self.port = self._sock.getsockname()[1]
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self):
        while not self._stop.is_set():
            try:
                conn, _ = self._sock.accept()
            except OSError:
                continue
            self.accepted += 1
            conn.close()

    def close(self):
        self._stop.set()
        self._thread.join(timeout=2)
        self._sock.close()


@pytest.fixture
def counter(request):
    c = _ConnectCounter(ipv6=getattr(request, "param", None) == "[::1]")
    try:
        yield c
    finally:
        c.close()


def _worker_page(kind: str, ws_url: str) -> None:
    """Serve /wk-page, which starts one *kind* of worker that opens a WebSocket
    to *ws_url* and then reports that it ran by a request for /ran?src=KIND."""
    opener = ("try { new WebSocket(%r); } catch (e) {} " % ws_url)
    if kind == "worker":
        page = "new Worker('/wk.js');"
        script = opener + "fetch('/ran?src=worker');"
    elif kind == "shared":
        page = ("const w = new SharedWorker('/wk.js'); "
                "w.port.onmessage = () => fetch('/ran?src=shared'); w.port.start();")
        script = opener + "onconnect = (e) => e.ports[0].postMessage('ran');"
    else:
        page = "navigator.serviceWorker.register('/wk.js');"
        script = ("self.addEventListener('install', (e) => { self.skipWaiting(); "
                  + opener + "fetch('/ran?src=sw'); });")
    _WORKER_FILES.clear()
    _WORKER_FILES["/wk-page"] = (
        "text/html", "<html><body>workers<script>" + page + "</script></body></html>")
    _WORKER_FILES["/wk.js"] = ("text/javascript", script)


def _wait_for(path_prefix: str, timeout: float = 15.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if any(p.startswith(path_prefix) for p in _Recorder.seen):
            return True
        time.sleep(0.1)
    return False


@pytest.mark.parametrize("kind", ["worker", "shared", "sw"])
@pytest.mark.parametrize("counter, host", [
    ("127.0.0.1", "127.0.0.1"), ("[::1]", "[::1]"),
], indirect=["counter"])
def test_a_worker_websocket_follows_the_rules(browser, origin, counter, kind, host):
    """A WebSocket opened from a dedicated worker, a SharedWorker or a service worker
    never connects to a denied host, and does once the host is allowed."""
    port = origin.server_address[1]
    _set(net_mode="allow", net_allow_private=True, net_deny=[host])
    _worker_page(kind, "ws://%s:%d/ws" % (host, counter.port))
    b = browser()
    page, place = "http://localhost:%d/wk-page" % port, "%s:%d" % (host, counter.port)
    assert b.navigate(page)["ok"] is True
    assert _wait_for("/ran?src=" + kind), (
        "the %s never ran, so nothing was measured: %r" % (kind, _Recorder.seen))
    assert _wait_until(lambda: any(place in x["url"] and "deny list" in x["reason"]
                                   for x in b.blocked_requests())), b.blocked_requests()
    assert counter.accepted == 0, (
        "a %s WebSocket connected to its host %d time(s)" % (kind, counter.accepted))
    b.stop()
    _set(net_deny=[])
    assert browser().navigate(page)["ok"] is True
    assert _wait_until(lambda: counter.accepted > 0), "the allowed host was not reached"


@pytest.fixture(params=["bundled", "window", "Google Chrome", "Microsoft Edge"])
def engine(request, monkeypatch):
    """The engine to start: the bundled browser, hidden or with a window, or the one
    installed browser the parameter names."""
    if request.param in ("bundled", "window"):
        return request.param
    from localm.browser import discovery
    found = [b for b in discovery.find_system_browsers() if b.name == request.param]
    if not found:
        pytest.skip("%s is not installed" % request.param)
    monkeypatch.setattr(discovery, "find_system_browsers", lambda **kw: found)
    return "system"


def test_nothing_gets_out_past_the_proxy(browser, counter, engine):
    """A page that does not use the proxy reaches nothing, however it names a host."""
    _set(net_mode="allow", net_allow_private=True)
    b = browser(engine=engine)
    urls = ["http://%s:%d/" % (host, counter.port) for host in ("127.0.0.1", "localhost")]

    async def without_the_proxy():
        context = await b._browser.new_context()
        page = await context.new_page()
        said = []
        for url in urls:
            try:
                await page.goto(url, timeout=10000)
                said.append("loaded")
            except Exception as exc:
                said.append(str(exc))
        await context.close()
        return said
    said = b._call(without_the_proxy)
    assert counter.accepted == 0 and all("ERR_NAME_NOT_RESOLVED" in x for x in said), said
    b.navigate(urls[0])
    assert counter.accepted > 0, "the same page does connect through the proxy"


@pytest.fixture
def full_browser(engine):
    """The engines that are a full browser with a profile folder."""
    if engine == "bundled":
        pytest.skip("this test is about a full browser")
    return engine


def test_a_full_browser_leaves_no_profile_folder_after_stop(
        browser, origin, full_browser):
    import glob
    import os
    import tempfile
    pattern = os.path.join(tempfile.gettempdir(), "localm-browser-*")
    before = set(glob.glob(pattern))
    _set(net_mode="allow", net_allow_private=True)
    b = browser(engine=full_browser)
    assert b.navigate("http://localhost:%d/index.html" % origin.server_address[1])["ok"]
    during = set(glob.glob(pattern)) - before
    assert len(during) == 1, during
    b.stop()
    assert not (set(glob.glob(pattern)) - before)


def test_a_shared_workers_request_follows_the_rules(browser, origin):
    port = origin.server_address[1]
    _set(net_mode="allow", net_allow_private=True, net_deny=["127.0.0.1"])
    _WORKER_FILES.clear()
    _WORKER_FILES["/wk-page"] = (
        "text/html",
        "<html><body>shared<script>const w = new SharedWorker('/wk.js'); "
        "w.port.onmessage = () => fetch('/ran?src=shared'); w.port.start();"
        "</script></body></html>")
    _WORKER_FILES["/wk.js"] = (
        "text/javascript",
        "onconnect = (e) => { Promise.allSettled([fetch('/shared-fetch'), "
        "fetch('http://127.0.0.1:%d/denied-fetch')])"
        ".finally(() => e.ports[0].postMessage('ran')); };" % port)
    b = browser()
    assert b.navigate("http://localhost:%d/wk-page" % port)["ok"] is True
    assert _wait_for("/ran?src=shared"), _Recorder.seen
    assert "/shared-fetch" in _Recorder.seen and "/denied-fetch" not in _Recorder.seen
    assert _wait_until(lambda: any("127.0.0.1:%d" % port in x["url"]
                                   for x in b.blocked_requests())), b.blocked_requests()


def test_a_dedicated_workers_request_is_listed(browser, origin):
    port = origin.server_address[1]
    _set(net_mode="allow", net_allow_private=True)
    _WORKER_FILES.clear()
    _WORKER_FILES["/wk-page"] = (
        "text/html", "<html><body>w<script>new Worker('/wk.js');</script></body></html>")
    _WORKER_FILES["/wk.js"] = (
        "text/javascript", "fetch('http://127.0.0.1:%d/worker-fetch');" % port)
    b = browser()
    assert b.navigate("http://localhost:%d/wk-page" % port)["ok"] is True
    assert _wait_for("/worker-fetch"), _Recorder.seen
    assert any(u.endswith("/worker-fetch") for u in b.allowed_requests())


class _DatagramCounter:
    """A UDP socket on 127.0.0.1 that counts every datagram it receives."""

    def __init__(self):
        import socket
        self.received = 0
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._sock.bind(("127.0.0.1", 0))
        self._sock.settimeout(0.2)
        self.port = self._sock.getsockname()[1]
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self):
        while not self._stop.is_set():
            try:
                self._sock.recvfrom(4096)
            except OSError:
                continue
            self.received += 1

    def close(self):
        self._stop.set()
        self._thread.join(timeout=2)
        self._sock.close()


@pytest.fixture
def datagrams():
    d = _DatagramCounter()
    try:
        yield d
    finally:
        d.close()


def _rtc_page(udp_port: int, tcp_port: int) -> None:
    """Serve /rtc-page: a peer connection with a STUN server, a TURN server over
    TCP and one over UDP, all given as IP literals, that then starts ICE checks
    toward a remote candidate on *udp_port*; it reports how far it got with
    /ran?step=N (4 = every call returned)."""
    script = (
        "var step = 0;"
        "setTimeout(() => fetch('/ran?step=' + step), 5000);"
        "(async () => {"
        " const NL = String.fromCharCode(13, 10);"
        " const cand = 'candidate:1 1 udp 2122260223 127.0.0.1 %(u)d typ host';"
        " const pc = new RTCPeerConnection({iceServers: ["
        "  {urls: 'stun:127.0.0.1:%(u)d'},"
        "  {urls: 'turn:127.0.0.1:%(t)d?transport=tcp', username: 'u', credential: 'p'},"
        "  {urls: 'turn:127.0.0.1:%(u)d?transport=udp', username: 'u', credential: 'p'}]});"
        " step = 1; pc.createDataChannel('x');"
        " await pc.setLocalDescription(await pc.createOffer()); step = 2;"
        " const remote = new RTCPeerConnection();"
        " await remote.setRemoteDescription(pc.localDescription);"
        " const ans = await remote.createAnswer();"
        " const sdp = ans.sdp.split(NL).filter(l => !l.startsWith('a=candidate'))"
        "  .join(NL).trim() + NL + 'a=' + cand + NL;"
        " await pc.setRemoteDescription({type: 'answer', sdp}); step = 3;"
        " await pc.addIceCandidate({candidate: cand, sdpMid: '0', sdpMLineIndex: 0});"
        " step = 4;"
        "})();") % {"u": udp_port, "t": tcp_port}
    _WORKER_FILES.clear()
    _WORKER_FILES["/rtc-page"] = (
        "text/html", "<html><body>rtc<script>" + script + "</script></body></html>")


@pytest.mark.parametrize("denied", [True, False])
def test_webrtc_sends_nothing_to_an_ip_literal(browser, origin, counter, datagrams, engine,
                                               denied):
    """A page's RTCPeerConnection sends no UDP datagram (STUN, TURN over UDP, ICE
    connectivity checks) to a host given as an IP literal, allowed or not. Its TCP
    connection (TURN over TCP) goes through the proxy and follows the rules."""
    port, place = origin.server_address[1], "127.0.0.1:%d" % counter.port
    _set(net_mode="allow", net_allow_private=True, net_deny=["127.0.0.1"] if denied else [])
    _rtc_page(datagrams.port, counter.port)
    b = browser(engine=engine)
    assert b.navigate("http://localhost:%d/rtc-page" % port)["ok"] is True
    assert _wait_for("/ran?step=4"), (
        "the peer connection calls did not all return, so nothing was "
        "measured: %r" % (_Recorder.seen,))
    time.sleep(1.5)
    assert datagrams.received == 0, (
        "WebRTC sent %d UDP datagram(s) to an IP literal" % datagrams.received)
    assert (counter.accepted == 0) is denied
    assert (place in b.allowed_requests()) is not denied
    assert (place in [x["url"] for x in b.blocked_requests()]) is denied


# --------------------------------------------------------------------------- #
#  Redirects. The browser follows these itself, and every hop needs a connection,
#  so every hop is decided.
# --------------------------------------------------------------------------- #

def test_a_redirect_to_a_denied_host_never_reaches_it(browser, origin):
    port = origin.server_address[1]
    _set(net_mode="allow", net_allow_private=True, net_deny=["127.0.0.1"])
    b = browser()
    res = b.navigate("http://localhost:%d/redir-denied" % port)
    assert res["ok"] is False, res
    assert "deny list" in (res.get("refused") or ""), res
    assert res.get("refused_url", "").endswith("/TARGET"), res
    assert "/TARGET" not in _Recorder.seen, (
        "the denied redirect target was fetched: %r" % (_Recorder.seen,))


def test_a_two_hop_redirect_chain_is_gated_at_every_hop(browser, origin):
    """One hop of checking is not enough: an allowed host can redirect to
    another allowed host that redirects to a denied one."""
    port = origin.server_address[1]
    _set(net_mode="allow", net_allow_private=True, net_deny=["127.0.0.1"])
    b = browser()
    res = b.navigate("http://localhost:%d/chain-1" % port)
    assert res["ok"] is False, res
    assert "deny list" in (res.get("refused") or ""), res
    assert "/chain-2" in _Recorder.seen, "the allowed middle hop should be followed"
    assert "/TARGET" not in _Recorder.seen, (
        "the denied end of the chain was fetched: %r" % (_Recorder.seen,))


def test_an_allowed_redirect_still_follows(browser, origin):
    """The control. Without it, 'the target was never fetched' is equally
    consistent with having broken redirects altogether."""
    port = origin.server_address[1]
    _set(net_mode="allow", net_allow_private=True)
    b = browser()
    res = b.navigate("http://localhost:%d/redir-ok" % port)
    assert res["ok"] is True, res
    assert "/index.html" in _Recorder.seen, _Recorder.seen
    assert "page" in b.read_text()


def test_a_decision_that_fails_refuses_the_request(browser, origin, monkeypatch):
    port, real = origin.server_address[1], bsession.netgate._policy
    _set(net_mode="allow", net_allow_private=True)

    def broken(url):
        if "127.0.0.1" in url:
            raise RuntimeError("exploded")
        return real(url)
    monkeypatch.setattr(bsession.netgate, "_policy", broken)
    b = browser()
    assert b.navigate("http://localhost:%d/index.html" % port)["ok"] is True
    assert _wait_until(lambda: any(
        x["url"].endswith("/sub.png") and "could not be evaluated" in x["reason"]
        for x in b.blocked_requests())), b.blocked_requests()
    assert "/sub.png" not in _Recorder.seen


# --------------------------------------------------------------------------- #
#  Windows a page opens. The session keeps exactly one page: a window a click
#  opened replaces the page, any other window is closed and the refusal
#  recorded, and a shown window that closes itself leaves a blank page behind.
# --------------------------------------------------------------------------- #

def _pages(b):
    """The URLs of every open page, and the URL of the page being driven."""
    async def snap():
        return [p.url for p in b._ctx.pages], b._page.url
    return b._call(snap)


def _wait_until(predicate, timeout=10.0):
    deadline = time.monotonic() + timeout
    while True:
        value = predicate()
        if value or time.monotonic() >= deadline:
            return value
        time.sleep(0.1)


def test_a_window_opened_by_a_click_replaces_the_page(browser, origin):
    port = origin.server_address[1]
    _set(net_mode="allow", net_allow_private=True)
    frames = []
    b = browser(on_frame=lambda data: frames.append(time.monotonic()))
    assert b.navigate("http://localhost:%d/opener" % port)["ok"] is True
    target = "http://localhost:%d/popup-page" % port
    res = b.click_coords(50, 50)
    assert res["ok"] is True, res
    _wait_until(lambda: _pages(b) == ([target], target))
    switched = time.monotonic()
    time.sleep(1.5)
    urls, driven = _pages(b)
    assert urls == [target], "open pages after the click: %r" % (urls,)
    assert driven == target
    assert any("popup-alive" in m["text"] for m in b.console_messages()), (
        "the console of the page now shown is not being recorded")
    assert any(t > switched for t in frames), (
        "no live-view frame arrived from the page now shown")
    assert any(m["type"] == "localm" and target in m["text"]
               for m in b.console_messages()), b.console_messages()


def test_a_window_opened_without_a_click_is_closed(browser, origin):
    port = origin.server_address[1]
    _set(net_mode="allow", net_allow_private=True)
    b = browser()
    start = "http://localhost:%d/scripted" % port
    assert b.navigate(start)["ok"] is True

    def refused():
        return [x for x in b.blocked_requests()
                if x["url"].endswith("/popup-page")]
    _wait_until(lambda: refused() and len(_pages(b)[0]) == 1)
    urls, driven = _pages(b)
    assert urls == [start], "open pages: %r" % (urls,)
    assert driven == start
    assert refused(), "the closed window was not recorded: %r" % (b.blocked_requests(),)
    assert "click" in refused()[0]["reason"], refused()


def test_a_scripted_window_that_does_not_load_is_recorded_by_its_address(
        browser, origin, monkeypatch):
    import socket
    probe = socket.socket()
    probe.bind(("127.0.0.1", 0))
    dead_port = probe.getsockname()[1]
    probe.close()
    target = "http://127.0.0.1:%d/popup-target" % dead_port
    monkeypatch.setitem(_PAGES, "/scripted-dead", (
        b"<html><body>scripted<script>setTimeout(()=>window.open('"
        + target.encode() + b"'),300);</script></body></html>"))
    port = origin.server_address[1]
    _set(net_mode="allow", net_allow_private=True)
    b = browser()
    start = "http://localhost:%d/scripted-dead" % port
    assert b.navigate(start)["ok"] is True

    def refused():
        return [x for x in b.blocked_requests() if x["url"] == target]
    _wait_until(lambda: refused() and len(_pages(b)[0]) == 1)
    urls, _driven = _pages(b)
    assert urls == [start], "open pages: %r" % (urls,)
    assert refused(), (
        "the closed window was not recorded by its address: %r" % (b.blocked_requests(),))
    assert "did not load" in refused()[0]["reason"], refused()


def test_a_shown_window_that_closes_itself_leaves_a_working_page(browser, origin):
    port = origin.server_address[1]
    _set(net_mode="allow", net_allow_private=True)
    b = browser()
    assert b.navigate("http://localhost:%d/closer" % port)["ok"] is True
    assert b.click_coords(50, 50)["ok"] is True
    _wait_until(lambda: "/selfclose" in _Recorder.seen)
    _wait_until(lambda: _pages(b) == (["about:blank"], "about:blank"))
    urls, driven = _pages(b)
    assert urls == ["about:blank"], "open pages: %r" % (urls,)
    assert driven == "about:blank"
    res = b.navigate("http://localhost:%d/index.html" % port)
    assert res["ok"] is True, res
    assert any(m["type"] == "localm" and "closed itself" in m["text"]
               for m in b.console_messages()), b.console_messages()


def test_a_clicked_window_that_does_not_load_is_closed(browser, origin):
    port = origin.server_address[1]
    _set(net_mode="allow", net_allow_private=True, net_deny=["127.0.0.1"])
    b = browser()
    start = "http://localhost:%d/denied-opener" % port
    assert b.navigate(start)["ok"] is True
    assert b.click_coords(50, 50)["ok"] is True
    _wait_until(lambda: any(x["url"].endswith("/TARGET")
                            for x in b.blocked_requests())
                and any("did not load" in x["reason"]
                        for x in b.blocked_requests())
                and len(_pages(b)[0]) == 1)
    urls, driven = _pages(b)
    assert urls == [start], "open pages: %r" % (urls,)
    assert driven == start
    assert "/TARGET" not in _Recorder.seen
    assert any(x["url"].endswith("/TARGET") and "deny list" in x["reason"]
               for x in b.blocked_requests()), b.blocked_requests()
    assert any("did not load" in x["reason"] for x in b.blocked_requests()), (
        b.blocked_requests())


def test_typing_stops_when_the_call_gives_up(browser, origin):
    """On a page whose key handler is slow, typing stops within a few
    characters of type_text reporting that it timed out."""
    port = origin.server_address[1]
    _set(net_mode="allow", net_allow_private=True)
    b = browser()
    assert b.navigate("http://localhost:%d/typing" % port)["ok"] is True
    assert b.click_coords(50, 50)["ok"] is True

    def typed():
        return b._call(lambda: b._page.eval_on_selector(
            "#t", "e => e.value.length"))
    res = b.type_text("a" * 2000, timeout_ms=1000)
    after = typed()
    time.sleep(2.0)
    later = typed()
    assert later - after <= 32, (
        "%d characters kept landing after type_text reported failure"
        % (later - after))
    assert after > 0, "nothing was typed, so the check above is vacuous"
    assert res["ok"] is False, res
    assert "typing" in res["error"], res


def test_a_clicked_blank_window_is_shown_once_its_opener_sends_it_on(
        browser, origin):
    port = origin.server_address[1]
    _set(net_mode="allow", net_allow_private=True)
    b = browser()
    assert b.navigate("http://localhost:%d/blank-then-go" % port)["ok"] is True
    target = "http://localhost:%d/popup-page" % port
    assert b.click_coords(50, 50)["ok"] is True
    _wait_until(lambda: _pages(b) == ([target], target))
    urls, driven = _pages(b)
    assert urls == [target], "open pages: %r" % (urls,)
    assert driven == target


def test_a_window_from_a_selector_click_that_waited_is_shown(browser, origin):
    port = origin.server_address[1]
    _set(net_mode="allow", net_allow_private=True)
    b = browser()
    assert b.navigate("http://localhost:%d/late-link" % port)["ok"] is True
    target = "http://localhost:%d/popup-page" % port
    res = b.click("#late")
    assert res["ok"] is True, res
    _wait_until(lambda: _pages(b) == ([target], target))
    urls, driven = _pages(b)
    assert urls == [target], "open pages: %r" % (urls,)
    assert driven == target
    assert not any("without a click" in x["reason"] for x in b.blocked_requests())


def test_a_navigation_timeout_is_not_reported_as_a_refused_window(
        browser, origin):
    port = origin.server_address[1]
    _set(net_mode="allow", net_allow_private=True)
    b = browser()
    res = b.navigate("http://localhost:%d/stalled" % port, timeout_ms=3000)
    _wait_until(lambda: any(x["url"].endswith("/popup-page")
                            for x in b.blocked_requests()))
    assert any(x["url"].endswith("/popup-page") for x in b.blocked_requests()), (
        "the window the page opened was not refused, so this checks nothing")
    assert res["ok"] is False, res
    assert res["refused"] is None, (
        "a navigation timeout was reported as a refusal: %r" % (res,))


def test_an_address_that_changes_after_the_check_is_refused_with_its_reason(
        browser, origin, monkeypatch):
    """The name is public while the URL is decided and leads to this computer when the
    connection is."""
    import socket
    real, answers = socket.getaddrinfo, ["93.184.215.14"]

    def answer(host, *args, **kw):
        if host in ("changes.test", b"changes.test"):
            return real(answers.pop() if answers else "127.0.0.1", *args, **kw)
        return real(host, *args, **kw)
    _set(net_mode="allow")
    b = browser()
    monkeypatch.setattr(socket, "getaddrinfo", answer)
    res = b.navigate("http://changes.test:%d/index.html" % origin.server_address[1])
    assert res["ok"] is False
    assert "non-public address 127.0.0.1" in (res["refused"] or ""), res
    assert _Recorder.seen == []


@pytest.mark.parametrize("host", ["127.0.0.1", "%31%32%37.0.0.1", "127.0.0.1%2e", "0x7f.0x.0x.1",
                                  "127.0.0.1.\xad"])
def test_a_redirect_to_this_computer_is_refused_however_it_is_written(
        browser, origin, monkeypatch, host):
    """The first page has a public name; only its connection leads to the test's server."""
    from localm.browser import netgate
    port, real = origin.server_address[1], netgate.addresses
    monkeypatch.setattr(netgate, "addresses", lambda name, **kw: (
        (["127.0.0.1"], None) if name == "site.test" else real(name, **kw)))
    monkeypatch.setitem(_REDIRECTS, "/to-this-computer", f"http://{host}:{port}/index.html")
    _set(net_mode="allow")
    res = browser().navigate(f"http://site.test:{port}/to-this-computer")
    assert res["ok"] is False
    assert res["refused"] or "ERR_INVALID_REDIRECT" in res["error"], res
    assert _Recorder.seen == ["/to-this-computer"]


def test_a_form_is_sent_once_and_the_next_page_is_fetched(browser, origin):
    port = origin.server_address[1]
    _set(net_mode="allow", net_allow_private=True)
    b = browser()
    assert b.navigate("http://localhost:%d/login-form" % port)["ok"] is True
    b.click("#b")
    assert _wait_for("/home-after-login"), _Recorder.seen
    assert [p for p in _Recorder.seen if p.startswith("POST")] == ["POST /login"]
    assert "a GET with a body's headers" not in _Recorder.seen


def test_a_first_visit_opens_about_as_many_connections_as_a_browser(browser):
    """Forty pictures of a site the session has not visited yet."""
    lock, now, pictures = threading.Lock(), {"open": 0, "most": 0}, []

    class Site(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def setup(self):
            with lock:
                now["open"] += 1
                now["most"] = max(now["most"], now["open"])
            super().setup()

        def finish(self):
            super().finish()
            with lock:
                now["open"] -= 1

        def do_GET(self):                            # noqa: N802
            page = self.path == "/"
            if self.path.endswith(".png"):
                pictures.append(self.path)
            body = b"<body>" + b"".join(b"<img src=/%d.png>" % i for i in range(40))
            body = body if page else b"x" * 4000
            self.send_response(200)
            self.send_header("Content-Type", "text/html" if page else "image/png")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a):
            pass
    site = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Site)
    threading.Thread(target=site.serve_forever, daemon=True).start()
    _set(net_mode="allow", net_allow_private=True)
    try:
        assert browser().navigate(f"http://localhost:{site.server_address[1]}/")["ok"] is True
    finally:
        site.shutdown()
        site.server_close()
    assert len(set(pictures)) == 40
    assert now["most"] <= 20


# --------------------------------------------------------------------------- #
#  Two sites in one session are as separate as in an ordinary Chromium.
# --------------------------------------------------------------------------- #

class _Site:
    """A server on *host* that answers with ``app(handler, path, body)`` and records
    ``(method, path, headers, size of the body)``."""

    def __init__(self, host, app):
        seen = self.seen = []

        class Handler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def answer(self):
                body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
                seen.append((self.command, self.path, self.headers, len(body)))
                app(self, self.path, body)
            do_GET = do_POST = do_PUT = do_OPTIONS = answer     # noqa: N815

            def out(self, body=b"", ctype="text/html", status=200, headers=()):
                self.send_response(status)
                for name, value in (("Content-Type", ctype), *headers,
                                    ("Content-Length", str(len(body)))):
                    self.send_header(name, value)
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *a):
                pass
        self.server = http.server.ThreadingHTTPServer((host, 0), Handler)
        self.server.daemon_threads = True
        self.base = "http://%s:%d" % (host, self.server.server_address[1])
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def last(self, path):
        return next((x for x in reversed(self.seen) if x[1].startswith(path)), None)


@pytest.fixture
def site():
    made = []

    def make(host, app):
        made.append(_Site(host, app))
        return made[-1]
    yield make
    for one in made:
        one.server.shutdown()
        one.server.server_close()


def _js(b, script):
    return b._call(lambda: b._page.evaluate(script))


def _fetch(url, options="{credentials: 'include'}"):
    return ("fetch('%s', %s).then(async r => 'READ ' + await r.text())"
            ".catch(e => 'refused')" % (url, options))


@pytest.fixture
def two_sites(browser, site, engine):
    """``(session, bank, evil)``: signed in at *bank*, with a page of *evil* open."""
    def bank_app(h, path, body):
        if path == "/login":
            h.out(b"in", headers=[("Set-Cookie", "lax=L; Path=/; SameSite=Lax"),
                                  ("Set-Cookie", "strict=S; Path=/; SameSite=Strict")])
        else:
            h.out(b"SECRET", ctype="text/plain")
    bank = site("127.0.0.2", bank_app)

    def evil_app(h, path, body):
        if path.startswith("/to/"):
            h.out(status=302, headers=[("Location", bank.base + path[3:])])
        else:
            h.out(b"evil")
    evil = site("127.0.0.1", evil_app)
    _set(net_mode="allow", net_allow_private=True)
    b = browser(engine=engine)
    assert b.navigate(bank.base + "/login")["ok"] and b.navigate(evil.base + "/")["ok"]
    return b, bank, evil


def test_a_page_cannot_read_what_another_site_answers(two_sites):
    b, bank, _evil = two_sites
    assert _js(b, _fetch(bank.base + "/account")) == "refused"
    assert _js(b, _fetch("/to/account?via")) == "refused"
    framed = _js(b, """new Promise(done => {
        const f = document.createElement('iframe');
        f.src = '/to/account?frame';
        f.onload = () => {
            try { done('READ ' + f.contentDocument.body.innerText); }
            catch (e) { done('refused'); }
        };
        document.body.append(f);
    })""")
    assert framed == "refused"
    for path in ("/account", "/account?via", "/account?frame"):
        assert bank.last(path), "%s never arrived, so nothing was measured" % path
        assert not bank.last(path)[2].get("Cookie"), "signed in at a foreign page's request"


def test_a_page_cannot_change_anything_at_another_site_without_its_consent(two_sites):
    b, bank, _evil = two_sites
    bank.seen.clear()
    assert _js(b, _fetch(bank.base + "/put", "{method: 'PUT', body: 'x'}")) == "refused"
    assert [x[0] for x in bank.seen] == ["OPTIONS"]


def test_a_sign_in_header_does_not_follow_a_redirect_to_another_site(two_sites):
    b, bank, _evil = two_sites
    _js(b, _fetch("/to/auth", "{headers: {Authorization: 'Bearer TOKEN'}}"))
    assert bank.last("/auth"), "the request never arrived, so nothing was measured"
    assert not [x for x in bank.seen if x[2].get("Authorization")]


def test_a_page_reached_through_a_redirect_has_its_own_address(two_sites):
    b, bank, evil = two_sites
    res = b.navigate(evil.base + "/to/account?page")
    assert res["ok"] and res["url"] == bank.base + "/account?page"
    assert _js(b, "location.origin") == bank.base
    assert "lax=L" in bank.last("/account?page")[2]["Cookie"]


def test_a_large_upload_and_a_password_page_arrive_whole(browser, site, engine):
    def app(h, path, body):
        if path == "/locked":
            h.out(b"please sign in", status=401,
                  headers=[("WWW-Authenticate", 'Basic realm="x"')])
        else:
            h.out(b"start")
    one = site("127.0.0.1", app)
    _set(net_mode="allow", net_allow_private=True)
    b = browser(engine=engine)
    assert b.navigate(one.base + "/")["ok"]
    _js(b, _fetch("/up", "{method: 'POST', body: new Uint8Array(20000000)}"))
    assert one.last("/up")[3] == 20_000_000
    res = b.navigate(one.base + "/locked", timeout_ms=10000)
    assert (res["ok"], res.get("status")) == (True, 401), res
    assert "please sign in" in b.read_text()


# --------------------------------------------------------------------------- #
#  Rules that change while a page is open, and what cannot be reached.
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("rule", [
    {"net_deny": ["127.0.0.2"]}, {"net_mode": "off"},
    {"browser_custom_domain_rules": True, "browser_deny": ["127.0.0.2"]}])
def test_a_new_rule_ends_a_running_download_with_an_error(browser, site, rule):
    def endless(h, path, body):
        h.send_response(200)
        h.send_header("Access-Control-Allow-Origin", "*")
        h.send_header("Content-Length", "1000000000")
        h.end_headers()
        try:
            while True:
                h.wfile.write(b"x" * 1000)
                time.sleep(0.02)
        except OSError:
            pass
    page, other = site("127.0.0.1", lambda h, p, b: h.out(b"page")), site("127.0.0.2", endless)
    _set(net_mode="allow", net_allow_private=True)
    b = browser()
    assert b.navigate(page.base + "/")["ok"]
    _js(b, "window.end = 'running'; fetch('%s/big').then(r => r.blob())"
           ".then(() => window.end = 'whole').catch(() => window.end = 'error'); 1" % other.base)
    assert _wait_until(lambda: other.last("/big"))
    _set(**rule)
    assert _wait_until(lambda: _js(b, "window.end") != "running")
    assert _js(b, "window.end") == "error"
    refused = [x for x in b.blocked_requests() if x["url"] == other.base + "/big"]
    assert len(refused) == 1 and other.base + "/big" not in b.allowed_requests(), refused


def test_nothing_of_a_site_refused_now_is_shown_from_the_cache(browser, site):
    page = site("127.0.0.1", lambda h, p, b: h.out(
        b"<script src='%s/a.js'></script>" % other.base.encode()))
    other = site("127.0.0.2", lambda h, p, b: h.out(
        b"window.loaded = 1", ctype="text/javascript",
        headers=[("Cache-Control", "max-age=3600")]))
    _set(net_mode="allow", net_allow_private=True)
    b = browser()
    for _ in range(2):
        assert b.navigate(page.base + "/")["ok"]
        assert _js(b, "window.loaded") == 1
    assert len(other.seen) == 1, "the script was not kept, so this checks nothing"
    _set(net_deny=["127.0.0.2"])
    assert b.navigate(page.base + "/")["ok"]
    assert _js(b, "window.loaded") is None
    _set(net_deny=[])
    assert b.navigate(page.base + "/")["ok"]
    assert _js(b, "window.loaded") == 1


@pytest.mark.parametrize("still_open", [True, False])
def test_a_site_refused_now_is_not_shown_from_its_own_store(browser, site, engine, still_open):
    """Its service worker answers every request with a page it stored. *still_open*: a
    connection to it is open when the rule comes."""
    def app(h, path, body):
        end = () if still_open else [("Connection", "close")]
        if path == "/sw.js":
            h.out(b"self.addEventListener('install', e => { self.skipWaiting();"
                  b" e.waitUntil(caches.open('a').then(c => c.addAll(['/stored']))); });"
                  b"self.addEventListener('activate', e => e.waitUntil(clients.claim()));"
                  b"self.addEventListener('fetch', e => e.respondWith(caches.match('/stored')));",
                  ctype="text/javascript", headers=end)
        else:
            h.out(b"STORED PAGE" if path == "/stored" else
                  b"<script>navigator.serviceWorker.register('/sw.js')</script>first",
                  headers=end)
    stored = site("127.0.0.1", app)
    address = stored.base.replace("127.0.0.1", "localhost")
    page = site("127.0.0.2", lambda h, p, b: h.out(b"<a href='%s/x'>go</a>" % address.encode()))
    _set(net_mode="allow", net_allow_private=True)
    b = browser(engine=engine)
    assert b.navigate(address + "/")["ok"]
    assert _wait_until(lambda: b.navigate(address + "/again")["ok"]
                       and "STORED PAGE" in b.read_text()), "its worker never answered"
    assert b.navigate(page.base + "/")["ok"]
    if not still_open:
        assert _wait_until(lambda: "localhost" not in [host for host, *_ in
                                                       b._proxy._live.values()])
    _set(net_deny=["localhost"])
    b._call(b._proxy.look)
    b.click("a")
    assert _wait_until(lambda: address + "/x" in [x["url"] for x in b.blocked_requests()])
    assert "STORED PAGE" not in b.read_text()


def test_a_rule_does_not_wait_for_a_page_that_hangs(browser, site):
    page = site("127.0.0.1", lambda h, p, b: h.out(b"page"))
    _set(net_mode="allow", net_allow_private=True)
    b = browser()
    assert b.navigate(page.base + "/")["ok"]
    _js(b, "setTimeout(() => { const t = Date.now(); while (Date.now() - t < 15000); }, 100); 1")
    time.sleep(0.5)
    _set(net_deny=["127.0.0.9"])
    start = time.monotonic()
    b._call(b._proxy.look)
    assert time.monotonic() - start < bsession._CACHE_SECONDS + 3
    assert _wait_until(lambda: not b._tasks, timeout=30), "what was stored was never removed"


def test_what_cannot_be_reached_is_named(browser, site, monkeypatch):
    import socket
    real = socket.getaddrinfo

    def answer(host, *args, **kw):
        if host in ("nowhere.test", b"nowhere.test"):
            raise socket.gaierror(socket.EAI_NONAME, "unknown")
        return real(host, *args, **kw)
    monkeypatch.setattr(socket, "getaddrinfo", answer)
    one = site("127.0.0.1", lambda h, p, b: h.out(
        status=302, headers=[("Location", "http://nowhere.test/x")]))
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        free = probe.getsockname()[1]
    _set(net_mode="allow", net_allow_private=True)
    b = browser()
    for url, says in ((one.base + "/", "The address nowhere.test was not found."),
                      ("http://nowhere.test/", "The address nowhere.test was not found."),
                      ("http://127.0.0.1:%d/" % free, "127.0.0.1 did not answer.")):
        res = b.navigate(url)
        assert (res["ok"], res["refused"], res["error"]) == (False, None, says)


def test_a_session_starts_while_another_one_stops(browser, site, engine):
    one = site("127.0.0.1", lambda h, p, b: h.out(b"page"))
    _set(net_mode="allow", net_allow_private=True)
    first = browser(engine=engine)
    assert first.navigate(one.base + "/")["ok"]
    stopping = threading.Thread(target=first.stop)
    stopping.start()
    second = browser(engine=engine)
    assert second.navigate(one.base + "/")["ok"]
    stopping.join()
    assert second.navigate(one.base + "/again")["ok"]


def test_a_full_browser_asks_for_nothing_by_itself(browser, site, full_browser):
    """A page with a form to fill in is open for a while."""
    one = site("127.0.0.1", lambda h, p, b: h.out(
        b"<form><input name=email><input name=cc-number autocomplete=cc-number>"
        b"<input type=password name=p></form>"))
    _set(net_mode="allow", net_allow_private=True, net_allow=["127.0.0.1"])
    b = browser(engine=full_browser)
    assert b.navigate(one.base + "/")["ok"]
    b.fill("input[name=email]", "someone@example.com")
    time.sleep(10)
    elsewhere = [u for u in [*b.allowed_requests(), *(x["url"] for x in b.blocked_requests())]
                 if one.base.partition("://")[2] not in u]
    assert elsewhere == []


def _open_websocket(h, path, body):
    """Accept a WebSocket and keep it open until the other side ends it."""
    import base64
    import hashlib
    if "Sec-WebSocket-Key" not in h.headers:
        h.out(b"page")
        return
    key = h.headers["Sec-WebSocket-Key"] + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"
    accept = base64.b64encode(hashlib.sha1(key.encode()).digest()).decode()
    h.wfile.write(("HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\n"
                   "Connection: Upgrade\r\nSec-WebSocket-Accept: %s\r\n\r\n" % accept).encode())
    h.wfile.write(b"\x81\x05hello")
    h.close_connection = True
    try:
        while h.rfile.read(1):
            pass
    except OSError:
        pass


def test_a_new_rule_ends_an_open_websocket(browser, site):
    page = site("127.0.0.1", _open_websocket)
    other = site("127.0.0.2", _open_websocket)
    url = other.base.replace("http", "ws") + "/chat"
    _set(net_mode="allow", net_allow_private=True)
    b = browser()
    assert b.navigate(page.base + "/")["ok"]
    _js(b, "window.said = []; const w = new WebSocket('%s');"
           "w.onmessage = e => said.push(e.data); w.onclose = () => said.push('closed'); 1" % url)
    assert _wait_until(lambda: _js(b, "said.join()") == "hello")
    assert url in b.allowed_requests()
    _set(net_deny=["127.0.0.2"])
    assert _wait_until(lambda: _js(b, "said.join()") == "hello,closed"), _js(b, "said.join()")
    assert [x["url"] for x in b.blocked_requests()] == [url]
    assert url not in b.allowed_requests()


def test_a_websocket_of_a_page_that_was_left_is_no_longer_under_way(browser, site):
    page = site("127.0.0.1", _open_websocket)
    _set(net_mode="allow", net_allow_private=True)
    b = browser()
    assert b.navigate(page.base + "/")["ok"]
    _js(b, "window.said = []; new WebSocket('%s').onmessage = e => said.push(e.data); 1"
        % (page.base.replace("http", "ws") + "/chat"))
    assert _wait_until(lambda: _js(b, "said.join()") == "hello")
    assert b.navigate(page.base + "/next")["ok"]
    assert _wait_until(lambda: not b._listing._open), list(b._listing._open.values())


def test_many_refused_and_many_allowed_files_of_one_page_each_stand_in_their_list(
        browser, site):
    allowed = site("127.0.0.2", lambda h, p, b: h.out(b"x", ctype="image/png"))
    denied = site("127.0.0.3", lambda h, p, b: h.out(b"x", ctype="image/png"))
    urls = [[one.base + "/%d.png" % i for i in range(60)] for one in (allowed, denied)]
    page = site("127.0.0.1", lambda h, p, b: h.out("".join(
        "<img src='%s'><img src='%s'>" % pair for pair in zip(*urls, strict=True)).encode()))
    _set(net_mode="allow", net_allow_private=True, net_deny=["127.0.0.3"])
    b = browser()
    assert b.navigate(page.base + "/")["ok"]
    time.sleep(1.5)
    assert sorted(b.allowed_requests()) == sorted([page.base + "/", *urls[0]])
    assert sorted(x["url"] for x in b.blocked_requests()) == sorted(urls[1])
    assert denied.seen == []


def test_a_browser_that_is_given_no_proxy_does_not_start(browser, engine, monkeypatch):
    from localm.browser import launch_errors
    from playwright.async_api import Browser
    real = Browser.new_context

    async def without_the_proxy(self, **kw):
        kw.pop("proxy")
        return await real(self, **kw)
    monkeypatch.setattr(Browser, "new_context", without_the_proxy)
    with pytest.raises(bsession.BrowserUnavailableError) as caught:
        browser(engine=engine)
    assert str(caught.value) in (launch_errors.OTHER_WAY_BUNDLED, launch_errors.OTHER_WAY_SYSTEM)


def test_nothing_gets_out_once_the_proxy_has_ended(browser, counter, engine):
    _set(net_mode="allow", net_allow_private=True)
    b = browser(engine=engine)
    b._call(b._proxy.close)
    assert b.navigate("http://127.0.0.1:%d/" % counter.port, timeout_ms=10000)["ok"] is False
    assert counter.accepted == 0


def test_saving_the_settings_again_and_again_disturbs_nothing(browser, site):
    page = site("127.0.0.1", lambda h, p, b: h.out(b"ok"))
    _set(net_mode="allow", net_allow_private=True)
    b = browser()
    assert b.navigate(page.base + "/")["ok"]
    _js(b, "window.sent = 0; window.broken = 0; (async () => { while (!window.enough) {"
           " try { await fetch('/up', {method: 'POST', body: 'y'.repeat(200000)}); sent++; }"
           " catch (e) { broken++; } } })(); 1")
    end, saves = time.monotonic() + 3, 0
    while time.monotonic() < end:
        _set(chat_web_max_lookups=1 + saves % 90)
        saves += 1
    before = _js(b, "window.sent")
    assert before > 0, "nothing was sent while the settings were saved"
    assert _wait_until(lambda: _js(b, "window.sent") > before), "nothing goes out any more"
    assert _js(b, "window.enough = true, window.broken") == 0
    assert saves > 10 and b.blocked_requests() == []


def test_a_killed_browser_leaves_no_page_text_on_the_disk(browser, site, full_browser):
    import os
    psutil = pytest.importorskip("psutil")
    marks = {b"UNIQUE-PAGE-TEXT": [], b"/unique-address": []}
    page = site("127.0.0.1", lambda h, p, b: h.out(
        b"UNIQUE-PAGE-TEXT" * 4000, headers=[("Cache-Control", "max-age=3600")]))
    _set(net_mode="allow", net_allow_private=True)
    b = browser(engine=full_browser)
    for i in range(3):
        assert b.navigate(page.base + "/unique-address%d" % i)["ok"]
    time.sleep(3)
    for process in psutil.Process().children(recursive=True):
        try:
            if any(b._profile_dir in part for part in process.cmdline()):
                process.kill()
        except psutil.Error:
            pass
    time.sleep(1)
    read = 0
    for root, _dirs, files in os.walk(b._profile_dir):
        for name in files:
            path = Path(root, name)
            if not path.is_file():
                continue
            data = path.read_bytes()
            read += 1
            for mark, found in marks.items():
                if mark in data:
                    found.append(name)
    assert read > 10, "the profile folder is empty, so this checks nothing"
    assert marks == {b"UNIQUE-PAGE-TEXT": [], b"/unique-address": []}
