# SPDX-License-Identifier: AGPL-3.0-or-later
"""Open a connection to a host through one way of :mod:`localm.wayout.routes`.

``open_tunnel`` returns a socket that carries bytes to the host and port asked for: the
proxy was told the name with ``CONNECT`` or as a SOCKS address, and nothing was sent to
the host yet. Every failure is a :class:`ProxyFault` whose message is a sentence for the
person that names the proxy.
"""

from __future__ import annotations

import base64
import ipaddress
import re
import selectors
import socket
import ssl
import struct
import threading
from typing import Any, Optional

from localm.wayout.routes import Way

#: The longest head of an answer of a proxy.
HEAD_MOST = 64 * 1024
#: The longest wait for each step of a proxy when the caller sets no limit.
STEP_LIMIT_S = 30.0
#: The longest wait for the TLS handshake with a proxy.
HANDSHAKE_LIMIT_S = 10.0
#: How long a TLS proxy may take none of the bytes that wait for it.
STALL_S = 300.0

_NAME_RE = re.compile(r"[a-z0-9_-]+(\.[a-z0-9_-]+)*")

_FROM = {"environment": "from the environment variables",
         "system": "from the settings of this computer",
         "script": "from the proxy script of this computer",
         "detected": "found on this network"}


class ProxyFault(OSError):
    """The proxy did not open the tunnel. The message is a sentence for the person."""


class ProxySilent(ProxyFault):
    """No connection to the proxy itself."""


class ProxySignIn(ProxyFault):
    """The proxy wants a sign-in, or did not accept the one it got. *methods* are the names
    of what it offers, lower case (``basic``, ``ntlm``, ``negotiate``, ...)."""

    def __init__(self, message: str, methods: tuple = ()):
        super().__init__(message)
        self.methods = methods


class ProxyRefused(ProxyFault):
    """The proxy does not allow the host. *status* is its answer."""

    def __init__(self, message: str, status: int = 0):
        super().__init__(message)
        self.status = status


class HostNotReached(ProxyFault):
    """The proxy answered that it could not reach the host."""


def named(way: Way) -> str:
    """``The proxy host:port (from ...)``, the start of every sentence about *way*."""
    source = _FROM.get(way.source)
    return f"The proxy {way.label}" + (f" ({source})" if source else "")


def tunnel_host(host: str) -> str:
    """*host* as it may stand in a request to a proxy: a name of letters, digits, ``-``,
    ``_`` and dots, or an address, IPv6 in brackets. Raises ValueError for anything else."""
    text = host.lower().rstrip(".")
    try:
        address = ipaddress.ip_address(text.strip("[]"))
        return f"[{address}]" if address.version == 6 else str(address)
    except ValueError:
        pass
    if len(text) > 253 or not _NAME_RE.fullmatch(text):
        raise ValueError(f"{host!r} is not a host name")
    return text


def _read_head(sock: Any) -> bytes:
    """The head of the proxy's answer up to its empty line, byte by byte: what follows
    belongs to the tunnel."""
    head = bytearray()
    while not head.endswith(b"\r\n\r\n"):
        got = sock.recv(1)
        if not got:
            raise ValueError("the answer ended too early")
        head += got
        if len(head) > HEAD_MOST:
            raise ValueError("the answer has no end")
    return bytes(head)


def _exactly(sock: Any, count: int) -> bytes:
    data = b""
    while len(data) < count:
        got = sock.recv(count - len(data))
        if not got:
            raise ValueError("the connection ended")
        data += got
    return data


def _connect_answer(way: Way, host: str, head: bytes) -> None:
    """Return when *head* opens the tunnel, else raise what it says."""
    lines = head.decode("latin-1").split("\r\n")
    status = re.fullmatch(r"HTTP/1\.[01] (\d{3})(?: .*)?", lines[0])
    if status is None:
        raise ProxyFault(f"{named(way)} gave an answer that cannot be read.")
    code = int(status.group(1))
    if 200 <= code < 300:
        return
    if code == 407:
        methods = tuple(dict.fromkeys(
            line.partition(":")[2].strip().split(" ")[0].lower() for line in lines[1:]
            if line.lower().startswith("proxy-authenticate:")))
        said = ("did not accept the name and password." if way.user
                else "wants a sign-in.")
        raise ProxySignIn(f"{named(way)} {said}", methods)
    if code in (502, 503, 504):
        raise HostNotReached(f"{named(way)} could not reach {host} (answer {code}).")
    raise ProxyRefused(f"{named(way)} does not allow {host} (answer {code}).", code)


def _http_connect(sock: Any, way: Way, host: str, port: int) -> None:
    target = f"{host}:{port}"
    lines = [f"CONNECT {target} HTTP/1.1", f"Host: {target}", "User-Agent: LocaLM"]
    if way.user or way.password:
        pair = base64.b64encode(f"{way.user}:{way.password}".encode()).decode()
        lines.append(f"Proxy-Authorization: Basic {pair}")
    sock.sendall(("\r\n".join(lines) + "\r\n\r\n").encode("ascii"))
    _connect_answer(way, host, _read_head(sock))


_SOCKS5_SAYS = {2: "does not allow", 3: "could not reach", 4: "could not reach", 5: "could not reach",
                6: "could not reach"}


def _socks_address(host: str) -> bytes:
    """*host* as a SOCKS5 address: an IP address, or the name for the proxy to look up."""
    try:
        address = ipaddress.ip_address(host.strip("[]"))
        return (b"\x04" if address.version == 6 else b"\x01") + address.packed
    except ValueError:
        name = host.encode("ascii")
        return b"\x03" + bytes([len(name)]) + name


def _socks5(sock: Any, way: Way, host: str, port: int) -> None:
    offers = b"\x00\x02" if way.user else b"\x00"
    sock.sendall(b"\x05" + bytes([len(offers)]) + offers)
    version, chosen = _exactly(sock, 2)
    if version != 5:
        raise ProxyFault(f"{named(way)} gave an answer that cannot be read.")
    if chosen == 2 and way.user:
        user, password = way.user.encode()[:255], way.password.encode()[:255]
        sock.sendall(b"\x01" + bytes([len(user)]) + user + bytes([len(password)]) + password)
        if _exactly(sock, 2)[1]:
            raise ProxySignIn(f"{named(way)} did not accept the name and password.", ("basic",))
    elif chosen != 0:
        raise ProxySignIn(f"{named(way)} wants a sign-in.", ("basic",))
    sock.sendall(b"\x05\x01\x00" + _socks_address(host) + struct.pack(">H", port))
    _version, code, _reserved, kind = _exactly(sock, 4)
    if code:
        said = _SOCKS5_SAYS.get(code, "could not reach")
        kind_of = ProxyRefused if code == 2 else HostNotReached
        raise kind_of(f"{named(way)} {said} {host} (answer {code}).")
    length = {1: 4, 4: 16}.get(kind) or _exactly(sock, 1)[0]
    _exactly(sock, length + 2)


def _socks4(sock: Any, way: Way, host: str, port: int) -> None:
    """SOCKS4a: the name goes to the proxy behind an address that says so."""
    try:
        packed, name = ipaddress.IPv4Address(host).packed, b""
    except ValueError:
        packed, name = b"\x00\x00\x00\x01", host.strip("[]").encode("ascii") + b"\x00"
    sock.sendall(b"\x04\x01" + struct.pack(">H", port) + packed + way.user.encode() + b"\x00" + name)
    code = _exactly(sock, 8)[1]
    if code != 0x5A:
        raise HostNotReached(f"{named(way)} could not reach {host} (answer {code}).")


_SPEAK = {"http": _http_connect, "https": _http_connect, "socks5": _socks5, "socks4": _socks4}


def _bridged(outer: Any) -> socket.socket:
    """A plain socket whose bytes go through *outer*, the TLS connection to the proxy, so
    that the TLS of the server can run inside it. One thread passes the bytes on until
    either end closes; nothing else may touch *outer* then, as one TLS connection must not
    be used by two threads at a time."""
    near, far = socket.socketpair()
    threading.Thread(target=_pass_on, args=(outer, far), name="proxy-tls", daemon=True).start()
    return near


def _pass_on(tls: Any, plain: socket.socket) -> None:
    """Pass bytes between *tls* and *plain*, both ways, until one of them ends, and close
    both. What the proxy sent before its end still arrives."""
    waits = (ssl.SSLWantReadError, ssl.SSLWantWriteError, BlockingIOError)
    out = back = b""                           # read already, on the way to *tls* and to *plain*
    gone = False                               # the proxy has ended the connection
    try:
        tls.setblocking(False)
        plain.setblocking(False)
        with selectors.DefaultSelector() as ready:
            while back or not gone:
                moved = full = False           # *full*: *tls* takes no more bytes for now
                if not out and not gone:
                    try:
                        out = plain.recv(65536)
                        if not out:
                            break
                        moved = True
                    except waits:
                        pass
                if out:
                    try:
                        out = out[tls.send(out):]
                        moved = True
                    except ssl.SSLWantWriteError:
                        full = True
                    except waits:
                        pass
                if not back and not gone:
                    try:
                        back = tls.recv(65536)
                        moved, gone = True, not back
                        if gone:
                            out = b""
                    except waits:
                        pass
                if back:
                    try:
                        back = back[plain.send(back):]
                        moved = True
                    except waits:
                        pass
                if not moved:
                    _watch(ready, tls, bool(not gone and (not back or out and not full)), full)
                    _watch(ready, plain, bool(not out and not gone), bool(back))
                    if not ready.select(STALL_S if out else None):
                        break
    except (OSError, ValueError):
        pass                                   # one end is gone; both are closed below
    finally:
        plain.close()
        tls.close()


def _watch(ready: selectors.BaseSelector, sock: Any, read: bool, write: bool) -> None:
    """Let *ready* wait until *sock* can be read or written, as asked."""
    wanted = (selectors.EVENT_READ if read else 0) | (selectors.EVENT_WRITE if write else 0)
    if sock in ready.get_map():
        if wanted:
            ready.modify(sock, wanted)
        else:
            ready.unregister(sock)
    elif wanted:
        ready.register(sock, wanted)


def open_tunnel(way: Way, host: str, port: int, timeout: Optional[float]) -> Any:
    """A connected socket to *host*:*port* through *way*, which is a proxy. *timeout* holds
    for each step and stays on the socket; with None a step takes ``STEP_LIMIT_S`` at most.
    Raises ProxyFault, and ValueError for a *host* that is no host name."""
    host = tunnel_host(host)
    if not 0 < port < 65536:
        raise ValueError(f"{port} is not a port")
    step = STEP_LIMIT_S if timeout is None else timeout
    try:
        sock: Any = socket.create_connection((way.host, way.port), step)
    except OSError as exc:
        raise ProxySilent(f"{named(way)} does not answer.") from exc
    try:
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        if way.kind == "https":
            try:
                from localm.wayout.proof import tls_context
                sock.settimeout(min(step, HANDSHAKE_LIMIT_S))
                sock = tls_context().wrap_socket(sock, server_hostname=way.host)
                sock.settimeout(step)
            except ssl.SSLCertVerificationError as exc:
                raise ProxyFault(f"{named(way)} has a certificate that this computer does not "
                                 f"trust ({exc.verify_message}).") from exc
            except OSError as exc:
                raise ProxyFault(f"{named(way)} opened no encrypted connection, although its address "
                                 f"begins with https:// ({exc}).") from exc
        _SPEAK[way.kind](sock, way, host, port)
        if way.kind == "https":
            sock = _bridged(sock)
        sock.settimeout(timeout)
    except ProxyFault:
        sock.close()
        raise
    except (OSError, ValueError) as exc:
        sock.close()
        raise ProxyFault(f"{named(way)} broke off before the connection to {host} was open "
                         f"({exc}).") from exc
    except BaseException:
        sock.close()
        raise
    return sock
