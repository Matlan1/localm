# SPDX-License-Identifier: AGPL-3.0-or-later
"""How a browser on this computer gets the open-mode shell token.

Without an API key the page carries no token, only the number of a second port on
127.0.0.1 and a random value of this run. The page's script sends the value to that
port with a POST and gets the token back. A browser on another computer, also one
that came through a proxy in front of the main port, reaches its own 127.0.0.1
there and never this one. The main server has no route that gives the token out.

Another program on this computer can still ask, as it can read the page: the token
is not a boundary between programs of one computer (an API key is).
"""

from __future__ import annotations

import http.server
import logging
import secrets
import threading
import time
from typing import Callable, Optional
from urllib.parse import urlsplit

from localm.bindhost import is_loopback_host, is_loopback_name
from localm.netlisten import create_listen_socket

_log = logging.getLogger("localm.door")

#: Distances of the door's port from the main port, in the order they are tried.
PORT_OFFSETS = (20000, 10000)
#: Seconds one connection may take to send its request.
REQUEST_TIMEOUT = 5.0
_MAX_BODY = 200
#: Most bytes of a refused request that are read before the answer goes out.
_MAX_UNREAD = 64 * 1024


def door_ports(main_port: int) -> tuple[int, ...]:
    """The ports tried for the door of a server on *main_port*, before any free one.
    The same, in the same order, on every start."""
    return tuple(main_port + (n if main_port + n <= 65535 else -n) for n in PORT_OFFSETS)


def _origin_is_the_page(origin: str, main_port: int, scheme: str) -> bool:
    """True when *origin* is *scheme* (http or https) plus a loopback name plus
    *main_port*."""
    try:
        parts = urlsplit(origin)
        port = parts.port or (443 if scheme == "https" else 80)
    except ValueError:
        return False
    return (parts.scheme == scheme and port == main_port
            and is_loopback_name(parts.hostname or "")
            and not (parts.path or parts.query or parts.fragment or parts.username))


def _body_length(headers) -> Optional[int]:
    """The ``Content-Length`` of *headers*, None without one that is a readable number."""
    length = headers.get("Content-Length", "")
    try:
        return int(length) if length.isdecimal() else None
    except ValueError:
        return None


class LocalDoor:
    """The second port of a server on *main_port*, the port people see. *token*
    returns the shell token, or "" while the door has to stay shut. *scheme* is
    what the main port speaks, http or https; the door itself speaks http."""

    def __init__(self, main_port: int, token: Callable[[], str],
                 scheme: str = "http") -> None:
        self.main_port, self.scheme = main_port, scheme
        self.value = secrets.token_urlsafe(32)
        self.port: Optional[int] = None
        self._token = token
        self._server: Optional[http.server.ThreadingHTTPServer] = None
        self._lock = threading.Lock()
        self._closed = False

    def open(self) -> Optional[int]:
        """Listen, when not listening yet, and return the port. None when no port
        could be opened (logged once per call) or the door was closed."""
        with self._lock:
            if self.port is not None or self._closed:
                return self.port
            for wanted in (*door_ports(self.main_port), 0):
                try:
                    sock = create_listen_socket("127.0.0.1", wanted)
                except OSError as e:
                    _log.log(logging.DEBUG if wanted else logging.WARNING,
                             "the second local port could not be opened (%s: %s)",
                             wanted or "any port", e)
                    continue
                sock.setblocking(True)
                server = http.server.ThreadingHTTPServer(
                    ("127.0.0.1", 0), self._handler(), bind_and_activate=False)
                server.socket.close()
                server.socket = sock
                server.server_address = sock.getsockname()
                server.server_activate()
                threading.Thread(target=server.serve_forever, name="localm-door",
                                 daemon=True).start()
                self._server, self.port = server, sock.getsockname()[1]
                return self.port
            return None

    def close(self) -> None:
        """Stop listening for good."""
        with self._lock:
            self._closed, server, self._server = True, self._server, None
            self.port = None
        if server is not None:
            server.shutdown()
            server.server_close()

    def _handler(self):
        door = self

        class Handler(http.server.BaseHTTPRequestHandler):
            timeout = REQUEST_TIMEOUT
            server_version, sys_version = "localm", ""
            body_was_read = False

            def do_POST(self) -> None:
                token = door._answer(self)
                self.leave_nothing_unread()
                body = token.encode("ascii")
                self.send_response(200 if token else 403)
                if token:
                    self.send_header("Access-Control-Allow-Origin", self.headers["Origin"])
                    self.send_header("Vary", "Origin")
                self.send_header("Content-Type", "text/plain; charset=utf-8")
                self.send_header("X-Content-Type-Options", "nosniff")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def send_error(self, *args, **kw) -> None:
                self.leave_nothing_unread()
                super().send_error(*args, **kw)

            def handle(self) -> None:
                try:
                    super().handle()
                except ConnectionError as e:
                    _log.debug("door: the visitor left before the answer (%s)", type(e).__name__)

            def leave_nothing_unread(self) -> None:
                """Read the body the request announces, unless it was read or is longer than ``_MAX_UNREAD``
                bytes, for at most ``REQUEST_TIMEOUT`` seconds in all. An answer sent before that can be lost on
                Windows."""
                headers = getattr(self, "headers", None)
                left = _body_length(headers) if headers else None
                if self.body_was_read or left is None or left > _MAX_UNREAD:
                    return
                self.body_was_read = True
                ends = time.monotonic() + REQUEST_TIMEOUT
                try:
                    while left > 0 and (wait := ends - time.monotonic()) > 0:
                        self.connection.settimeout(wait)
                        got = len(self.rfile.read1(left))
                        left = left - got if got else 0
                except TimeoutError:
                    _log.debug("door: %d bytes of a refused request did not come", left)
                self.connection.settimeout(self.timeout)

            def log_message(self, format, *args) -> None:
                _log.debug("door: " + format, *args)

        return Handler

    def _answer(self, request) -> str:
        """The token for *request*, or "" when anything about it is wrong: its Host
        is not the door's own, its Origin not the page of the main port, its body
        not this run's value, or the door has to stay shut."""
        from localm.auth import ct_equal
        head = request.headers
        if head.get_all("Host") != [f"127.0.0.1:{self.port}"]:
            return ""
        origins = head.get_all("Origin") or []
        if len(origins) != 1 or not _origin_is_the_page(
                origins[0], self.main_port, self.scheme):
            return ""
        length = _body_length(head)
        if length is None or length > _MAX_BODY:
            return ""
        request.body_was_read = True
        sent = request.rfile.read(length).decode("latin-1")
        return self._token() if ct_equal(sent, self.value) else ""


def token_for(app) -> Callable[[], str]:
    """The *token* of :class:`LocalDoor` for *app*: its shell token while it is
    bound to loopback and neither has nor demands an API key, else ""."""
    def token() -> str:
        return (getattr(app.state, "shell_token", "") or "") if keyless_here(app) else ""
    return token


def keyless_here(app) -> bool:
    """True while *app* is bound to loopback, no API key exists (a named key alone
    counts as one) and none is demanded."""
    from localm import auth
    return (is_loopback_host(getattr(app.state, "bind_host", "127.0.0.1"))
            and not auth.any_key_configured() and not auth.require_auth_enabled())
