# SPDX-License-Identifier: AGPL-3.0-or-later
"""DNS-pinning HTTP transport for the network policy.

Closes the SSRF DNS-rebinding TOCTOU. ``netpolicy.check_url`` resolves a hostname
and validates the resulting IP, but a plain ``requests.get`` re-resolves the
*same* hostname at connect time - so an attacker running authoritative DNS with
TTL 0 can answer a public address for the validation and an internal one
(127.0.0.1, 169.254.169.254, an RFC1918 service) for the actual connection.
Nothing in between is re-checked.

The host is resolved ONCE, every address it returns is validated, and the socket
is pinned to the validated addresses (dialled in order, the next one only when a
TCP connect fails) so there is no second lookup to poison. The original
hostname is still presented for TLS SNI, certificate matching and the ``Host``
header, so pinning is transparent to normal servers (virtual hosts and HTTPS keep
working).

Mechanism: a ``requests`` transport adapter whose connection pools override
``_new_conn`` to (1) preserve ``server_hostname`` (SNI + cert hostname) from the
real host before (2) repointing urllib3's ``_dns_host`` at the validated IP - the
attribute urllib3 hands to ``socket.create_connection``. The ``Host`` header is
set explicitly by the caller so virtual-host routing is unaffected. No new
dependency; no global ``socket`` monkeypatch, and the pin lives on the
per-request adapter rather than process-wide state, so it is thread-safe.
"""

from __future__ import annotations

import contextlib
import contextvars
import socket
import threading
import time
from typing import Any, Callable, Iterator, Optional, Sequence, TypeVar, Union

import requests
from requests.adapters import HTTPAdapter
from urllib3.connection import HTTPConnection, HTTPSConnection
from urllib3.connectionpool import HTTPConnectionPool, HTTPSConnectionPool
from urllib3.exceptions import ConnectTimeoutError, NewConnectionError
from urllib3.exceptions import SSLError as UrllibSSLError
from urllib3.poolmanager import PoolManager


#: All connect attempts to one host's addresses together take at most this
#: many times the connect timeout.
_CONNECT_BUDGET_FACTOR = 2


class ReadBudgetExceeded(requests.exceptions.Timeout):
    """A response body was still arriving when the total time allowed for the
    whole read ran out. *seconds* is that allowance, *url* the request URL."""

    def __init__(self, seconds: float, url: str = ""):
        super().__init__(f"read did not finish within {seconds:g}s")
        self.seconds = seconds
        self.url = url


class HeadLimit:
    """The time a response may take from the request sent to its headers read.
    *passed* turns True when it ran out; the connection is then shut down. On
    Windows a read under way then ends with the next byte or the socket
    timeout."""

    def __init__(self, seconds: float):
        self.seconds = seconds
        self.passed = False


_HEAD_LIMIT: contextvars.ContextVar[Optional[HeadLimit]] = contextvars.ContextVar("netpin_head_limit", default=None)


@contextlib.contextmanager
def head_limit(seconds: Optional[float]) -> Iterator[Optional[HeadLimit]]:
    """Within the block, each response of a pinned session in this thread has
    *seconds* to bring its headers. None sets no limit and yields None."""
    limit = None if seconds is None else HeadLimit(seconds)
    token = _HEAD_LIMIT.set(limit)
    try:
        yield limit
    finally:
        _HEAD_LIMIT.reset(token)


class HeadStalled(requests.exceptions.Timeout):
    """The response headers were still arriving after *seconds*."""

    def __init__(self, seconds: float, url: str = ""):
        super().__init__(f"the server did not finish its response headers within {seconds:g}s")
        self.url = url


def head_too_slow(seconds: float, window: Optional[float], total_timeout: Optional[float],
                  url: str) -> requests.exceptions.Timeout:
    """The error of a response head that took longer than *seconds*:
    ``ReadBudgetExceeded`` when the time left of a call with *total_timeout* was
    the bound, which is when *seconds* is less than the stall *window* or there
    is none, else ``HeadStalled``."""
    if total_timeout is not None and (window is None or seconds < window):
        return ReadBudgetExceeded(total_timeout, url)
    return HeadStalled(seconds, url)


class ReadStalled(requests.exceptions.Timeout):
    """A response body arrived too slowly: fewer than *least* bytes in *seconds*."""

    def __init__(self, least: int, seconds: float, url: str = ""):
        super().__init__(f"the server sent less than {least} bytes in {seconds:g}s")
        self.url = url


def _as_ip_tuple(pinned: Union[str, Sequence[str]]) -> tuple[str, ...]:
    if isinstance(pinned, str):
        return (pinned,)
    return tuple(pinned)


_Response = TypeVar("_Response")


def _read_head(sock: Optional[socket.socket], read: Callable[[], _Response]) -> _Response:
    """``read()``, the reading of a response head from *sock*, under the limit
    of ``head_limit`` when one is set."""
    limit = _HEAD_LIMIT.get()
    if limit is None or sock is None:
        return read()

    def end():
        limit.passed = True
        try:
            # The plain socket call: a TLS socket keeps its state for the reader.
            socket.socket.shutdown(sock, socket.SHUT_RDWR)
        except OSError:
            pass                           # the connection is gone already

    timer = threading.Timer(limit.seconds, end)
    timer.daemon = True
    timer.start()
    try:
        return read()
    finally:
        timer.cancel()


class _AddressFallbackMixin:
    """Connection whose socket dials each address of ``_localm_pinned_ips`` in
    order, moving to the next one only when the TCP connect itself fails
    (``NewConnectionError`` / ``ConnectTimeoutError``). No address is
    re-resolved. With no list set it dials ``_dns_host`` as urllib3 does.

    With a numeric connect timeout T, all attempts together take at most
    ``_CONNECT_BUDGET_FACTOR`` * T: each attempt gets T or the budget left,
    whichever is smaller, and no further address is tried once it is spent."""

    _localm_pinned_ips: tuple[str, ...] = ()

    def _new_conn(self):
        ips = self._localm_pinned_ips
        if not ips:
            return super()._new_conn()
        original = self.timeout
        finish_by = None
        if isinstance(original, (int, float)) and original > 0:
            finish_by = time.monotonic() + _CONNECT_BUDGET_FACTOR * original
        last_exc = None
        try:
            for ip in ips:
                if finish_by is not None:
                    left = finish_by - time.monotonic()
                    if left <= 0:
                        break
                    self.timeout = min(original, left)
                self._dns_host = ip
                try:
                    return super()._new_conn()
                except (NewConnectionError, ConnectTimeoutError) as exc:
                    last_exc = exc
        finally:
            self.timeout = original
        raise last_exc


class _RouteMixin(_AddressFallbackMixin):
    """Connection that dials its pinned addresses, or asks ``_localm_route`` for its
    socket. Where no address answers, ``_localm_otherwise()`` may name a route, or None.
    An https connection lets its route judge the server after the TLS handshake, before
    anything of a request is sent."""

    port: Any
    _localm_route: Any = None
    _localm_otherwise: Optional[Callable[[], Any]] = None

    def _new_conn(self):
        if self._localm_route is None:
            try:
                return super()._new_conn()
            except (NewConnectionError, ConnectTimeoutError):
                self._localm_route = self._localm_otherwise() if self._localm_otherwise else None
                if self._localm_route is None:
                    raise
        timeout = self.timeout if isinstance(self.timeout, (int, float)) else None
        return self._localm_route.open(self.port, timeout)


class _PinnedHTTPConnection(_RouteMixin, HTTPConnection):
    def getresponse(self):
        return _read_head(self.sock, super().getresponse)


class _PinnedHTTPSConnection(_RouteMixin, HTTPSConnection):
    def getresponse(self):
        return _read_head(self.sock, super().getresponse)

    def connect(self):
        try:
            super().connect()
        except (OSError, UrllibSSLError) as exc:
            if self._localm_route is not None:
                self._localm_route.distrusted(exc)
            raise
        if self._localm_route is None:
            return
        try:
            self._localm_route.judge(self.sock)
        except BaseException:
            self.close()
            raise


def _pool_ips(pool) -> tuple[str, ...]:
    if pool._pinned_ips:
        return pool._pinned_ips
    return (pool._pinned_ip,) if pool._pinned_ip else ()


class _PinnedHTTPConnectionPool(HTTPConnectionPool):
    """HTTP pool whose new connections dial fixed, pre-validated IPs: the
    first of ``_pinned_ips`` (or ``_pinned_ip`` when no list is set), then the
    others in order when a TCP connect fails."""

    ConnectionCls = _PinnedHTTPConnection
    _pinned_ip: str | None = None
    _pinned_ips: tuple[str, ...] = ()

    def _new_conn(self):
        conn = super()._new_conn()
        ips = _pool_ips(self)
        if ips:
            conn._dns_host = ips[0]   # the socket target; .host stays for the Host header via the caller
            conn._localm_pinned_ips = ips
        return conn


class _PinnedHTTPSConnectionPool(HTTPSConnectionPool):
    """HTTPS pool whose new connections dial fixed IPs (as
    ``_PinnedHTTPConnectionPool``) while presenting the real hostname for SNI +
    certificate validation."""

    ConnectionCls = _PinnedHTTPSConnection
    _pinned_ip: str | None = None
    _pinned_ips: tuple[str, ...] = ()

    def _new_conn(self):
        conn = super()._new_conn()
        ips = _pool_ips(self)
        if ips:
            # Capture the real hostname for SNI and cert matching before
            # repointing the socket at the pinned IP.
            if conn.server_hostname is None:
                conn.server_hostname = conn.host
            conn._dns_host = ips[0]
            conn._localm_pinned_ips = ips
        return conn


class _PinnedPoolManager(PoolManager):
    """PoolManager that stamps the pinned IPs onto every pool it creates."""

    def __init__(self, pinned_ip: Union[str, Sequence[str]], **kwargs):
        self._pinned_ips = _as_ip_tuple(pinned_ip)
        self._pinned_ip = self._pinned_ips[0]
        super().__init__(**kwargs)
        # Instance-local scheme->pool map so we do not mutate urllib3's global.
        self.pool_classes_by_scheme = {
            "http": _PinnedHTTPConnectionPool,
            "https": _PinnedHTTPSConnectionPool,
        }

    def _new_pool(self, scheme, host, port, request_context=None):
        pool = super()._new_pool(scheme, host, port, request_context=request_context)
        pool._pinned_ip = self._pinned_ip
        pool._pinned_ips = self._pinned_ips
        return pool


class PinnedIPAdapter(HTTPAdapter):
    """A ``requests`` transport adapter that forces every connection to
    pre-validated IP addresses (see the module docstring). *pinned_ip* is one
    address or a non-empty sequence dialled in order, the next one only when
    the TCP connect to the previous one fails. Raises ``ValueError`` for an
    empty sequence."""

    def __init__(self, pinned_ip: Union[str, Sequence[str]], *, context: Any = None,
                 otherwise: Optional[Callable[[], Any]] = None, **kwargs):
        self._pinned_ip = _as_ip_tuple(pinned_ip)
        self._context, self._otherwise = context, otherwise
        if not self._pinned_ip or not all(self._pinned_ip):
            raise ValueError("PinnedIPAdapter needs at least one address")
        super().__init__(**kwargs)

    def init_poolmanager(self, connections, maxsize, block=False, **pool_kwargs):
        if self._context is not None:
            pool_kwargs["ssl_context"] = self._context
        self.poolmanager = _PinnedPoolManager(
            self._pinned_ip,
            num_pools=connections,
            maxsize=maxsize,
            block=block,
            **pool_kwargs,
        )
        if self._otherwise is not None:
            otherwise = staticmethod(self._otherwise)
            self.poolmanager.pool_classes_by_scheme = {
                scheme: _with(pool, _localm_otherwise=otherwise)
                for scheme, pool in self.poolmanager.pool_classes_by_scheme.items()}


def _leave_redirect_body(resp: requests.Response, **_kwargs) -> None:
    """Response hook: a redirect gets an empty body and its connection is closed,
    without reading what the server sends after the headers. ``requests`` runs
    it before it reads the body to prepare the next request."""
    if resp.is_redirect:
        resp.close()
        resp._content, resp._content_consumed = b"", True


def _with(pool: type, **attributes: Any) -> type:
    """*pool* whose connections carry *attributes*."""
    connection = type(pool.ConnectionCls.__name__, (pool.ConnectionCls,), attributes)   # type: ignore[attr-defined]
    return type(pool.__name__, (pool,), {"ConnectionCls": connection})


class RoutedAdapter(HTTPAdapter):
    """A ``requests`` transport adapter whose connections come from *route*:
    ``route.open(port, timeout)`` returns a connected socket, ``route.judge(sock)`` raises
    when the server behind a finished TLS handshake is not to be used, and
    ``route.distrusted(exc)`` may raise its own error for a failed one. ``route.broke_off(exc)``
    may do so for a request that ended without an answer. *context* holds the certificates
    to trust."""

    def __init__(self, route: Any, context: Any):
        self._route, self._context = route, context
        super().__init__()

    def send(self, request, *args, **kwargs):
        try:
            return super().send(request, *args, **kwargs)
        except requests.ConnectionError as exc:
            self._route.broke_off(exc)
            raise

    def init_poolmanager(self, connections, maxsize, block=False, **pool_kwargs):
        manager = PoolManager(num_pools=connections, maxsize=maxsize, block=block,
                              ssl_context=self._context, **pool_kwargs)
        manager.pool_classes_by_scheme = {
            "http": _with(_PinnedHTTPConnectionPool, _localm_route=self._route),
            "https": _with(_PinnedHTTPSConnectionPool, _localm_route=self._route)}
        self.poolmanager = manager


def routed_session(route: Any, context: Any) -> requests.Session:
    """A ``requests.Session`` whose http(s) traffic goes the way *route* opens (see
    ``RoutedAdapter``). ``trust_env`` is off as in ``pinned_session``: *route* alone
    decides about proxies. The body of a redirect is not read."""
    session = requests.Session()
    session.trust_env = False
    session.hooks["response"].append(_leave_redirect_body)
    adapter = RoutedAdapter(route, context)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    return session


def pinned_session(pinned_ip: Union[str, Sequence[str]], *, context: Any = None,
                   otherwise: Optional[Callable[[], Any]] = None) -> requests.Session:
    """A ``requests.Session`` whose http(s) traffic is pinned to
    ``pinned_ip``: one address, or a non-empty sequence of pre-validated
    addresses of the same host dialled in order, the next one only when the
    TCP connect to the previous one fails.

    The caller owns the session lifetime (use it as a context manager, or close
    it after a streamed body is fully read) and must send the original hostname
    as the ``Host`` header so virtual-host routing survives the IP pin.
    The body of a redirect is not read: its ``content`` is empty.

    ``trust_env`` is disabled: with it on (the ``requests`` default), an
    HTTP_PROXY/HTTPS_PROXY environment variable routes the connection through
    that proxy instead of dialling the pinned IP at all - a plain-HTTP request
    through a proxy is forwarded via a *different* connection pool
    (``requests.adapters.HTTPAdapter.proxy_manager_for``, unaware of
    ``_pinned_ip``), so the pin above is bypassed entirely rather than merely
    weakened. The same flag also stops ``requests`` from auto-attaching
    ``.netrc`` credentials to a request the caller never asked to authenticate.

    *context* holds the certificates to trust, instead of the public list alone. When no
    address answers, *otherwise* is asked for a route (see ``RoutedAdapter``) or None.
    """
    session = requests.Session()
    session.trust_env = False
    session.hooks["response"].append(_leave_redirect_body)
    adapter = PinnedIPAdapter(pinned_ip, context=context, otherwise=otherwise)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    return session
