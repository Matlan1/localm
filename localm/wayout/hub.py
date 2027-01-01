# SPDX-License-Identifier: AGPL-3.0-or-later
"""Let Hugging Face's library leave this computer the way LocaLM does.

``use_ways()`` gives ``huggingface_hub`` a client whose connections are opened by
:mod:`localm.wayout`. The library's own client reads the proxy variables and the fixed
proxy of the Windows and macOS settings only.
"""

from __future__ import annotations

import socket
import ssl
import sys
import threading
from typing import Any

from localm.wayout.routes import (Way, WayUnknown, detected, did_not_answer, found_on_the_network,
                                  ways)
from localm.wayout.tunnel import ProxyFault, ProxySilent, open_tunnel

_lock = threading.Lock()
_in_use = False
_xet_off = False


class NotDirect(ProxyFault):
    """The direct way failed, and the script that should have named a proxy is out."""


def connect(host: str, port: int, timeout: float | None) -> tuple[socket.socket, Way]:
    """A socket to *host*:*port* by the first way that opens one, at last by a proxy found
    on the network, and that way. Raises ProxyFault or WayUnknown with a sentence for the
    person, and OSError for a direct way that failed."""
    scheme = "http" if port == 80 else "https"
    name = f"[{host}]" if ":" in host else host
    url = f"{scheme}://{name}:{port}/"
    failed: OSError | None = None
    note = ""

    def in_turn():
        yield from ways(url)
        yield from (way for way in detected(url) if not way.direct)

    for way in in_turn():
        try:
            if not way.direct:
                return open_tunnel(way, host, port, timeout), way
            sock = socket.create_connection((host, port), timeout)
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            return sock, way
        except ProxySilent as exc:
            did_not_answer(way)
            failed = failed or exc
        except ProxyFault:
            raise
        except OSError as exc:
            failed, note = failed or exc, note or way.note
    if note:
        raise NotDirect(f"{host} was not reached directly. {note}") from failed
    raise failed or OSError(f"no way to {host}")


def _client() -> Any:
    import httpcore2
    import httpx2
    from httpcore2._backends.sync import SyncStream
    from huggingface_hub import constants
    from huggingface_hub.utils._http import hf_request_event_hook

    from localm.wayout.proof import refused, tls_context

    class Tunnel(SyncStream):
        """The stream through a proxy, *way*, to *host*."""

        def __init__(self, sock, way, host):
            super().__init__(sock)
            self._way, self._host = way, host

        def start_tls(self, ssl_context, server_hostname=None, timeout=None):
            try:
                return super().start_tls(ssl_context, server_hostname, timeout)
            except httpcore2.ConnectError as exc:
                if not isinstance(exc.__cause__, ssl.SSLCertVerificationError):
                    raise
                raise httpcore2.ProxyError(refused(self._way, self._host, exc.__cause__)) from exc

    class Ways(httpcore2.NetworkBackend):
        def connect_tcp(self, host, port, timeout=None, local_address=None, socket_options=None):
            try:
                sock, way = connect(host, port, timeout)
                if way.source == "detected":
                    constants.HF_HUB_DISABLE_XET = True
                return SyncStream(sock) if way.direct else Tunnel(sock, way, host)
            except NotDirect as exc:
                raise httpcore2.ConnectError(str(exc)) from exc
            except (ProxyFault, WayUnknown) as exc:
                raise httpcore2.ProxyError(str(exc)) from exc
            except TimeoutError as exc:
                raise httpcore2.ConnectTimeout(str(exc)) from exc
            except OSError as exc:
                raise httpcore2.ConnectError(str(exc)) from exc

    class Transport(httpx2.HTTPTransport):
        def __init__(self):
            self._pool = httpcore2.ConnectionPool(
                ssl_context=tls_context(), network_backend=Ways(),
                max_connections=100, max_keepalive_connections=20, keepalive_expiry=5.0)

    return httpx2.Client(transport=Transport(), event_hooks={"request": [hf_request_event_hook]},
                         follow_redirects=True, timeout=None)


def _xet_finds_the_way() -> bool:
    """Whether Xet, the library's transfer program for large files, gets out by itself: it
    reads the proxy variables and the fixed proxy of the Windows and macOS settings, no
    script, no settings of a Linux desktop and no proxy found on the network."""
    if found_on_the_network():
        return False
    try:
        found = ways("https://huggingface.co/")
    except WayUnknown:
        return False
    return all(way.direct or way.source == "environment"
               or (way.source == "system" and sys.platform in ("win32", "darwin")) for way in found)


def use_ways() -> None:
    """Make every request of ``huggingface_hub`` in this process take LocaLM's way out.
    The client is set by the first call only, since setting it closes the one in use.
    Every call decides anew whether files may come through Xet; where it finds no way out
    they come over https."""
    global _in_use, _xet_off
    with _lock:
        from huggingface_hub import constants, set_client_factory
        if not _in_use:
            set_client_factory(_client)
            _xet_off, _in_use = bool(constants.HF_HUB_DISABLE_XET), True
        constants.HF_HUB_DISABLE_XET = _xet_off or not _xet_finds_the_way()
