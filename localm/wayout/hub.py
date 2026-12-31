# SPDX-License-Identifier: AGPL-3.0-or-later
"""Let Hugging Face's library leave this computer the way LocaLM does.

``use_ways()`` gives ``huggingface_hub`` a client whose connections are opened by
:mod:`localm.wayout`. The library's own client reads the proxy variables and the fixed
proxy of the Windows and macOS settings only.
"""

from __future__ import annotations

import socket
import sys
import threading
from typing import Any

from localm.wayout.routes import WayUnknown, detected, did_not_answer, ways
from localm.wayout.tunnel import ProxyFault, ProxySilent, open_tunnel

_lock = threading.Lock()
_in_use = False
_xet_off = False


def connect(host: str, port: int, timeout: float | None) -> socket.socket:
    """A socket to *host*:*port* by the first way that opens one, at last by a proxy found
    on the network. Raises ProxyFault or WayUnknown with a sentence for the person, and
    OSError for a direct way that failed."""
    scheme = "http" if port == 80 else "https"
    name = f"[{host}]" if ":" in host else host
    url = f"{scheme}://{name}:{port}/"
    failed: OSError | None = None

    def in_turn():
        yield from ways(url)
        yield from (way for way in detected(url) if not way.direct)

    for way in in_turn():
        try:
            if not way.direct:
                return open_tunnel(way, host, port, timeout)
            sock = socket.create_connection((host, port), timeout)
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            return sock
        except ProxySilent as exc:
            did_not_answer(way)
            failed = failed or exc
        except ProxyFault:
            raise
        except OSError as exc:
            failed = failed or exc
    raise failed or OSError(f"no way to {host}")


def _client() -> Any:
    import httpcore2
    import httpx2
    from httpcore2._backends.sync import SyncStream
    from huggingface_hub.utils._http import hf_request_event_hook

    from localm.wayout.proof import tls_context

    class Ways(httpcore2.NetworkBackend):
        def connect_tcp(self, host, port, timeout=None, local_address=None, socket_options=None):
            try:
                return SyncStream(connect(host, port, timeout))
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
    script and no settings of a Linux desktop."""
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
