# SPDX-License-Identifier: AGPL-3.0-or-later
"""Name look-ups of an automated browser's driver, answered by LocaLM.

The playwright driver fetches every request of a session and would look the host
up itself, after ``netgate`` has decided the URL. ``Lookups`` is a small server on
127.0.0.1 that the driver asks instead (``driver_lookup.cjs``, loaded into the
driver's node process): ``netgate.addresses`` decides the host and returns the
validated addresses, and the driver connects to one of those. ``learn`` does that
for a request before it is fetched, and the addresses are kept for a few seconds,
so the driver is answered at once. A host that is refused, cannot be resolved or
gets no answer is "not found" for the driver.

``probe_url`` names a host that exists only here. A request that arrives there
shows that the driver asks this server.
"""

from __future__ import annotations

import asyncio
import contextlib
import hmac
import ipaddress
import json
import logging
import secrets
import time
from contextvars import ContextVar
from pathlib import Path
from typing import Callable, Iterator, Optional

from localm import netpolicy
from localm.browser import netgate

logger = logging.getLogger(__name__)

#: Seconds a client may take to send its question.
_ASK_SECONDS = 15

#: Seconds after which a new request looks its host up again, and after which the
#: driver is no longer answered from the look-up before.
_RENEW_SECONDS, _KEEP_SECONDS = 10, 15

#: What is known of a host nobody looked up: since when, whether an address is one only
#: ``net_allow_private`` allows, addresses.
_NOTHING = (float("-inf"), False, [])

_HOOK = Path(__file__).with_name("driver_lookup.cjs")

#: "port:token" for a driver started in this context, None for any other.
_ASK_AT: ContextVar[Optional[str]] = ContextVar("localm_driver_lookup", default=None)


def _hook_driver_start() -> None:
    """Make the function that builds the environment of playwright's driver process
    add the hook for a driver started inside :meth:`Lookups.driver`. Raises
    ImportError or AttributeError when playwright has no such function."""
    from playwright._impl import transport
    original = getattr(transport, "get_driver_env")  # noqa: B009
    if getattr(original, "localm_hook", False):
        return

    def get_driver_env() -> dict:
        env, ask_at = original(), _ASK_AT.get()
        if ask_at is not None:
            load = "--require " + json.dumps(_HOOK.as_posix(), ensure_ascii=False)
            env["NODE_OPTIONS"] = " ".join(filter(None, [env.get("NODE_OPTIONS"), load]))
            env["LOCALM_LOOKUP"] = ask_at
        return env
    setattr(get_driver_env, "localm_hook", True)  # noqa: B010
    setattr(transport, "get_driver_env", get_driver_env)  # noqa: B010


class Lookups:
    """The look-up server of one session. ``start()`` and ``close()`` run on its loop."""

    def __init__(self, on_refused: Callable[[str, str], None], *,
                 extra_deny=(), extra_allow=()):
        self._on_refused = on_refused
        self._narrowing = {"extra_deny": tuple(extra_deny),
                           "extra_allow": tuple(extra_allow)}
        self._token = secrets.token_hex(24)
        self._server: Optional[asyncio.Server] = None
        self._port = 0
        self._asking: set = set()
        self._known: dict = {}
        self._probe_host = secrets.token_hex(12) + ".localm.invalid"
        self.probe_text = secrets.token_hex(16)
        self.probe_url = ""

    async def start(self) -> None:
        self._server = await asyncio.start_server(self._serve, "127.0.0.1", 0)
        self._port = self._server.sockets[0].getsockname()[1]
        self.probe_url = f"http://{self._probe_host}:{self._port}/"

    async def close(self) -> None:
        """Stop listening and end every question that is still open."""
        if self._server is not None:
            self._server.close()
        for task in self._asking:
            task.cancel()
        await asyncio.gather(*self._asking, return_exceptions=True)

    @contextlib.contextmanager
    def driver(self) -> Iterator[None]:
        """A playwright driver started inside this block asks this server."""
        _hook_driver_start()
        before = _ASK_AT.set(f"{self._port}:{self._token}")
        try:
            yield
        finally:
            _ASK_AT.reset(before)

    async def _serve(self, reader, writer) -> None:
        task = asyncio.current_task()
        self._asking.add(task)
        try:
            async with asyncio.timeout(_ASK_SECONDS):
                line = (await reader.readline()).decode("utf-8", "replace").strip()
                if line == "GET / HTTP/1.1":
                    await self._answer_probe(reader, writer)
                    return
            token, _, host = line.partition(" ")
            if hmac.compare_digest(token.encode(), self._token.encode()):
                writer.write("\n".join(await self._addresses(host)).encode())
        except (OSError, ValueError, EOFError, asyncio.LimitOverrunError) as exc:
            logger.debug("browser look-up ended: %s", type(exc).__name__)
        finally:
            self._asking.discard(task)
            writer.close()

    def learn(self, url: str) -> Optional[str]:
        """Look the host of the allowed http(s) *url* up and remember its validated
        addresses, so that the driver's question for it is answered at once. Returns the
        reason when they are refused. For a worker thread."""
        origin = netpolicy._origin(url)
        if origin is None or netpolicy._literal_ip(origin[1]):
            return None
        since, inner, _found = self._known.get(origin[1], _NOTHING)
        if time.monotonic() - since < _RENEW_SECONDS and (
                not inner or netpolicy._config().get("net_allow_private", False)):
            return None
        return self._look_up(origin[1])[2]

    def _remembered(self, host: str) -> list:
        since, _inner, found = self._known.get(host, _NOTHING)
        return found if time.monotonic() - since < _KEEP_SECONDS else []

    def _look_up(self, host: str) -> tuple:
        url, found, reason = netgate.addresses(host, **self._narrowing)
        now = time.monotonic()
        for name, (since, _inner, _found) in list(self._known.items()):
            if name == host or now - since >= _KEEP_SECONDS:
                self._known.pop(name, None)
        if found:
            inner = any(netpolicy._is_blocked_ip(ipaddress.ip_address(a)) for a in found)
            self._known[host] = (now, inner, found)
        return url, found, reason

    async def _addresses(self, host: str) -> list:
        if host == self._probe_host:
            return ["127.0.0.1"]
        if known := self._remembered(host):
            return known
        url, found, reason = await asyncio.get_running_loop().run_in_executor(
            None, self._look_up, host)
        if reason is not None:
            self._on_refused(url, reason)
        return found

    async def _answer_probe(self, reader, writer) -> None:
        head = (await reader.readuntil(b"\r\n\r\n")).decode("latin-1").lower()
        if f"host: {self._probe_host}:{self._port}\r\n" in head:
            writer.write(("HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\nConnection: close\r\n"
                          f"Content-Length: {len(self.probe_text)}\r\n\r\n{self.probe_text}").encode())
            await writer.drain()
