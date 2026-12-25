# SPDX-License-Identifier: AGPL-3.0-or-later
"""The way out of an automated browser's pages: a SOCKS5 server on 127.0.0.1.

One ``Proxy`` belongs to one browser session and runs on that session's loop. For
every connection a page wants, it asks its ``Rules`` once for the addresses of the
host, connects to one of those, and passes the bytes on. A refused host is
reported and nothing is dialled.

A connection is decided again before anything a page sends after a change of the
settings goes out, and all open ones once a second. A refused one is reset, so the
browser never takes a cut answer for a whole one.

``probe_host`` exists only here: a request that arrives for it shows that the
browser uses this proxy.
"""

from __future__ import annotations

import asyncio
import contextlib
import ipaddress
import logging
import os
import secrets
import socket
import struct
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Optional

logger = logging.getLogger(__name__)

#: Seconds for a client's greeting, one look-up, and all attempts to connect.
GREETING_S, LOOKUP_S, CONNECT_S = 15, 15, 20
#: Seconds until the next address of a host is tried beside the one before.
NEXT_ADDRESS_S = 0.25
#: Seconds of silence after which a server's connection is probed, and between probes.
KEEPALIVE_S = 45
#: Seconds between two looks at the settings.
RECHECK_S = 1.0
#: Seconds the browser may go on sending after the server has ended its side.
LINGER_S = 30
#: Look-ups at the same time: as many as Chromium opens connections through one
#: proxy, 128 for requests and 128 for WebSockets.
LOOKUPS = 256
_CHUNK = 262144
_DONE, _REFUSED, _UNREACHABLE = (bytes([5, code, 0, 1]) + bytes(6) for code in (0, 2, 4))

#: Why a host was not reached, for ``Events.failed``.
NOT_FOUND, NO_ANSWER, SLOW_LOOKUP = "not found", "no answer", "slow look-up"


@dataclass(frozen=True)
class Rules:
    """The decisions of a session. All but ``settings`` run on other threads."""

    #: ``(addresses, reason)`` for a host that needs no look-up, else None.
    at_once: Callable[[str], Optional[tuple]]
    #: ``(addresses, reason)`` for any host, with one look-up.
    look_up: Callable[[str], tuple]
    #: A reason to end an open connection to (host, address), or None.
    again: Callable[[str, str], Optional[str]]
    #: A value that changes whenever a decision may have changed.
    settings: Callable[[], Any]


@dataclass(frozen=True)
class Events:
    """What a session is told, on its loop. The calls name host and port."""

    refused: Callable[[str, int, str], None]
    connected: Callable[[str, int], None]
    failed: Callable[[str, int, str], None]
    #: Open connections were ended for a reason, after the settings changed.
    cut: Callable[[str, int, str], None]
    #: Awaited after the settings changed and before anything else goes out, with every
    #: (host, port) that was reached before and is refused now.
    settings_changed: Callable[[list], Awaitable[None]]


def key_of(host: str, port: int) -> tuple:
    """*host* and *port* as this module names a destination: an address in its
    canonical spelling, a name in lower case."""
    with contextlib.suppress(ValueError):
        host = str(ipaddress.ip_address(host.strip("[]")))
    return host.lower(), port


def _reset(sock: socket.socket) -> None:
    """Close *sock* so that the other side sees an error, not an end."""
    with contextlib.suppress(OSError):
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER,
                        struct.pack("hh" if os.name == "nt" else "ii", 1, 0))
    sock.close()


class Proxy:
    """``start()`` and ``close()`` run on the session's loop."""

    def __init__(self, rules: Rules, events: Events):
        self._rules, self._events = rules, events
        self.probe_host = secrets.token_hex(12) + ".localm.invalid"
        self.probe_text = secrets.token_hex(16)
        #: Whether anybody has asked for ``probe_host``.
        self.probed = False
        #: The name the browser is given for this server; it resolves nothing else.
        self.name = "p" + secrets.token_hex(12) + ".localm.invalid"
        self.port = 0
        self._listener: Optional[socket.socket] = None
        self._workers: list = []
        self._clients: set = set()
        #: Open connections: task -> (host, port, address).
        self._live: dict = {}
        #: Tasks of connections that end with a reset.
        self._broken: set = set()
        #: Look-ups under way: (host, settings) -> [future, connections waiting].
        self._asking: dict = {}
        #: (host, port) -> the address that answered last, for everything that was ever
        #: reached. It is tried first.
        self._answered: dict = {}
        self._seen: Any = None
        self._turn = asyncio.Lock()
        self._lookups = ThreadPoolExecutor(LOOKUPS, "browser-lookup")
        self._quick = ThreadPoolExecutor(1, "browser-rules")

    async def start(self) -> None:
        self._seen = self._rules.settings()
        self._listener = socket.create_server(("127.0.0.1", 0), backlog=LOOKUPS)
        self._listener.setblocking(False)
        self.port = self._listener.getsockname()[1]
        self._workers = [asyncio.create_task(self._accept(self._listener)),
                         asyncio.create_task(self._watch())]

    async def close(self) -> None:
        """End every connection. A look-up that already runs ends by itself."""
        tasks = [*self._workers, *self._clients]
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        if self._listener is not None:
            self._listener.close()
        for pool in (self._lookups, self._quick):
            pool.shutdown(wait=False, cancel_futures=True)

    async def _accept(self, listener: socket.socket) -> None:
        loop = asyncio.get_running_loop()
        while True:
            try:
                sock, _ = await loop.sock_accept(listener)
            except OSError as exc:
                logger.debug("browser proxy: a connection was not accepted: %s", exc)
                await asyncio.sleep(0.1)
                continue
            task = asyncio.create_task(self._client(sock))
            self._clients.add(task)
            task.add_done_callback(self._clients.discard)

    # -- the rules ----------------------------------------------------------- #

    async def look(self) -> None:
        """Decide every open connection again if the settings changed since the last look."""
        async with self._turn:
            now = self._rules.settings()
            if now == self._seen:
                return
            reached = [(host, port, at) for (host, port), at in self._answered.items()]
            reasons = await self._again({(host, at) for host, _, at in [*self._live.values(),
                                                                       *reached]})
            for (host, port), reason in self._cut_refused(reasons).items():
                self._events.cut(host, port, reason)
            await self._events.settings_changed(
                [(host, port) for host, port, at in reached if reasons[host, at]])
            self._seen = now

    def _cut_refused(self, reasons: dict) -> dict:
        """End the open connections *reasons* refuses: ``{(host, port): reason}``."""
        cut = {}
        for task, (host, port, at) in list(self._live.items()):
            if reasons.get((host, at)):
                cut[host, port] = reasons[host, at]
                self._break(task)
        return cut

    def _break(self, task: asyncio.Task) -> None:
        del self._live[task]
        self._broken.add(task)
        task.cancel()

    async def _again(self, pairs: set) -> dict:
        return await asyncio.get_running_loop().run_in_executor(
            self._quick, lambda: {pair: self._rules.again(*pair) for pair in pairs})

    async def _watch(self) -> None:
        while True:
            await asyncio.sleep(RECHECK_S)
            try:
                await self.look()
            except Exception as exc:                 # noqa: BLE001
                logger.warning("browser proxy: the open connections could not be decided "
                               "again, so they are ended: %s", type(exc).__name__)
                for task in list(self._live):
                    self._break(task)

    # -- one connection ------------------------------------------------------ #

    async def _client(self, sock: socket.socket) -> None:
        up, task = None, asyncio.current_task()
        assert task is not None
        try:
            sock.setblocking(False)
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            async with asyncio.timeout(GREETING_S):
                target = await self._greeting(sock)
            if target is None:
                return
            host, port = target
            if host == self.probe_host:
                self.probed = True
                await self._answer_probe(sock)
                return
            before = self._rules.settings()
            opened = await self._unless_gone(sock, self._open(host, port))
            if not isinstance(opened, tuple):
                if opened is not None:
                    await self._send(sock, opened)
                return
            up, address = opened
            self._live[task] = (host, port, address)
            pair = (host, address)
            if self._rules.settings() != before and (reason := (await self._again({pair}))[pair]):
                self._events.refused(host, port, reason)
                await self._send(sock, _REFUSED)
                return
            self._events.connected(host, port)
            await self._send(sock, _DONE)
            if not await self._relay(sock, up):
                self._broken.add(task)
        except (OSError, EOFError, UnicodeError) as exc:
            logger.debug("browser proxy connection ended: %s", type(exc).__name__)
        except Exception as exc:                     # noqa: BLE001
            logger.warning("browser proxy: a connection failed and is closed: %s",
                           type(exc).__name__)
        finally:
            self._live.pop(task, None)
            end = _reset if task in self._broken else socket.socket.close
            self._broken.discard(task)
            for s in (sock, up):
                if s is not None:
                    end(s)

    @staticmethod
    async def _send(sock: socket.socket, data: bytes) -> None:
        await asyncio.get_running_loop().sock_sendall(sock, data)

    @staticmethod
    async def _exactly(sock: socket.socket, count: int) -> bytes:
        data = b""
        while len(data) < count:
            more = await asyncio.get_running_loop().sock_recv(sock, count - len(data))
            if not more:
                raise EOFError
            data += more
        return data

    async def _greeting(self, sock: socket.socket) -> Optional[tuple]:
        """The destination a SOCKS5 client asks for, or None for anything else."""
        version, methods = await self._exactly(sock, 2)
        if version != 5:
            return None
        await self._exactly(sock, methods)
        await self._send(sock, b"\5\0")
        version, command, _, kind = await self._exactly(sock, 4)
        if version != 5 or command != 1 or kind not in (1, 3, 4):
            return None
        if kind == 3:
            host = (await self._exactly(sock, (await self._exactly(sock, 1))[0])).decode("ascii")
        else:
            host = str(ipaddress.ip_address(await self._exactly(sock, 4 if kind == 1 else 16)))
        return key_of(host, int.from_bytes(await self._exactly(sock, 2), "big"))

    @staticmethod
    async def _unless_gone(sock: socket.socket, coro):
        """Await *coro*; cancel it and return None when the browser goes away first.
        A client sends nothing while it waits for the answer to its greeting."""
        work = asyncio.ensure_future(coro)
        gone = asyncio.ensure_future(asyncio.get_running_loop().sock_recv(sock, 1))
        try:
            await asyncio.wait({work, gone}, return_when=asyncio.FIRST_COMPLETED)
            return work.result() if work.done() else None
        finally:
            for task in (work, gone):
                task.cancel()
            await asyncio.gather(work, gone, return_exceptions=True)

    async def _open(self, host: str, port: int):
        """``(socket, address)`` of a connection to *host*, or the answer that says
        there is none."""
        try:
            found, reason = await self._ask(host)
        except TimeoutError:
            self._events.failed(host, port, SLOW_LOOKUP)
            return _UNREACHABLE
        if reason is not None:
            self._events.refused(host, port, reason)
            return _REFUSED
        last = self._answered.get((host, port))
        opened = await self._dial(sorted(found, key=lambda a: a != last), port) if found else None
        if opened is None:
            self._events.failed(host, port, NO_ANSWER if found else NOT_FOUND)
            return _UNREACHABLE
        self._answered[host, port] = opened[1]
        return opened

    async def _ask(self, host: str) -> tuple:
        """The decision on *host*; TimeoutError when its look-up takes too long.

        Connections that ask under the same settings share a look-up until it is over.
        One that has not begun and that nobody waits for any more is dropped."""
        loop = asyncio.get_running_loop()
        known = await loop.run_in_executor(self._quick, self._rules.at_once, host)
        if known is not None:
            return known
        key = (host, self._rules.settings())
        entry = self._asking.get(key)
        if entry is None:
            entry = self._asking[key] = [self._lookups.submit(self._rules.look_up, host), 0]
            entry[0].add_done_callback(lambda _: self._forget(loop, key, entry))
        entry[1] += 1
        try:
            async with asyncio.timeout(LOOKUP_S):
                return await asyncio.shield(asyncio.wrap_future(entry[0]))
        finally:
            entry[1] -= 1
            if not entry[1] and entry[0].cancel() and self._asking.get(key) is entry:
                del self._asking[key]

    def _forget(self, loop: asyncio.AbstractEventLoop, key: tuple, entry: list) -> None:
        def drop() -> None:
            if self._asking.get(key) is entry:
                del self._asking[key]
        # The loop may be closed when a look-up outlives the session.
        with contextlib.suppress(RuntimeError):
            loop.call_soon_threadsafe(drop)

    async def _dial(self, found: list, port: int) -> Optional[tuple]:
        """``(socket, address)`` for the first of *found* that answers, None when none
        does. Addresses of this computer are tried side by side."""
        left, jobs, won = list(found), set(), None
        try:
            async with asyncio.timeout(CONNECT_S):
                while won is None and (left or jobs):
                    if left:
                        address = left.pop(0)
                        jobs.add(asyncio.ensure_future(self._connect(address, port)))
                        if left and ipaddress.ip_address(address).is_loopback:
                            continue
                    done, _ = await asyncio.wait(jobs, timeout=NEXT_ADDRESS_S if left else None,
                                                 return_when=asyncio.FIRST_COMPLETED)
                    for job in done:
                        if (exc := job.exception()) is not None:
                            logger.debug("browser proxy: an address did not answer: %s",
                                         type(exc).__name__)
                            jobs.discard(job)
                        elif won is None:
                            won = job
        except TimeoutError:
            pass
        except asyncio.CancelledError:
            won = None
            raise
        finally:
            for job in jobs - {won}:
                job.add_done_callback(self._drop)
                job.cancel()
        return won.result() if won is not None else None

    @staticmethod
    async def _connect(address: str, port: int) -> tuple:
        v6 = ":" in address
        sock = socket.socket(socket.AF_INET6 if v6 else socket.AF_INET)
        try:
            sock.setblocking(False)
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
            for name in ("TCP_KEEPIDLE", "TCP_KEEPALIVE", "TCP_KEEPINTVL"):
                if hasattr(socket, name):
                    sock.setsockopt(socket.IPPROTO_TCP, getattr(socket, name), KEEPALIVE_S)
            await asyncio.get_running_loop().sock_connect(
                sock, (address, port, 0, 0) if v6 else (address, port))
        except BaseException:
            sock.close()
            raise
        return sock, address

    @staticmethod
    def _drop(job: asyncio.Future) -> None:
        if not job.cancelled() and job.exception() is None:
            job.result()[0].close()

    async def _relay(self, sock: socket.socket, up: socket.socket) -> bool:
        """Pass bytes both ways; False when a side ended with an error.

        The browser's end ends both. The server's end is passed on, and what the
        browser still sends goes through for up to LINGER_S."""
        owner = asyncio.current_task()
        out = asyncio.ensure_future(self._pump(sock, up, owner, True))
        back = asyncio.ensure_future(self._pump(up, sock, owner, False))
        try:
            await asyncio.wait({out, back}, return_when=asyncio.FIRST_COMPLETED)
            if not out.done() and back.exception() is None:
                with contextlib.suppress(OSError):
                    sock.shutdown(socket.SHUT_WR)
                await asyncio.wait({out}, timeout=LINGER_S)
            return not any(t.done() and t.exception() for t in (out, back))
        finally:
            for task in (out, back):
                task.cancel()
            await asyncio.gather(out, back, return_exceptions=True)

    async def _pump(self, source: socket.socket, target: socket.socket,
                    owner: Optional[asyncio.Task], out: bool) -> None:
        """Pass on what *source* sends until its end. *out*: it comes from a page, and
        goes on only when the settings have not changed since the last look."""
        loop = asyncio.get_running_loop()
        while data := await loop.sock_recv(source, _CHUNK):
            while out and self._rules.settings() != self._seen:
                await self.look()
            if owner in self._broken:
                raise ConnectionAbortedError
            await loop.sock_sendall(target, data)
            await asyncio.sleep(0)

    async def _answer_probe(self, sock: socket.socket) -> None:
        await self._send(sock, _DONE)
        head = b""
        async with asyncio.timeout(GREETING_S):
            while b"\r\n\r\n" not in head and len(head) < 65536:
                head += await self._exactly(sock, 1)
        await self._send(sock, ("HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\n"
                                f"Connection: close\r\nContent-Length: {len(self.probe_text)}"
                                f"\r\n\r\n{self.probe_text}").encode())
        sock.shutdown(socket.SHUT_WR)
