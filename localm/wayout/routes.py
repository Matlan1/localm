# SPDX-License-Identifier: AGPL-3.0-or-later
"""The way out of this computer for an address: direct, or through a proxy.

``ways(url)`` is asked anew for every address and every redirect. The order: this
machine is always reached directly; then the proxy variables with ``NO_PROXY``; then
the settings of the system, a fixed proxy or a script the system evaluates
(:mod:`localm.wayout.system`). Without any of them the way is direct.
"""

from __future__ import annotations

import ipaddress
import os
import re
import socket
import threading
import time
import urllib.parse
from dataclasses import dataclass, field, replace
from typing import Optional

from localm.debuglog import logger

#: How long an answer of the system for one scheme, host and port is used again.
KEPT_S = 60.0
_KEPT_MOST = 512
#: How long a way that did not answer is tried last.
SILENT_S = 300.0

_KINDS = {"http": ("http", 80), "https": ("https", 443), "socks": ("socks5", 1080),
          "socks5": ("socks5", 1080), "socks5h": ("socks5", 1080),
          "socks4": ("socks4", 1080), "socks4a": ("socks4", 1080)}
_DEFAULT_PORTS = {"http": 80, "https": 443}


@dataclass(frozen=True)
class Way:
    """One way out. *kind* is ``direct``, ``http``, ``https``, ``socks5`` or ``socks4``;
    *source* says who named it: ``environment``, ``system``, ``script`` or ``detected``.
    *note* on a direct way is a sentence for the person: the script that should have named
    the way could not be used."""

    kind: str = "direct"
    host: str = ""
    port: int = 0
    user: str = field(default="", repr=False)
    password: str = field(default="", repr=False)
    source: str = ""
    note: str = field(default="", compare=False)

    @property
    def direct(self) -> bool:
        return self.kind == "direct"

    @property
    def label(self) -> str:
        """``host:port`` of the proxy, "" for the direct way."""
        if self.direct:
            return ""
        return f"[{self.host}]:{self.port}" if ":" in self.host else f"{self.host}:{self.port}"


DIRECT = Way()


class WayUnknown(Exception):
    """The settings of the system name a script or proxy that cannot be used. The message
    is a sentence for the person."""


def own_address() -> str:
    """This computer's address on the network it uses now, "" without a network. Another
    value means another network. Nothing is sent."""
    for family, there in ((socket.AF_INET, "192.0.2.1"), (socket.AF_INET6, "2001:db8::1")):
        try:
            with socket.socket(family, socket.SOCK_DGRAM) as sock:
                sock.connect((there, 9))
                return str(sock.getsockname()[0])
        except OSError:
            continue
    return ""


def parse_proxy(text: str, source: str) -> Optional[Way]:
    """The way *text* names, as ``host:port`` or ``scheme://user:password@host:port``;
    None when it names none that LocaLM can use."""
    text = text.strip()
    if not text or any(ord(c) <= 0x20 or ord(c) == 0x7F for c in text):
        return None
    with_scheme = re.match(r"([A-Za-z][A-Za-z0-9+.\-]*)://", text)
    scheme, rest = (with_scheme.group(1), text[with_scheme.end():]) if with_scheme else ("http", text)
    account, _, place = rest.rpartition("@")
    user, _, password = account.partition(":")
    try:
        kind, port = _KINDS[scheme.lower()]
        parts = urllib.parse.urlsplit("//" + place)
        host = (parts.hostname or "").rstrip(".")
        if not host or parts.query or parts.fragment:
            return None
        return Way(kind, host, parts.port or port, urllib.parse.unquote(user),
                   urllib.parse.unquote(password), source)
    except (KeyError, ValueError):
        return None


def _variable(name: str) -> str:
    """The proxy variable *name*, lower case before upper case. ``HTTP_PROXY`` in upper
    case is left out where ``REQUEST_METHOD`` is set: there a request can set it."""
    value = os.environ.get(name, "")
    if not value and not (name == "http_proxy" and "REQUEST_METHOD" in os.environ):
        value = os.environ.get(name.upper(), "")
    return value.strip()


def _address(text: str):
    try:
        return ipaddress.ip_address(text.strip("[]").partition("%")[0])
    except ValueError:
        return None


def left_out(host: str, port: int, entries: str) -> bool:
    """True when *entries*, the value of ``NO_PROXY``, names *host* or *host*:*port*:
    ``*``, a name with everything under it (``example.com``, ``.example.com``,
    ``*.example.com``), an address, a range (``10.0.0.0/8``), each also with a port."""
    host = host.lower().rstrip(".")
    ip = _address(host)
    for entry in re.split(r"[,\s]+", entries.lower()):
        if entry == "*":
            return True
        if not entry:
            continue
        if ip is not None and "/" in entry:
            try:
                if ip in ipaddress.ip_network(entry.replace("[", "").replace("]", ""), strict=False):
                    return True
            except ValueError:
                pass
            continue
        name, wanted = entry, None
        with_port = re.fullmatch(r"(\[[0-9a-f:.]+\]|[^:]+):(\d{1,5})", entry)
        if with_port:
            name, wanted = with_port.group(1), int(with_port.group(2))
        if wanted is not None and wanted != port:
            continue
        if ip is not None:
            if _address(name) == ip:
                return True
            continue
        name = name.removeprefix("*").strip(".")
        if name and (host == name or host.endswith("." + name)):
            return True
    return False


def _from_environment(scheme: str) -> Optional[list]:
    """The ways the proxy variables give for *scheme*, None when no such variable is set.
    A variable that cannot be read raises WayUnknown."""
    values = {name: _variable(name) for name in ("http_proxy", "https_proxy", "all_proxy")}
    if not any(values.values()):
        return None
    text = values[f"{scheme}_proxy"] or values["all_proxy"]
    if not text:
        return [DIRECT]
    way = parse_proxy(text, "environment")
    if way is None:
        raise WayUnknown("The proxy in the environment variable "
                         f"{scheme.upper()}_PROXY or ALL_PROXY cannot be read.")
    return [way]


_lock = threading.Lock()
_kept: dict = {}
_silent: dict = {}


def forget() -> None:
    """Drop every kept answer, as after a change of the network."""
    with _lock:
        _kept.clear()
        _silent.clear()
        _detected[:] = [None, 0.0, ""]


def did_not_answer(way: Way) -> None:
    """Try *way* last for ``SILENT_S``."""
    if not way.direct:
        with _lock:
            _silent[way.kind, way.host, way.port] = time.monotonic() + SILENT_S


def _answering_first(found: list) -> list:
    now = time.monotonic()
    with _lock:
        silent = {way for way in found if _silent.get((way.kind, way.host, way.port), 0) > now}
    return [w for w in found if w not in silent] + [w for w in found if w in silent]


def _from_system(scheme: str, host: str, port: int) -> list:
    """The ways the settings of the system give; one answer is shared by everybody who
    asks for the same address within ``KEPT_S``."""
    from localm.wayout import system
    settings = system.settings()
    if settings is None:
        return [DIRECT]
    key = (settings, own_address(), scheme, host, port)
    now = time.monotonic()
    with _lock:
        entry = _kept.get(key)
        if entry is None or (entry[1].is_set() and entry[2] < now):
            entry = _kept[key] = [None, threading.Event(), now + KEPT_S]
            mine = True
            while len(_kept) > _KEPT_MOST:
                _kept.pop(next(iter(_kept)))
        else:
            mine = False
    if mine:
        try:
            entry[0] = system.ways(settings, scheme, host, port)
        except WayUnknown as exc:
            entry[0] = exc
            logger.debug("way out: %s", exc)
        except Exception as exc:
            entry[0] = [DIRECT]
            logger.warning("way out: the proxy settings of this computer could not be read "
                           "(%s: %s); going out directly", type(exc).__name__, exc)
        finally:
            entry[2] = time.monotonic() + KEPT_S
            entry[1].set()
    else:
        entry[1].wait(2 * system.LIMIT_S + 5)
    if isinstance(entry[0], WayUnknown):
        raise entry[0]
    return entry[0] or [DIRECT]


#: How long the answer "is there a proxy script on this network" is used again.
DETECTED_S = 600.0
_OUTSIDE = ("github.com", 443)
_OUTSIDE_TIMEOUT_S = 4.0
_detecting = threading.Lock()
_detected: list = [None, 0.0, ""]


def _outside_reached() -> bool:
    """True when a host of LocaLM's own downloads answers directly: then only the address
    asked for is out of reach, not the internet."""
    try:
        socket.create_connection(_OUTSIDE, _OUTSIDE_TIMEOUT_S).close()
        return True
    except OSError:
        return False


def found_on_the_network() -> bool:
    """True while a proxy script found on this network is in use. Looks for none."""
    with _detecting:
        return bool(_detected[0]) and _detected[1] > time.monotonic() and _detected[2] == own_address()


def detected(url: str) -> list:
    """The ways a proxy script found on the network gives for *url*, for an address the
    direct way did not reach; [] when there is none. Looks only when the system is set to,
    no other proxy is set, *url* is not left out by ``NO_PROXY``, and nothing outside answers
    directly. One look, found or not, holds for ``DETECTED_S`` on the same network."""
    from localm.bindhost import is_this_machine
    from localm.wayout import system
    parts = urllib.parse.urlsplit(url)
    scheme, host = parts.scheme.lower(), (parts.hostname or "").rstrip(".")
    port = parts.port or _DEFAULT_PORTS.get(scheme, 443)
    if is_this_machine(url) or left_out(host, port, _variable("no_proxy")):
        return []
    with _detecting:
        here = own_address()
        if _detected[1] < time.monotonic() or _detected[2] != here:
            there = (not any(_variable(f"{name}_proxy") for name in ("http", "https", "all"))
                     and system.detects() and not _outside_reached())
            _detected[:] = [there, time.monotonic() + DETECTED_S, here]
        if not _detected[0]:
            return []
        try:
            return system.detected_ways(scheme, host, port)
        except WayUnknown as exc:
            logger.debug("way out: %s", exc)
            if isinstance(exc, system.ScriptOut):
                _detected[0] = False
            return []


def ways(url: str) -> list:
    """The ways to *url*, in the order to try them; never empty. Raises WayUnknown when a
    proxy is set that cannot be used, and ValueError for a *url* without a host."""
    from localm.bindhost import is_this_machine
    parts = urllib.parse.urlsplit(url)
    scheme, host = parts.scheme.lower(), (parts.hostname or "").rstrip(".")
    if not host:
        raise ValueError(f"no host in {url!r}")
    if is_this_machine(url):
        return [DIRECT]
    port = parts.port or _DEFAULT_PORTS.get(scheme, 443)
    entries = _variable("no_proxy")
    if entries and left_out(host, port, entries):
        return [replace(DIRECT, source="environment")]
    found = _from_environment(scheme if scheme in _DEFAULT_PORTS else "https")
    if found is None:
        found = _from_system(scheme, host, port)
    return _answering_first(found)
