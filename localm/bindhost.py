# SPDX-License-Identifier: AGPL-3.0-or-later
"""
Bind-host classification: is a given host string a loopback address, and the
parsing of a ``Host`` header value (``host_header_name``).

``is_loopback_host()`` lives here so every consumer shares one kernel-level
implementation. ``inference/http_server.py``, ``inference/routes/keys.py``,
``inference/routes/system.py``, ``plugins/deps_task.py`` and
``plugins/gui/web.py`` each re-export it under its original name.

Every consumer here needs the same security property: decide "is this a
local-only server" from the CONFIGURED bind host, never the request peer -
portmux relays every connection through an internal loopback socket, so the
peer always looks like 127.0.0.1 even for a genuinely remote client.
"""

from __future__ import annotations

import ipaddress
import re
import socket
from typing import Optional
from urllib.parse import urlsplit


LOCAL_ORIGIN_PATTERN = r"https?://(localhost|127\.0\.0\.1)(:\d+)?"


def normalise_host(host) -> str:
    """*host* as the local-host predicates compare it: the string itself, or
    ``""`` for a non-string. Nothing else is rewritten: case, surrounding
    whitespace, IPv6 square brackets, a trailing dot (``localhost.``) and
    non-dotted-quad IPv4 spellings (``2130706433``, ``127.1``) all make a host
    non-local in every predicate below."""
    return host if isinstance(host, str) else ""


def is_loopback_host(host: str) -> bool:
    """True for a loopback bind/client host (127.0.0.0/8, ::1, localhost)."""
    h = normalise_host(host)
    if not h:
        return False
    if h == "localhost":
        return True
    try:
        return ipaddress.ip_address(h).is_loopback
    except ValueError:
        return False


def is_loopback_name(name: str) -> bool:
    """True for a loopback host (``is_loopback_host``) or a ``*.localhost`` name."""
    return is_loopback_host(name) or normalise_host(name).endswith(".localhost")


def is_wildcard_host(host: str) -> bool:
    """True for the unspecified address (``0.0.0.0``, ``::``): a bind value
    meaning every interface, never a connectable destination."""
    h = normalise_host(host)
    if not h:
        return False
    try:
        return ipaddress.ip_address(h).is_unspecified
    except ValueError:
        return False


def is_local_dial_host(host: str) -> bool:
    """True when a client dialling *host* reaches this machine: a loopback
    host or a wildcard (which the OS connects to the local machine)."""
    return is_loopback_host(host) or is_wildcard_host(host)


def is_valid_bind_host(host) -> bool:
    """True when *host* is a string this server can actually bind: ``localhost``
    or a literal IPv4 address (including the ``0.0.0.0`` wildcard). Used by
    BOTH the write-time validation of the ``bind_host`` config key
    (settings_schema) and its read site (cli._resolve_bind_host); a hand-edited
    config.json bypasses write-time validation entirely.

    Hostnames are NOT accepted: binding resolves them through the OS resolver,
    which can change answers (or fail) between restarts, and every consumer of
    the loopback/network split (is_loopback_host above) classifies literals, not
    names. ``localhost`` is the one accepted name. A value carrying a port
    (``0.0.0.0:8642``) is rejected too - the port has its own config key.

    IPv6 literals ARE accepted: the port probe resolves the family instead of
    assuming AF_INET, the listening socket is built family-aware (and dual-stack
    for ``::``), the printed URLs bracket a v6 literal, and mDNS advertises an
    address the bind answers on.

    A ZONE ID (``fe80::1%eth0``) is rejected. The zone index names an interface
    as numbered on ONE machine, and it does not survive the
    ``getaddrinfo(..., AI_PASSIVE)`` this server binds through - on Windows the
    scoped form fails with WinError 10049 while the same address unscoped binds.

    Bindability is NOT decided here: a well-formed address stops being bindable
    when DHCP moves the machine. That is ``cli._bind_preflight_error``'s job at
    the read site, and it runs for every config-driven bind including loopback
    ones (``::ffff:127.0.0.1`` is both genuinely loopback and unbindable on
    Windows)."""
    if not host or not isinstance(host, str):
        return False
    if host == "localhost":
        return True
    try:
        addr = ipaddress.ip_address(host)
    except ValueError:
        return False
    return not getattr(addr, "scope_id", None)


def url_host(host: str) -> str:
    """*host* as it must appear inside a URL authority: an IPv6 literal gets
    square brackets, everything else is returned unchanged.

    ``f"https://{host}:{port}/"`` is correct for ``127.0.0.1`` and for
    ``localm.local`` and wrong for ``::1`` - it produces ``https://::1:8642/``,
    where the parser cannot tell the address's colons from the port separator.
    Every place that builds a host:port string routes through here (RFC 3986
    section 3.2.2).

    Already-bracketed input is returned as-is, so a value that has been through
    here once cannot be double-bracketed by a second caller downstream."""
    if not host:
        return host
    if host.startswith("["):
        return host
    try:
        addr = ipaddress.ip_address(host)
    except ValueError:
        return host
    return f"[{host}]" if addr.version == 6 else host


def self_connect_host(bind_host: Optional[str]) -> str:
    """The address THIS machine should dial to reach a server bound on
    *bind_host*. Never a wildcard, because a wildcard is not itself a
    connectable address.

    The server calls its own API constantly (the coder agent, RAG
    self-embedding, the chat/media VRAM handover, the activity route, the
    post-update health watchdog, the hang alarm's self-probe). A hardcoded
    ``127.0.0.1`` is right for the IPv4 wildcard and for loopback and WRONG for
    an IPv6 bind: a server bound only on ``::1`` has nothing listening on
    ``127.0.0.1``.

    ``::`` maps to ``::1`` rather than ``127.0.0.1``. localm binds the IPv6
    wildcard dual-stack (see ``netlisten.create_listen_socket``), so
    ``127.0.0.1`` works there while that upgrade succeeds; its fallback is a
    v6-only socket, and ``::1`` is reachable in BOTH cases.

    A specific literal is returned as itself: it is the only address that bind
    is guaranteed to answer on."""
    h = (bind_host or "").strip()
    if not h or h in ("0.0.0.0", "localhost"):
        return "127.0.0.1"
    if h == "::":
        return "::1"
    return h


def _interface_addresses() -> frozenset:
    """Every IPv4/IPv6 address configured on one of this machine's network
    interfaces, as ``ipaddress`` objects with any zone id stripped. Empty when
    psutil is unavailable or the enumeration fails; the failure is logged at
    warning, so a refusal that follows can be read back to its cause."""
    try:
        import psutil
        nics = psutil.net_if_addrs()
    except Exception as e:
        from localm.debuglog import logger
        logger.warning("bindhost: could not enumerate this machine's interface "
                       "addresses (%s); only a loopback address can be "
                       "recognised as this machine's until that works", e)
        return frozenset()
    out = set()
    for addrs in nics.values():
        for a in addrs:
            if a.family not in (socket.AF_INET, socket.AF_INET6):
                continue
            try:
                out.add(ipaddress.ip_address(str(a.address).split("%", 1)[0]))
            except ValueError:
                continue
    return frozenset(out)


def is_own_address(host) -> bool:
    """True when *host* is an IP literal THIS machine holds: a loopback address,
    or an address configured on one of its network interfaces. A zone id in an
    interface's own listing is ignored (``fe80::1%eth0`` there matches a
    *host* of ``fe80::1``); a zone id IN *host* is refused, the same as
    ``is_valid_bind_host`` refuses one for a bind.

    A hostname is False, and this never resolves one (no DNS lookup happens
    here). A wildcard (``0.0.0.0``, ``::``), an empty value and a non-string
    are False; ``self_connect_host`` maps a wildcard to loopback before
    anything dials it.

    Interface addresses come from ``psutil.net_if_addrs``. Without psutil only
    loopback is recognised. See test_a_hostname_is_refused_without_a_lookup."""
    if not host or not isinstance(host, str) or "%" in host:
        return False
    try:
        addr = ipaddress.ip_address(host)
    except ValueError:
        return False
    if addr.is_loopback:
        return True
    return addr in _interface_addresses()


def is_this_machine(url: str) -> bool:
    """True when the host of *url* is this machine: ``localhost``, a ``*.localhost`` name,
    a loopback address, a wildcard, or an address of one of its network interfaces
    (:func:`is_own_address`). Looks no name up."""
    try:
        host = urlsplit(url).hostname or ""
    except ValueError:
        return False
    return is_loopback_name(host) or is_local_dial_host(host) or is_own_address(host)


_HOST_NAME_RE = re.compile(r"^[A-Za-z0-9_.\-]+(:\d{1,5})?$")
_HOST_V6_RE = re.compile(r"^\[([0-9A-Fa-f:.]+)\](:\d{1,5})?$")


def host_header_name(value: str) -> Optional[str]:
    """The host of a ``Host`` header value: lowercased, port removed, one
    trailing dot removed, an IPv6 literal unbracketed and canonicalised. None
    when *value* is not ``name[:port]``, ``IPv4[:port]`` or ``[IPv6][:port]``."""
    m = _HOST_V6_RE.match(value)
    if m:
        try:
            return str(ipaddress.IPv6Address(m.group(1)))
        except ValueError:
            return None
    if not _HOST_NAME_RE.match(value):
        return None
    name = value.rsplit(":", 1)[0].lower()
    if name.endswith("."):
        name = name[:-1]
    if not name or name.startswith(".") or ".." in name:
        return None
    return name


def normalize_host_name(value: str) -> Optional[str]:
    """*value* (a name or address, optionally with a port) in the form
    :func:`host_header_name` returns, or None when it is not one. A bare IPv6
    literal is accepted without brackets, and a leading ``*.`` is kept."""
    value = (value or "").strip()
    try:
        return str(ipaddress.IPv6Address(value))
    except ValueError:
        pass
    if value.startswith("*."):
        rest = host_header_name(value[2:])
        return f"*.{rest}" if rest and ":" not in value else None
    return host_header_name(value)
