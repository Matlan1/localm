# SPDX-License-Identifier: AGPL-3.0-or-later
"""Per-request network gate for the automated browser.

A browser issues far more requests than the caller asks for: the top-level
navigation, then every subresource the loaded page wants (images, scripts,
stylesheets, fonts, XHR/fetch, websockets), plus redirects. Each one is a
separate destination, so each one is decided here.

``decide()`` is pure policy and takes no browser objects, so it is testable
without a browser. ``localm.netpolicy`` makes the network decision; this module
only adds the scheme triage a browser needs and an OPTIONAL browser-specific
narrowing (:func:`own_lists`) that can refuse more but never permit more.

``decide()`` resolves the host, so it blocks. Call it off the event loop that
owns the browser session (see ``decide_async``).

The browser sends its own requests, through the session's ``proxy``, and that one
asks ``addresses`` here for every connection: one look-up decides the host and
gives the addresses that may be connected to. ``still_allowed`` decides an open
connection again when the settings changed.
"""

from __future__ import annotations

import asyncio
import ipaddress
import os
import re
from typing import Any, Optional

from localm import netpolicy

#: Schemes a page uses that never reach the network or the filesystem. Allowed
#: without consulting netpolicy, whose check_url only understands http/https.
INERT_SCHEMES = frozenset({"about", "data", "blob", "javascript"})

#: Schemes decided by netpolicy.
NETWORK_SCHEMES = frozenset({"http", "https"})

#: WebSocket schemes, mapped to the http(s) equivalent netpolicy understands.
#: A WebSocket reaches a host exactly like a request does, so it is decided by
#: the same host policy rather than being refused for its scheme alone.
WEBSOCKET_SCHEMES = {"ws": "http", "wss": "https"}


def _scheme_of(url: str) -> str:
    head, sep, _ = url.partition(":")
    return head.lower() if sep else ""


#: Every scheme :func:`decide` knows by name.
_KNOWN_SCHEMES = INERT_SCHEMES | NETWORK_SCHEMES | frozenset(WEBSOCKET_SCHEMES)

#: A port right after the first colon: "host:8080", "host:8080/path".
_PORT_START_RE = re.compile(r"\d+(?:[/?#]|$)")

#: An IPv4 literal in 127.0.0.0/8.
_IPV4_LOOPBACK_RE = re.compile(r"127(?:\.\d{1,3}){3}")


def with_default_scheme(url: str) -> str:
    """*url* with ``https://`` in front when it carries no scheme, as a browser
    address bar reads ``example.com``; a loopback host (``localhost:8080``,
    ``127.0.0.1``, ``[::1]``) gets ``http://``. Anything with a scheme is
    returned unchanged and meets the gate as written: a URL with ``://``, and
    any ``name:`` that is not a host followed by a port (``mailto:``,
    ``javascript:``, ``C:\\``, ``file:``)."""
    text = (url or "").strip()
    if not text or "://" in text or text.startswith("["):
        if text.startswith("[::1]"):
            return "http://" + text
        return text
    _head, sep, rest = text.partition(":")
    if sep and (_scheme_of(text) in _KNOWN_SCHEMES or not _PORT_START_RE.match(rest)):
        return text
    host = re.split(r"[:/?#]", text.lower(), maxsplit=1)[0]
    loopback = host == "localhost" or _IPV4_LOOPBACK_RE.fullmatch(host) is not None
    return ("http://" if loopback else "https://") + text


def _policy_url(url: str, scheme: str) -> str:
    """The URL to hand netpolicy: a ws(s) URL rewritten to its http(s) form."""
    mapped = WEBSOCKET_SCHEMES.get(scheme)
    return mapped + url[len(scheme):] if mapped else url


#: A last label that makes a browser read the whole host as an IPv4 address.
_NUMBER_LABEL_RE = re.compile(r"\d+|0x[0-9a-f]*")


def _reads_differently(host: str) -> bool:
    """Whether a browser may take *host* for another one than netpolicy does: it decodes
    ``%31`` to ``1``, and it reads a host that ends in a number as an IPv4 address, in
    spellings ``netpolicy._literal_ipv4`` does not know."""
    return "%" in host or (":" not in host
                           and _NUMBER_LABEL_RE.fullmatch(host.rpartition(".")[2]) is not None
                           and netpolicy._literal_ipv4(host) is None)


def own_lists(cfg: dict) -> tuple:
    """The browser's own ``(deny, allow)`` lists in *cfg*, empty unless its custom
    domain rules are on."""
    if not cfg.get("browser_custom_domain_rules", False):
        return [], []
    return tuple(netpolicy._domain_list(cfg.get(key)) for key in ("browser_deny", "browser_allow"))


def _policy(url: str) -> tuple:
    """``(settings, host)`` for an http(s) *url*, after every check that needs no
    address. Raises NetworkPolicyError with the reason to refuse it.

    The global policy comes first. The browser's own rules come after it and only ever
    refuse: a spelling only a browser reads as an address, then its deny and allow
    list, which match like net_deny and net_allow."""
    cfg, host = netpolicy._check_policy(url)
    if _reads_differently(host):
        raise netpolicy.NetworkPolicyError(
            f"'{host}' is an unusual way to write an address. LocaLM cannot tell "
            "where it leads, so it is not opened.")
    deny, allow = own_lists(cfg)
    if any(netpolicy._host_matches(host, p) for p in deny):
        raise netpolicy.NetworkPolicyError(f"'{host}' is on the browser deny list")
    if allow and not any(netpolicy._host_matches(host, p) for p in allow):
        raise netpolicy.NetworkPolicyError(f"'{host}' is not on the browser allow list")
    return cfg, host


def _reason_of(exc: Exception) -> str:
    return (str(exc) if isinstance(exc, netpolicy.NetworkPolicyError)
            else f"network policy could not be evaluated: {exc}")


def _url_of(host: str) -> str:
    return f"http://[{host}]/" if ":" in host else f"http://{host}/"


def _addresses(url: str, look_up: bool = True) -> Optional[tuple]:
    try:
        cfg, host = _policy(url)
        found = netpolicy.host_addresses(host, bool(cfg.get("net_allow_private")),
                                         look_up=look_up)
    except Exception as exc:                       # noqa: BLE001
        return [], _reason_of(exc)
    return None if found is None else (found, None)


def decide(url: str, *, look_up: bool = True) -> Optional[str]:
    """Return None to allow *url*, or a string reason to refuse it. A host that
    cannot be resolved, or that needs a look-up while *look_up* is off, is allowed.
    Never raises."""
    scheme = _scheme_of(url)
    if scheme in INERT_SCHEMES:
        return None
    if scheme not in NETWORK_SCHEMES and scheme not in WEBSOCKET_SCHEMES:
        return (f"scheme '{scheme or '(none)'}' is not allowed in the "
                "automated browser")
    decided = _addresses(_policy_url(url, scheme), look_up)
    return None if decided is None else decided[1]


def addresses(host: str, *, look_up: bool = True) -> Optional[tuple]:
    """``(addresses, reason)`` for a connection to *host*, with one look-up: the
    addresses it may be made to, or a reason to refuse it. A host that cannot be
    resolved has neither. None when the host needs a look-up and *look_up* is off.
    Never raises."""
    return _addresses(_url_of(host), look_up)


def still_allowed(host: str, address: str) -> Optional[str]:
    """None when an open connection to *host* at *address* is allowed by the settings as
    they are now, else the reason to end it. Looks nothing up. Never raises."""
    try:
        cfg, name = _policy(_url_of(host))
        return netpolicy.address_refusal(name, ipaddress.ip_address(address),
                                         bool(cfg.get("net_allow_private")))
    except Exception as exc:                       # noqa: BLE001
        return _reason_of(exc)


def settings_now() -> Any:
    """A value that changes whenever the settings a decision rests on were saved."""
    from localm import config
    try:
        stat = os.stat(config.CONFIG_FILE)
        saved: Optional[tuple] = (stat.st_mtime_ns, stat.st_size, stat.st_ino)
    except OSError:
        saved = None
    return saved, os.environ.get(netpolicy.NET_MODE_ENV_VAR)


async def decide_async(url: str, *, look_up: bool = True) -> Optional[str]:
    """``decide`` on a worker thread, so its DNS lookup never stalls the event
    loop driving the browser."""
    return await asyncio.get_running_loop().run_in_executor(
        None, lambda: decide(url, look_up=look_up))
