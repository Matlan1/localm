# SPDX-License-Identifier: AGPL-3.0-or-later
"""Per-request network gate for the automated browser.

A browser issues far more requests than the caller asks for: the top-level
navigation, then every subresource the loaded page wants (images, scripts,
stylesheets, fonts, XHR/fetch, websockets), plus redirects. Each one is a
separate destination, so each one is decided here.

``decide()`` is pure policy and takes no browser objects, so it is testable
without a browser. ``localm.netpolicy.check_url`` makes the network decision;
this module only adds the scheme triage a browser needs and an OPTIONAL
browser-specific narrowing that can refuse more but never permit more.

``check_url`` resolves DNS, so ``decide()`` blocks. Call it off the event loop
that owns the browser session (see ``decide_async``).

A URL allowed here is fetched by the playwright driver (``route.fetch``), which
asks the session's ``lookup`` server for the host's addresses. That one has them
from ``addresses``, which decides the host and returns the validated ones, so a
host that answers differently between the check and the connection never leads to
an address that was not checked.
"""

from __future__ import annotations

import asyncio
import re
from typing import Callable, Iterable, Optional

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


def decide(url: str, *, extra_deny: Iterable[str] = (),
           extra_allow: Iterable[str] = ()) -> Optional[str]:
    """Return None to allow *url*, or a string reason to refuse it.

    Order: scheme triage, then the global network policy, then the optional
    browser-specific narrowing. The narrowing runs LAST and only ever refuses,
    so no browser setting can reach a destination ``netpolicy`` already denied.

    *extra_deny* refuses any host it matches. *extra_allow*, when non-empty,
    refuses every host it does NOT match. Both use netpolicy's own host
    matching, so they behave exactly like net_deny / net_allow.
    """
    scheme = _scheme_of(url)
    if scheme in INERT_SCHEMES:
        return None
    if scheme not in NETWORK_SCHEMES and scheme not in WEBSOCKET_SCHEMES:
        return (f"scheme '{scheme or '(none)'}' is not allowed in the "
                "automated browser")
    url = _policy_url(url, scheme)

    try:
        netpolicy.check_url(url)
        host = netpolicy.check_url_shape(url)
        if _reads_differently(host):
            return (f"'{host}' is an unusual way to write an address. LocaLM cannot tell "
                    "where it leads, so it is not opened.")
        for pattern in netpolicy._domain_list(list(extra_deny)):
            if netpolicy._host_matches(host, pattern):
                return f"'{host}' is on the browser deny list"
        allow = netpolicy._domain_list(list(extra_allow))
        if allow and not any(netpolicy._host_matches(host, p) for p in allow):
            return f"'{host}' is not on the browser allow list"
    except netpolicy.NetworkPolicyError as exc:
        return str(exc)
    except Exception as exc:                       # noqa: BLE001
        return f"network policy could not be evaluated: {exc}"
    return None


def addresses(host: str, *, extra_deny: Iterable[str] = (),
              extra_allow: Iterable[str] = ()) -> tuple:
    """``(url, addresses, reason)`` for a connection to *host*: the addresses it
    may be made to, each one validated, or a string *reason* to refuse it. A host
    that cannot be resolved has no addresses and no reason. *url* names the
    destination in a message."""
    url = f"http://[{host}]/" if ":" in host else f"http://{host}/"
    reason = decide(url, extra_deny=extra_deny, extra_allow=extra_allow)
    if reason is not None:
        return url, [], reason
    try:
        return url, netpolicy._resolve_pinned_all(netpolicy.check_url_shape(url)), None
    except netpolicy.NetworkPolicyError as exc:
        return url, [], str(exc)


async def decide_async(url: str, *, extra_deny: Iterable[str] = (),
                       extra_allow: Iterable[str] = (),
                       learn: Optional[Callable[[str], Optional[str]]] = None) -> Optional[str]:
    """``decide`` on a worker thread, so its DNS lookup never stalls the event
    loop driving the browser. An allowed *url* is passed to *learn* on the same
    thread, which may refuse it too."""
    def work() -> Optional[str]:
        reason = decide(url, extra_deny=tuple(extra_deny), extra_allow=tuple(extra_allow))
        return learn(url) if reason is None and learn is not None else reason
    return await asyncio.get_running_loop().run_in_executor(None, work)
