# SPDX-License-Identifier: AGPL-3.0-or-later
"""Whether a credential goes along when an outbound request follows a redirect.

The ``credential_redirects`` setting decides it for the outbound requests to a
server the user named that carry a key or password and follow redirects (the CLI
clients of a server named by ``--url``, ``LOCALM_URL`` or ``rag --url``, and the
music runtime). The update channel and the bug-report upload are not governed by
it:

- ``same_origin``: only to the same scheme, host and port.
- ``same_host`` (default): also an ``http`` to ``https`` upgrade on the same
  host with the default ports.
- ``any``: to every redirect target; each send to another origin is logged at
  WARNING with both origins.

A redirect the setting does not allow is still followed, without the
credential; a 401 or 403 from that target raises an error naming the target and
the setting. Clients that never follow a redirect (the coder's ``--url``
backend, remote coder jobs, peer routing) are not governed by this setting.

This module holds the rules only; :func:`localm.http_ssl.credential_mode` reads
the setting, and :mod:`localm.http_ssl` applies it to urllib and ``requests``.
"""

from __future__ import annotations

import urllib.parse
from typing import Optional

SETTING = "credential_redirects"
MODES = ("same_origin", "same_host", "any")
DEFAULT = "same_host"

#: Request headers that carry a credential.
CREDENTIAL_HEADERS = frozenset(
    {"authorization", "proxy-authorization", "x-localm-token", "x-api-key", "cookie"})

_DEFAULT_PORTS = {"http": 80, "https": 443}


def url_origin(url: str):
    """``(scheme, host, port)`` of *url*, lowercased, with the scheme's default
    port filled in; None when *url* has no scheme or host or a bad port."""
    try:
        parts = urllib.parse.urlsplit(url)
        scheme = (parts.scheme or "").lower()
        host = (parts.hostname or "").lower()
        port = parts.port
    except ValueError:
        return None
    if not scheme or not host:
        return None
    if port is None:
        port = _DEFAULT_PORTS.get(scheme)
    return scheme, host, port


def same_origin(a: str, b: str) -> bool:
    """True when *a* and *b* both parse and have the same scheme, host and port."""
    origin = url_origin(a)
    return origin is not None and origin == url_origin(b)


def normalize(value) -> Optional[str]:
    """*value* as one of :data:`MODES`, :data:`DEFAULT` for None, or None when
    it is not a known value."""
    if value is None:
        return DEFAULT
    value = str(value).strip().lower()
    return value if value in MODES else None


def may_carry(old_url: str, new_url: str, current: str) -> bool:
    """True when a credential sent to *old_url* may go along on a redirect to
    *new_url* under the mode *current*."""
    if current == "any":
        return True
    old, new = url_origin(old_url), url_origin(new_url)
    if old is None or new is None:
        return False
    if old == new:
        return True
    if current == "same_host":
        return (old[1] == new[1] and old[0] == "http" and old[2] == 80
                and new[0] == "https" and new[2] == 443)
    return False


def carried_text(old_url: str, new_url: str) -> str:
    """The WARNING text for a credential sent on a redirect from *old_url* to
    another origin, *new_url*."""
    return (f"a credential was sent on a redirect from {origin_text(old_url)} to "
            f"{origin_text(new_url)} ({SETTING} is any)")


def refused_message(target: str, status: int, current: str) -> str:
    """The error for an HTTP *status* (401 or 403) from *target*, a redirect
    target the credential did not go to under the mode *current*."""
    return (f"the server redirected to {target}, and localm did not send the "
            f"credential there ({SETTING} is {current}); it answered HTTP {status}. "
            f"Use {origin_text(target)} as the address, or change {SETTING} "
            f"in Settings.")


def never_follows_message(target: str) -> str:
    """The error for a redirect to *target* on a connection that never follows
    redirects."""
    return (f"the server answered with a redirect to {target}; this connection "
            f"never follows redirects, whatever {SETTING} is set to. Use the "
            f"final address instead.")


FOLLOWED_SCHEMES = ("http", "https")


def downgrade_text(code, newurl: str) -> str:
    """The refusal text for a redirect from HTTPS to *newurl* off HTTPS."""
    new = urllib.parse.urlsplit(newurl).scheme.lower()
    return (f"refused an HTTPS -> {new or 'scheme-less'} downgrade redirect "
            f"(HTTP {code}, to {newurl!r}) - the response after it would "
            "travel in cleartext")


def unsupported_scheme_text(code, newurl: str) -> str:
    """The refusal text for a redirect to a scheme other than http or https."""
    new = urllib.parse.urlsplit(newurl).scheme.lower()
    return (f"refused a redirect to the unsupported scheme {new or 'none'!r} "
            f"(HTTP {code}, to {newurl!r}); localm follows only http and https")


def has_credential(headers) -> bool:
    """True when the header mapping *headers* carries a credential header."""
    return any(str(k).lower() in CREDENTIAL_HEADERS for k in (headers or {}))


def origin_text(url: str) -> str:
    """*url* as ``scheme://host[:port]``, the port only when not the default."""
    origin = url_origin(url)
    if origin is None:
        return url
    scheme, host, port = origin
    shown = f"[{host}]" if ":" in host else host
    if port is None or port == _DEFAULT_PORTS.get(scheme):
        return f"{scheme}://{shown}"
    return f"{scheme}://{shown}:{port}"


class CredentialRedirectRefused(Exception):
    """A 401 or 403 from a redirect target the credential did not go to.
    ``str()`` names the target and the setting, for the user."""


class RedirectRefused(CredentialRedirectRefused):
    """A redirect localm did not follow: off HTTPS, or to a scheme other than
    http or https. ``str()`` names the target, for the user."""
