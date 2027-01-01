# SPDX-License-Identifier: AGPL-3.0-or-later
"""One verified HTTPS opener for localm's OUTBOUND clients.

localm reaches out over HTTPS in a few places: `setup-llama` downloads the native
llama.cpp runtime from GitHub releases, `localm update` checks for and downloads a
new build (proxy + release CDN), the issues list reads the proxy, and a bug report
is uploaded to it. They all share :func:`verified_urlopen`, so every outbound
client verifies the SAME way.

Verification order:

1. The platform's NATIVE certificate store (``ssl.create_default_context()``
   with no override - on Windows this is the ROOT store, on Linux/macOS the
   system trust store). This is the same store an IT department provisions a
   corporate/security-product TLS-intercepting proxy's root into, and it matches
   uv's own ``--system-certs``/``UV_SYSTEM_CERTS`` (see setup.bat / setup.sh).

2. certifi's bundled Mozilla root list, ONLY if step 1 fails with a certificate
   verification error specifically. This covers a freshly-imaged Windows box
   whose ROOT store has not yet cached a legitimate CA chain: Windows' OpenSSL
   reads only the store's current snapshot and does not trigger Windows'
   on-demand root-certificate auto-update (only SChannel / the browser does), so
   ``CERTIFICATE_VERIFY_FAILED`` ("unable to get local issuer certificate") can
   happen even though a browser fetches the same URL fine. certifi carries the
   full bundle in-process, independent of the machine's cert-store state.

Any OTHER failure (HTTP error, timeout, DNS, or a certificate failure that survives
BOTH attempts) propagates unchanged, never swallowed.

:class:`HttpsOnlyRedirect` below is installed by default; see its docstring for the
redirect it refuses.
"""

from __future__ import annotations

import http.client
import ssl
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Optional, Sequence

from localm.debuglog import logger


class RedirectDowngradeRefused(urllib.error.URLError):
    """An outbound request was redirected off HTTPS and localm refused to follow.

    A ``URLError`` subclass: every outbound caller in this project already funnels
    ``URLError`` either into its own domain error (interpolating the reason, so the
    refusal is quoted to the user) or into a LOGGED best-effort fallback, so a
    refusal is reported wherever it happens and can never read as a success. Two
    sites catch it explicitly ahead of that funnel - setup_llama._download and
    updater.download - because their generic transport wording would misdescribe it
    as a network fault.
    """


class BodyTooLarge(OSError):
    """A response body was longer than the caller's byte cap."""


MAX_METADATA_BYTES = 16 * 1024 * 1024
MAX_DOWNLOAD_BYTES = 4 * 1024 * 1024 * 1024


def read_bounded(resp, max_bytes: int = MAX_METADATA_BYTES) -> bytes:
    """Read the whole body of *resp*, at most *max_bytes* long. Raises
    :class:`BodyTooLarge` (an ``OSError``) when the body is longer."""
    data = resp.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise BodyTooLarge(f"the response is larger than {max_bytes} bytes")
    return data


def copy_bounded(resp, out, max_bytes: int = MAX_DOWNLOAD_BYTES, *,
                 chunk_size: int = 65536) -> int:
    """Copy the body of *resp* to the binary file *out*, at most *max_bytes*
    long (default :data:`MAX_DOWNLOAD_BYTES`), and return the byte count. Raises :class:`BodyTooLarge` (an
    ``OSError``) once the body passes *max_bytes*; bytes up to that point have
    already been written to *out*."""
    total = 0
    while True:
        chunk = resp.read(chunk_size)
        if not chunk:
            return total
        total += len(chunk)
        if total > max_bytes:
            raise BodyTooLarge(f"the response is larger than {max_bytes} bytes")
        out.write(chunk)


_REDIRECT_KEPT_HEADERS = frozenset(
    {"user-agent", "accept", "accept-encoding", "accept-language", "range",
     "if-range"})


class CredentialRedirectHTTPError(urllib.error.HTTPError):
    """A 401 or 403 from a redirect target the request's credential did not go
    to under ``credential_redirects``. ``note`` names the target and the
    setting, for the user."""

    def __init__(self, url, code, note, hdrs, fp):
        super().__init__(url, code, note, hdrs, fp)
        self.note = note


def credential_note(exc) -> str:
    """The user-facing note of a :class:`CredentialRedirectHTTPError`, else ``""``."""
    return getattr(exc, "note", "") if isinstance(exc, CredentialRedirectHTTPError) else ""


_WARNED_INVALID_MODE = False
_WARNED_UNREADABLE = False


def credential_mode() -> str:
    """The ``credential_redirects`` setting, one of
    :data:`localm.credential_redirects.MODES`. Missing config is the default.
    Unreadable config is the default and logs the error: at DEBUG when the read
    is only slow (``ConfigReadSlow``), else at WARNING once per process and at
    DEBUG after that. An unknown value is the default and logs one WARNING per
    process. Never raises."""
    global _WARNED_INVALID_MODE, _WARNED_UNREADABLE
    from localm import credential_redirects as cr
    from localm.config import ConfigReadSlow, load_config
    try:
        raw = load_config().get(cr.SETTING)
    except ConfigReadSlow as e:
        logger.debug("%s: config read is slow (%s); using %s", cr.SETTING, e, cr.DEFAULT)
        return cr.DEFAULT
    except Exception as e:
        log = logger.debug if _WARNED_UNREADABLE else logger.warning
        _WARNED_UNREADABLE = True
        log("%s: config could not be read (%s: %s); using %s",
            cr.SETTING, type(e).__name__, e, cr.DEFAULT)
        return cr.DEFAULT
    value = cr.normalize(raw)
    if value is not None:
        return value
    if not _WARNED_INVALID_MODE:
        _WARNED_INVALID_MODE = True
        logger.warning("%s is %r, which is not one of %s; using %s",
                       cr.SETTING, raw, ", ".join(cr.MODES), cr.DEFAULT)
    return cr.DEFAULT


_MAX_REDIRECTS = 30
_BODY_KEYS = ("data", "json", "files", "params")


def send(method: str, url: str, *, timeout, generic: bool = False, **kwargs):
    """``requests`` *method* to *url*, following redirects here (up to
    ``_MAX_REDIRECTS``). On a hop the setting ``credential_redirects`` does not
    allow, every credential is dropped: the headers in
    :data:`localm.credential_redirects.CREDENTIAL_HEADERS`, the ``auth``
    argument and the ``cookies`` argument. Under ``any`` a credential sent to
    another origin is logged at WARNING. A 303, or a 301 or 302 answering a
    POST, is followed as a GET without the body. Calls ``requests.request``
    when *generic*, else ``requests.<method>``; *timeout* goes to every call.
    An address of this machine is asked without a proxy.

    Returns the final response. Raises
    :class:`localm.credential_redirects.RedirectRefused` for a redirect off
    HTTPS (under every setting) or to a scheme other than http or https,
    :class:`localm.credential_redirects.CredentialRedirectRefused` when a
    redirect target the credentials did not go to answers 401 or 403,
    ``requests.TooManyRedirects`` past the hop limit, and the ``requests``
    exceptions otherwise."""
    import requests

    from localm import credential_redirects as cr
    from localm.loopback_http import direct
    current = credential_mode()
    kw: dict[str, Any] = {**kwargs, "allow_redirects": False}
    dropped = False
    hops = 0
    while True:
        if generic:
            resp = requests.request(method, url, timeout=timeout, **kw, **direct(url))
        else:
            resp = getattr(requests, method.lower())(url, timeout=timeout, **kw, **direct(url))
        status = getattr(resp, "status_code", None)
        headers = getattr(resp, "headers", None) or {}
        location = headers.get("Location") if status in (301, 302, 303, 307, 308) else None
        if not location:
            break
        new_url = urllib.parse.urljoin(url, location)
        resp.close()
        new_scheme = urllib.parse.urlsplit(new_url).scheme.lower()
        if new_scheme not in cr.FOLLOWED_SCHEMES:
            raise cr.RedirectRefused(cr.unsupported_scheme_text(status, new_url))
        if urllib.parse.urlsplit(url).scheme.lower() == "https" and new_scheme != "https":
            raise cr.RedirectRefused(cr.downgrade_text(status, new_url))
        if hops >= _MAX_REDIRECTS:
            raise requests.TooManyRedirects(f"more than {_MAX_REDIRECTS} redirects from {url}")
        hops += 1
        if status == 303 or (status in (301, 302) and method.upper() == "POST"):
            method = "GET"
            kw = {k: v for k, v in kw.items() if k not in _BODY_KEYS}
        else:
            kw = {k: v for k, v in kw.items() if k != "params"}
        sent: dict[str, Any] = dict(kw.get("headers") or {})
        carries = (cr.has_credential(sent) or kw.get("auth") is not None
                   or bool(kw.get("cookies")))
        if carries and not cr.may_carry(url, new_url, current):
            sent = {k: v for k, v in sent.items()
                    if str(k).lower() not in cr.CREDENTIAL_HEADERS}
            kw.pop("auth", None)
            kw.pop("cookies", None)
            dropped = True
        elif carries and current == "any" and not cr.same_origin(url, new_url):
            logger.warning(cr.carried_text(url, new_url))
        kw["headers"] = sent
        url = new_url
    if dropped and status in (401, 403):
        resp.close()
        raise cr.CredentialRedirectRefused(cr.refused_message(url, status, current))
    return resp


class HttpsOnlyRedirect(urllib.request.HTTPRedirectHandler):
    """Refuse a redirect that leaves HTTPS for a weaker scheme.

    urllib's own redirect handler follows up to 10 hops and, in
    ``http_error_302``, admits any target whose scheme is in
    ``('http', 'https', 'ftp', '')`` - so a plain ``http://`` Location IS
    followed, in cleartext, off a connection the caller verified. Verifying the
    first hop's certificate says nothing about the hops after it. This closes that
    for every :func:`verified_urlopen` caller at once.

    The rule is DOWNGRADE, not https-only: the target scheme is compared to the
    scheme of the request being redirected, so each hop is judged on its own. A
    caller that legitimately started on plain http (a user-configured http
    endpoint) has no confidentiality left to lose and keeps working; a caller on
    https can never be walked off it.

    When a redirect changes the host, only the headers in
    ``_REDIRECT_KEPT_HEADERS`` travel to the new host: caller credentials
    (``X-Localm-Token``, ``Authorization``, cookies) are dropped.
    """

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        # newurl is already absolute: http_error_302 urljoins it before calling us.
        old = urllib.parse.urlsplit(req.get_full_url()).scheme.lower()
        new = urllib.parse.urlsplit(newurl).scheme.lower()
        if old == "https" and new != "https":
            raise RedirectDowngradeRefused(
                f"refused an HTTPS -> {new or 'scheme-less'} downgrade redirect "
                f"(HTTP {code}, to {newurl!r}) - the response after it would "
                "travel in cleartext")
        new_req = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new_req is not None and (
                (urllib.parse.urlsplit(req.get_full_url()).hostname or "").lower()
                != (urllib.parse.urlsplit(newurl).hostname or "").lower()):
            new_req.headers = {k: v for k, v in new_req.headers.items()
                               if k.lower() in _REDIRECT_KEPT_HEADERS}
            new_req.unredirected_hdrs = {}
        return new_req


class CredentialRedirect(urllib.request.HTTPRedirectHandler):
    """Follow a redirect, carrying the request's credentials only where the
    ``credential_redirects`` setting allows (:func:`credential_mode`).

    For a client of a server the user named, not for the update channel or the
    bug-report upload (those use :class:`HttpsOnlyRedirect`). A redirect off
    HTTPS is refused as in :class:`HttpsOnlyRedirect`. When the credentials may
    not go along, only the headers in ``_REDIRECT_KEPT_HEADERS`` travel, and a
    401 or 403 from that target, or any later hop, raises
    :class:`CredentialRedirectHTTPError`. Under ``any``, a credential sent to
    another origin is logged at WARNING.
    """

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        from localm import credential_redirects as cr
        old = urllib.parse.urlsplit(req.get_full_url()).scheme.lower()
        new = urllib.parse.urlsplit(newurl).scheme.lower()
        if old == "https" and new != "https":
            raise RedirectDowngradeRefused(cr.downgrade_text(code, newurl))
        new_req = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new_req is None:
            return None
        current = credential_mode()
        dropped = getattr(req, "localm_credential_dropped", False)
        sent = {**req.headers, **req.unredirected_hdrs}
        if not cr.may_carry(req.get_full_url(), newurl, current):
            dropped = dropped or cr.has_credential(sent)
            new_req.headers = {k: v for k, v in new_req.headers.items()
                               if k.lower() in _REDIRECT_KEPT_HEADERS}
            new_req.unredirected_hdrs = {}
        elif (cr.has_credential(sent) and current == "any"
              and not cr.same_origin(req.get_full_url(), newurl)):
            logger.warning(cr.carried_text(req.get_full_url(), newurl))
        new_req.localm_credential_dropped = dropped  # pyright: ignore[reportAttributeAccessIssue]
        return new_req

    def _refused(self, req, fp, code, msg, hdrs):
        if getattr(req, "localm_credential_dropped", False):
            from localm import credential_redirects as cr
            raise CredentialRedirectHTTPError(
                req.get_full_url(), code,
                cr.refused_message(req.get_full_url(), code, credential_mode()),
                hdrs, fp)
        return None

    http_error_401 = http_error_403 = _refused


class _WayHTTPSConnection(http.client.HTTPSConnection):
    """An https connection that leaves this computer by the ways of ``localm.wayout``."""

    def connect(self):
        from localm.wayout import hub
        try:
            sock, way = hub.connect(self.host, self.port, self.timeout)
        except hub.WayUnknown as exc:
            raise OSError(str(exc)) from exc
        try:
            self.sock = self._context.wrap_socket(sock, server_hostname=self.host)   # type: ignore[attr-defined]
        except BaseException as exc:
            sock.close()
            if isinstance(exc, ssl.SSLCertVerificationError) and not way.direct:
                exc.localm_behind = (way, self.host)   # type: ignore[attr-defined]
            raise


class _HTTPSByWay(urllib.request.HTTPSHandler):
    def https_open(self, req):
        return self.do_open(_WayHTTPSConnection, req, context=self._context)   # type: ignore[attr-defined]


class _HTTPByWay(urllib.request.ProxyHandler):
    """The proxy for an http request, asked for each hop of a redirect by its own
    address: none for this machine."""

    def __init__(self):
        super().__init__({"http": "asked for each request"})

    def proxy_open(self, req, proxy, type):
        from localm.wayout import routes
        try:
            way = routes.ways(req.full_url)[0]
        except routes.WayUnknown as exc:
            raise urllib.error.URLError(str(exc)) from exc
        if way.direct:
            return None
        if way.kind != "http":
            raise urllib.error.URLError(f"The proxy {way.label} takes no http request.")
        account = "".join((urllib.parse.quote(way.user, safe=""), ":",
                           urllib.parse.quote(way.password, safe=""), "@")) if way.user else ""
        return super().proxy_open(req, f"http://{account}{way.label}", type)


def _open(req, timeout, context, handlers):
    opener = urllib.request.build_opener(*handlers, _HTTPByWay(), _HTTPSByWay(context=context))
    return opener.open(req, timeout=timeout)


def _with_redirect_guard(handlers: Sequence[type]) -> tuple:
    """*handlers* with :class:`HttpsOnlyRedirect` prepended, unless the caller
    already supplied a redirect policy of its own.

    That is the ONLY opt-out: a caller states its policy by passing a handler
    (comfy_client's ``_RefuseRedirect`` refuses every hop outright), and
    build_opener drops the stdlib default whenever a subclass of it is passed.
    No argument, and no empty ``handlers=()``, reaches urllib's permissive
    default.
    """
    handlers = tuple(handlers)
    # Accepts a class or an instance, mirroring build_opener's own test.
    if any(issubclass(h, urllib.request.HTTPRedirectHandler) if isinstance(h, type)
           else isinstance(h, urllib.request.HTTPRedirectHandler)
           for h in handlers):
        return handlers
    return (HttpsOnlyRedirect,) + handlers


def verified_urlopen(req, *, timeout: Optional[float] = None,
                      handlers: Sequence[type] = ()):
    """Open *req* verifying TLS as described in the module docstring: the
    platform's native certificate store first, falling back to certifi's
    bundled root list only on a certificate-verification failure specifically.

    A redirect off HTTPS is refused (:class:`HttpsOnlyRedirect`, raising
    :class:`RedirectDowngradeRefused`) unless *handlers* carries a redirect
    policy of its own. *handlers* are extra ``urllib.request`` handler classes
    installed ahead of the HTTPS handler. The request leaves by the ways of
    ``localm.wayout``; an address of this machine is asked without a proxy. Returns
    whatever the underlying open call returns (a context-manager-compatible response).
    """
    from localm.wayout.certificates import add_trusted_here
    handlers = _with_redirect_guard(handlers)
    try:
        return _open(req, timeout, add_trusted_here(ssl.create_default_context()), handlers)
    except urllib.error.URLError as e:
        if not isinstance(e.reason, ssl.SSLCertVerificationError):
            raise
        logger.debug("native certificate store did not verify %s (%s); "
                     "retrying against certifi's bundled root list",
                     getattr(req, "full_url", req), e)
        try:
            import certifi
            ctx = ssl.create_default_context(cafile=certifi.where())
        except Exception as ce:
            logger.debug("certifi CA bundle unavailable (%s); the native-store "
                         "failure above is the real error", ce)
            raise e from ce
        try:
            return _open(req, timeout, ctx, handlers)
        except urllib.error.URLError as last:
            behind_reason: Any = last.reason
            behind = getattr(behind_reason, "localm_behind", None)
            if behind is None:
                raise
            from localm.wayout.proof import refused
            way, host = behind
            raise urllib.error.URLError(refused(way, host, behind_reason)) from last
