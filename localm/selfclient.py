# SPDX-License-Identifier: AGPL-3.0-or-later
"""Self-authenticated loopback HTTP client: call THIS server's own API.

Carries the auth/TLS setup every self-call needs: an ``Authorization: Bearer``
header built from the active owner key (or a per-instance attach token in
keyless mode) and ``verify=localm.tls.requests_verify(url)``.
"""

from __future__ import annotations

import re
from typing import Optional
from urllib.parse import urlsplit

import requests

from localm.bindhost import is_own_address, self_connect_host, url_host

# Matches every C0/C1 control byte, including ESC (the ANSI escape
# introducer). See test_remote_hold_reason_strips_control_characters.
_CONTROL_CHARS = re.compile(r"[\x00-\x1f\x7f-\x9f]")


def _no_control_chars(value: str) -> str:
    return _CONTROL_CHARS.sub("", value)


def _proxies(url: str) -> Optional[dict]:
    """The ``proxies`` of a request to *url*: when its host is this machine (``localhost``,
    a loopback address, or an address configured on one of its network interfaces, as
    :func:`localm.bindhost.is_own_address` tells), a value that turns every proxy of the
    environment off, so the request and its key reach this machine's own server and
    nothing else; else None, the environment's proxies."""
    host = urlsplit(url).hostname or ""
    own = host == "localhost" or is_own_address(host)
    return {"http": None, "https": None, "all": None} if own else None


def read_activity(scheme: str, port, instance_token: Optional[str] = None,
                  bind_host: Optional[str] = None) -> tuple:
    """Ask a running localm server what it is doing. Returns ``(state, payload)``.

    *state* is one of:
      ``"ok"``           - payload is the parsed body (may hold an empty list)
      ``"unauthorized"`` - the server wants a key this client does not have
      ``"unsupported"``  - the server has no activity route (an older localm)
      ``"http"``         - some other HTTP status; payload is the code
      ``"unreachable"``  - could not connect; payload is a short reason

    An empty operation list is a real answer and is only ever returned under
    ``"ok"``; no other state is ever folded into it.

    *instance_token*: the per-instance attach token from the 0600 registry
    file (``instances.attach_target``/``snapshot``), which a genuinely OPEN
    (keyless) server's middleware accepts as proof that the caller is a local
    process. Used ONLY when no API key is configured; a protected-mode server
    keeps using the real key.

    *bind_host* is the address that server BOUND (the instance registry
    records it). Omitted, this dials the IPv4 loopback. Passed, an IPv6-bound
    server is dialled on an address it is actually listening on.
    """
    from localm import tls as _tls
    from localm.auth import resolve_bearer_headers

    url = f"{scheme}://{url_host(self_connect_host(bind_host))}:{port}/api/activity"
    headers = resolve_bearer_headers(instance_token)
    try:
        r = requests.get(url, headers=headers, timeout=5,
                         verify=_tls.requests_verify(url), proxies=_proxies(url))
    except requests.exceptions.RequestException as e:
        return "unreachable", type(e).__name__
    if r.status_code in (401, 403):
        return "unauthorized", r.status_code
    if r.status_code == 404:
        return "unsupported", r.status_code
    if not r.ok:
        return "http", r.status_code
    try:
        return "ok", r.json()
    except (ValueError, RecursionError):
        # A 200 whose body is not JSON is reported as "http", not as an empty
        # activity list.
        return "http", r.status_code


def read_stall_stacks(scheme: str, port, instance_token: Optional[str] = None,
                      bind_host: Optional[str] = None, *,
                      timeout: float = 3.0) -> tuple:
    """Ask a running localm server for its newest recorded stall with every
    thread's stack (``GET /v1/server/stall-stacks``). Returns
    ``(state, payload)``.

    *state* is one of:
      ``"ok"``           - payload is the stack text (empty when none recorded)
      ``"unauthorized"`` - the server refused this client (401/403: no owner
                           key here, or the server is not bound to loopback)
      ``"unsupported"``  - the server has no such route (an older localm)
      ``"http"``         - some other HTTP status or an unreadable body;
                           payload is the code
      ``"unreachable"``  - could not connect or no answer within *timeout*;
                           payload is a short reason

    *instance_token* and *bind_host* carry the same meanings as in
    :func:`read_activity`.
    """
    base = f"{scheme}://{url_host(self_connect_host(bind_host))}:{port}/v1"
    try:
        r = self_request("GET", "/server/stall-stacks", timeout=timeout,
                         base_url=base, instance_token=instance_token)
    except requests.exceptions.RequestException as e:
        return "unreachable", type(e).__name__
    if r.status_code in (401, 403):
        return "unauthorized", r.status_code
    if r.status_code == 404:
        return "unsupported", r.status_code
    if not r.ok:
        return "http", r.status_code
    try:
        body = r.json()
    except (ValueError, RecursionError):
        return "http", r.status_code
    if not isinstance(body, dict) or not isinstance(body.get("stall_stacks"), str):
        return "http", r.status_code
    return "ok", body["stall_stacks"]


def read_model_file_hold(scheme: str, port, model: str,
                         instance_token: Optional[str] = None,
                         bind_host: Optional[str] = None) -> tuple:
    """Ask a running localm server whether one of ITS loaded models has a file of
    *model* open, other names of that file or not. Returns ``(state, payload)``.

    *state* is one of:
      ``"ok"``           - payload is the parsed body: ``{"held": bool, ...}``
      ``"absent"``       - that server has *model* neither listed nor kept off the list
      ``"unauthorized"`` - the server wants a key this client does not have
      ``"unsupported"``  - the server has no hold route (an older localm)
      ``"http"``         - some other HTTP status; payload is the code
      ``"unreachable"``  - could not connect; payload is a short reason

    Only ``"ok"`` is an answer about the file: no other state is ever folded
    into ``held: False``.

    ``"absent"`` (404) and ``"ok"``/``held: False`` are different facts about
    this server's registry, not about the file's residency: ``"absent"`` means
    no entry exists under *model*'s name, while ``held: False`` means an entry
    exists and nothing loaded has its file open.

    *instance_token* and *bind_host* carry the same meanings as in
    :func:`read_activity`.
    """
    from urllib.parse import quote

    from localm import tls as _tls
    from localm.auth import resolve_bearer_headers

    host = url_host(self_connect_host(bind_host))
    # quote with no safe characters: a "/" in a registry name must not
    # re-point the request at a different route.
    url = (f"{scheme}://{host}:{port}"
           f"/v1/models/{quote(model, safe='')}/hold?all_names=true")
    headers = resolve_bearer_headers(instance_token)
    try:
        r = requests.get(url, headers=headers, timeout=5,
                         verify=_tls.requests_verify(url), proxies=_proxies(url))
    except requests.exceptions.RequestException as e:
        return "unreachable", type(e).__name__
    if r.status_code in (401, 403):
        return "unauthorized", r.status_code
    if r.status_code == 404:
        # Ambiguous by status alone: an older server has no such ROUTE, a
        # current one answers 404 for a model IT does not carry. FastAPI's
        # unmatched-route body is {"detail": "Not Found"}; the route's own is
        # "Model not registered: <name>". A body that cannot be read is
        # reported as "unsupported", the branch that refuses.
        try:
            detail = str((r.json() or {}).get("detail", ""))
        except (ValueError, AttributeError, RecursionError):
            detail = ""
        if detail.startswith("Model not registered"):
            return "absent", r.status_code
        return "unsupported", r.status_code
    if not r.ok:
        return "http", r.status_code
    try:
        body = r.json()
    except (ValueError, RecursionError):
        # A 200 whose body is not JSON is reported as "http", not as "nothing
        # holds it".
        return "http", r.status_code
    if not isinstance(body, dict) or not isinstance(body.get("held"), bool):
        # A 200 carrying a shape without a boolean "held" is reported as
        # "http" too.
        return "http", r.status_code
    return "ok", body


def _local_servers(isolated: bool = False) -> list:
    """The running localm servers of this data folder, with *isolated* also the
    ``--isolated`` ones, each with the attach token a keyless server's middleware asks
    for. The token is used for the request only, never displayed."""
    from localm import instances
    from localm.config import home_dir
    rows = instances.snapshot(home_dir(), include_token=True)
    return rows + instances.list_hold_markers(home_dir()) if isolated else rows


def _address(row: dict) -> str:
    from localm.bindhost import self_connect_host, url_host
    return (row.get("scheme", "http") + "://" + url_host(self_connect_host(row.get("host")))
            + ":" + str(row.get("port")))


def remote_loaded_at(model: str) -> Optional[str]:
    """The address of a running localm server that has *model* loaded, or None. A server
    that does not answer is passed over."""
    for e in _local_servers():
        if not e.get("alive"):
            continue
        state, payload = read_model_file_hold(
            e.get("scheme", "http"), e.get("port"), model, e.get("token"), e.get("host"))
        if state == "ok" and payload.get("held") and not payload.get("reason"):
            return _address(e)
    return None


def remote_hold_reason(model: str) -> Optional[str]:
    """Ask every OTHER running localm instance whether it holds a file that
    deleting the files of *model* would delete. Returns None only when every discovered
    instance POSITIVELY RULES ITSELF OUT; otherwise a ready-to-print reason
    naming which instance could not be ruled out (or could not be asked).

    Each instance is asked over :func:`read_model_file_hold`. Every outcome
    that is not an answer is a refusal, and the returned message says which
    one it was.

    ``"absent"`` is the one non-ok state this loop treats as a rule-out rather
    than a refusal: the responding server's registry has no entry under
    *model*'s name. That holds only while every reachable server shares one
    registry (``instances.snapshot`` reads this home's run dir, and
    ``instances.advertise`` writes entries with that same home); widening
    discovery across registries would turn the skip into a false all-clear for
    a file held under a different name elsewhere.

    An ``--isolated`` server is not in that listing; it leaves a hold-check-only
    marker in the same run dir (``instances.list_hold_markers``), asked the same
    way.

    With no server running at all, nothing is left to loop over and this
    returns None.
    """
    for e in _local_servers(isolated=True):
        scheme = e.get("scheme", "http")
        where = _address(e)
        if not e.get("alive"):
            # snapshot() has already reaped entries whose pid has died, so a
            # listed instance that failed its identity check is a live process
            # of unknown state, and unknown refuses.
            return (f"a localm server at {where} is registered but did not "
                    f"answer an identity check, so whether it has this "
                    f"model loaded could not be established")
        state, payload = read_model_file_hold(
            scheme, e.get("port"), model, e.get("token"), e.get("host"))
        if state == "ok":
            if not payload.get("held"):
                continue          # this server positively ruled itself out
            key = payload.get("key") or "a loaded model"
            reason = payload.get("reason")
            if reason:
                reason = _no_control_chars(str(reason))
                return (f"the localm server at {where} has {key!r} loaded "
                        f"and {reason}, so it cannot be ruled out as "
                        f"holding this file")
            return (f"the localm server at {where} still has this model's "
                    f"file loaded as {key!r}")
        if state == "absent":
            continue              # no entry under this name in the shared registry
        if state == "unauthorized":
            return (f"the localm server at {where} requires an API key this "
                    f"process does not have, so whether it has this model "
                    f"loaded could not be established")
        if state == "unsupported":
            return (f"the localm server at {where} is an older localm that "
                    f"cannot report which models it holds, so whether it "
                    f"has this one loaded could not be established")
        if state == "unreachable":
            return (f"the localm server at {where} could not be reached "
                    f"({payload}), so whether it has this model loaded "
                    f"could not be established")
        return (f"the localm server at {where} answered HTTP {payload} "
                f"instead of reporting what it holds, so whether it has "
                f"this model loaded could not be established")
    return None


def resolve_self_url(app) -> Optional[str]:
    """This server's own ``/v1`` base URL, or None if it cannot be determined.

    ``app.state.self_url`` is published by ``attach_gui`` only. Under a
    headless ``localm serve`` the fallback rebuilds the URL from what
    ``instances.advertise()`` publishes (``instance_scheme`` /
    ``instance_port``, both set before uvicorn accepts connections).

    Returns None, never "", when the address cannot be determined.
    """
    url = getattr(app.state, "self_url", "") or ""
    if url:
        return url
    scheme = getattr(app.state, "instance_scheme", None)
    port = getattr(app.state, "instance_port", None)
    if scheme and port:
        from localm.bindhost import self_connect_host, url_host
        host = url_host(self_connect_host(getattr(app.state, "bind_host", None)))
        return f"{scheme}://{host}:{port}/v1"
    return None


def self_request(method: str, path: str, *, json: Optional[dict] = None,
                  timeout: float = 30, base_url: Optional[str] = None,
                  instance_token: Optional[str] = None,
                  headers: Optional[dict] = None,
                  files: Optional[dict] = None,
                  data: Optional[dict] = None) -> requests.Response:
    """Call this server's own API: ``method`` *path* against *base_url*, with
    the auth/TLS handling every self-call needs.

    Builds an ``Authorization: Bearer`` header from the ACTIVE owner key
    (``localm.auth.get_api_key`` - the ``LOCALM_API_KEY`` env var, else the
    persisted ``<home>/auth.key``) when one is configured.

    *instance_token*: in OPEN (keyless) mode there is no key to send, and the
    open-mode management gate (``_origin_guard``) requires proof of a local
    process for state-changing calls like ``/v1/models/unload``/``load`` - an
    empty ``Authorization`` header 403s there. The per-instance attach token
    from the 0600 registry file is that proof, and the gate accepts it. Used
    ONLY when no API key is configured; a protected-mode server keeps using
    the real key.

    Resolves the TLS verify argument via ``localm.tls.requests_verify``, so a
    loopback HTTPS self-call trusts this install's own local CA.

    *base_url* is the caller's already-resolved self-URL (e.g.
    ``http://127.0.0.1:PORT/v1``); it is required and has no implicit default,
    and an empty one raises ``ValueError``. Returns the raw
    ``requests.Response`` and never raises for a non-2xx status, leaving
    per-endpoint success/error handling to the caller.

    A redirect is never followed: a 3xx is returned to the caller.

    A request to a loopback address never goes through a proxy (:func:`_proxies`).

    *headers*: extra request headers (``audit.privacy_headers``); the
    ``Authorization`` header is never taken from them. *files* and *data* are
    sent as a multipart form, as ``requests`` sends them.
    """
    if not base_url:
        raise ValueError("self_request: base_url is required")
    from localm.auth import resolve_bearer_headers
    sent = {k: v for k, v in (headers or {}).items()
            if str(k).lower() != "authorization"}
    sent.update(resolve_bearer_headers(instance_token))
    from localm import tls as _tls
    url = f"{base_url}{path}"
    return requests.request(method, url, json=json, headers=sent, files=files, data=data,
                            timeout=timeout, verify=_tls.requests_verify(url),
                            allow_redirects=False, proxies=_proxies(url))
